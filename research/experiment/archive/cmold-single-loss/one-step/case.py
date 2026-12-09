"""Trace the fixed grid identified in the completed one-step counterfactual."""
import json
from copy import deepcopy
from itertools import product

import torch
from mmengine.structures import InstanceData
import probe as p

NAME = '2023-09-21_155609_1427'
ARMS = ('hard', 'obj', 'cls', 'both')


def forward(net, val, index, row):
    net.eval()
    start = (index // 8) * 8
    batch = p.pseudo_collate([val[j] for j in range(start, start + 8)])
    head = net.uncoupled_sonar_head
    out = []
    hook = head.register_forward_hook(lambda m, inputs, outputs: out.append(outputs))
    with torch.no_grad():
        try:
            sample = net.test_step(batch)['sonar_uncoupled'][index-start]
        finally:
            hook.remove()
        assert sample.sample_id == NAME
        raw = out[0]
        boxes, scores, labels, _, _ = p.decode(head, raw)
        def flatten(rows):
            return torch.cat([v[index-start].permute(1, 2, 0).reshape(-1, v.shape[1]) for v in rows])
        cls = flatten(raw[0]).sigmoid()
        obj = flatten(raw[2]).sigmoid().squeeze(-1)
        boxes, scores, labels = (v[index-start] for v in (boxes, scores, labels))
        assert torch.equal(scores, obj*cls.max(-1).values)
        det = sample.pred_instances
        archived = dict(box=det.bboxes.tolist(), score=det.scores.tolist(), cls=det.labels.tolist())
        x, y, w, h = row['boxes_sonar'][0]
        gt = boxes.new_tensor([x, y, x+w, y+h])
        return dict(boxes=boxes, scores=scores, labels=labels, cls=cls, obj=obj,
                    scale=boxes.new_tensor(sample.scale_factor).repeat(2), gt=gt,
                    reference=archived, meta=deepcopy(sample.metainfo))


def keep(head, geom, response):
    selected = response['scores'] >= .01
    ids = torch.where(selected)[0]
    data = InstanceData(bboxes=geom['boxes'][ids], scores=response['scores'][ids],
                        labels=response['labels'][ids], grid=ids)
    det = head._bbox_post_process(data, head.test_cfg, rescale=True, with_nms=True, img_meta=geom['meta'])[:100]
    return dict(grid=det.grid.tolist(), box=det.bboxes.tolist(), score=det.scores.tolist(), cls=det.labels.tolist())


def run():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    p.register_all_modules()
    p.install_nms_cpu_fallback()
    _, ds, val, val_rows = p.prepare()
    core = p.read(p.HERE/'results.json')['starts']['a']
    fixed = core['fixed_indices'][NAME]
    training = core['batches'][2]
    ckpt = torch.load(p.WORK/'a/checkpoint.pth', map_location='cpu', weights_only=False)
    cfg = p.Config.fromfile(str(p.WORK/'a/config.py'), import_custom_modules=False)
    tcfg = p.Config.fromfile(str(p.WORK/'teacher/config.py'), import_custom_modules=False)
    camera = p.MODELS.build(tcfg.model).cuda().eval().requires_grad_(False)
    camera.load_state_dict(torch.load(p.WORK/'teacher/raw.pth', map_location='cpu', weights_only=True)['state_dict'], strict=True)
    index = next(i for i, r in enumerate(val.data_list) if r['sample_id'] == NAME)
    traces = {}
    for arm in ARMS:
        net, wrapper = p.restore(cfg, ckpt)
        hard, obj, cls, identity = p.batch_terms(net, camera, ds, 16)
        assert identity == training['inputs']
        total = hard
        if arm in ('obj', 'both'):
            total = total + obj
        if arm in ('cls', 'both'):
            total = total + cls
        wrapper.backward(total)
        wrapper.step()
        wrapper.zero_grad()
        traces[arm] = forward(net, val, index, val_rows[NAME])
        assert traces[arm]['reference'] == training['predictions'][arm][NAME]['reported']
        head = net.uncoupled_sonar_head
    result = dict(sample=NAME, true_class=val_rows[NAME]['labels_sonar'][0], fixed=fixed,
                  original_one_step_sha256=p.digest(p.HERE/'results.json'), grids={}, crosses={})
    for arm, a in traces.items():
        result['grids'][arm] = {}
        nms = keep(head, a, a)
        assert {k: v for k, v in nms.items() if k != 'grid'} == a['reference']
        for name, j in fixed.items():
            box = a['boxes'][j]/a['scale']
            suppressors = []
            for i, other in enumerate(nms['grid']):
                if a['scores'][other] <= a['scores'][j] or a['labels'][other] != a['labels'][j]:
                    continue
                iou = float(p.ious(a['boxes'][other:other+1], a['boxes'][j])[0])
                if iou > head.test_cfg.nms.iou_threshold:
                    suppressors.append(dict(grid=other, iou=iou, score=nms['score'][i]))
            result['grids'][arm][name] = dict(grid=j, box=box.tolist(), cls=int(a['labels'][j]),
                cls_probs=a['cls'][j].tolist(), obj=float(a['obj'][j]), score=float(a['scores'][j]),
                iou=float(p.ious(box[None], a['gt'])[0]), survives=j in nms['grid'], suppressors=suppressors)
    for geom, resp in product(ARMS, repeat=2):
        result['crosses'][f'{geom}-boxes-{resp}-responses'] = keep(head, traces[geom], traces[resp])
    (p.HERE/'case-results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run()
