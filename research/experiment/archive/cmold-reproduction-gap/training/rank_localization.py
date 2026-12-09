"""Replay the deployed rank correspondence and check both modality boxes independently."""
import argparse
from collections import Counter
import hashlib

import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.utils import import_modules_from_strings
from mmdet.registry import DATASETS, MODELS
from mmdet.utils import register_all_modules

from train import HERE, SOURCE, read, save, sha
from scene_baseline_runtime import identified_state
from sonar_2655_combinations_runtime import SonarMirror
from rank_kd_runtime import flatten_rank_inputs, select_confident


def capture(model, batch, side):
    packed = model.data_preprocessor(batch, training=False)
    head = model.camera_head if side == 'camera' else model.uncoupled_sonar_head
    outputs = head(getattr(model, 'extract_'+side+'_feat')(packed['inputs'][side]))
    samples = packed['data_samples'][side]
    obj, cls, valid, priors, _ = flatten_rank_inputs(head, outputs, samples)
    selected_obj, selected_cls, counts = select_confident(head, outputs, samples, minimum_objectness=.10)
    scores = obj.sigmoid()
    keep = valid & (scores >= .10)
    assert torch.equal(keep.sum(1), counts)
    order = scores.masked_fill(~keep, -torch.inf).argsort(dim=1, descending=True, stable=True)
    order = order[:, :selected_obj.shape[1]]
    batches = torch.arange(len(samples))[:, None]
    assert torch.equal(obj[batches, order], selected_obj) and torch.equal(cls[batches, order], selected_cls)
    deltas = torch.cat([box.flatten(2) for box in outputs[1]], dim=2).transpose(1, 2)
    cap = min(32, order.shape[1])
    subset = order[:, :cap]
    boxes = head._bbox_decode(priors[subset].reshape(-1, 4), deltas[batches, subset].reshape(-1, 4))
    gt = torch.cat([s.gt_instances.bboxes for s in samples])
    repeat = gt[:, None].expand(-1, cap, -1).reshape(-1, 4)
    overlaps = head.assigner.iou_calculator(boxes, repeat, is_aligned=True).reshape(len(gt), cap)
    labels = torch.cat([s.gt_instances.labels for s in samples])
    return counts, overlaps, selected_cls[:, :cap].argmax(-1) == labels[:, None]


def summarize(teacher, student, ids):
    teacher_n, teacher_iou, teacher_label = teacher
    student_n, student_iou, student_label = student
    out = []
    for i, name in enumerate(ids):
        k = min(int(teacher_n[i]), int(student_n[i]))
        assert k <= min(teacher_iou.shape[1], student_iou.shape[1])
        out.append(dict(sample=name, teacher_candidates=int(teacher_n[i]), student_candidates=int(student_n[i]),
              ranks=[[float(teacher_iou[i,j]), float(student_iou[i,j]), bool(teacher_label[i,j]),
                      bool(student_label[i,j])] for j in range(k)]))
    return out


def counts(rows):
    result = {}
    for scope in ('top1', 'all'):
        totals = Counter()
        for row in rows:
            entries = row['ranks'][:1] if scope == 'top1' else row['ranks']
            for t, s, tc, sc in entries:
                totals.update(dict(pairs=1, teacher50=int(t>=.5), student50=int(s>=.5), student75=int(s>=.75),
                            both50=int(t>=.5 and s>=.5), teacher50_student_below10=int(t>=.5 and s<.1),
                            student_below10=int(s<.1), teacher_correct=int(tc), student_correct=int(sc)))
        result[scope] = dict(totals)
    return result


@torch.inference_mode()
def main(epoch):
    torch.set_num_threads(2)
    register_all_modules()
    cfg = Config.fromfile(str(HERE/'full-native-c-0/resolved_config.py'), import_custom_modules=False)
    import_modules_from_strings(**cfg.custom_imports)
    ds = DATASETS.build(cfg.train_dataloader.dataset)
    names = read(HERE/'threshold-results.json')['seed_members']
    idx = sorted(range(len(ds)), key=lambda i: hashlib.sha256(ds.data_list[i]['sample_id'].encode()).digest())[:96]
    assert names == [ds.data_list[i]['sample_id'] for i in idx]
    assert set(names) <= set(read(SOURCE/'freeze.json')['membership']['train'])
    teachers = SOURCE/'camera-teacher/train'
    camera = MODELS.build(Config.fromfile(str(teachers/'resolved_config.py'),import_custom_modules=False).model).eval()
    teacher_path = teachers/'raw_epoch_50.pth'
    assert sha(teacher_path) == read(teachers/'status.json')['raw_sha256']
    camera.load_state_dict(torch.load(teacher_path,map_location='cpu',weights_only=True)['state_dict'], strict=True)
    students, hashes = {}, {}
    for method in ('native','eq21_23'):
        for arm in ('a','c'):
            key = f'full-{method}-{arm}-0'
            path = HERE/key/f'epoch_{epoch}.pth'
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            assert checkpoint['workflow_weight_identity']['verified_against_live_models']
            assert checkpoint['meta']['iter'] == epoch*262
            net = MODELS.build(cfg.model).eval()
            net.load_state_dict(identified_state(checkpoint,'raw'),strict=True)
            students[key] = net
            hashes[key] = sha(path)
            del checkpoint
    records = {key: [] for key in students}
    mirror = SonarMirror(0)
    for i in range(0, len(idx), 8):
        batch = pseudo_collate([ds[j] for j in idx[i:i+8]])
        cams = batch.pop('teacher_batch')
        mirror.apply(batch, 49)
        assert batch['sample_id'] == cams['sample_id']
        teacher = capture(camera, cams, 'camera')
        for key, model in students.items():
            student = capture(model, batch, 'sonar')
            records[key].extend(summarize(teacher, student, batch['sample_id']))
    for rows in records.values():
        assert names == [r['sample'] for r in rows]
    save(HERE/f'rank-localization-{epoch:03d}.json', dict(epoch=epoch, teacher_sha256=sha(teacher_path),
         checkpoint_sha256=hashes, counts={k: counts(rows) for k, rows in records.items()},
         records=records, protocol_sha256=sha(HERE/'rank-localization-protocol.md')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('epoch',type=int,choices=[50,200])
    main(parser.parse_args().epoch)
