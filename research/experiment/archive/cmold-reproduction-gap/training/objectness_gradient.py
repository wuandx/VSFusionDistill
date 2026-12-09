"""Counterfactual objectness derivatives at unchanged, annotated student positions."""
import argparse
import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.utils import import_modules_from_strings
from mmdet.registry import DATASETS, MODELS
from mmdet.utils import register_all_modules
from rank_kd_runtime import cmold_responses, flatten_rank_inputs, select_confident
from scene_baseline_runtime import identified_state
from sonar_2655_combinations_runtime import SonarMirror
from train import HERE, SOURCE, read, save, sha


def forward(model, batch, side):
    packed = model.data_preprocessor(batch, training=False)
    head = model.camera_head if side == 'camera' else model.uncoupled_sonar_head
    with torch.no_grad():
        features = getattr(model, 'extract_'+side+'_feat')(packed['inputs'][side])
        output = head(features)
    return head, packed['data_samples'][side], output


def experiment(net, batch, teacher, evidence):
    head, samples, outputs = forward(net, batch, 'sonar')
    out = (outputs[0], outputs[1], [v.detach().requires_grad_() for v in outputs[2]])
    obj, _, valid, _, _ = flatten_rank_inputs(head, out, samples)
    captured = []
    handle = head.loss_obj.register_forward_pre_hook(lambda m, args: captured.append(args))
    try:
        losses = head.loss_by_feat(*out, [s.gt_instances for s in samples], [s.metainfo for s in samples])
    finally:
        handle.remove()
    logits, y = captured[0]
    assert torch.equal(logits.detach().reshape_as(obj), obj.detach())
    y = y.reshape_as(obj)
    n, total = int(y.sum()), y.numel()
    probs = obj.detach().sigmoid()
    student = select_confident(head, out, samples, minimum_objectness=.10)
    k = student[2].minimum(teacher[2])
    order = probs.masked_fill(~(valid & (probs>=.10)), -torch.inf).argsort(dim=1, descending=True, stable=True)
    width = min(student[0].shape[1], teacher[0].shape[1])
    order = order[:, :width]
    active = torch.arange(width)[None, :] < k[:, None]
    rows = torch.arange(len(samples))[:, None]
    soft = cmold_responses(student, teacher)['kd/loss_obj']

    def grad(loss):
        tensors = torch.autograd.grad(loss, out[2], retain_graph=True)
        return torch.cat([t.flatten(1) for t in tensors], dim=1)
    native = grad(losses['loss_obj'])
    paper = grad(losses['loss_obj'] * n / total)
    kd = grad(soft)
    torch.testing.assert_close(native, (probs-y)/n, atol=2e-8, rtol=2e-5)
    torch.testing.assert_close(paper, (probs-y)/total, atol=1e-10, rtol=2e-5)
    ps = probs[rows, order]
    pt = teacher[0][:,:width].sigmoid()
    formula = (ps-pt)*ps*(1-ps)/len(samples)/k.clamp_min(1)[:,None]
    torch.testing.assert_close(kd[rows, order][active], formula[active], atol=1e-9, rtol=1e-4)
    records = []
    for i, name in enumerate(batch['sample_id']):
        witness = evidence[name]['ranks']
        assert int(k[i]) == len(witness)
        for j, (tiou,siou,_,_) in enumerate(witness):
            pos = int(order[i, j])
            records.append(dict(id=name, rank=j+1, idx=pos, y=int(y[i,pos]), tiou=tiou, siou=siou,
                                native=float(native[i,pos]), paper=float(paper[i,pos]), kd=float(kd[i,pos])))
    return dict(positives=n, grids=total, records=records)


def counts(rows):
    return dict(positions=len(rows), kd_pulls_up=sum(r['kd']<0 for r in rows),
                native_net_up=sum(r['kd']+r['native']<0 for r in rows),
                paper_net_up=sum(r['kd']+r['paper']<0 for r in rows),
                native_down_paper_up=sum(r['kd']+r['native']>0>r['kd']+r['paper'] for r in rows),
                native_up_paper_down=sum(r['kd']+r['native']<0<r['kd']+r['paper'] for r in rows),
                absolute_gradient_sums={k:sum(abs(r[k]) for r in rows) for k in ('native','paper','kd')})


def main(epoch):
    torch.set_num_threads(2)
    register_all_modules()
    source_file = HERE/f'rank-localization-{epoch:03d}.json'
    source = read(source_file)
    root = SOURCE/'camera-teacher/train'
    cfg = Config.fromfile(str(HERE/'full-native-c-0/resolved_config.py'), import_custom_modules=False)
    import_modules_from_strings(**cfg.custom_imports)
    cam = MODELS.build(Config.fromfile(str(root/'resolved_config.py'), import_custom_modules=False).model).eval()
    p = root/'raw_epoch_50.pth'
    assert sha(p) == source['teacher_sha256']
    cam.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    ds = DATASETS.build(cfg.train_dataloader.dataset)
    index = {r['sample_id']: i for i,r in enumerate(ds.data_list)}
    names = read(HERE/'threshold-results.json')['seed_members']
    nets, samples = {}, {}
    for method in ('native','eq21_23'):
        key = 'full-'+method+'-c-0'
        nets[key] = MODELS.build(cfg.model).eval()
        file = HERE/key/f'epoch_{epoch}.pth'
        assert sha(file) == source['checkpoint_sha256'][key]
        ckpt = torch.load(file, map_location='cpu', weights_only=False)
        nets[key].load_state_dict(identified_state(ckpt,'raw'), strict=True)
        del ckpt
        samples[key] = {r['sample']:r for r in source['records'][key]}
    results = {k:[] for k in nets}
    mirror = SonarMirror(0)
    for b in range(0, len(names), 8):
        batch = pseudo_collate([ds[index[n]] for n in names[b:b+8]])
        cams = batch.pop('teacher_batch')
        mirror.apply(batch, 49)
        h, s, out = forward(cam, cams, 'camera')
        teacher = select_confident(h, out, s, minimum_objectness=.10)
        for key, model in nets.items():
            results[key].append(experiment(model, batch, teacher, samples[key]))
    summary = {}
    for key, batches in results.items():
        records = [r for b in batches for r in b['records']]
        wrong = [r for r in records if r['y']==0 and r['tiou']>=.5 and r['siou']<.1]
        summary[key] = dict(all=counts(records), mislocalized_background=counts(wrong))
    name = 'objectness-gradient-results.json' if epoch==50 else 'objectness-gradient-200.json'
    result = dict(summary=summary,batches=results,source_sha256=sha(source_file),
                  protocol_sha256=sha(HERE/'objectness-gradient-protocol.md'))
    if epoch == 200:
        result['endpoint_protocol_sha256'] = sha(HERE/'objectness-endpoint-protocol.md')
    save(HERE/name,result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('epoch',type=int,choices=(50,200),nargs='?',default=50)
    main(parser.parse_args().epoch)
