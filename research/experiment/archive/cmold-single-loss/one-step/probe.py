"""Replay one actual SGD step with a shared checkpoint and alternative response losses."""
import os
assert os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
from collections import defaultdict
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np
import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.optim import build_optim_wrapper
from mmengine.utils import import_modules_from_strings
from mmdet.registry import DATASETS, MODELS
from mmdet.utils import register_all_modules

from aodet.cuda_compat import install_nms_cpu_fallback
from rank_kd_runtime import cmold_responses, select_confident
from scene_baseline_runtime import identified_state
from scene_stratified_camera_runtime import SceneStratifiedLearningRateHook
from sonar_2655_combinations_runtime import SonarMirror
from stage import digest

HERE = Path(__file__).resolve().parent
WORK = Path.home()/'workspace/data/cmold-native-one-step'
spec = importlib.util.spec_from_file_location('cmold_candidate_replay', HERE.parent/'native-localization'/'probe.py')
candidate_replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate_replay)
decode = candidate_replay.decode

ARMS = ('hard','zero','obj','cls','both')
read = lambda p: json.loads(p.read_bytes())


def hash_arrays(tensors):
    h = hashlib.sha256()
    for name, t in tensors:
        h.update(name.encode())
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def ious(boxes, reference):
    inter_wh = (torch.minimum(boxes[:,2:], reference[2:])-torch.maximum(boxes[:,:2],reference[:2])).clamp_min(0.)
    inter = inter_wh.prod(-1)
    area = (boxes[:,2:]-boxes[:,:2]).prod(-1)
    return inter / (area + (reference[2:]-reference[:2]).prod() - inter).clamp_min(1e-12)


@torch.no_grad()
def evaluate(net, dataset, val_rows, fixed):
    net.eval()
    references, records = {}, {}
    for offset in range(0,len(dataset),8):
        batch = pseudo_collate([dataset[j] for j in range(offset,min(offset+8,len(dataset)))])
        outputs = []
        head = net.uncoupled_sonar_head
        handle = head.register_forward_hook(lambda module, inputs, output: outputs.append(output))
        try:
            samples = net.test_step(batch)['sonar_uncoupled']
        finally:
            handle.remove()
        boxes, scores, labels, _, _ = decode(head,outputs[0])
        for i, sample in enumerate(samples):
            name = sample.sample_id
            row = val_rows[name]
            scale = boxes.new_tensor(sample.scale_factor).flatten()
            if scale.numel()==2:scale=scale.repeat(2)
            absolute = boxes[i] / scale
            x,y,w,h = row['boxes_sonar'][0]
            ref = boxes.new_tensor([x,y,x+w,y+h])
            overlap = ious(absolute,ref)
            if fixed is None:
                right = labels[i]==row['labels_sonar'][0]
                ids = dict(best_iou=int(overlap.argmax()),
                           highest_correct_score=int(scores[i].masked_fill(~right,-torch.inf).argmax()) if right.any() else None)
            else:
                ids = fixed[name]
            references[name] = ids
            chosen = {k:dict(box=absolute[j].tolist(),iou=float(overlap[j]),score=float(scores[i,j]),cls=int(labels[i,j]))
                      for k,j in ids.items() if j is not None}
            det = sample.pred_instances
            chosen['reported'] = dict(box=det.bboxes.tolist(),score=det.scores.tolist(),cls=det.labels.tolist())
            records[name] = chosen
    return references, records


def group(name):
    parts = ('multi_level_conv_reg','multi_level_reg_convs','multi_level_conv_cls','multi_level_cls_convs',
             'multi_level_conv_obj','sonar_backbone','sonar_neck')
    return next((p for p in parts if p in name),'other')


def compare_parameters(net, hard):
    changes = defaultdict(lambda:[0.,0,0.])
    for name,p in net.named_parameters():
        delta = p.detach().cpu().double()-hard[name].double()
        z=changes[group(name)]
        z[0]+=float(delta.square().sum())
        z[1]+=int(delta.count_nonzero())
        z[2]=max(z[2],float(delta.abs().max()))
    return {k:dict(l2=s[0]**.5,changed_scalars=s[1],maximum_abs=s[2]) for k,s in changes.items()}


def movement(actual, reference):
    result = {}
    for label in ('best_iou','highest_correct_score'):
        rows = []
        for name, dat in actual.items():
            if label not in dat:continue
            pred, old = dat[label],reference[name][label]
            box,base = np.array(pred['box']),np.array(old['box'])
            shift = box-base
            center = (shift[:2]+shift[2:])/2
            size = shift[2:]-shift[:2]
            rows.append([float(np.linalg.norm(center)),float(np.linalg.norm(size)),
                         pred['iou']-old['iou'],bool(np.any(shift))])
        result[label] = dict(images=len(rows),changed=sum(r[3] for r in rows),mean_center_px=mean(r[0] for r in rows),
                   median_center_px=median(r[0] for r in rows),mean_size_px=mean(r[1] for r in rows),
                   mean_signed_iou=mean(r[2] for r in rows),mean_abs_iou=mean(abs(r[2]) for r in rows))
    result['postprocess_count_changed']=sum(len(x['reported']['cls'])!=len(reference[n]['reported']['cls']) for n,x in actual.items())
    return result


def prepare():
    receipt = read(WORK/'receipt.json')
    assert all(digest(WORK/p)==h for p,h in receipt['sha256'].items())
    registry = read(HERE.parents[3]/'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/recordings.json')
    tr = read(WORK/'sonar-data/train.json')
    va = read(WORK/'sonar-data/val.json')
    assert len(tr)==24 and len(va)==72
    assert all(not registry[r['recording']]['original_research_held_out'] for r in tr+va)
    cfg=Config.fromfile(str(WORK/'c/config.py'),import_custom_modules=False)
    import_modules_from_strings(**cfg.custom_imports)
    spec=deepcopy(cfg.train_dataloader.dataset)
    spec.ann_file=str(WORK/'sonar-data/train.json')
    spec.camera_dataset.ann_file=str(WORK/'camera-data/train.json')
    train=DATASETS.build(spec)
    vs=deepcopy(next(h.val_spec.dataset for h in cfg.custom_hooks if h.type=='RankKDSonarValHook'))
    vs.ann_file=str(WORK/'sonar-data/val.json')
    val=DATASETS.build(vs)
    assert [r['sample_id'] for r in train.data_list]==receipt['membership']['train']
    assert [r['sample_id'] for r in val.data_list]==receipt['membership']['val']
    return cfg,train,val,{r['sample_id']:r for r in va}


def restore(cfg,ckpt):
    torch.manual_seed(9172)
    torch.cuda.manual_seed_all(9172)
    net=MODELS.build(cfg.model).cuda()
    net.load_state_dict(identified_state(ckpt,'raw'),strict=True)
    wrapper=build_optim_wrapper(net,deepcopy(cfg.optim_wrapper))
    wrapper.load_state_dict(deepcopy(ckpt['optimizer']))
    scheduled=SceneStratifiedLearningRateHook(52400)
    assert ckpt['meta']['iter']==13100
    assert len(wrapper.optimizer.state)==len(ckpt['optimizer']['state'])>0
    for p,state in wrapper.optimizer.state.items():
        assert p.shape==state['momentum_buffer'].shape
    for g in wrapper.optimizer.param_groups:
        assert abs(g['lr']-scheduled.value(13099))<1e-12
        assert g['momentum']==.9 and g['nesterov']
        g['lr']=scheduled.value(13100)
    return net,wrapper


def batch_terms(net, camera, ds, start):
    batch=pseudo_collate([ds[j] for j in range(start,start+8)])
    SonarMirror(0).apply(batch,50)
    optical=batch.pop('teacher_batch')
    assert optical['sample_id']==batch['sample_id']
    with torch.no_grad():
        packed=camera.data_preprocessor(optical,training=False)
        ch=camera.camera_head
        t=select_confident(ch,ch(camera.extract_camera_feat(packed['inputs']['camera'])),packed['data_samples']['camera'],minimum_objectness=.10)
    net.train()
    data=net.data_preprocessor(batch,training=True)
    sh=net.uncoupled_sonar_head
    outs, targets=[],[]
    capture=sh.register_forward_hook(lambda m,a,v:outs.append(v))
    hook=sh.loss_obj.register_forward_pre_hook(lambda m,a:targets.append(a[1]))
    try:
        losses=net.loss(data['inputs'],data['data_samples'])
    finally:
        capture.remove()
        hook.remove()
    assert len(outs)==len(targets)==1
    student=select_confident(sh,outs[0],data['data_samples']['sonar'],minimum_objectness=.10)
    soft=cmold_responses(student,t)
    hard,_=net.parse_losses(losses)
    same = dict(ids=batch['sample_id'],flips=batch['flip_applied'],positives=int(targets[0].sum()),
                assignments=hash_arrays([('y',targets[0])]),
                forward=hash_arrays([(str((i,j)),l) for i,lv in enumerate(outs[0]) for j,l in enumerate(lv)]),
                bn=hash_arrays(net.named_buffers()),teacher_rank=hash_arrays([(str(i),v) for i,v in enumerate(t)]),
                student_rank=hash_arrays([(str(i),v) for i,v in enumerate(student)]),
                k=student[2].minimum(t[2]).tolist(),hard=float(hard.detach()),
                obj=float(soft['kd/loss_obj'].detach()),cls=float(soft['kd/loss_cls'].detach()))
    return hard,soft['kd/loss_obj'],soft['kd/loss_cls'],same


def run():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    assert '5060 Ti' in torch.cuda.get_device_name()
    register_all_modules()
    install_nms_cpu_fallback()
    ccfg,ds,val,rows=prepare()
    camera_cfg=Config.fromfile(str(WORK/'teacher/config.py'),import_custom_modules=False)
    camera=MODELS.build(camera_cfg.model).cuda().eval().requires_grad_(False)
    camera.load_state_dict(torch.load(WORK/'teacher/raw.pth',map_location='cpu',weights_only=True)['state_dict'],strict=True)
    result=dict(device=torch.cuda.get_device_name(),receipt_sha256=digest(WORK/'receipt.json'),
                protocol_sha256=digest(HERE/'protocol.md'),worker_sha256=digest(Path(__file__)),starts={})
    for history in ('a','c'):
        cfg=Config.fromfile(str(WORK/history/'config.py'),import_custom_modules=False)
        ckpt=torch.load(WORK/history/'checkpoint.pth',map_location='cpu',weights_only=False)
        initial, optim=restore(cfg,ckpt)
        fixed,baseline=evaluate(initial,val,rows,None)
        del initial,optim
        runs=[]
        for start in (0,8,16):
            effects, predictions = {}, {}
            witness=None
            for variant in ARMS:
                net,wrapper=restore(cfg,ckpt)
                hard,obj,cls,identity=batch_terms(net,camera,ds,start)
                if witness is None:witness=identity
                assert witness==identity
                total=hard
                if variant=='zero': total=hard+0*(obj+cls)
                if variant in ('obj','both'):total=total+obj
                if variant in ('cls','both'):total=total+cls
                wrapper.backward(total)
                norms=[p.grad.detach().norm(2) for p in net.parameters() if p.grad is not None]
                norm=float(torch.stack(norms).norm(2))
                clip=float(min(1.,35/(norm+1e-6)))
                wrapper.step()
                wrapper.zero_grad()
                if variant=='hard': hard_params={n:p.detach().cpu().clone() for n,p in net.named_parameters()}
                param_diff=compare_parameters(net,hard_params)
                _,pred=evaluate(net,val,rows,fixed)
                predictions[variant]=pred
                effects[variant]=dict(norm=norm,clip=clip,lr=wrapper.optimizer.param_groups[0]['lr'],
                                      params_vs_hard=param_diff,movement_vs_hard=movement(pred,predictions['hard']))
                if variant=='zero':
                    assert all(r['changed_scalars']==0 for r in param_diff.values())
                    assert pred==predictions['hard']
                del net, wrapper, total, obj, cls, hard
            del hard_params
            runs.append(dict(inputs=witness,effects=effects,predictions=predictions))
            print(history,start,'all five steps verified',flush=True)
        result['starts'][history]=dict(fixed_indices=fixed,baseline=baseline,batches=runs)
    (HERE/'results.json').write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    run()
