"""Trace Val725 post-NMS detections to their grid centers without changing training."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.structures import InstanceData
from mmengine.utils import import_modules_from_strings
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
from aodet.cuda_compat import install_nms_cpu_fallback
from rank_kd_runtime import flatten_rank_inputs
from scene_baseline_runtime import identified_state
from stage import LOCAL, GT_SHA, digest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('native_replay', HERE.parent/'native-localization'/'probe.py')
lib=importlib.util.module_from_spec(spec)
spec.loader.exec_module(lib)
read=lambda path: json.loads(path.read_bytes())


def make_loader(cfg, data):
    hook=next(h for h in cfg.custom_hooks if h.type in ('WeakCoverageSonarValHook','RankKDSonarValHook'))
    if hook.type=='RankKDSonarValHook':
        val=deepcopy(hook.val_spec)
    else:
        val=deepcopy(cfg.train_dataloader)
        val.sampler.shuffle=False
    val.dataset.ann_file=str(data/'sonar-val-dataset.json')
    val.num_workers=0
    val.persistent_workers=False
    assert val.batch_size==8 and val.dataset.type=='SceneSingleModalDataset' and not val.sampler.shuffle
    return Runner.build_dataloader(val,seed=0)


def compare(a,b):
    if len(a)!=len(b):
        return dict(row_exact=False,same_order=False,archived=len(b),replayed=len(a))
    order=all((x['image_id'],x['category_id'])==(y['image_id'],y['category_id']) for x,y in zip(a,b))
    return dict(row_exact=a==b,same_order=order,archived=len(b),replayed=len(a),
                max_coordinate_error=max((max(abs(u-v) for u,v in zip(x['bbox'],y['bbox'])) for x,y in zip(a,b)),default=0) if order else None,
                max_score_error=max((abs(x['score']-y['score']) for x,y in zip(a,b)),default=0) if order else None)


def sources(rows, images, targets):
    summary={'all':Counter(),'top10_true_class':Counter()}
    offsets=defaultdict(list)
    for im, items in rows.items():
        width,height=images[im]['width'],images[im]['height']
        top=sorted((r for r in items if r['category_id']==targets[im]),key=lambda r:-r['score'])[:10]
        for kind, subset in [('all',items),('top10_true_class',top)]:
            for r in subset:
                x,y,w,h=r['bbox']
                outside=min(x+w,width)<=max(x,0) or min(y+h,height)<=max(y,0)
                key=('valid' if r['valid'] else 'padding')+('_offscreen' if outside else '_intersects')
                summary[kind][key]+=1
                if outside:offsets[kind+'/'+key].append(r['offset_stride'])
    return dict(counts=summary, median_offscreen_offset_strides={k:[median(v[0] for v in z),median(v[1] for v in z)] for k,z in offsets.items()})


@torch.inference_mode()
def run(name,epoch,dest):
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(3)
    register_all_modules()
    install_nms_cpu_fallback()
    node=LOCAL/name/str(epoch)
    data=LOCAL/'data'
    memberships=read(data/'receipt.json')
    proofs=read(node/'receipt.json')
    assert all(digest(LOCAL/k)==v for k,v in {**memberships['files'],**proofs['files']}.items())
    assert digest(data/'sonar-val-coco.json')==GT_SHA and memberships['images']==725
    gt=read(data/'sonar-val-coco.json')
    images={r['id']:r for r in gt['images']}
    targets={r['image_id']:r['category_id'] for r in gt['annotations']}
    cfg=Config.fromfile(str(node/'config.py'),import_custom_modules=False)
    import_modules_from_strings(**cfg.custom_imports)
    ckpt=torch.load(node/'checkpoint.pth',map_location='cpu',weights_only=False)
    assert ckpt['workflow_weight_identity']['verified_against_live_models'] and ckpt['meta']['iter']==epoch*262
    model=MODELS.build(cfg.model)
    model.load_state_dict(identified_state(ckpt,'raw'),strict=True)
    del ckpt
    model.cuda().eval()
    head=model.uncoupled_sonar_head
    assert head.test_cfg.score_thr==.01 and head.test_cfg.nms.iou_threshold==.65
    full,masked,details,denominators=[],[],{},{}
    for batch in make_loader(cfg,data):
        outputs=[]
        capture=head.register_forward_hook(lambda m, ins, out:outputs.append(out))
        try:
            samples=model.test_step(batch)['sonar_uncoupled']
        finally:
            capture.remove()
        boxes,scores,labels,priors,offsets=lib.decode(head,outputs[0])
        _,_,valid,source_priors,_=flatten_rank_inputs(head,outputs[0],samples)
        assert torch.equal(priors,source_priors)
        for i,s in enumerate(samples):
            iid=int(s.coco_image_id)
            assert iid not in details
            denominators[iid]=int(valid[i].sum())
            details[iid]=[]
            for only_valid in (False,True):
                chosen=scores[i]>=.01
                if only_valid:chosen=chosen & valid[i]
                ids=torch.where(chosen)[0]
                inp=InstanceData(bboxes=boxes[i,ids],scores=scores[i,ids],labels=labels[i,ids],grid=ids)
                det=head._bbox_post_process(inp,head.test_cfg,rescale=True,with_nms=True,img_meta=s.metainfo)
                output=lib.packed_rows(det,iid)
                if only_valid:
                    masked.extend(output)
                else:
                    pred=s.pred_instances
                    assert all(torch.equal(getattr(det,k),getattr(pred,k)) for k in ('bboxes','scores','labels'))
                    full.extend(output)
                    grid=det.grid
                    flags=valid[i,grid].tolist()
                    strides=priors[grid,2].int().tolist()
                    delta=offsets[i,grid,:2].tolist()
                    assert torch.equal(priors[grid,2],priors[grid,3])
                    # YOLOX decodes centers relative to the grid origin; valid checks its center.
                    for row,j,v,st,off in zip(output,grid.tolist(),flags,strides,delta,strict=True):
                        details[iid].append(dict(**row,grid=j,valid=v,stride=st,offset_stride=[off[0]-.5,off[1]-.5]))
    assert set(details)==set(images)==set(targets)
    comparison=compare(full,read(node/'predictions.json'))
    receipt=dict(name=name,epoch=epoch,raw_source=proofs,gt_sha256=GT_SHA,grid_count=8400,
                 gpu=torch.cuda.get_device_name(),worker_sha256=digest(Path(__file__)),
                 protocol_sha256=digest(HERE/'protocol.md'),reference=comparison,
                 **sources(details,images,targets))
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/f'{name}-{epoch:03d}.zip'
    tmp=path.with_suffix('.partial')
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for k,v in [('receipt',receipt),('all',full),('valid_only',masked),('trace',details),('valid_grids',denominators)]:
            z.writestr(k+'.json',json.dumps(v,separators=(',',':'),allow_nan=False))
    tmp.replace(path)
    print(name, epoch, comparison, receipt['counts'], flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('epoch',type=int)
    parser.add_argument('--dest',type=Path,default=HERE/'local-gpu')
    args=parser.parse_args()
    run(args.name,args.epoch,args.dest)
