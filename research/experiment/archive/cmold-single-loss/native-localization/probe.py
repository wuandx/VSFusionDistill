"""Fixed-output factorial across independently trained A/C at corresponding grids."""
import argparse
from copy import deepcopy
from itertools import product
from pathlib import Path
import inspect
import json
import hashlib
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.structures import InstanceData
from mmengine.utils import import_modules_from_strings
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
from aodet.cuda_compat import install_nms_cpu_fallback
from scene_baseline_runtime import identified_state

HERE=Path(__file__).resolve().parent
DATA=Path('/root/wzl/sonar-ap50-flyby/sonar-data')
STAGES=('decoded','correct_class','score','nms','cap')


def sha(path):
    dig=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):
            dig.update(block)
    return dig.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def packed_rows(inst, iid):
    boxes=inst.bboxes.cpu().tolist()
    scores=inst.scores.cpu().tolist()
    labels=inst.labels.cpu().tolist()
    return [dict(image_id=iid,category_id=label+1,bbox=[x,y,r-x,b-y],score=score)
            for (x,y,r,b),score,label in zip(boxes,scores,labels,strict=True)]


def overlaps(box, ref):
    # Double arithmetic on the same FP32 boxes returned by the detector.
    box=box.astype(np.float64)
    wh=np.maximum(np.minimum(box[:,2:],ref[2:])-np.maximum(box[:,:2],ref[:2]),0)
    inter=wh[:,0]*wh[:,1]
    area=(box[:,2]-box[:,0])*(box[:,3]-box[:,1])
    target=(ref[2]-ref[0])*(ref[3]-ref[1])
    return inter/np.maximum(area+target-inter,1e-20)


def decode(head, raw):
    def flat(ls):
        return torch.cat([v.permute(0,2,3,1).reshape(v.shape[0],-1,v.shape[1]) for v in ls],dim=1)
    cls,delta,obj=raw
    priors=torch.cat(head.prior_generator.grid_priors([a.shape[-2:] for a in cls],
                     dtype=cls[0].dtype,device=cls[0].device,with_stride=True))
    assert priors.shape==(8400,4)
    prob,label=flat(cls).sigmoid().max(dim=-1)
    offsets=flat(delta)
    return head._bbox_decode(priors,offsets),prob*flat(obj).sigmoid().squeeze(-1),label,priors,offsets


def model_loader(node, label, seed, device='cuda'):
    cfg=Config.fromfile(str(node/'resolved_config.py'),import_custom_modules=False)
    import_modules_from_strings(**cfg.custom_imports)
    contract=read(node/'complete.json')
    assert (contract['seed'],contract['updates'],contract['epochs'],contract['arm'],contract['hard_loss'])==(seed,52400,200,label,'native')
    checkpoint=node/'epoch_200.pth'
    assert sha(checkpoint)==contract['final_checkpoint_sha256']
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert ckpt['meta']['iter']==52400 and ckpt['workflow_weight_identity']['verified_against_live_models']
    model=MODELS.build(cfg.model)
    model.load_state_dict(identified_state(ckpt,'raw'),strict=True)
    del ckpt
    model.eval().to(device).requires_grad_(False)
    head=model.uncoupled_sonar_head
    assert head.test_cfg.score_thr==.01 and head.test_cfg.nms.iou_threshold==.65
    hook=next(h for h in cfg.custom_hooks if h.type in ('RankKDSonarValHook','WeakCoverageSonarValHook'))
    if hook.type=='WeakCoverageSonarValHook':
        spec=deepcopy(cfg.train_dataloader)
        spec.dataset.ann_file=str(DATA/'sonar-val-dataset.json')
        spec.sampler.shuffle=False
    else:
        spec=deepcopy(hook.val_spec)
    assert Path(spec.dataset.ann_file)==DATA/'sonar-val-dataset.json' and not spec.sampler.shuffle
    assert spec.batch_size==8 and spec.dataset.type=='SceneSingleModalDataset'
    spec.num_workers=0
    spec.persistent_workers=False
    pred=node/'monitor_val_actual_raw_epoch200/predictions.json'
    assert sha(pred)==contract['predictions_sha256']
    return model,spec,contract,read(pred)


@torch.inference_mode()
def main(args):
    register_all_modules()
    if args.device=='cuda':
        install_nms_cpu_fallback()
    metrics_path=args.output_dir/f'seed-{args.seed}-evidence.zip'
    tmp=metrics_path.with_suffix('.tmp')
    assert not metrics_path.exists()
    members=read(DATA/'sonar-val-dataset.json')
    ledger=read(DATA/'files-sha256.json')
    assert len(members)==725 and len({r['sample_id'] for r in members})==725
    assert all(r['role']=='val' for r in members)
    for name in ['sonar-val-coco.json','sonar-val-dataset.json',*(r['fp_sonar'] for r in members)]:
        assert sha(DATA/name)==ledger[name],name
    dataset=read(DATA/'sonar-val-coco.json')
    gt={a['image_id']:a for a in dataset['annotations']}
    assert len(gt)==len(dataset['images'])==725
    inputs={}
    nets={}
    originals={}
    refs={}
    spec=None
    for l,node in [('a',args.a),('c',args.c)]:
        nets[l],ds,inputs[l],refs[l]=model_loader(node,l,args.seed,args.device)
        assert inputs[l]['ledgers']['sonar']==sha(DATA/'files-sha256.json')
        if spec is None:spec=ds
        else:assert spec==ds
        originals[l]=[]
    loader=Runner.build_dataloader(spec,seed=0)
    combos=[''.join(p) for p in product('ac',repeat=3)]
    predictions={k:[] for k in combos}
    details={k:[] for k in combos}
    for batch in loader:
        arrays={}
        natives={}
        for l,model in nets.items():
            h=model.uncoupled_sonar_head
            captured=[]
            hook=h.register_forward_hook(lambda module,arguments,outputs:captured.append(outputs))
            try:
                samples=model.test_step(batch)['sonar_uncoupled']
            finally:
                hook.remove()
            assert len(captured)==1
            arrays[l]=decode(h,captured[0])
            natives[l]=samples
        assert torch.equal(arrays['a'][3],arrays['c'][3])
        head=nets['a'].uncoupled_sonar_head
        geometries={}
        for center,width in product('ac',repeat=2):
            if center==width:
                geometries[center+width]=arrays[center][0]
            else:
                offsets=torch.cat([arrays[center][4][...,:2],arrays[width][4][...,2:]],dim=-1)
                geometries[center+width]=head._bbox_decode(arrays[center][3],offsets)
        for i,sample in enumerate(natives['a']):
            iid=int(sample.coco_image_id)
            assert iid==int(natives['c'][i].coco_image_id)
            target=gt[iid]; true=target['category_id']-1
            x,y,w,h=target['bbox']; ref=np.array([x,y,x+w,y+h])
            for l in nets: originals[l].extend(packed_rows(natives[l][i].pred_instances,iid))
            for key in combos:
                center,width,score_source=key
                boxes=geometries[center+width][i]
                score=arrays[score_source][1][i]
                label=arrays[score_source][2][i]
                selected=score>=.01
                head=nets['a'].uncoupled_sonar_head
                keep=InstanceData(bboxes=boxes[selected],scores=score[selected],labels=label[selected])
                nms=head._bbox_post_process(keep,head.test_cfg,rescale=True,with_nms=True,img_meta=sample.metainfo)
                if center==width==score_source:
                    original=natives[center][i].pred_instances
                    assert all(torch.equal(getattr(original,k),getattr(nms,k)) for k in ('bboxes','labels','scores')),iid
                pred=nms[:100]
                predictions[key].extend(packed_rows(pred,iid))
                scale=boxes.new_tensor(sample.scale_factor).repeat((1,2))
                all_iou=overlaps((boxes/scale).cpu().numpy(),ref)
                cl=(label.cpu().numpy()==true); take=selected.cpu().numpy()
                ni=overlaps(nms.bboxes.cpu().numpy(),ref); good=nms.labels.cpu().numpy()==true
                pools=[all_iou,all_iou[cl],all_iou[cl&take],ni[good],ni[:100][good[:100]]]
                maxima=[float(np.max(v,initial=0)) for v in pools]
                assert all(a+1e-7>=b for a,b in zip(maxima,maxima[1:])),(key,iid,maxima)
                details[key].append(dict(image_id=iid,max_iou=maxima,eligible=[len(v) for v in pools],
                       score_passing=int(selected.sum()),after_nms=len(nms),after_cap=len(pred)))
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for k in combos:
            assert len({r['image_id'] for r in details[k]})==725
            for tag,data in [('predictions',predictions[k]),('stages',details[k])]:
                z.writestr(f'{k}/{tag}.json',json.dumps(data,separators=(',',':')))
        reference={}
        for l in nets:
            aa,bb=originals[l],refs[l]
            same_ids=len(aa)==len(bb) and all((a['image_id'],a['category_id'])==(b['image_id'],b['category_id']) for a,b in zip(aa,bb))
            reference[l]=dict(row_exact=aa==bb,row_order_categories_equal=same_ids,
                rows=len(aa),archived_rows=len(bb),max_coordinate_difference=max((max(abs(x-y) for x,y in zip(a['bbox'],b['bbox'])) for a,b in zip(aa,bb)),default=0) if same_ids else None,
                max_score_difference=max((abs(a['score']-b['score']) for a,b in zip(aa,bb)),default=0) if same_ids else None)
            z.writestr(l+'-archived.json',json.dumps(bb,separators=(',',':')))
        z.writestr('gt.json',json.dumps(dataset,separators=(',',':')))
        z.writestr('receipt.json',json.dumps(dict(seed=args.seed,stages=STAGES,contracts=inputs,archived=reference,
                gpu=torch.cuda.get_device_name() if args.device=='cuda' else None,
                device=args.device,strict_algorithms=torch.are_deterministic_algorithms_enabled(),
                cudnn_deterministic=torch.backends.cudnn.deterministic,torch=torch.__version__,grids=8400,
                head_source_sha256=sha(inspect.getfile(type(head))),worker_sha256=sha(__file__),
                protocol_sha256=sha(HERE/'protocol.md'),dataset_ledger=sha(DATA/'files-sha256.json'))))
    tmp.replace(metrics_path)
    print('Finished',sha(metrics_path),reference,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--a',type=Path,required=True)
    parser.add_argument('--c',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--output-dir',type=Path,default=HERE)
    main(parser.parse_args())
