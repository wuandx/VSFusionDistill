"""Export every decoded YOLOX grid cell for true, absent and shuffled RGB."""

import argparse
from contextlib import ExitStack
import hashlib
import io
import os
from pathlib import Path
import time
import zipfile

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from dataset import PairedFrames, stack_inputs
from da_cmold_models import SingleStreamYOLOX
from da_cmold_phase27 import DACMOLDLiteModel
from run import file_hash, fusion_outputs, json_write, prepared_loader


def shuffled_donors(images):
    ids=sorted(images)
    blocks=np.array([images[i]['block'] for i in ids])
    rng=np.random.default_rng(20261211)
    cost=rng.uniform(0,1,(len(ids),len(ids)))+len(ids)*(blocks[:,None]==blocks[None,:])
    np.fill_diagonal(cost,2*len(ids))
    rows,cols=linear_sum_assignment(cost)
    donors={ids[i]:ids[j] for i,j in zip(rows,cols)}
    if len(donors)!=len(set(donors.values())) or any(
            images[i]['block']==images[j]['block'] for i,j in donors.items()):
        raise ValueError('A complete cross-block bijection was not possible')
    return donors


def grid_rows(module, outs, metas):
    cls,box,obj=outs
    bs=cls[0].shape[0]
    def flatten(parts,channels):
        return torch.cat([p.permute(0,2,3,1).reshape(bs,-1,channels) for p in parts],dim=1)
    priors=module.prior_generator.grid_priors(
        [c.shape[-2:] for c in cls],dtype=cls[0].dtype,device=cls[0].device,with_stride=True)
    xyxy=module._bbox_decode(torch.cat(priors),flatten(box,4))
    xywh=torch.cat([xyxy[:,:,:2],xyxy[:,:,2:]-xyxy[:,:,:2]],dim=2)
    for i,meta in enumerate(metas):
        xywh[i]/=meta['scale_factor'][0]
    out=torch.cat([xywh,flatten(obj,1).sigmoid(),flatten(cls,module.num_classes).sigmoid()],dim=2)
    if not torch.isfinite(out).all():
        raise ValueError('Nonfinite candidate in raw export')
    return out.cpu().numpy()


def timed_forward(call, device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)
    start=time.perf_counter()
    output=call()
    if device.type=='cuda':
        torch.cuda.synchronize(device)
    return output, time.perf_counter()-start


@torch.inference_mode()
def export(args):
    args.out.mkdir(parents=True,exist_ok=True)
    device=torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=DACMOLDLiteModel(num_classes=10).to(device)
    model.load_state_dict(torch.load(args.lite,map_location='cpu',weights_only=False))
    base=SingleStreamYOLOX(num_classes=10)
    base.load_state_dict(torch.load(args.b0,map_location='cpu',weights_only=False))
    assert all(torch.equal(value.cpu(),base.state_dict()[key]) for key,value in model.sonar.state_dict().items())
    frozen_camera=torch.load(args.cam,map_location='cpu',weights_only=False)
    assert model.camera.state_dict().keys()==frozen_camera.keys()
    assert all(torch.equal(value.cpu(),frozen_camera[key]) for key,value in model.camera.state_dict().items())
    del frozen_camera
    base=base.to(device).eval()
    model.eval()
    clean=PairedFrames(args.data,args.images,'val','lite',args.seed,False)
    mapping=shuffled_donors(clean.images['camera'])
    shuffled=PairedFrames(args.data,args.images,'val','lite',args.seed,False,mapping)
    seen=[]
    absent_hashes={}
    seconds={'b0':[],'lite':[]}
    measured_frames=0
    names=('a','b','b-shuf')
    with ExitStack() as stack:
        files={name:stack.enter_context(zipfile.ZipFile(args.out/(name+'.npz.tmp'),'w',
               compression=zipfile.ZIP_DEFLATED,compresslevel=2)) for name in names}
        for batch_index,(batch,wrong_batch) in enumerate(zip(prepared_loader(clean,args,0,False),prepared_loader(shuffled,args,0,False))):
            meta=[r['sonar_meta'] for r in batch]
            assert [m['image_id'] for m in meta]==[r['sonar_meta']['image_id'] for r in wrong_batch]
            sonar=stack_inputs(batch,'sonar',device)
            camera=stack_inputs(batch,'camera',device)
            iqm=torch.stack([r['iqm'] for r in batch]).to(device)
            camera_shapes=[r['camera_meta']['img_shape'] for r in batch]
            valid=torch.tensor([r['valid'] for r in batch],device=device,dtype=torch.float32)
            calls={'b0':lambda:base.forward_head(sonar),
                   'lite':lambda:model.forward_detailed(sonar,camera,iqm,camera_shapes,valid)}
            output={}
            for arm in (('b0','lite') if batch_index%2==0 else ('lite','b0')):
                output[arm],duration=timed_forward(calls[arm],device)
                if batch_index:
                    seconds[arm].append(duration)
            if batch_index:
                measured_frames+=len(batch)
            reference=output['b0']
            true=output['lite']
            wrong=fusion_outputs(model,wrong_batch,device)
            absent=fusion_outputs(model,batch,device,omit_rgb=True)
            assert all(torch.equal(p,q) for pp,qq in zip(reference,absent['fused_outs']) for p,q in zip(pp,qq))
            for m,raw in zip(meta,grid_rows(model.sonar.bbox_head,absent['fused_outs'],meta)):
                absent_hashes[str(m['image_id'])]=hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
            for branch in (true,wrong):
                assert all(torch.equal(p,q) for pp,qq in zip(reference[1:],branch['fused_outs'][1:]) for p,q in zip(pp,qq))
            for name,heads in zip(names,(reference,true['fused_outs'],wrong['fused_outs'])):
                rows=grid_rows(base.bbox_head,heads,meta)
                for m,raw in zip(meta,rows):
                    out=io.BytesIO()
                    np.save(out,raw,allow_pickle=False)
                    files[name].writestr(str(m['image_id'])+'.npy',out.getvalue())
            seen.extend({'image_id':m['image_id']} for m in meta)
    assert [s['image_id'] for s in seen]==clean.ids
    for name in names:
        os.replace(args.out/(name+'.npz.tmp'),args.out/(name+'.npz'))
    for name in (*names,'b_no_rgb'):
        binary='a.npz' if name=='b_no_rgb' else name+'.npz'
        entry={'format':'raw-yolox-npz-v1','npz_file':binary,
               'category_ids':list(range(1,11)),'frames':seen,'seed':args.seed}
        if name=='b_no_rgb':
            entry['independent_no_rgb_sha256_by_image_id']=absent_hashes
        json_write(args.out/(name+'.json'),entry)
    json_write(args.out/'export.json',{'frames':len(seen),'paired_frames':len(mapping),
        'same_block_pairs':0,'self_pairs':0,'image_id_to_rgb_donor':mapping,
        'no_rgb_maxabs':0.,'verification':'Exact head outputs for every absent-RGB frame. All frozen tensors checked against their own standalone model.',
        'b0_sha256':file_hash(args.b0),'frozen_camera_sha256':file_hash(args.cam),
        'frozen_camera_all_tensors_identical':True,'frozen_sonar_all_tensors_identical':True,
        'lite_sha256':file_hash(args.lite),
        'parameters':{'b0':sum(p.numel() for p in base.parameters()),
                      'dual_input_lite_total':sum(p.numel() for p in model.parameters()),
                      'image_branch':sum(p.numel() for p in model.camera.parameters()),
                      'dqe':sum(p.numel() for p in model.dqe.parameters()),
                      'cls_gate':sum(p.numel() for p in model.cls_gate.parameters())},
        'forward_timing':{'batch_size':args.batch,'device':torch.cuda.get_device_name(device) if device.type=='cuda' else str(device),
            'measured_frames':measured_frames,'measured_batches':len(seconds['b0']),'warmup_batches_excluded':1,
            'scope':'Synchronized FP32 model forward, alternating arm order; excludes input transfer, CPU IQM, image preprocessing, decode and NMS. Shared host.',
            'seconds_per_batch':seconds,
            'milliseconds_per_frame':{name:sum(times)*1000/measured_frames if measured_frames else None for name,times in seconds.items()}},
        'cache_sha256':{n:file_hash(args.out/(n+'.npz')) for n in names}})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','images','out','b0','lite','cam'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--workers',type=int,default=2)
    export(p.parse_args())
