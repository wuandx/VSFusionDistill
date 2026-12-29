"""Train RGBS2K frontends and the unchanged Phase 2.7 two-module detector."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import cv2
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F

from dataset import PairedFrames, keep_batch, read, stack_inputs, targets, worker_init
from da_cmold_models import SingleStreamYOLOX
from da_cmold_phase27 import DACMOLDLiteModel
from run_da_cmold_phase1 import build_sgd_yolox, cosine_lr, set_seed


def file_hash(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _sha(handle)


def _sha(handle):
    digest = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1 << 20), b''):
        digest.update(chunk)
    return digest.hexdigest()


def json_write(path, value):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(tmp, path)


def save_checkpoint(path, value):
    tmp = path.with_suffix('.pth.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def prepared_loader(dataset, args, epoch, shuffle):
    dataset.epoch = epoch
    gen = torch.Generator().manual_seed(args.seed * 1000 + epoch)
    return DataLoader(dataset, batch_size=args.batch, shuffle=shuffle, num_workers=args.workers,
                      worker_init_fn=worker_init, collate_fn=keep_batch, generator=gen,
                      pin_memory=False)


def fusion_outputs(model, batch, device, omit_rgb=False):
    sonar = stack_inputs(batch, 'sonar', device)
    camera = None if omit_rgb else stack_inputs(batch, 'camera', device)
    return model.forward_detailed(
        sonar, camera, torch.stack([r['iqm'] for r in batch]).to(device),
        [r['camera_meta']['img_shape'] for r in batch],
        torch.tensor([r['valid'] for r in batch], device=device, dtype=torch.float32))


def detection_loss(model, batch, device, arm):
    if arm == 'lite':
        output = fusion_outputs(model, batch, device)
        gts = targets(batch, 'sonar', device)
        losses = model.sonar.bbox_head.loss_by_feat(
            *output['fused_outs'], gts, [r['sonar_meta'] for r in batch])
        valid = torch.tensor([r['valid'] for r in batch], device=device, dtype=torch.bool)
        quality = torch.tensor([r['dqe_target'] for r in batch], device=device)
        smooth = F.smooth_l1_loss(output['gate_vis'][valid], quality[valid]) if valid.any() else losses['loss_cls'] * 0
        return losses['loss_cls'] + .5*smooth
    losses = model.loss(stack_inputs(batch, arm, device), targets(batch, arm, device),
                        [r[arm+'_meta'] for r in batch])
    return sum(losses.values())


@torch.inference_mode()
def development_ap(model, ds, args, device):
    from contextlib import redirect_stdout
    import io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from run_da_cmold_phase1 import preds_to_coco
    modality = 'sonar' if args.arm == 'lite' else args.arm
    model.eval()
    preds=[]
    for batch in prepared_loader(ds, args, 0, False):
        metas = [r[modality+'_meta'] for r in batch]
        if args.arm == 'lite':
            heads = fusion_outputs(model, batch, device)['fused_outs']
            found = model.sonar.bbox_head.predict_by_feat(*heads, batch_img_metas=metas, rescale=True)
        else:
            found = model.predict(stack_inputs(batch, modality, device), metas)
        preds.extend(preds_to_coco(found, [m['image_id'] for m in metas]))
    if not preds:
        return {'mAP': 0., 'AP50': 0., 'AP75': 0., 'predictions':0}
    with redirect_stdout(io.StringIO()):
        data = COCO(str(args.data / f'{modality}-val.json'))
        ev = COCOeval(data, data.loadRes(preds), 'bbox')
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return dict(zip(('mAP','AP50','AP75'), map(float, ev.stats[:3])), predictions=len(preds))


def train(args):
    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if device.index is None:
            device=torch.device('cuda',torch.cuda.current_device())
        limit_gib=float(os.environ.get('RGBS2K_GPU_LIMIT_GIB','6.0'))
        total=torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.,limit_gib*(1024**3)/total),device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    path = args.out
    path.mkdir(parents=True,exist_ok=True)
    stamp = {'arm':args.arm,'seed':args.seed,'epochs':args.epochs,'batch':args.batch,
             'freeze_sha256':file_hash(args.data/'freeze.json'),
             'code_sha256':{name:file_hash(Path(__file__).with_name(name)) for name in ('run.py','dataset.py')},
             'labels_sha256':{f.name:file_hash(f) for m in ('sonar','camera')
                             for r in ('train','val') for f in [args.data/f'{m}-{r}.json']},
             'arch':'YOLOX-S','precision':'FP32','image_size':640}
    if args.arm == 'lite':
        stamp['frozen_sonar'] = file_hash(args.b0)
        stamp['frozen_camera'] = file_hash(args.cam)
    else:
        stamp['coco_initialization'] = file_hash(args.init)
        assert stamp['coco_initialization'] == '4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760'
    identity = path/'identity.json'
    if identity.exists() and read(identity) != stamp:
        raise RuntimeError(f'Run identity changed for {path}')
    json_write(identity, stamp)
    final = path/'raw.pth'
    status = path/'complete.json'
    if status.exists():
        assert read(status)['raw_sha256']==file_hash(final)
        return
    ds = PairedFrames(args.data, args.images, 'train', args.arm, args.seed, True)
    val = PairedFrames(args.data, args.images, 'val', args.arm, args.seed, False)
    if args.arm == 'lite':
        model=DACMOLDLiteModel(num_classes=10).to(device)
        model.load_branches(args.b0,args.cam)
        params=model.configure_trainable()
        opt=torch.optim.AdamW(params,lr=.0003,weight_decay=.001)
        lr=.0003
    else:
        model=SingleStreamYOLOX(num_classes=10).to(device)
        model.init_coco_s(args.init)
        params=list(model.parameters())
        lr=.00125
        opt=build_sgd_yolox(model,base_lr=lr,wd=.0005)
    print(f'{args.arm} seed {args.seed}: {len(ds)} train, {len(val)} val, '
          f'{sum(p.numel() for p in params):,} trainable',flush=True)
    epoch, history = 0,[]
    checkpoint=path/'resume.pth'
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        epoch,history=state['epoch'],state['history']
        del state
    steps=math.ceil(len(ds)/args.batch)
    while epoch < args.epochs:
        started=time.monotonic()
        model.set_train_modes() if args.arm=='lite' else model.train()
        total_loss=0.
        for i,batch in enumerate(prepared_loader(ds,args,epoch,True)):
            value=cosine_lr(epoch*steps+i,args.epochs*steps,lr,lr*.05)
            for group in opt.param_groups:
                group['lr']=value
            opt.zero_grad(set_to_none=True)
            loss=detection_loss(model,batch,device,args.arm)
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite loss in {epoch=} {i=}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,5. if args.arm=='lite' else 35.,error_if_nonfinite=True)
            opt.step()
            total_loss+=loss.item()
            if i==0 or (i+1)%50==0:
                json_write(path/'progress.json',{'epoch':epoch+1,'epoch_step':i+1,'epoch_steps':steps,
                           'completed_steps':epoch*steps+i+1,'elapsed_epoch_seconds':time.monotonic()-started,
                           'peak_reserved_mib':torch.cuda.max_memory_reserved(device)/(1024**2) if device.type=='cuda' else None,
                           'latest_loss':loss.item(),'time_unix':time.time()})
        epoch+=1
        row={'epoch':epoch,'updates':epoch*steps,'loss':total_loss/steps,
             'train_seconds':time.monotonic()-started}
        if epoch%10==0 or epoch==args.epochs:
            row['val']=development_ap(model,val,args,device)
        history.append(row)
        print(json.dumps(row),flush=True)
        save_checkpoint(checkpoint,{'epoch':epoch,'history':history,'model':model.state_dict(),
                                    'optimizer':opt.state_dict()})
        json_write(path/'history.json',history)
    save_checkpoint(final,model.state_dict())
    json_write(status,{'raw_sha256':file_hash(final),'epochs':epoch,'updates':steps*epoch,
                       'train_images':len(ds),'val_images':len(val),'trainable_params':sum(p.numel() for p in params),
                       'raw_validation':history[-1]['val'],'freeze_sha256':stamp['freeze_sha256'],
                       'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else str(device)})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=['sonar','camera','lite'])
    for arg in ('data','images','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    for arg in ('init','b0','cam'):
        parser.add_argument('--'+arg,type=Path)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--epochs',type=int,required=True)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--workers',type=int,default=4)
    train(parser.parse_args())
