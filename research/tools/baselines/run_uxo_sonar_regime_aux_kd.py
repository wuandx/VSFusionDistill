"""A0--A4: paired auxiliary-head KD pilot. Train/val only, no test access.

Portable isolated deployment; existing research source is imported read-only.
The deterministic fixed-ratio ROI readout equals 3x3 RoIAlign followed by mean
for one GT ROI/image, aligned=True, sampling_ratio=2 (36 bilinear samples).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import random

ROOT = Path(os.environ.get('UXO_A_ROOT', Path(__file__).resolve().parents[2]))
REPO = Path(os.environ.get('UXO_A_REPO', '/root/wzl/compact_camera_m_teacher/source'))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT / 'tools/baselines'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
import run_da_cmold_phase1 as P
import run_uxo_sonar_regime_shift as R

SOURCE = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2'
SPLIT = SOURCE.parent / 'recording-pairs-sonar-regime-20261212'
OUT = ROOT / 'runs/uxo-sonar-regime-aux-kd'
TEACHER = ROOT / 'runs/uxo-sonar-regime-shift/tcam/raw_epoch_9050steps.pth'
INIT = ROOT / 'runs/recording-repartition-5890/assets/yolox_s_coco.pth'
TCAM_SHA = 'fb29b3916d13bae2e75cce416cd112769678170d81bd923ef705c590037d58e5'
INIT_SHA = '4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760'
P.ROOT, P.ORIG_REPO, P.DATA_DIR = ROOT, REPO, SOURCE
R.ROOT, R.ORIG_REPO, R.SOURCE_DIR, R.SPLIT_DIR = ROOT, REPO, SOURCE, SPLIT
STEPS, BATCH = 9050, 8
RUN_FILE = Path(__file__).resolve()

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def tensor_sha(state):
    h = hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def deterministic(seed):
    P.set_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def roi_mean(feat, boxes, stride):
    """Fixed ratio-2 aligned bilinear samples; no CUDA grid_sample/atomic ROI op."""
    n,c,h,w = feat.shape
    assert boxes.shape == (n,4)
    b = boxes.to(dtype=feat.dtype) / stride
    steps = (torch.arange(6, device=feat.device, dtype=feat.dtype) + .5) / 6
    xx = b[:,0,None] - .5 + (b[:,2]-b[:,0])[:,None] * steps
    yy = b[:,1,None] - .5 + (b[:,3]-b[:,1])[:,None] * steps
    xx = xx[:,None,:].expand(-1,6,-1).reshape(n,36).clamp(0,w-1)
    yy = yy[:,:,None].expand(-1,-1,6).reshape(n,36).clamp(0,h-1)
    x0,y0 = xx.floor().long(), yy.floor().long()
    x1,y1 = (x0+1).clamp(max=w-1),(y0+1).clamp(max=h-1)
    dx,dy = xx-x0,yy-y0
    flat = feat.flatten(2)
    result = feat.new_zeros((n,c,36))
    for x,y,weight in [(x0,y0,(1-dx)*(1-dy)),(x1,y0,dx*(1-dy)),
                       (x0,y1,(1-dx)*dy),(x1,y1,dx*dy)]:
        vals = flat.gather(2,(y*w+x)[:,None,:].expand(-1,c,-1))
        result = result + vals * weight[:,None,:]
    return result.mean(2)

def pool_features(feats, boxes):
    return torch.cat([roi_mean(f,boxes,s) for f,s in zip(feats,(8,16,32))],1)

def pool_logits(scores, boxes):
    return torch.stack([roi_mean(f,boxes,s) for f,s in zip(scores,(8,16,32))]).mean(0)

def make_model(seed, aux):
    deterministic(seed)
    model = R.StreamYOLOX('s').cuda()
    model.init_coco(INIT)
    base_hash = tensor_sha(model.state_dict())
    if aux:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed + 120000)
            model.aux = nn.Sequential(nn.Linear(384,128),nn.ReLU(),nn.Linear(128,3)).cuda()
    return model,base_hash

def boxes_labels(batch):
    boxes = torch.as_tensor(np.concatenate(batch['xyxys'],0),device='cuda')
    labels = torch.as_tensor(batch['labels'],dtype=torch.long,device='cuda')
    return boxes,labels

def kd(t,u):
    return 4 * F.kl_div(F.log_softmax(u/2,dim=1), F.softmax(t.detach()/2,dim=1), reduction='batchmean')

def loss_parts(model,batch,arm,targets=None):
    imgs = batch['imgs'].cuda(non_blocking=True)
    boxes,labels = boxes_labels(batch)
    feats = model.extract_feat(imgs)
    outputs = model.bbox_head(feats)
    gt = [P.make_gt_instance(x,y,torch.device('cuda')) for x,y in zip(batch['xyxys'],batch['labels'])]
    losses = model.bbox_head.loss_by_feat(*outputs,gt,batch['metas'])
    det = sum(losses.values())
    aux = det.new_zeros(())
    dist = det.new_zeros(())
    if arm != 'A0':
        auxlog = model.aux(pool_features(feats,boxes))
        aux = F.cross_entropy(auxlog,labels)
        if arm in ('A2','A3','A4'):
            u = pool_logits(outputs[0],boxes) if arm=='A2' else auxlog
            dist = kd(targets,u)
    return det,aux,dist

def records(role):
    assert role in ('train','val')
    return R.load_split_records(role)

def cache():
    OUT.mkdir(parents=True,exist_ok=True)
    assert P.file_sha256(TEACHER)==TCAM_SHA
    deterministic(8)
    recs = records('train')
    teacher = R.StreamYOLOX('m').cuda().eval()
    teacher.load_state_dict(torch.load(TEACHER,map_location='cpu',weights_only=True)['state_dict'])
    teacher.requires_grad_(False)
    ds = P.SingleModalityDataset(recs,'camera',False,use_flip=False)
    dl = DataLoader(ds,batch_size=8,shuffle=False,num_workers=4,collate_fn=P.collate_single)
    logits=[]
    with torch.no_grad():
        for i,b in enumerate(dl):
            x=b['imgs'].cuda(); boxes,_=boxes_labels(b)
            logits.append(pool_logits(teacher.forward_head(x)[0],boxes).cpu())
            if i%30==0: print(f'[cache] batches {i}/{len(dl)}',flush=True)
    logits = torch.cat(logits)
    labels=torch.tensor([r['label'] for r in recs])
    acc=float((logits.argmax(1)==labels).float().mean())
    groups=defaultdict(list)
    for i,r in enumerate(recs): groups[r['category_id']].append(i)
    perm=list(range(len(recs)))
    by_rec=defaultdict(list)
    for i,r in enumerate(recs): by_rec[r['recording']].append(i)
    for cl,indices in groups.items():
        names=sorted({recs[i]['recording'] for i in indices})
        assert len(names)>=2
        for j,name in enumerate(names):
            src=sorted(by_rec[name],key=lambda k:recs[k]['sample_id'])
            dst=sorted(by_rec[names[(j+1)%len(names)]],key=lambda k:recs[k]['sample_id'])
            assert len(src)==len(dst)
            for a,b in zip(src,dst): perm[a]=b
    assert len(set(perm))==len(recs)
    assert all(recs[i]['category_id']==recs[j]['category_id'] and recs[i]['recording']!=recs[j]['recording'] for i,j in enumerate(perm))
    target={'sample_ids':[r['sample_id'] for r in recs], 'logits':logits,'permutation':torch.tensor(perm),'teacher_sha256':TCAM_SHA}
    cp=OUT/'teacher-roi-cache.pt'
    if cp.exists(): raise RuntimeError('Do not overwrite teacher cache')
    torch.save(target,cp)
    summary={'teacher_sha256':TCAM_SHA,'teacher_sha256_after':P.file_sha256(TEACHER),
        'cache_sha256':P.file_sha256(cp),'train_roi_accuracy':acc,'train_pairs':len(recs),
        'entropy_mean':float(torch.distributions.Categorical(logits=logits).entropy().mean()),
        'class_accuracy':{str(c):float((logits[labels==c].argmax(1)==c).float().mean()) for c in range(3)},
        'permutation_kind':'same-class cross-recording cycle; relative-time order; quality not matched',
        'pairing':'published unique-same-class-box proxy, shared instance ID unverified',
        'G2_pass':acc>=.9,'new_test_read':False}
    write(OUT/'teacher-roi-cache-report.json',summary)
    write(OUT/'permutation.json',dict(zip(target['sample_ids'],[target['sample_ids'][i] for i in perm])))
    assert summary['teacher_sha256_after']==TCAM_SHA
    print(json.dumps(summary,indent=2),flush=True)
    if acc<.9: raise RuntimeError('G2 failed: ROI teacher readout accuracy below .90; training blocked')

def get_cache():
    summary=read(OUT/'teacher-roi-cache-report.json')
    assert summary['G2_pass'] and summary['teacher_sha256_after']==TCAM_SHA
    assert P.file_sha256(OUT/'teacher-roi-cache.pt')==summary['cache_sha256']
    return torch.load(OUT/'teacher-roi-cache.pt',map_location='cpu',weights_only=True)

def gates():
    deterministic(8)
    recs,va=records('train'),records('val')
    assert len(recs)==1445 and len(va)==1531
    assert not ({r['recording'] for r in recs}&{r['recording'] for r in va})
    assert not ({r['sample_id'] for r in recs}&{r['sample_id'] for r in va})
    assert P.file_sha256(INIT)==INIT_SHA
    cached=get_cache()
    assert cached['sample_ids']==[r['sample_id'] for r in recs]
    ds=P.SingleModalityDataset(recs,'sonar',True,seed=8,use_flip=True)
    b=P.collate_single([ds[i] for i in range(8)])
    t=cached['logits'][:8].cuda()
    basehashes={}; auxhashes={}; norms={}; identities={}
    # Every arm is independently recreated from the same seed, not from a trained B0.
    for arm in ('A0','A1','A2','A3','A4'):
        model,basehash=make_model(8,arm!='A0');basehashes[arm]=basehash
        if arm!='A0': auxhashes[arm]=tensor_sha(model.aux.state_dict())
        model.eval()
        with torch.no_grad():
            pred=model.forward_head(b['imgs'].cuda())
            identities[arm]=tensor_sha({str(i)+'-'+str(j):x for i,part in enumerate(pred) for j,x in enumerate(part)})
        model.train()
        tt=cached['logits'][cached['permutation'][:8]].cuda() if arm=='A4' else t
        det,aux,dist=loss_parts(model,b,arm,tt)
        assert torch.isfinite(det+.25*aux+.5*dist)
        if arm in ('A2','A3','A4'):
            (.5*dist).backward(retain_graph=True)
            shared=sum(float(p.grad.square().sum()) for n,p in model.named_parameters() if p.grad is not None and n.startswith(('backbone.','neck.')))**.5
            head=sum(float(p.grad.square().sum()) for n,p in model.named_parameters() if p.grad is not None and n.startswith('bbox_head.'))**.5
            assert shared>0
            if arm!='A2': assert head==0
            else: assert head>0
            norms[arm]={'shared':shared,'head':head}
        model.zero_grad(set_to_none=True)
        (det+.25*aux+.5*dist).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        del model
        torch.cuda.empty_cache()
    assert len(set(basehashes.values()))==1 and len(set(auxhashes.values()))==1
    assert len(set(identities.values()))==1
    # Compare fixed-ratio ROI readout to trusted torchvision CPU RoIAlign reference.
    from torchvision.ops import roi_align
    f=torch.randn(2,3,20,20,device='cpu',requires_grad=True)
    boxes=torch.tensor([[2.,3.,18.,19.],[0.,0.,12.,14.]])
    expected=roi_align(f,[z[None,:] for z in boxes],(3,3),sampling_ratio=2,aligned=True).mean((2,3))
    got=roi_mean(f,boxes,1)
    roi_error=float((expected-got).abs().max());assert roi_error<1e-5
    # CUDA gather backward must repeat bit-for-bit under strict deterministic algorithms.
    grads=[]
    for _ in range(2):
        x=torch.arange(2*3*20*20,device='cuda',dtype=torch.float32).reshape(2,3,20,20).requires_grad_()
        roi_mean(x,boxes.cuda(),1).sum().backward();grads.append(x.grad.clone())
    assert torch.equal(*grads)
    repeats=[]
    for _ in range(2):
        model,_=make_model(8,True);model.train()
        opt=P.build_sgd_yolox(model,base_lr=.00125,wd=.0005)
        for _ in range(2):
            det,aux,dist=loss_parts(model,b,'A3',t)
            opt.zero_grad(set_to_none=True);(det+.25*aux+.5*dist).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),35);opt.step()
        repeats.append(tensor_sha(model.state_dict()));del model
    assert repeats[0]==repeats[1]
    report={'passed':True,'base_initial_hashes':basehashes,'aux_initial_hashes':auxhashes,
        'raw_detection_initial_hashes':identities,'kd_gradient_norms':norms,
        'roi_reference_max_abs_error':roi_error,'roi_cuda_backward_repeat_equal':True,
        'two_update_determinism_hashes':repeats,
        'deterministic_strict':True,'teacher_sha256':P.file_sha256(TEACHER),
        'pairing_scope':'published pairing proxy; no formal shared-instance claim',
        'quality_matched_permutation':False,'new_test_read':False}
    assert report['teacher_sha256']==TCAM_SHA
    write(OUT/'gates.json',report)
    print(json.dumps(report,indent=2),flush=True)

def train(arm,seed):
    assert arm in ('A0','A1','A2','A3','A4') and seed in (8,9,10)
    gate=read(OUT/'gates.json');assert gate['passed'] and gate['teacher_sha256']==TCAM_SHA
    assert P.file_sha256(TEACHER)==TCAM_SHA and P.file_sha256(INIT)==INIT_SHA
    cached=get_cache()
    directory=OUT/f'{arm.lower()}-seed{seed}'
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'status.json').exists(): raise RuntimeError('Completed arm must not be overwritten')
    recs,va=records('train'),records('val')
    assert cached['sample_ids']==[r['sample_id'] for r in recs]
    index={s:i for i,s in enumerate(cached['sample_ids'])}
    vals=cached['logits'][cached['permutation']] if arm=='A4' else cached['logits']
    model,initial_hash=make_model(seed,arm!='A0')
    auxhash=tensor_sha(model.aux.state_dict()) if arm!='A0' else None
    opt=P.build_sgd_yolox(model,base_lr=.00125,wd=.0005)
    ds=P.SingleModalityDataset(recs,'sonar',True,seed=seed,use_flip=True,
        img_cache=P.preload_image_bytes(recs,['sonar_path']))
    epoch,step=0,0
    last=directory/'last_full.pth'
    history=[]
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=True)
        assert state['arm']==arm and state['seed']==seed and state['cache_sha256']==P.file_sha256(OUT/'teacher-roi-cache.pt')
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        epoch,step=state['epoch'],state['step'];history=state['history']
        if 'rng' in state:
            torch.set_rng_state(state['rng']['torch'])
            torch.cuda.set_rng_state_all(state['rng']['cuda'])
            random.setstate(state['rng']['python'])
            nr=state['rng']['numpy']
            np.random.set_state((nr[0],np.asarray(nr[1],dtype=np.uint32),nr[2],nr[3],nr[4]))
        elif step != STEPS:
            raise RuntimeError('Legacy checkpoint has no RNG state; only terminal evaluation recovery is allowed')
    config={'arm':arm,'seed':seed,'updates':STEPS,'train_pairs':1445,'val_pairs':1531,
        'teacher_sha256':TCAM_SHA,'init_sha256':INIT_SHA,'base_initial_tensor_sha256':initial_hash,
        'aux_initial_tensor_sha256':auxhash,'cache_sha256':P.file_sha256(OUT/'teacher-roi-cache.pt'),
        'code_sha256':P.file_sha256(RUN_FILE),'deterministic':True,'device':torch.cuda.get_device_name(),
        'pairing_scope':'published unique-same-class-box proxy','permutation_quality_matched':False,
            'test_content_read':False,'validation_batch':16,'validation_workers':0,'validation_pin_memory':False,
        'training_device':read(directory/'recovery-origin.json').get('training_device') if (directory/'recovery-origin.json').exists() else torch.cuda.get_device_name()}
    write(directory/'resolved-config.json',config)
    t0=time.time()
    while step<STEPS:
        ds.epoch=epoch
        gen=torch.Generator().manual_seed(seed*1000+epoch)
        dl=DataLoader(ds,batch_size=BATCH,shuffle=True,num_workers=4,pin_memory=True,
            collate_fn=P.collate_single,generator=gen)
        model.train();sums=np.zeros(3);batches=0;ep_t=time.time()
        for b in dl:
            lr=P.cosine_lr(step,STEPS,.00125,.0000625)
            for group in opt.param_groups:group['lr']=lr
            targets=vals[[index[m['sample_id']] for m in b['metas']]].cuda()
            det,aux,dist=loss_parts(model,b,arm,targets)
            loss=det+.25*aux+.5*dist
            if not torch.isfinite(loss):raise RuntimeError(f'nonfinite at step {step}')
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),35)
            opt.step();step+=1;batches+=1
            sums+=np.array([det.item(),aux.item(),dist.item()])
            if step==1:
                write(directory/'first-update.json',{'step':1,'loss':loss.item(),
                    'after_update_tensor_sha256':tensor_sha(model.state_dict()),'initial_base_sha256':initial_hash,
                    'timestamp':time.strftime('%Y-%m-%d %H:%M:%S'),'gpu':torch.cuda.get_device_name()})
                print(f'[{arm}/s{seed}] first optimizer update completed loss={loss.item():.6f}',flush=True)
            if step>=STEPS:break
        epoch+=1
        row={'epoch':epoch,'step':step,'loss_det':float(sums[0]/batches),
            'loss_aux':float(sums[1]/batches),'loss_kd':float(sums[2]/batches), 'seconds':time.time()-ep_t}
        history.append(row);write(directory/'progress.json',{**row,'elapsed_seconds':time.time()-t0})
        print(f'[{arm}/s{seed}] ep={epoch} step={step}/{STEPS} det={row["loss_det"]:.5f} aux={row["loss_aux"]:.5f} kd={row["loss_kd"]:.5f} {row["seconds"]:.1f}s',flush=True)
        if epoch%5==0 or step==STEPS:
            torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'step':step,
                'history':history,'arm':arm,'seed':seed,'cache_sha256':config['cache_sha256'],
                'rng':{'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),'python':random.getstate(),
                       'numpy':(np.random.get_state()[0],np.random.get_state()[1].tolist(),*np.random.get_state()[2:])}},last)
    # Aux removal is actual deletion, verified on eval batch before export.
    model.eval();probe=P.collate_single([ds[i] for i in range(2)])
    with torch.no_grad(): before=model.forward_head(probe['imgs'].cuda())
    if hasattr(model,'aux'):del model.aux
    with torch.no_grad(): after=model.forward_head(probe['imgs'].cuda())
    assert all(torch.equal(a,b) for aa,bb in zip(before,after) for a,b in zip(aa,bb))
    del before,after,probe,opt
    torch.cuda.empty_cache()
    raw=directory/'raw_epoch_9050steps.pth'
    if raw.exists():
        previous=torch.load(raw,map_location='cpu',weights_only=True)
        assert previous['updates']==step and tensor_sha(previous['state_dict'])==tensor_sha(model.state_dict())
        del previous
    else:
        torch.save({'state_dict':model.state_dict(),'updates':step},raw)
    gt=R.build_gt_coco(va,'sonar')
    write(directory/'phase.json',{'phase':'validating','done':0,'total':len(va),'updated_at':time.time()})
    dsval=P.SingleModalityDataset(va,modality='sonar',train=False,fixed_level='d0',use_deg_aug=False,use_flip=False)
    preds=[]
    with torch.no_grad():
        for b in DataLoader(dsval,batch_size=16,shuffle=False,num_workers=0,pin_memory=False,collate_fn=P.collate_single):
            outs=model.predict(b['imgs'].cuda(),b['metas'],rescale=True)
            preds.extend(P.preds_to_coco(outs,[m['image_id'] for m in b['metas']]))
            done=min(len(va),read(directory/'phase.json')['done']+len(b['metas']))
            write(directory/'phase.json',{'phase':'validating','done':done,'total':len(va),'updated_at':time.time()})
            if done%200==0: print(f'[validation] {done}/{len(va)}',flush=True)
    metrics=P.coco_eval(gt,preds)
    write(directory/'val1531_d0_predictions.json',preds)
    status={**config,'updates':step,'raw_sha256':P.file_sha256(raw),'epochs_completed':epoch,
        'final_pooled':metrics,'final_fixed_op':R.fixed_op_metrics(R.gt_xyxy_map(va,'sonar'),preds),
        'teacher_sha256_after':P.file_sha256(TEACHER),'aux_removal_exact':True,
        'elapsed_seconds':time.time()-t0,'history':history}
    assert status['teacher_sha256_after']==TCAM_SHA
    write(directory/'status.json',status)
    write(directory/'phase.json',{'phase':'completed','done':len(va),'total':len(va),'updated_at':time.time()})
    print(json.dumps(metrics),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['cache','gates','train'])
    ap.add_argument('--arm',choices=['A0','A1','A2','A3','A4']);ap.add_argument('--seed',type=int)
    a=ap.parse_args()
    if a.command=='cache':cache()
    elif a.command=='gates':gates()
    else:train(a.arm,a.seed)
