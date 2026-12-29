"""RGBS50 frozen train/validation only. Run from tools/baselines under WSL."""
import argparse, contextlib, fcntl, json, logging, os, sys, time, traceback
from pathlib import Path
import cv2
import torch
from mmengine.logging import MMLogger
from marine_debris_c2kd.train import Config, fit, export_detector, file_sha, model_sha
from marine_debris_c2kd.model import LitterDetector
from marine_debris_c2kd.evaluation import load_detector, write_json
from marine_debris_c2kd.data import LitterPairs
from . import dual

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT/'DataSet/sources/rgbs50'
OUT = ROOT/'runs/rgbs50-c2kd'
COCO = ROOT/'runs/recording-repartition-5890/assets/yolox_s_coco.pth'
BASE = '4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760'
FREEZE = '0780044b00f1c018f074630a765b64b40ecfd71b142de0ba15c374bb8192ef19'
SEEDS = (11,23,37)
JOBS = [('teacher','A0',0)] + [(f'{a}-s{s}',a,s) for s in SEEDS for a in ('A0','M1','M3','M4')]
EXTRA = {'teacher-M':'m','M4-M-s11':'m','teacher-L':'l','M4-L-s11':'l'}
JOBS[5:5] = [(tag,'A0' if tag.startswith('teacher') else 'M4',
               0 if tag.startswith('teacher') else 11) for tag in EXTRA]
WEIGHTS = {
    'm': ('yolox_m_coco_backbone_neck.pth','eaab1cad97fa5f3b404db01e75e7cd7931b6d81a21b4c0fbee7be4eefea11488'),
    'l': ('yolox_l_coco.pth','d3bd2b23e4cd178bfcc756df67e0d0949f3d77e0a73482f6da694c580ed54da1')}

def init_path(role,seed,scale):
    suffix = '-'+scale if role=='optical' and scale!='s' else ''
    return OUT/'init'/f'{role}{seed}{suffix}.pt'

def read(path):
    return json.loads(path.read_text())

def prepare():
    if file_sha(DATA/'freeze.json') != FREEZE or file_sha(COCO) != BASE:
        raise ValueError('freeze or COCO weights changed')
    info=read(DATA/'freeze.json')
    for name in ('train','val','train-camera','val-camera'):
        if file_sha(DATA/(name+'.jsonl')) != info['files'][name]['sha256']:
            raise ValueError(name)
    classes=tuple(info['classes'])
    state=torch.load(COCO,map_location='cpu',weights_only=True)['state_dict']
    (OUT/'init').mkdir(exist_ok=True)
    for seed,scale in [(s,'s') for s in (0,*SEEDS)]+[(0,'m'),(0,'l')]:
        digest=BASE
        if scale!='s':
            filename,digest=WEIGHTS[scale]
            source=ROOT/'assets/checkpoints'/filename
            if file_sha(source)!=digest:
                raise ValueError(source)
            state=torch.load(source,map_location='cpu',weights_only=True)['state_dict']
        role='sonar' if seed else 'optical'
        path=init_path(role,seed,scale)
        torch.manual_seed(seed)
        net=LitterDetector(classes,scale)
        for key in ('backbone','neck'):
            getattr(net,key).load_state_dict({k.split('.',1)[1]:v for k,v in state.items()
                                             if k.startswith(key+'.')},strict=True)
        meta=dict(role=role,coco_sha256=digest,seed=seed,config=dict(input_format='bgr255'))
        if not path.exists():
            export_detector(net,path,meta)
        restored,saved=load_detector(path)
        if saved!=meta or model_sha(restored)!=model_sha(net):
            raise ValueError(path)
        del net, restored
    return classes

def smoke(classes):
    data=LitterPairs(DATA/'train.jsonl',classes,input_format='bgr255')
    ids=[next(i for i,r in enumerate(data.rows) if r['paired'] and
              r['sonar']['objects'][0]['category']==c) for c in classes]
    ids.append(next(i for i,r in enumerate(data.rows) if not r['paired']))
    batch=[data[i] for i in ids]
    s,t=[load_detector(OUT/'init'/name,'cuda:0')[0] for name in ('sonar11.pt','optical0.pt')]
    s.bf16=t.bf16=True
    dual.attach(s,11011)
    dual.attach(t,22011)
    loss,kd,stats=dual.objective(s,t,batch,.5)
    if not stats['passed'] or not torch.isfinite(loss):
        raise RuntimeError(stats)
    grads=torch.autograd.grad(kd,[s.proxy[-1].weight,t.proxy[-1].weight],retain_graph=True)
    stats['kd_norms']=[g.norm().item() for g in grads]
    loss.backward()
    stats['peak_mib']=torch.cuda.max_memory_allocated()/2**20
    if not all(0<x<float('inf') for x in stats['kd_norms']) or any(
            not torch.isfinite(p.grad).all() for m in (s,t) for p in m.parameters() if p.grad is not None):
        raise RuntimeError(stats)
    print(stats)
    write_json(OUT/'smoke.json',dict(freeze=FREEZE,indices=ids,**stats))

def queue(classes):
    import gc, ctypes
    os.environ["RGBS50_GUARD_FILE"]=str(OUT/"guard.json")
    os.environ.setdefault("RGBS50_WORKER_CAP","2")
    done={}
    pending=[x[0] for x in JOBS]
    def record(status,**kw):
        write_json(OUT/'queue.json',dict(status=status,pid=os.getpid(),time=time.time(),
            freeze=FREEZE,completed=done,pending=pending,**kw))
    try:
        for tag,arm,seed in JOBS:
            gc.collect()
            ctypes.CDLL("libc.so.6").malloc_trim(0)
            pending.pop(0)
            record('running',current=tag)
            folder=OUT/tag
            role='sonar' if seed else 'optical'
            suffix='.jsonl' if seed else '-camera.jsonl'
            scale=EXTRA.get(tag,'s')
            initial=init_path(role,seed,scale)
            source=OUT/('teacher' if scale=='s' else 'teacher-'+scale.upper())
            cfg=Config(arm,classes,640,20,8,seed,.00125,input_format='bgr255',
                       flip=True,bf16=True,workers=4)
            with (OUT/(tag+'.log')).open('a',buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                if not (folder/'summary.json').exists():
                    print('Loader worker cap:',os.getenv('RGBS50_WORKER_CAP','default'),flush=True)
                    if (folder/'history.json').exists() and not (folder/'last.pt').exists():
                        raise RuntimeError('history exists but checkpoint missing: '+tag)
                    fit(cfg,DATA/('train'+suffix),DATA/('val'+suffix),folder,
                        optical=source/'optical.pt' if arm!='A0' else None,
                        initial=initial,device='cuda:0',resume=folder.exists(),role=role,eval_batch=8,live=True)
                result=read(folder/'summary.json')
                if (result['updates']!=(47560 if seed else 30840) or
                    file_sha(folder/(role+'.pt'))!=result['export_sha256'] or
                    result['initial']!=model_sha(load_detector(initial)[0]) or
                    (arm!='A0' and result['teacher_start']!=read(source/'summary.json')['state_sha256']) or
                    (arm in ('M3','M4') and result['teacher_start']==result['teacher_end'])):
                    raise ValueError('run validation failed '+tag)
                done[tag]=result['primary']['mAP']
                if tag in EXTRA and seed:
                    write_json(OUT/'scale-comparison.json',{
                        k:dict(teacher=done['teacher-'+v.upper()],student=done[k],
                               vs_a0_pp=100*(done[k]-done['A0-s11']),
                               vs_m4_s_pp=100*(done[k]-done['M4-s11']))
                        for k,v in EXTRA.items() if k.startswith('M4') and k in done})
            torch.cuda.empty_cache()
        diffs={a+'-'+b:[100*(done[f'{a}-s{s}']-done[f'{b}-s{s}']) for s in SEEDS]
               for a,b in [('M1','A0'),('M3','A0'),('M4','A0'),('M4','M3')]}
        main=diffs['M4-A0']
        record('completed',delta_pp=diffs,confirm=sum(main)/3>=1 and sum(x>0 for x in main)>=2)
    except BaseException:
        record('failed',current=tag,error=traceback.format_exc())
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    # This WSL environment has CPU-only MMCV NMS. Keep detector inference on CUDA.
    LitterDetector.cpu_nms = True
    MMLogger.get_current_instance().setLevel(logging.WARNING)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        classes=prepare()
        if args.train:
            if read(OUT/'smoke.json')['freeze']!=FREEZE:
                raise RuntimeError('run smoke first')
            queue(classes)
        else:
            smoke(classes)
