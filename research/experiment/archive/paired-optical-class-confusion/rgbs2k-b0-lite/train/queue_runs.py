"""Run frozen RGBS2K stages, resuming completed epochs after a restart."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def report(path, **kwargs):
    event={'time_unix':time.time(), **kwargs}
    with (path/'events.jsonl').open('a', encoding='utf-8') as file:
        file.write(json.dumps(event)+'\n')
    tmp=path/'queue-status.tmp'
    tmp.write_text(json.dumps(event,indent=2)+'\n',encoding='utf-8')
    os.replace(tmp,path/'queue-status.json')
    print(json.dumps(event),flush=True)


def wait_for_gpu(root, stage, free_mib, max_util, samples):
    consecutive=0
    while consecutive<samples:
        output=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu',
            '--format=csv,noheader,nounits'],text=True).splitlines()[0]
        free,util=map(int,output.split(','))
        free_gb=shutil.disk_usage(root).free//(1024**3)
        if free>=free_mib and util<=max_util and free_gb>=12:
            consecutive+=1
        else:
            consecutive=0
        report(root,stage=stage,status='waiting_for_capacity',free_mib=free,util_pct=util,
               free_disk_gib=free_gb,consecutive=consecutive,required=samples)
        if consecutive<samples:
            time.sleep(30)


def run(args):
    root=args.root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    inputs=root/'data'
    images=root/'images'
    programs=root/'train'
    results=root/'runs'
    results.mkdir(exist_ok=True)
    def verify_freeze():
        if hashlib.sha256((inputs/'freeze.json').read_bytes()).hexdigest()!=args.freeze:
            raise ValueError('Unexpected data freeze')
    verify_freeze()
    common=['--data',str(inputs),'--images',str(images)]
    python=[sys.executable, '-B','-u']
    def handoff():
        script=root/'stage_handoffs.py'
        while not script.is_file():
            report(root,status='awaiting_stage_handoff_program')
            time.sleep(20)
        subprocess.run(python+[str(script),'--root',str(root)],check=True)
    def train(arm,seed,folder,epochs,extra):
        return (f'{arm}-s{seed}',folder/'complete.json',
                python+[str(programs/'run.py'),arm,'--seed',str(seed),'--epochs',str(epochs),
                        '--workers',str(args.workers),'--out',str(folder),*common,*extra])
    cam=results/'camera'
    tasks=[train('camera',0,cam,50,['--init',str(args.coco)])]
    if args.skip_camera:
        tasks=[]
    for s in args.seeds:
        base=results/f'seed-{s}'/'b0'
        lite=base.parent/'lite'
        pred=base.parent/'export'
        tasks.append(train('sonar',s,base,50,['--init',str(args.coco)]))
        tasks.append(train('lite',s,lite,20,['--b0',str(base/'raw.pth'),'--cam',str(cam/'raw.pth')]))
        tasks.append((f'export-s{s}',pred/'export.json',
               python+[str(programs/'export.py'),'--seed',str(s),'--out',str(pred),
                       '--b0',str(base/'raw.pth'),'--lite',str(lite/'raw.pth'),'--cam',str(cam/'raw.pth'),*common]))
    for stage,done,command in tasks:
        verify_freeze()
        if done.exists():
            report(root,stage=stage,status='previously_completed',result=str(done))
            handoff()
            continue
        for attempt in range(3):
            wait_for_gpu(root,stage,args.min_free_mib,args.max_util,args.samples)
            report(root,stage=stage,status='starting',attempt=attempt+1,command=command)
            log=root/(stage+'.log')
            with log.open('ab') as stream:
                proc=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
                report(root,stage=stage,status='running',pid=proc.pid,log=str(log))
                code=proc.wait()
            if code==0 and done.exists():
                report(root,stage=stage,status='stage_completed',result=str(done))
                handoff()
                break
            tail=log.read_bytes()[-5000:].decode('utf-8','replace')
            memory_failure=('out of memory' in tail.lower()) or code in (137,-9)
            report(root,stage=stage,status='failed',attempt=attempt+1,exit_code=code,oom=memory_failure,tail=tail[-1400:])
            if not memory_failure or attempt==2:
                raise RuntimeError(f'{stage} failed, see {log}')
            time.sleep(120)
    report(root,status='all_completed',seeds=args.seeds)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--coco',type=Path,required=True)
    p.add_argument('--freeze',required=True)
    p.add_argument('--seeds',nargs='*',type=int,default=[0,1,2])
    p.add_argument('--skip-camera',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--min-free-mib',type=int,default=10500)
    p.add_argument('--max-util',type=int,default=25)
    p.add_argument('--samples',type=int,default=3)
    run(p.parse_args())
