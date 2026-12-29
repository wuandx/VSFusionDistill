"""Read-only A0--A4 monitor: metadata/logs and OS liveness, never model inputs."""
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

ARMS=('A0','A1','A2','A3','A4')
SEEDS=(8,9,10)
LABELS={'A0':'纯声呐','A1':'标签辅助头','A2':'主分支蒸馏','A3':'辅助头蒸馏','A4':'同类错配蒸馏'}
LINE=re.compile(r'\[(A[0-4])/s(\d+)\] ep=(\d+) step=(\d+)/9050 det=([\d.eE+-]+) aux=([\d.eE+-]+) kd=([\d.eE+-]+) ([\d.eE+-]+)s')

def read(path):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}

def log_text(path):
    try:return path.read_text(encoding='utf-8',errors='replace').replace('\x00','')
    except OSError:return ''

def processes():
    found=[]
    try:
        boot=float(next(x.split()[1] for x in Path('/proc/stat').read_text().splitlines() if x.startswith('btime ')))
        ticks=os.sysconf('SC_CLK_TCK')
    except (OSError,StopIteration,AttributeError,ValueError):return found
    for p in Path('/proc').glob('[0-9]*'):
        try:
            args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
            fields=(p/'stat').read_text().rsplit(') ',1)[1].split()
            started=boot+float(fields[19])/ticks
            ppid=int(fields[1])
        except (OSError,ValueError,IndexError):continue
        if any(a.endswith('run_uxo_sonar_regime_aux_kd_queue.py') for a in args):
            found.append({'kind':'queue','pid':int(p.name),'started':started})
        if any(a.endswith('run_uxo_sonar_regime_aux_kd.py') for a in args):
            def arg(flag):
                try:return args[args.index(flag)+1]
                except (ValueError,IndexError):return None
            found.append({'kind':'trainer','arm':arg('--arm'),'seed':arg('--seed'),'pid':int(p.name),'ppid':ppid,'started':started})
    trainer_ids={p['pid'] for p in found if p['kind']=='trainer'}
    return [p for p in found if p.get('ppid') not in trainer_ids]

def gpu():
    try:
        env=dict(os.environ);env['PATH']='/usr/lib/wsl/lib:'+env.get('PATH','')
        r=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],env=env,capture_output=True,text=True,timeout=4)
        name,used,total,util=map(str.strip,r.stdout.splitlines()[0].split(','))
        return {'name':name,'used_mib':float(used),'total_mib':float(total),'util':float(util)}
    except (OSError,ValueError,IndexError,subprocess.TimeoutExpired):return None

def collect(root, proc=None, now=None, gpu_data=None):
    root=Path(root);out=root/'runs/uxo-sonar-regime-aux-kd'
    now=time.time() if now is None else now
    proc=processes() if proc is None else proc
    q=read(out/'queue-state.json');q_live=any(p['kind']=='queue' for p in proc)
    captured=[];views={}
    for seed in SEEDS:
        for arm in ARMS:
            name=f'{arm.lower()}-seed{seed}';ident=f'aux_kd_{arm.lower()}_s{seed}'
            base=out/name;progress=read(base/'progress.json');status=read(base/'status.json')
            config=read(base/'resolved-config.json');entry=q.get('arms',{}).get(name,{})
            validation=read(base/'phase.json')
            live=[p for p in proc if p['kind']=='trainer' and p.get('arm')==arm and str(p.get('seed'))==str(seed)]
            complete=(status.get('updates')==9050 and status.get('epochs_completed')==50 and
                status.get('aux_removal_exact') is True and bool(status.get('raw_sha256')) and
                isinstance(status.get('final_pooled'),dict))
            if complete:phase='completed'
            elif live:phase='training'
            elif status or entry.get('status')=='done':phase='failed'
            elif entry.get('status')=='failed' or (q.get('status')=='failed' and q.get('current')==name):phase='failed'
            elif entry.get('status')=='running':phase='stopped'
            elif q.get('status')=='failed' or (not q_live and q.get('status')=='running'):phase='blocked'
            else:phase='queued'
            mtime=(base/'progress.json').stat().st_mtime if (base/'progress.json').exists() else None
            current_progress=bool(live and max(mtime or 0,validation.get('updated_at',0))>=min(p['started'] for p in live))
            if phase=='training' and not current_progress:phase='starting'
            epoch=50 if complete else progress.get('epoch')
            step=9050 if complete else progress.get('step')
            rows={}
            text=log_text(out/'logs'/f'{name}.log')
            for match in LINE.finditer(text):
                _,_,ep,it,det,aux,dist,seconds=match.groups()
                it=int(it);det,aux,dist,seconds=map(float,(det,aux,dist,seconds))
                if step is not None and it>step:continue
                rows[it]={'iter':it,'epoch':int(ep),'loss':det+.25*aux+.5*dist,
                    'loss_det':det,'loss_aux':aux,'kd/loss_cls':dist,'time':seconds/181}
            rows=[rows[it] for it in sorted(rows)]
            last=rows[-1] if rows else ({'iter':step,'epoch':epoch} if step is not None else {})
            secs=[r['time'] for r in rows[-5:] if math.isfinite(r['time']) and r['time']>0]
            results=[{'epoch':50,'final':True,'metrics':{'pooled':status['final_pooled'],'per_class':{}}}] if complete else []
            error=None
            if phase=='stopped':error='真实训练进程已退出；状态文件仍为 running，等待恢复检查。'
            elif phase=='starting':error='训练进程已启动，等待本次进程的新进度；当前轮次为已有记录。'
            elif phase=='queued':error='等待本批前序实验完成，本机 RTX 5060 Ti 按seed优先串行。'
            elif phase=='blocked':error='队列已中断或失败，尚未启动此组。'
            elif phase=='failed':error='运行失败，队列已停止；保留日志，不按数值错误自动重试。'
            meta={'name':name,'status':phase,'epochs':50,
                'steps_per_epoch':181,'total_updates':9050,'seed':seed,'batch':8,
                'train_images':1445,'val_images':1531,'distillation':arm in ('A2','A3','A4'),
                'checkpoint_selection':'第50轮 actual raw；辅助头在导出时删除','error':error}
            if complete:meta.update(updates=9050,completed_epochs=50)
            if live and validation.get('phase')=='validating':
                meta['error']=f"Val1531 验证 {validation.get('done',0)}/{validation.get('total',1531)}；训练已到末步，尚未验收。"
            raw={'status':meta,'last':last,'rows':rows,'record_count':len(rows),'captured_at':now,
                'log_age':max(0,now-mtime) if mtime else None,'speed':statistics.median(secs) if secs else None,
                'results':results,'logs':text.splitlines()[-30:],'run_path':str(base),
                'log_path':str(out/'logs'/f'{name}.log'),'gpu':gpu_data,
                'final_checkpoint_present':complete,'raw_export_present':complete,
                'config_text':"model=dict(type='StreamYOLOX', camera_head=None, sonar_backbone=dict(widen_factor=0.5))\n"}
            views[ident]={'raw':raw,'arm':arm,'seed':seed,'phase':phase,'process_alive':bool(live),
                'pids':[p['pid'] for p in live],'validation':validation,'progress_written_by_current_run':current_progress}
            captured.append({'id':ident,'name':name,'arm':arm,'seed':seed,'state':phase,'epoch':epoch,
                'updates':step,'process_alive':bool(live),'validation':validation,'final':status.get('final_pooled') if complete else None})
    current=next((r for r in captured if r['name']==q.get('current')),None)
    effective=q.get('status','unknown')
    if effective=='running' and not q_live:effective='stopped'
    return {'observed_at':now,'connected':True,'state':effective,'queue_process_alive':q_live,
        'current':current,'completed':sum(x['state']=='completed' for x in captured),'total':15,
        'groups':captured,'views':views,'gpu':gpu_data,'primary':'A3−A1 · Val1531 mAP@[.5:.95]',
        'recovery_records':len(list((out/'recoveries').glob('*/resume-verification.json'))),
        'test_content_read':False}

if __name__=='__main__':
    import sys
    print(json.dumps(collect(sys.argv[1] if len(sys.argv)>1 else '/mnt/d/agent_workspace/水下/声呐目标检测_workflow',gpu_data=gpu()),ensure_ascii=False))
