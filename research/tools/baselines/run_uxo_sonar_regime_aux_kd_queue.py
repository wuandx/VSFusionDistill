"""Persistent, fail-closed serial pilot queue, with cache and gates before SGD."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT = Path(os.environ['UXO_A_ROOT'])
OUT = ROOT/'runs/uxo-sonar-regime-aux-kd'
RUNNER = ROOT/'tools/baselines/run_uxo_sonar_regime_aux_kd.py'

def write(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)

def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    statepath=OUT/'queue-state.json'
    state=json.loads(statepath.read_text()) if statepath.exists() else {'arms':{},'started':time.strftime('%Y-%m-%d %H:%M:%S')}
    def run(name,args):
        state['current']=name;state['status']='running';write(statepath,state)
        with (OUT/'logs'/f'{name}.log').open('a',encoding='utf-8') as f:
            rc=subprocess.call([sys.executable,'-u',str(RUNNER),*args],stdout=f,stderr=subprocess.STDOUT)
        if rc:
            state['status']='failed';state['failure']={'stage':name,'exit_code':rc};write(statepath,state)
            raise RuntimeError(f'{name} failed, queue stopped (rc={rc})')
    if not (OUT/'teacher-roi-cache.pt').exists():run('teacher-roi-cache',['cache'])
    run('preflight-gates',['gates'])
    for seed in (8,9,10):
        for arm in ('A0','A1','A2','A3','A4'):
            name=f'{arm.lower()}-seed{seed}';entry=state['arms'].setdefault(name,{})
            status=OUT/name/'status.json'
            if status.exists():
                s=json.loads(status.read_text())
                assert s['updates']==9050 and s['deterministic'] and s['aux_removal_exact']
                entry['status']='done';write(statepath,state);continue
            if (OUT/'queue-stop.txt').exists() and name in (OUT/'queue-stop.txt').read_text().splitlines():
                raise RuntimeError('Explicit stop list: refusing to silently omit an arm')
            entry.update(status='running',started=time.strftime('%Y-%m-%d %H:%M:%S'));write(statepath,state)
            print(f'[queue] start {name}',flush=True)
            run(name,['train','--arm',arm,'--seed',str(seed)])
            s=json.loads(status.read_text())
            assert s['updates']==9050 and s['deterministic'] and s['teacher_sha256_after']==s['teacher_sha256']
            entry.update(status='done',finished=time.strftime('%Y-%m-%d %H:%M:%S'),metrics=s['final_pooled'])
            write(statepath,state);print(f'[queue] completed {name}',flush=True)
    state['status']='completed';state['current']=None;write(statepath,state)

if __name__=='__main__':main()
