"""Follow the two local queues and collect and independently score each completed experiment."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from collect import HERE,ROOT,REMOTE,bash,collect

REP=HERE.parent/'representation'
PY='/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python'
ARMS=[f'full-{o}-{a}-0' for o in ('native','eq21_23') for a in ('a','c')]
PROBE=r"""
import json,pathlib
p=pathlib.Path('/root/wzl/cmold-gap-2091')
groups={}
for name in ('full-native-a-0','full-native-c-0','full-eq21_23-a-0','full-eq21_23-c-0',*(f'deterministic-{o}-{i}' for i in (1,2) for o in ('native','eq21','eq21_23'))):
    folder=p/name
    order=folder/'orders.jsonl'
    epochs=len(order.read_text().splitlines()) if order.is_file() else 0
    marks={}
    for f in folder.glob('monitor_val_actual_raw_epoch*/metrics.json'):
        try:
            marks[f.parent.name[-3:]]=json.loads(f.read_bytes())['pooled']['mAP']
        except ValueError: pass
    log=p/(name+'.log')
    errors=''
    if log.is_file():
        with log.open('rb') as s:
            s.seek(max(0,log.stat().st_size-2200))
            tail=s.read().decode(errors='replace')
        if 'Traceback (most recent call last)' in tail or 'Error:' in tail or 'OutOfMemoryError' in tail:
            errors=tail.splitlines()[-1][-700:]
    last=(folder/('determinism.json' if name.startswith('deterministic-') else 'complete.json')).is_file()
    groups[name]=dict(epochs=epochs,checked=marks,complete=last,error=errors)
print(json.dumps(groups))
"""
LOCAL=r"""
import json,pathlib,subprocess
p=pathlib.Path.home()/'workspace/data/cmold-gap-raw-fan-384'
out={}
for f in p.glob('*-?-?'):
    if f.is_dir():
        order=f/'orders.txt'
        out[f.name]=dict(epochs=len(order.read_text().splitlines()) if order.exists() else 0,
                        complete=(f/'complete.json').is_file())
print(json.dumps(dict(groups=out,service=subprocess.run(['systemctl','--user','show','cmold-gap-raw-fan-384.service','-p','Result','-p','ActiveState','--value'],text=True,capture_output=True).stdout.strip())))
"""


def local_python(script):
    subprocess.run(['wsl.exe','-d','Ubuntu-22.04','-e',PY,'-B',str(script.relative_to(ROOT)).replace('\\','/')],
                   cwd=ROOT,check=True)
def main():
    last=None
    while True:
        try:
            remote=json.loads(bash("python3 - <<'PY'\n"+PROBE+"\nPY"))
            local=json.loads(subprocess.check_output(['wsl.exe','-d','Ubuntu-22.04','-e','python3','-c',LOCAL],text=True))
        except (subprocess.SubprocessError,ValueError) as exc:
            print('Progress query failed; will retry:',type(exc).__name__,flush=True)
            time.sleep(50)
            continue
        snap=dict(time=datetime.now(timezone.utc).isoformat(),remote=remote,local=local)
        tmp=HERE/'progress.tmp'
        tmp.write_text(json.dumps(snap,indent=2)+'\n')
        tmp.replace(HERE/'progress.json')
        failures={n:r['error'] for n,r in remote.items() if r['error']}
        if failures or ('failed' in local['service'] and not all(v['complete'] for v in local['groups'].values())):
            raise RuntimeError((failures,local['service']))
        # Expose a new event only when a scored milestone or an endpoint arrives.
        events=(sum(r['complete'] for r in local['groups'].values()),tuple((n,tuple(r['checked']),r['complete']) for n,r in remote.items() if r['checked'] or r['complete']))
        if events!=last:
            print(snap['time'],'local endpoints',events[0],'remote milestones',events[1],flush=True)
            last=events
        if len(local['groups'])==8 and all(r['complete'] for r in local['groups'].values()) and not (REP/'training-results.json').exists():
            local_python(REP/'collect_training.py')
        for stage,names in [('full',ARMS),('deterministic',[n for n in remote if n.startswith('deterministic-')])]:
            if all(remote[name]['complete'] for name in names) and not (HERE/f'{stage}-results.json').exists():
                collect(stage)
                subprocess.run(['wsl.exe','-d','Ubuntu-22.04','-e',PY,'-B',str((HERE/'verify.py').relative_to(ROOT)).replace('\\','/'),stage],cwd=ROOT,check=True)
        if all(p.exists() for p in (HERE/'full-results.json',HERE/'deterministic-results.json',REP/'training-results.json')):
            print('All three experiments collected and independently scored.',flush=True)
            return
        time.sleep(50)

if __name__=='__main__':main()
