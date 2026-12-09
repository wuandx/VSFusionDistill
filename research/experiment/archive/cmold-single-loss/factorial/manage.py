"""Install, preflight, submit or collect the isolated experiment on the established 5090."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT/'tools/maintenance'),str(ROOT/'tools/baselines')]
from deploy_sonar_students_2655 import CONFIG, HOST, bash, powershell

REMOTE = '/root/wzl/cmold-single-loss-2091'
TASK = 'CMOLDSingleLoss2091Deterministic'
FILES = ('protocol.md','worker.py','schedule_arms.py','preflight.py','run.sh')


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def install():
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload,mode='w:gz') as t:
        for name in FILES:
            t.add(HERE/name,arcname=name)
    # Stream over stdin directly into the specified WSL directory.
    setup = f'test ! -e {REMOTE}/queue.log && mkdir -p {REMOTE} && cd {REMOTE} && base64 -d | tar -xzf -'
    subprocess.run(['ssh','-T','-F',str(CONFIG),HOST,
                    f'wsl -d Ubuntu-22.04 -u root -e bash -c "{setup}"'],
                   input=base64.b64encode(payload.getvalue())+b'\n',check=True,timeout=90)
    hashes = '\n'.join(f'{digest((HERE/n).read_bytes())}  {n}' for n in FILES)
    print(bash(f"cd {REMOTE}\nsha256sum -c <<'EOF'\n{hashes}\nEOF\nbash -n run.sh\nbash run.sh preflight"))
    evidence=json.loads(bash(f'cat {REMOTE}/preflight.json'))
    (HERE/'preflight.json').write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8')


def start():
    print(powershell(f"""$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$task=Get-ScheduledTask -TaskName '{TASK}' -ErrorAction SilentlyContinue
if ($null -eq $task) {{
  $principal=(Get-ScheduledTask -TaskName 'UXOSonarAP50Flyby').Principal
  $action=New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {REMOTE}/run.sh queue'
  $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 8) -MultipleInstances IgnoreNew
  Register-ScheduledTask -TaskName '{TASK}' -Principal $principal -Action $action -Settings $settings | Out-Null
}}
$task=Get-ScheduledTask -TaskName '{TASK}'
if ($task.Actions.Arguments -ne '-d Ubuntu-22.04 -u root -e bash {REMOTE}/run.sh queue') {{ throw 'scheduled action mismatch' }}
if ($task.State -ne 'Running') {{ Start-ScheduledTask -TaskName '{TASK}' }}
(Get-ScheduledTask -TaskName '{TASK}').State
"""))


def status():
    script="""from pathlib import Path
import json
root=Path.cwd()
j=json.loads((root/'queue-status.json').read_bytes()) if (root/'queue-status.json').exists() else {}
for name in j.get('active',[]):
    attempts=sorted((root/name).glob('attempt-*'))
    if not attempts: continue
    d=attempts[-1]
    orders=d/'orders.jsonl'
    init=d/'initial.json'
    logs=sorted((root/name).glob('launch-*.log'))
    j.setdefault('progress',{})[name]={'attempt':d.name,
        'complete_epochs':len(orders.read_bytes().splitlines()) if orders.exists() else 0,
        'initialized':json.loads(init.read_bytes()) if init.exists() else None,
        'log_tail':logs[-1].read_bytes()[-260:].decode(errors='replace') if logs else ''}
print(json.dumps(j))
"""
    result=json.loads(bash(f"cd {REMOTE}\npython3 - <<'PY'\n{script}\nPY"))
    (HERE/'progress.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('install','start','status'))
    args=p.parse_args()
    {'install':install,'start':start,'status':status}[args.action]()
