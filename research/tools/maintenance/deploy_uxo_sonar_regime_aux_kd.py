"""Stage/start/status/collect the authorized isolated A pilot on the existing 5090."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/baselines'))
from deploy_recording_repartition_5090 import bash,CONFIG,HOST
from launch_5090_scheduled import powershell

REMOTE='/root/wzl/uxo-sonar-regime-aux-kd-20261214'
RUN='runs/uxo-sonar-regime-aux-kd'
TASK='UXOSonarRegimeAuxKD20261214'

def stage():
    print(bash(f'''set -euo pipefail
test ! -e {REMOTE}
mkdir -p {REMOTE}
cd {REMOTE}
tar --keep-old-files -xf /mnt/c/Users/Administrator/deployment-inputs.tar
cp /mnt/c/Users/Administrator/run_uxo_sonar_regime_aux_kd_5090.sh tools/baselines/
/root/pby/code/VSFusionDistill/.venv-gpu/bin/python -B - <<'PY'
import json,hashlib
from pathlib import Path
root=Path('.')
data=json.loads((root/'{RUN}/deployment-manifest.json').read_text())
for name,entry in data.items():
    assert 'test' not in Path(name).name.lower()
    p=root/name
    assert p.stat().st_size==entry['bytes'],name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==entry['sha256'],name
print('verified staged files',len(data))
PY
bash -n tools/baselines/run_uxo_sonar_regime_aux_kd_5090.sh
'''))

def start():
    print(powershell(f'''$ErrorActionPreference = 'Stop'
$task = '{TASK}'
if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {{ throw 'Task already exists; inspect rather than restart' }}
$exe = 'C:/Windows/System32/wsl.exe'
$identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $identity -LogonType S4U -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 72) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$action = New-ScheduledTaskAction -Execute $exe -Argument '-d Ubuntu-22.04 -u root -e bash {REMOTE}/tools/baselines/run_uxo_sonar_regime_aux_kd_5090.sh'
Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings | Out-Null
Start-ScheduledTask -TaskName $task
(Get-ScheduledTask -TaskName $task).State
'''))

def status():
    print(bash(f'''cd {REMOTE}
/usr/bin/python3 tools/maintenance/uxo_aux_liveness.py
cat {RUN}/queue-state.json 2>/dev/null || true
tail -n 8 {RUN}/queue.log 2>/dev/null || true
for f in {RUN}/logs/teacher-roi-cache.log {RUN}/logs/preflight-gates.log; do
  if [ -f "$f" ]; then echo "$f"; tail -n 8 "$f"; fi
done
if [ -f {RUN}/a0-seed8/first-update.json ]; then cat {RUN}/a0-seed8/first-update.json; fi
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
'''))

def collect():
    print(bash(f'''cd {REMOTE}
find {RUN} -type f \\( -name '*.json' -o -name '*.log' \\) -print0 | tar --null -T - -czf /mnt/c/Users/Administrator/uxo-aux-kd-metadata-20261214.tgz
'''))
    target=ROOT/RUN/'remote-metadata.tgz'
    subprocess.run(['scp','-F',str(CONFIG),f'{HOST}:./uxo-aux-kd-metadata-20261214.tgz',str(target)],check=True,timeout=180)
    import tarfile
    with tarfile.open(target) as tar:
        tar.extractall(ROOT,filter='data')
    print('metadata collected')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['stage','start','status','collect'])
    globals()[ap.parse_args().command]()
