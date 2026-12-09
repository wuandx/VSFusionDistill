"""Use the existing 5090 WSL connection and a persistent per-wave task."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0]=[str(ROOT/'tools/maintenance'),str(ROOT/'tools/baselines')]
from deploy_sonar_students_2655 import bash, install, powershell, sha

REMOTE='/root/wzl/cmold-gap-2091'

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('install','prefix','native','eq21_23','status'))
    args=parser.parse_args()
    if args.command=='install':
        payload={key:HERE/key for key in ('protocol.md','train.py','launch.sh')}
        checks='\n'.join(f'test "$(sha256sum {key} | cut -d " " -f1)" = {sha(path)}' for key,path in payload.items())
        install(payload, f'mkdir {REMOTE}\ncd {REMOTE}\ntar --no-same-owner -xf "$incoming"\n{checks}\nbash -n launch.sh')
    elif args.command=='status':
        print(bash(f'cd {REMOTE}; nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader; for f in *-launch.log; do echo "$f"; tail -2 "$f"; done; for f in prefix-*.log full-*.log; do if test -f "$f"; then echo "$f"; tail -1 "$f" | cut -c1-450; fi; done'))
    else:
        name='CMOLDGap2091'+args.command
        prior='UXOSonarAP50Flyby'
        print(powershell(f"""$ErrorActionPreference = 'Stop'
$previous = Get-ScheduledTask -TaskName '{prior}'
$act = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {REMOTE}/launch.sh {args.command}'
if (Get-ScheduledTask -TaskName '{name}' -ErrorAction SilentlyContinue) {{ throw 'Task already exists' }}
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 2)
Register-ScheduledTask -TaskName '{name}' -Principal $previous.Principal -Action $act -Settings $settings | Out-Null
Start-ScheduledTask -TaskName '{name}'
(Get-ScheduledTask -TaskName '{name}').State
"""))
