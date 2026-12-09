"""Use the project's existing 5090 transport, isolated under /root/wzl."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path[:0] = [str(PROJECT/'tools/maintenance'),str(PROJECT/'tools/baselines')]
from deploy_sonar_students_2655 import install, bash
REMOTE = '/root/wzl/cmold-2077-paper-alignment'
CORE = HERE.parent/'sonar-human-pseudo-kd/train2091-core86'

def main():
    action,*args = sys.argv[1:]
    if action == 'install':
        artifacts = {n:HERE/n for n in ('protocol.md','common.py','prepare.py','run.py','env.sh')}
        artifacts.update({'core.pth':CORE/'evidence/initial/raw.pth',
            'merged.json':CORE/'random-review/train-core-and-pseudo.coco.json',
            'comparison.json':CORE/'random-review/comparison.json','quality-ledger.json':CORE/'random-review/quality-ledger.json'})
        install(artifacts,f'mkdir {REMOTE}\ntar --no-same-owner -xf "$incoming" -C {REMOTE}')
    elif action == 'sync':
        install({n:HERE/n for n in args}, f'tar --no-same-owner -xf "$incoming" -C {REMOTE}')
    elif action == 'bash':
        print(bash(f'cd {REMOTE}\nsource env.sh\n'+args[0]))
    else:
        raise ValueError(action)

if __name__=='__main__':
    main()
