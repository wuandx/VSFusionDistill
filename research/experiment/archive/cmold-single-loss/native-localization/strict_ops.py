"""Install, start or collect the independent Val725 replays on the existing workstation."""
import argparse
from base64 import b64decode
import hashlib
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path[:0]=[str(ROOT/'tools/maintenance'),str(ROOT/'tools/baselines')]
from deploy_sonar_students_2655 import bash,install

REMOTE='/root/wzl/cmold-native-localization/strict-v1'
FILES=('probe.py','score.py','strict.py','protocol.md','strict-protocol.md')
ENV='''export PYTHONPATH="/root/wzl/sonar-ap50-flyby/scripts:/root/wzl/sonar-students-2655/tools/baselines:/root/wzl/sonar-teacher-cmold-2655/tools/baselines:/root/wzl/workflow_baselines/source:/root/wzl/envs/site-packages:/root/wzl/camera-coverage/tools/baselines"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True'''


def setup():
    payload={n:HERE/n for n in FILES}
    check='\n'.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {n}' for n,p in payload.items())
    fresh=bash(f"test ! -d {REMOTE} && echo new || echo existing").strip()=='new'
    if fresh:
        install(payload,f'mkdir {REMOTE}\ncd {REMOTE}\ntar --no-same-owner -xf "$incoming"')
    print(bash(f"cd {REMOTE}\nsha256sum -c <<'EOF'\n{check}\nEOF"))


def start():
    print(bash(f"""cd {REMOTE}
{ENV}
if ! flock -n watch.lock true; then echo 'already running'; exit 0; fi
if test -s strict-seed-0/cuda/verified.json && test -s strict-seed-1/cuda/verified.json; then echo 'finished'; exit 0; fi
setsid -f /usr/bin/python3 -B -u strict.py --watch >> watch.log 2>&1 < /dev/null
sleep 2
if flock -n watch.lock true; then tail -30 watch.log; exit 1; fi
echo 'watching accepted endpoints'"""))


def collect():
    for seed in (0,1):
        for device in ('cpu','cuda'):
            rel=f'strict-seed-{seed}/{device}'
            if bash(f'test -s {REMOTE}/{rel}/verified.json && echo ready || echo pending').strip()!='ready':
                continue
            dest=HERE/rel
            dest.mkdir(parents=True,exist_ok=True)
            names=['verified.json',f'seed-{seed}-evidence.zip',f'seed-{seed}-results.json']
            for name in names:
                remote=f'{REMOTE}/{rel}/{name}'
                expect=bash(f'sha256sum {remote}').split()[0]
                local=dest/name
                if local.exists() and hashlib.sha256(local.read_bytes()).hexdigest()==expect:
                    continue
                blob=b64decode(bash(f'base64 -w0 {remote}'))
                assert hashlib.sha256(blob).hexdigest()==expect
                tmp=local.with_suffix('.tmp')
                tmp.write_bytes(blob)
                tmp.replace(local)
            print(rel,json.loads((dest/'verified.json').read_bytes())['effects_mAP_pp'])


def watch():
    while True:
        try:
            collect()
            receipts=list(HERE.glob('strict-seed-*/*/verified.json'))
            if any(not json.loads(p.read_bytes())['score_parity'] for p in receipts):
                print('Endpoint parity needs review',flush=True)
                return
            if len(receipts)==4:
                return
            state=bash(f'cd {REMOTE}\nif flock -n watch.lock true; then echo idle; else echo running; fi')
            if state.strip()=='idle':
                start()
        except Exception as exc:
            print('Retrying endpoint collection after',repr(exc),flush=True)
        time.sleep(120)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=('install','start','status','collect','watch'))
    cmd=p.parse_args().command
    if cmd=='install':setup()
    elif cmd=='start':start()
    elif cmd=='collect':collect()
    elif cmd=='watch':watch()
    else:print(bash(f'cd {REMOTE}\nif flock -n watch.lock true; then echo idle; else echo watching; fi\ntail -10 watch.log'))
