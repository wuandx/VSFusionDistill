"""Audit package deployment and collect compressed per-rank CPU evidence."""
import argparse
from base64 import b64decode
import hashlib
import json
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT/'tools/maintenance'), str(ROOT/'tools/baselines')]
from deploy_sonar_students_2655 import bash, install

REMOTE = '/root/wzl/cmold-single-loss-training-ranks'
ENV = '''export PYTHONPATH="/root/wzl/cmold-gap-2091:/root/wzl/sonar-ap50-flyby/scripts:/root/wzl/sonar-students-2655/tools/baselines:/root/wzl/sonar-teacher-cmold-2655/tools/baselines:/root/wzl/workflow_baselines/source:/root/wzl/envs/site-packages:/root/wzl/camera-coverage/tools/baselines"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1'''


def deploy():
    files = {name:HERE/name for name in ('probe.py','protocol.md')}
    verify = '\n'.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {name}' for name,p in files.items())
    if bash(f'test -d {REMOTE} && echo existing || echo new').strip() == 'new':
        install(files,f'mkdir {REMOTE}\ncd {REMOTE}\ntar --no-same-owner -xf "$incoming"')
    elif bash(f'sha256sum {REMOTE}/probe.py').split()[0] != hashlib.sha256(files['probe.py'].read_bytes()).hexdigest():
        install({'probe.py':files['probe.py']}, f'''cd {REMOTE}
flock -n watch.lock true
cp --no-clobber probe.py "probe-before-$(sha256sum probe.py | cut -d' ' -f1).py"
tar --no-same-owner -xf "$incoming"''')
    print(bash(f"""set -eu
cd {REMOTE}
sha256sum -c <<'EOF'
{verify}
EOF
{ENV}
if ! flock -n watch.lock true; then echo 'watching'; exit 0; fi
setsid -f /usr/bin/python3 -B -u probe.py >> watch.log 2>&1 < /dev/null
echo 'CPU process started'"""))


def collect():
    index = bash(f'cd {REMOTE}\nsha256sum *.summary.json *.json.gz 2>/dev/null || true')
    for row in index.strip().splitlines():
        digest, name = row.split()
        assert re.fullmatch(r'(native|eq21|eq23|eq21_23)-c-[01]-e(050|200)-attempt-\d+\.(summary\.json|json\.gz)', name)
        dest = HERE/name
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
            continue
        content = b64decode(bash(f'base64 -w0 {REMOTE}/{name}'))
        assert hashlib.sha256(content).hexdigest() == digest
        temp = dest.with_name(dest.name + '.part')
        temp.write_bytes(content)
        temp.replace(dest)
        print(name,flush=True)
    remote = bash(f'cd {REMOTE}\ntest ! -f status.json || cat status.json').strip()
    if remote:
        state = json.loads(remote)
        (HERE/'status.json').write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
        verify_receipts(state)
        print('verified',len(state['verified']),'errors',list(state['errors']))
    from report import render
    from actual_directions import write_report
    write_report()
    return render()


def verify_receipts(status):
    output = HERE/'accepted-identity.json'
    receipts = json.loads(output.read_bytes()) if output.is_file() else {}
    for key,item in status['verified'].items():
        if not item['accepted_attempt'] or key in receipts:
            continue
        assert re.fullmatch(r'(native|eq21|eq23|eq21_23)-c-[01]-e(050|200)-attempt-\d+',key)
        path = HERE/(key+'.summary.json')
        if not path.is_file():
            continue
        h = json.loads(path.read_bytes())['header']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['summary_sha256']
        armroot='/root/wzl/cmold-single-loss-2091/'+h['arm']
        accepted=json.loads(bash(f'cat {armroot}/accepted.json'))
        assert accepted['attempt']==h['attempt'] and accepted['initial']==h['initial'] and accepted['teacher']==h['teacher_sha256']
        trial=f"{armroot}/{h['attempt']}"
        epoch=h['epoch']
        expected=[h['checkpoint_sha256'],h['monitor_metrics_sha256']]
        files=f'{trial}/epoch_{epoch}.pth {trial}/monitor_val_actual_raw_epoch{epoch:03d}/metrics.json'
        actual=[line.split()[0] for line in bash(f'sha256sum {files}').splitlines()]
        assert actual==expected
        receipts[key]=dict(accepted=accepted,checkpoint_sha256=actual[0],monitor_metrics_sha256=actual[1])
    temp=output.with_suffix('.part')
    temp.write_text(json.dumps(receipts,indent=2)+'\n',encoding='utf-8')
    temp.replace(output)


def watch():
    rounds=0
    while True:
        try:
            n = collect()
            if n==16:
                state = json.loads((HERE/'status.json').read_bytes())
                if len(state['verified'])==16 and all(item['accepted_attempt'] for item in state['verified'].values()):
                    break
            if rounds%10==0 and bash(f'cd {REMOTE}\nif flock -n watch.lock true; then echo idle; else echo running; fi').strip()=='idle':
                deploy()
            rounds+=1
        except Exception as exc:
            print('collection retry after',repr(exc),flush=True)
        time.sleep(90)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['deploy','collect','status','watch'])
    action = parser.parse_args().action
    if action == 'deploy':
        deploy()
    elif action == 'collect':
        collect()
    elif action == 'watch':
        watch()
    else:
        print(bash(f'cd {REMOTE}\ntail -18 watch.log\nls -1 *.summary.json *.error.json 2>/dev/null || true'))
