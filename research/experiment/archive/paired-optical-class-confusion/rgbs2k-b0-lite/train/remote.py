"""5090 transport for this run. Status and collection read only this RGBS2K directory."""

import argparse
import base64
import filecmp
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

HERE=Path(__file__).resolve().parent
BRANCH=HERE.parent
REPO=HERE.parents[4]
REMOTE='/root/wzl/rgbs2k-b0-lite-20261211'
PYTHONPATH=f'{REMOTE}/baseline_modules:/root/wzl/envs/site-packages:/root/wzl/VSFusionDistill'
SSH=['ssh','-T','-F',str(REPO/'tools/maintenance/ssh-5090.conf'),
     '-o','BatchMode=yes','-o','ConnectTimeout=8','5090-training']
COCO='/root/wzl/sonar_s_baseline_4787/assets/checkpoints/yolox_s_coco.pth'


def bash(script):
    encoded=base64.b64encode(script.encode()).decode()
    command=f'wsl -d Ubuntu-22.04 -u root -e bash -lc "echo {encoded} | base64 -d | bash -e"'
    return subprocess.check_output(SSH+[command],timeout=180).decode('utf-8','replace')


def sync():
    # Stage final data independently from large image cache transfers.
    with tempfile.TemporaryFile() as stream:
        with tarfile.open(fileobj=stream,mode='w') as tar:
            for f in HERE.glob('*.py'):
                tar.add(f,arcname='train/'+f.name)
            for f in (BRANCH/'eval').glob('*.py'):
                tar.add(f,arcname='eval/'+f.name)
            if (BRANCH/'stage_handoffs.py').exists():
                tar.add(BRANCH/'stage_handoffs.py',arcname='stage_handoffs.py')
            for name in ('freeze.json','camera-train.json','camera-val.json','sonar-train.json','sonar-val.json','input-hashes.json'):
                tar.add(BRANCH/'data'/name,arcname='data/'+name)
            for name in ('da_cmold_phase27.py','da_cmold_phase25.py','da_cmold_phase2.py','run_da_cmold_phase1.py','da_cmold_models.py'):
                tar.add(REPO/'tools/baselines'/name,arcname='baseline_modules/'+name)
        stream.seek(0)
        subprocess.run(SSH+[f'wsl -d Ubuntu-22.04 -u root -e tar -xf - -C {REMOTE}'],stdin=stream,check=True)
    print(bash(f'cd {REMOTE}; sha256sum data/freeze.json train/*.py'))


def launch(seeds):
    local_hash=hashlib.sha256((BRANCH/'data/freeze.json').read_bytes()).hexdigest()
    print(bash(f"""cd {REMOTE}
test "$(sha256sum data/freeze.json | cut -d' ' -f1)" = {local_hash}
if test -f queue.pid && ps -o args= -p "$(cat queue.pid)" | grep -q '[p]ython3 .*train/queue_runs.py'; then echo active; exit 0; fi
export PYTHONPATH={PYTHONPATH} PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export RGBS2K_GPU_LIMIT_GIB=6 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
nohup nice -n 10 python3 -B -u train/queue_runs.py --root {REMOTE} --coco {COCO} --freeze {local_hash} --seeds {' '.join(map(str,seeds))} --min-free-mib 13312 --max-util 98 --samples 2 >queue.log 2>&1 </dev/null &
echo $! >queue.pid
cat queue.pid"""))


def status():
    print(bash(f"""cd {REMOTE}
date -Iseconds
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader
if test -f queue-status.json; then cat queue-status.json; fi
for fn in runs/camera/progress.json runs/seed-*/b0/progress.json runs/seed-*/lite/progress.json; do if test -f "$fn"; then echo "$fn"; cat "$fn"; fi; done"""))


def replace_local(tmp,target):
    try:
        if target.is_file() and filecmp.cmp(tmp,target,shallow=False):
            return
        for attempt in range(5):
            try:
                os.replace(tmp,target)
                return
            except PermissionError:
                if attempt==4:
                    raise
                time.sleep(.4)
    finally:
        tmp.unlink(missing_ok=True)


def collect(include_predictions):
    # An explicit whitelist limits downloads to manifests and diagnostic predictions.
    base=HERE/'state'
    base.mkdir(exist_ok=True)
    conditions=" -name '*.json' -o -name '*.jsonl'"
    if include_predictions:
        conditions+=" -o -name '*.npz'"
    cmd=f"cd {REMOTE}; for f in queue-status.json events.jsonl; do if test -f \"$f\"; then echo \"$f\"; fi; done; if test -d runs; then find runs -type f \\( {conditions} \\); fi; if test -d stage-reports; then find stage-reports -type f -name '*.md'; fi"
    files=[r.strip() for r in bash(cmd).splitlines() if r.strip()]
    if not files:
        return
    for name in files:
        if Path(name).is_absolute() or '..' in Path(name).parts or not (
            name in ['queue-status.json','events.jsonl'] or name.startswith(('runs/','stage-reports/'))):
            raise ValueError(name)
    with tempfile.TemporaryFile() as stream:
        tar_command='wsl -d Ubuntu-22.04 -u root -e tar -cf - -C '+REMOTE+' '+' '.join(shlex.quote(s) for s in files)
        subprocess.run(SSH+[tar_command],stdout=stream,check=True,timeout=1200 if include_predictions else 180)
        stream.seek(0)
        with tarfile.open(fileobj=stream,mode='r:') as tar:
            for f in tar:
                if f.name not in files or not f.isfile():
                    raise ValueError(f.name)
                target=base/f.name
                target.parent.mkdir(parents=True,exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as output:
                    tmp=Path(output.name)
                    shutil.copyfileobj(tar.extractfile(f),output)
                replace_local(tmp,target)
    print(json.dumps({'files':len(files),'directory':str(base)}),flush=True)


def watch(interval):
    import msvcrt

    base=HERE/'state'
    base.mkdir(exist_ok=True)
    def record(status, **fields):
        info={'time_unix':time.time(),'pid':os.getpid(),'status':status,**fields}
        tmp=base/'watch-status.json.tmp'
        tmp.write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
        replace_local(tmp,base/'watch-status.json')

    with (base/'watch.lock').open('a+b') as lock:
        if lock.tell()==0:
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            print('Watcher already running.',flush=True)
            return 0
        while True:
            try:
                collect(False)
                queue=json.loads((base/'queue-status.json').read_bytes())
                if queue['status']=='all_completed':
                    missing=[name for name in ('runs/scores-three-seeds.json','stage-reports/04-three-seed-review.md')
                             if not (base/name).is_file()]
                    record('failed' if missing else 'completed',queue=queue,missing=missing)
                    return int(bool(missing))
                alive=bash(f'''cd {REMOTE}
if test -f queue.pid && ps -o args= -p "$(cat queue.pid)" | grep -q '[p]ython3 .*train/queue_runs.py'; then echo yes; else echo no; fi''').strip()
                if alive!='yes':
                    # Retrieve the last event once more if the queue exited during this poll.
                    collect(False)
                    queue=json.loads((base/'queue-status.json').read_bytes())
                    if queue['status']=='all_completed':
                        continue
                    tail=bash(f'cd {REMOTE}; tail -c 1800 queue.log')
                    record('failed',queue=queue,detail=tail)
                    return 1
                record('following',queue=queue)
            except (subprocess.SubprocessError,tarfile.ReadError) as exc:
                record('retrying_connection',detail=str(exc))
            except PermissionError as exc:
                record('retrying_local_file',detail=str(exc))
            time.sleep(interval)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['sync','launch','status','collect','predictions','watch'])
    p.add_argument('--seeds',nargs='*',type=int,default=[0,1,2])
    p.add_argument('--interval',type=int,default=90,choices=range(60,121),metavar='60..120')
    args=p.parse_args()
    if args.command=='sync':
        sync()
    elif args.command=='launch':
        launch(args.seeds)
    elif args.command=='status':
        status()
    elif args.command=='watch':
        sys.exit(watch(args.interval))
    else:
        collect(args.command=='predictions')
