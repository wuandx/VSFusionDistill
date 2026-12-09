"""Schedule the factorial arms with a persistent lock and isolated attempts."""
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
NAMES = [f'{loss}-{arm}-{seed}' for seed in (0,1)
         for pair in (('native','eq21'),('eq23','eq21_23'))
         for arm in ('a','c') for loss in pair]
RESERVE_MIB = 2048
ARM_MIB = 5250


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def locked(path):
    if not path.is_file():
        return False
    with path.open('r+') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def verify_retry(folder, latest):
    for prior in folder.glob('attempt-*'):
        if prior == latest or not prior.is_dir():
            continue
        for tail in ('initial.json','orders.jsonl','kd.jsonl'):
            earlier, current = prior/tail, latest/tail
            if earlier.exists():
                fragment = earlier.read_bytes()
                if tail.endswith('.jsonl') and not fragment.endswith(b'\n'):
                    fragment = fragment[:fragment.rfind(b'\n')+1]
                assert current.read_bytes().startswith(fragment), (folder,tail,'nonidentical retry')
        for old in prior.glob('monitor_val_actual_raw_epoch*/predictions.json'):
            relative = old.relative_to(prior)
            # An interrupted write may be an incomplete JSON. Compare complete evaluations only.
            if old.with_name('metrics.json').is_file():
                assert old.read_bytes() == (latest/relative).read_bytes(), (folder,relative)


def accept(folder, latest):
    complete = read(latest/'complete.json')
    execution = read(latest/'execution.json')
    assert complete['updates'] == 52400 and execution['strict'] and execution['cudnn_deterministic']
    assert not execution['benchmark'] and execution['cublas_workspace'] == ':4096:8'
    assert complete['last_lr'] == .0000625
    for node in (50,100,150,200):
        val = latest/f'monitor_val_actual_raw_epoch{node:03d}'
        assert read(val/'metrics.json')['counts']['images'] == 725
        assert (val/'predictions.json').is_file()
    order = (latest/'orders.jsonl').read_bytes()
    rows = [json.loads(row) for row in order.splitlines()]
    assert [row['epoch'] for row in rows] == list(range(1,201))
    assert all(row['count']==2091 for row in rows)
    if complete['arm']=='c':
        assert len((latest/'kd.jsonl').read_bytes().splitlines()) == 200
    verify_retry(folder,latest)
    return dict(attempt=latest.name, final_raw_sha256=complete['live_raw_sha256'],
                seed=complete['seed'], initial=read(latest/'initial.json')['student_sha256'],
                order=sha256(order).hexdigest(), teacher=complete['teacher_sha256'],
                mAP=complete['pooled']['mAP'])


def main():
    with (ROOT/'queue.lock').open('a') as queue_lock:
        fcntl.flock(queue_lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze = read(ROOT/'preflight.json')
        for name,digest in freeze['files'].items():
            assert sha256((ROOT/name).read_bytes()).hexdigest()==digest
        running, failures, done = {}, {}, {}
        initial_and_order = {}
        for name in NAMES:
            folder = ROOT/name
            folder.mkdir(exist_ok=True)
            target=folder/'protocol.md'
            if not target.exists():
                target.symlink_to(ROOT/'protocol.md')
            assert target.resolve()==ROOT/'protocol.md'

        while len(failures)+len(done) < len(NAMES):
            for name,proc in list(running.items()):
                if proc.poll() is not None:
                    del running[name]
            slots, starting = 0, 0
            pending = []
            for name in NAMES:
                if name in done or name in failures:
                    continue
                folder=ROOT/name
                attempts=sorted(p for p in folder.glob('attempt-*') if p.is_dir())
                latest=attempts[-1] if attempts else None
                if name in running or locked(folder/'worker.lock'):
                    slots += 1
                    if latest is None or not (latest/'initial.json').is_file():
                        starting += 1
                    continue
                if latest and (latest/'complete.json').is_file():
                    try:
                        record=accept(folder,latest)
                        group=(record['initial'],record['order'])
                        assert initial_and_order.setdefault(record['seed'],group)==group
                        if name.split('-')[1]=='c':
                            assert record['teacher']==freeze['teacher_sha256']
                        write(folder/'accepted.json',record)
                        done[name]=record
                    except (KeyError,ValueError,OSError,AssertionError) as err:
                        failures[name]=f'endpoint verification: {err!r}'
                else:
                    # A failure before the worker creates its directory also counts.
                    logs = sorted(folder.glob('launch-*.log'))
                    attempt_count=max(len(logs),len(attempts))
                    if attempt_count>=2:
                        failures[name]='two incomplete attempts; inspect per-attempt logs'
                    else:
                        pending.append((name,attempt_count+1))
            free = int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free',
                       '--format=csv,noheader,nounits'],text=True).strip())
            write(ROOT/'queue-status.json',dict(unix=time.time(),total=16,complete=done,failures=failures,
                  active=[name for name in NAMES if name in running or locked(ROOT/name/'worker.lock')],
                  free_mib=free))
            if pending and slots < 4 and free >= RESERVE_MIB + ARM_MIB*(1+starting):
                name,n=pending[0]
                objective,arm,seed=name.split('-')
                log=ROOT/name/f'launch-{n:02d}.log'
                with log.open('xb') as f:
                    running[name]=subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'worker.py'),
                            arm,objective,seed,str(n)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
                print('launched',name,n,flush=True)
            if len(done)+len(failures)<len(NAMES):
                time.sleep(15)
        if failures:
            raise RuntimeError(failures)
        write(ROOT/'queue-complete.json',done)
        print('all 16 matched arms completed',flush=True)


if __name__=='__main__':
    main()
