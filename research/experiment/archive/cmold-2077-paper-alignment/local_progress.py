"""Report actual local visits and checkpoint files, including during desktop chat interruptions."""
from datetime import datetime
from pathlib import Path
import fcntl
import json
import time

HERE=Path(__file__).resolve().parent
WORK=Path.home()/'workspace/data/cmold-2077-paper-alignment'

def snapshot():
    names=['camera']+[f'{arm}-{seed}' for seed in range(5) for arm in ('a','c')]
    done=['finetune']
    active={}
    for name in names:
        if (WORK/name/'complete.json').exists():
            done.append(name)
            continue
        starts=sorted((WORK/name).glob('attempt-*/config.py'))
        if starts:
            out=starts[-1].parent
            orders=out/'orders.jsonl'
            rows=[json.loads(l) for l in orders.read_bytes().splitlines() if l.endswith(b'}')] if orders.exists() else []
            last=rows[-1] if rows else dict(epoch=0,steps=0)
            ckpts=[int(p.stem.split('_')[1]) for p in out.glob('epoch_*.pth')]
            active[name]=dict(attempt=out.name,epochs=last['epoch'],updates=last['steps'],checkpoint_epoch=max(ckpts,default=0))
    with (WORK/'local-run.lock').open() as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            running=False
        except BlockingIOError:
            running=True
    scores=HERE/'results.json'
    accepted=list(json.loads(scores.read_bytes())['endpoints']) if scores.exists() else []
    with (WORK/'local-run.log').open('rb') as log:
        log.seek(max(0,log.seek(0,2)-700))
        tail=log.read().decode(errors='replace').splitlines()[-2:]
    return dict(observed=datetime.now().astimezone().isoformat(timespec='seconds'),host='local WSL Ubuntu-22.04',
        gpu='RTX 5060 Ti',running=running,done=done,active=active,accepted=accepted,fixed=(WORK/'fixed-batch.json').exists(),tail=tail)

if __name__=='__main__':
    while True:
        record=snapshot()
        tmp=HERE/'local-progress.tmp'
        tmp.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
        tmp.replace(HERE/'progress.json')
        if not record['running']:
            break
        time.sleep(45)
