"""Run registered student pairs on the same card with separate output directories."""
import subprocess
import sys
import time
from common import ROOT, save

def main():
    names=[(a,s) for s in range(5) for a in ('a','c')]
    live={}
    while True:
        for key,process in list(live.items()):
            if process.poll() is not None:
                del live[key]
                if process.returncode:
                    raise RuntimeError(f'{key} exited {process.returncode}, see launch log')
        pending=[(a,s) for a,s in names if (a,s) not in live and not (ROOT/f'{a}-{s}'/'complete.json').exists()]
        if not live and not pending:
            print('All ten endpoints produced.',flush=True)
            return
        # Stagger startup until the previous process has allocated its model and first batch.
        started=all(any(d.joinpath('orders.jsonl').exists() for d in sorted((ROOT/f'{a}-{s}').glob('attempt-*'))[-1:]) for a,s in live)
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if started and len(live)<3 and pending and free>=7200:
            arm,seed=pending[0]
            folder=ROOT/f'{arm}-{seed}'
            folder.mkdir(exist_ok=True)
            path=folder/f'launch-{len(list(folder.glob("launch-*")))+1:02d}.log'
            with path.open('xb') as f:
                live[(arm,seed)]=subprocess.Popen([sys.executable,'-B','-u','run.py',arm,str(seed)],stdout=f,stderr=subprocess.STDOUT)
            print('Started',arm,seed,flush=True)
        save(ROOT/'queue-status.json',dict(active=[f'{a}-{s}' for a,s in live],
            complete=[f'{a}-{s}' for a,s in names if (ROOT/f'{a}-{s}'/'complete.json').exists()]))
        time.sleep(20)

if __name__=='__main__':
    main()
