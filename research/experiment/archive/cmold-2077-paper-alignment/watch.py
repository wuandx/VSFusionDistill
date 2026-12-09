"""Follow this run until all ten endpoints pass independent local acceptance."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
from remote import HERE, REMOTE, bash
from collect import collect,NAMES

def state():
    script="""from pathlib import Path
import json
root=Path.cwd()
names=['finetune','camera']+[f'{a}-{s}' for s in range(5) for a in ('a','c')]
done=[n for n in names if (root/n/'complete.json').exists()]
active={}
for n in names:
    attempts=sorted((root/n).glob('attempt-*'))
    if not attempts or n in done: continue
    d=attempts[-1];orders=d/'orders.jsonl'
    active[n]=dict(attempt=d.name,epochs=len(orders.read_bytes().splitlines()) if orders.exists() else 0)
logs=[root/'bootstrap.log',root/'students.log']
logs += [p for n in active for p in sorted((root/n).glob('launch-*.log'))[-1:]]
tail={p.relative_to(root).as_posix():p.read_bytes()[-1500:].decode(errors='replace') for p in logs if p.exists()}
print(json.dumps(dict(done=done,active=active,fixed=(root/'fixed-batch.json').exists(),tail=tail)))"""
    return json.loads(bash(f"cd {REMOTE}\npython3 - <<'PY'\n{script}\nPY"))

def main():
    last=None
    while True:
        try:
            progress=state()
            results=json.loads((HERE/'results.json').read_bytes()) if (HERE/'results.json').exists() else {'endpoints':{}}
            for name in progress['done']:
                if name not in results['endpoints']:
                    collect(name)
            if len(progress['done'])==12:
                assert len(json.loads((HERE/'results.json').read_bytes())['pairs'])==5
                print('Ten student endpoints independently verified',flush=True)
                return
            if progress['fixed'] and not (HERE/'evidence/fixed-batch.json').exists():
                from fetch import fetch
                fetch(['fixed-batch.json'])
            stamp=datetime.now().astimezone().isoformat(timespec='seconds')
            tmp=HERE/'progress.tmp'
            tmp.write_text(json.dumps(dict(observed=stamp,**progress),indent=2)+'\n',encoding='utf-8')
            tmp.replace(HERE/'progress.json')
            for filename,tail in progress['tail'].items():
                if 'Traceback (most recent call last):' in tail or any('Error:' in line for line in tail.splitlines()[-1:]):
                    raise RuntimeError(f'{filename}\n{tail}')
            milestone=(progress['done'],[(k,v['epochs']//25) for k,v in progress['active'].items()])
            if milestone!=last:
                print(stamp,progress['done'],progress['active'],flush=True)
                last=milestone
        except (OSError,subprocess.SubprocessError) as exc:
            print('Transient transport or acquisition failure',exc,flush=True)
        time.sleep(45)

if __name__=='__main__':
    main()
