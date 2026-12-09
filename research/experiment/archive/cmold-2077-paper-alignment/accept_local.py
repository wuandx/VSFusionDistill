"""Archive a local endpoint and independently score complete Val725."""
from pathlib import Path
import sys
from stage_local import WORK,EV,copy,read,sha
from score import summarize

def accept(name):
    assert name=='camera' or name in {f'{arm}-{s}' for s in range(5) for arm in ('a','c')}
    meta=read(WORK/name/'complete.json')
    raw=Path(meta['weights'])
    attempt=raw.parent.relative_to(WORK)
    assert attempt.parts[0]==name and sha(raw)==meta['raw_sha256']
    assert '5060 Ti' in meta['device']
    files=['config.py','config-check.json','initial.json','orders.jsonl','val/predictions.json',
           'val/metrics.json','val/evaluated-ids.json']
    if name=='camera':
        files.append('loader-verified.json')
        copy(WORK/'source/camera-teacher/data/camera-val-coco.json',EV/'camera-val-coco.json')
    if name.startswith('c-'):
        files.append('kd.jsonl')
    for file in files:
        copy(WORK/attempt/file,EV/attempt/file)
    copy(WORK/name/'complete.json',EV/name/'complete.json')
    results=summarize()
    assert name in results['endpoints']
    print('Verified local endpoint',name,results['endpoints'][name]['scores'],flush=True)

if __name__=='__main__':
    accept(sys.argv[1])
