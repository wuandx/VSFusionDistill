"""Collect result artifacts and verify the retained remote weights by SHA-256."""
import json
from pathlib import PurePosixPath
import subprocess
import sys
from remote import HERE, REMOTE, bash
from fetch import fetch

NAMES=['finetune','camera',*(f'{a}-{s}' for s in range(5) for a in ('a','c'))]

def remote_meta(path):
    return json.loads(bash(f'cat {REMOTE}/{path}'))

def collect(name):
    assert name in NAMES
    local=HERE/'evidence'
    meta=remote_meta(name+'/complete.json')
    weight=PurePosixPath(meta['weights'])
    folder=weight.parent.relative_to(REMOTE)
    assert folder.parts[0]==name and folder.name.startswith('attempt-') and weight.name=='raw.pth'
    assert bash(f'sha256sum {weight}').split()[0]==meta['raw_sha256']
    bash(f'cd {REMOTE}\nsource env.sh\npython3 -B check_config.py {name}')
    names=['config.py','config-check.json','initial.json','orders.jsonl','val/predictions.json','val/metrics.json','val/evaluated-ids.json']
    if name=='finetune':
        names+=['before-val/predictions.json','before-val/metrics.json','before-val/evaluated-ids.json','loader-verified.json']
    if name=='camera':
        bash(f'cd {REMOTE}\nsource env.sh\npython3 -B audit_single.py camera\ncp -n /root/wzl/sonar-ap50-flyby/camera-teacher/data/camera-val-coco.json camera-val-coco.json')
        fetch(['camera-val-coco.json'])
        names+=['loader-verified.json']
    if name.startswith('c-'):
        names.append('kd.jsonl')
    if name.startswith(('a-','c-')) and not (local/'fixed-batch.json').exists():
        fetch(['fixed-batch.json'])
    fetch([str(folder/path) for path in names]+[name+'/complete.json'])
    subprocess.run(['uv','run','--offline','--isolated','--with','pycocotools==2.0.11','python','-B',
                    str(HERE/'score.py')],check=True)

if __name__=='__main__':
    for name in sys.argv[1:]:
        collect(name)
