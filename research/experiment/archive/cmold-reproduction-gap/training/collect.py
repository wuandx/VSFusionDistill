"""Collect only Training/Val725 evidence into a portable archive; read no test data."""
import argparse
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
from zipfile import ZipFile, ZIP_DEFLATED

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path[:0]=[str(ROOT/'tools/maintenance'),str(ROOT/'tools/baselines')]
from deploy_sonar_students_2655 import bash
REMOTE='/root/wzl/cmold-gap-2091'
SOURCE='/root/wzl/sonar-ap50-flyby'


def get(base, names):
    # All names are constructed from fixed arm/epoch labels.
    assert all('..' not in p and ' ' not in p and not p.startswith('/') for p in names)
    packed=b64decode(bash(f"set -eo pipefail; cd {base}; tar -czf - {' '.join(names)} | base64 -w0"))
    with tarfile.open(fileobj=BytesIO(packed),mode='r:gz') as stream:
        assert set(stream.getnames())==set(names)
        return {name:stream.extractfile(name).read() for name in names}


def collect(stage):
    if stage=='threshold':
        data=get(REMOTE,['threshold-results.json','thresholds.log'])
        for name,blob in data.items(): (HERE/name).write_bytes(blob)
        return
    if stage=='deterministic': arms=[f'deterministic-{obj}-{repeat}' for repeat in (1,2) for obj in ('native','eq21','eq21_23')]
    elif stage=='prefix': arms=[f'prefix-{obj}-c-{s}' for s in (0,1) for obj in ('native','eq21','eq21_23')]
    else: arms=[f'full-{obj}-{a}-0' for obj in ('native','eq21_23') for a in ('a','c')]
    entries={}
    for arm in arms:
        names=['complete.json','contract.json','initial.json','objective.json','orders.jsonl','resolved_config.py']
        if '-c-' in arm or stage=='deterministic': names.append('kd.jsonl')
        if stage=='deterministic': names.append('determinism.json')
        epochs=[50,100,150,200] if stage=='full' else [2]
        for e in epochs:
            names.extend([f'monitor_val_actual_raw_epoch{e:03d}/{f}' for f in ('metrics.json','predictions.json')])
        files=get(REMOTE,[f'{arm}/{k}' for k in names])
        info=json.loads(files[arm+'/complete.json'])
        assert info['predictions_sha256']==sha256(files[f'{arm}/monitor_val_actual_raw_epoch{epochs[-1]:03d}/predictions.json']).hexdigest()
        entries.update(files)
    entries.update(get(SOURCE,['sonar-data/sonar-val-coco.json']))
    if stage=='full':
        for a in ('a','c'):
            old=get(SOURCE,[f'seed-0/{a}/train/{f}' for f in ('status.json','resolved_config.py','monitor_val_actual_raw_epoch050/metrics.json','monitor_val_actual_raw_epoch050/predictions.json')])
            entries.update({'historical/'+k:v for k,v in old.items()})
    with ZipFile(HERE/f'{stage}-evidence.zip','w',ZIP_DEFLATED,compresslevel=6) as bundle:
        for p,blob in entries.items():bundle.writestr(p,blob)
    print(stage,'complete arms',len(arms))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prefix','full','deterministic','threshold'])
    collect(parser.parse_args().stage)
