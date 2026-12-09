"""Collect the first four arms at fixed epochs 50 and 100 without touching the training queue."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import time
from zipfile import ZIP_DEFLATED, ZipFile

from pycocotools.coco import COCO
from collect import KEYS, dump, fetch, score
from manage import HERE, REMOTE, bash


FIRST=('native-a-0','eq21-a-0','native-c-0','eq21-c-0')
LOSSES=('native','eq21','eq23','eq21_23')
REMOTE_PROBE="""
import json,hashlib
from pathlib import Path
base=Path.cwd()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=base/'preflight.json'
fr=json.loads(f.read_bytes())
data=Path('/root/wzl/sonar-ap50-flyby/sonar-data')
ledger=data/'files-sha256.json'
assert fr['ledgers']['sonar']==sha(ledger)
gt=data/'sonar-val-coco.json'
assert json.loads(ledger.read_bytes())[gt.name]==sha(gt)
out={}
if not all(next((base/n).glob(f'attempt-*/monitor_val_actual_raw_epoch{EPOCH:03d}/metrics.json'),None) for n in NAMES):
    print(json.dumps(dict(gt_sha256=sha(gt),arms={})))
    raise SystemExit(0)
for n in NAMES:
    folder=base/n
    for trial in sorted(folder.glob('attempt-*'),reverse=True):
        eval_dir=trial/f'monitor_val_actual_raw_epoch{EPOCH:03d}'
        pred=eval_dir/'predictions.json'
        metrics=eval_dir/'metrics.json'
        orders=trial/'orders.jsonl'
        checkpoint=trial/f'epoch_{EPOCH}.pth'
        if not (pred.is_file() and metrics.is_file() and orders.is_file() and checkpoint.is_file()):continue
        order_lines=orders.read_bytes().splitlines()
        if len(order_lines)<EPOCH:continue
        prefix=order_lines[:EPOCH]
        assert [json.loads(x)['count'] for x in prefix]==[2091]*EPOCH
        assert [json.loads(x)['epoch'] for x in prefix]==list(range(1,EPOCH+1))
        c=json.loads((trial/'contract.json').read_bytes())
        assert c['ledgers']==fr['ledgers'] and c['split_sha256']==fr['split_sha256']
        if n.split('-')[1]=='c':assert c['teacher_sha256']==fr['teacher_sha256']
        out[n]=dict(attempt=trial.name,init=json.loads((trial/'initial.json').read_bytes())['student_sha256'],
                     order_prefix_sha256=hashlib.sha256(b'\\n'.join(prefix)+b'\\n').hexdigest(),
                     predictions_sha256=sha(pred),metrics_sha256=sha(metrics),checkpoint_sha256=sha(checkpoint))
        if n.split('-')[1]=='c':
            kd=[json.loads(line) for line in (trial/'kd.jsonl').read_bytes().splitlines()[:EPOCH]]
            assert [x['epoch'] for x in kd]==list(range(1,EPOCH+1))
            out[n].update(active_last=kd[-1]['active'],images_last=kd[-1]['images'],
                          active_cumulative=sum(x['active'] for x in kd),images_cumulative=2091*EPOCH)
        break
print(json.dumps(dict(gt_sha256=sha(gt),arms=out)))
"""


def collect_milestone(epoch, full_seed=None):
    seed=0 if full_seed is None else full_seed
    losses=('native','eq21') if full_seed is None else LOSSES
    names=FIRST if full_seed is None else tuple(f'{loss}-{arm}-{seed}' for loss in losses for arm in ('a','c'))
    tag=f'first-wave-epoch{epoch:03d}' if full_seed is None else f'seed-{seed}-epoch{epoch:03d}'
    pack=HERE/(tag+'.zip')
    output=HERE/(tag+'.json')
    if output.exists():
        assert sha256(pack.read_bytes()).hexdigest()==json.loads(output.read_bytes())['zip_sha256']
        return True
    code=f'NAMES={names!r}\nEPOCH={epoch}\n'+REMOTE_PROBE
    probe=json.loads(bash(f"cd {REMOTE}\npython3 - <<'PY'\n{code}\nPY"))
    descriptors=probe['arms']
    if set(descriptors)!=set(names):
        return False
    assert len({d['init'] for d in descriptors.values()})==len({d['order_prefix_sha256'] for d in descriptors.values()})==1
    gt_name='sonar-val-coco.json'
    bundle=fetch('/root/wzl/sonar-ap50-flyby/sonar-data',[gt_name])
    assert sha256(bundle[gt_name]).hexdigest()==probe['gt_sha256']
    gt=COCO()
    gt.dataset=json.loads(bundle[gt_name])
    with redirect_stdout(StringIO()):
        gt.createIndex()
    assert len(gt.imgs)==len(gt.anns)==725
    get_path=f'monitor_val_actual_raw_epoch{epoch:03d}'
    for arm in names:
        desc=descriptors[arm]
        as_files=fetch(f"{REMOTE}/{arm}/{desc['attempt']}/{get_path}",['predictions.json','metrics.json'])
        for name,b in as_files.items():
            assert sha256(b).hexdigest()==desc[Path(name).stem+'_sha256']
            bundle[arm+'/'+name]=b
        original=json.loads(as_files['metrics.json'])
        preds=json.loads(as_files['predictions.json'])
        actual=score(gt,preds)
        error=max(abs(original['pooled'][k]-v) for k,v in actual.items())
        assert error<1e-9 and original['counts']['images']==original['counts']['gt']==725
        desc.update(pooled=actual,max_abs_error=error,predictions=len(preds))
    contrasts={}
    for loss in losses:
        a,c=(descriptors[f'{loss}-{arm}-{seed}']['pooled'] for arm in ('a','c'))
        contrasts[loss]={k:100*(c[k]-a[k]) if min(c[k],a[k])>=0 else None for k in KEYS}
    if full_seed is not None:
        contrasts['interaction']={k:None if any(contrasts[v][k] is None for v in LOSSES) else
                contrasts['eq21_23'][k]-contrasts['eq21'][k]-contrasts['eq23'][k]+contrasts['native'][k] for k in KEYS}
    tmp=pack.with_suffix('.partial')
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for name,blob in bundle.items():
            z.writestr(name,blob)
    with ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(pack)
    dump(output,dict(epoch=epoch,updates=262*epoch,gt_sha256=probe['gt_sha256'],
                     arms=descriptors,contrasts_pp=contrasts,zip_sha256=sha256(pack.read_bytes()).hexdigest()))
    print(tag,'verified',{loss:v['mAP'] for loss,v in contrasts.items()},flush=True)
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--wait',action='store_true')
    p.add_argument('--full-seeds',action='store_true')
    args=p.parse_args()
    wait=args.wait
    errors=0
    while True:
        try:
            readiness=([collect_milestone(50,seed) for seed in (0,1)] if args.full_seeds
                       else [collect_milestone(epoch) for epoch in (50,100)])
            if args.full_seeds:
                from milestone_ranks import run as rank_milestone
                readiness.extend(rank_milestone(epoch) for epoch in (50,100))
            if all(readiness) or not wait:
                break
            errors=0
        except (subprocess.SubprocessError, OSError) as exc:
            errors+=1
            print('connection or transfer failed',errors,repr(exc),flush=True)
            if not wait or errors>=5:
                raise
        time.sleep(45)
