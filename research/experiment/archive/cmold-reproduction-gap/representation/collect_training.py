"""Check the eight matched endpoints and keep their small reproducible artifacts."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

HERE=Path(__file__).resolve().parent
WORK=Path.home()/'workspace/data/cmold-gap-raw-fan-384'
KEYS=('mAP','AP50','AP75','APsmall','APmedium','APlarge','AR1','AR10','AR100','ARsmall','ARmedium','ARlarge')

def read(p):
    return json.loads(p.read_bytes())

def coco_delta_pp(after, before):
    """Keep the COCO no-GT sentinel out of percentage-point arithmetic."""
    return {
        key: None if -1 in (after[key], before[key]) else 100 * (after[key] - before[key])
        for key in KEYS
    }

def training_contrasts(arms):
    comparisons = {}
    for seed in (0, 1):
        for mode in ('raw', 'fan'):
            a, c = (arms[f'{mode}-{arm}-{seed}']['pooled'] for arm in ('a', 'c'))
            comparisons[f'{mode}-{seed}'] = coco_delta_pp(c, a)
        raw, fan = (comparisons[f'{mode}-{seed}'] for mode in ('raw', 'fan'))
        comparisons[f'interaction-{seed}'] = {
            key: None if raw[key] is None or fan[key] is None else fan[key] - raw[key]
            for key in KEYS
        }
    return comparisons

def main():
    data={}
    checks={}
    files=[WORK/'freeze.json']
    for mode in ('raw','fan'):
        for role in ('train','val'):
            files.append(WORK/mode/f'sonar-{role}-coco.json')
        gt_path=WORK/mode/'sonar-val-coco.json'
        gt=COCO(str(gt_path))
        assert len(gt.imgs)==len(gt.anns)==445
        for seed in (0,1):
            for arm in ('a','c'):
                name=f'{mode}-{arm}-{seed}'
                out=WORK/name
                status=read(out/'complete.json')
                assert status['updates']==2400 and status['seed']==seed
                node=out/'monitor_val_actual_raw_epoch050'
                preds=node/'predictions.json'
                assert sha256(preds.read_bytes()).hexdigest()==status['predictions_sha256']
                initial,order=read(out/'initial.json')['sha256'],sha256((out/'orders.txt').read_bytes()).hexdigest()
                assert status['order_sha256']==order
                assert checks.setdefault(seed,(initial,order))==(initial,order), name
                with redirect_stdout(StringIO()):
                    dt=gt.loadRes(read(preds)); ev=COCOeval(gt,dt,'bbox')
                    ev.evaluate();ev.accumulate();ev.summarize()
                actual=dict(zip(KEYS,map(float,ev.stats),strict=True))
                error=max(abs(actual[k]-status['pooled'][k]) for k in KEYS)
                assert error<1e-10
                data[name]=dict(**status,recomputed_max_abs_error=error,initial_student_sha256=initial,
                               counts=read(node/'metrics.json')['counts'])
                files.extend([out/'complete.json',out/'initial.json',out/'orders.txt',out/'resolved_config.py',
                              node/'metrics.json',preds])
    contrasts=training_contrasts(data)
    path=HERE/'training-evidence.zip'
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for f in files:z.write(f,f.relative_to(WORK))
    freeze=read(WORK/'freeze.json')
    result=dict(arms=data,contrasts_pp=contrasts,archive_sha256=sha256(path.read_bytes()).hexdigest(),
                official_renders_verified=freeze['official_renders_verified'])
    (HERE/'training-results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({k:round(v['mAP'],3) for k,v in contrasts.items()})
if __name__=='__main__':main()
