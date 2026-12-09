"""Compare same-class high scores before/after the frozen offscreen-box rule."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import sys
import time
from zipfile import ZipFile

from pycocotools.coco import COCO
from collect import LOSSES, dump, score
from manage import HERE
from milestone_ranks import rank_counts

sys.path.insert(0, str(HERE.parent/'paired-coverage'))
from offscreen import area_of_intersection


def data_for(seed,epoch):
    names=[f'{loss}-{arm}-{seed}' for loss in LOSSES for arm in ('a','c')]
    if epoch==50:
        desc_path=HERE/f'seed-{seed}-epoch050.json'
        if not desc_path.exists():
            return
        d=json.loads(desc_path.read_bytes())
        pack=desc_path.with_suffix('.zip')
        assert sha256(pack.read_bytes()).hexdigest()==d['zip_sha256']
        with ZipFile(pack) as z:
            gt=z.read('sonar-val-coco.json')
            assert sha256(gt).hexdigest()==d['gt_sha256']
            inputs={n:(z.read(n+'/predictions.json'),d['arms'][n]['pooled'],d['arms'][n]['predictions_sha256'])
                    for n in names}
    else:
        report_path=HERE/'results.json'
        if not report_path.exists():
            return
        d=json.loads(report_path.read_bytes())
        if any(n not in d['arms'] for n in names):
            return
        gt=(HERE/'val725-coco.json').read_bytes()
        assert sha256(gt).hexdigest()==d['gt_sha256']
        inputs={}
        for n in names:
            pack=HERE/'evidence'/(n+'.zip')
            assert sha256(pack.read_bytes()).hexdigest()==d['arms'][n]['evidence_sha256']
            with ZipFile(pack) as z:
                inputs[n]=(z.read('monitor_val_actual_raw_epoch200/predictions.json'),d['arms'][n]['scores']['200']['pooled'],
                           json.loads(z.read('complete.json'))['predictions_sha256'])
    return gt,inputs


def summarize(seed,epoch):
    out=HERE/f'offscreen-seed-{seed}-epoch{epoch:03d}.json'
    if out.is_file():
        return True
    entry=data_for(seed,epoch)
    if entry is None:
        return False
    gt_bytes,inputs=entry
    gt=COCO();gt.dataset=json.loads(gt_bytes)
    with redirect_stdout(StringIO()):gt.createIndex()
    assert len(gt.imgs)==len(gt.anns)==725
    results={}
    for n,(raw,reference,pred_sha) in inputs.items():
        assert sha256(raw).hexdigest()==pred_sha
        original=json.loads(raw)
        retained=[]
        matching=defaultdict(list)
        for row in original:
            im=gt.imgs[row['image_id']]
            a,=gt.imgToAnns[row['image_id']]
            outside=area_of_intersection(row['bbox'],(0,0,im['width'],im['height']))==0
            if not outside:
                retained.append(row)
            else:
                assert area_of_intersection(row['bbox'],a['bbox'])==0
            if row['category_id']==a['category_id']:
                matching[row['image_id']].append((row['score'],outside))
        top10=[outcome for v in matching.values() for _,outcome in sorted(v,key=lambda x:-x[0])[:10]]
        before=score(gt,[dict(r) for r in original])
        assert max(abs(x-reference[k]) for k,x in before.items())<1e-9
        after=score(gt,[dict(r) for r in retained])
        covered1,_=rank_counts(original,gt)
        covered2,_=rank_counts(retained,gt)
        assert all(covered1[t]['any']==covered2[t]['any'] for t in ('75','90'))
        results[n]=dict(predictions_sha256=pred_sha,all_outputs=len(original),removed=len(original)-len(retained),
                        top10_offscreen=sum(top10),top10_examined=len(top10),original_mAP=before['mAP'],
                        filtered_mAP=after['mAP'],original_coverage=covered1,filtered_coverage=covered2)
    gains={}
    for loss in LOSSES:
        a,c=(results[f'{loss}-{arm}-{seed}'] for arm in ('a','c'))
        gains[loss]={name:100*(c[name]-a[name]) for name in ('original_mAP','filtered_mAP')}
    dump(out,dict(seed=seed,epoch=epoch,gt_sha256=sha256(gt_bytes).hexdigest(),arms=results,gains_pp=gains))
    print('fixed offscreen contrasts ready',seed,epoch,flush=True)
    return True


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait',action='store_true')
    wait=parser.parse_args().wait
    while True:
        complete=[summarize(seed,epoch) for seed in (0,1) for epoch in (50,200)]
        if all(complete) or not wait:
            break
        time.sleep(45)
