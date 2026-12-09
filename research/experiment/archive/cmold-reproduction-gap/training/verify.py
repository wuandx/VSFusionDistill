"""Recompute pooled COCO scores, order checks, and total KD exposure independently."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from zipfile import ZipFile
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

HERE=Path(__file__).resolve().parent
KEYS=['mAP','AP50','AP75','APsmall','APmedium','APlarge','AR1','AR10','AR100','ARsmall','ARmedium','ARlarge']


def evaluate(gt,rows):
    with redirect_stdout(StringIO()):
        if rows:
            dt=gt.loadRes(rows)
        else:
            dt=COCO()
            dt.dataset=dict(gt.dataset,annotations=[])
            dt.createIndex()
        ev=COCOeval(gt,dt,'bbox')
        ev.evaluate();ev.accumulate();ev.summarize()
    return dict(zip(KEYS,map(float,ev.stats),strict=True))


def run(stage):
    src=HERE/f'{stage}-evidence.zip'
    result=dict(archive_sha256=sha256(src.read_bytes()).hexdigest(),arms={},comparisons={})
    with ZipFile(src) as z:
        assert z.testzip() is None
        def get(path):return json.loads(z.read(path))
        gt=COCO(); gt.dataset=get('sonar-data/sonar-val-coco.json');gt.createIndex()
        assert len(gt.imgs)==len(gt.anns)==725
        matched={}
        contracts={}
        for filename in sorted(z.namelist()):
            if filename.endswith('/complete.json'):
                arm=filename.split('/')[0]
                c=get(filename); seed=c['seed'];contracts[arm]=c
                init=get(arm+'/initial.json')['student_sha256']
                orders=[json.loads(line) for line in z.read(arm+'/orders.jsonl').splitlines()]
                assert len(orders)==c['epochs'] and all(r['count']==2091 for r in orders)
                values=(init,[r['sha256'] for r in orders],c['ledgers'],c['initialization_sha256'],c['split_sha256'])
                assert matched.setdefault(seed,values)==values, (seed,arm)
                stats=dict(seed=seed,epochs=c['epochs'],raw_sha256=c['live_raw_sha256'],initial_student_sha256=init,
                           order_sha256=sha256(z.read(arm+'/orders.jsonl')).hexdigest(),updates=c['updates'],
                           lr=c['last_lr'],evaluations={})
                if c['arm']=='c':
                    by_epoch=[json.loads(line) for line in z.read(arm+'/kd.jsonl').splitlines()]
                    assert len(by_epoch)==c['epochs']
                    for i,row in enumerate(by_epoch,1):
                        totals=list(map(sum,zip(*row['batches'])))
                        assert len(row['batches'])==262 and row['epoch']==i and row['images']==totals[0]==2091
                        assert tuple(totals[1:6])==(row['pairs'],row['active'],row['student_candidates'],row['with_teacher'],row['teacher_candidates'])
                    stats['kd_epochs']=[{k:v for k,v in r.items() if k!='batches'} for r in by_epoch]
                    stats['active']=sum(r['active'] for r in by_epoch)
                    stats['images']=len(by_epoch)*2091
                    stats['first_active_step']=next((262*i+j+1 for i,r in enumerate(by_epoch) for j,batch in enumerate(r['batches']) if batch[2]>0),None)
                result['arms'][arm]=stats
        for filename in sorted(z.namelist()):
            if not filename.endswith('/metrics.json'):continue
            folder,_,node=filename.rsplit('/',2)
            if folder.startswith('historical/'): arm='historical-'+folder.split('/')[2]+'-0'
            else:arm=folder
            if arm not in result['arms']:result['arms'][arm]={'evaluations':{}}
            preds=get(filename.replace('metrics.json','predictions.json'))
            p=evaluate(gt,preds)
            m=get(filename)
            assert m['counts']['images']==m['counts']['gt']==725
            error=max(abs(p[k]-m['pooled'][k]) for k in KEYS)
            assert error<1e-9,(arm,error)
            epoch=int(filename.split('epoch')[-1].split('/')[0])
            result['arms'][arm]['evaluations'][epoch]=dict(pooled=p,archive_max_error=error,counts=m['counts'])
        if stage=='deterministic':
            for loss in ('native','eq21','eq21_23'):
                first,second=(f'deterministic-{loss}-{i}' for i in (1,2))
                one,two=(result['arms'][name] for name in (first,second))
                checks=dict(raw_bytes_identical=one['raw_sha256']==two['raw_sha256'],
                            every_kd_batch_identical=z.read(first+'/kd.jsonl')==z.read(second+'/kd.jsonl'),
                            prediction_bytes_identical=contracts[first]['predictions_sha256']==contracts[second]['predictions_sha256'])
                result['comparisons'][loss]=checks
                assert all(get(name+'/determinism.json')['strict'] for name in (first,second))
        if stage=='full':
            for arm in ('a','c'):
                historical=get(f'historical/seed-0/{arm}/train/status.json')
                assert historical['updates']==13100
                new=contracts[f'full-native-{arm}-0']
                assert new['ledgers']['sonar']==historical['dataset_sha256'] and new['split_sha256']==historical['source_freeze_sha256']
                if arm=='c':assert new['teacher_sha256']==historical['teacher_sha256']
            for label,a,c,e in [('historical50','historical-a-0','historical-c-0',50),
                                ('native200','full-native-a-0','full-native-c-0',200),
                                ('eq21_23_200','full-eq21_23-a-0','full-eq21_23-c-0',200)]:
                baseline=result['arms'][a]['evaluations'][e]['pooled']
                distilled=result['arms'][c]['evaluations'][e]['pooled']
                result['comparisons'][label]={k:100*(distilled[k]-baseline[k]) if min(baseline[k],distilled[k])>=0 else None for k in KEYS}
    (HERE/f'{stage}-results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prefix','full','deterministic']);run(p.parse_args().stage)
