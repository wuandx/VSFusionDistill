"""Verify the original prediction scores, then summarize losses and gains per image."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from zipfile import ZipFile

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

HERE=Path(__file__).resolve().parent


def metrics(gt,rows):
    with redirect_stdout(StringIO()):
        dt=gt.loadRes(rows)
        ev=COCOeval(gt,dt,'bbox')
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {k:float(ev.stats[n]) for k,n in dict(mAP=0,AP50=1,AP75=2,AR1=6,AR10=7,AR100=8).items()}


def main(seed,directory=HERE,max_ap_difference=.001):
    path=directory/f'seed-{seed}-evidence.zip'
    with ZipFile(path) as z:
        assert z.testzip() is None
        get=lambda name:json.loads(z.read(name))
        gt=COCO()
        gt.dataset=get('gt.json')
        gt.createIndex()
        receipt=get('receipt.json')
        stages=receipt['stages']
        keys=sorted({f.split('/')[0] for f in z.namelist() if f.endswith('/stages.json')})
        assert len(keys)==8
        details={k:get(k+'/stages.json') for k in keys}
        scores={k:metrics(gt,get(k+'/predictions.json')) for k in keys}
        ids=set(gt.imgs)
        assert len(ids)==725 and all(len(rows)==len(ids) and ids=={r['image_id'] for r in rows}
                                     for rows in details.values())
        checks={}
        for l in ('a','c'):
            archived=metrics(gt,get(l+'-archived.json'))
            expected=receipt['contracts'][l]['pooled']
            assert max(abs(archived[k]-expected[k]) for k in archived)<1e-9
            checks[l]=max(abs(scores[l*3][k]-archived[k]) for k in ('mAP','AP50','AP75'))
            if max_ap_difference is not None:
                assert checks[l]<max_ap_difference
        caps={k:max(r['after_nms'] for r in rows) for k,rows in details.items()}
        summary={}
        for pct in range(50,100,5):
            t=pct/100
            hits={k:[{r['image_id'] for r in rows if r['max_iou'][i]>=t} for i in range(len(stages))]
                  for k,rows in details.items()}
            a,c=hits['aaa'],hits['ccc']
            row=dict(coverage={k:[len(v) for v in cols] for k,cols in hits.items()},
                     paired={s:dict(both=len(x&y),a_only=len(x-y),c_only=len(y-x),neither=len(ids-x-y))
                             for s,x,y in zip(stages,a,c)},discordant={})
            for name,subset,missed in [('A_only',a[-1]-c[-1],c),('C_only',c[-1]-a[-1],a)]:
                lost=Counter()
                for iid in subset:
                    first=next(j for j in range(len(stages)) if iid not in missed[j])
                    lost[stages[first]]+=1
                row['discordant'][name]=dict(images=len(subset),ids=sorted(subset),
                      first_failure_in_other={s:lost[s] for s in stages},
                      recovered={k:[len(s&subset) for s in cols] for k,cols in hits.items()})
            summary[str(pct)]=row
        result=dict(receipt=receipt,evidence_sha256=sha256(path.read_bytes()).hexdigest(),scores=scores,
                    native_max_mAP_AP50_AP75_differences=checks,max_post_nms_before_cap=caps,coverage=summary)
    out=directory/f'seed-{seed}-results.json'
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print({k:round(100*v['mAP'],4) for k,v in scores.items()})
    for t in ('50','75','90'):
        r=summary[t]
        print(t,r['coverage'],[r['discordant'][s]['first_failure_in_other'] for s in ('A_only','C_only')])
    print('archived',receipt['archived'],'caps',caps)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('seed',type=int)
    parser.add_argument('--directory',type=Path,default=HERE)
    args=parser.parse_args()
    main(args.seed,args.directory)
