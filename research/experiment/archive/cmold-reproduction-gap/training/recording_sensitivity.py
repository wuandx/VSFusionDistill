"""Paired leave-one-recording-out COCO scores from the frozen 200-epoch endpoint."""
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from zipfile import ZipFile
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

HERE=Path(__file__).resolve().parent
def run():
    results={}
    pairs={'native50':('historical/seed-0/{arm}/train',50),'native200':('full-native-{arm}-0',200),
           'eq21_23_200':('full-eq21_23-{arm}-0',200)}
    with ZipFile(HERE/'full-evidence.zip') as z, redirect_stdout(StringIO()):
        get=lambda p:json.loads(z.read(p))
        g=COCO();g.dataset=get('sonar-data/sonar-val-coco.json');g.createIndex()
        recs=defaultdict(set)
        for im in g.imgs.values():recs[im['recording']].add(im['id'])
        assert len(recs)==9 and len(g.imgs)==725
        for recipe,(path,epoch) in pairs.items():
            scores={}
            for arm in ('a','c'):
                base=path.format(arm=arm)+f'/monitor_val_actual_raw_epoch{epoch:03d}'
                data=get(base+'/predictions.json')
                if data: dt=g.loadRes(data)
                else:
                    dt=COCO();dt.dataset=dict(g.dataset,annotations=[]);dt.createIndex()
                values={}
                for key in ('all',*sorted(recs)):
                    ids=set(g.imgs) if key=='all' else set(g.imgs)-recs[key]
                    cats={a['category_id'] for a in g.anns.values() if a['image_id'] in ids}
                    if cats!=set(g.cats):continue
                    ev=COCOeval(g,dt,'bbox');ev.params.imgIds=sorted(ids);ev.evaluate();ev.accumulate();ev.summarize()
                    p=ev.eval['precision'][:,:,:,0,-1]
                    values[key]=dict(images=len(ids),mAP=float(ev.stats[0]),AP50=float(ev.stats[1]),AP75=float(ev.stats[2]))
                    if key=='all':
                        values[key]['class_mAP']={g.cats[c]['name']:float(p[:,:,i].mean()) for i,c in enumerate(ev.params.catIds)}
                        values[key]['ap_by_iou']={str(round(100*t)):float(p[i].mean()) for i,t in enumerate(ev.params.iouThrs)}
                        assert abs(ev.stats[0]-get(base+'/metrics.json')['pooled']['mAP'])<1e-9
                scores[arm]=values
            diffs={k:100*(scores['c'][k]['mAP']-v['mAP']) for k,v in scores['a'].items()}
            lo=[v for k,v in diffs.items() if k!='all']
            curve={k:100*(v-scores['a']['all']['ap_by_iou'][k]) for k,v in scores['c']['all']['ap_by_iou'].items()}
            results[recipe]=dict(arms=scores,delta_mAP_pp=diffs,delta_by_iou_pp=curve,leave_one_range=[min(lo),max(lo)],
                      eligible_deletions=len(lo),mean_of_eight_unreported_thresholds=sum(v for t,v in curve.items() if t not in ('50','75'))/8)
    (HERE/'recording-sensitivity.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':run()
