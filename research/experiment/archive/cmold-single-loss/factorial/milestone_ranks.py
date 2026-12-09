"""Pre-registered fixed-candidate coverage and ranking in the four-arm first wave."""
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from collect import dump
from manage import HERE, REMOTE, bash

PREVIOUS=HERE.parent.parent/'cmold-reproduction-gap/training'
sys.path.insert(0,str(PREVIOUS))
from ranking import iou, probes


def curve(gt,rows):
    with redirect_stdout(StringIO()):
        ev=COCOeval(gt,gt.loadRes(rows),'bbox')
        ev.evaluate(); ev.accumulate(); ev.summarize()
    precisions=ev.eval['precision'][:,:,:,0,-1]
    selected={str(round(100*t)):float(values[values>=0].mean())
              for t,values in zip(ev.params.iouThrs,precisions,strict=True)}
    assert abs(sum(selected.values())/10-ev.stats[0])<1e-9
    return dict(mAP=float(ev.stats[0]),AP75=selected['75'],AP90=selected['90'])


def rank_counts(rows,gt):
    by=defaultdict(list)
    for p in rows:
        by[p['image_id']].append(p)
    by_rec={v['recording']:{k:Counter() for k in ('75','90')} for v in gt.imgs.values()}
    for im in gt.imgs.values():
        a,=gt.imgToAnns[im['id']]
        correct=sorted((p for p in by[im['id']] if p['category_id']==a['category_id']),key=lambda p:-p['score'])
        overlaps=[iou(p['bbox'],a['bbox']) for p in correct]
        for k,t in (('75',.75),('90',.90)):
            c=by_rec[im['recording']][k]
            good=any(x>=t for x in overlaps)
            top=bool(overlaps and overlaps[0]>=t)
            c.update(images=1,any=int(good),top_same_class=int(top),qualified_below_first=int(good and not top))
    total={k:{m:sum(v[k][m] for v in by_rec.values())
              for m in ('images','any','top_same_class','qualified_below_first')} for k in ('75','90')}
    assert all(r['images']==725 for r in total.values())
    return total,by_rec


def run(epoch):
    tag=f'first-wave-epoch{epoch:03d}'
    source=HERE/(tag+'.json')
    if not source.is_file():
        return False
    out=HERE/(tag+'-ranks.json')
    if out.is_file():
        assert json.loads(out.read_bytes())['source_sha256']==sha256(source.read_bytes()).hexdigest()
        return True
    meta=json.loads(source.read_bytes())
    bundle=HERE/(tag+'.zip')
    assert sha256(bundle.read_bytes()).hexdigest()==meta['zip_sha256']
    results={}
    with ZipFile(bundle) as z:
        gt=COCO()
        gt.dataset=json.loads(z.read('sonar-val-coco.json'))
        with redirect_stdout(StringIO()): gt.createIndex()
        targets={v['image_id']:v for v in gt.anns.values()}
        assert len(gt.imgs)==len(targets)==len(gt.anns)==725
        for name,v in meta['arms'].items():
            raw=z.read(name+'/predictions.json')
            assert sha256(raw).hexdigest()==v['predictions_sha256']
            rows=json.loads(raw)
            permuted,ideals,_=probes(rows,targets)
            values=curve(gt,rows)
            assert abs(values['mAP']-v['pooled']['mAP'])<1e-9
            total,rec=rank_counts(rows,gt)
            results[name]=dict(actual=values,within_image_same_class=curve(gt,permuted),upper=curve(gt,ideals),
                               coverage=total,per_recording=rec)
            if name.split('-')[1]=='c':
                remote=f"{REMOTE}/{name}/{v['attempt']}/kd.jsonl"
                query=f"""import json
from pathlib import Path
p=Path({remote!r})
rows=[json.loads(x) for x in p.read_bytes().splitlines()[:{epoch}]]
assert [x['epoch'] for x in rows]==list(range(1,{epoch+1}))
print(json.dumps(dict(last=[rows[-1]['active'],rows[-1]['images']],cumulative=[sum(x['active'] for x in rows),sum(x['images'] for x in rows)])))"""
                results[name]['active_images']=json.loads(bash("python3 - <<'PY'\n"+query+"\nPY"))
    dump(out,dict(epoch=epoch,source_sha256=sha256(source.read_bytes()).hexdigest(),gt_sha256=meta['gt_sha256'],
                  diagnostics=results))
    print('rank diagnostics complete',epoch,flush=True)
    return True
