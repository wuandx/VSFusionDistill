"""Independent Windows COCOeval on frozen raw predictions. Always keep all 725 GT images."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import mean, median
import sys
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

HERE=Path(__file__).resolve().parent
EV=HERE/'evidence'
GT=HERE.parent/'cmold-single-loss/factorial/val725-coco.json'
KEYS=('mAP','AP50','AP75','APsmall','APmedium','APlarge','AR1','AR10','AR100','ARsmall','ARmedium','ARlarge')
NAMES=('finetune','camera',*(f'{a}-{s}' for s in range(5) for a in ('a','c')))

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)

def compute(gt_path,folder):
    with redirect_stdout(StringIO()):
        gt=COCO(str(gt_path))
        ids=set(gt.getImgIds())
        visited=read(folder/'evaluated-ids.json')
        assert len(visited)==len(set(visited))==len(ids)==725 and ids==set(visited)
        rows=read(folder/'predictions.json')
        assert all(r['image_id'] in ids and r['category_id'] in gt.cats for r in rows)
        if rows:
            dt=gt.loadRes(rows)
        else:
            dt=COCO()
            dt.dataset=dict(gt.dataset,annotations=[])
            dt.createIndex()
        evaluator=COCOeval(gt,dt,'bbox')
        evaluator.params.imgIds=sorted(ids)
        evaluator.params.maxDets=[1,10,100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    metrics=dict(zip(KEYS,map(float,evaluator.stats),strict=True))
    original=read(folder/'metrics.json')
    assert original['counts']==dict(images=725,gt=725,predictions=len(rows))
    error=max(abs(v-original['pooled'][k]) for k,v in metrics.items())
    assert error<1e-9
    return dict(scores=metrics,max_abs_error=error,gt_sha256=sha(gt_path),predictions_sha256=sha(folder/'predictions.json'))

def summarize():
    assert sha(GT)=='9c9e0dad6d1dc3ed1a776cee98e46560d98f223d5ba1f5f4a33f1ab7e694b1b7'
    results={}
    for name in NAMES:
        meta_file=EV/name/'complete.json'
        if not meta_file.exists():
            continue
        meta=read(meta_file)
        out=EV/name/Path(meta['weights']).parent.name
        if not (out/'val/metrics.json').exists():
            continue
        assert meta['inputs_sha256']==sha(EV/'inputs.json') and meta['config_sha256']==sha(out/'config.py')
        assert sha(out/'orders.jsonl')==meta['order_sha256'] and read(out/'initial.json')==meta['initial']
        n=50 if name=='finetune' else 200
        assert meta['epochs']==n and meta['updates']==260*n
        orders=[json.loads(l) for l in (out/'orders.jsonl').read_bytes().splitlines()]
        assert [(v['epoch'],v['steps']) for v in orders]==[(e,260*e) for e in range(1,n+1)]
        if name=='camera':
            gt_path=EV/'camera-val-coco.json'
        else:
            gt_path=GT
        item=compute(gt_path,out/'val')
        assert item['predictions_sha256']==meta['predictions_sha256']
        assert item['scores']==meta['scores'] or max(abs(v-meta['scores'][k]) for k,v in item['scores'].items())<1e-9
        if name=='finetune':
            item['before']=compute(GT,out/'before-val')
            assert meta['initial']['source_sha256']==read(EV/'inputs.json')['core_sha256']
        if name.startswith(('a-','c-')):
            assert meta['initial']['source_sha256']==read(EV/'finetune/complete.json')['raw_sha256']
            assert meta['initial']['optimizer_states']==0
            fixed=read(EV/'fixed-batch.json')
            assert fixed['student_sha256']==meta['initial']['source_sha256']
            if name.startswith('c-'):
                assert fixed['teacher_sha256']==meta['teacher_sha256']==read(EV/'camera/complete.json')['raw_sha256']
                kd=[json.loads(l) for l in (out/'kd.jsonl').read_bytes().splitlines()]
                assert [(r['epoch'],r['visits']) for r in kd]==[(e,2077) for e in range(1,201)]
                item['pairs']=sum(r['pairs'] for r in kd)
                assert item['pairs']>0
            else:
                assert meta['teacher_sha256'] is None
        results[name]=dict(**item,raw_sha256=meta['raw_sha256'],order=meta['order_sha256'],initial=meta['initial'])
    paired=[]
    for seed in range(5):
        a,c=[results.get(f'{arm}-{seed}') for arm in ('a','c')]
        if a and c:
            assert a['initial']==c['initial'] and a['order']==c['order']
            delta={k:100*(c['scores'][k]-a['scores'][k]) for k in KEYS[:3]}
            paired.append(dict(seed=seed,a=a['scores'],c=c['scores'],delta_pp=delta))
    out=dict(endpoints=results,pairs=paired)
    if len(paired)==5:
        diff=sorted(r['delta_pp']['mAP'] for r in paired)
        positive=sum(d>0 for d in diff)
        out['summary']=dict(mean=mean(diff),median=median(diff),positive=positive,minimum=min(diff),maximum=max(diff),
            mean_without_largest=mean(diff[:-1]),prefer_c=positive>=4 and mean(diff)>0 and mean(diff[:-1])>0)
    save(HERE/'results.json',out)
    if len(paired)==5:
        from report import publish
        publish(out)
    return out

if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='before':
        print(compute(GT,EV/'finetune/attempt-01/before-val'))
    else:
        result=summarize()
        print('Independently verified:',list(result['endpoints']),result.get('summary'))
