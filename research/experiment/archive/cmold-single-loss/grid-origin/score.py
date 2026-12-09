"""Score the replays against the same archived Val725 geometry and prediction identity."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'paired-coverage'))
from factorial_ranking import evaluate, frozen_inputs


def score(folder,milestone,out):
    nodes,gt,_,gt_sha=frozen_inputs(milestone)
    result={}
    for file in sorted(folder.glob('*.zip')):
        with ZipFile(file) as z:
            get=lambda name:json.loads(z.read(name+'.json'))
            assert z.testzip() is None
            rec=get('receipt')
            name=rec['name']
            key=name if milestone else f"{name}@{rec['epoch']}"
            if key not in nodes:continue
            archived,metric=nodes[key]
            assert rec['gt_sha256']==gt_sha
            proof=rec['raw_source']['files']
            if proof[f"{name}/{rec['epoch']}/predictions.json"]!=sha256(archived).hexdigest():
                if milestone:continue
                raise ValueError(f'Prediction input does not match {key}')
            raw=get('all')
            valid=get('valid_only')
            achieved=evaluate(gt,raw)
            filtered=evaluate(gt,valid)
            ref=rec['reference']
            same=ref['same_order'] and ref['max_coordinate_error'] is not None
            denoms=Counter(map(int,get('valid_grids').values()))
            assert sum(denoms.values())==725
            mapped=None
            if same:
                original=json.loads(archived)
                traced=get('trace')
                trace=[row for group in traced.values() for row in group]
                assert len(trace)==len(original)
                sides=Counter()
                top=Counter()
                groups=defaultdict(list)
                changed=0
                for i,(o,t) in enumerate(zip(original,trace,strict=True)):
                    im=gt.imgs[o['image_id']]
                    assert (o['category_id'],o['image_id'])==(t['category_id'],t['image_id'])
                    def side(b):
                        x,y,w,h=b
                        return min(x+w,im['width'])<=max(x,0) or min(y+h,im['height'])<=max(y,0)
                    changed+=side(o['bbox'])!=side(t['bbox'])
                    label=('valid' if t['valid'] else 'padding')+('_offscreen' if side(o['bbox']) else '_intersects')
                    sides[label]+=1
                    if o['category_id']==gt.imgToAnns[im['id']][0]['category_id']:
                        groups[im['id']].append((o['score'],i,label))
                for group in groups.values():
                    for _,_,label in sorted(group,key=lambda r:-r[0])[:10]:top[label]+=1
                mapped=dict(changed_boundary=changed,all=sides,top10_true_class=top)
            result[key]=dict(reference=ref,counts=rec['counts'],offsets=rec['median_offscreen_offset_strides'],
                valid_grids_per_image=denoms,gpu=rec['gpu'],gpu_replay_max_metric_error=max(abs(achieved[k]-metric[k]) for k in achieved),
                match_by_order=same,archived_geometry_with_replayed_ids=mapped,actual=metric,replayed=achieved,valid_only=filtered,
                valid_mask_difference_pp={k:100*(filtered[k]-v) if v>=0 else None for k,v in achieved.items()},
                source_sha256=sha256(file.read_bytes()).hexdigest())
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k,v in result.items():
        print(k, v['reference'], 'mAP original/replay/valid', *(round(100*v[t]['mAP'],4) for t in ('actual','replayed','valid_only')), v['counts']['top10_true_class'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--milestone',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    score(args.folder,args.milestone,args.out)
