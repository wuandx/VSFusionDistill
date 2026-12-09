"""Use identical frozen predictions under the original or independently drawn references."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
from statistics import median
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from prepare import HERE,ROOT,read
from report import write_report,write_view,write_style_report

def overlap(a,b):
    x,y,w,h=a;X,Y,W,H=b
    both=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return both/(w*h+W*H-both)
def ballot(path,role,f,ai=False):
    r=read(path);key=read(HERE/f'key-{role}.json')
    assert r.get('source','human')==('ai_agent' if ai else 'human'), 'Reference provenance mismatch'
    assert r['role']==role and r['complete'] is True and r['annotator'].strip()
    assert r['token']==sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()
    assert set(r['rows'])==set(key) and set(key.values())==set(f['val'])
    answers={}
    for ident,s in key.items():
        row=r['rows'][ident];assert row['state'] in ('box','unlocatable')
        assert row['echo'] in ('清晰','弱','无法判断') and row['cut'] in ('是','否','不确定')
        assert all(row[k] in ('是','否','不确定','不适用') for k in ('shadow','scatter','inferred'))
        if row['state']=='box':
            x,y,w,h=row['box'];W,H=f['rows'][s]['sonar']['size']
            assert all(map(math.isfinite,(x,y,w,h))) and 0<=x<x+w<=W+1e-8 and 0<=y<y+h<=H+1e-8
        else:assert row.get('box') is None
        answers[s]=row
    return r['annotator'].strip(),answers
def measure(f,boxes,preds):
    ids={f['rows'][s]['image_id'] for s in boxes}
    cats={f['rows'][s]['cat'] for s in boxes}
    if not ids or cats!={1,2,3}:return None
    truth=dict(images=[],annotations=[],categories=[dict(id=i,name=str(i)) for i in (1,2,3)])
    for s,b in boxes.items():
        item=f['rows'][s];i=item['image_id'];W,H=item['sonar']['size']
        truth['images'].append(dict(id=i,width=W,height=H))
        truth['annotations'].append(dict(id=i,image_id=i,category_id=item['cat'],bbox=b,area=b[2]*b[3],iscrowd=0))
    with redirect_stdout(StringIO()):
        gt=COCO();gt.dataset=truth;gt.createIndex()
        selected=[dict(p) for p in preds if p['image_id'] in ids]
        if selected:dt=gt.loadRes(selected)
        else:
            dt=COCO();dt.dataset=dict(truth,annotations=[]);dt.createIndex()
        ev=COCOeval(gt,dt,'bbox');ev.evaluate();ev.accumulate();ev.summarize()
    p=ev.eval['precision'][8,:,:,0,2]
    return dict(mAP=float(ev.stats[0]),AP50=float(ev.stats[1]),AP75=float(ev.stats[2]),AP90=float(p[p>=0].mean()))
def describe(values):
    if not values:return {'n':0}
    return dict(n=len(values),median=float(median(values)),mean=float(np.mean(values)),
                below75=sum(v<.75 for v in values)/len(values),below90=sum(v<.9 for v in values)/len(values))

def best_by_image(predictions):
    top={}
    for prediction in predictions:
        i=prediction['image_id']
        if i not in top or prediction['score']>top[i]['score']:
            top[i]=prediction
    return top

def changed_hits(f,refs,top):
    result={}
    for threshold in (.75,.90):
        changes=Counter()
        for s in refs['R1']:
            row=f['rows'][s];p=top.get(row['image_id'])
            hits=[bool(p and p['category_id']==row['cat'] and overlap(p['bbox'],refs[k][s])>=threshold)
                  for k in ('R1','R2')]
            changes[['neither','R2_only','R1_only','both'][2*int(hits[0])+int(hits[1])]]+=1
        result[str(threshold)]=dict(changes)
    return result
def main(args):
    f=read(HERE/'freeze.json');samples=f['val'];has_ballots=bool(args.r1)
    assert has_ballots==bool(args.r2)
    ai=getattr(args,'ai_styles',False)
    assert not ai or has_ballots
    folder=HERE/'ai-styles' if ai else HERE
    doc={'mode':'ai_style_contrast' if ai else 'human' if has_ballots else 'original_reference_only','inputs':{},'scores':{},'kd_delta_pp':{},'interaction_pp':{}}
    if has_ballots:
        who1,r1=ballot(args.r1,'R1',f,ai);who2,r2=ballot(args.r2,'R2',f,ai)
        assert who1.casefold()!=who2.casefold(),'Two different independent raters required'
        doc['ballot_sha256']=[sha256(p.read_bytes()).hexdigest() for p in (args.r1,args.r2)]
        common=[s for s in samples if r1[s]['state']==r2[s]['state']=='box']
        doc['localizability']=Counter(r1[s]['state']+'/'+r2[s]['state'] for s in samples)
        doc['rater_conventions']={role:{field:dict(Counter(r[s][field] for s in samples)) for field in ('shadow','scatter','inferred','echo','cut')} for role,r in [('R1',r1),('R2',r2)]}
        paired={s:overlap(r1[s]['box'],r2[s]['box']) for s in common}
        doc['style_iou' if ai else 'human_iou']=describe(list(paired.values()));doc['paired_iou']=paired
        if ai:
            ratios=[(r2[s]['box'][2]*r2[s]['box'][3])/(r1[s]['box'][2]*r1[s]['box'][3]) for s in common]
            doc['extent_over_tight_area_median']=median(ratios) if ratios else None
            doc['reference_vs_original']={role:describe([overlap(r[s]['box'],f['rows'][s]['sonar']['box']) for s in common]) for role,r in [('R1',r1),('R2',r2)]}
        doc['iou_strata']={}
        for field,get in [('recording',lambda s:f['rows'][s]['rec']),('size',lambda s:f['rows'][s]['stratum']['size']),('echo_R1',lambda s:r1[s]['echo']),('cut_R1',lambda s:r1[s]['cut'])]:
            groups=defaultdict(list)
            for s,v in paired.items():groups[get(s)].append(v)
            doc['iou_strata'][field]={k:describe(v) for k,v in groups.items()}
        for field in ('shadow','scatter','inferred'):
            groups=defaultdict(list)
            for s,v in paired.items():
                groups[r1[s][field]+'/'+r2[s][field]].append(v)
            doc['iou_strata'][field+'_R1_R2']={k:describe(v) for k,v in groups.items()}
    else:common=samples
    refs={'original':{s:f['rows'][s]['sonar']['box'] for s in common}}
    if has_ballots:
        refs.update({k:{s:r[s]['box'] for s in common} for k,r in [('R1',r1),('R2',r2)]})
    scale=ROOT/'runs/sonar-teacher-cmold-2655/ap50-followup/scale'
    hashes=read(scale/'source-predictions.json')
    top_predictions={}
    for seed in (0,1):
        for kind in ('viewer','existing','mixed'):
            for arm in ('a','c'):
                name=f'{kind}-{arm}-{seed}'
                if kind=='viewer':
                    key=f'seed-{seed}-{arm}-flip';path=scale/'predictions'/f'{key}.json'
                    expected=hashes[key]['selected_sha256']
                else:
                    evidence=HERE/'evidence'/name
                    if not (evidence/'complete.json').exists():continue
                    done=read(evidence/'complete.json')
                    assert done['eval_members']==samples
                    expected=done['predictions_sha256'];path=evidence/'predictions.json'
                assert sha256(path.read_bytes()).hexdigest()==expected
                predictions=read(path);doc['inputs'][name]=expected
                doc['scores'][name]={k:measure(f,b,predictions) for k,b in refs.items()}
                top_predictions[name]=best_by_image(predictions)
                if has_ballots:
                    doc.setdefault('fixed_top1_hit_changes',{})[name]=changed_hits(f,refs,top_predictions[name])
            a,c=[doc['scores'].get(f'{kind}-{arm}-{seed}') for arm in ('a','c')]
            if a and c:
                doc['kd_delta_pp'][f'{kind}-{seed}']={k:{m:100*(c[k][m]-a[k][m]) for m in a[k]} for k in refs if a[k] and c[k]}
        e,m=[doc['kd_delta_pp'].get(f'{t}-{seed}') for t in ('existing','mixed')]
        if e and m:
            doc['interaction_pp'][seed]={k:{metric:m[k][metric]-e[k][metric] for metric in e[k]} for k in e}
    if has_ballots:
        doc['R2_minus_R1_score_pp']={name:{m:100*(v['R2'][m]-v['R1'][m]) for m in v['R1']} for name,v in doc['scores'].items() if v['R1'] and v['R2']}
        doc['R2_minus_R1_KD_delta_pp']={method:{m:v['R2'][m]-v['R1'][m] for m in v['R1']} for method,v in doc['kd_delta_pp'].items() if 'R1' in v and 'R2' in v}
    dest=folder/('scores.json' if ai else 'human-scores.json' if has_ballots else 'original-scores.json')
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(dest)
    if ai:write_style_report(doc,folder)
    else:write_report(doc,folder)
    display_refs={'original':{s:f['rows'][s]['sonar']['box'] for s in samples}}
    if has_ballots:
        display_refs.update({role:{s:r[s].get('box') for s in samples} for role,r in [('R1',r1),('R2',r2)]})
    if ai:
        display_refs={'紧框':display_refs['R1'],'可见范围框':display_refs['R2'],'original':display_refs['original']}
    write_view(folder,f,display_refs,top_predictions,has_ballots and not ai)
    print(dest,doc['interaction_pp'])
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--r1',type=Path);p.add_argument('--r2',type=Path);p.add_argument('--ai-styles',action='store_true');main(p.parse_args())

