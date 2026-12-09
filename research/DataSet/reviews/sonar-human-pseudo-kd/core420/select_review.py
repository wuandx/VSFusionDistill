"""Freeze and preview the 210 training images added to Core210."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/'core210'
sys.path.insert(0,str(PARENT))
from select_frames import SPLIT, features, load, percentile, preview, write

ROOT = HERE.parents[3]
CORE = PARENT/'train2091-core210.coco.json'
AUDIT = ROOT/'experiment/archive/sonar-human-pseudo-kd/core210/pseudo-audit'
WEIGHTS = (2,1,1.5,1,1,1.5,.75)


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def display(crop):
    # A preview-only stretch preserves the native-pixel geometry and old box axes.
    low = max(0,percentile(crop,.18)-3)
    span = max(25,percentile(crop,.985)-low)
    return crop.point([round(255*min(1,max(0,(v-low)/span))**.90) for v in range(256)])


def normalize(rows,members):
    points = [rows[s]['features'] for s in members]
    ranges = [(min(col),max(max(col)-min(col),1e-6)) for col in zip(*points,strict=True)]
    return {s:[(v-lo)/scale for v,(lo,scale) in zip(rows[s]['features'],ranges,strict=True)] for s in members}


def select():
    split, core = load(SPLIT),load(CORE)
    assert core['train2091_freeze_sha256'] == fingerprint(SPLIT)
    assert fingerprint(CORE)=='ff992173ce12d761fc08e872a13d9ac036be939690dcfa97bd571308af93a1b9'
    train=set(split['membership']['train'])
    held=set(split['membership']['val'])|set(split['membership']['holdout'])
    initial={i['sample'] for i in core['images']}
    assert len(train)==2091 and len(initial)==210 and initial<=train and train.isdisjoint(held)
    bands=load(AUDIT/'draw.json')['bands']
    pseudo={r['sample']:r['core210'] for r in load(AUDIT/'evidence/top1-ledger.json')}
    assert set(bands)==set(pseudo)==train-initial
    val_recs={r['image']['recording'] for r in split['modalities']['sonar']['val']}
    groups,rows,cats=defaultdict(list),{},{}
    for item in split['modalities']['sonar']['train']:
        im,old=item['image'],item['annotation']
        s,rec,cat=im['sample'],im['recording'],old['category_id']
        assert s in train and rec not in val_recs
        assert cats.setdefault(rec,cat)==cat
        _,_,w,h=old['bbox']
        groups[rec].append(s)
        rows[s]=dict(sample=s,rec=rec,image=im,old=old,sha256=item['bytes'],features=[*features(item),
                     w/im['width'],h/im['height']],echo_band=bands.get(s))
    assert len(groups)==25 and set(rows)==train
    selected=set(initial)
    counts=Counter(rows[s]['rec'] for s in initial)
    additions=Counter()
    added=[]
    for cat in (1,2,3):
        recs=sorted(rec for rec in groups if cats[rec]==cat)
        coordinates={rec:normalize(rows,groups[rec]) for rec in recs}
        for _ in range(140-sum(counts[r] for r in recs)):
            rec=min(recs,key=lambda r:(counts[r],r))
            members=groups[rec]
            picked=[s for s in members if s in selected]
            unused=[s for s in members if s not in selected]
            weak=[s for s in unused if bands[s]=='weak']
            look_weak=additions[rec]<2 and bool(weak)
            eligible=weak if look_weak else unused
            spread=[s for s in eligible if all(abs(rows[s]['features'][0]-rows[t]['features'][0])>=8 for t in picked)]
            point=coordinates[rec]

            def rank(s):
                diversity=min(sum(k*(a-b)**2 for k,a,b in zip(WEIGHTS,point[s],point[t],strict=True))
                              for t in picked)
                pred=pseudo[s]
                uncertainty=1-pred.get('iou',0) + .5*bool(pred.get('wrong',False))
                return diversity+.12*uncertainty,s

            sample=max(spread or eligible,key=rank)
            added.append({**rows[sample],'selection_reason':'weak-echo quota' if look_weak else 'recording coverage',
                          'min_frame_spacing':min(abs(rows[sample]['features'][0]-rows[t]['features'][0]) for t in picked)})
            counts[rec]+=1
            additions[rec]+=1
            selected.add(sample)
    assert len(selected)==420 and len(added)==210
    assert Counter(rows[s]['old']['category_id'] for s in selected)=={1:140,2:140,3:140}
    rows=sorted(added,key=lambda r:r['sample'])
    for i,r in enumerate(rows,1):
        r['review_id']=i
    write(HERE/'selection.json',dict(core210_sha256=fingerprint(CORE),split_sha256=fingerprint(SPLIT),
          pseudo_ledger_sha256=fingerprint(AUDIT/'evidence/top1-ledger.json'),rows=rows))
    print('Frozen addition:',Counter(r['echo_band'] for r in rows),flush=True)
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previews',type=Path)
    args=parser.parse_args()
    preview(select(),args.previews,display=display)
