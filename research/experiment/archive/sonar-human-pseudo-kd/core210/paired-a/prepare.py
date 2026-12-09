"""Freeze exactly the intersection of the accepted Core86/Core210 pseudo-labels."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PSEUDO = HERE.parent/'pseudo-audit/evidence'
SPLIT = ROOT/'runs/sonar-teacher-cmold-2655/ap50-followup/flyby/freeze.json'
CORE = ROOT/'DataSet/reviews/sonar-human-pseudo-kd/core210/train2091-core210.coco.json'
ARMS = ('core86','core210')
EVIDENCE = HERE/'evidence'


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def freeze(p, result):
    data = (json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    if p.exists():
        assert p.read_bytes()==data, p
        return
    temp = p.with_suffix('.tmp')
    temp.write_bytes(data)
    temp.replace(p)


def main():
    source = PSEUDO/'top1-ledger.json'
    ledger, membership = read(source), read(PSEUDO/'membership.json')
    split = read(SPLIT)
    assert len(ledger)==1881 and [r['sample'] for r in ledger]==membership['samples']
    assert membership['split_sha256']==sha(SPLIT) and membership['core210_sha256']==sha(CORE)
    excluded = {r['sample'] for r in read(CORE)['images']}
    assert set(membership['samples'])==set(split['membership']['train'])-excluded
    chosen = [r for r in ledger if all(r[a]['state']=='accepted' for a in ARMS)]
    samples = [r['sample'] for r in chosen]
    assert len(samples)==len(set(samples))==1863
    assert set(samples).isdisjoint(set(split['membership']['val']) | set(split['membership']['holdout']))
    train = {r['image']['sample']:r for r in split['modalities']['sonar']['train']}
    assert len({train[s]['image']['recording'] for s in samples})==25
    EVIDENCE.mkdir(exist_ok=True)
    paths={}
    for arm in ARMS:
        annotations=[]
        images=[]
        for row in chosen:
            native=train[row['sample']]
            im, p = native['image'], row[arm]
            assert row['recording']==im['recording'] and p['score']>=.50
            x,y,w,h=p['bbox']
            assert 0<=x<x+w<=im['width'] and 0<=y<y+h<=im['height'] and p['category'] in (1,2,3)
            images.append({**im,'image_sha256':native['bytes'],'annotation_lineage':f'{arm}_pseudo_top1'})
            annotations.append(dict(id=im['id'],image_id=im['id'],category_id=p['category'],
                                    bbox=p['bbox'],area=w*h,iscrowd=0,source_score=p['score']))
        paths[arm]=EVIDENCE/f'{arm}-labels.coco.json'
        freeze(paths[arm],dict(images=images,annotations=annotations,categories=read(CORE)['categories']))
    result=dict(members=samples,images=len(samples),recordings=25,protocol_sha256=sha(HERE/'protocol.md'),
                split_sha256=sha(SPLIT),core210_sha256=sha(CORE),source_ledger_sha256=sha(source),
                label_sha256s={k:sha(v) for k,v in paths.items()},box_changes=sum(r[ARMS[0]]['bbox']!=r[ARMS[1]]['bbox'] for r in chosen),
                class_changes=sum(r[ARMS[0]]['category']!=r[ARMS[1]]['category'] for r in chosen),
                label_counts={a:dict(Counter(str(r[a]['category']) for r in chosen)) for a in ARMS})
    freeze(EVIDENCE/'inputs.json',result)
    print({k:result[k] for k in ('images','recordings','box_changes','class_changes','label_counts')},flush=True)


if __name__=='__main__':
    main()
