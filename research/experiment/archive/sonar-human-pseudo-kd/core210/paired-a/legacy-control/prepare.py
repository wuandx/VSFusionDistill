"""Prepare an old-label control on the exact accepted paired-A membership."""
from collections import Counter
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from prepare import EVIDENCE, SPLIT, freeze, read, sha


def iou(a,b):
    x,y,w,h=a
    u,v,p,q=b
    s=max(0,min(x+w,u+p)-max(x,u))*max(0,min(y+h,v+q)-max(y,v))
    return s/(w*h+p*q-s)


def main():
    common=EVIDENCE/'inputs.json'
    manifest=read(common)
    source=read(SPLIT)
    assert sha(SPLIT)==manifest['split_sha256']
    refs={r['image']['sample']:r for r in source['modalities']['sonar']['train']}
    core210=EVIDENCE/'core210-labels.coco.json'
    assert sha(core210)==manifest['label_sha256s']['core210']
    pseudo=read(core210)
    samples=[r['sample'] for r in pseudo['images']]
    assert samples==manifest['members'] and len(set(samples))==len(samples)==1863
    assert set(samples)<=refs.keys() and set(samples).isdisjoint(set(source['membership']['val']) | set(source['membership']['holdout']))
    labels,images,changes=[],[],[]
    for im,p in zip(pseudo['images'],pseudo['annotations'],strict=True):
        r=refs[im['sample']]
        old=r['annotation']
        assert im['image_sha256']==r['bytes']
        assert r['image']['id']==im['id']==p['image_id']==old['image_id']
        assert r['image']['file_name']==im['file_name']
        images.append({**r['image'],'image_sha256':r['bytes']})
        labels.append(dict(old))
        changes.append((iou(old['bbox'],p['bbox']),old['category_id']!=p['category_id'],p['bbox'][3]/old['bbox'][3]))
    file=HERE/'labels.coco.json'
    freeze(file,dict(images=images,annotations=labels,categories=pseudo['categories']))
    result=dict(membership_sha256=sha(common),split_sha256=sha(SPLIT),legacy_labels_sha256=sha(file),
                core210_labels_sha256=sha(core210),samples=len(samples),counts=dict(Counter(a['category_id'] for a in labels)),
                class_changes=sum(t[1] for t in changes),median_iou=median(t[0] for t in changes),
                iou_below75=sum(t[0]<.75 for t in changes),iou_below50=sum(t[0]<.50 for t in changes),
                median_pseudo_to_legacy_height=median(t[2] for t in changes))
    freeze(HERE/'verified.json',result)
    print(result)


if __name__=='__main__':
    main()
