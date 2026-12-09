"""Oracle diagnostic on already emitted, correctly labelled boxes for paired images."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from trace import overlap


def variants(box, gt):
    x,y,w,h=box
    a,b,c,d=gt
    return (box, (a+(c-w)/2,b+(d-h)/2,w,h), (x+(w-c)/2,y+(h-d)/2,c,d), gt)


def run(path, out):
    with ZipFile(path) as z:
        get=lambda k:json.loads(z.read(k))
        gt_data=get('gt.json')
        refs={a['image_id']:a for a in gt_data['annotations']}
        assert len(refs)==len(gt_data['images'])==725
        ids={i['id']:i['sample'] for i in gt_data['images']}
        maxima={}
        for arm in ('a','c'):
            by_id=defaultdict(list)
            for p in get(arm+'-archived.json'):
                a=refs[p['image_id']]
                if p['category_id']==a['category_id']:
                    by_id[p['image_id']].append([overlap(bb,a['bbox']) for bb in variants(p['bbox'],a['bbox'])])
            maxima[arm]={iid:[max(v) for v in zip(*by_id[iid])] if by_id[iid] else [0.]*4 for iid in refs}
        results={}
        for th in (.5,.75,.90):
            groups=defaultdict(Counter)
            members=defaultdict(dict)
            for iid,name in ids.items():
                av= maxima['a'][iid]
                cv= maxima['c'][iid]
                if (av[0]>=th)==(cv[0]>=th):continue
                role, vals=('lost',cv) if av[0]>=th else ('gained',av)
                center,wh,both=(v>=th for v in vals[1:])
                if not both: label='no_same_class_box'
                elif center and wh:label='either_alone'
                elif center:label='center_only'
                elif wh:label='width_height_only'
                else:label='both_changes_needed'
                groups[role][label]+=1
                members[role][name]=dict(group=label,max_IoU=vals)
                assert vals[1]+1e-10>=vals[0]
            results[str(round(100*th))]=dict(counts=groups,members=members)
    out.write_text(json.dumps(dict(evidence_sha256=sha256(path.read_bytes()).hexdigest(),results=results),
                   indent=2,allow_nan=False)+'\n')
    for k,v in results.items():print(k,dict(v['counts']))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('evidence_zip',type=Path)
    p.add_argument('result_json',type=Path)
    a=p.parse_args()
    run(a.evidence_zip,a.result_json)
