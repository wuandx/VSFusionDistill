"""Build the two matched COCO references solely from the prior cohort and visual decisions."""
from copy import deepcopy
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

OUT=Path(__file__).resolve().parent
EXP=OUT.parent
sys.path.insert(0,str(EXP))
from prepare import DATA,read

def digest(p):
    return sha256(p.read_bytes()).hexdigest()

def save(path,value):
    data=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    if path.exists() and path.read_bytes()!=data:
        raise ValueError(f'Frozen file already exists with different content: {path}')
    path.write_bytes(data)

def build():
    source=DATA/'sonar_val_coco.json'
    data=read(source);freeze=read(EXP/'freeze.json')
    common=set(freeze['val'])
    for role in ('R1','R2'):
        keys=read(EXP/f'key-{role}.json')
        ballot=read(EXP/'ai-styles'/f'{role}-ai.json')
        common&={keys[k] for k,v in ballot['rows'].items() if v['state']=='box'}
    with (OUT/'visual-review.tsv').open(encoding='utf8',newline='') as fh:
        rows=list(csv.DictReader(fh,delimiter='\t'))
    assert len(common)==len(rows)==53 and {r['sample'] for r in rows}==common
    images=[i for i in data['images'] if i['sample'] in common]
    ids={i['id'] for i in images}
    original=dict(images=images,annotations=[a for a in data['annotations'] if a['image_id'] in ids],categories=data['categories'])
    revised=deepcopy(original)
    anns={a['image_id']:a for a in revised['annotations']}
    info={i['sample']:i for i in revised['images']}
    assert len(images)==len(anns)==len(original['annotations'])==53
    audit=[]
    for r in rows:
        s=r['sample']; im=info[s];ann=anns[im['id']];src=freeze['rows'][s];W,H=im['width'],im['height']
        assert src['role']=='val' and digest(DATA/im['file_name'])==src['sonar']['sha256']
        x,y,w,h=ann['bbox'];old=[x,y,x+w,y+h]
        assert ann['bbox']==src['sonar']['box'] and ann['category_id']==src['cat']
        l,t,R,B=(int(r[k]) for k in ('left','top','right','bottom'))
        assert 0<=l<R<=W and 0<=t<B<=H
        mark=[l,t,R,B];edges=[];changed=[]
        for k,(prior,v,span,limit) in enumerate(zip(old,mark,(R-l,B-t,R-l,B-t),(0,0,W,H))):
            update=(v==limit or abs(prior-v)>max(3,.05*span))
            edges.append(v if update else prior)
            if edges[-1]!=prior:changed.append(('左','上','右','下')[k])
        L,T,X,Y=edges;box=[L,T,X-L,Y-T]
        assert 0<=L<X<=W and 0<=T<Y<=H
        if changed:
            ann.update(bbox=box,area=box[2]*box[3]);im['annotation_lineage']='continuous_echo_53_assistant_review_v1'
        audit.append(dict(sample=s,image_id=im['id'],old_xywh=[x,y,w,h],visual_xyxy=mark,final_xywh=box,
                          changed_edges=changed,confidence=r['confidence'],reason=r['reason'],old_lineage=src['sonar']['lineage']))
    return source,original,revised,audit

if __name__=='__main__':
    source,old,new,audit=build()
    changed_ids={r['image_id'] for r in audit if r['changed_edges']}
    changes_only=dict(images=[i for i in new['images'] if i['id'] in changed_ids],
                      annotations=[a for a in new['annotations'] if a['image_id'] in changed_ids],categories=new['categories'])
    for n,v in [('old-53.coco.json',old),('continuous-echo-53-v1.coco.json',new),('changed-only.coco.json',changes_only),('changes.json',audit)]:save(OUT/n,v)
    save(OUT/'lock.json',dict(source_sha256=digest(source),freeze_sha256=digest(EXP/'freeze.json'),
         files={n:digest(OUT/n) for n in ('protocol.md','visual-review.tsv','old-53.coco.json','continuous-echo-53-v1.coco.json','changed-only.coco.json','changes.json')}))
