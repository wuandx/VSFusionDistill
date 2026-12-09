"""Freeze permitted trial members and generate isolated offline rater packets."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import base64
import json
import random
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT/'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2'
REVIEW = ROOT/'DataSet/reviews/sonar-human-pseudo-kd'
def read(p):
    return json.loads(p.read_bytes())
def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    payload=(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    if p.exists() and p.read_bytes()!=payload:
        raise RuntimeError(f'Frozen file differs: {p}')
    p.write_bytes(payload)
def key(value):
    return sha256(('20261203-uxo:'+value).encode()).hexdigest()
def metrics(r):
    v=r['sonar']; x,y,w,h=v['box']
    im=np.array(Image.open(DATA/v['path']).convert('L'),dtype=float)
    H,W=im.shape
    l,t,R,b=max(0,int(x)),max(0,int(y)),min(W,int(np.ceil(x+w))),min(H,int(np.ceil(y+h)))
    box=im[t:b,l:R]
    mask=np.zeros_like(im,dtype=bool)
    mask[max(0,t-8):min(H,b+8),max(0,l-8):min(W,R+8)]=True
    mask[t:b,l:R]=False
    ring=im[mask]
    return float(np.percentile(box,85)-(np.median(ring) if len(ring) else 0)), min(x,y,W-x-w,H-y-h)<=1
def freeze():
    meta=read(DATA/'recordings.json')
    rows={}
    for role in ('train','val'):
        views={}
        for side in ('camera','sonar'):
            cj=read(DATA/f'{side}_{role}_coco.json')
            anns={a['image_id']:a for a in cj['annotations']}
            views[side]={i['sample']:(i,anns[i['id']]) for i in cj['images'] if not meta[i['recording']]['original_research_held_out']}
        assert set(views['camera'])==set(views['sonar'])
        for sample,(i,a) in views['sonar'].items():
            row=dict(sample=sample,rec=i['recording'],cat=a['category_id'],role=role,image_id=i['id'],scene=i['scene'])
            for side in views:
                im,an=views[side][sample]
                assert (im['id'],an['category_id'],im['recording'])==(i['id'],a['category_id'],i['recording'])
                row[side]=dict(path=im['file_name'],size=[im['width'],im['height']],box=an['bbox'],lineage=im['annotation_lineage'])
            rows[sample]=row
    train=[];core=[];val=[]
    for cat in (1,2,3):
        groups=defaultdict(list)
        for r in rows.values():
            if r['role']=='train' and r['cat']==cat: groups[r['rec']].append(r['sample'])
        for g in groups.values(): g.sort(key=key)
        ordered=[s for _,_,s in sorted((j,key(rec),s) for rec,g in groups.items() for j,s in enumerate(g))]
        train+=ordered[:128];core+=ordered[:32]
    groups=defaultdict(list)
    for r in rows.values():
        if r['role']=='val': groups[r['rec']].append(r)
    for items in groups.values():
        ordered=sorted(items,key=lambda r:(r['sonar']['box'][2]*r['sonar']['box'][3],r['sample']))
        for size,group in enumerate(np.array_split(np.array(ordered,dtype=object),3)):
            choices=sorted((metrics(r),r['sample']) for r in group)
            weak=min(choices,key=lambda c:(c[0][0],c[1]))
            others=[v for v in choices if v!=weak]
            edges=[v for v in others if v[0][1]]
            strong=max(edges or others,key=lambda c:(c[0][0],c[1]))
            for ((contrast,edge),s) in [weak,strong]:
                rows[s]['stratum']={'size':['小','中','大'][size],'contrast':contrast,'near_edge':bool(edge)}
                val.append(s)
    assert len(set(train))==384 and len(set(core))==96 and len(set(val))==54
    assert not {rows[s]['rec'] for s in train} & {rows[s]['rec'] for s in val}
    keep=sorted(train+val)
    for s in keep:
        for side in ('camera','sonar'):
            v=rows[s][side];v['sha256']=sha256((DATA/v['path']).read_bytes()).hexdigest()
    release=dict(train=sorted(train),core=sorted(core),val=sorted(val),rows={s:rows[s] for s in keep},core_source='existing_reviewed_nonhuman_proxy',protocol=sha256((HERE/'protocol.md').read_bytes()).hexdigest())
    write(HERE/'freeze.json',release)
    return release
def packets(f):
    template=(HERE/'rater.html').read_text(encoding='utf-8')
    REVIEW.mkdir(parents=True,exist_ok=True)
    for role in ('R1','R2'):
        members=sorted(f['val'],key=lambda s:key(role+s))
        tasks=[];cross={}
        for idx,s in enumerate(members,1):
            ident=f'{role}-{idx:03d}'
            v=f['rows'][s]['sonar']
            tasks.append(dict(id=ident,src='data:image/png;base64,'+base64.b64encode((DATA/v['path']).read_bytes()).decode(),size=v['size']))
            cross[ident]=s
        write(HERE/f'key-{role}.json',cross)
        fingerprint=sha256(json.dumps(cross,sort_keys=True).encode()).hexdigest()
        html=template.replace('__TASK__',json.dumps(dict(role=role,token=fingerprint,items=tasks))).replace('__ROLE__',role)
        (REVIEW/f'{role}.html').write_text(html,encoding='utf-8')
if __name__=='__main__':
    f=freeze();packets(f)
    print('Frozen',len(f['train']),len(f['core']),len(f['val']))

