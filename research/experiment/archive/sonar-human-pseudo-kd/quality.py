"""Select pseudo-label candidates and render a blinded contact sheet for manual QA."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import math
import sys
from PIL import Image,ImageDraw
from prepare import HERE,DATA,key,read,write

def candidates():
    f=read(HERE/'freeze.json')
    core=read(HERE/'evidence/core/complete.json')
    p=HERE/'evidence/core/predictions.json'
    assert sha256(p.read_bytes()).hexdigest()==core['predictions_sha256']
    by=defaultdict(list)
    for pred in read(p):by[pred['image_id']].append(pred)
    accepted={};excluded={}
    members=sorted(set(f['train'])-set(f['core']))
    assert members==core['eval_members']
    for s in members:
        r=f['rows'][s]
        group=by[r['image_id']]
        first=max(group,key=lambda d:d['score'],default=None)
        if not first or first['score']<.5:
            excluded[s]='no_detection_at_0.50';continue
        x,y,w,h=first['bbox'];W,H=r['sonar']['size']
        x1,y1,x2,y2=max(0,x),max(0,y),min(W,x+w),min(H,y+h)
        if x2<=x1 or y2<=y1:
            excluded[s]='outside_image';continue
        accepted[s]=dict(box=[x1,y1,x2-x1,y2-y1],cat=first['category_id'],score=first['score'])
    assert accepted and len(accepted)+len(excluded)==288
    review=[]
    for cat in (1,2,3):
        review+=sorted((s for s,v in accepted.items() if v['cat']==cat),key=lambda s:key('qc'+s))[:5]
    write(HERE/'pseudo-qa.json',dict(accepted=accepted,excluded=excluded,review=review,source=core['weight_sha256']))
    for begin in range(0,len(review),5):
        page=Image.new('RGB',(1100,690),'white');dr=ImageDraw.Draw(page)
        for col,s in enumerate(review[begin:begin+5]):
            r=f['rows'][s];v=accepted[s]
            im=Image.open(DATA/r['sonar']['path']).convert('RGB')
            x,y,w,h=v['box']
            pencil=ImageDraw.Draw(im);pencil.rectangle([x,y,x+w,y+h],outline='#69ff98',width=1)
            W,H=im.size;fac=min(205/W,460/H)
            im=im.resize((int(W*fac),int(H*fac)))
            page.paste(im,(col*220+(210-im.width)//2,48))
            dr.text((col*220+6,12),f'{s}  #{v["cat"]}',fill='black')
            camera=Image.open(DATA/r['camera']['path']).convert('RGB')
            camera.thumbnail((210,136))
            page.paste(camera,(col*220+3,520))
            dr.text((col*220+6,650),f'Camera reference class: {r["cat"]}',fill='black')
        page.save(HERE/f'qa-{begin//5+1}.png')
    print('accepted',len(accepted),'excluded',len(excluded),'review',review)
def finalize():
    f=read(HERE/'freeze.json');qa=read(HERE/'pseudo-qa.json');checks=read(HERE/'qa-decisions.json')
    assert set(checks)==set(qa['review'])
    labels={s:[f['rows'][s]['sonar']['box'],f['rows'][s]['cat']] for s in f['core']}
    for s,p in qa['accepted'].items():
        if s in checks:
            assert checks[s]['decision'] in ('accept','reject') and checks[s]['reason']
            if checks[s]['decision']=='reject':continue
        labels[s]=[p['box'],p['cat']]
    assert len(labels)>96
    write(HERE/'pseudo-final.json',dict(members=sorted(labels),labels=labels,
          qa_sha256=sha256((HERE/'qa-decisions.json').read_bytes()).hexdigest()))
    print('Shared training members',len(labels))
if __name__=='__main__':
    (finalize if sys.argv[1:] == ['finalize'] else candidates)()

