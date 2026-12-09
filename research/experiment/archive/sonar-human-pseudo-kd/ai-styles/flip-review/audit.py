"""List every reference-sensitive top-1 hit on the fixed local eight-student study."""
from pathlib import Path
from itertools import combinations
from hashlib import sha256
import json
import math
import sys
from PIL import Image, ImageDraw

OUT=Path(__file__).resolve().parent
STYLE=OUT.parent
EXP=STYLE.parent
sys.path.insert(0,str(EXP))
from prepare import DATA,read

REFS=('old','tight','extent')
GROUPS=('existing-0','existing-1','mixed-0','mixed-1')
THRESHOLDS=(.75,.90)
COLORS={'old':'#ffdc56','tight':'#69ffc0','extent':'#e781ff','a':'#ffad52','c':'#67baff'}

def iou(a,b):
    x,y,w,h=a;X,Y,W,H=b
    both=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return both/(w*h+W*H-both)

def collect():
    freeze=read(EXP/'freeze.json')
    previous=read(STYLE/'scores.json')
    ballots={}
    for i,role in enumerate(('R1','R2')):
        path=STYLE/f'{role}-ai.json'
        assert sha256(path.read_bytes()).hexdigest()==previous['ballot_sha256'][i]
        keys=read(EXP/f'key-{role}.json')
        ballots[role]={keys[k]:v for k,v in read(path)['rows'].items()}
    models={}
    for group in GROUPS:
        labels,seed=group.split('-')
        for arm in ('a','c'):
            name=f'{labels}-{arm}-{seed}';path=EXP/'evidence'/name/'predictions.json'
            assert sha256(path.read_bytes()).hexdigest()==previous['inputs'][name]
            top={}
            for pred in read(path):
                image_id=pred['image_id']
                if image_id not in top or pred['score']>top[image_id]['score']:top[image_id]=pred
            models[group,arm]=top
    rows=[]
    for sample in freeze['val']:
        r1,r2=(ballots[r][sample] for r in ('R1','R2'))
        if not (r1['state']==r2['state']=='box'):continue
        src=freeze['rows'][sample];sonar=src['sonar']
        assert sha256((DATA/sonar['path']).read_bytes()).hexdigest()==sonar['sha256']
        refs=dict(old=sonar['box'],tight=r1['box'],extent=r2['box'])
        item=dict(sample=sample,source=sonar['path'],category=src['cat'],size=sonar['size'],
                  refs=refs,r1=r1,r2=r2,models={},events=[],robust={})
        for g in GROUPS:
            pair={}
            for a in ('a','c'):
                p=models[g,a].get(src['image_id'])
                pair[a]=dict(pred=p,correct=bool(p and p['category_id']==src['cat']),
                             overlaps={k:iou(p['bbox'],b) if p else 0.0 for k,b in refs.items()})
            item['models'][g]=pair
            diffs=[pair['c']['overlaps'][r]-pair['a']['overlaps'][r] for r in REFS]
            item['robust'][g]=('C' if min(diffs)>0 else 'A' if max(diffs)<0 else 'mixed') if all(v['correct'] for v in pair.values()) else 'class_or_miss'
            for t in THRESHOLDS:
                states={r:''.join(a.upper() for a in ('a','c') if pair[a]['correct'] and pair[a]['overlaps'][r]>=t) or '-' for r in REFS}
                for a,b in combinations(REFS,2):
                    if states[a]!=states[b]:
                        item['events'].append(dict(group=g,t=t,refs=[a,b],states=[states[a],states[b]],
                                                   swap={states[a],states[b]}=={'A','C'}))
        rows.append(item)
    assert len(rows)==53
    rows.sort(key=lambda r:(not any(e['swap'] and e['t']==.75 for e in r['events']),not any(e['swap'] for e in r['events']),not any(e['t']==.75 for e in r['events']),r['sample']))
    for i,row in enumerate(rows,1):row['index']=i
    return rows

def paint(draw,box,bounds,scale,color,inset=0):
    x,y,w,h=box;l,t=bounds
    points=[round((x-l)*scale)+inset,round((y-t)*scale)+inset,round((x+w-l)*scale)-inset,round((y+h-t)*scale)-inset]
    if points[2]>=points[0] and points[3]>=points[1]:draw.rectangle(points,outline=color,width=2)

def sheets(rows,folder):
    folder.mkdir(parents=True,exist_ok=True)
    chosen=[r for r in rows if r['events']]
    for start in range(0,len(chosen),4):
        page=Image.new('RGB',(6*188,4*220),'#fcfaf6');d=ImageDraw.Draw(page)
        for n,row in enumerate(chosen[start:start+4]):
            img=Image.open(DATA/row['source']).convert('RGB');w,h=img.size
            boxes=list(row['refs'].values())
            y=min(b[1] for b in boxes);Y=max(b[1]+b[3] for b in boxes);margin=max(10,(Y-y)*.32)
            top=max(0,math.floor(y-margin));bottom=min(h,math.ceil(Y+margin))
            image=img.crop((0,top,w,bottom));scale=min(179/w,164/image.height)
            crop=image.resize((round(w*scale),round(image.height*scale)),Image.Resampling.BILINEAR)
            d.text((4,n*220+2),f"{row['index']:02}  {row['sample']}  crop y={top}:{bottom} / {h}",fill='black')
            for k,label in enumerate(('raw','refs',*GROUPS)):
                panel=crop.copy();overlay=ImageDraw.Draw(panel)
                if label=='refs':
                    for r in REFS:paint(overlay,row['refs'][r],(0,top),scale,COLORS[r])
                elif label!='raw':
                    for arm,v in row['models'][label].items():
                        if v['pred']:paint(overlay,v['pred']['bbox'],(0,top),scale,COLORS[arm])
                x=k*188;y0=n*220+35;page.paste(panel,(x,y0));d.text((x,y0-16),label,fill='black')
        page.save(folder/f'{start//4+1:02}.png')

if __name__=='__main__':
    rows=collect()
    (OUT/'cases.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    if len(sys.argv)>1:sheets(rows,Path(sys.argv[1]))
    for t in THRESHOLDS:
        print(t,'changed',sum(any(e['t']==t for e in r['events']) for r in rows),'swaps',sum(any(e['t']==t and e['swap'] for e in r['events']) for r in rows))
    print('union',sum(bool(r['events']) for r in rows))
