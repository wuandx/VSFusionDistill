"""Make provisional geometry and paired clean/overlay contact sheets for visual adjudication."""
import math
import sys
from pathlib import Path
from collections import defaultdict
from PIL import Image,ImageDraw
import numpy as np
from members import OUT,EXP,DATA,read,write

def xyxy(box):
    x,y,w,h=box
    return [x,y,x+w,y+h]

def build():
    data=read(OUT/'old-725.coco.json')
    anns={a['image_id']:a['bbox'] for a in data['annotations']}
    imgs={i['sample']:i for i in data['images']}
    audited=read(EXP/'continuous-echo-53/changes.json')
    anchors=defaultdict(list)
    for a in audited:
        i=imgs[a['sample']]
        old=anns[i['id']]
        assert old==a['old_xywh']
        offsets=(np.array(a['visual_xyxy'])-xyxy(old))/np.tile(old[2:],2)
        anchors[i['recording']].append((i,offsets))
    ordered=read(OUT/'members.json')['new672']
    cases=[]
    for j,s in enumerate(ordered,1):
        i=imgs[s];x,y,w,h=anns[i['id']]
        distances=[]
        for other,offsets in anchors[i['recording']]:
            X,Y,W,H=anns[other['id']]
            distance=(abs(int(s[-4:])-int(other['sample'][-4:]))/160
                    +abs(math.log(w/W))+abs(math.log(h/H))+.4*(abs(x-X)/100+abs(y-Y)/150))
            distances.append((distance,other['sample'],offsets))
        nearest=sorted(distances,key=lambda v:v[:2])[:2]
        ds=[1/(.05+d)**2 for d,_,_ in nearest]
        delta=np.average([o for _,_,o in nearest],axis=0,weights=ds)
        box=np.rint(np.array(xyxy([x,y,w,h]))+delta*np.tile([w,h],2)).astype(int)
        W,H=i['width'],i['height']
        l,t,r,b=map(int,box)
        cases.append(dict(n=j,sample=s,src=i['file_name'],old=[x,y,w,h],size=[W,H],
            proposal=[max(0,min(l,W-1)),max(0,min(t,H-1)),min(W,max(l+1,r)),min(H,max(t+1,b))]))
    return cases

def sheets(cases,folder):
    folder.mkdir(exist_ok=True,parents=True)
    for first in range(0,len(cases),12):
        page=Image.new('RGB',(4*300,3*265),'#fbfaf5');draw=ImageDraw.Draw(page)
        for j,row in enumerate(cases[first:first+12]):
            left,top,right,bottom=row['proposal'];w,h=row['size']
            span=max(100,bottom-top);y=max(0,min(top-26,(top+bottom-span)//2-18));Y=min(h,max(bottom+26,(top+bottom+span)//2+18))
            # Include additional vertical context in weak frames or near changes of view.
            with Image.open(DATA/row['src']) as im: tile=im.convert('RGB').crop((0,y,w,Y))
            sc=min(141/w,210/(Y-y))
            dim=(round(w*sc),round((Y-y)*sc))
            tile=tile.resize(dim,Image.Resampling.BILINEAR)
            overlay=tile.copy();d=ImageDraw.Draw(overlay)
            d.rectangle([left*sc,(top-y)*sc,min(dim[0]-1,right*sc-1),min(dim[1]-1,(bottom-y)*sc-1)],outline='#7cff9e')
            for k in range(10,w,10):
                u=round(k*sc);d.line((u,0,u,3),fill='#b6b8ad')
            for k in range((y+9)//10*10,Y,10):
                v=round((k-y)*sc);d.line((0,v,3,v),fill='#b6b8ad')
            X=(j%4)*300;T=(j//4)*265
            draw.text((X+3,T+2),f"{row['n']:03}  {row['sample'][-11:]}  y={y}:{Y}",fill='black')
            draw.text((X+3,T+18),f"XYXY {left},{top},{right},{bottom}  scale {sc:.2f}",fill='black')
            page.paste(tile,(X+4,T+41));page.paste(overlay,(X+151,T+41))
        page.save(folder/f'{first//12+1:02}.png')

if __name__=='__main__':
    cases=build()
    write(OUT/'proposals.json',cases)
    if len(sys.argv)>1:sheets(cases,Path(sys.argv[1]))
