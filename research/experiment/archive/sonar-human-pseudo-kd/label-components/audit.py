from pathlib import Path
from collections import Counter
from statistics import median
import json, math, sys
from hashlib import sha256
from PIL import Image, ImageDraw
OUT=Path(__file__).resolve().parent
EXP=OUT.parent
sys.path.insert(0,str(EXP))
from prepare import DATA, read, write

def edges(b):
    x,y,w,h=b
    return [x,y,x+w,y+h]

def compare(a,b):
    l,t,r,z=edges(a); L,T,R,Z=edges(b)
    intersect=max(0,min(r,R)-max(l,L))*max(0,min(z,Z)-max(t,T))
    area1=a[2]*a[3];area2=b[2]*b[3]
    dx=(L+R-l-r)/2;dy=(T+Z-t-z)/2
    return dict(iou=intersect/(area1+area2-intersect),area_ratio=area2/area1,
                center_xy=[dx,dy],center_px=math.hypot(dx,dy),relative_center=math.hypot(dx/a[2],dy/a[3]),
                width_ratio=b[2]/a[2],height_ratio=b[3]/a[3],
                edge_shifts=[n-o for o,n in zip(edges(a),edges(b))])

def main():
    f=read(EXP/"freeze.json");p=read(EXP/"pseudo-final.json")
    qa=read(EXP/"pseudo-qa.json")["accepted"]
    ids=sorted(set(p["members"])-set(f["core"]))
    assert len(ids)==286
    rows=[]
    for n,s in enumerate(ids,1):
        r=f["rows"][s]; original=r["sonar"]; box,cat=p["labels"][s]
        assert r["role"]=="train" and qa[s]["box"]==box and qa[s]["cat"]==cat
        assert sha256((DATA/original["path"]).read_bytes()).hexdigest()==original["sha256"]
        assert r["scene"].split("|")[0]=={1:"100lbs_aircraft_bomb",2:"mortar_shell",3:"incindiary_grenade"}[r["cat"]]
        rows.append(dict(n=n,sample=s,rec=r["rec"],old_cat=r["cat"],pseudo_cat=cat,
                         score=qa[s]["score"],old=original["box"],pseudo=box,
                         src=original["path"],size=original["size"],**compare(original["box"],box)))
    write(OUT/"pairs.json",rows)
    folder=Path(sys.argv[1]);folder.mkdir(exist_ok=True,parents=True)
    for start in range(0,len(rows),12):
        sheet=Image.new("RGB",(1120,720),"#f5f5f0");d=ImageDraw.Draw(sheet)
        for k,r in enumerate(rows[start:start+12]):
            x=(k%4)*280;y=(k//4)*240
            a,b=[edges(r[key]) for key in ("old","pseudo")]
            W,H=r["size"]
            t=max(0,int(min(a[1],b[1])-19));z=min(H,math.ceil(max(a[3],b[3])+19))
            with Image.open(DATA/r["src"]) as src:raw=src.convert("RGB").crop((0,t,W,z))
            sc=min(135/W,207/(z-t))
            raw=raw.resize((round(W*sc),round((z-t)*sc)),Image.Resampling.BILINEAR)
            overlay=raw.copy();draw=ImageDraw.Draw(overlay)
            for (L,T,R,B),color in [(a,"#ffcf35"),(b,"#5de9ff")]:
                draw.rectangle([int(L*sc),int((T-t)*sc),min(raw.width-1,int(R*sc)),int((B-t)*sc)],outline=color)
            d.text((x+2,y+1),f"{r['n']:03d} {r['sample'][-11:]}  IoU {r['iou']:.2f}",fill="black")
            sheet.paste(raw,(x+2,y+18));sheet.paste(overlay,(x+141,y+18))
        sheet.save(folder/f"{start//12+1:02d}.png")

if __name__=="__main__":main()

