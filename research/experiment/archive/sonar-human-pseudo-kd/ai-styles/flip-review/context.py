"""Render nearby permitted development frames on the same crop as seven audited cases."""
import math
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from audit import DATA,OUT,read

SAMPLES=('120912_0292','120912_0775','155609_1257','160146_1131','101416_0168','101622_0179','121124_0400')

def main():
    archive=read(OUT/'cases.json')
    metadata=read(DATA/'recordings.json')
    photos=read(DATA/'sonar_val_coco.json')['images']
    permitted={i['sample']:i for i in photos if not metadata[i['recording']]['original_research_held_out']}
    page=Image.new('RGB',(780,len(SAMPLES)*195),'#f8f7f1')
    draw=ImageDraw.Draw(page)
    font=ImageFont.truetype('arial.ttf',16) if Path('C:/Windows/Fonts/arial.ttf').exists() else ImageFont.load_default()
    for k,short in enumerate(SAMPLES):
        row=next(r for r in archive if r['sample'].endswith(short))
        s=row['sample'];i=permitted[s]
        peers=sorted(n for n in permitted if permitted[n]['recording']==i['recording'])
        pos=peers.index(s)
        picks=[peers[pos-1] if pos else None,s,peers[pos+1] if pos+1<len(peers) else None]
        refs=row['refs'].values(); lo=min(b[1] for b in refs);hi=max(b[1]+b[3] for b in refs)
        margin=max(10,(hi-lo)*.28);y=max(0,math.floor(lo-margin));Y=min(row['size'][1],math.ceil(hi+margin))
        for col,n in enumerate(picks):
            X=col*260;top=k*195
            if n is None or abs(int(n[-4:])-int(s[-4:]))>35:
                draw.text((X+8,top+15),'No nearby frame (gap >35)',fill='black',font=font);continue
            draw.text((X+8,top+5),n[-11:]+('  [focus]' if col==1 else ''),fill='black',font=font)
            with Image.open(DATA/permitted[n]['file_name']) as im:
                assert list(im.size)==row['size']
                crop=im.convert('RGB').crop((0,y,im.width,Y))
            ratio=min(245/crop.width,159/crop.height)
            page.paste(crop.resize((round(crop.width*ratio),round(crop.height*ratio)),Image.Resampling.BILINEAR),(X+8,top+29))
    page.save(OUT/'neighbor-check.png')

if __name__=='__main__':main()
