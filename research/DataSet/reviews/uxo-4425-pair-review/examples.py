"""Render three development examples from the frozen, same-seed prediction index."""
from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont
from audit import DATA, OUT, iou

font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 17)
small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 14)
rows = json.loads((OUT/'pairs.js').read_text(encoding='utf-8').removeprefix('const pairs = ').strip().removesuffix(';'))
picks = {}
for row in rows:
    if not row['dev'] or not row.get('pred'):
        continue
    hit = []
    for arm in ('a','c'):
        preds = row['pred']['seed-0-'+arm+'-flip']
        hit.append(bool(preds and preds[0][0]==row['cat'] and iou(preds[0][2:],row['views']['sonar']['box'])>=.75))
    if hit == [False,True]:
        picks.setdefault('仅 C 命中',row)
    if hit == [True,False]:
        picks.setdefault('仅 A 命中',row)
    if len(row['flags'])==2:
        picks.setdefault('双端标注贴边',row)
assert len(picks)==3
page = Image.new('RGB',(1160,660),'#f2f2ed')
draw = ImageDraw.Draw(page)
draw.text((16,8),'同一声呐帧上的首框对照   ·   镜像训练 / seed 0 / epoch 50',font=font,fill='#162c32')
draw.text((16,38),'绿＝原标注    橙＝纯声呐 A    蓝＝蒸馏 C    ｜    声呐以两预测框与标注框的共同局部区域放大，页面可查看完整原图。',font=small,fill='#374c50')
for col,(title,row) in enumerate(picks.items()):
    x=17+col*384
    draw.text((x,71),title,font=font,fill='black')
    draw.text((x,100),row['id'],font=small,fill='#324444')
    def photo(side):
        return Image.open(DATA/row['views'][side]['path']).convert('RGB')
    def xy(b):
        l,t,w,h=b
        return (l,t,l+w,t+h)
    camera=photo('camera')
    ImageDraw.Draw(camera).rectangle(xy(row['views']['camera']['box']),outline='#65f591',width=3)
    camera.thumbnail((362,178))
    page.paste(camera,(x,127))
    gt=row['views']['sonar']['box']
    sonar=photo('sonar')
    arms=[row['pred']['seed-0-'+a+'-flip'] for a in ('a','c')]
    bounds=[xy(gt)]+[xy(a[0][2:]) for a in arms if a]
    left=max(0,int(min(b[0] for b in bounds))-12)
    top=max(0,int(min(b[1] for b in bounds))-20)
    right=min(sonar.width,int(max(b[2] for b in bounds))+13)
    bottom=min(sonar.height,int(max(b[3] for b in bounds))+21)
    for idx,(name,preds,color) in enumerate(zip(('A','C'),arms,('#ff9936','#57ceff'))):
        crop=sonar.crop((left,top,right,bottom))
        scale=min(174/crop.width,260/crop.height)
        newsize=(round(crop.width*scale),round(crop.height*scale))
        crop=crop.resize(newsize,Image.Resampling.NEAREST)
        pencil=ImageDraw.Draw(crop)
        def projected(box):
            l,t,r,b=xy(box)
            return ((l-left)*scale,(t-top)*scale,(r-left)*scale,(b-top)*scale)
        pencil.rectangle(projected(gt),outline='#65f591',width=2)
        if preds:
            pencil.rectangle(projected(preds[0][2:]),outline=color,width=2)
        px=x+idx*184
        page.paste(crop,(px,336))
        detail=f'{name}  IoU {iou(gt,preds[0][2:]):.3f}' if preds else name+'  无检测'
        draw.text((px,308),detail,font=small,fill='black')
    draw.text((x,611),'ARIS 帧 '+str(row['frame'])+'   '+row['role'].upper(),font=small,fill='#405654')
page.save(OUT/'examples.jpg',quality=92)

