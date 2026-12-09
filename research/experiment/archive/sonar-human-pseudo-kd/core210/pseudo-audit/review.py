"""Freeze a stratified draw and render review sheets without revealing model identity."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import secrets

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from infer import HERE, run, scope

EVIDENCE = HERE / 'evidence'
DRAW = HERE / 'draw.json'
KEY = EVIDENCE / 'blind-key.json'
MAIN = ('core86', 'core210')
COLORS = ('#40f7f6', '#ffb539')


def hash_key(*fields):
    return sha256('/'.join(('core-pseudo-audit-20261205', *fields)).encode()).hexdigest()


def contrast(ref):
    im = ref['image']
    path = run.DATA / im['file_name']
    assert run.sha(path) == ref['bytes']
    with Image.open(path) as src:
        pic = np.asarray(src.convert('L'))
    x, y, w, h = map(int, ref['annotation']['bbox'])
    l,t,r,b = max(x-8,0),max(y-8,0),min(x+w+8,im['width']),min(y+h+8,im['height'])
    patch = pic[t:b,l:r]
    ring = np.ones(patch.shape, dtype=bool)
    ring[y-t:y-t+h, x-l:x-l+w] = False
    return float(np.percentile(pic[y:y+h,x:x+w],85) - np.median(patch[ring]))


def stratified_draw(samples, rows):
    recordings = defaultdict(list)
    contrasts = {}
    for sample in samples:
        row = rows[sample]
        k = (row['annotation']['category_id'], row['image']['recording'])
        recordings[k].append(sample)
        contrasts[sample] = contrast(row)
    assert len(recordings) == 25 and sum(k[0] == 2 for k in recordings) == 7
    selected, bands = [], {}
    for (cat, rec), members in sorted(recordings.items()):
        order = sorted(members, key=lambda s: (contrasts[s], hash_key('tie', s)))
        k = max(1,len(order)//4)
        groups = {'weak':order[:k], 'middle':order[k:-k], 'strong':order[-k:]}
        bands.update({s:k for k,m in groups.items() for s in m})
        used = []
        for role in ('weak','middle','strong',*(['extra_mortar_weak'] if cat == 2 else [])):
            group = groups['weak' if role == 'extra_mortar_weak' else role]
            available = [s for s in group if s not in used]
            separated = [s for s in available if all(abs(int(s[-4:])-int(old[-4:])) >= 8 for old in used)]
            chosen = min(separated or available, key=lambda s: hash_key(role,s))
            used.append(chosen)
            selected.append(dict(sample=chosen, category=cat, recording=rec, stratum=role,
                                 contrast=contrasts[chosen], image_sha256=rows[chosen]['bytes']))
    assert len(bands) == len(samples) and len({s['sample'] for s in selected}) == len(selected) == 82
    selected.sort(key=lambda s: hash_key('blind-order', s['sample']))
    for i, row in enumerate(selected,1):
        row['id'] = i
    return selected, bands


def freeze():
    samples, rows = scope()
    selected, bands = stratified_draw(samples, rows)
    result = dict(rows=selected, bands=bands, members=len(samples), split_sha256=run.sha(run.SPLIT),
                  core210_sha256=run.sha(run.CORE210), strata=dict(Counter(r['stratum'] for r in selected)))
    if DRAW.exists():
        assert run.read(DRAW) == result
    else:
        run.save(DRAW,result)


def clip(box, width, height):
    x,y,w,h = box
    l,t,r,b = max(x,0),max(y,0),min(x+w,width),min(y+h,height)
    return [l,t,r-l,b-t] if r>l and b>t else None


def predictions():
    membership = run.read(EVIDENCE/'membership.json')
    assert membership['split_sha256'] == run.sha(run.SPLIT) and membership['core210_sha256'] == run.sha(run.CORE210)
    return candidate_groups(EVIDENCE, MAIN, membership['image_ids'])


def candidate_groups(evidence, names, expected_ids):
    meta = run.read(evidence/'inference.json')
    arms = {}
    for mode in names:
        p = evidence/f'{mode}-candidates.json'
        visited = run.read(evidence/f'{mode}-visited.json')
        assert visited == expected_ids and len(set(visited)) == len(expected_ids)
        assert run.sha(p) == meta['models'][mode]['predictions_sha256']
        groups = defaultdict(list)
        for d in run.read(p):
            groups[d['image_id']].append(d)
        assert set(groups) <= set(visited)
        arms[mode] = groups
    return arms


def top(row, dets, threshold=.50):
    im = row['image']
    candidates = []
    for d in dets:
        box = clip(d['bbox'], im['width'], im['height'])
        if box is not None and d['score'] >= threshold:
            candidates.append({**d,'bbox':box})
    return max(candidates, key=lambda d:d['score'], default=None)


def rectangle(draw, box, color, dashed):
    x0,y0,x1,y1 = box
    if not dashed:
        draw.rectangle(box, outline=color, width=2)
        return
    for cursor in range(round(x0),round(x1),12):
        for y in (y0,y1):
            draw.line((cursor,y,min(cursor+7,x1),y), fill=color, width=2)
    for cursor in range(round(y0),round(y1),12):
        for x in (x0,x1):
            draw.line((x,cursor,x,min(cursor+7,y1)), fill=color, width=2)


def panel(row, ref, dets, xy, sheet, *, show_ref=False):
    bx,by = xy
    draw = ImageDraw.Draw(sheet)
    draw.text((bx+8,by+4),f"{row['id']:02d}",fill='white',font=ImageFont.load_default(size=17))
    im = ref['image']
    with Image.open(run.DATA / im['file_name']) as src:
        src = src.convert('L')
    x,y,w,h = ref['annotation']['bbox']
    l,t,r,b = max(0,int(x-.34*w)),max(0,int(y-.40*h)),min(src.width,round(x+1.34*w)),min(src.height,round(y+1.4*h))
    crop = src.crop((l,t,r,b))
    # Use the same display gain for the image and both overlaid predictions.
    upper = max(65, float(np.percentile(np.asarray(crop),98.5)))
    display_lut = [round(min(255, 255*(float(i)/upper)**.8)) for i in range(256)]
    overview = src.point(display_lut).resize((43,205),Image.Resampling.BILINEAR)
    sheet.paste(overview,(bx+6,by+29))
    p,w2,h2 = (bx+54,by+29), 189,205
    sheet.paste(crop.point(display_lut).resize((w2,h2),Image.Resampling.BILINEAR),p)
    if show_ref:
        old = (p[0]+(x-l)/(r-l)*w2,p[1]+(y-t)/(b-t)*h2,
               p[0]+(x+w-l)/(r-l)*w2,p[1]+(y+h-t)/(b-t)*h2)
        draw.rectangle(old,outline='white',width=1)
    for j,d in enumerate(dets):
        if d is None:
            draw.text((p[0]+j*86,by+239),f'{"AB"[j]}: no box',fill=COLORS[j],font=ImageFont.load_default(size=12))
            continue
        x0,y0,dw,dh = d['bbox']
        rect = (bx+6+x0/src.width*43,by+29+y0/src.height*205,
                bx+6+(x0+dw)/src.width*43,by+29+(y0+dh)/src.height*205)
        rectangle(draw,rect,COLORS[j],bool(j))
        cropped = clip([x0-l,y0-t,dw,dh],r-l,b-t)
        if cropped is None:
            draw.text((p[0]+j*86,by+239),f'{"AB"[j]}: off crop',fill=COLORS[j],font=ImageFont.load_default(size=12))
            continue
        cx,cy,cw,ch = cropped
        rect = (p[0]+cx/(r-l)*w2,p[1]+cy/(b-t)*h2,p[0]+(cx+cw)/(r-l)*w2-1,p[1]+(cy+ch)/(b-t)*h2-1)
        rectangle(draw,rect,COLORS[j],bool(j))


def camera_panel(draw_row, ref, xy, sheet):
    x,y = xy
    im = ref['image']
    path = run.DATA / im['file_name']
    assert run.sha(path) == ref['bytes']
    with Image.open(path) as src:
        l,t,w,h = ref['annotation']['bbox']
        crop = src.convert('RGB').crop((max(int(l-.35*w),0),max(int(t-.35*h),0),
             min(round(l+1.35*w),src.width),min(round(t+1.35*h),src.height)))
    crop.thumbnail((172,110),Image.Resampling.LANCZOS)
    sheet.paste(crop,(x+5+(172-crop.width)//2,y+25+(110-crop.height)//2))
    ImageDraw.Draw(sheet).text((x+6,y+5),f"{draw_row['id']:02d}",fill='white',font=ImageFont.load_default(size=15))


def sheets(out):
    # Only render anonymised results. Per-frame keys stay out of the contact sheets.
    draw = run.read(DRAW)['rows']
    _, rows = scope()
    arms = predictions()
    if KEY.exists():
        order = run.read(KEY)
        assert order['draw_sha256'] == run.sha(DRAW)
    else:
        stream = secrets.SystemRandom()
        order = dict(draw_sha256=run.sha(DRAW), slots={str(r['id']):stream.sample(MAIN,2) for r in draw})
        run.save(KEY,order)
    render_sheets(out, draw, rows, arms, order)


def render_sheets(out, draw, rows, arms, order, *, threshold=.50):
    cams = {r['image']['sample']:r for r in run.read(run.SPLIT)['modalities']['camera']['train']}
    out.mkdir(parents=True,exist_ok=True)
    for first in range(0,len(draw),10):
        sonar, rgb = Image.new('RGB',(1250,514),'#1b1c20'), Image.new('RGB',(910,286),'#1b1c20')
        for j,row in enumerate(draw[first:first+10]):
            sample = row['sample']
            ref = rows[sample]
            image_id = ref['image']['id']
            assert row['image_sha256'] == ref['bytes']
            dets = [top(ref,arms[a].get(image_id,()),threshold) for a in order['slots'][str(row['id'])]]
            panel(row,ref,dets,((j%5)*250,(j//5)*257),sonar)
            camera_panel(row,cams[sample],((j%5)*182,(j//5)*143),rgb)
        sonar.save(out/f'sonar-{first+1:02d}.png')
        rgb.save(out/f'rgb-{first+1:02d}.jpg',quality=92)
    print(f'{len(draw)} anonymised pairs rendered to {out}',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preview',type=Path,nargs='?')
    args = parser.parse_args()
    if args.preview is None:
        freeze()
        print('Frozen draw for 82 frames before viewing candidates',flush=True)
    else:
        sheets(args.preview)
