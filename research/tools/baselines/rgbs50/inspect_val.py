"""Per-GT coverage, without one-to-one matching. Run from workflow root."""
import json,collections as c
from pathlib import Path
d=Path('DataSet/sources/rgbs50')
p=Path('runs/rgbs50-c2kd/teacher/evaluation-1')
g=json.load(open(p/'coco_gt.json'))
names=['none']+[r['name'] for r in g['categories']]
pred=c.defaultdict(list)
for a in json.load(open(p/'predictions.json')):pred[a['image_id']].append(a)
def iou(a,b):
 x,y,w,h=a;u,v,r,t=b
 i=max(0,min(x+w,u+r)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
 return i/(w*h+r*t-i)
def rows(n):
 for l in open(d/(n+'.jsonl')):yield json.loads(l)
tr=c.Counter();pa=c.Counter();sq=c.defaultdict(set);vp=set()
for r in rows('train'):
 ids={x['pair_id'] for x in (r['optical'] or {}).get('objects',[])}
 for x in r['sonar']['objects']:
  if x['pair_id'] in ids:pa[x['category']]+=1
for r in rows('train-camera'):
 for x in r['sonar']['objects']:
  tr[x['category']]+=1;sq[x['category']].add(r['recording'])
for r in rows('val-all'):
 ids={x['pair_id'] for x in r['sonar']['objects']}
 for x in r['optical']['objects']:
  if x['pair_id'] in ids:vp.add((r['sample_id'],tuple(x['xyxy']),x['category']))
tot=c.Counter(); vt=c.Counter()
for k,n in enumerate(names[1:],1):
 a=c.Counter();v=c.Counter();f=c.Counter();conf=c.Counter()
 for r in g['annotations']:
  if r['category_id']!=k:continue
  i=r['image_id'];im=g['images'][i-1];x,y,w,h=r['bbox'];f[im['recording']]+=1
  ps=[t for t in pred[i] if iou(r['bbox'],t['bbox'])>=.5]
  cat=k if any(t['category_id']==k for t in ps) else max(ps,key=lambda t:t['score'])['category_id'] if ps else 0
  key='ok' if cat==k else 'miss' if not cat else 'wrong'
  if key=='wrong':conf[names[cat]]+=1
  a[key]+=1
  if (im['sample'],(x,y,x+w,y+h),n) in vp:v[key]+=1
 print(n,tr[n],len(sq[n]),pa[n],dict(f),dict(a),dict(v),conf.most_common(2))
 tot+=a;vt+=v
print(tot,vt)
