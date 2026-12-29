"""Read RGBS50 split ZIPs without extracting arbitrary member paths (Windows)."""
import csv, json, hashlib, cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import zipfile,io,bisect,itertools,collections,re
ROOT = Path(__file__).resolve().parents[3]
d=Path('D:/pby/RGBS50')
out=ROOT/'DataSet/sources/rgbs50'
out.mkdir(exist_ok=True,parents=True)
assert not (out/'freeze.json').exists()
cv2.setNumThreads(1)
class Parts(io.RawIOBase):
 def __init__(self):
  files=sorted(d.glob('RGBS50.zip.00*'))
  self.ends=list(itertools.accumulate(f.stat().st_size for f in files))
  self.f=[f.open('rb') for f in files]
  self.pos=0
 def seekable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  self.pos=[0,self.pos,self.ends[-1]][whence]+offset
  return self.pos
 def read(self,n=-1):
  end=min(self.ends[-1],self.pos+n) if n>=0 else self.ends[-1]
  out=[]
  while self.pos<end:
   i=bisect.bisect_right(self.ends,self.pos)
   f=self.f[i];f.seek(self.pos-(self.ends[i-1] if i else 0))
   data=f.read(end-self.pos)
   if not data:raise IOError
   self.pos+=len(data);out.append(data)
  return b''.join(out)
raw=Parts()
z=zipfile.ZipFile(raw)
b=zipfile.ZipFile(d/'connected_polyhedron5.zip')
names=z.namelist()

plan=list(csv.DictReader((ROOT/'experiment/plans/rgbs50-c2kd/sequences.csv').open()))
patch={int(Path(n).stem):n for n in b.namelist() if '/sonar/img/' in n and n.endswith(('.jpg','.png'))}
assert set(patch)==set(range(1,722))
def unpack(item):
 arc,member,dest,box=item
 buf=arc.read(member)
 im=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
 if im is None:raise ValueError(member)
 h,w=im.shape[:2]
 path=out/dest
 if not path.exists() or path.stat().st_size!=len(buf):
  path.write_bytes(buf)
 elif path.read_bytes()!=buf:raise ValueError(path)
 x,y,bw,bh=box
 rect=[max(0,x),max(0,y),min(w,x+bw),min(h,y+bh)]
 visible=bw>0 and bh>0
 if visible and (rect[0]>=rect[2] or rect[1]>=rect[3]):rect=None
 return dict(image=dest,wh=[w,h],sha256=hashlib.sha256(buf).hexdigest(),
             original=box,rect=rect if visible else None,
             clipped=visible and rect!=[x,y,x+bw,y+bh])
with ThreadPoolExecutor(8) as pool:
 for r in plan:
  seq=r['sequence']
  folder=out/'frames'/seq
  target=folder/'inventory.json'
  if target.exists():continue
  records={}
  for side in ['light','sonar']:
   (folder/side).mkdir(exist_ok=True,parents=True)
   prefix=f'RGBS50/{seq}/{side}/'
   lines=z.read(prefix+'groundtruth.txt').decode('utf-8-sig').splitlines()
   assert len(lines)==int(r['annotations_per_modality'])
   jobs={}
   for i,line in enumerate(lines,1):
    box=list(map(float,re.split(r'[,\s]+',line.strip())))
    assert len(box)==4 and all(map(lambda x:np.isfinite(x),box))
    arc,member=z,prefix+f'img/{i}.jpg'
    if seq=='connected_polyhedron5' and side=='sonar':arc,member=b,patch[i]
    if seq=='octahedron6' and i==1183:continue
    jobs[i]=(arc,member,f'frames/{seq}/{side}/{i}{Path(member).suffix}',box)
   for i,entry in zip(jobs,pool.map(unpack,jobs.values()),strict=True):
    records.setdefault(i,{})[side]=entry
  assert len(records)==int(r['matched_frames'])
  temp=target.with_suffix('.tmp')
  temp.write_text(json.dumps(records,allow_nan=False))
  temp.replace(target)
  print(seq,len(records),sum(x['clipped'] for pair in records.values() for x in pair.values()),flush=True)
