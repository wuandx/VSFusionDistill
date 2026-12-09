"""Verify the paired design, then score the immutable eight prediction files."""
from argparse import Namespace
from hashlib import sha256
import json
from pathlib import Path
from prepare import HERE,REVIEW,read
from score import main as score

def digest(path):
    checksum=sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            checksum.update(chunk)
    return checksum.hexdigest()

def verify_labels(path,side,members,freeze,mixed=None):
    rows=read(path)
    assert [row['sample_id'] for row in rows]==members,path
    for row in rows:
        sid=row['sample_id']
        source=freeze['rows'][sid]
        box,cat=mixed[sid] if mixed is not None else (source[side]['box'],source['cat'])
        assert row[f'boxes_{side}']==[box] and row[f'labels_{side}']==[cat-1],(path,sid)
    return digest(path)

def main():
    f=read(HERE/'freeze.json');p=read(HERE/'pseudo-final.json')
    camera=read(HERE/'evidence/camera/complete.json')
    assert camera['membership']==f['train']
    assert digest(Path(camera['weights']))==camera['weight_sha256']
    audit={'n_train':len(p['members']),'n_eval':len(f['val']),'students':{}}
    for seed in (0,1):
        groups=[read(HERE/'evidence'/f'{kind}-{arm}-{seed}'/'complete.json') for kind in ('existing','mixed') for arm in ('a','c')]
        assert all(g['membership']==p['members'] and g['eval_members']==f['val'] for g in groups)
        for k in ('steps','initial','orders_sha256','freeze_sha256'):
            assert len({g[k] for g in groups})==1,(seed,k)
        for n,g in enumerate(groups):
            assert g['teacher_sha256']==(camera['weight_sha256'] if n%2 else None)
            weight=Path(g['weights'])
            order=weight.parent/'orders.txt'
            assert g['steps']==2400 and len(order.read_text().splitlines())==50
            assert digest(weight)==g['weight_sha256'] and digest(order)==g['orders_sha256']
            data=weight.parent/'data'
            sonar_hash=verify_labels(data/'sonar-train-dataset.json','sonar',p['members'],f,
                                     p['labels'] if n>=2 else None)
            camera_hash=verify_labels(data/'camera-train-dataset.json','camera',p['members'],f) if n%2 else None
            audit['students'][g['name']]=dict(seed=seed,steps=g['steps'],initial=g['initial'],
                orders_sha256=g['orders_sha256'],weight_sha256=g['weight_sha256'],teacher_sha256=g['teacher_sha256'],
                sonar_labels_sha256=sonar_hash,camera_labels_sha256=camera_hash)
    score(Namespace(r1=None,r2=None))
    destination=HERE/'design-check.json'
    tmp=destination.with_suffix('.tmp')
    tmp.write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    tmp.replace(destination)
    r1,r2=(REVIEW/f'{r}-final.json' for r in ('R1','R2'))
    if r1.is_file() and r2.is_file():
        score(Namespace(r1=r1,r2=r2))
if __name__=='__main__':main()

