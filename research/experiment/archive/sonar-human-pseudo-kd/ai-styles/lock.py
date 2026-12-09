"""Seal one AI agent's blind percentage-coordinate answers with packet provenance."""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import re

OUT=Path(__file__).resolve().parent
EXP=OUT.parent
REVIEW=EXP.parents[2]/'DataSet/reviews/sonar-human-pseudo-kd'


def seal(path,data):
    if path.exists() and path.read_bytes()!=data:
        raise ValueError(f'Locked file differs: {path}')
    path.write_bytes(data)


def main(role,source):
    raw=source.read_bytes()
    answers=json.loads(raw)
    html=(REVIEW/(role+'.html')).read_bytes()
    task=json.loads(re.search(rb'const task=(.*?), \$=s=>',html).group(1))
    key=json.loads((EXP/f'key-{role}.json').read_bytes())
    freeze=json.loads((EXP/'freeze.json').read_bytes())
    assert task['role']==role and set(key)==set(answers) and len(answers)==54
    assert task['token']==hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()
    rows={}
    for item in task['items']:
        ident=item['id']; row=answers[ident].copy()
        image=freeze['rows'][key[ident]]['sonar']
        assert image['size']==item['size']
        assert hashlib.sha256(base64.b64decode(item['src'].split(',')[1])).hexdigest()==image['sha256']
        coords=row.pop('pct')
        if coords is None:
            row.update(state='unlocatable',box=None)
        else:
            x,y,X,Y=coords
            assert all(math.isfinite(v) for v in coords) and 0<=x<X<=100 and 0<=y<Y<=100
            w,h=item['size']
            row.update(state='box',box=[x*w/100,y*h/100,(X-x)*w/100,(Y-y)*h/100])
        rows[ident]=row
    ballot=dict(source='ai_agent',role=role,annotator={'R1':'AI-tight-echo','R2':'AI-visible-extent'}[role],
                token=task['token'],complete=True,packet_sha256=hashlib.sha256(html).hexdigest(),
                raw_sha256=hashlib.sha256(raw).hexdigest(),rows=rows)
    seal(OUT/f'{role}-raw.json',raw)
    seal(OUT/f'{role}-ai.json',(json.dumps(ballot,ensure_ascii=False,indent=2)+'\n').encode())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('role',choices=['R1','R2'])
    parser.add_argument('answers',type=Path)
    args=parser.parse_args()
    main(args.role,args.answers)
