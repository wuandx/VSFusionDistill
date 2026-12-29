"""Publish a public, metadata-only run register for the existing dashboard."""
from pathlib import Path
import json,re

HERE=Path(__file__).resolve().parent
def register(root):
    rows=[]
    for stage in ('shift','kd','kd-stage2'):
        for f in sorted((root/('uxo-sonar-regime-'+stage)).glob('*/status.json')):
            d=json.loads(f.read_bytes())
            if (d['train_pairs'],d['val_pairs'])!=(1445,1531):continue
            sha=d.get('raw_sha256','')
            done=bool(d['updates']==d['total_steps'] and re.fullmatch('[0-9a-f]{64}',sha) and d.get('final_pooled'))
            rows.append(dict(stage=stage,name=f.parent.name,seed=d['seed'],epochs=d['epochs_completed'],
                steps=d['updates'],budget=d['total_steps'],sha=sha[:12],done=done,
                metrics=d.get('final_pooled',{})))
    return rows

def public_queue(data):
    result={k:data[k] for k in ('observed_at','state','completed','total')}
    result['groups']=[{k:r[k] for k in ('arm','seed','state','epoch','updates')} for r in data['groups']]
    return result

if __name__=='__main__':
    target=HERE/'static/index.html'
    page=target.read_text(encoding='utf8')
    data=dict(history=register(HERE.parent/'runs'),queue=public_queue(json.loads((HERE/'cache/aux-kd.json').read_bytes())))
    local=HERE.parent/'runs/uxo-sonar-regime-aux-kd/local-launch-status.json'
    if local.exists():data['local_training']=json.loads(local.read_bytes())
    assert len(data['history'])>=36 and len(data['queue']['groups'])==15
    tag='<script type="application/json" id="regime-register">'
    payload=json.dumps(data,separators=(',',':')).replace('<',r'\u003c')
    if tag not in page:page=page.replace('<script src="/legacy.js">',tag+'</script>\n<script src="/legacy.js">')
    start=page.index(tag)+len(tag)
    page=page[:start]+payload+page[page.index('</script>',start):]
    tmp=target.with_suffix('.html.tmp')
    tmp.write_text(page,encoding='utf8')
    tmp.replace(target)
    print(len(data['history']),sum(r['done'] for r in data['history']),data['queue']['state'])
