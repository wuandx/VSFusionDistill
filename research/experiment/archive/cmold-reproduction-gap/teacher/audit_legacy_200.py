"""Check six historical final validation summaries and training receipts, without predictions."""
import hashlib
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT/'tools/baselines'))
from deploy_recording_repartition_5090 import bash


def inspect(root,name):
    work=root/'work_dirs/repro_cmold'/name
    source=root/'results/repro_cmold'/name/'eval_val/ap_summary.json'
    meta=(work/'run_meta.txt').read_text().splitlines()
    log,=work.glob('20*/*.log')
    config=work/('r2_cmold_yoloxs.py' if name.startswith('r2') else 'r0_baseline_yoloxs.py')
    digests={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (source,config,log,work/'run_meta.txt')}
    log_text=log.read_text(errors='replace')
    assert 'Saving checkpoint at 200 epochs' in log_text
    rows=json.loads(source.read_bytes())
    assert len(rows)==2 and {r['gt'] for r in rows}=={'all','blob'}
    assert all(r['branch']=='sonar_uncoupled' and r['level']=='d0' for r in rows)
    return dict(root=str(root),input_sha256=digests,meta=meta,final_checkpoint=(work/'last_checkpoint').read_text(encoding='utf-8').strip(),
                last_logged_epoch_step=re.findall(r'Epoch\(train\)\s*\[200\]\[\s*(\d+)/(\d+)\]',log_text)[-1],
                results=rows,device_info=[l.strip() for l in log_text.splitlines() if 'NVIDIA GeForce RTX' in l][:1])


def main():
    import inspect as pyinspect
    src='import json,hashlib,re\nfrom pathlib import Path\n'+pyinspect.getsource(inspect)
    output=bash("python3 - <<'PY'\n"+src+"\nprint(json.dumps({n:inspect(Path('/root/wzl/VSFusionDistill'),n) for n in ('r2','r0_s1','r2_s1','r0_s2','r2_s2')}))\nPY")
    records=json.loads(output)
    records['r0']=inspect(ROOT.parent/'声呐目标检测/code/VSFusionDistill','r0')
    deltas={}
    for gt in ('all','blob'):
        def metric(name):
            return next(r for r in records[name]['results'] if r['gt']==gt)['AP']
        deltas[gt]=[100*(metric('r2'+suffix)-metric('r0'+suffix)) for suffix in ('','_s1','_s2')]
    (HERE/'legacy-200.json').write_text(json.dumps(dict(receipts=records,delta_mAP_pp=deltas),indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(deltas)


if __name__=='__main__':main()
