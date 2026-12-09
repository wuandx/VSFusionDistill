"""Resolve accepted strict endpoints and replay the frozen crossover protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
FACTORIAL=Path('/root/wzl/cmold-single-loss-2091')
OUT=HERE


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def pair(root,seed):
    preflight=read(root/'preflight.json')
    res={}
    for arm in ('a','c'):
        folder=root/f'native-{arm}-{seed}'
        if not (folder/'accepted.json').is_file():
            return None
        accepted=read(folder/'accepted.json')
        assert re.fullmatch(r'attempt-[0-9]+',accepted['attempt'])
        node=folder/accepted['attempt']
        execution=read(node/'execution.json')
        complete=read(node/'complete.json')
        assert complete['arm']==arm and complete['seed']==accepted['seed']==seed
        assert complete['hard_loss']=='native' and complete['updates']==52400 and complete['epochs']==200
        assert complete['teacher_sha256']==accepted['teacher']==(preflight['teacher_sha256'] if arm=='c' else None)
        assert accepted['final_raw_sha256']==complete['live_raw_sha256']
        assert complete['ledgers']==preflight['ledgers'] and complete['split_sha256']==preflight['split_sha256']
        assert complete['prior_cfg_sha256']==preflight['configs'][f'{arm}-{seed}']
        assert execution['strict'] and execution['cudnn_deterministic'] and not execution['benchmark']
        assert execution['cublas_workspace']==':4096:8' and execution['pythonhashseed']=='0'
        assert complete['worker_sha256']==execution['original_worker_sha256']==preflight['original_worker_sha256']
        assert execution['worker_sha256']==preflight['files']['worker.py']
        assert complete['protocol_sha256']==preflight['files']['protocol.md']
        res[arm]=dict(path=str(node),accepted=accepted,execution=execution,complete_sha256=digest(node/'complete.json'))
    assert all(res['a']['accepted'][k]==res['c']['accepted'][k] for k in ('order','initial'))
    return res


def room(root):
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free',
                 '--format=csv,noheader,nounits'],text=True))
    if (root/'queue-complete.json').is_file():
        return dict(free=free,needed=4096+2048,ready=free>=4096+2048)
    q=read(root/'queue-status.json')
    if abs(time.time()-q['unix'])>60:
        return dict(ready=False,reason='stale training status')
    # The scheduler can fill 4 slots. Each still-pending or not-yet-warm
    # slot may claim 5250 MiB; keep that space available for training.
    missing=max(0,min(4,q['total']-len(q['complete'])-len(q['failures']))-len(q['active']))
    warm=0
    for name in q['active']:
        nodes=sorted((root/name).glob('attempt-*/orders.jsonl'))
        warm+=bool(nodes and nodes[-1].stat().st_size>0)
    missing+=len(q['active'])-warm
    needed=4096+2048+5250*missing
    free=min(free,q['free_mib'])
    return dict(free=free,needed=needed,ready=free>=needed,warm=warm,unreserved_training_slots=missing)


def endpoint(seed,device):
    import torch
    import probe
    from score import main as score
    source=pair(FACTORIAL,seed)
    assert source is not None
    assert os.environ['PYTHONHASHSEED']=='0' and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    dst=OUT/f'strict-seed-{seed}'/device
    dst.mkdir(parents=True,exist_ok=True)
    print(f'begin strict seed {seed} {device}',flush=True)
    zpath=dst/f'seed-{seed}-evidence.zip'
    if not zpath.exists():
        probe.main(SimpleNamespace(seed=seed,device=device,output_dir=dst,
                   a=Path(source['a']['path']),c=Path(source['c']['path'])))
    with ZipFile(zpath) as z:
        assert z.testzip() is None
        evidence=json.loads(z.read('receipt.json'))
        assert evidence['strict_algorithms'] and evidence['cudnn_deterministic']
        assert evidence['device']==device and evidence['seed']==seed
        for label in source:
            assert evidence['contracts'][label]['live_raw_sha256']==source[label]['accepted']['final_raw_sha256']
    score(seed,dst,max_ap_difference=None)
    result=read(dst/f'seed-{seed}-results.json')
    errors=result['native_max_mAP_AP50_AP75_differences']
    passed=max(errors.values())<.001
    scores={k:100*v['mAP'] for k,v in result['scores'].items()}
    effects=dict(box_with_a_score=scores['cca']-scores['aaa'],box_with_c_score=scores['ccc']-scores['aac'],
        score_with_a_box=scores['aac']-scores['aaa'],score_with_c_box=scores['ccc']-scores['cca'],
        center_size_interaction_a_score=scores['cca']-scores['caa']-scores['aca']+scores['aaa'],
        center_size_interaction_c_score=scores['ccc']-scores['cac']-scores['acc']+scores['aac'])
    save(dst/'verified.json',dict(seed=seed,device=device,score_parity=passed,errors=errors,source=source,
        effects_mAP_pp=effects,archived_prediction_comparison=evidence['archived'],
        seed_evidence_sha256=result['evidence_sha256'],strict_protocol_sha256=digest(HERE/'strict-protocol.md'),
        strict_code_sha256=digest(Path(__file__)),peak_gpu_reserved_mib=(
            torch.cuda.max_memory_reserved()/2**20 if device=='cuda' else None)))
    print(f'finished strict seed {seed} {device}, score_parity={passed}',flush=True)
    if not passed and device=='cuda':
        raise RuntimeError('GPU endpoint parity failed. Inspect saved receipt and per-row differences.')


def watch():
    import fcntl
    with (OUT/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            prior=set((s,d) for s in (0,1) for d in ('cpu','cuda')
                      if (OUT/f'strict-seed-{s}'/d/'verified.json').is_file())
            for s,d in prior:
                if d=='cuda' and not read(OUT/f'strict-seed-{s}'/d/'verified.json')['score_parity']:
                    raise RuntimeError(f'seed {s} GPU verification needs review')
            if len(prior)==4:
                return
            runnable=[]
            for seed in (0,1):
                if pair(FACTORIAL,seed) is None:
                    continue
                if (seed,'cpu') not in prior:
                    runnable.append((seed,'cpu'))
                elif (seed,'cuda') not in prior and room(FACTORIAL)['ready']:
                    runnable.append((seed,'cuda'))
            if runnable:
                s,d=runnable[0]
                subprocess.run([sys.executable,'-B','-u',__file__,'--seed',str(s),'--device',d],check=True)
            else:
                q=read(FACTORIAL/'queue-status.json')
                if any(name.startswith('native-') for name in q['failures']):
                    raise RuntimeError('Training reported failed native arm; inspect queue-status.json')
                time.sleep(30)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--seed',type=int,choices=(0,1))
    parser.add_argument('--device',choices=('cpu','cuda'))
    opts=parser.parse_args()
    if opts.watch:watch()
    else:endpoint(opts.seed,opts.device)
