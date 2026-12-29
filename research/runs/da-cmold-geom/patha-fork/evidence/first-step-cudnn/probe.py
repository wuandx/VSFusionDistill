"""Run the two native one-update G1 probes with only cuDNN determinism enabled."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

SITE = Path('/root/wzl/da-cmold-geom-patha-fork')
ENTRY = SITE / 'tools/da_cmold_geom_patha_fork.py'
LABEL = 'cudnn-deterministic-only'


def run_one(cache):
    import torch
    before = dict(
        global_determinism=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        cublas_workspace=os.getenv('CUBLAS_WORKSPACE_CONFIG'),
    )
    if before != dict(global_determinism=False, cudnn_deterministic=False, cudnn_benchmark=False,
                      cuda_matmul_tf32=False, cudnn_tf32=True, cublas_workspace=None):
        raise RuntimeError(f'Native environment differs from preflight: {before}')
    torch.backends.cudnn.deterministic = True
    # Observe an SGD step without changing its inputs. The original probe already
    # synchronizes and hashes gradients and pre/post model state at this update.
    import run_da_cmold_phase1 as phase1
    original_optimizer = phase1.build_sgd_yolox
    snapshots = {}
    def instrumented_optimizer(model, *args, **kwargs):
        optimizer = original_optimizer(model, *args, **kwargs)
        def capture(label):
            snapshots[label] = {
                name: hashlib.sha256(param.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                for name, param in model.named_parameters()
            }
        optimizer.register_step_pre_hook(lambda *unused: capture('pre_parameter_sha256'))
        optimizer.register_step_post_hook(lambda *unused: capture('post_parameter_sha256'))
        return optimizer
    phase1.build_sgd_yolox = instrumented_optimizer
    sys.argv = [str(ENTRY), 'probe', '--determinism', 'native', '--seed', '1',
                '--precache', cache, '--probe-steps','1','--replica', LABEL,
                '--sonar-dir','/root/wzl/sonar-teacher-cmold-2655/data',
                '--camera-dir','/root/wzl/camera-teacher-train2655-val885/data',
                '--orig-repo','/root/wzl/workflow_baselines/source',
                '--coco-s-ckpt','/root/wzl/sonar_s_baseline_4787/assets/checkpoints/yolox_s_coco.pth',
                '--bcam-m-ckpt','/root/wzl/camera-teacher-train2655-val885/train/raw_epoch_50.pth',
                '--out-root',str(SITE/'runs')]
    runpy.run_path(str(ENTRY), run_name='__main__')
    folder=SITE/'runs'/'seed-1'/f'probe-native-{cache}-{LABEL}'
    target=folder/'step_parameters.json'
    if not snapshots and target.is_file():
        return
    if set(snapshots) != {'pre_parameter_sha256','post_parameter_sha256'}:
        raise RuntimeError('First-update parameter instrumentation did not run')
    record={'sha256_definition':'SHA-256 of contiguous CPU tensor value bytes, one key per named parameter',
            'before_cudnn_override':before,'precache':cache,**snapshots}
    data=json.dumps(record,indent=2)+'\n'
    if target.is_file():
        if target.read_text()!=data: raise ValueError('existing parameter evidence differs')
    else:
        with target.open('x') as out: out.write(data)


def wait_for_gpu():
    consecutive=0
    while consecutive < 2:
        tool='/usr/lib/wsl/lib/nvidia-smi'
        clients=subprocess.run([tool,'--query-compute-apps=pid','--format=csv,noheader,nounits'],
                               text=True,capture_output=True)
        info=subprocess.run([tool,'--query-gpu=utilization.gpu,memory.free','--format=csv,noheader,nounits'],
                             text=True,capture_output=True)
        pairs=info.stdout.strip().replace(' ','').split(',')
        if clients.returncode==info.returncode==0 and not clients.stdout.strip() and len(pairs)==2 and all(x.isdigit() for x in pairs) and int(pairs[0])<=15 and int(pairs[1])>=8192:
            consecutive+=1
            if consecutive==2:return
            time.sleep(3)
        else:
            consecutive=0
            time.sleep(30)


def run_stage():
    import tempfile
    os.chdir(SITE)
    stage='cudnn-first-step'
    with (SITE/'queue/stage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        attempt=Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+stage+'-',dir='queue'))
        def record(state,arm,code=0):
            signal=dict(timestamp=datetime.now(timezone.utc).isoformat(),stage=stage,arm=arm,state=state,
                        attempt=str(attempt), exit_code=code)
            for dest in (attempt/'status.json', Path('queue')/(stage+'.json')):
                tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(signal)+'\n');tmp.replace(dest)
        arm='preflight'
        with (attempt/'queue.log').open('x') as log:
            try:
                for manifest in ('source.sha256','cudnn-first-step.sha256'):
                    subprocess.run(['sha256sum','--check','--strict',manifest],stdout=log,stderr=log,check=True)
                for arm in ('off','on'):
                    record('waiting_for_gpu',arm)
                    wait_for_gpu()
                    record('running',arm)
                    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
                             PYTHONPATH='/root/wzl/da-cmold-geom/tools/baselines:/root/wzl/workflow_baselines/source:/root/wzl/envs/site-packages')
                    with (attempt/(arm+'.log')).open('x') as out:
                        subprocess.run([sys.executable,'-Bu',__file__,'one',arm],env=env,stdout=out,stderr=out,check=True)
                record('complete',arm)
            except BaseException as e:
                print(repr(e),file=log,flush=True)
                record('failed',arm,getattr(e,'returncode',1));raise


if __name__=='__main__':
    if sys.argv[1:]==['stage']:
        run_stage()
    elif len(sys.argv)==3 and sys.argv[1]=='one' and sys.argv[2] in ('off','on'):
        run_one(sys.argv[2])
    else:
        raise SystemExit('Expected stage or one {off,on}')
