"""Finish the preregistered seed replays and diagnostics as frozen endpoints arrive."""
import argparse
from datetime import datetime, timezone
import json
import msvcrt
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
F=HERE.parent/'factorial'
PAIR=HERE.parent/'paired-coverage'
NATIVE=HERE.parent/'native-localization'
WSL=['wsl','-d','Ubuntu-22.04','-e','env','PYTHONDONTWRITEBYTECODE=1','CUBLAS_WORKSPACE_CONFIG=:4096:8',
     'PYTHONPATH=tools/baselines:../声呐目标检测/code/VSFusionDistill','/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python','-B']
UV=['uv','run','--isolated','--with','pycocotools==2.0.11','python','-B']


def run(command):
    print(datetime.now(timezone.utc).isoformat(timespec='seconds'),command[0],command[-1],flush=True)
    subprocess.run(command,cwd=ROOT,check=True,timeout=3600)


def refresh():
    report=F/'results.json'
    if not report.is_file():return False
    arms=json.loads(report.read_bytes())['arms']
    expected=[(f'{loss}-{side}-{seed}',e) for seed in (0,1) for e in (50,200)
              for loss in ('native','eq21') for side in ('a','c')]
    local=HERE/'local-gpu'
    for name,e in expected:
        if (local/f'{name}-{e:03d}.zip').is_file():continue
        seed=name[-1]
        if name not in arms and (e!=50 or not (F/f'seed-{seed}-epoch050.json').is_file()):continue
        run([sys.executable,'-B',str(HERE/'stage.py'),name,str(e)])
        run(WSL+[str((HERE/'replay.py').relative_to(ROOT)).replace('\\','/'),name,str(e)])
    inputs=[report,*local.glob('*.zip')]
    def stale(out):
        return not out.exists() or max(p.stat().st_mtime_ns for p in inputs)>out.stat().st_mtime_ns
    for worker,out in [(PAIR/'factorial_ranking.py',PAIR/'factorial-accepted-ranks.json'),
                       (PAIR/'offscreen.py',PAIR/'offscreen-accepted.json')]:
        if stale(out):run(UV+[str(worker),'--out',str(out)])
    if stale(HERE/'accepted.json'):run(UV+[str(HERE/'score.py'),str(local),'--out',str(HERE/'accepted.json')])
    for seed in (0,1):
        sub=NATIVE/f'strict-seed-{seed}'/'cuda'
        dest=PAIR/f'strict-seed-{seed}-coordinate-cuda.json'
        proof=sub/f'seed-{seed}-evidence.zip'
        if proof.is_file() and not dest.is_file():run([sys.executable,'-B',str(PAIR/'coordinate.py'),str(proof),str(dest)])
    return len(arms)==16 and all((local/f'{n}-{e:03d}.zip').is_file() for n,e in expected)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    opt=parser.parse_args()
    if not opt.watch:refresh()
    else:
        with (HERE/'.sync.lock').open('a+b') as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            while True:
                try:
                    if refresh():break
                except (subprocess.SubprocessError,OSError,ValueError) as exc:
                    print('will retry',repr(exc),flush=True)
                time.sleep(60)
