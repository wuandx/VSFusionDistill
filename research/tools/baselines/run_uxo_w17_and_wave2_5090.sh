#!/bin/bash
set -euo pipefail
cd /root/wzl/uxo-sonar-regime-fusion-lite
run=runs/uxo-sonar-regime-fusion-lite
mkdir -p "$run/wave1/w1-7-c1-orig-w1/teacher-cache" "$run/wave2/teacher-cache"
export PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PYTHONPATH=/root/wzl/compact_camera_m_teacher/source:/root/wzl/envs/site-packages
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

# Prebuild shared Tcam teacher cache once before launching parallel lanes
/usr/bin/python3 -B -u -c "
import sys
from argparse import Namespace
from pathlib import Path
sys.path.insert(0, 'tools/baselines')
import run_uxo_sonar_regime_kd as rkd
import run_uxo_sonar_regime_shift as regime
ROOT = Path('.').resolve()
inputs = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition'
regime.SOURCE_DIR = inputs / 'recording-pairs-6-2-2'
regime.SPLIT_DIR = inputs / 'recording-pairs-sonar-regime-20261212'
rkd.ROOT = ROOT
rkd.R0 = regime
rkd.TCAM_CKPT = ROOT / 'runs/uxo-sonar-regime-fusion-lite/inputs/tcam.pth'
c1 = ROOT / 'runs/uxo-sonar-regime-fusion-lite/wave1/w1-7-c1-orig-w1/teacher-cache/tcam-ranked-train1445.pt'
c2 = ROOT / 'runs/uxo-sonar-regime-fusion-lite/wave2/teacher-cache/tcam-ranked-train1445.pt'
if not c1.is_file():
    rkd.CACHE_PATH = c1
    rkd.cmd_teacher_cache(Namespace())
if not c2.is_file():
    import shutil
    shutil.copy2(c1, c2)
print('TEACHER CACHE READY', flush=True)
" >"$run/wave2/cache-build.log" 2>&1

# Launch 3 parallel lanes: W1-7 (C1-orig-w1) + Wave 2 (B0-SonarAug & C1-zs-SonarAug)
/usr/bin/python3 -B -u tools/baselines/run_uxo_wave1_ablations.py --jobs "w1-7-c1-orig-w1:0,w1-7-c1-orig-w1:1,w1-7-c1-orig-w1:2" >"$run/wave1/w1-7-lane.log" 2>&1 </dev/null &
/usr/bin/python3 -B -u tools/baselines/run_uxo_wave2_sonaraug.py --jobs "b0-sonaraug:0,b0-sonaraug:1,b0-sonaraug:2" >"$run/wave2/b0-sonaraug.log" 2>&1 </dev/null &
/usr/bin/python3 -B -u tools/baselines/run_uxo_wave2_sonaraug.py --jobs "c1-zs-sonaraug:0,c1-zs-sonaraug:1,c1-zs-sonaraug:2" >"$run/wave2/c1-zs-sonaraug.log" 2>&1 </dev/null &
wait
