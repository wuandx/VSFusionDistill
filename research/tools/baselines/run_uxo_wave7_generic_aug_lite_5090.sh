#!/bin/bash
set -euo pipefail
cd /root/wzl/uxo-sonar-regime-fusion-lite
run=runs/uxo-sonar-regime-fusion-lite/wave7-generic-aug-lite
mkdir -p "$run"
export PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PYTHONPATH=/root/wzl/compact_camera_m_teacher/source:/root/wzl/envs/site-packages
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

if [ ! -f "$run/selftest.json" ]; then
  /usr/bin/python3 -B -u tools/baselines/run_uxo_wave7_generic_aug_lite.py --selftest-only >"$run/selftest.log" 2>&1
fi

for s in 0 1 2; do
  /usr/bin/python3 -B -u tools/baselines/run_uxo_wave7_generic_aug_lite.py --seeds "$s" >>"$run/lane-seed$s.log" 2>&1 </dev/null &
  echo $! >"$run/lane-seed$s.pid"
done
echo "LAUNCHED 3 parallel lanes for wave7-generic-aug-lite (seed 0, 1, 2)"
wait
