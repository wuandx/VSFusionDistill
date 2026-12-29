#!/bin/bash
set -euo pipefail
cd /root/wzl/uxo-sonar-regime-fusion-lite
run=runs/uxo-sonar-regime-fusion-lite
export PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PYTHONPATH=/root/wzl/compact_camera_m_teacher/source:/root/wzl/envs/site-packages
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

/usr/bin/python3 -B -u tools/baselines/queue_uxo_regime_fusion_8seed.py --selftest-only >"$run/fusion-8seed-b8-selftest.log" 2>&1

lanes=("0,1" "2,3" "4,5" "6,7")
for i in 0 1 2 3; do
  nohup /usr/bin/python3 -B -u tools/baselines/queue_uxo_regime_fusion_8seed.py --seeds "${lanes[$i]}" >"$run/fusion-8seed-b8-lane$i.log" 2>&1 </dev/null &
  echo $! >"$run/8seed-lane$i.pid"
done
echo "LAUNCHED 4 parallel lanes for 8seed-b8 (24 runs total)"
