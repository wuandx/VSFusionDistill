#!/bin/bash
set -euo pipefail
cd /root/wzl/uxo-sonar-regime-fusion-lite
run=runs/uxo-sonar-regime-fusion-lite/wave1
mkdir -p "$run"
export PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PYTHONPATH=/root/wzl/compact_camera_m_teacher/source:/root/wzl/envs/site-packages
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

# Step 1: Zero-training W1-4 (Abl-PostNMS) if not already done
if [ ! -f "$run/w1-4-postnms/summary.json" ]; then
  /usr/bin/python3 -B -u tools/baselines/run_uxo_wave1_postnms.py >"$run/w1-4-postnms.log" 2>&1
fi

# Step 2: 4 parallel lanes for 18 training runs (W1-1, W1-2, W1-3, W1-5, W1-6, W1-7 x seed 0..2)
lanes=(
  "w1-1-nogconf:0,w1-1-nogconf:1,w1-1-nogconf:2,w1-2-noiqm:0,w1-2-noiqm:1"
  "w1-2-noiqm:2,w1-3-noneck:0,w1-3-noneck:1,w1-3-noneck:2,w1-5-noclsdrop:0"
  "w1-5-noclsdrop:1,w1-5-noclsdrop:2,w1-6-unfrozenhead:0,w1-6-unfrozenhead:1"
  "w1-6-unfrozenhead:2,w1-7-c1-orig-w1:0,w1-7-c1-orig-w1:1,w1-7-c1-orig-w1:2"
)
for i in 0 1 2 3; do
  /usr/bin/python3 -B -u tools/baselines/run_uxo_wave1_ablations.py --jobs "${lanes[$i]}" >"$run/wave1-lane$i.log" 2>&1 </dev/null &
  echo $! >"$run/wave1-lane$i.pid"
done
echo "LAUNCHED 4 parallel lanes for Wave 1 (18 training runs)"
wait
