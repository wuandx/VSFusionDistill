#!/bin/bash
set -euo pipefail
cd /root/wzl/uxo-sonar-regime-fusion-lite
run=runs/uxo-sonar-regime-fusion-lite/wave9-kd-controls
mkdir -p "$run"
export PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PYTHONPATH=/root/wzl/compact_camera_m_teacher/source:/root/wzl/envs/site-packages
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 UXO_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ ! -f "$run/selftest.json" ]; then
  /usr/bin/python3 -B -u tools/baselines/run_uxo_wave9_kd_controls.py --selftest-only >"$run/selftest.log" 2>&1
fi

/usr/bin/python3 -B -c '
import json, sys
d = json.load(open("runs/uxo-sonar-regime-fusion-lite/wave9-kd-controls/selftest.json"))
assert d.get("passed") is True, "selftest.json did not pass!"
'

# 3 arm-parallel lanes (each 8 x 9,050 = 72,400 optimizer updates, ~6h wall time on RTX 5090 D v2)
/usr/bin/python3 -B -u tools/baselines/run_uxo_wave9_kd_controls.py \
  --jobs b-obj-only:0,b-obj-only:1,b-obj-only:2,b-obj-only:3,b-obj-only:4,b-obj-only:5,b-obj-only:6,b-obj-only:7 \
  >>"$run/wave9-lane-b.log" 2>&1 </dev/null &
echo $! >"$run/wave9-lane-b.pid"

/usr/bin/python3 -B -u tools/baselines/run_uxo_wave9_kd_controls.py \
  --jobs c-cls-mean:0,c-cls-mean:1,c-cls-mean:2,c-cls-mean:3,c-cls-mean:4,c-cls-mean:5,c-cls-mean:6,c-cls-mean:7 \
  >>"$run/wave9-lane-c.log" 2>&1 </dev/null &
echo $! >"$run/wave9-lane-c.pid"

/usr/bin/python3 -B -u tools/baselines/run_uxo_wave9_kd_controls.py \
  --jobs e-cls-shuf:0,e-cls-shuf:1,e-cls-shuf:2,e-cls-shuf:3,e-cls-shuf:4,e-cls-shuf:5,e-cls-shuf:6,e-cls-shuf:7 \
  >>"$run/wave9-lane-e.log" 2>&1 </dev/null &
echo $! >"$run/wave9-lane-e.pid"

echo "LAUNCHED 3 parallel arm lanes for Wave 9 KD Controls (B/C/E x seed 0..7 = 24 runs)"
wait
