#!/bin/bash
set -euo pipefail
cd /root/wzl/uxo-sonar-regime-fusion-lite
run=runs/uxo-sonar-regime-fusion-lite/wave7-sonaraug-audit
mkdir -p "$run"
export PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PYTHONPATH=/root/wzl/compact_camera_m_teacher/source:/root/wzl/envs/site-packages
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 UXO_DETERMINISTIC=1

if [ ! -f "$run/selftest.json" ]; then
  /usr/bin/python3 -B -u tools/baselines/run_uxo_wave7_sonaraug_audit.py --selftest-only >"$run/selftest.log" 2>&1
fi

# 3 balanced lanes (each exactly 69,400 optimizer updates: 4 x 9,050 Wave7A + 2 x 16,600 Wave7B)
/usr/bin/python3 -B -u tools/baselines/run_uxo_wave7_sonaraug_audit.py \
  --jobs only-fog:0,only-fog:1,only-fog:2,only-gamma-speckle:0,b0-622:0,b0-622:1 \
  >>"$run/wave7-lane1.log" 2>&1 </dev/null &
/usr/bin/python3 -B -u tools/baselines/run_uxo_wave7_sonaraug_audit.py \
  --jobs only-stripe:0,only-stripe:1,only-stripe:2,only-gamma-speckle:1,b0-622:2,b0-622-sonaraug:0 \
  >>"$run/wave7-lane2.log" 2>&1 </dev/null &
/usr/bin/python3 -B -u tools/baselines/run_uxo_wave7_sonaraug_audit.py \
  --jobs generic-aug:0,generic-aug:1,generic-aug:2,only-gamma-speckle:2,b0-622-sonaraug:1,b0-622-sonaraug:2 \
  >>"$run/wave7-lane3.log" 2>&1 </dev/null &
wait
