#!/bin/bash
set -euo pipefail
cd /root/wzl/uxo-sonar-regime-fusion-lite
run=runs/uxo-sonar-regime-fusion-lite/wave8-sf-dqe-pilot
mkdir -p "$run"
export PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PYTHONPATH=/root/wzl/compact_camera_m_teacher/source:/root/wzl/envs/site-packages
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

if [ ! -f "$run/selftest.json" ]; then
  /usr/bin/python3 -B -u tools/baselines/run_uxo_wave8_sf_dqe_pilot.py --selftest-only >"$run/selftest.log" 2>&1
fi

/usr/bin/python3 -B -u tools/baselines/run_uxo_wave8_sf_dqe_pilot.py --jobs w8-b0-sfdqe-nogconf:0,w8-b0-sfdqe-nogconf:1,w8-b0-sfdqe-nogconf:2 >>"$run/wave8-lane1.log" 2>&1 </dev/null &
echo $! >"$run/wave8-lane1.pid"
/usr/bin/python3 -B -u tools/baselines/run_uxo_wave8_sf_dqe_pilot.py --jobs w8-sonaraug-sfdqe:0,w8-sonaraug-sfdqe:1,w8-sonaraug-sfdqe:2 >>"$run/wave8-lane2.log" 2>&1 </dev/null &
echo $! >"$run/wave8-lane2.pid"
/usr/bin/python3 -B -u tools/baselines/run_uxo_wave8_sf_dqe_pilot.py --jobs w8-b0-sfdqe:0,w8-b0-sfdqe:1,w8-b0-sfdqe:2 >>"$run/wave8-lane3.log" 2>&1 </dev/null &
echo $! >"$run/wave8-lane3.pid"

echo "LAUNCHED 3 parallel lanes for Wave 8A SF-DQE Pilot (9 runs)"
wait
