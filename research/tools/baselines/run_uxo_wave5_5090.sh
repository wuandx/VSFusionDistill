#!/bin/bash
set -euo pipefail
cd /root/wzl/uxo-sonar-regime-fusion-lite
run=runs/uxo-sonar-regime-fusion-lite/wave5-spatial-kd
mkdir -p "$run"
export PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PYTHONPATH=/root/wzl/compact_camera_m_teacher/source:/root/wzl/envs/site-packages
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 UXO_DETERMINISTIC=1

if [ ! -f "$run/selftest.json" ]; then
  /usr/bin/python3 -B -u tools/baselines/run_uxo_wave5_spatial_kd.py --selftest-only >"$run/selftest.log" 2>&1
fi

/usr/bin/python3 -B -u tools/baselines/run_uxo_wave5_spatial_kd.py --jobs self-kd:0,self-kd:1,self-kd:2 >>"$run/wave5-self-kd.log" 2>&1 </dev/null &
/usr/bin/python3 -B -u tools/baselines/run_uxo_wave5_spatial_kd.py --jobs dablog-kd:0,dablog-kd:1,dablog-kd:2 >>"$run/wave5-dablog-kd.log" 2>&1 </dev/null &
wait
