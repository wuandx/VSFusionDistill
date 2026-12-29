#!/bin/bash
set -euo pipefail
cd /root/wzl/uxo-sonar-regime-fusion-lite
run=runs/uxo-sonar-regime-fusion-lite
exec >>"$run/parallel-handoff.log" 2>&1
exec 8>parallel.lock
flock -n 8
input="$run/inputs/b0-sonar-seed1.pth"
held="$input.handoff"
restore() { if [ -f "$held" ]; then mv "$held" "$input"; fi; }
trap restore EXIT
test ! -e "$run/pilot/b0-sonar-seed1/status.json"
# Gate the legacy process before it can load seed 1.
mv "$input" "$held"
while pgrep -f '^/usr/bin/python3 -B -u tools/baselines/queue_uxo_regime_fusion_pilot.py$' >/dev/null; do sleep 2; done
restore
grep -Fx 'PHASE completed c1-zs-seed0' "$run/fusion-pilot.log"
test -s "$run/pilot/c1-zs-seed0/status.json"
test -s "$run/pilot/c1-zs-seed0/raw_epoch_20.pth"
export PATH=/usr/lib/wsl/lib:$PATH
export PYTHONPATH=/root/wzl/compact_camera_m_teacher/source:/root/wzl/envs/site-packages
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for seed in 1 2; do
  /usr/bin/python3 -B -u tools/baselines/queue_uxo_regime_fusion_pilot.py --seed "$seed" >"$run/fusion-pilot-seed$seed.log" 2>&1 &
  if [ "$seed" = 1 ]; then first=$!; else second=$!; fi
done
result=0
wait "$first" || result=1
wait "$second" || result=1
exit "$result"
