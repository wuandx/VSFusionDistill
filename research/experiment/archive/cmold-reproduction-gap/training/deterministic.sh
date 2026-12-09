#!/bin/bash
set -euo pipefail
cd /root/wzl/cmold-gap-2091
exec > deterministic-launch.log 2>&1
export PYTHONPATH="/root/wzl/sonar-ap50-flyby/scripts:/root/wzl/sonar-students-2655/tools/baselines:/root/wzl/sonar-teacher-cmold-2655/tools/baselines:/root/wzl/workflow_baselines/source:/root/wzl/envs/site-packages:/root/wzl/camera-coverage/tools/baselines"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for n in 1 2; do
  for obj in native eq21 eq21_23; do
    if test -s "deterministic-$obj-$n/determinism.json"; then continue; fi
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) < 7900 )); do sleep 30; done
    /usr/bin/python3 -B -u deterministic.py "$obj" "$n" > "deterministic-$obj-$n.log" 2>&1
  done
done
echo completed
