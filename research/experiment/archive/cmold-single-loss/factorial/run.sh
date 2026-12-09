#!/usr/bin/env bash
set -euo pipefail
cd /root/wzl/cmold-single-loss-2091
export PYTHONPATH="/root/wzl/sonar-ap50-flyby/scripts:/root/wzl/sonar-students-2655/tools/baselines:/root/wzl/sonar-teacher-cmold-2655/tools/baselines:/root/wzl/workflow_baselines/source:/root/wzl/envs/site-packages:/root/wzl/camera-coverage/tools/baselines"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR"
case "$1" in
  preflight) exec /usr/bin/python3 -B -u preflight.py ;;
  queue) exec /usr/bin/python3 -B -u schedule_arms.py >> queue.log 2>&1 ;;
  *) exit 2 ;;
esac
