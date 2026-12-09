#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
exp=experiment/archive/sonar-human-pseudo-kd
work="$HOME/workspace/data/sonar-human-pseudo-kd"
mkdir -p "$work"
exec 9>"$work/queue.lock"
flock 9
export PYTHONPATH="$PWD/tools/baselines:$PWD/../声呐目标检测/code/VSFusionDistill"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python=/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python
if [ "$#" -eq 0 ]; then set -- core camera; fi
for arm in "$@"; do
    "$python" -B -u "$exp/local_worker.py" "$arm" >>"$work/$arm.log" 2>&1
done

