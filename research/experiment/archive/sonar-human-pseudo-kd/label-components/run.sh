#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
work="$HOME/workspace/data/sonar-human-pseudo-kd"
exp=experiment/archive/sonar-human-pseudo-kd/label-components
exec 9>"$work/queue.lock"
flock 9
export PYTHONPATH="$PWD/tools/baselines:$PWD/../声呐目标检测/code/VSFusionDistill"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for seed in 0 1; do
    for kind in pseudo-class pseudo-box; do
        /home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python -B -u "$exp/train_arm.py" "$kind" "$seed" >> "$work/$kind-a-$seed.log" 2>&1
    done
done

