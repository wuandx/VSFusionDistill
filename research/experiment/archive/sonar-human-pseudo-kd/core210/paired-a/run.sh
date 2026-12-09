#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd -- "$here/../../../../.." && pwd)
trial=${1:?provide the Core210 runtime directory}
work="$trial/paired-a"
mkdir -p -- "$work"
exec 9>"$work/queue.lock"
flock -n 9
export PYTHONPATH="$project/tools/baselines:$project/../声呐目标检测/code/VSFusionDistill"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="$trial/venv/bin/python"
"$py" -B -u "$here/prepare.py"
for arm in core86 core210; do
    printf '%s Starting %s\n' "$(date -Is)" "$arm"
    "$py" -B -u "$here/train.py" "$arm" "$work" "$trial/coco-s.pth" >> "$work/$arm.log" 2>&1
    cp -- "$work/$arm.log" "$here/evidence/$arm/train.log"
done
"$py" -B -u "$here/score.py"
