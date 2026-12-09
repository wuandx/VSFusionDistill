#!/usr/bin/env bash
set -euo pipefail
archive="$(cd "$(dirname "$0")" && pwd)"
project="$(cd "$archive/../../.." && pwd)"
run_dir="$HOME/workspace/data/cmold-2077-paper-alignment"
cd "$run_dir"
exec 9>local-run.lock
flock -n 9
exec >> local-run.log 2>&1
export PYTHONPATH="$project/tools/baselines:$project/../声呐目标检测/code/VSFusionDistill"
export CMOLD_SOURCE="$run_dir/source"
export CMOLD_COCO_S="$HOME/.cache/torch/hub/checkpoints/yolox_s_8x8_300e_coco_20211121_095711-4592a793.pth"
export CMOLD_GPU_MODEL='5060 Ti'
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="$HOME/mycode/VSFusionDistill/.venv-gpu/bin/python"
for script in common.py run.py objective.py verify_loss.py audit_single.py check_config.py; do
    cp -- "$archive/$script" "$run_dir/$script"
done
date -Is
if [[ ! -f camera/complete.json ]]; then
    "$py" -B -u run.py camera
fi
"$py" -B -u audit_single.py camera
"$py" -B -u check_config.py camera
"$py" -B -u "$archive/accept_local.py" camera
if [[ ! -f fixed-batch.json ]]; then
    "$py" -B -u verify_loss.py
fi
cp fixed-batch.json "$archive/evidence/fixed-batch.json"
for seed in 0 1 2 3 4; do
    for arm in a c; do
        name="$arm-$seed"
        if [[ ! -f "$name/complete.json" ]]; then
            "$py" -B -u run.py "$arm" "$seed"
        fi
        "$py" -B -u check_config.py "$name"
        "$py" -B -u "$archive/accept_local.py" "$name"
    done
done
