#!/usr/bin/env bash
# Train the D/E arms of the instance-aligned protocol with the verified local runner.
# Usage: bash run_instance_local.sh d 0 && bash run_instance_local.sh e 0
set -euo pipefail
archive="$(cd "$(dirname "$0")" && pwd)"
project="$(cd "$archive/../../.." && pwd)"
run_dir="$HOME/workspace/data/cmold-2077-paper-alignment"
arm="${1:?arm d|e}"
seed="${2:-0}"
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
for script in common.py run.py objective.py kd_instance.py verify_instance.py run_instance.py; do
    cp -- "$archive/$script" "$run_dir/$script"
done
if [[ ! -f fixed-batch-instance.json ]]; then
    "$py" -B -u verify_instance.py
fi
date -Is
"$py" -B -u run_instance.py "$arm" "$seed"
date -Is
