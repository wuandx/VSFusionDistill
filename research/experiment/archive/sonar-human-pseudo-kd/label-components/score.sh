#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
exec 9>"$HOME/workspace/data/sonar-human-pseudo-kd/queue.lock"
flock 9
export PYTHONPATH="$PWD/tools/baselines:$PWD/../声呐目标检测/code/VSFusionDistill"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python -B -u experiment/archive/sonar-human-pseudo-kd/label-components/evaluate.py

