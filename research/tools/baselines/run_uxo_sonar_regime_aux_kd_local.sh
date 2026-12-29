#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/lib/wsl/lib:$PATH"
export UXO_A_ROOT=/mnt/d/agent_workspace/水下/声呐目标检测_workflow
export UXO_A_REPO=/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0
cd "$UXO_A_ROOT"
exec 9>runs/uxo-sonar-regime-aux-kd/local-queue.lock
flock -n 9 || exit 73
exec /home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python -B -u tools/baselines/run_uxo_sonar_regime_aux_kd_queue.py >> runs/uxo-sonar-regime-aux-kd/queue.log 2>&1
