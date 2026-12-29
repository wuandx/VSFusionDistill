#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/lib/wsl/lib:$PATH"
export UXO_A_ROOT=/root/wzl/uxo-sonar-regime-aux-kd-20261214
export UXO_A_REPO=/root/wzl/compact_camera_m_teacher/source
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0
cd "$UXO_A_ROOT"
exec /root/pby/code/VSFusionDistill/.venv-gpu/bin/python -B -u \
  tools/baselines/run_uxo_sonar_regime_aux_kd_queue.py \
  >> runs/uxo-sonar-regime-aux-kd/queue.log 2>&1
