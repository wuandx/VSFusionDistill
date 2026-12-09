#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
exec 9>polar2-seed0.lock
flock -n 9
exec >> queue.log 2>&1
phase=input-preflight
trap 'code=$?; printf "{\"phase\":\"%s\",\"exit_code\":%d}\n" "$phase" "$code" > queue-exit.tmp; mv queue-exit.tmp queue-exit.json' EXIT
source env.sh
export PYTHONPATH="$PWD/runtime:$PYTHONPATH"
export CMOLD_SOURCE="$PWD/source" CMOLD_GPU_MODEL='5090 D v2'
date -Is
python3 -B -u prepare_run.py
phase=fixed-batch
python3 -B -u verify_loss.py
for arm in a c; do
    phase="$arm-0-train"
    if [[ ! -f "$arm-0/complete.json" ]]; then
        python3 -B -u run.py "$arm" 0
    fi
    phase="$arm-0-accept"
    python3 -B -u check_config.py "$arm-0"
    python3 -B -u finalize.py "$arm-0"
done
phase=complete
