#!/usr/bin/env bash
set -euo pipefail

run_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
project="$(cd -- "$run_dir/../.." && pwd)"
python_bin="${SONAR_BUDGET_PYTHON:-/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python}"
export PYTHONPATH="$project/tools/baselines:$project/../声呐目标检测/code/VSFusionDistill${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd -- "$run_dir"
mkdir -p logs
exec 9>logs/students.lock
flock -n 9

for seed in 0 1 2; do
    for budget in 210 420; do
        stage1="shared/seed-$seed/budget-$budget/stage1/complete.json"
        [[ -s "$stage1" ]] || { echo "Missing verified core stage: $stage1" >&2; exit 1; }
        for arm in a c; do
            output="seed-$seed/budget-$budget/$arm"
            if [[ -s "$output/complete.json" && -s "$output/predictions.json" && -s "$output/evaluated-ids.json" ]]; then
                continue
            fi
            log="logs/seed-${seed}-core${budget}-${arm}-$(date +%Y%m%d-%H%M%S).log"
            echo "$(date -Is) seed=$seed budget=$budget arm=$arm"
            "$python_bin" -B -u stage2.py --seed "$seed" --budget "$budget" --arm "$arm" >"$log" 2>&1
            [[ -s "$output/complete.json" && -s "$output/predictions.json" && -s "$output/evaluated-ids.json" ]]
        done
        "$python_bin" -B verify_pair.py --seed "$seed" --budget "$budget"
    done
done
