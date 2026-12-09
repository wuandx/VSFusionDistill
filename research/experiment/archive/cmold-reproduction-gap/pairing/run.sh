#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/tools/baselines:$PWD/../声呐目标检测/code/VSFusionDistill"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
base=experiment/archive/cmold-reproduction-gap
python=/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python
while ! test -s "$base/representation/training-results.json"; do sleep 40; done
"$python" -B "$base/pairing/control.py" plan
for seed in 0 1; do "$python" -B "$base/pairing/control.py" train --seed "$seed"; done
"$python" -B "$base/pairing/control.py" collect
