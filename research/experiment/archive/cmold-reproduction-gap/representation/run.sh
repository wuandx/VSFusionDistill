#!/bin/bash
set -euo pipefail
base="$HOME/workspace/data/cmold-gap-raw-fan-384"
test -s "$base/freeze.json"
export PYTHONPATH="$PWD/tools/baselines:$PWD/../声呐目标检测/code/VSFusionDistill"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
script=experiment/archive/cmold-reproduction-gap/representation/train_representation.py
exec 9>"$base/training.lock"
flock -n 9
for seed in 0 1; do
  for mode in raw fan; do
    for arm in a c; do
      id="$mode-$arm-$seed"
      if test -s "$base/$id/complete.json"; then continue; fi
      test ! -e "$base/$id"
      /home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python -B -u "$script" train --mode "$mode" --arm "$arm" --seed "$seed" > "$base/$id.log" 2>&1
    done
  done
done
echo complete
