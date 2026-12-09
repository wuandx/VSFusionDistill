#!/usr/bin/env bash
set -Eeuo pipefail
job_root=/root/wzl/sonar-core420-paired-a
study=$(cd -- "$(dirname -- "$0")" && pwd)
work="$job_root/board/core420-merged-finetune"
mkdir -p -- "$work"
source /root/wzl/cmold-2077-polar2-seed0/env.sh
export PYTHONPATH="$job_root/workflow/tools/baselines:$job_root/source:$PYTHONPATH"
export TZ=Asia/Shanghai
export PATH="/usr/lib/wsl/lib:$PATH"
exec >> "$work/train.log" 2>&1
date -Is
python3 -B -u "$study/job.py" "$work" "$job_root/coco-s.pth" "$study/core420-start.pth"
