#!/usr/bin/env bash
set -Eeuo pipefail
job_root=$(cd -- "$(dirname -- "$0")/../../../../../.." && pwd)
study="$job_root/workflow/experiment/archive/sonar-human-pseudo-kd/core420/paired-a"
source /root/wzl/cmold-2077-polar2-seed0/env.sh
export PYTHONPATH="$job_root/workflow/tools/baselines:$job_root/source:$PYTHONPATH"
export TZ=Asia/Shanghai
export PATH="/usr/lib/wsl/lib:$PATH"
exec >> "$job_root/queue.log" 2>&1
date -Is
python3 -B -u "$study/job.py" "$job_root/board" "$job_root/coco-s.pth"
