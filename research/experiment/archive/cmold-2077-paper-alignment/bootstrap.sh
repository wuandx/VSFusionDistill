#!/usr/bin/env bash
set -euo pipefail
cd /root/wzl/cmold-2077-paper-alignment
source env.sh
exec 9>bootstrap.lock
flock -n 9
exec >>bootstrap.log 2>&1
if [[ ! -f inputs.json ]]; then
    python3 -B -u prepare.py
fi
if [[ ! -f finetune/complete.json ]]; then
    python3 -B -u run.py finetune
fi
if [[ ! -f camera/complete.json ]]; then
    python3 -B -u run.py camera
fi
