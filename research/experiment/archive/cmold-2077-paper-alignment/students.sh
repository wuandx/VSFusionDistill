#!/usr/bin/env bash
set -euo pipefail
cd /root/wzl/cmold-2077-paper-alignment
source env.sh
exec 9>students.lock
flock -n 9
exec >>students.log 2>&1
while [[ ! -f camera/complete.json || ! -f finetune/complete.json ]]; do sleep 30; done
python3 -B -u verify_loss.py
python3 -B -u schedule_students.py
