#!/usr/bin/env bash
set -euo pipefail
archive="$(cd "$(dirname "$0")" && pwd)"
work="$HOME/workspace/data/cmold-2077-paper-alignment"
cd "$work"
exec 8>resume-supervisor.lock
flock -n 8
bash "$archive/run_local.sh" &
trainer=$!
for ((i = 0; i < 40; i++)); do
    if ! kill -0 "$trainer" 2>/dev/null; then
        wait "$trainer"
        exit
    fi
    if ! flock -n local-run.lock -c true; then
        python3 -B -u "$archive/local_progress.py" >> resume-progress.log 2>&1 &
        progress=$!
        status=0
        wait "$trainer" || status=$?
        wait "$progress" || true
        exit "$status"
    fi
    sleep 0.25
done
wait "$trainer"
