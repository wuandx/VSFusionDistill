#!/usr/bin/env bash
# Round-2 queue for the instance-aligned protocol.
# Waits for e-0/complete.json, applies the decision table, launches what it says,
# scores every finished model on Test885 once, and writes queue-status.json.
set -uo pipefail
archive="/mnt/d/agent_workspace/水下/声呐目标检测_workflow/experiment/archive/cmold-2077-paper-alignment"
evidence="/mnt/d/agent_workspace/水下/声呐目标检测_workflow/experiment/archive/cmold-instance-aligned-kd-2077"
run_dir="$HOME/workspace/data/cmold-2077-paper-alignment"
cd "$run_dir"
export PYTHONPATH="/mnt/d/agent_workspace/水下/声呐目标检测_workflow/tools/baselines:/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill:$run_dir"
export CMOLD_SOURCE="$run_dir/source"
export CMOLD_COCO_S="$HOME/.cache/torch/hub/checkpoints/yolox_s_8x8_300e_coco_20211121_095711-4592a793.pth"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cp -- "$archive/decide_instance.py" "$run_dir/decide_instance.py"
status() { python3 -c "import json,sys;json.dump(dict(phase=sys.argv[1],detail=sys.argv[2],at=__import__('datetime').datetime.now().isoformat(timespec='seconds')),open('queue-status.json','w'),ensure_ascii=False,indent=2)" "$1" "$2"; }
log() { echo "$(date -Is) $*" >> round2-queue.log; }
status waiting-for-e0 "queue started"
while [[ ! -f e-0/complete.json ]]; do
    if ! pgrep -f "run_instance.py e" > /dev/null; then
        status stopped "e-0 process is gone and complete.json is missing"
        log "e-0 died without complete.json"; exit 1
    fi
    sleep 120
done
log "e-0 complete"
python3 "$archive/coverage_instance.py" . d-0 e-0 >> round2-queue.log 2>&1
python3 "$archive/decide_instance.py" . "$evidence/analysis/seed0-decision.json" >> round2-queue.log 2>&1
status decided "seed0-decision.json written"
while pgrep -f "run_instance.py" > /dev/null; do sleep 30; done
launch=$(python3 -c "import json;print(' '.join(json.load(open('$evidence/analysis/seed0-decision.json'))['launch']))")
log "launch list: $launch"
if [[ -z "$launch" ]]; then
    status idle "decision launched nothing; see seed0-decision.json"
    exit 0
fi
for pair in $launch; do
    arm="${pair%-*}"; seed="${pair#*-}"
    status training "$pair"
    log "start $pair"
    bash "$archive/run_instance_local.sh" "$arm" "$seed" >> round2-queue.log 2>&1
    if [[ ! -f "$pair/complete.json" ]]; then
        status failed "$pair did not produce complete.json"
        log "FAIL $pair"; exit 1
    fi
    python3 "$archive/coverage_instance.py" . "$pair" >> round2-queue.log 2>&1
    status scoring "$pair"
    log "score $pair on Test885"
    if [[ ! -d "$pair/test885" ]]; then
        "$HOME/mycode/VSFusionDistill/.venv-gpu/bin/python" -B "$archive/score_test885.py" "$pair" >> round2-queue.log 2>&1 || log "score_test885 failed for $pair (kept training result)"
    fi
done
status done "round 2 finished: $launch"
log "round 2 done"
