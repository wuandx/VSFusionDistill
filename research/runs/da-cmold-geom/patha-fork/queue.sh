#!/usr/bin/env bash
# Run one registered G1 experiment stage on the 5090. Repeating a stage checks
# completed outputs and resumes an incomplete arm from its committed checkpoint.
set -Eeuo pipefail
umask 077

site=/root/wzl/da-cmold-geom-patha-fork
historical=/root/wzl/da-cmold-geom/tools/baselines
results="$site/runs"
stage=${1:?expected probe-native, repeat-native, probe-strict, train-native or train-strict}
case "$stage" in
    probe-native|probe-strict|train-native|train-strict)
        [[ $# == 1 ]] || exit 64 ;;
    repeat-native)
        repeat_steps=${2:-1}
        [[ $# -le 2 && "$repeat_steps" =~ ^[1-9][0-9]*$ ]] || exit 64
        (( repeat_steps <= 3320 )) || exit 64 ;;
    *) exit 64 ;;
esac
cd "$site"
mkdir -p queue "$results"
exec 9>queue/stage.lock
flock -n 9 || { echo 'Another project stage owns the GPU queue lock' >&2; exit 75; }
attempt=$(mktemp -d "queue/$(date -u +%Y%m%dT%H%M%SZ)-${stage}-XXXXXX")
exec >>"$attempt/queue.log" 2>&1
python=/usr/bin/python3
export PYTHONPATH="$historical:/root/wzl/workflow_baselines/source:/root/wzl/envs/site-packages"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PATH="/usr/lib/wsl/lib:/usr/local/bin:/usr/bin:/bin"
common=(--out-root "$results" --sonar-dir /root/wzl/sonar-teacher-cmold-2655/data
        --camera-dir /root/wzl/camera-teacher-train2655-val885/data
        --orig-repo /root/wzl/workflow_baselines/source
        --coco-s-ckpt /root/wzl/sonar_s_baseline_4787/assets/checkpoints/yolox_s_coco.pth
        --bcam-m-ckpt /root/wzl/camera-teacher-train2655-val885/train/raw_epoch_50.pth)
mode=${stage##*-}
arm=preflight

state() {
    "$python" -B - "$attempt" "$stage" "$arm" "$1" "${2:-0}" <<'PY'
import datetime, json, os, sys
from pathlib import Path
attempt,stage,arm,state,rc=sys.argv[1:]
row=dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
         stage=stage,arm=arm,state=state,attempt=attempt,exit_code=int(rc))
for p in [Path(attempt)/'status.json',Path('queue')/(stage+'.json')]:
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(row)+'\n')
    os.replace(tmp,p)
PY
}
finish() {
    rc=$?
    if (( rc )); then state failed "$rc"; else state complete; fi
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
state started
date -Is
sha256sum --check --strict source.sha256
"$python" -B - "$historical" <<'PY'
import importlib.util,sys
from pathlib import Path
base=Path(sys.argv[1])
for mod in ('da_cmold_geom','run_da_cmold_phase1','da_cmold_phase2','da_cmold_models'):
    found=Path(importlib.util.find_spec(mod).origin)
    if found.resolve() != (base/(mod+'.py')).resolve():
        raise RuntimeError(f'unexpected import for {mod}: {found}')
PY

wait_gpu() {
    state waiting_for_gpu
    local healthy=0
    while (( healthy < 2 )); do
        if clients=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) &&
           stats=$(nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits); then
            IFS=', ' read -r usage free <<<"$stats"
            if [[ -z "${clients//[[:space:]]/}" && "$usage" =~ ^[0-9]+$ && "$free" =~ ^[0-9]+$ ]] &&
               (( usage <= 15 && free >= 8192 )); then
                healthy=$((healthy + 1))
                (( healthy == 2 )) && break
                sleep 3
                continue
            fi
            printf '%s waiting for GPU, compute PIDs: %s, utilization/free MiB: %s\n' "$(date -Is)" "$clients" "$stats"
        else
            printf '%s waiting for a successful GPU query\n' "$(date -Is)"
        fi
        healthy=0
        sleep 30
    done
}

run_arm() {
    arm=$1
    shift
    wait_gpu
    state running
    printf '%s starting %s\n' "$(date -Is)" "$arm"
    "$python" -Bu "$site/tools/da_cmold_geom_patha_fork.py" "$@" --determinism "$mode" "${common[@]}" \
        >"$attempt/$arm.log" 2>&1
    printf '%s completed %s\n' "$(date -Is)" "$arm"
}

gate() {
    arm="gate-$mode"
    state checking_gate
    local left="$results/seed-1/probe-$mode-off/status.json"
    local right="$results/seed-1/probe-$mode-on/status.json"
    local file="$results/gate-$mode.json"
    if [[ "$stage" == train-* && ! -f "$file" ]]; then
        echo "Missing required stage gate $file" >&2
        return 1
    fi
    "$python" -B "$site/tools/audit_da_cmold_geom_patha_probe.py" "$left" "$right" --full --output "$file"
    "$python" -B - "$file" "$left" "$right" "$mode" "$stage" <<'PY'
import hashlib,json,sys
from pathlib import Path
file,left,right,mode,stage=sys.argv[1:]
report=json.loads(Path(file).read_bytes())
expected=[{'path':s,'sha256':hashlib.sha256(Path(s).read_bytes()).hexdigest()} for s in (left,right)]
if report['sources']!=expected or report['seed']!=1 or report['ten_epochs_checked'] is not True or report['n_fields_compared']<=0:
    raise RuntimeError('gate source identities or coverage do not match')
for f,cache in [(left,'off'),(right,'on')]:
    trace=json.loads(Path(f).read_bytes())
    if (trace['determinism'],trace['precache'])!=(mode,cache):
        raise RuntimeError('probe mode or cache source mismatch')
if stage.startswith('train-') and (report['all_fields_match'] is not True or report['differences']!=[]):
    raise RuntimeError('pre-KD traces differ: formal training gate is closed')
PY
}
case "$stage" in
    probe-*)
        for cache in off on; do
            run_arm "probe-$mode-$cache" probe --seed 1 --precache "$cache" --probe-epochs 10
        done
        gate ;;
    repeat-native)
        run_arm "repeat-native-$repeat_steps" probe --seed 1 --precache off \
            --probe-steps "$repeat_steps" --replica "repeat-$repeat_steps" ;;
    train-*)
        gate
        for seed in 0 1 2; do
            run_arm "seed-$seed-prefix" prefix --seed "$seed"
            for kd in off on; do
                run_arm "seed-$seed-$kd" branch --seed "$seed" --kd "$kd"
            done
        done ;;
esac
