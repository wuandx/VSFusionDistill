#!/bin/bash
set -euo pipefail
cd /root/wzl/cmold-gap-2091
export PYTHONPATH="/root/wzl/sonar-ap50-flyby/scripts:/root/wzl/sonar-students-2655/tools/baselines:/root/wzl/sonar-teacher-cmold-2655/tools/baselines:/root/wzl/workflow_baselines/source:/root/wzl/envs/site-packages:/root/wzl/camera-coverage/tools/baselines"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
root=$PWD
wave=$1
mkdir -p "$root/tmp"
export TMPDIR="$root/tmp"
exec > "$wave-launch.log" 2>&1
one() {
    name=$1
    shift
    if test -s "$root/$name/complete.json"; then return 0; fi
    test ! -e "$name"
    /usr/bin/python3 -B -u train.py "$name" "$@" > "$name.log" 2>&1
}
batch() {
    pids=()
    for spec in "$@"; do
        read -ra args <<< "$spec"
        one "${args[@]}" &
        pids+=($!)
    done
    code=0
    for p in "${pids[@]}"; do wait "$p" || code=1; done
    return "$code"
}
case "$wave" in
  prefix)
    for seed in 0 1; do
      batch "prefix-native-c-$seed c native $seed 2" "prefix-eq21-c-$seed c eq21 $seed 2" "prefix-eq21_23-c-$seed c eq21_23 $seed 2"
    done ;;
  native|eq21_23)
    batch "full-$wave-a-0 a $wave 0 200" "full-$wave-c-0 c $wave 0 200" ;;
  *) exit 2 ;;
esac
echo completed
