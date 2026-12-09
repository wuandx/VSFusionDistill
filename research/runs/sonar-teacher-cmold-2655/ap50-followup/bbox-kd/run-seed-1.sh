#!/bin/bash
set -Eeuo pipefail
cd '/mnt/d/agent_workspace/水下/声呐目标检测_workflow/runs/sonar-teacher-cmold-2655/ap50-followup/bbox-kd'
exec > queue-seed1.log 2>&1
export PATH="/usr/lib/wsl/lib:$PATH" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/scripts":'/mnt/d/agent_workspace/水下/声呐目标检测_workflow/tools/baselines':'/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill'
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p worker-tmp
export TMPDIR="$PWD/worker-tmp"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
worker=(/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python -B -u scripts/run_sonar_kd_followup.py)
common=(--root "$PWD" --repo '/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill' --m-init '/mnt/d/agent_workspace/水下/声呐目标检测_workflow/runs/recording-repartition-5890/assets/yolox_m_coco_backbone_neck.pth'
 --s-init '/mnt/d/agent_workspace/水下/声呐目标检测_workflow/runs/recording-repartition-5890/assets/yolox_s_coco.pth' --camera-architecture "$PWD/camera-architecture.py"
 --gpu 'NVIDIA GeForce RTX 5060 Ti')
if [[ ! -f sonar-data/dataset-freeze.json ]]; then
 "${worker[@]}" stage "${common[@]}" --modalities sonar --sonar-parent '/mnt/d/agent_workspace/水下/声呐目标检测_workflow/DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2'
fi
echo staged
for method in a b b-no-box; do
 "${worker[@]}" "$method" "${common[@]}" --seed 1 > "$method-seed1.log" 2>&1
done
"${worker[0]}" -B -u scoring/score_sonar_bbox_ablation.py --root "$PWD" --seed 1 --methods a b b-no-box --output scores-seed-1.json
echo seed-1-completed
