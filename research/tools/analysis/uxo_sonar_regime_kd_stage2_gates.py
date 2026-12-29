"""Stage-2 pre-launch gates 1, 4, 5, 6, 7 for the UXO sonar-regime KD comparison.

Gates 2 and 3 (determinism reachability and its cost) already ran and are recorded in
determinism-gate.json. This script runs the rest without writing anything into the
stage-0 or stage-1 directories: the shared runner subcommands are called with --report
pointing at this stage's output root.

Gate 1 and the step-0 smoke come from `run_uxo_sonar_regime_kd.py preflight`, gate 6 from
`kd-activity-probe`; gates 4, 5 and 7 are checked here against the recorded artifacts.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
PY = "/home/ty/workspace/projects/VSFusionDistill/.venv-gpu/bin/python"
RUNNER = ROOT / "tools/baselines/run_uxo_sonar_regime_kd.py"
SHIFT_RUNNER = ROOT / "tools/baselines/run_uxo_sonar_regime_shift.py"
STAGE0 = ROOT / "runs/uxo-sonar-regime-shift"
STAGE1 = ROOT / "runs/uxo-sonar-regime-kd"
STAGE2 = ROOT / "runs/uxo-sonar-regime-kd-stage2"
SPLIT_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"
COCO_S_CKPT = ROOT / "runs/recording-repartition-5890/assets/yolox_s_coco.pth"
TCAM_CKPT = STAGE0 / "tcam/raw_epoch_9050steps.pth"
CACHE_PATH = STAGE1 / "teacher-cache/tcam-ranked-train1445.pt"

# Prefixes the pre-registration quotes literally; a mismatch means an artifact was swapped.
PLAN_PREFIX = {"tcam": "fb29b391", "cache": "039a29c2", "coco_s": "4592a793"}

# Run directories that hold 6:2:2 weights. None of them may be referenced by either runner.
FORBIDDEN_622_DIRS = (
    "camera-teacher-train2655-val885",
    "sonar-teacher-cmold-2655",
    "da-cmold-phase1",
    "da-cmold-phase2",
    "da-cmold-phase25",
    "da-cmold-phase26",
    "da-cmold-phase27",
    "recording-paper-scale",
)

STAGE2_ARMS = [f"b0-sonar-seed{n}" for n in range(8)] + \
              [f"c1-orig-seed{n}" for n in range(8)] + \
              [f"c1-zs-seed{n}" for n in range(8)]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def run_subcommand(args: List[str]) -> Dict[str, Any]:
    t0 = time.time()
    proc = subprocess.run([PY, str(RUNNER), *args], capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-4000:])
        print(proc.stderr[-4000:], file=sys.stderr)
        raise SystemExit(f"{args[0]} failed with exit code {proc.returncode}")
    return {"args": args, "seconds": round(time.time() - t0, 1)}


def stage1_recorded(key: str) -> Dict[str, List[str]]:
    """Distinct values of one status field across every stage-1 arm that has it."""
    out: Dict[str, List[str]] = {}
    for d in sorted(p for p in STAGE1.iterdir() if p.is_dir() and (p / "status.json").exists()):
        s = read_json(d / "status.json")
        if key in s:
            out.setdefault(str(s[key]), []).append(d.name)
    return out


def gate1(preflight: Dict[str, Any]) -> Dict[str, Any]:
    dj = preflight["disjoint"]
    ok = (
        dj["train_val_sample_overlap"] == 0
        and dj["recordings_csv_matches_lists"]
        and not dj["train_val_recording_overlap"]
        and not dj["train_test_recording_overlap"]
        and not dj["val_test_recording_overlap"]
        and dj["train_recordings"] == 17
        and dj["val_recordings"] == 19
        and dj["test_recordings"] == 20
    )
    return {
        "passed": bool(ok),
        "disjoint": dj,
        "split_dir": str(SPLIT_DIR),
        "split_file_sha256": {
            name: file_sha256(SPLIT_DIR / name)
            for name in ("train.txt", "val.txt", "recordings.csv")
        },
        "note": ("Sample-level overlap is checked for train/val only: the new split's test "
                 "list is never read. Test-side disjointness is recording-level, from "
                 "recordings.csv, exactly as in the stage-1 preflight."),
    }


def gate4(preflight: Dict[str, Any]) -> Dict[str, Any]:
    s0 = read_json(STAGE0 / "tcam/status.json")
    sha = file_sha256(TCAM_CKPT)
    recorded = {k: v for k, v in stage1_recorded("teacher_sha256").items()}
    ok = (
        sha == s0["raw_sha256"]
        and sha == preflight["teacher"]["sha256"]
        and sha.startswith(PLAN_PREFIX["tcam"])
        and list(recorded) == [sha]
    )
    src = RUNNER.read_text(encoding="utf-8")
    has_start_end = ("teacher_sha_start = P.file_sha256(TCAM_CKPT)" in src
                     and "teacher_sha_end = P.file_sha256(TCAM_CKPT)" in src
                     and 'raise RuntimeError("teacher checkpoint changed during training")' in src
                     and '"teacher_sha256_start": teacher_sha_start' in src
                     and '"teacher_sha256_end": teacher_sha_end' in src)
    return {
        "passed": bool(ok and has_start_end),
        "tcam_ckpt": str(TCAM_CKPT),
        "sha256": sha,
        "stage0_recorded_sha256": s0["raw_sha256"],
        "stage1_arms_recorded": recorded,
        "stage0_updates": s0["updates"],
        "stage0_arch": s0["arch"],
        "per_arm_start_end_hash_implemented": has_start_end,
        "note": ("The teacher model is never instantiated in the training loop; only the "
                 "frozen response cache is loaded. train_arm_kd now hashes the teacher "
                 "checkpoint before and after each arm and aborts if they differ."),
    }


def gate5() -> Dict[str, Any]:
    sha = file_sha256(CACHE_PATH)
    recorded = stage1_recorded("teacher_cache_sha256")
    cache = torch.load(str(CACHE_PATH), map_location="cpu", weights_only=True)
    train_ids = [ln.strip() for ln in (SPLIT_DIR / "train.txt").read_text(encoding="utf-8").splitlines()
                 if ln.strip()]
    missing = [sid for sid in train_ids if sid not in cache]
    extra = [sid for sid in cache if sid not in set(train_ids)]
    zero = sum(1 for v in cache.values() if int(v[2]) == 0)
    ok = (
        sha.startswith(PLAN_PREFIX["cache"])
        and list(recorded) == [sha]
        and len(cache) == 1445
        and len(train_ids) == 1445
        and not missing
        and not extra
        and zero == 0
    )
    return {
        "passed": bool(ok),
        "cache_path": str(CACHE_PATH),
        "sha256": sha,
        "stage1_arms_recorded": recorded,
        "samples": len(cache),
        "train_pairs": len(train_ids),
        "missing_sample_ids": missing[:20],
        "unexpected_sample_ids": extra[:20],
        "samples_with_zero_candidates": zero,
    }


def gate6(probe: Dict[str, Any]) -> Dict[str, Any]:
    rows = {}
    ok = True
    for form, v in probe.items():
        first = v["first_step_with_active_kd"]
        grad = v["final_row"]["kd_only_grad_norm"] if v["final_row"] else 0.0
        rows[form] = {
            "first_step_with_active_kd": first,
            "final_kd_only_grad_norm": grad,
            "final_pairs_mean": v["final_row"]["pairs_mean"] if v["final_row"] else 0.0,
            "final_active_frac": v["final_row"]["active_frac"] if v["final_row"] else 0.0,
        }
        ok = ok and first is not None and first <= 20 and grad > 0
    return {
        "passed": bool(ok),
        "criterion": "first KD-active step <= 20 and KD-only gradient norm non-zero",
        "forms": rows,
        "note": ("The step-0 smoke is structurally zero: YOLOXHead initialises the objectness "
                 "bias to bias_init_with_prob(0.01) = -4.595, so no student cell clears the "
                 "0.10 threshold before the first update."),
    }


def gate7(preflight: Dict[str, Any]) -> Dict[str, Any]:
    sha = file_sha256(COCO_S_CKPT)
    stage1_init = stage1_recorded("init_sha256")
    kd_src = RUNNER.read_text(encoding="utf-8")
    shift_src = SHIFT_RUNNER.read_text(encoding="utf-8")

    body = kd_src.split("def train_arm_kd(")[1].split("\ndef ", 1)[0]
    init_calls = re.findall(r"init_coco\(([^)]*)\)", body)
    student_init_is_coco_s = init_calls == ["R0.COCO_S_CKPT"]

    b0_branch = kd_src.split('args.cmd == "train-b0"')[1].split("elif", 1)[0]
    b0_arch_is_s = '"sonar", "s"' in b0_branch
    shift_picks = re.search(r"init_ckpt = COCO_M_CKPT if arch == \"m\" else COCO_S_CKPT", shift_src) is not None

    forbidden = [d for d in FORBIDDEN_622_DIRS if d in kd_src or d in shift_src]
    existing = [a for a in STAGE2_ARMS if (STAGE2 / a).exists()]

    ok = (
        sha == preflight["initialisation"]["student_init_sha256"]
        and sha.startswith(PLAN_PREFIX["coco_s"])
        and list(stage1_init) == [sha]
        and student_init_is_coco_s
        and b0_arch_is_s
        and shift_picks
        and not forbidden
        and not existing
    )
    return {
        "passed": bool(ok),
        "student_init_ckpt": str(COCO_S_CKPT),
        "sha256": sha,
        "stage1_arms_recorded_init": stage1_init,
        "train_arm_kd_init_coco_calls": init_calls,
        "train_b0_arch": "s" if b0_arch_is_s else "?",
        "stage0_selects_coco_s_for_arch_s": shift_picks,
        "forbidden_622_dirs_referenced": forbidden,
        "stage2_arm_dirs_already_present": existing,
        "note": ("Arm output directories are fresh, so the resume branch reads nothing. "
                 "train_arm_kd resumes only from its own out_dir/last_full.pth, never from "
                 "a B0 final checkpoint."),
    }


def main() -> None:
    pre_report = STAGE2 / "preflight.json"
    probe_report = STAGE2 / "kd-activity-probe.json"
    gates_path = STAGE2 / "gates.json"
    previous = read_json(gates_path).get("subcommands", []) if gates_path.exists() else []
    steps: List[Dict[str, Any]] = []

    def reuse(name: str) -> Dict[str, Any]:
        prior = next((s for s in previous if s["args"] and s["args"][0] == name), {})
        return {"args": [name], "seconds": prior.get("seconds"), "reused": True}

    if pre_report.exists():
        steps.append(reuse("preflight"))
    else:
        steps.append(run_subcommand(["preflight", "--report", str(pre_report)]))
    preflight = read_json(pre_report)

    if probe_report.exists():
        steps.append(reuse("kd-activity-probe"))
    else:
        steps.append(run_subcommand(["kd-activity-probe", "--steps", "400", "--every", "20",
                                     "--report", str(probe_report)]))
    probe = read_json(probe_report)

    gates = {
        "1": gate1(preflight),
        "4": gate4(preflight),
        "5": gate5(),
        "6": gate6(probe),
        "7": gate7(preflight),
    }
    report = {
        "date": time.strftime("%Y-%m-%d"),
        "runner": str(RUNNER),
        "subcommands": steps,
        "gates": gates,
        "preflight_passed": preflight["passed"],
        "selection_equivalence": preflight["selection_equivalence"],
        "kd_smoke_step0": preflight["kd_smoke_step0"],
        "all_passed": bool(all(g["passed"] for g in gates.values()) and preflight["passed"]),
        "not_run_here": ["2", "3"],
        "not_run_here_note": "Gates 2 and 3 ran on 2026-12-13; see determinism-gate.json.",
    }
    write_json(STAGE2 / "gates.json", report)
    for k, g in gates.items():
        print(f"闸门 {k}: {'通过' if g['passed'] else '未通过'}")
    print(f"preflight passed={preflight['passed']}  全部通过={report['all_passed']}")
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
