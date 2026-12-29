"""Verify all 6 Wave 5 Spatial KD runs (W5-SelfKD-Spatial & W5-DABLOG-Spatial x seed 0..2),
recompute Val1531 pooled, unseen-regime, and gray_fog metrics uniformly across
{B0-SonarAug, C1-zs-SonarAug, W5-SelfKD-Spatial, W5-DABLOG-Spatial}, compute same-seed
paired deltas, and evaluate the pre-registered Section 5 Go / No-Go decision rules.

Strictly read-only on Val1531; NEVER reads Test1449.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))

import run_da_cmold_phase1 as P  # noqa: E402
import run_uxo_sonar_regime_shift as regime  # noqa: E402

SEEDS = (0, 1, 2)
T975_DF2 = 4.302652729911275
EXPECTED_INIT_SHA = "4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760"
KEEP_TRAIN_REGIME = {
    "100lbs_aircraft_bomb": "clean_arc",
    "mortar_shell": "bright_large",
    "incindiary_grenade": "clean_bright",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def paired(xs: List[float], ys: List[float]) -> Dict[str, Any]:
    diffs = np.array(xs, dtype=np.float64) - np.array(ys, dtype=np.float64)
    m = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    hw = T975_DF2 * sd / math.sqrt(len(diffs))
    return {
        "n": len(diffs),
        "mean": round(m, 4),
        "sd": round(sd, 4),
        "ci95": [round(m - hw, 4), round(m + hw, 4)],
        "pos_count": int(np.sum(diffs > 0)),
        "neg_count": int(np.sum(diffs < 0)),
        "per_seed": [round(float(x), 4) for x in diffs],
    }


def agg_arm(runs: List[Dict[str, float]]) -> Dict[str, Any]:
    keys = ("AP50", "mAP", "AP75", "AR100", "unseen_AP50", "unseen_mAP", "gray_fog_AP50", "gray_fog_mAP")
    out: Dict[str, Any] = {}
    for k in keys:
        vals = [r[k] for r in runs]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        out[f"{k}_sd"] = round(float(np.std(vals, ddof=1)), 4)
        out[f"{k}_per_seed"] = [round(v, 4) for v in vals]
    return out


def eval_val1531_from_preds(
    preds_path: Path,
    val_recs: List[Dict[str, Any]],
    coco_all: Any,
    coco_unseen: Any,
    unseen_ids: set[int],
    coco_gray_fog: Any,
    gray_fog_ids: set[int],
) -> Dict[str, float]:
    preds = json.loads(preds_path.read_text(encoding="utf-8"))
    preds_unseen = [p for p in preds if int(p["image_id"]) in unseen_ids]
    preds_fog = [p for p in preds if int(p["image_id"]) in gray_fog_ids]
    m_all = P.coco_eval(coco_all, preds)
    m_unseen = P.coco_eval(coco_unseen, preds_unseen)
    m_fog = P.coco_eval(coco_gray_fog, preds_fog)
    return {
        "AP50": m_all["AP50"] * 100.0,
        "mAP": m_all["mAP"] * 100.0,
        "AP75": m_all["AP75"] * 100.0,
        "AR100": m_all["AR100"] * 100.0,
        "unseen_AP50": m_unseen["AP50"] * 100.0,
        "unseen_mAP": m_unseen["mAP"] * 100.0,
        "gray_fog_AP50": m_fog["AP50"] * 100.0,
        "gray_fog_mAP": m_fog["mAP"] * 100.0,
    }


def main() -> None:
    inputs = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"

    val_recs = regime.load_split_records("val")
    assert len(val_recs) == 1531
    regime_of: Dict[str, str] = {}
    with (regime.SPLIT_DIR / "recordings.csv").open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            regime_of[row["recording"]] = row["sonar_regime"]

    unseen_recs = [
        r for r in val_recs
        if KEEP_TRAIN_REGIME[regime.CLASS_NAMES[r["category_id"] - 1]] != regime_of[r["recording"]]
    ]
    gray_fog_recs = [r for r in val_recs if regime_of[r["recording"]] == "gray_fog"]
    unseen_ids = {r["image_id"] for r in unseen_recs}
    gray_fog_ids = {r["image_id"] for r in gray_fog_recs}

    coco_all = regime.build_gt_coco(val_recs, "sonar")
    coco_unseen = regime.build_gt_coco(unseen_recs, "sonar")
    coco_gray_fog = regime.build_gt_coco(gray_fog_recs, "sonar")

    run_root = ROOT / "runs/uxo-sonar-regime-fusion-lite"
    wave2_dir = run_root / "wave2"
    lite_dir = run_root / "wave2-sonaraug-lite"
    wave5_dir = run_root / "wave5-spatial-kd"

    selftest = json.loads((wave5_dir / "selftest.json").read_text(encoding="utf-8"))
    assert selftest.get("passed") is True, "Missing passed Wave 5 selftest.json"

    integrity: Dict[str, Any] = {}
    per_arm: Dict[str, List[Dict[str, float]]] = {
        "b0-sonaraug": [],
        "c1-zs-sonaraug": [],
        "W5-SelfKD-Spatial": [],
        "W5-DABLOG-Spatial": [],
    }

    for s in SEEDS:
        # Reference Wave 2 baselines (seed 0..2)
        b0_dir = wave2_dir / "b0-sonaraug" / f"seed{s}"
        b0_st = json.loads((b0_dir / "status.json").read_text(encoding="utf-8"))
        assert b0_st["updates"] == 9050 and b0_st["deterministic"] is True and b0_st["new_test_read"] is False
        b0_metrics = eval_val1531_from_preds(
            b0_dir / "val1531_d0_predictions.json", val_recs, coco_all, coco_unseen, unseen_ids, coco_gray_fog, gray_fog_ids
        )
        assert abs(b0_metrics["AP50"] - b0_st["final_pooled"]["AP50"] * 100.0) < 1e-6
        per_arm["b0-sonaraug"].append(b0_metrics)

        c1_dir = wave2_dir / "c1-zs-sonaraug" / f"seed{s}"
        c1_st = json.loads((c1_dir / "status.json").read_text(encoding="utf-8"))
        assert c1_st["updates"] == 9050 and c1_st["deterministic"] is True and c1_st["new_test_read"] is False
        c1_metrics = eval_val1531_from_preds(
            c1_dir / "val1531_d0_predictions.json", val_recs, coco_all, coco_unseen, unseen_ids, coco_gray_fog, gray_fog_ids
        )
        assert abs(c1_metrics["AP50"] - c1_st["final_pooled"]["AP50"] * 100.0) < 1e-6
        per_arm["c1-zs-sonaraug"].append(c1_metrics)

        # Wave 5 arms
        for arm_dir_name, arm_label in (("self-kd", "W5-SelfKD-Spatial"), ("dablog-kd", "W5-DABLOG-Spatial")):
            rdir = wave5_dir / arm_dir_name / f"seed{s}"
            st = json.loads((rdir / "status.json").read_text(encoding="utf-8"))
            ckpt = rdir / "raw_epoch_9050steps.pth"
            assert st["updates"] == 9050, f"{arm_label} seed{s} updates={st['updates']}"
            assert st["deterministic"] is True, f"{arm_label} seed{s} deterministic={st['deterministic']}"
            assert st["new_test_read"] is False and st["test_content_read"] is False and st["source_test_read"] is False
            assert st["init_sha256"] == EXPECTED_INIT_SHA
            assert st["teacher_unchanged"] is True
            assert st["teacher_sha256_start"] == st["teacher_sha256_end"]

            expected_teacher = (
                b0_st["raw_sha256"]
                if arm_dir_name == "self-kd"
                else json.loads((lite_dir / f"b0-sonaraug-seed{s}/status.json").read_text(encoding="utf-8"))["raw_sha256"]
            )
            assert st["teacher_sha256_start"] == expected_teacher, f"{arm_label} seed{s} teacher SHA mismatch"
            actual_sha = sha256(ckpt)
            assert actual_sha == st["raw_sha256"], f"{arm_label} seed{s} raw_sha256 mismatch"

            metrics = eval_val1531_from_preds(
                rdir / "val1531_d0_predictions.json", val_recs, coco_all, coco_unseen, unseen_ids, coco_gray_fog, gray_fog_ids
            )
            assert abs(metrics["AP50"] - st["final_pooled"]["AP50"] * 100.0) < 1e-6
            assert abs(metrics["mAP"] - st["final_pooled"]["mAP"] * 100.0) < 1e-6
            per_arm[arm_label].append(metrics)

            integrity[f"{arm_dir_name}-seed{s}"] = {
                "updates": st["updates"],
                "deterministic": st["deterministic"],
                "init_sha256": st["init_sha256"],
                "teacher_sha256": st["teacher_sha256_end"],
                "teacher_unchanged": st["teacher_unchanged"],
                "raw_sha256": actual_sha,
                "new_test_read": st["new_test_read"],
            }

    metric_keys = ("AP50", "mAP", "AP75", "AR100", "unseen_AP50", "gray_fog_AP50")
    paired_cmp = {
        "W5_DABLOG_minus_B0_SonarAug": {
            k: paired([r[k] for r in per_arm["W5-DABLOG-Spatial"]], [r[k] for r in per_arm["b0-sonaraug"]])
            for k in metric_keys
        },
        "W5_DABLOG_minus_C1_zs_SonarAug": {
            k: paired([r[k] for r in per_arm["W5-DABLOG-Spatial"]], [r[k] for r in per_arm["c1-zs-sonaraug"]])
            for k in metric_keys
        },
        "W5_DABLOG_minus_W5_SelfKD": {
            k: paired([r[k] for r in per_arm["W5-DABLOG-Spatial"]], [r[k] for r in per_arm["W5-SelfKD-Spatial"]])
            for k in metric_keys
        },
        "W5_SelfKD_minus_B0_SonarAug": {
            k: paired([r[k] for r in per_arm["W5-SelfKD-Spatial"]], [r[k] for r in per_arm["b0-sonaraug"]])
            for k in metric_keys
        },
        "W5_SelfKD_minus_C1_zs_SonarAug": {
            k: paired([r[k] for r in per_arm["W5-SelfKD-Spatial"]], [r[k] for r in per_arm["c1-zs-sonaraug"]])
            for k in metric_keys
        },
    }

    # Evaluate pre-registered Section 5 Go / No-Go rules
    dab_vs_b0 = paired_cmp["W5_DABLOG_minus_B0_SonarAug"]
    dab_vs_self = paired_cmp["W5_DABLOG_minus_W5_SelfKD"]
    go_cond1_ap50 = dab_vs_b0["AP50"]["mean"] >= 1.5
    go_cond1_map = (dab_vs_b0["mAP"]["pos_count"] == 3) and (dab_vs_b0["mAP"]["mean"] >= 1.0)
    go_cond1 = go_cond1_ap50 or go_cond1_map
    go_cond2 = (dab_vs_self["AP50"]["mean"] >= 0.5) and (dab_vs_self["AP50"]["pos_count"] >= 2)
    nogo_trigger = (dab_vs_b0["AP50"]["mean"] < 1.0) or (dab_vs_b0["AP50"]["neg_count"] >= 2)

    if go_cond1 and go_cond2:
        verdict = "GO"
        reason = "Satisfies both Section 5 Go criteria (net gain over B0-SonarAug and optical gain over W5-SelfKD-Spatial)."
    elif nogo_trigger:
        verdict = "NO-GO"
        reason = "Triggered Section 5 No-Go stop condition (mean AP50 gain < +1.0 pp or >= 2/3 seeds negative vs B0-SonarAug)."
    else:
        verdict = "NO-GO (MARGINAL / INCONCLUSIVE)"
        reason = "Did not meet full Section 5 Go criteria (insufficient margin over B0-SonarAug and/or W5-SelfKD-Spatial)."

    summary = {
        "protocol": "wave5_spatial_kd_val1531_3seed_summary",
        "subset_counts": {"val_all": len(val_recs), "unseen": len(unseen_recs), "gray_fog": len(gray_fog_recs)},
        "integrity_6_runs_verified": True,
        "integrity": integrity,
        "arms": {k: agg_arm(v) for k, v in per_arm.items()},
        "paired_comparisons": paired_cmp,
        "decision_gate": {
            "go_cond1_ap50_ge_1_5": go_cond1_ap50,
            "go_cond1_map_3of3_and_ge_1_0": go_cond1_map,
            "go_cond1_met": go_cond1,
            "go_cond2_dablog_minus_self_ge_0_5_and_2of3": go_cond2,
            "nogo_trigger_lt_1_0_or_2of3_neg": nogo_trigger,
            "verdict": verdict,
            "reason": reason,
        },
        "new_test_read": False,
        "test_content_read": False,
    }
    out_path = wave5_dir / "wave5_val1531_3seed_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {out_path}")
    for arm, a in summary["arms"].items():
        print(
            f"  {arm:18s}: AP50={a['AP50_mean']:.2f}±{a['AP50_sd']:.2f}% | "
            f"mAP={a['mAP_mean']:.2f}±{a['mAP_sd']:.2f}% | "
            f"unseen_AP50={a['unseen_AP50_mean']:.2f}% | gray_fog_AP50={a['gray_fog_AP50_mean']:.2f}%"
        )
    print(f"Decision Gate: {verdict} — {reason}")


if __name__ == "__main__":
    main()
