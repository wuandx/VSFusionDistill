"""Summarize UXO-Wave7-GenericAug-Lite (GenericAug + DA-BLOG, 3 seeds) on Val1531.

Strictly read-only on Val1531 (test_content_read = False).
Verifies artifact integrity, computes full 10-level Val1531 metrics, 3-backbone comparison
(B0 vs GenericAug vs B0-SonarAug, seed 0..2), and Val1531 regime/subset breakdown
(including excluding gray_fog).
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))

import run_uxo_sonar_regime_shift as regime  # noqa: E402

RUN_ROOT = ROOT / "runs/uxo-sonar-regime-fusion-lite"
OUT_ROOT = RUN_ROOT / "wave7-generic-aug-lite"
SPLIT_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"
SOURCE_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"

SEEDS = (0, 1, 2)
LEVELS_10 = ("d0", "d1", "d2", "d3", "d4", "dinf", "cast", "ood_d5_veil", "ood_marine_snow", "ood_mud_occlude")
T_CRIT_DF2 = 4.302652729911275
EXPECTED_BCAM_SHA256 = "4ebeb585dfb1e70672a1286adf871ae27218ffddd17e9d0b250fe0487eff21d5"
EXPECTED_GENERIC_AUG_SHA256 = {
    0: "d4fd3c8a9c5530f8fefa5880cf785b2ceeb4119cd3b7e86e97480392e78749d1",
    1: "0b70a8c5d9b5edb64808a433c4e7e5c04391e7c23dc375200d382e574a2ed541",
    2: "eaa959cd9edad1d2ceb28f3879b5392396ea300f51d845ead3173002af5b481b",
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def paired_stats(vals_a: Sequence[float], vals_b: Sequence[float]) -> Dict[str, Any]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    d = a - b
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    half = T_CRIT_DF2 * sd_d / math.sqrt(len(d)) if len(d) > 1 else 0.0
    return {
        "a_mean": float(np.mean(a)),
        "a_sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "b_mean": float(np.mean(b)),
        "b_sd": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
        "delta_mean": mean_d,
        "delta_sd": sd_d,
        "ci95": [mean_d - half, mean_d + half],
        "per_seed_a": [float(x) for x in a],
        "per_seed_b": [float(x) for x in b],
        "per_seed_delta": [float(x) for x in d],
        "pos_count": int(np.sum(d > 0)),
        "neg_count": int(np.sum(d < 0)),
    }


def coco_eval_subset(son_coco: COCO, preds: List[Dict[str, Any]], img_ids: List[int]) -> Dict[str, float]:
    id_set = set(img_ids)
    sub_preds = [p for p in preds if p["image_id"] in id_set]
    if not sub_preds:
        return {"mAP": 0.0, "AP50": 0.0, "AP75": 0.0, "AR100": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = son_coco.loadRes(sub_preds)
        ev = COCOeval(son_coco, dt, "bbox")
        ev.params.imgIds = sorted(id_set)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    s = ev.stats
    return {
        "mAP": float(s[0]),
        "AP50": float(s[1]),
        "AP75": float(s[2]),
        "AR100": float(s[8]),
    }


def load_arm_statuses(base_paths: Dict[int, Path]) -> Dict[int, Dict[str, Any]]:
    out = {}
    for s, d in base_paths.items():
        st = read_json(d / "status.json")
        assert st.get("updates") == 3620, f"Incomplete run {d}"
        assert st.get("epochs") == 20, f"Unexpected epochs {d}"
        assert st.get("test_content_read") is False, f"test_content_read != False in {d}"
        out[s] = st
    return out


def agg_arm_10levels(statuses: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    levels: Dict[str, Any] = {}
    for lv in LEVELS_10:
        ap50 = [statuses[s]["val_history"]["20"]["levels"][lv]["AP50"] * 100.0 for s in SEEDS]
        map_ = [statuses[s]["val_history"]["20"]["levels"][lv]["mAP"] * 100.0 for s in SEEDS]
        ap75 = [statuses[s]["val_history"]["20"]["levels"][lv]["AP75"] * 100.0 for s in SEEDS]
        gate = [statuses[s]["val_history"]["20"]["levels"][lv]["gate_mean"] for s in SEEDS]
        dinf_ap50 = [statuses[s]["val_history"]["20"]["levels"]["dinf"]["AP50"] * 100.0 for s in SEEDS]
        dinf_map = [statuses[s]["val_history"]["20"]["levels"]["dinf"]["mAP"] * 100.0 for s in SEEDS]
        levels[lv] = {
            "AP50_mean": float(np.mean(ap50)),
            "AP50_sd": float(np.std(ap50, ddof=1)),
            "AP50_per_seed": ap50,
            "mAP_mean": float(np.mean(map_)),
            "mAP_sd": float(np.std(map_, ddof=1)),
            "mAP_per_seed": map_,
            "AP75_mean": float(np.mean(ap75)),
            "AP75_sd": float(np.std(ap75, ddof=1)),
            "gate_mean": float(np.mean(gate)),
            "gate_per_seed": gate,
            "gate_max_seed": float(np.max(gate)),
            "delta_AP50_vs_dinf": paired_stats(ap50, dinf_ap50),
            "delta_mAP_vs_dinf": paired_stats(map_, dinf_map),
        }
    g_seq = [levels[lv]["gate_mean"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")]
    return {
        "levels": levels,
        "trainable_params": statuses[0].get("trainable_params"),
        "learned_beta_mean": float(np.mean([statuses[s]["learned_beta"] for s in SEEDS])),
        "learned_beta_per_seed": [float(statuses[s]["learned_beta"]) for s in SEEDS],
        "gate_strict_monotonic_mean": all(g_seq[i] > g_seq[i + 1] for i in range(len(g_seq) - 1)),
        "gate_strict_monotonic_per_seed": [
            bool(statuses[s]["val_history"]["20"]["summary"]["gate_strict_monotonic"]) for s in SEEDS
        ],
        "gate_cast_abs_diff_mean": abs(levels["cast"]["gate_mean"] - levels["d0"]["gate_mean"]),
        "gate_cast_abs_diff_per_seed": [
            float(statuses[s]["val_history"]["20"]["summary"]["gate_cast_abs_diff"]) for s in SEEDS
        ],
        "fps_mean": (
            float(np.mean([statuses[s]["latency_rtx5090"]["fps"] for s in SEEDS]))
            if "latency_rtx5090" in statuses[0]
            else None
        ),
    }


def build_val_subsets(val_recs: List[Dict[str, Any]]) -> Dict[str, List[int]]:
    rec_regime: Dict[str, str] = {}
    with (SPLIT_DIR / "recordings.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["role"] == "val":
                rec_regime[row["recording"]] = row["sonar_regime"]
    seen_regimes = {"clean_arc", "bright_large", "clean_bright"}
    subsets: Dict[str, List[int]] = {
        "all": [],
        "seen": [],
        "unseen": [],
        "excl_gray_fog": [],
        "unseen_excl_gray_fog": [],
        "gray_fog": [],
        "floor_ellipse": [],
        "multipath_stripe": [],
        "heavy_stripe": [],
        "fence_stripe": [],
    }
    for r in val_recs:
        iid = r["image_id"]
        reg = rec_regime[r["recording"]]
        is_seen = reg in seen_regimes
        subsets["all"].append(iid)
        subsets["seen" if is_seen else "unseen"].append(iid)
        if reg != "gray_fog":
            subsets["excl_gray_fog"].append(iid)
            if not is_seen:
                subsets["unseen_excl_gray_fog"].append(iid)
        if reg in subsets:
            subsets[reg].append(iid)
    return subsets


def main() -> None:
    regime.SOURCE_DIR = SOURCE_DIR
    regime.SPLIT_DIR = SPLIT_DIR
    val_recs = regime.load_split_records("val")
    assert len(val_recs) == 1531
    son_coco = regime.build_gt_coco(val_recs, "sonar")
    subsets = build_val_subsets(val_recs)
    assert len(subsets["seen"]) == 402 and len(subsets["unseen"]) == 1129
    assert len(subsets["excl_gray_fog"]) == 1029 and len(subsets["unseen_excl_gray_fog"]) == 627

    # 1. Integrity verification for wave7-generic-aug-lite
    gen_dirs = {s: OUT_ROOT / f"generic-aug-seed{s}" for s in SEEDS}
    gen_statuses = load_arm_statuses(gen_dirs)
    integrity: Dict[str, Any] = {}
    for s in SEEDS:
        st = gen_statuses[s]
        raw_p = gen_dirs[s] / "raw_epoch_20.pth"
        raw_sha = file_sha256(raw_p)
        pure_st = read_json(RUN_ROOT / f"wave7-sonaraug-audit/generic-aug/seed{s}/status.json")
        dinf_ap50 = st["val_history"]["20"]["levels"]["dinf"]["AP50"] * 100.0
        pure_ap50 = pure_st["final_pooled"]["AP50"] * 100.0
        dinf_map = st["val_history"]["20"]["levels"]["dinf"]["mAP"] * 100.0
        pure_map = pure_st["final_pooled"]["mAP"] * 100.0
        diff_ap50 = abs(dinf_ap50 - pure_ap50)
        diff_map = abs(dinf_map - pure_map)
        assert raw_sha == st["raw_sha256"], f"raw_sha256 mismatch seed{s}"
        assert st["b0_sha256"] == EXPECTED_GENERIC_AUG_SHA256[s], f"b0_sha256 mismatch seed{s}"
        assert st["bcam_deg_sha256"] == EXPECTED_BCAM_SHA256, f"bcam_deg_sha256 mismatch seed{s}"
        assert st["trainable_params"] == 52898, f"trainable_params mismatch seed{s}"
        assert diff_ap50 < 0.05 and diff_map < 0.05, f"dinf vs pure generic-aug drift seed{s}: {diff_ap50}, {diff_map}"
        integrity[f"generic-aug-seed{s}"] = {
            "updates": st["updates"],
            "epochs": st["epochs"],
            "trainable_params": st["trainable_params"],
            "raw_sha256": raw_sha,
            "raw_sha256_verified": True,
            "b0_sha256_verified": True,
            "bcam_deg_sha256_verified": True,
            "dinf_vs_pure_AP50_abs_diff_pp": diff_ap50,
            "dinf_vs_pure_mAP_abs_diff_pp": diff_map,
            "test_content_read": st["test_content_read"],
        }

    # 2. Load comparison arms (seed 0..2)
    b0_dirs = {s: RUN_ROOT / f"8seed-b8/b0-sonar-seed{s}" for s in SEEDS}
    sa_dirs = {s: RUN_ROOT / f"wave2-sonaraug-lite/b0-sonaraug-seed{s}" for s in SEEDS}
    b0_statuses = load_arm_statuses(b0_dirs)
    sa_statuses = load_arm_statuses(sa_dirs)

    arms_10lv = {
        "b0_dablog": agg_arm_10levels(b0_statuses),
        "generic_aug_dablog": agg_arm_10levels(gen_statuses),
        "sonaraug_dablog": agg_arm_10levels(sa_statuses),
    }

    # 3. Subset / regime breakdown (dinf vs d0) for arms with local prediction JSONs
    arm_dirs_map = {
        "b0_dablog": b0_dirs,
        "generic_aug_dablog": gen_dirs,
        "sonaraug_dablog": sa_dirs,
    }
    subset_results: Dict[str, Any] = {}
    for arm_name, dirs in arm_dirs_map.items():
        if not all((dirs[s] / "val1531_dinf_predictions.json").is_file() and (dirs[s] / "val1531_d0_predictions.json").is_file() for s in SEEDS):
            continue
        per_sub: Dict[str, Any] = {}
        dinf_preds = {s: read_json(dirs[s] / "val1531_dinf_predictions.json") for s in SEEDS}
        d0_preds = {s: read_json(dirs[s] / "val1531_d0_predictions.json") for s in SEEDS}
        for sub_name, img_ids in subsets.items():
            dinf_ap50s, d0_ap50s, dinf_maps, d0_maps = [], [], [], []
            for s in SEEDS:
                m_inf = coco_eval_subset(son_coco, dinf_preds[s], img_ids)
                m_d0 = coco_eval_subset(son_coco, d0_preds[s], img_ids)
                dinf_ap50s.append(m_inf["AP50"] * 100.0)
                d0_ap50s.append(m_d0["AP50"] * 100.0)
                dinf_maps.append(m_inf["mAP"] * 100.0)
                d0_maps.append(m_d0["mAP"] * 100.0)
            per_sub[sub_name] = {
                "frames": len(img_ids),
                "AP50": paired_stats(d0_ap50s, dinf_ap50s),
                "mAP": paired_stats(d0_maps, dinf_maps),
            }
        subset_results[arm_name] = per_sub

    # Verify full-set replay exact match for generic_aug_dablog
    for lv_key, sub_key in (("dinf", "b_mean"), ("d0", "a_mean")):
        diff = abs(arms_10lv["generic_aug_dablog"]["levels"][lv_key]["AP50_mean"] - subset_results["generic_aug_dablog"]["all"]["AP50"][sub_key])
        assert diff < 1e-6, f"Subset replay mismatch on all/{lv_key}: {diff}"

    # 4. Pre-registration success criteria
    g = arms_10lv["generic_aug_dablog"]
    d0_dinf_ap50 = g["levels"]["d0"]["delta_AP50_vs_dinf"]
    d0_dinf_map = g["levels"]["d0"]["delta_mAP_vs_dinf"]
    ood_gates = {lv: g["levels"][lv]["gate_mean"] for lv in ("ood_d5_veil", "ood_marine_snow", "ood_mud_occlude")}
    ood_deltas = {lv: g["levels"][lv]["delta_AP50_vs_dinf"]["delta_mean"] for lv in ("ood_d5_veil", "ood_marine_snow", "ood_mud_occlude")}
    criteria = {
        "c1_ap50_gain_ge_4pp_and_3of3": bool(d0_dinf_ap50["delta_mean"] >= 4.0 and d0_dinf_ap50["pos_count"] == 3),
        "c1_map_3of3_pos": bool(d0_dinf_map["pos_count"] == 3),
        "c2_gate_strict_monotonic_mean_and_all_seeds": bool(g["gate_strict_monotonic_mean"] and all(g["gate_strict_monotonic_per_seed"])),
        "c2_cast_drift_le_0015": bool(g["gate_cast_abs_diff_mean"] <= 0.015),
        "c3_ood_gates_lt_002": bool(all(v < 0.02 for v in ood_gates.values())),
        "c3_ood_drop_le_010pp": bool(all(v >= -0.10 for v in ood_deltas.values())),
    }
    criteria["all_passed"] = all(criteria.values())

    # Cross-backbone paired comparison on d0 (GenericAug+DABLOG vs B0+DABLOG and vs SonarAug+DABLOG)
    cross_backbone_d0 = {
        "generic_vs_b0_AP50": paired_stats(
            arms_10lv["generic_aug_dablog"]["levels"]["d0"]["AP50_per_seed"],
            arms_10lv["b0_dablog"]["levels"]["d0"]["AP50_per_seed"],
        ),
        "sonaraug_vs_generic_AP50": paired_stats(
            arms_10lv["sonaraug_dablog"]["levels"]["d0"]["AP50_per_seed"],
            arms_10lv["generic_aug_dablog"]["levels"]["d0"]["AP50_per_seed"],
        ),
        "sonaraug_vs_generic_mAP": paired_stats(
            arms_10lv["sonaraug_dablog"]["levels"]["d0"]["mAP_per_seed"],
            arms_10lv["generic_aug_dablog"]["levels"]["d0"]["mAP_per_seed"],
        ),
    }

    summary = {
        "experiment": "UXO-Wave7-GenericAug-Lite",
        "split": "Val1531",
        "seeds": list(SEEDS),
        "test_content_read": False,
        "integrity_all_verified": True,
        "integrity": integrity,
        "arms_10levels": arms_10lv,
        "cross_backbone_d0": cross_backbone_d0,
        "subset_breakdown": subset_results,
        "criteria": criteria,
    }
    out_path = OUT_ROOT / "val1531_3seed_summary.json"
    write_json(out_path, summary)

    print("=== 3-Backbone Val1531 Comparison (seed 0..2, AP50 / mAP %) ===")
    for label, key in [("B0", "b0_dablog"), ("GenericAug", "generic_aug_dablog"), ("B0-SonarAug", "sonaraug_dablog")]:
        lv = arms_10lv[key]["levels"]
        d_ap = lv["d0"]["delta_AP50_vs_dinf"]
        d_mp = lv["d0"]["delta_mAP_vs_dinf"]
        print(
            f"  {label:12s}: dinf={lv['dinf']['AP50_mean']:.2f}% / {lv['dinf']['mAP_mean']:.2f}% -> "
            f"d0={lv['d0']['AP50_mean']:.2f}% / {lv['d0']['mAP_mean']:.2f}% "
            f"(dAP50={d_ap['delta_mean']:+.2f}±{d_ap['delta_sd']:.2f} [{d_ap['ci95'][0]:+.2f}, {d_ap['ci95'][1]:+.2f}] {d_ap['pos_count']}/3, "
            f"dmAP={d_mp['delta_mean']:+.2f} {d_mp['pos_count']}/3)"
        )

    print("\n=== GenericAug + DA-BLOG 10 Levels ===")
    for lv in LEVELS_10:
        x = arms_10lv["generic_aug_dablog"]["levels"][lv]
        d = x["delta_AP50_vs_dinf"]["delta_mean"]
        print(
            f"  {lv:15s}: AP50={x['AP50_mean']:6.2f}±{x['AP50_sd']:4.2f}% ({d:+6.2f}) | "
            f"mAP={x['mAP_mean']:5.2f}±{x['mAP_sd']:4.2f}% | g={x['gate_mean']:.4f}"
        )

    print("\n=== GenericAug + DA-BLOG Subset Breakdown (dinf -> d0, AP50 %) ===")
    for sub in ("all", "seen", "unseen", "excl_gray_fog", "unseen_excl_gray_fog", "gray_fog", "floor_ellipse", "multipath_stripe", "heavy_stripe", "fence_stripe"):
        x = subset_results["generic_aug_dablog"][sub]
        ap = x["AP50"]
        mp = x["mAP"]
        print(
            f"  {sub:20s} ({x['frames']:4d}): AP50 {ap['b_mean']:6.2f}% -> {ap['a_mean']:6.2f}% ({ap['delta_mean']:+6.2f}, {ap['pos_count']}/3) | "
            f"mAP {mp['b_mean']:5.2f}% -> {mp['a_mean']:5.2f}% ({mp['delta_mean']:+5.2f})"
        )

    print("\n=== Criteria ===")
    print(json.dumps(criteria, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
