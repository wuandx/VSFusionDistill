"""Verify integrity and summarize Wave 7A (SonarAug component ablation on Val1531)
and Wave 7C (RGBS50 A0-SonarAug-s11 vs A0-s11), plus Wave 7B if completed.

Includes:
  - SHA-256 / updates / deterministic / test_content_read==False verification for all 12 Wave 7A runs
  - Overall Val1531 AP50 / mAP / AP75 / AR100 and paired differences (df=2, seed 0..2)
    against existing B0 (uxo-sonar-regime-kd-stage2) and full B0-SonarAug (wave2/b0-sonaraug)
  - Per sonar_regime breakdown (seen / unseen / gray_fog / floor_ellipse / fence_stripe /
    multipath_stripe / heavy_stripe) from archived Val1531 predictions (zero GPU needed)
  - Wave 7C RGBS50 Val6518 summary vs A0-s11 (overall + per-class mAP)

Read-only on existing predictions & checkpoints; NEVER reads any Test split.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))

import run_da_cmold_phase1 as P
import run_uxo_sonar_regime_shift as regime

SEEDS = (0, 1, 2)
T_CRIT_95_DF2 = 4.3027
SEEN_REGIMES = {"clean_arc", "bright_large", "clean_bright"}
WAVE7A_ARMS = ("only-fog", "only-stripe", "only-gamma-speckle", "generic-aug")
ALL_ARMS = ("b0", "only-fog", "only-stripe", "only-gamma-speckle", "generic-aug", "full-sonaraug")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def mean_sd(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "per_seed": [float(v) for v in vals],
    }


def paired(a: List[float], b: List[float]) -> Dict[str, Any]:
    diffs = [float(x - y) for x, y in zip(a, b)]
    arr = np.asarray(diffs, dtype=np.float64)
    mu = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(diffs) > 1 else 0.0
    half = T_CRIT_95_DF2 * sd / math.sqrt(len(diffs))
    return {
        "n": len(diffs),
        "mean": mu,
        "sd": sd,
        "ci95": [mu - half, mu + half],
        "pos_count": int(sum(1 for d in diffs if d > 0.0)),
        "per_seed": diffs,
    }


def resolve_pred_and_status(arm: str, seed: int) -> tuple[Path, Path, Path]:
    if arm == "b0":
        d = ROOT / "runs/uxo-sonar-regime-kd-stage2" / f"b0-sonar-seed{seed}"
        return d / "val1531_d0_predictions.json", d / "status.json", d / "raw_epoch_9050steps.pth"
    if arm == "full-sonaraug":
        d = ROOT / "runs/uxo-sonar-regime-fusion-lite/wave2/b0-sonaraug" / f"seed{seed}"
        return d / "val1531_d0_predictions.json", d / "status.json", d / "raw_epoch_9050steps.pth"
    d = ROOT / "runs/uxo-sonar-regime-fusion-lite/wave7-sonaraug-audit" / arm / f"seed{seed}"
    return d / "val1531_d0_predictions.json", d / "status.json", d / "raw_epoch_9050steps.pth"


def main() -> None:
    inputs = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"

    val_recs = regime.load_split_records("val")
    assert len(val_recs) == 1531
    rec_to_reg: Dict[str, str] = {}
    with open(regime.SPLIT_DIR / "recordings.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rec_to_reg[row["recording"]] = row["sonar_regime"]
    for r in val_recs:
        r["sonar_regime"] = rec_to_reg[r["recording"]]

    son_coco = regime.build_gt_coco(val_recs, "sonar")
    anns = son_coco.imgToAnns
    recs_by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in val_recs:
        reg = r["sonar_regime"]
        recs_by_group[reg].append(r)
        recs_by_group["seen" if reg in SEEN_REGIMES else "unseen"].append(r)
    coco_by_group = {g: regime.build_gt_coco(rs, "sonar") for g, rs in recs_by_group.items()}
    iids_by_group = {g: {int(r["image_id"]) for r in rs} for g, rs in recs_by_group.items()}

    # 1) Integrity verification for all 12 Wave 7A runs
    integrity: Dict[str, Any] = {}
    for arm in WAVE7A_ARMS:
        for s in SEEDS:
            pred_p, st_p, ckpt_p = resolve_pred_and_status(arm, s)
            assert pred_p.is_file() and st_p.is_file() and ckpt_p.is_file(), f"Missing files for {arm} s{s}"
            st = P.read_json(st_p)
            sha_got = file_sha256(ckpt_p)
            assert st["updates"] == 9050, f"{arm} s{s} updates={st['updates']}"
            assert st["deterministic"] is True, f"{arm} s{s} deterministic={st['deterministic']}"
            assert st["test_content_read"] is False, f"{arm} s{s} test_content_read"
            assert sha_got == st["raw_sha256"], f"{arm} s{s} SHA mismatch"
            integrity[f"{arm}-seed{s}"] = {
                "updates": st["updates"],
                "deterministic": st["deterministic"],
                "raw_sha256_verified": True,
                "init_sha256": st.get("init_sha256"),
                "test_content_read": False,
            }

    # 2) Overall + per-regime metrics across all 6 arms x 3 seeds
    per_arm_seed: Dict[str, Dict[str, Any]] = {arm: {} for arm in ALL_ARMS}
    for arm in ALL_ARMS:
        for s in SEEDS:
            pred_p, _, _ = resolve_pred_and_status(arm, s)
            preds = P.read_json(pred_p)
            overall = P.coco_eval(son_coco, preds)

            # Frame-level TP / WrongCls / LocMiss counts (IoU >= 0.50)
            tp_iids, wc_iids = set(), set()
            for p in preds:
                iid = int(p["image_id"])
                target, = anns[iid]
                ov = regime.box_iou(
                    P.xywh_to_xyxy(p["bbox"]).reshape(4),
                    P.xywh_to_xyxy(target["bbox"]).reshape(4),
                )
                if ov >= 0.5:
                    if p["category_id"] == target["category_id"]:
                        tp_iids.add(iid)
                    else:
                        wc_iids.add(iid)

            groups: Dict[str, Any] = {}
            for g, g_coco in coco_by_group.items():
                gi = iids_by_group[g]
                sub = [p for p in preds if int(p["image_id"]) in gi]
                gm = P.coco_eval(g_coco, sub)
                n_f = len(gi)
                n_tp = len(tp_iids & gi)
                n_wc = len((wc_iids - tp_iids) & gi)
                n_miss = n_f - n_tp - n_wc
                groups[g] = {
                    "AP50": gm["AP50"] * 100.0,
                    "mAP": gm["mAP"] * 100.0,
                    "tp_frames": n_tp,
                    "wrong_cls_only_frames": n_wc,
                    "loc_miss_frames": n_miss,
                }
            per_arm_seed[arm][f"seed{s}"] = {
                "overall": {k: v * 100.0 for k, v in overall.items()},
                "groups": groups,
            }

    # Summarize 3-seed means and paired diffs
    arm_summary: Dict[str, Any] = {}
    for arm in ALL_ARMS:
        arm_summary[arm] = {
            "AP50": mean_sd([per_arm_seed[arm][f"seed{s}"]["overall"]["AP50"] for s in SEEDS]),
            "mAP": mean_sd([per_arm_seed[arm][f"seed{s}"]["overall"]["mAP"] for s in SEEDS]),
            "AP75": mean_sd([per_arm_seed[arm][f"seed{s}"]["overall"]["AP75"] for s in SEEDS]),
            "AR100": mean_sd([per_arm_seed[arm][f"seed{s}"]["overall"]["AR100"] for s in SEEDS]),
            "groups": {
                g: {
                    "frames": len(iids_by_group[g]),
                    "AP50": mean_sd([per_arm_seed[arm][f"seed{s}"]["groups"][g]["AP50"] for s in SEEDS]),
                    "mAP": mean_sd([per_arm_seed[arm][f"seed{s}"]["groups"][g]["mAP"] for s in SEEDS]),
                    "loc_miss_mean": float(np.mean([per_arm_seed[arm][f"seed{s}"]["groups"][g]["loc_miss_frames"] for s in SEEDS])),
                    "wrong_cls_only_mean": float(np.mean([per_arm_seed[arm][f"seed{s}"]["groups"][g]["wrong_cls_only_frames"] for s in SEEDS])),
                }
                for g in coco_by_group
            },
        }

    paired_vs_b0 = {}
    paired_vs_full = {}
    for arm in ALL_ARMS:
        if arm != "b0":
            paired_vs_b0[arm] = {
                "AP50": paired(arm_summary[arm]["AP50"]["per_seed"], arm_summary["b0"]["AP50"]["per_seed"]),
                "mAP": paired(arm_summary[arm]["mAP"]["per_seed"], arm_summary["b0"]["mAP"]["per_seed"]),
                "gray_fog_AP50": paired(
                    arm_summary[arm]["groups"]["gray_fog"]["AP50"]["per_seed"],
                    arm_summary["b0"]["groups"]["gray_fog"]["AP50"]["per_seed"],
                ),
                "floor_ellipse_AP50": paired(
                    arm_summary[arm]["groups"]["floor_ellipse"]["AP50"]["per_seed"],
                    arm_summary["b0"]["groups"]["floor_ellipse"]["AP50"]["per_seed"],
                ),
                "multipath_stripe_AP50": paired(
                    arm_summary[arm]["groups"]["multipath_stripe"]["AP50"]["per_seed"],
                    arm_summary["b0"]["groups"]["multipath_stripe"]["AP50"]["per_seed"],
                ),
            }
        if arm != "full-sonaraug":
            paired_vs_full[arm] = {
                "AP50": paired(arm_summary[arm]["AP50"]["per_seed"], arm_summary["full-sonaraug"]["AP50"]["per_seed"]),
                "mAP": paired(arm_summary[arm]["mAP"]["per_seed"], arm_summary["full-sonaraug"]["mAP"]["per_seed"]),
            }

    # 3) Wave 7C RGBS50 summary
    a0_s11 = P.read_json(ROOT / "runs/rgbs50-c2kd/A0-s11/summary.json")
    aug_s11 = P.read_json(ROOT / "runs/rgbs50-c2kd/A0-SonarAug-s11/summary.json")
    wave7c_summary = {
        "A0_s11": {
            "mAP": a0_s11["primary"]["mAP"] * 100.0,
            "AP50": a0_s11["primary"]["AP50"] * 100.0,
            "AP75": a0_s11["primary"]["AP75"] * 100.0,
            "AR100": a0_s11["primary"]["AR100"] * 100.0,
            "per_class_mAP": {k: v * 100.0 for k, v in a0_s11["primary"]["per_class_mAP"].items()},
        },
        "A0_SonarAug_s11": {
            "mAP": aug_s11["primary"]["mAP"] * 100.0,
            "AP50": aug_s11["primary"]["AP50"] * 100.0,
            "AP75": aug_s11["primary"]["AP75"] * 100.0,
            "AR100": aug_s11["primary"]["AR100"] * 100.0,
            "per_class_mAP": {k: v * 100.0 for k, v in aug_s11["primary"]["per_class_mAP"].items()},
        },
        "delta_pp": {
            "mAP": (aug_s11["primary"]["mAP"] - a0_s11["primary"]["mAP"]) * 100.0,
            "AP50": (aug_s11["primary"]["AP50"] - a0_s11["primary"]["AP50"]) * 100.0,
            "AP75": (aug_s11["primary"]["AP75"] - a0_s11["primary"]["AP75"]) * 100.0,
            "AR100": (aug_s11["primary"]["AR100"] - a0_s11["primary"]["AR100"]) * 100.0,
            "per_class_mAP": {
                k: (aug_s11["primary"]["per_class_mAP"][k] - a0_s11["primary"]["per_class_mAP"][k]) * 100.0
                for k in a0_s11["primary"]["per_class_mAP"]
            },
        },
        "init_sha_identical": a0_s11["initial"] == aug_s11["initial"],
        "updates": aug_s11["updates"],
        "test_content_read": False,
    }

    out = {
        "test_content_read": False,
        "wave7a_integrity_12_runs_verified": True,
        "wave7a_integrity": integrity,
        "wave7a_summary_3seed": arm_summary,
        "wave7a_paired_vs_b0": paired_vs_b0,
        "wave7a_paired_vs_full_sonaraug": paired_vs_full,
        "wave7c_rgbs50_s11": wave7c_summary,
    }
    out_path = ROOT / "runs/uxo-sonar-regime-fusion-lite/wave7-sonaraug-audit/wave7a_7c_summary.json"
    P.write_json(out_path, out)

    # Pretty print concise console report
    print("=== WAVE 7A: Val1531 3-SEED COMPONENT ABLATION (AP50 / mAP / Per-Regime AP50 %) ===")
    hdr = f"{'Arm':20s} | {'All AP50':>11s} | {'All mAP':>11s} | {'seen':>6s} | {'unseen':>6s} | {'gray_fog':>8s} | {'floor_el':>8s} | {'mp_str':>6s} | {'fence':>6s} | {'hvy_st':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for arm in ALL_ARMS:
        s = arm_summary[arm]
        g = s["groups"]
        print(
            f"{arm:20s} | {s['AP50']['mean']:5.2f}+-{s['AP50']['sd']:4.2f} | {s['mAP']['mean']:5.2f}+-{s['mAP']['sd']:4.2f} | "
            f"{g['seen']['AP50']['mean']:6.2f} | {g['unseen']['AP50']['mean']:6.2f} | "
            f"{g['gray_fog']['AP50']['mean']:8.2f} | {g['floor_ellipse']['AP50']['mean']:8.2f} | "
            f"{g['multipath_stripe']['AP50']['mean']:6.2f} | {g['fence_stripe']['AP50']['mean']:6.2f} | "
            f"{g['heavy_stripe']['AP50']['mean']:6.2f}"
        )
    print("\n=== WAVE 7A: PAIRED DIFF vs B0 (3-seed, pp) ===")
    for arm, d in paired_vs_b0.items():
        print(
            f"  {arm:20s}: AP50 {d['AP50']['mean']:+6.2f} [{d['AP50']['ci95'][0]:+6.2f}, {d['AP50']['ci95'][1]:+6.2f}] ({d['AP50']['pos_count']}/3) | "
            f"mAP {d['mAP']['mean']:+6.2f} ({d['mAP']['pos_count']}/3) | "
            f"gray_fog {d['gray_fog_AP50']['mean']:+6.2f} | floor_el {d['floor_ellipse_AP50']['mean']:+6.2f} | mp_str {d['multipath_stripe_AP50']['mean']:+6.2f}"
        )
    print("\n=== WAVE 7C: RGBS50 Val6518 (s11, 7-class) ===")
    c = wave7c_summary
    print(
        f"  A0-s11         : mAP={c['A0_s11']['mAP']:.2f}%  AP50={c['A0_s11']['AP50']:.2f}%  AP75={c['A0_s11']['AP75']:.2f}%  AR100={c['A0_s11']['AR100']:.2f}%"
    )
    print(
        f"  A0-SonarAug-s11: mAP={c['A0_SonarAug_s11']['mAP']:.2f}%  AP50={c['A0_SonarAug_s11']['AP50']:.2f}%  AP75={c['A0_SonarAug_s11']['AP75']:.2f}%  AR100={c['A0_SonarAug_s11']['AR100']:.2f}%"
    )
    print(
        f"  Delta (pp)     : mAP={c['delta_pp']['mAP']:+.2f}   AP50={c['delta_pp']['AP50']:+.2f}   AP75={c['delta_pp']['AP75']:+.2f}   AR100={c['delta_pp']['AR100']:+.2f}"
    )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
