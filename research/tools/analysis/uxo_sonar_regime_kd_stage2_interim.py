"""Stage-2 2.1 interim check: the paired-difference noise floor from the completed seeds.

Answers one question only: with the measured paired-difference SD, would 8 seeds per arm
be enough to decide? It reports and applies the stop rule, it does not change n.

Reads only what the arms already wrote (status.json and val1531_d0_predictions.json).
No training, no new model evaluation; the unseen-regime split re-runs COCOeval on a
subset of the saved predictions, exactly as stage 0's regime breakdown does.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
STAGE2 = ROOT / "runs/uxo-sonar-regime-kd-stage2"
SPLIT_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"

sys.path.insert(0, str(ROOT / "tools/baselines"))
import run_uxo_sonar_regime_shift as R  # noqa: E402

# Same convention as runs/uxo-sonar-regime-shift/regime_breakdown.py.
KEEP_TRAIN_REGIME = {
    "100lbs_aircraft_bomb": "clean_arc",
    "mortar_shell": "bright_large",
    "incindiary_grenade": "clean_bright",
}

# Pre-registered multipliers for n = 8, df = 7 (plan section 7):
#   95% CI half-width = t(0.975,7)/sqrt(8) = 2.365/2.828 = 0.836
#   minimum detectable effect at 80% power = (t(0.975,7)+t(0.80,7))/sqrt(8) = 1.153
CI_HALF_PER_SD = 0.836
MDE_PER_SD = 1.153
STOP_MDE_POINTS = 15.0

FORMS = ("orig", "zs")


def arm_name(kind: str, seed: int) -> str:
    return f"b0-sonar-seed{seed}" if kind == "b0" else f"c1-{kind}-seed{seed}"


def read_status(name: str) -> Optional[Dict[str, Any]]:
    path = STAGE2 / name / "status.json"
    if not path.exists():
        return None
    try:
        s = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return s if int(s.get("updates", -1)) == 9050 else None


def regime_of_recording() -> Dict[str, str]:
    out: Dict[str, str] = {}
    with (SPLIT_DIR / "recordings.csv").open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            out[row["recording"]] = row["sonar_regime"]
    return out


def unseen_ids(val_recs: List[Dict[str, Any]], regime_of: Dict[str, str]) -> List[int]:
    seen = {r["image_id"] for r in val_recs
            if KEEP_TRAIN_REGIME[R.CLASS_NAMES[r["category_id"] - 1]] == regime_of[r["recording"]]}
    return [r["image_id"] for r in val_recs if r["image_id"] not in seen]


def unseen_metrics(name: str, val_recs: List[Dict[str, Any]],
                   regime_of: Dict[str, str]) -> Optional[Dict[str, Any]]:
    pred_path = STAGE2 / name / "val1531_d0_predictions.json"
    if not pred_path.exists():
        return None
    ids = set(unseen_ids(val_recs, regime_of))
    recs = [r for r in val_recs if r["image_id"] in ids]
    preds = [p for p in json.loads(pred_path.read_text(encoding="utf-8"))
             if int(p["image_id"]) in ids]
    m = R.P.coco_eval(R.build_gt_coco(recs, "sonar"), preds)
    fop = R.fixed_op_metrics(R.gt_xyxy_map(recs, "sonar"), preds)
    return {
        "frames": len(recs),
        "AP50": m["AP50"],
        "mAP": m["mAP"],
        "R50": fop["overall"]["R50"],
        "wrong_top1": fop["overall"]["wrong_top1"],
        "miss": fop["overall"]["miss"],
        "unmatched_fp": fop["overall"]["unmatched_fp"],
    }


def paired_stats(deltas: List[float]) -> Dict[str, Any]:
    n = len(deltas)
    if n < 2:
        return {"n": n, "deltas_points": [round(d * 100, 2) for d in deltas]}
    sd = statistics.stdev(deltas)
    mean = statistics.fmean(deltas)
    return {
        "n": n,
        "deltas_points": [round(d * 100, 2) for d in deltas],
        "mean_points": round(mean * 100, 2),
        "sd_points": round(sd * 100, 2),
        "ci_half_width_at_n8_points": round(CI_HALF_PER_SD * sd * 100, 2),
        "min_detectable_effect_at_n8_points": round(MDE_PER_SD * sd * 100, 2),
        "stop_this_arm": bool(MDE_PER_SD * sd * 100 > STOP_MDE_POINTS),
        "current_ci_half_width_points_descriptive_only": round(
            4.303 * sd / math.sqrt(n) * 100, 2),
    }


def main() -> None:
    regime_of = regime_of_recording()
    val_recs = R.load_split_records("val")

    arms: Dict[str, Any] = {}
    for kind in ("b0", "orig", "zs"):
        for seed in range(8):
            name = arm_name(kind, seed)
            s = read_status(name)
            if s is None:
                continue
            fp = s["final_pooled"]
            arms[name] = {
                "kind": kind,
                "seed": seed,
                "deterministic": s.get("deterministic"),
                "pooled_AP50": fp["AP50"],
                "pooled_AP75": fp["AP75"],
                "pooled_mAP": fp["mAP"],
                "fixed_op_overall": s["final_fixed_op"]["overall"],
                "unseen": unseen_metrics(name, val_recs, regime_of),
            }

    report: Dict[str, Any] = {
        "arms_completed": sorted(arms),
        "n_arms_completed": len(arms),
        "multipliers": {"ci_half_per_sd": CI_HALF_PER_SD, "mde_per_sd": MDE_PER_SD,
                        "target_n": 8, "stop_mde_points": STOP_MDE_POINTS},
        "arms": arms,
    }

    for form in FORMS:
        seeds = [sd for sd in range(8)
                 if arm_name(form, sd) in arms and arm_name("b0", sd) in arms]
        pooled = [arms[arm_name(form, sd)]["pooled_AP50"] - arms[arm_name("b0", sd)]["pooled_AP50"]
                  for sd in seeds]
        unseen = []
        for sd in seeds:
            a, b = arms[arm_name(form, sd)]["unseen"], arms[arm_name("b0", sd)]["unseen"]
            if a and b:
                unseen.append(a["AP50"] - b["AP50"])
        report[f"paired_{form}"] = {
            "seeds": seeds,
            "pooled_AP50": paired_stats(pooled),
            "unseen_AP50_reported_not_judged": paired_stats(unseen),
        }

    b0 = [v["pooled_AP50"] for v in arms.values() if v["kind"] == "b0"]
    if len(b0) >= 2:
        sd = statistics.stdev(b0)
        report["b0_marginal"] = {
            "n": len(b0),
            "values_points": [round(v * 100, 2) for v in sorted(b0)],
            "sd_points": round(sd * 100, 2),
            "min_detectable_effect_at_n8_points": round(MDE_PER_SD * sd * 100, 2),
        }

    out = STAGE2 / (sys.argv[1] if len(sys.argv) > 1 else "interim-2.1.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"已完成臂 {len(arms)}/24")
    for name in sorted(arms):
        a = arms[name]
        u = a["unseen"]
        line = (f"  {name:18s} pooled AP50 {a['pooled_AP50']*100:6.2f}  "
                f"AP75 {a['pooled_AP75']*100:6.2f}  mAP {a['pooled_mAP']*100:6.2f}")
        if u:
            line += f"  unseen AP50 {u['AP50']*100:6.2f}  R50 {u['R50']*100:6.2f}"
        print(line)
    for form in FORMS:
        p = report[f"paired_{form}"]["pooled_AP50"]
        print(f"\n[{form}] 成对差 {p.get('deltas_points')}  n={p['n']}")
        if "sd_points" in p:
            print(f"  均值 {p['mean_points']:+.2f}  SD {p['sd_points']:.2f}  "
                  f"n=8 最小可检出效应 {p['min_detectable_effect_at_n8_points']:.2f} 点  "
                  f"95% CI 半宽 {p['ci_half_width_at_n8_points']:.2f} 点  "
                  f"{'→ 停该臂' if p['stop_this_arm'] else '→ 继续'}")
    if "b0_marginal" in report:
        b = report["b0_marginal"]
        print(f"\n[B0 边际] n={b['n']} SD {b['sd_points']:.2f} 点  "
              f"n=8 最小可检出效应 {b['min_detectable_effect_at_n8_points']:.2f} 点")
    print(f"\n写入 {out}")


if __name__ == "__main__":
    main()
