"""Stage 0 regime breakdown: split each arm's Val1531 predictions by sonar regime.

Reads only Val1531 predictions already written by the three arms. No training,
no new model evaluation.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
RUN = ROOT / "runs/uxo-sonar-regime-shift"
SPLIT_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"

sys.path.insert(0, str(ROOT / "tools/baselines"))
import run_uxo_sonar_regime_shift as R  # noqa: E402

ARMS = {"b0-sonar": "B0", "b0-stepmatched": "B0-stepmatched", "tcam": "Tcam"}
KEEP_TRAIN_REGIME = {
    "100lbs_aircraft_bomb": "clean_arc",
    "mortar_shell": "bright_large",
    "incindiary_grenade": "clean_bright",
}


def main() -> None:
    regime_of_rec: dict[str, str] = {}
    with (SPLIT_DIR / "recordings.csv").open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            regime_of_rec[row["recording"]] = row["sonar_regime"]

    val_recs = R.load_split_records("val")
    by_regime: dict[str, list] = {}
    for r in val_recs:
        by_regime.setdefault(regime_of_rec[r["recording"]], []).append(r)

    out: dict[str, object] = {"val_regime_counts": {k: len(v) for k, v in sorted(by_regime.items())}}
    arms: dict[str, object] = {}

    for d, name in ARMS.items():
        preds = json.loads((RUN / d / "val1531_d0_predictions.json").read_text(encoding="utf-8"))
        per: dict[str, object] = {}
        for regime, recs in sorted(by_regime.items()):
            ids = {r["image_id"] for r in recs}
            sub = [p for p in preds if int(p["image_id"]) in ids]
            coco = R.build_gt_coco(recs, "sonar" if d != "tcam" else "camera")
            m = R.P.coco_eval(coco, sub)
            gt_map = R.gt_xyxy_map(recs, "sonar" if d != "tcam" else "camera")
            fop = R.fixed_op_metrics(gt_map, sub)
            per[regime] = {
                "frames": len(recs),
                "AP50": m["AP50"],
                "mAP": m["mAP"],
                "R50": fop["overall"]["R50"],
                "wrong_top1": fop["overall"]["wrong_top1"],
                "miss": fop["overall"]["miss"],
            }
        # Train-seen regime vs the rest, per class
        seen = [r for r in val_recs
                if KEEP_TRAIN_REGIME[R.CLASS_NAMES[r["category_id"] - 1]] == regime_of_rec[r["recording"]]]
        unseen = [r for r in val_recs if r not in seen]
        grouped = {}
        for tag, recs in (("train_seen_regime", seen), ("unseen_regime", unseen)):
            ids = {r["image_id"] for r in recs}
            sub = [p for p in preds if int(p["image_id"]) in ids]
            mod = "sonar" if d != "tcam" else "camera"
            coco = R.build_gt_coco(recs, mod)
            m = R.P.coco_eval(coco, sub)
            fop = R.fixed_op_metrics(R.gt_xyxy_map(recs, mod), sub)
            grouped[tag] = {
                "frames": len(recs),
                "AP50": m["AP50"],
                "mAP": m["mAP"],
                "R50": fop["overall"]["R50"],
                "wrong_top1": fop["overall"]["wrong_top1"],
            }
        arms[name] = {"per_regime": per, "grouped": grouped}

    out["arms"] = arms
    (RUN / "regime-breakdown.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Val1531 各声呐档帧数: {out['val_regime_counts']}")
    for name, a in arms.items():
        print(f"\n=== {name} ===")
        for tag, g in a["grouped"].items():
            print(f"  {tag:18s} 帧 {g['frames']:5d}  AP50 {g['AP50']*100:6.2f}  "
                  f"mAP {g['mAP']*100:6.2f}  R50 {g['R50']*100:6.2f}  错类帧 {g['wrong_top1']:4d}")
        for regime, g in a["per_regime"].items():
            print(f"    {regime:18s} 帧 {g['frames']:5d}  AP50 {g['AP50']*100:6.2f}  "
                  f"R50 {g['R50']*100:6.2f}  错类 {g['wrong_top1']:4d}  漏检 {g['miss']:4d}")


if __name__ == "__main__":
    main()
