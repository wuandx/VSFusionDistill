"""Measure the class-only headroom of emitted Val1531 sonar boxes."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))
import run_uxo_sonar_regime_shift as regime


def main() -> None:
    records = regime.load_split_records("val")
    gt = regime.build_gt_coco(records, "sonar")
    annotations = gt.imgToAnns
    saved = ROOT / "runs/uxo-sonar-regime-kd-stage2"
    output = {}
    for arm in ("b0-sonar", "c1-orig", "c1-zs"):
        for seed in range(3):
            name = f"{arm}-seed{seed}"
            predictions = regime.P.read_json(saved / name / "val1531_d0_predictions.json")
            revised = []
            changed = set()
            for pred in predictions:
                target, = annotations[pred["image_id"]]
                overlap = regime.box_iou(
                    regime.P.xywh_to_xyxy(pred["bbox"]).reshape(4),
                    regime.P.xywh_to_xyxy(target["bbox"]).reshape(4),
                )
                if overlap >= 0.5 and pred["category_id"] != target["category_id"]:
                    changed.add(pred["image_id"])
                    pred = dict(pred, category_id=target["category_id"])
                revised.append(pred)
            output[name] = {
                "base": regime.P.coco_eval(gt, predictions),
                "oracle": regime.P.coco_eval(gt, revised),
                "frames_with_relabel": len(changed),
            }
    path = ROOT / "runs/uxo-sonar-regime-fusion-lite/oracle-cls-val1531.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
