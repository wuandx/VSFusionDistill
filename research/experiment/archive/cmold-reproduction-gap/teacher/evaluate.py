"""Re-score archived development predictions, retaining only permitted recordings."""

from collections import defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA = Path("DataSet/paired_scene_coverage_compact")
PAIR_SET = DATA / "recording-repartition/recording-pairs-6-2-2"
META = PAIR_SET / "recordings.json"
TEACHER_2655 = Path("runs/camera-teacher-train2655-val885/train/monitor_val_actual_raw_epoch050")
TEACHER_4787 = Path("runs/cmhd50_camera_grenade_paired_4787/bomb-val-test-swap")
RUNS = {
    "Train2655_Val725": (PAIR_SET / "camera_val_coco.json", TEACHER_2655 / "predictions.json",
                         TEACHER_2655 / "metrics.json", 725),
    "Train4787_Val445": (DATA / "bomb-val-test-swap-4787/camera_val_coco.json",
                         TEACHER_4787 / "val-predictions.json", TEACHER_4787 / "val-metrics.json", 445),
}
METRIC_KEYS = ("mAP", "AP50", "AP75", "AR1", "AR10", "AR100")


def load(path):
    return json.loads((ROOT / path).read_bytes())


def fingerprint(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


def iou(box, target):
    x, y, w, h = box
    a, b, c, d = target
    shared = max(0, min(x + w, a + c) - max(x, a)) * max(0, min(y + h, b + d) - max(y, b))
    return shared / (w * h + c * d - shared)


def evaluate(gt, predictions, ids):
    with redirect_stdout(StringIO()):
        ev = COCOeval(gt, gt.loadRes(deepcopy(predictions)), "bbox")
        ev.params.imgIds = sorted(ids)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    metrics = dict(zip(METRIC_KEYS, (float(ev.stats[i]) for i in (0, 1, 2, 6, 7, 8)), strict=True))
    precision = ev.eval["precision"][:, :, :, 0, -1]
    curve = {str(round(100 * t)): float(v[v >= 0].mean())
             for t, v in zip(ev.params.iouThrs, precision, strict=True)}
    assert abs(np.mean(list(curve.values())) - metrics["mAP"]) < 1e-10
    per_class = {}
    for i, cat in enumerate(ev.params.catIds):
        tensor = precision[:, :, i]
        if np.any(tensor >= 0):
            per_class[gt.cats[cat]["name"]] = {
                str(round(100 * t)): float(v[v >= 0].mean())
                for t, v in zip(ev.params.iouThrs, tensor, strict=True)}
    bands = {"50-75": range(50, 76, 5), "80-85": (80, 85), "90-95": (90, 95)}
    deficit = {group: 10 * sum(1 - curve[str(t)] for t in thresholds)
               for group, thresholds in bands.items()}
    assert abs(sum(deficit.values()) - 100 * (1 - metrics["mAP"])) < 1e-9
    return dict(metrics=metrics, ap_by_iou=curve, per_class_ap_by_iou=per_class,
                contribution_to_gap_from_100_pp=deficit)


def run(gt_path, predictions_path, metrics_path, expected, recordings):
    source = load(gt_path)
    images = [im for im in source["images"] if not recordings[im["recording"]]["original_research_held_out"]]
    ids = {im["id"] for im in images}
    anns = [ann for ann in source["annotations"] if ann["image_id"] in ids]
    assert expected == len(images) == len(ids) == len(anns) == len({a["image_id"] for a in anns})
    assert all(not a["iscrowd"] and not a.get("ignore") for a in anns)
    targets = {a["image_id"]: a for a in anns}
    rec_ids = defaultdict(set)
    for im in images:
        rec_ids[im["recording"]].add(im["id"])
    gt = COCO()
    gt.dataset = dict(images=images, annotations=anns, categories=source["categories"])
    with redirect_stdout(StringIO()):
        gt.createIndex()
    assert len(gt.cats) == 3 and set(gt.cats) == {a["category_id"] for a in anns}
    predictions = [p for p in load(predictions_path) if p["image_id"] in ids]
    assert all(p["category_id"] in gt.cats and np.isfinite([p["score"], *p["bbox"]]).all() and
               min(p["bbox"][2:]) > 0 for p in predictions)
    by_image = defaultdict(list)
    for p in predictions:
        by_image[p["image_id"]].append(p)
    original = evaluate(gt, predictions, ids)
    archived = load(metrics_path)
    errors = []
    if len(ids) == len(source["images"]):
        errors.append(max(abs(original["metrics"][k] - archived["pooled"][k]) for k in METRIC_KEYS))
    else:
        for recording, subset in rec_ids.items():
            metrics = evaluate(gt, predictions, subset)["metrics"]
            old = archived["per_recording"][recording]
            assert len(subset) == old["images"]
            errors.append(max(abs(metrics[k] - old["metrics"][k]) for k in METRIC_KEYS))
    assert max(errors) < 1e-10

    ideals = []
    overlaps = defaultdict(list)
    for image_id, a in targets.items():
        correct = [p for p in by_image[image_id] if p["category_id"] == a["category_id"]]
        if correct:
            box = max(correct, key=lambda p: iou(p["bbox"], a["bbox"]))
            best_iou = iou(box["bbox"], a["bbox"])
            ideals.append(dict(box, score=best_iou))
        else:
            best_iou = 0
        overlaps[a["category_id"]].append(best_iou)
    upper = evaluate(gt, ideals, ids)
    # For one GT per image, ideal per-class precision is one up to its attainable
    # recall. The COCO AP grid has 101 recall points, including both endpoints.
    params = COCOeval(iouType="bbox").params
    for cat, values in overlaps.items():
        curve = upper["per_class_ap_by_iou"][gt.cats[cat]["name"]]
        for t in params.iouThrs:
            hits = sum(v >= t for v in values)
            analytical = np.mean(params.recThrs <= hits / len(values)) if hits else 0.0
            assert abs(analytical - curve[str(round(100 * t))]) < 1e-10
    assert upper["metrics"]["mAP"] >= original["metrics"]["mAP"] - 1e-10

    leave_one = {}
    for recording, removed in sorted(rec_ids.items()):
        remaining = ids - removed
        classes = sorted({targets[i]["category_id"] for i in remaining})
        leave_one[recording] = dict(removed=len(removed), remaining=len(remaining), classes=classes,
                                    metrics=evaluate(gt, predictions, remaining)["metrics"])
    names = [gt_path, predictions_path, metrics_path, META]
    return dict(inputs={p.as_posix(): fingerprint(p) for p in names},
                selected_sample_names_sha256=sha256("\n".join(sorted(i["sample"] for i in images)).encode()).hexdigest(),
                n_images=len(ids), n_recordings=len(rec_ids), n_predictions=len(predictions),
                n_same_class_candidates_in_oracle=len(ideals), reference_max_error=max(errors),
                archived_full_metrics={k: archived["pooled"][k] for k in METRIC_KEYS},
                actual=original, oracle=upper, leave_one_recording=leave_one,
                counts_per_category={gt.cats[c]["name"]: len(v) for c, v in overlaps.items()})


if __name__ == "__main__":
    records = load(META)
    results = {key: run(*args, records) for key, args in RUNS.items()}
    report = dict(pycocotools=version("pycocotools"), numpy=version("numpy"), results=results)
    (HERE / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
