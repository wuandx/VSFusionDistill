"""Recompute the four-arm Val725 metrics without third-party dependencies.

Only reads the supplied JSON/JSONL inputs. Prints the comparison report to stdout;
it does not write any files. All AP values and differences are in percentage points.
"""

import json
from pathlib import Path


def read_json(path):
    """Accept either one JSON document or a JSON-lines file, without executing input."""
    text = path.read_text(encoding="utf-8-sig")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
        for order, record in enumerate(records):
            if isinstance(record, dict):
                record.setdefault("_order", order)
        return records


ROOT = Path(
    "D:/agent_workspace/水下/声呐目标检测_workflow/experiment/archive/"
    "cmold-instance-aligned-kd-2077/analysis"
)
IOU_THRESHOLDS = [0.50 + 0.05 * i for i in range(10)]
RECALL_THRESHOLDS = [i / 100 for i in range(101)]


def read_json(path):
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def read_predictions(path):
    records = read_json(path)
    if not isinstance(records, list):
        raise TypeError(f"Expected prediction records in {path}")
    for order, record in enumerate(records):
        record["_order"] = order
    return records


def iou(first, second):
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left, top = max(ax, bx), max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def class_ap(ground_truth, predictions, category, threshold):
    """COCO-style AP: greedy IoU matching, stable score ordering, 101-point PR."""
    truths = {}
    for gt in ground_truth:
        if gt["category_id"] == category:
            truths.setdefault(gt["image_id"], []).append(gt)
    candidates = [p for p in predictions if p["category_id"] == category]
    candidates.sort(key=lambda p: (-p["score"], p["_order"]))
    matched = {image_id: [False] * len(items) for image_id, items in truths.items()}
    labels = []
    for prediction in candidates:
        image_truths = truths.get(prediction["image_id"], [])
        best_index, best_iou = None, -1.0
        for index, gt in enumerate(image_truths):
            if matched[prediction["image_id"]][index]:
                continue
            overlap = iou(prediction["bbox"], gt["bbox"])
            if overlap > best_iou:
                best_index, best_iou = index, overlap
        if best_index is not None and best_iou >= threshold:
            matched[prediction["image_id"]][best_index] = True
            labels.append(1)
        else:
            labels.append(0)

    true_positives = 0
    false_positives = 0
    precisions, recalls = [], []
    total = len(truths)
    if total == 0:
        return None
    for label in labels:
        true_positives += label
        false_positives += 1 - label
        precisions.append(true_positives / (true_positives + false_positives))
        recalls.append(true_positives / total)

    interpolated = []
    for recall_threshold in RECALL_THRESHOLDS:
        candidates_at_recall = [
            precision for precision, recall in zip(precisions, recalls)
            if recall >= recall_threshold
        ]
        interpolated.append(max(candidates_at_recall, default=0.0))
    return sum(interpolated) / len(RECALL_THRESHOLDS)


def recompute(ground_truth, predictions):
    categories = sorted({gt["category_id"] for gt in ground_truth})
    assert categories == [1, 2, 3], f"Expected categories [1, 2, 3], got {categories}"
    image_ids = {gt["image_id"] for gt in ground_truth}
    assert len(ground_truth) == 725 and len(image_ids) == 725

    ap_by_threshold = []
    for threshold in IOU_THRESHOLDS:
        values = [class_ap(ground_truth, predictions, c, threshold) for c in categories]
        assert all(value is not None for value in values)
        ap_by_threshold.append(100.0 * sum(values) / len(values))

    covered = 0
    for gt in ground_truth:
        if any(
            p["image_id"] == gt["image_id"]
            and p["category_id"] == gt["category_id"]
            and iou(p["bbox"], gt["bbox"]) >= 0.75
            for p in predictions
        ):
            covered += 1
    return {
        "mAP": sum(ap_by_threshold) / len(ap_by_threshold),
        "AP50": ap_by_threshold[0],
        "AP75": ap_by_threshold[5],
        "coverage75": covered,
    }


def self_test():
    """Three images, three classes; includes tied scores and a duplicate detection."""
    ground_truth = [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
        {"image_id": 2, "category_id": 1, "bbox": [100, 100, 10, 10]},
        {"image_id": 3, "category_id": 2, "bbox": [0, 0, 10, 10]},
        {"image_id": 3, "category_id": 3, "bbox": [200, 200, 10, 10]},
    ]
    predictions = [
        # Both score 0.90. The second is a duplicate, so it must be an FP.
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.90},
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.90},
        # Same tied score, processed third. IoU=0.80: TP at 0.75, FP at 0.80.
        {"image_id": 2, "category_id": 1, "bbox": [101, 100, 10, 10], "score": 0.90},
        # A wrong-class prediction cannot consume the category-2 ground truth.
        {"image_id": 3, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.95},
        {"image_id": 3, "category_id": 2, "bbox": [0, 0, 10, 10], "score": 0.90},
    ]
    for order, prediction in enumerate(predictions):
        prediction["_order"] = order

    # Category 1 has two truths. Score order: img3 (FP, no class-1 truth there),
    # img1 exact (TP), img1 duplicate (FP), img2 IoU .818 (TP at .50/.75/.80).
    # Points: (0,0) (.5,.5) (.5,.333) (1,.5).  Envelope is .5 at every recall -> AP .5.
    for threshold in (0.50, 0.75, 0.80):
        assert abs(class_ap(ground_truth, predictions, 1, threshold) - 0.5) < 1e-12
    # Category 2 AP50 is 1; category 3 has no predictions and therefore AP50 is 0.
    assert class_ap(ground_truth, predictions, 2, 0.50) == 1.0
    assert class_ap(ground_truth, predictions, 3, 0.50) == 0.0

    # The duplicate alone would have doubled the matched object without one-to-one matching.
    assert iou(predictions[0]["bbox"], predictions[1]["bbox"]) == 1.0
    assert abs(iou(ground_truth[1]["bbox"], predictions[2]["bbox"]) - 90 / 110) < 1e-12  # img2: IoU .818, TP at .80
    assert iou(predictions[0]["bbox"], predictions[2]["bbox"]) == 0.0  # different images
    print("SELF_TEST: PASS")
    print(f"SELF_TEST: category1 AP50={100*class_ap(ground_truth, predictions, 1, 0.50):.2f}, "
          f"AP75={100*class_ap(ground_truth, predictions, 1, 0.75):.2f}, AP80={100*class_ap(ground_truth, predictions, 1, 0.80):.2f}")
    print("SELF_TEST: category2 AP50=100.00, category3 AP50=0.00")
    print("SELF_TEST: duplicate=FP; ties=input order; 101-point interpolation=PASS")


def registered_row(registered, name):
    """One run record from local-readings.json: {"runs": [{"arm","seed","pooled",...}]}."""
    for record in registered["runs"]:
        if f"{record['arm']}-{record['seed']}" == name:
            return record
    raise KeyError(f"Cannot locate registered metrics for {name}")


def metric(row, metric_name):
    if metric_name == "coverage75":
        return int(row["coverage75"])
    return float(row["pooled"][metric_name])


def main():
    print("SELF_TEST_EXAMPLE: 3 images; classes 1/2/3; duplicate + tied scores")
    self_test()
    ground_truth = read_json(ROOT / "val725-ground-truth.json")
    registered = read_json(ROOT / "local-readings.json")
    model_names = sorted(p.stem for p in (ROOT / "predictions").glob("*.json"))
    assert len(model_names) == len(set(model_names)) == len(list((ROOT / "predictions").glob("*.json"))), model_names
    print("MODEL_NAMES:", model_names)
    print("COMPARISON_ROWS_BEGIN")
    for name in model_names:
        calculated = recompute(ground_truth, read_predictions(ROOT / "predictions" / f"{name}.json"))
        row = registered_row(registered, name)
        values = {"model": name, "calculated": calculated}
        for key in ("mAP", "AP50", "AP75", "coverage75"):
            values[f"registered_{key}"] = metric(row, key)
            values[f"delta_{key}"] = calculated[key] - values[f"registered_{key}"]
        print(json.dumps(values, ensure_ascii=False))
    print("COMPARISON_ROWS_END")


if __name__ == "__main__":
    main()
