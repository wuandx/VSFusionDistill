"""Recompute three COCO recall limits and independently count single-GT matches."""

from collections import Counter, defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from pycocotools import cocoeval, mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CAPS = (1, 10, 100)
METRICS = dict(mAP=0, AP50=1, AP75=2, AR1=6, AR10=7, AR100=8)


def payload(path, bundle=None):
    if bundle is None:
        path = Path(path)
        data = path.read_bytes()
        name = path.relative_to(ROOT).as_posix()
    else:
        data = bundle.read(path)
        name = f"{Path(bundle.filename).name}!{path}"
    return json.loads(data), {"path": name, "sha256": sha256(data).hexdigest()}


def bbox_iou(left, right):
    x, y, w, h = left
    a, b, c, d = right
    iw = max(0.0, min(x + w, a + c) - max(x, a))
    ih = max(0.0, min(y + h, b + d) - max(y, b))
    intersection = iw * ih
    return intersection / (w * h + c * d - intersection)


def score(gt_input, pred_input, metrics_input, expected_images):
    gt_data, gt_origin = gt_input
    rows, pred_origin = pred_input
    stored, ref_origin = metrics_input if metrics_input else (None, None)
    with redirect_stdout(StringIO()):
        gt = COCO()
        gt.dataset = gt_data
        gt.createIndex()
        evaluator = COCOeval(gt, gt.loadRes([r.copy() for r in rows]), "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    assert evaluator.params.useCats == 1 and evaluator.params.maxDets == list(CAPS)
    assert len(gt.imgs) == len(gt.anns) == expected_images and len(gt.cats) == 3
    assert all(len(anns) == 1 for anns in gt.imgToAnns.values())
    assert all(not a.get("iscrowd") and not a.get("ignore") for a in gt_data["annotations"])
    pooled = {key: float(evaluator.stats[index]) for key, index in METRICS.items()}
    error = max(abs(pooled[key] - stored["pooled"][key]) for key in METRICS) if stored else None
    assert error is None or error <= 1e-7, error
    limits = evaluator.params.iouThrs
    candidate_groups = defaultdict(list)
    for det in rows:
        assert det["image_id"] in gt.imgs and det["category_id"] in gt.cats
        candidate_groups[det["image_id"], det["category_id"]].append(det)
    counts = Counter()
    all_counts = Counter()
    for (img, _), dets in candidate_groups.items():
        all_counts[img] += len(dets)
    matrix = np.zeros((len(limits), len(gt.cats), len(CAPS)), dtype=int)
    gt_sizes = []
    categories = {}
    for ki, cat in enumerate(evaluator.params.catIds):
        objects = [ann for ann in gt.anns.values() if ann["category_id"] == cat]
        gt_sizes.append(len(objects))
        num_deeper = 0
        for ann in objects:
            candidates = sorted(candidate_groups[ann["image_id"], cat], key=lambda row: -row["score"])
            counts[len(candidates)] += 1
            num_deeper += len(candidates) > 10
            ious = [bbox_iou(row["bbox"], ann["bbox"]) for row in candidates]
            for mi, cap in enumerate(CAPS):
                matrix[:, ki, mi] += (max(ious[:cap], default=0.0) >= limits)
        categories[gt.cats[cat]["name"]] = {
            "gt_images": len(objects), "gt_category_images_with_over_10_candidates": num_deeper,
            "matches_by_iou_cap": matrix[:, ki, :].tolist(),
            "matched_gt_rank_2_to_10_by_iou": (matrix[:, ki, 1] - matrix[:, ki, 0]).tolist(),
            "matched_gt_rank_11_to_100_by_iou": (matrix[:, ki, 2] - matrix[:, ki, 1]).tolist(),
        }
    ratios = matrix / np.asarray(gt_sizes)[None, :, None]
    check = evaluator.eval["recall"][:, :, 0, :]
    direct_error = float(np.max(np.abs(check - ratios)))
    assert direct_error < 1e-12, direct_error
    return dict(inputs=dict(gt=gt_origin, predictions=pred_origin, metrics=ref_origin),
                images=len(gt.imgs), predictions=len(rows), pooled=pooled,
                max_archive_error=error, max_direct_vs_coco_recall_error=direct_error,
                ar_2_to_10_pp=100 * (pooled["AR10"] - pooled["AR1"]),
                ar_11_to_100_pp=100 * (pooled["AR100"] - pooled["AR10"]),
                all_class_max_detections_per_image=max(all_counts.values()),
                any_category_max_detections_per_image=max(map(len, candidate_groups.values())),
                gt_category_max_detections_per_image=max(counts),
                images_with_any_category_over_10=len({img for (img, _), ds in candidate_groups.items() if len(ds)>10}),
                images_with_gt_category_over_10=sum(n for k, n in counts.items() if k > 10),
                gt_category_candidate_histogram=dict(sorted(counts.items())), by_category=categories)


def main():
    data = ROOT / "DataSet/paired_scene_coverage_compact"
    outputs = {}
    gt445 = payload(data / "bomb-val-test-swap-4787/sonar_val_coco.json")
    for group, branch in (("a","a-sonar"),("c","b-cmold")):
        node = ROOT / "runs/cmold-topk-4787" / branch / "train/monitor_val_actual_raw_epoch050"
        outputs[f"val445/seed-0/{group}"] = score(gt445, payload(node/"predictions.json"),
                                                 payload(node/"metrics.json"), 445)
    with ZipFile(HERE/"val885-inputs.zip") as bundle:
        gt885 = payload("gt.json", bundle)
        for seed in (0, 1):
            for group in ("a","c","a-flip","c-flip"):
                path = f"seed-{seed}/{group}"
                outputs[f"val885/{path}"] = score(gt885, payload(f"{path}/predictions.json", bundle),
                                                 payload(f"{path}/metrics.json", bundle), 885)
    flyby = ROOT / "runs/sonar-teacher-cmold-2655/ap50-followup/flyby/scored"
    gt224 = payload(flyby/"sonar-holdout-coco.json")
    for seed in (0,1):
        for group in ("a","c"):
            path = flyby / f"seed-{seed}" / group
            outputs[f"flyby224/seed-{seed}/{group}"] = score(gt224, payload(path/"predictions.json"),
                                                            payload(path/"metrics.json"), 224)
    hashes = {Path(f).name: sha256(Path(f).read_bytes()).hexdigest()
              for f in (cocoeval.__file__, mask._mask.__file__, __file__, HERE/"plan.md", HERE/"val885-inputs.zip")}
    record = dict(pycocotools=version("pycocotools"), evaluator_and_source_sha256=hashes,
                  iou_threshold_percent=list(range(50,100,5)), max_dets=list(CAPS), arms=outputs)
    (HERE / "results.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
