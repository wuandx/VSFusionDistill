"""Audit saved G1 detections against frozen Val885 boxes, with one GT per image.

Run: uv run --python 3.11 --with numpy --with pycocotools tools/analysis/diagnose_da_cmold_geom_matches.py
"""

from collections import Counter, defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np
from pycocotools import mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
RUNS = ROOT / "runs/da-cmold-geom"
ARMS = ("g1-b0-iso", "g1-b0-iso-polar2", "g1-b1-polar2-warm")
THRESHOLDS = (75, 85, 90)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replay(gt, predictions, status):
    with redirect_stdout(StringIO()):
        ev = COCOeval(gt, gt.loadRes(predictions), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    expected = status["final_val885"]["metrics"]
    scores = {"mAP": float(ev.stats[0])}
    class_ap = {}
    for i, threshold in enumerate(ev.params.iouThrs):
        level = round(100 * threshold)
        precision = ev.eval["precision"][i, :, :, 0, 2]
        scores[f"AP{level}"] = float(precision.mean())
        class_ap[level] = {int(cid): 100 * float(precision[:, j].mean())
                           for j, cid in enumerate(ev.params.catIds)}
    error = max(abs(scores[key] - expected[key]) for key in scores)
    assert error < 1e-8, error
    return {k: 100 * x for k, x in scores.items()}, class_ap, error, ev.params


def frame_rows(predictions, truth):
    by_image = defaultdict(list)
    for det in predictions:
        assert det["image_id"] in truth
        by_image[det["image_id"]].append(det)
    rows = {}
    for image_id, ann in truth.items():
        candidates = sorted(by_image[image_id], key=lambda p: -p["score"])
        # With no per-image limit reached, each saved box is eligible at maxDets=100.
        assert len(candidates) <= 100
        if not candidates:
            rows[image_id] = {"best_iou": 0., "best_same_class_iou": 0., "top1": None}
            continue
        box = ann["bbox"]
        overlaps = mask.iou([d["bbox"] for d in candidates], [box], [0])[:, 0]
        same_class = [d["category_id"] == ann["category_id"] for d in candidates]
        x, y, w, h = candidates[0]["bbox"]
        gx, gy, gw, gh = box
        rows[image_id] = {
            "best_iou": float(max(overlaps)),
            "best_same_class_iou": max((float(i) for i, ok in zip(overlaps, same_class) if ok), default=0.),
            "top1": {"correct": same_class[0], "iou": float(overlaps[0]), "abs_dw_beams": abs(w-gw),
                     "abs_dh_px": abs(h-gh), "abs_dcx_beams": abs(x+w/2-gx-gw/2),
                     "abs_dcy_px": abs(y+h/2-gy-gh/2)},
        }
    return rows


def match_state(row, threshold):
    if row["best_same_class_iou"] >= threshold:
        return "hit"
    if row["best_iou"] >= threshold:
        return "wrong_class_only"
    return "below_iou" if row["top1"] else "no_box"


def ideal_ap(hit_count, truth_count, recall_grid):
    # All eligible TPs before every FP, with standard 101 recall thresholds and macro class weighting.
    return 100 * float(np.mean(recall_grid <= hit_count / truth_count)) if hit_count else 0.


def inspect(seed, arm, truth, gt):
    folder = RUNS / f"seed-{seed}" / arm
    pred_file = folder / "val885_d0_predictions.json"
    status = read(folder / "status.json")
    assert (status["arm"], status["seed"], status["epochs"], status["updates"], status["test885_accessed"]) == (
        arm, seed, 50, 16600, False)
    preds = read(pred_file)
    scores, class_ap, error, params = replay(gt, preds, status)
    rows = frame_rows(preds, truth)
    result = {"prediction_sha256": digest(pred_file), "status_sha256": digest(folder / "status.json"),
              "n_predictions": len(preds), "max_abs_replay_error_fraction": error, "ap_pct": scores,
              "thresholds": {}}
    by_threshold = {}
    for level in THRESHOLDS:
        threshold = next(t for t in params.iouThrs if round(t * 100) == level)
        states = {i: match_state(row, threshold) for i, row in rows.items()}
        classes = {}
        for cid, cat in gt.cats.items():
            counts = Counter(s for i, s in states.items() if truth[i]["category_id"] == cid)
            class_n = counts.total()
            correct = ideal_ap(counts["hit"], class_n, params.recThrs)
            actual_class = class_ap[level][cid]
            classes[cat["name"]] = {
                "n": class_n, "same_class_hit_frames": counts["hit"], "actual_ap": actual_class,
                "correct_label_ideal_ap": correct, "rank_fp_loss": correct - actual_class,
                "any_label_ideal_ap": ideal_ap(counts["hit"] + counts["wrong_class_only"], class_n, params.recThrs),
            }
        any_ap = float(np.mean([c["any_label_ideal_ap"] for c in classes.values()]))
        correct_ap = float(np.mean([c["correct_label_ideal_ap"] for c in classes.values()]))
        actual = scores[f"AP{level}"]
        assert any_ap + 1e-8 >= correct_ap >= actual - 1e-8
        result["thresholds"][level] = {
            "frames": dict(Counter(states.values())), "any_label_ideal_ap": any_ap,
            "correct_label_ideal_ap": correct_ap, "label_loss": any_ap - correct_ap,
            "rank_fp_loss": correct_ap - actual, "per_class": classes,
        }
        by_threshold[level] = states
    return result, rows, by_threshold


def compare(before, after):
    a, before_rows, before_states = before
    b, after_rows, after_states = after
    matched = [i for i in before_rows if before_rows[i]["top1"] and after_rows[i]["top1"]]
    by_class_state = Counter()
    errors = defaultdict(list)
    for i in matched:
        u, v = before_rows[i]["top1"], after_rows[i]["top1"]
        by_class_state[(u["correct"], v["correct"])] += 1
        for key in ("abs_dw_beams", "abs_dh_px", "abs_dcx_beams", "abs_dcy_px", "iou"):
            errors[key].append(v[key] - u[key])
    result = {"common_top1_frames": len(matched), "top1_corrected": by_class_state[False, True],
              "top1_newly_wrong": by_class_state[True, False],
              "top1_paired_mean_change": {k: float(np.mean(v)) for k, v in errors.items()},
              "thresholds": {}}
    for level in THRESHOLDS:
        transitions = Counter((state, after_states[level][i]) for i, state in before_states[level].items())
        u, v = a["thresholds"][level], b["thresholds"][level]
        geometry = v["any_label_ideal_ap"] - u["any_label_ideal_ap"]
        labels = u["label_loss"] - v["label_loss"]
        ranking = u["rank_fp_loss"] - v["rank_fp_loss"]
        delta = b["ap_pct"][f"AP{level}"] - a["ap_pct"][f"AP{level}"]
        assert abs(delta - geometry - labels - ranking) < 1e-8
        result["thresholds"][level] = {
            "delta_ap": delta, "any_label_candidate_coverage": geometry,
            "correct_class_availability": labels, "ranking_and_false_positives": ranking,
            "gained_hits": sum(n for (x, y), n in transitions.items() if y == "hit" and x != "hit"),
            "lost_hits": sum(n for (x, y), n in transitions.items() if x == "hit" and y != "hit"),
            "frame_transitions": {f"{x}_to_{y}": n for (x, y), n in sorted(transitions.items())},
        }
    return result


def main():
    gt_file = DATA / "sonar_val_coco.json"
    freeze = DATA / "freeze.json"
    assert digest(freeze) == "a5c24647cffc5679ca00970dacd088b1adc254083c95ca84cadd97a30b439476"
    assert digest(gt_file) == read(freeze)["manifest_sha256"][gt_file.name]
    with redirect_stdout(StringIO()):
        gt = COCO(str(gt_file))
    truth = {a["image_id"]: a for a in gt.anns.values()}
    assert len(truth) == len(gt.anns) == len(gt.imgs) == 885 and set(truth) == set(gt.imgs)
    assert len(gt.cats) == 3 and all(not a.get("iscrowd") and not a.get("ignore") for a in gt.anns.values())
    report = {
        "split": "Val885 d0", "test885_accessed": False, "val_gt_sha256": digest(gt_file),
        "freeze_sha256": digest(freeze), "n_images": len(truth),
        "notes": [
            "All detections are the saved post-NMS candidates. COCOeval replay uses area=all, maxDets=100.",
            "For each IoU cutoff, geometric potential is ideal 101-point, class-averaged AP if any saved box "
            "meeting IoU can take the correct label and sort ahead of all false positives.",
            "Subtract label loss when only wrong-label boxes meet IoU. Subtract ranking/FP loss for actual AP. "
            "The signed changes in this ordered accounting sum to the AP change; these are not causal effects.",
            "Frame counts weight all frames equally. AP weights classes equally. Top1 errors use frames with "
            "a prediction in both arms, irrespective of class. A no-box frame stays in the AP computation.",
        ],
        "seeds": {},
    }
    for seed in range(3):
        arms = {arm: inspect(seed, arm, truth, gt) for arm in ARMS}
        report["seeds"][seed] = {
            "arms": {arm: data[0] for arm, data in arms.items()},
            "polar2_minus_iso": compare(arms[ARMS[0]], arms[ARMS[1]]),
            "warm_minus_polar2": compare(arms[ARMS[1]], arms[ARMS[2]]),
        }
    output = RUNS / "g1_val885_matches.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(output)


if __name__ == "__main__":
    main()
