"""Apply the frozen Val885 confidence rule to the archived Test885 predictions."""

from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
from math import isclose, isfinite
from pathlib import Path
from random import Random

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[3]
DATA = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
SONAR = ROOT / "runs/sonar-teacher-cmold-2655/test885"
CAMERA = ROOT / "runs/camera-teacher-train2655-val885/test885"
PLAN = ROOT / "experiment/plans/sonar-2655-score-fusion-test885.md"
VAL_SCORER = ROOT / "tools/analysis/evaluate_sonar_2655_pair_fusion.py"
FIELDS = ("mAP", "AP50", "AP75", "APsmall", "APmedium", "APlarge",
          "AR1", "AR10", "AR100", "ARsmall", "ARmedium", "ARlarge")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def score(gt, rows, category=None):
    with redirect_stdout(StringIO()):
        evaluation = COCOeval(gt, gt.loadRes(deepcopy(rows)), "bbox")
        if category is not None:
            evaluation.params.catIds = [category]
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    return dict(zip(FIELDS, evaluation.stats.tolist(), strict=True))


def identity(coco):
    return {row["id"]: (row["sample"], row["recording"]) for row in coco["images"]}


def rescore(rows, camera_top, pairs):
    result = []
    for detection in rows:
        ref = camera_top.get(pairs.get(detection["image_id"]))
        if ref and ref["category_id"] != detection["category_id"]:
            detection = {**detection, "score": detection["score"] * (1 - .25 * ref["score"])}
        result.append(detection)
    return result


def main():
    plan_sha = digest(PLAN)
    sonar_freeze = read(SONAR / "freeze.json")
    camera_freeze = read(CAMERA / "freeze.json")
    sonar_done = read(SONAR / "a/completion.json")
    camera_done = read(CAMERA / "result/completion.json")
    source_sha = digest(DATA / "freeze.json")
    assert source_sha == sonar_freeze["source_freeze_sha256"] == sonar_done["source_freeze_sha256"]
    assert source_sha == camera_freeze["source_freeze_sha256"]
    assert sonar_done["weight_identity"]["kind"] == "raw" and sonar_done["weight_identity"]["epoch"] == 50
    assert camera_done["raw_sha256"] == camera_freeze["actual_raw_sha256"]
    gt_path = DATA / "sonar_test_coco.json"
    camera_gt_path = DATA / "camera_test_coco.json"
    manifest = read(DATA / "freeze.json")["manifest_sha256"]
    assert digest(gt_path) == sonar_freeze["coco_sha256"] == manifest[gt_path.name]
    assert digest(camera_gt_path) == manifest[camera_gt_path.name]
    sonar_gt, camera_gt = read(gt_path), read(camera_gt_path)
    pairs = identity(sonar_gt)
    assert pairs == identity(camera_gt) and sonar_gt["categories"] == camera_gt["categories"]
    assert [sample for sample, _ in pairs.values()] == (DATA / "test.txt").read_text().splitlines()
    assert digest(DATA / "test.txt") == sonar_freeze["members_sha256"]
    assert len(pairs) == len(sonar_gt["annotations"]) == sonar_done["test_count"]["images"] == 885
    recordings = len({recording for _, recording in pairs.values()})
    assert recordings == sonar_freeze["counts"]["recordings"] == camera_freeze["recordings"] == 13

    sonar_predictions = SONAR / "a/predictions.json"
    camera_predictions = CAMERA / "result/predictions.json"
    baseline_path = SONAR / "a/metrics.json"
    assert digest(sonar_predictions) == sonar_done["predictions_sha256"]
    assert digest(camera_predictions) == camera_done["predictions_sha256"]
    assert digest(baseline_path) == sonar_done["metrics_sha256"]
    original, camera_rows = read(sonar_predictions), read(camera_predictions)
    assert len(original) == sonar_done["test_count"]["predictions"]
    categories = {row["id"]: row["name"] for row in sonar_gt["categories"]}
    for rows in (original, camera_rows):
        assert all(d["image_id"] in pairs and d["category_id"] in categories and
                   0 <= d["score"] <= 1 and all(isfinite(v) for v in d["bbox"]) for d in rows)

    camera_top = {}
    for detection in camera_rows:
        image = detection["image_id"]
        if detection["score"] >= .50 and detection["score"] > camera_top.get(image, {}).get("score", -1):
            camera_top[image] = detection
    ids = list(pairs)
    paired = rescore(original, camera_top, {image: image for image in ids})
    permuted = rescore(original, camera_top, dict(zip(ids, Random(0).sample(ids, len(ids)), strict=True)))
    assert rescore(original, camera_top, {}) == original
    for rows in (paired, permuted):
        for before, after in zip(original, rows, strict=True):
            assert after["score"] <= before["score"] and {**after, "score": before["score"]} == before

    with redirect_stdout(StringIO()):
        gt = COCO(str(gt_path))
    baseline = score(gt, original)
    previous = read(baseline_path)
    assert all(isclose(baseline[k], previous["pooled"][k], abs_tol=1e-12) for k in FIELDS)
    scores = {"original": baseline, "paired": score(gt, paired), "permuted": score(gt, permuted)}
    per_class = {}
    for category, name in categories.items():
        reference = score(gt, original, category)
        assert all(isclose(reference[k], previous["per_class"][name][k], abs_tol=1e-12) for k in FIELDS)
        per_class[name] = {"original": reference["mAP"], "paired": score(gt, paired, category)["mAP"]}
    inputs = (gt_path, camera_gt_path, sonar_predictions, camera_predictions, baseline_path, VAL_SCORER)
    summary = dict(images=len(ids), recordings=recordings, sonar_detections=len(original),
                   camera_detections=len(camera_rows), confident_camera_views=len(camera_top),
                   paired_changed_scores=sum(a["score"] != b["score"] for a, b in zip(original, paired, strict=True)),
                   missing_equals_acoustic=True, baseline_matches_archive=True, pycocotools=version("pycocotools"),
                   source_freeze_sha256=source_sha, protocol_sha256=plan_sha,
                   input_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
                   scores=scores, paired_delta={k: scores["paired"][k] - baseline[k] for k in FIELDS},
                   per_class=per_class)
    for name, value in (("paired-predictions.json", paired), ("permuted-predictions.json", permuted),
                        ("summary.json", summary)):
        (OUTPUT / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    for case, values in scores.items():
        print(case, {k: round(values[k] * 100, 4) for k in ("mAP", "AP50", "AP75", "AR100")})


if __name__ == "__main__":
    main()
