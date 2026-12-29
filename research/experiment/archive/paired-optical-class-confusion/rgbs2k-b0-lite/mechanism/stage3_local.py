"""Replay local camera evidence and same-coverage global evidence on frozen RGBS2K candidates."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

from stage3_geometry import centers, design, read


def associate(base, camera, geometry, son_meta, cam_meta):
    nearest = np.full(len(base), -1, dtype=int)
    if not camera:
        return nearest
    projected = design(centers(base[:, :4], son_meta)) @ np.array(geometry["matrix"])
    points = centers([row["bbox"] for row in camera], cam_meta)
    dist = np.linalg.norm(projected[:, None] - points[None], axis=2)
    choice = np.argmin(dist, axis=1)
    valid = dist[np.arange(len(base)), choice] <= geometry["radius"]
    nearest[valid] = choice[valid]
    return nearest


def fuse(base, selected, camera, w):
    result = base.copy()
    has = selected >= 0
    if not has.any() or w == 0:
        return result
    prob = np.array([d["class_scores"] for d in camera], dtype=float)
    bounded = np.clip(prob, np.finfo(np.float64).tiny, 1 - np.finfo(np.float64).eps)
    evidence = softmax(np.log(bounded) - np.log1p(-bounded), axis=1)[selected[has]]
    delta = w * (2 * evidence - 1)
    p = base[has, 5:].astype(float)
    result[has, 5:] = p / (p + (1-p) * np.exp(-delta))
    return result


def extract(rows, gt_rows, axis, iid, reference, detections):
    keys = np.arange(len(rows))
    for _, cid, conf, box in ev.reduce_raw(keys, rows, axis, diagnostic=False):
        detections.append(dict(image_id=iid, category_id=cid, score=conf, bbox=box))
    boxes = ev.reduce_raw(keys, rows, axis, diagnostic=True)
    matched = ev.match(gt_rows, boxes)
    counts = ev.frame_counts(gt_rows, matched, len(boxes))
    if (np.min(rows[:, 4:]) < 0 or np.max(rows[:, 4:]) > 1
            or not np.isfinite(rows).all() or not np.array_equal(reference[:, :5], rows[:, :5])):
        raise ValueError("Invalid probabilities or modified geometry/objectness")
    return counts, matched


def compare(a, b, ids, gt):
    counts = Counter({key: 0 for key in ev.QUADRANTS})
    for iid in ids:
        for row in gt[iid]:
            aid, cid = row["id"], row["category_id"]
            counts[ev.transition(a[iid].get(aid), b[iid].get(aid), cid)] += 1
    m = sum(counts[key] for key in ev.QUADRANTS[:4])
    return dict(counts, common_localized=m, net_correction_rate=ev.ratio(counts["wrong_to_correct"] -
                                                                            counts["correct_to_wrong"], m))


def score_seed(seed, root, control, geometr, cam_rows, frame_weights, truth, categories, objects, frames, cam_meta):
    folder = root / "runs" / f"seed-{seed}" / "export"
    exported = read(folder / "export.json")
    weights = frame_weights["seeds"][str(seed)]
    assert exported["frozen_camera_sha256"] == cam_rows["camera_sha256"]
    son_meta = {im["id"]: im for im in truth["images"]}
    camera = cam_rows["frames"]
    groups = {"all": sorted(frames), "complex_shared_multiclass": [
        i for i in sorted(frames) if frames[i]["complex_shared_multiclass"]]}
    axis = np.array(categories)
    results, counts, matches, detections = {}, defaultdict(dict), defaultdict(dict), defaultdict(list)
    coverage = defaultdict(Counter)
    wrong_cases = []
    with ExitStack() as stack:
        src = {name: stack.enter_context(np.load(folder / (tag + ".npz"), allow_pickle=False))
               for name, tag in (("baseline", "a"), ("global", "b"), ("global_shuffled", "b-shuf"))}
        for iid in sorted(frames):
            key = str(iid)
            raw = {name: archive[key] for name, archive in src.items()}
            b0 = raw["baseline"]
            associates = {}
            for condition, prefix, global_arm in (("true", "", "global"), ("shuffled", "_shuffled", "global_shuffled")):
                stat = weights[key][condition]
                donor = iid if condition == "true" else exported["image_id_to_rgb_donor"][key]
                assert int(stat["camera_image_id"]) == donor
                cams = camera[str(donor)]
                selected = associate(b0, cams, geometr, son_meta[iid], cam_meta[donor])
                linked = selected >= 0
                associates[condition] = (cams, selected)
                local = fuse(b0, selected, cams, float(stat["w"]))
                masked = b0.copy()
                masked[linked] = raw[global_arm][linked]
                assert np.array_equal(local[~linked], b0[~linked])
                raw["local" + prefix] = local
                raw["masked_global" + prefix] = masked
            for name, rows in raw.items():
                counts[name][iid], matches[name][iid] = extract(rows, objects[iid], axis, iid, b0, detections[name])
            for tag, (cams, nearest) in associates.items():
                linked_camera = []
                for a in objects[iid]:
                    hit = matches["baseline"][iid].get(a["id"])
                    if hit is None:
                        continue
                    anchor = hit["candidate_id"]
                    index = nearest[anchor]
                    cid = a["category_id"]
                    is_wrong = hit["category_id"] != cid
                    out = coverage[tag]
                    out["localized"] += 1
                    if index >= 0:
                        linked_camera.append(int(index))
                        out["covered"] += 1
                        top = int(axis[np.argmax(cams[index]["class_scores"])])
                        out["selected_camera_top1_equals_sonar_truth"] += int(top == cid)
                    else:
                        top = None
                    if is_wrong:
                        wrong_cases.append(dict(condition=tag, image_id=iid, annotation_id=a["id"],
                                                sample=son_meta[iid]["sample"], baseline=hit["category_id"], truth=cid,
                                                selected_camera_top1=top, local_match=matches["local" +
                                                ("_shuffled" if tag == "shuffled" else "")][iid].get(a["id"])))
                    out["baseline_errors"] += int(is_wrong)
                    out["errors_with_correct_camera_top1"] += int(is_wrong and top == cid)
                out = coverage[tag]
                out["extra_links_to_reused_camera_candidate"] += len(linked_camera) - len(set(linked_camera))
    metrics = {name: ev.PooledAP(truth, dets) for name, dets in detections.items()}
    for group, ids in groups.items():
        included = set(ids)
        results[group] = {"arms": {}, "comparisons": {}}
        for name, ap in metrics.items():
            value, class_ap = ap.score(np.array([i in included for i in ap.ids], dtype=int))
            sums = sum((counts[name][i] for i in ids), Counter())
            sums = {k: sums[k] for k in next(iter(counts[name].values()))}
            arm = dict(ev.arm_rates(sums), AP50=value, AP50_by_category_id=class_ap)
            results[group]["arms"][name] = arm
            canonical = {"global": "fusion", "global_shuffled": "shuffled", "baseline": "baseline"}.get(name)
            if canonical:
                expected = control["groups"][group]["seedwise"][str(seed)]["arms"][canonical]
                if (abs(expected["AP50"] - value) > 1e-10 or
                    any(expected[k] != arm[k] for k in ("localized", "correct", "unmatched_predictions"))):
                    raise ValueError(f"Frozen arm did not reproduce: {seed}/{group}/{name}")
        pairs = [("baseline", n) for n in ("global", "masked_global", "local", "local_shuffled")] + [
            ("local_shuffled", "local"), ("masked_global", "local"), ("global", "local"),
            ("masked_global_shuffled", "local_shuffled")]
        for first, second in pairs:
            results[group]["comparisons"][f"{first}_to_{second}"] = compare(matches[first], matches[second], ids, objects)
    return dict(groups=results, matched_baseline_coverage=dict(coverage), wrong_cases=wrong_cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / "eval"))
    import evaluate as ev
    data, work = root / "data", root / "mechanism"
    geom, camera, weights = (read(work / s) for s in ("stage3-geometry.json", "stage3-camera.json", "stage1-frames.json"))
    control = read(root / "runs/scores-three-seeds.json")
    assert ev.digest(data / "freeze.json") == control["manifest_sha256"]
    truth = read(data / "sonar-val.json")
    manifest = ev.load_manifest(data / "freeze.json", truth, ev.digest(data / "sonar-val.json"))
    frames, categories, objects = ev.validated_gt(truth, manifest)
    cam_meta = {r["id"]: r for r in read(data / "camera-val.json")["images"]}
    assert set(map(int, camera["frames"])) == set(frames)
    for view in ("camera", "sonar"):
        assert geom["training_label_sha256"][view] == ev.digest(data / f"{view}-train.json")
    runs = {}
    for seed in range(3):
        runs[seed] = score_seed(seed, root, control, geom, camera, weights, truth, categories, objects, frames, cam_meta)
        print(f"Scored seed {seed}", flush=True)
    ev.write_result(work / "stage3-results.json", dict(seeds=runs, inputs={s: ev.digest(work / s) for s in
                    ("stage3-geometry.json", "stage3-camera.json", "stage1-frames.json", "stage3_local.py")}))
