"""Check nineteen prespecified cross-block donor mappings on frozen local fusion candidates."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval"))
import evaluate as ev
import stage3_local as local

local.ev = ev
GROUPS = ("all", "complex_shared_multiclass")
DRAW_IDS = list(range(41001, 41020))


def permute(ids, blocks, seed):
    blocks = np.asarray([blocks[i] for i in ids])
    n = len(ids)
    cost = np.random.default_rng(seed).uniform(0, 1, (n, n)) + n * (blocks[:, None] == blocks[None, :])
    np.fill_diagonal(cost, 2 * n)
    rows, cols = linear_sum_assignment(cost)
    if (not np.array_equal(rows, np.arange(n)) or len(set(cols)) != n or np.any(blocks[rows] == blocks[cols])):
        raise ValueError("Failed cross-block bijection")
    return [ids[j] for j in cols]


def metrics(arm, compare):
    return dict(AP50=arm["AP50"], b=compare["wrong_to_correct"], c=compare["correct_to_wrong"],
                M=compare["common_localized"], net_correction_rate=compare["net_correction_rate"],
                both_correct=compare["both_correct"], both_wrong=compare["both_wrong"],
                baseline_only=compare["baseline_only"], comparison_only=compare["comparison_only"],
                both_missed=compare["both_missed"], gt=arm["gt"], localized=arm["localized"],
                missed=arm["gt"] - arm["localized"], correct=arm["correct"],
                localization_recall=arm["localization_recall"], correct_class_recall=arm["correct_class_recall"],
                unmatched_predictions=arm["unmatched_predictions"], class_false_positives=arm["class_false_positives"])


def worker(root, seed, ordered_maps, prerequisite):
    data, work = root / "data", root / "mechanism"
    run = root / "runs" / f"seed-{seed}"
    export = ev.read(run / "export/export.json")
    raw_path = run / "export/a.npz"
    if ev.digest(raw_path) != export["cache_sha256"]["a"]:
        raise ValueError("Wrong baseline raw array")
    truth = ev.read(data / "sonar-val.json")
    manifest = ev.load_manifest(data / "freeze.json", truth, ev.digest(data / "sonar-val.json"))
    frames, classes, objects = ev.validated_gt(truth, manifest)
    ids = sorted(frames)
    axis = np.asarray(classes)
    sonar = {i["id"]: i for i in truth["images"]}
    camera = {i["id"]: i for i in ev.read(data / "camera-val.json")["images"]}
    stage1 = ev.read(work / "stage1-frames.json")
    geom = ev.read(work / "stage3-geometry.json")
    cam = ev.read(work / "stage3-camera.json")
    if cam["camera_sha256"] != export["frozen_camera_sha256"] or stage1["freeze_sha256"] != cam["freeze_sha256"]:
        raise ValueError("Frontend input identity mismatch")
    weights = stage1["seeds"][str(seed)]
    w = {i: weights[str(i)]["true"]["w"] for i in ids}
    old = export["image_id_to_rgb_donor"]
    if any(old[str(i)] != weights[str(i)]["shuffled"]["camera_image_id"] or
           weights[str(i)]["true"]["camera_image_id"] != i for i in ids):
        raise ValueError("Original donor identity mismatch")
    max_dw = max(abs(w[old[str(i)]] - weights[str(i)]["shuffled"]["w"]) for i in ids)
    if max_dw > 1e-6:
        raise ValueError(f"Donor-dependent gate failed at seed {seed}: {max_dw}")
    old_results = ev.read(work / "stage3-results.json")["seeds"][str(seed)]["groups"]
    control = ev.read(run / "b0/frontend-errors.json")
    if control["raw_sha256"] != export["b0_sha256"] or control["freeze_sha256"] != cam["freeze_sha256"]:
        raise ValueError("Baseline matching identity mismatch")
    baseline = {f["image_id"]: {r["annotation_id"]: r["match"] for r in f["gt"] if r["match"] is not None}
                for f in control["per_frame"]}
    subsets = (ids, [i for i in ids if frames[i]["complex_shared_multiclass"]])
    with np.load(raw_path, allow_pickle=False) as container:
        base = {i: container[str(i)] for i in ids}
    draws = {"true": ids, "original": [old[str(i)] for i in ids]} if prerequisite else ordered_maps
    result = {}
    for draw, mapping in draws.items():
        counts, matches, detections = {}, {}, []
        for i, j in zip(ids, mapping):
            arr = base[i]
            candidates = cam["frames"][str(j)]
            assigned = local.associate(arr, candidates, geom, sonar[i], camera[j])
            mixed = local.fuse(arr, assigned, candidates, w[j])
            counts[i], matches[i] = local.extract(mixed, objects[i], axis, i, arr, detections)
        ap = ev.PooledAP(truth, detections)
        result[draw] = {}
        for group, subset in zip(GROUPS, subsets):
            use = set(subset)
            ap50, _ = ap.score(np.array([i in use for i in ap.ids], dtype=int))
            total = sum((counts[i] for i in subset), Counter())
            arm = dict(ev.arm_rates(total), AP50=ap50)
            scored = metrics(arm, local.compare(baseline, matches, subset, objects))
            result[draw][group] = scored
            if prerequisite:
                tag = "local" if draw == "true" else "local_shuffled"
                prior = old_results[group]
                reference = metrics(prior["arms"][tag], prior["comparisons"]["baseline_to_" + tag])
                if any(abs(scored[k] - reference[k]) > (1e-7 if k == "AP50" else 1e-12) for k in reference):
                    raise ValueError(f"Original Stage 3 metrics differ at {seed}/{group}/{tag}")
    return {"seed": seed, "donor_w_max_abs": max_dw, "draws": result}


def aggregate(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def summarize(true, draws):
    result = {}
    for key in ("AP50", "net_correction_rate"):
        a = np.array([r[key] for r in draws])
        fixed = true[key]
        result[key] = dict(true=fixed, minimum=float(min(a)), median=float(np.median(a)), maximum=float(max(a)),
                           greater=int(sum(a > fixed + 1e-12)), tied=int(sum(abs(a - fixed) <= 1e-12)),
                           lower=int(sum(a < fixed - 1e-12)))
    return result


def run(root, workers):
    work = root / "mechanism"
    stage3 = ev.read(work / "stage3-results.json")
    for name, expected in stage3["inputs"].items():
        if ev.digest(work / name) != expected:
            raise ValueError(f"Stage 3 input changed: {name}")
    labels = ev.read(root / "data/camera-val.json")
    blocks = {r["id"]: r["block"] for r in labels["images"]}
    ids = sorted(blocks)
    maps = {str(s): permute(ids, blocks, s) for s in DRAW_IDS}
    original = permute(ids, blocks, 20261211)
    if len(set(tuple(m) for m in [original, *maps.values()])) != 20:
        raise ValueError("Repeated mapping")
    for s in range(3):
        initial = ev.read(root / f"runs/seed-{s}/export/export.json")["image_id_to_rgb_donor"]
        if [initial[str(i)] for i in ids] != original:
            raise ValueError(f"Unexpected original mapping at seed {s}")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        checks = [job.result() for job in [pool.submit(worker, root, s, {}, True) for s in range(3)]]
        print("All true and original replays passed", [c["donor_w_max_abs"] for c in checks], flush=True)
        experiments = [job.result() for job in [pool.submit(worker, root, s, maps, False) for s in range(3)]]
    groups = {}
    for group in GROUPS:
        seed_summaries = {}
        for s in range(3):
            true = checks[s]["draws"]["true"][group]
            new = [experiments[s]["draws"][d][group] for d in maps]
            seed_summaries[str(s)] = summarize(true, new)
        mean_true = aggregate([c["draws"]["true"][group] for c in checks])
        mean_draws = {d: aggregate([e["draws"][d][group] for e in experiments]) for d in maps}
        groups[group] = dict(seedwise=seed_summaries, equal_seed_mean=summarize(mean_true, mean_draws.values()),
                             mean_true=mean_true, mean_draws=mean_draws)
    ev.write_result(work / "stage4-results.json", dict(
        inputs={name: ev.digest(work / name) for name in ["stage4-protocol.md", "stage4-permutations.py",
                    "stage3-results.json", *stage3["inputs"]]}, recipient_image_ids=ids, donor_order_by_draw=maps,
        original_replay=checks, new_draws=experiments, groups=groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    run(args.root.resolve(), args.workers)
