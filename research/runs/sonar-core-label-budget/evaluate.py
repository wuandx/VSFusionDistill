"""Score the frozen single-object Val725 endpoints and paired recording bootstrap."""

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GT_PATH = ROOT / "experiment/archive/cmold-single-loss/factorial/val725-coco.json"
GT_HASH = "9c9e0dad6d1dc3ed1a776cee98e46560d98f223d5ba1f5f4a33f1ab7e694b1b7"
CLASSES = (1, 2, 3)
SCORE, IOU = .25, .50
BUDGETS, SEEDS, ARMS = (210, 420), (0, 1, 2), ("supervised", "A", "C")
N_DRAWS, RNG_SEED = 2000, 20261210
AP_NAMES = ["mAP", "AP50", "AP75", "AP50_1", "AP50_2", "AP50_3"]
MEASURES = AP_NAMES + ["R50", "R50_1", "R50_2", "R50_3"]


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def as_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def ground_truth():
    require(digest(GT_PATH) == GT_HASH, "Val725 annotation fingerprint changed")
    gt = read(GT_PATH)
    images = {im["id"]: im for im in gt["images"]}
    anns = {ann["image_id"]: ann for ann in gt["annotations"]}
    require(len(images) == len(gt["annotations"]) == len(anns) == 725 and images.keys() == anns.keys(),
            "Val725 must have exactly one annotated object per frame")
    require(all(not a.get("iscrowd") and not a.get("ignore") for a in anns.values()), "ignored GT")
    recs = sorted({im["recording"] for im in images.values()})
    rec_id = {i: recs.index(im["recording"]) for i, im in images.items()}
    gt_counts = np.zeros((len(recs), 3), dtype=np.int64)
    for i, ann in anns.items():
        gt_counts[rec_id[i], CLASSES.index(ann["category_id"])] += 1
    require(len(recs) == 9 and np.all(np.count_nonzero(gt_counts, axis=1) == 1)
            and list(gt_counts.sum(axis=0)) == [242, 161, 322], "incorrect validation strata")
    return gt, anns, recs, rec_id, gt_counts


def official(dataset, predictions):
    """Use COCO's per-image matches and independent standard accumulation."""
    with redirect_stdout(StringIO()):
        gt = COCO()
        gt.dataset = dataset
        gt.createIndex()
        if predictions:
            dt = gt.loadRes([dict(p) for p in predictions])
        else:
            dt = COCO()
            dt.dataset = dict(dataset, annotations=[])
            dt.createIndex()
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    class_ap = []
    for i in range(3):
        prec = ev.eval["precision"][0, :, i, 0, -1]
        class_ap.append(prec[prec >= 0].mean() if np.any(prec >= 0) else np.nan)
    return ev, 100 * np.r_[ev.stats[:3], class_ap]


def iou(box, gt):
    x, y, w, h = box
    gx, gy, gw, gh = gt
    overlap = max(0., min(x + w, gx + gw) - max(x, gx)) * max(0., min(y + h, gy + gh) - max(y, gy))
    return overlap / (w * h + gw * gh - overlap)


def count_detections(anns, rec_id, predictions):
    """Rows = GT class, columns = highest-scoring IoU match, then missed."""
    by_image = defaultdict(list)
    for d in predictions:
        c = d["category_id"]
        require(d["image_id"] in anns and c in CLASSES, "unknown prediction identity")
        require(np.isfinite([*d["bbox"], d["score"]]).all() and all(x > 0 for x in d["bbox"][2:])
                and .01 - 1e-8 <= d["score"] <= 1, "invalid postprocessed prediction")
        by_image[d["image_id"]].append(d)
    nrec = len(set(rec_id.values()))
    matrix = np.zeros((nrec, 3, 4), dtype=np.int64)
    tp = np.zeros((nrec, 3), dtype=np.int64)
    n_pred = np.zeros((nrec, 3), dtype=np.int64)
    for i, ann in anns.items():
        r, c = rec_id[i], CLASSES.index(ann["category_id"])
        require(len(by_image[i]) <= 100, "prediction file exceeds maxDets=100 per image")
        matches = []
        for d in by_image[i]:
            if d["score"] >= SCORE:
                n_pred[r, CLASSES.index(d["category_id"])] += 1
                if iou(d["bbox"], ann["bbox"]) >= IOU:
                    matches.append(d)
        winner = CLASSES.index(max(matches, key=lambda d: d["score"])["category_id"]) if matches else 3
        matrix[r, c, winner] += 1
        tp[r, c] += any(d["category_id"] == ann["category_id"] for d in matches)
    return matrix, tp, n_pred


def detection_details(weights, counts):
    matrix, tp, n_pred = [np.tensordot(weights, a, axes=(0, 0)) for a in counts]
    gt = matrix.sum(axis=1)
    per_class = np.divide(tp * 100., gt, out=np.full(3, np.nan), where=gt > 0)
    unmatched = int(n_pred.sum() - matrix[:, :3].sum())
    details = dict(gt=gt.tolist(), confusion=matrix.tolist(), same_class_hits=tp.tolist(),
                   unmatched_detections=unmatched, class_aware_FP=(n_pred-tp).tolist())
    return np.r_[100 * tp.sum() / gt.sum(), per_class], details


def count_bootstrap(weights, counts):
    matrix, tp, n_pred = [np.tensordot(weights, a, axes=(1, 0)) for a in counts]
    return dict(confusion=matrix, same_class_hits=tp, class_aware_FP=n_pred-tp,
                unmatched_detections=n_pred.sum(axis=1)-matrix[:, :, :3].sum(axis=(1, 2)))


def describe_counts(point, samples):
    return {k: dict(point=np.asarray(point[k]).tolist(),
                    percentile_2p5=np.percentile(v, 2.5, axis=0).tolist(),
                    percentile_97p5=np.percentile(v, 97.5, axis=0).tolist())
            for k, v in samples.items()}


def sorted_matches(ev, rec_id, max_copies):
    """Expand only keys once. COCO breaks score ties by image ID and per-image detection order.

    Bootstrap clone IDs are sorted by original image ID then copy index. Retaining
    this tie order even when the same image has multiple equal scores matches
    explicitly cloning annotations and running COCOeval on that sample.
    """
    groups = []
    for c in CLASSES:
        score, img, rank, rec, matched = [], [], [], [], []
        for cell in ev.evalImgs:
            if cell is None or cell["category_id"] != c or cell["aRng"] != ev.params.areaRng[0]:
                continue
            n = len(cell["dtScores"])
            if n:
                require(not np.any(cell["dtIgnore"]), "unexpected ignored detection, all-area Val725")
                score.extend(cell["dtScores"])
                img.extend([cell["image_id"]] * n)
                rank.extend(range(n))
                rec.extend([rec_id[cell["image_id"]]] * n)
                matched.extend((cell["dtMatches"] > 0).T)
        n = len(score)
        copy_ids = np.tile(np.arange(max_copies), n)
        order = np.lexsort((np.repeat(rank, max_copies), copy_ids,
                            np.repeat(img, max_copies), -np.repeat(np.asarray(score), max_copies)))
        groups.append((np.repeat(np.asarray(rec, dtype=int), max_copies)[order], copy_ids[order],
                       np.repeat(np.asarray(matched, dtype=bool).reshape(n, 10), max_copies, axis=0)[order]))
    return groups


def rank_ap(matches, n_gt):
    if n_gt == 0:
        return np.full(10, np.nan)
    if not len(matches):
        return np.zeros(10)
    cumulative = np.cumsum(matches, axis=0)
    precision = cumulative / np.arange(1., len(matches)+1.)[:, None]
    envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    envelope = np.vstack((envelope, np.zeros(10)))
    recall = cumulative / n_gt
    grid = np.linspace(0., 1., 101)
    return np.array([envelope[np.searchsorted(recall[:, j], grid, side="left"), j].mean() for j in range(10)])


def weighted_point(groups, gt_counts, counts, weights):
    totals = weights @ gt_counts
    classes = np.array([rank_ap(matches[copies < weights[rec]], n)
                        for (rec, copies, matches), n in zip(groups, totals)])
    mean_ap = np.nanmean(classes, axis=0)
    recall, details = detection_details(weights, counts)
    values = np.r_[100 * np.r_[mean_ap.mean(), mean_ap[0], mean_ap[5], classes[:, 0]], recall]
    return values, details


def metric_dict(values):
    return {k: (float(v) if np.isfinite(v) else None) for k, v in zip(MEASURES, values)}


def make_draws(gt_counts):
    rng = np.random.default_rng(RNG_SEED)
    samples = np.zeros((N_DRAWS, len(gt_counts)), dtype=int)
    for category in range(3):
        ids = np.flatnonzero(gt_counts[:, category])
        chosen = rng.choice(ids, (N_DRAWS, len(ids)), replace=True)
        for rec in ids:
            samples[:, rec] = (chosen == rec).sum(axis=1)
    return samples


def prepare_endpoint(dataset, anns, recs, rec_id, gt_counts, predictions):
    ev, reference = official(dataset, predictions)
    counts = count_detections(anns, rec_id, predictions)
    groups = sorted_matches(ev, rec_id, max(np.count_nonzero(gt_counts, axis=0)))
    weights = np.ones(len(recs), dtype=int)
    point, details = weighted_point(groups, gt_counts, counts, weights)
    np.testing.assert_allclose(point[:len(AP_NAMES)], reference, rtol=0, atol=1e-9)
    rec_report = {}
    for idx, rec in enumerate(recs):
        weights = np.zeros(len(recs), dtype=int)
        weights[idx] = 1
        values, rec_details = weighted_point(groups, gt_counts, counts, weights)
        rec_report[rec] = dict(metric_dict(values), **rec_details)
    return point, dict(metric_dict(point), **details, recordings=rec_report), groups, counts


def clone_draw(gt, pred, rec_id, weights):
    images, annotations, detections = [], [], []
    anns = {a["image_id"]: a for a in gt["annotations"]}
    by_img = defaultdict(list)
    for d in pred:
        by_img[d["image_id"]].append(d)
    for im in sorted(gt["images"], key=lambda x: x["id"]):
        i = im["id"]
        for _ in range(weights[rec_id[i]]):
            new_id = len(images) + 1
            images.append(dict(im, id=new_id))
            annotations.append(dict(anns[i], id=new_id, image_id=new_id))
            detections.extend(dict(d, image_id=new_id) for d in by_img[i])
    return dict(gt, images=images, annotations=annotations), detections


def self_test():
    gt, anns, recs, rec_id, gt_counts = ground_truth()
    archive = ROOT / "experiment/archive/sonar-human-pseudo-kd/core420"
    preds = read(archive / "evidence/core420/predictions.json")
    p, _, groups, counts = prepare_endpoint(gt, anns, recs, rec_id, gt_counts, preds)
    result = read(archive / "results.json")["core420"]
    np.testing.assert_allclose(p[:3], [100 * result[k] for k in AP_NAMES[:3]], atol=1e-9, rtol=0)
    draws = make_draws(gt_counts)
    for weights in [draws[0], draws[173], draws[-1]]:
        ref_gt, ref_pred = clone_draw(gt, preds, rec_id, weights)
        _, reference = official(ref_gt, ref_pred)
        fast, _ = weighted_point(groups, gt_counts, counts, weights)
        np.testing.assert_allclose(fast[:len(AP_NAMES)], reference, rtol=0, atol=1e-9)
    print("Val725 Core420 and three independently cloned recording draws agree with COCOeval.", flush=True)


def default_runs():
    rows = []
    for seed in SEEDS:
        for budget in BUDGETS:
            case = Path(f"seed-{seed}/budget-{budget}")
            for arm in ARMS:
                folder = Path("shared") / case / "stage1" if arm == "supervised" else case / arm.lower()
                rows.append(dict(seed=seed, budget=budget, arm=arm, folder=str(folder)))
    return rows


def input_index(manifest):
    base = manifest.parent if manifest else HERE
    rows = read(manifest)["runs"] if manifest else default_runs()
    inputs = {}
    for row in rows:
        key = row["budget"], row["arm"], row["seed"]
        require(key not in inputs, f"duplicate endpoint {key}")
        folder = base / row["folder"]
        require("test" not in str(folder).lower(), f"invalid endpoint path {folder}")
        inputs[key] = folder
    expected = {(b, a, s) for b in BUDGETS for a in ARMS for s in SEEDS}
    require(set(inputs) == expected, "expected twelve 1100-step endpoints and six paired 550-step baselines")
    return inputs


def validate_inputs(folders, ids):
    metadata = {}
    for (budget, arm, seed), folder in folders.items():
        info = read(folder / "complete.json")
        require((info["budget"], info["seed"], info["updates"]) == (budget, seed, 550), f"stage metadata {folder}")
        require(info["gt_sha256"] == GT_HASH and info["predictions_sha256"] == digest(folder / "predictions.json"),
                f"GT or prediction fingerprint {folder}")
        require(sorted(read(folder / "evaluated-ids.json")) == ids, f"validation membership {folder}")
        if info.get("evaluated_ids_sha256"):
            require(digest(folder / "evaluated-ids.json") == info["evaluated_ids_sha256"], f"IDs SHA {folder}")
        require(info.get("weight_sha256") and info.get("initial_sha256"), f"missing weight provenance {folder}")
        if arm != "supervised":
            require(info["total_updates"] == 1100 and info["arm"].upper() == arm, f"wrong final endpoint {folder}")
        else:
            require(info.get("train_order_sha256") and info["train_order_sha256"] == digest(folder/"order.json"),
                    f"supervised sampler receipt {folder}")
        metadata[budget, arm, seed] = info
    for b in BUDGETS:
        for s in SEEDS:
            a, c = (metadata[b, arm, s] for arm in ("A", "C"))
            for field in ("initial_sha256", "schedule_sha256", "visits_sha256", "mask_sha256", "pseudo_sha256"):
                require(a.get(field) and a[field] == c.get(field), f"paired audit failed {b}, {s}, {field}")
            require(a["initial_sha256"] == metadata[b, "supervised", s]["weight_sha256"],
                    f"550-step parent SHA mismatch {b}, {s}")
            norms = c["first_batch"]["kd_gradient_norm"]
            require(c.get("kd_positive_gradient") is True and all(
                np.isfinite(norms[k]) and norms[k] > 0 for k in ("obj", "cls")), f"KD gradient unverified {b}, {s}")
    for s in SEEDS:
        require(metadata[210, "supervised", s]["initial_sha256"] == metadata[420, "supervised", s]["initial_sha256"],
                f"cross-budget initial weight mismatch, seed {s}")
    starts = {s: metadata[210, "supervised", s]["initial_sha256"] for s in SEEDS}
    order = {b: {s: metadata[b, "supervised", s]["train_order_sha256"] for s in SEEDS} for b in BUDGETS}
    distinct_order = {b: len(set(hashes.values())) for b, hashes in order.items()}
    require(all(n == len(SEEDS) for n in distinct_order.values()), "three independent sampler orders required")
    unique_starts = len(set(starts.values()))
    seed_audit = dict(same_initial_across_budgets_within_seed=True, initial_state_sha256_by_seed=starts,
                      unique_initial_states=unique_starts, order_sha256_by_budget_and_seed=order,
                      unique_sampler_orders_per_budget=distinct_order,
                      seed_variation="initial weights and sampler order" if unique_starts == len(SEEDS) else
                                     "sampler order only" if unique_starts == 1 else "sampler order and some initial weights")
    return metadata, seed_audit


def describe(point, bootstrap):
    interval = np.percentile(bootstrap, [2.5, 97.5], axis=0)
    return {k: dict(point=float(v), ci95=[float(lo), float(hi)])
            for k, v, lo, hi in zip(MEASURES, point, interval[0], interval[1])}


def budget_estimate(values, draws):
    low, high = values
    passed = [n for n, score in zip(BUDGETS, values) if score >= 90]
    crossing = low < 90 <= high and high > low
    interpolated = 210 + 210 * (90-low)/(high-low) if crossing else None
    draw_status = np.where(draws[0] >= 90, 210, np.where(draws[1] >= 90, 420, 0))
    if low >= 90:
        boundary = "at_or_below_lowest_tested"
    elif high >= 90:
        boundary = "between_210_and_420_if_monotone"
    else:
        boundary = "target_not_observed_at_either_budget"
    return dict(AP50_at_210_420=[float(low), float(high)], minimum_passing_tested_budget=min(passed) if passed else None,
                boundary=boundary, increasing_on_grid=bool(high > low),
                linear_interpolation_frames=interpolated,
                bootstrap_grid_frequency={str(n) if n else "neither": float(np.mean(draw_status == n))
                                          for n in (210, 420, 0)})


def conclusions(group_summaries, contrasts, estimates):
    get = lambda b, a: group_summaries[f"{a}{b}"]["AP50"]
    cross = contrasts["C210_minus_A420"]
    conditions = {
        "A210_upper95_below_90": get(210, "A")["ci95"][1] < 90,
        "C210_lower95_at_least_90": get(210, "C")["ci95"][0] >= 90,
        "A420_lower95_at_least_90": get(420, "A")["ci95"][0] >= 90,
        "C210_minus_A420_AP50_lower95_at_least_minus1": cross["AP50"]["ci95"][0] >= -1,
        "A210_supervised_mean_below_target": get(210, "supervised")["point"] < 90,
        "A420_mean_within_one_point_of_supervised": get(420, "A")["point"] >= get(420, "supervised")["point"] - 1,
    }
    for c in CLASSES:
        conditions[f"C210_minus_A420_R50_class{c}_lower95_at_least_minus2"] = cross[f"R50_{c}"]["ci95"][0] >= -2
    if all(conditions.values()):
        verdict = "supported_420_to_210_on_tested_grid"
    elif not conditions["A210_supervised_mean_below_target"] or not conditions["A420_mean_within_one_point_of_supervised"]:
        verdict = "strong_sonar_baseline_blocks_saving_claim"
    elif estimates["A"]["minimum_passing_tested_budget"] is not None and (
            estimates["A"]["minimum_passing_tested_budget"] == estimates["C"]["minimum_passing_tested_budget"]):
        verdict = "same_minimum_passing_tested_budget"
    else:
        verdict = "saving_not_established"
    minima = [estimates[a]["minimum_passing_tested_budget"] for a in ("A", "C")]
    delta = minima[0]-minima[1] if all(n is not None for n in minima) else None
    return dict(verdict=verdict, gates=conditions, observed_grid_difference_frames=delta,
                observed_grid_difference_fraction=delta/minima[0] if delta is not None else None,
                supported_saving_frames=210 if all(conditions.values()) else None,
                supported_saving_fraction=.5 if all(conditions.values()) else None)


def evaluate(manifest, out):
    gt, anns, recs, rec_id, gtc = ground_truth()
    folders = input_index(manifest)
    metadata, seed_audit = validate_inputs(folders, sorted(anns))
    draws = make_draws(gtc)
    unique, inverse = np.unique(draws, axis=0, return_inverse=True)
    run_reports, values, samples, count_samples = {}, {}, {}, {}
    for key, folder in sorted(folders.items()):
        b, a, s = key
        pred = read(folder / "predictions.json")
        p, report, groups, counts = prepare_endpoint(gt, anns, recs, rec_id, gtc, pred)
        samples[key] = np.array([weighted_point(groups, gtc, counts, w)[0] for w in unique])[inverse]
        count_samples[key] = count_bootstrap(draws, counts)
        values[key] = p
        md = metadata[key]
        report.update(initial_sha256=md["initial_sha256"], weight_sha256=md["weight_sha256"],
                      predictions_sha256=md["predictions_sha256"], complete_sha256=digest(folder/"complete.json"),
                      intervals=describe(p, samples[key]), count_intervals=describe_counts(report, count_samples[key]))
        run_reports[f"{a}{b}_seed{s}"] = report
        print(f"{a}{b} seed{s} AP50={p[1]:.4f} R50={p[6]:.4f}", flush=True)
    endpoints, bootstrap, summaries, mean_counts = {}, {}, {}, {}
    for b in BUDGETS:
        for a in ARMS:
            endpoints[b, a] = np.mean([values[b, a, s] for s in SEEDS], axis=0)
            bootstrap[b, a] = np.mean([samples[b, a, s] for s in SEEDS], axis=0)
            summaries[f"{a}{b}"] = describe(endpoints[b, a], bootstrap[b, a])
            keys = count_samples[b, a, SEEDS[0]].keys()
            observed = {k: np.mean([run_reports[f"{a}{b}_seed{s}"][k] for s in SEEDS], axis=0) for k in keys}
            sampled = {k: np.mean([count_samples[b, a, s][k] for s in SEEDS], axis=0) for k in keys}
            mean_counts[f"{a}{b}"] = describe_counts(observed, sampled)
    contrasts, seed_contrasts = {}, {}
    for left, right in [((210, "C"), (420, "A")), ((210, "C"), (210, "A")), ((420, "C"), (420, "A")),
                        ((420, "A"), (420, "supervised")), ((210, "A"), (210, "supervised"))]:
        name = f"{left[1]}{left[0]}_minus_{right[1]}{right[0]}"
        contrasts[name] = describe(endpoints[left]-endpoints[right], bootstrap[left]-bootstrap[right])
        seed_contrasts[name] = {s: metric_dict(values[(*left, s)]-values[(*right, s)]) for s in SEEDS}
    estimates = {a: budget_estimate([endpoints[b, a][1] for b in BUDGETS],
                                    [bootstrap[b, a][:, 1] for b in BUDGETS]) for a in ("A", "C")}
    return_data = dict(gt_sha256=GT_HASH, evaluator_sha256=digest(Path(__file__)), population="frozen Val725 only",
                       protocol_sha256=digest(ROOT / "experiment/plans/sonar-core-label-budget-kd.md"),
                       units="AP and R in percent; differences in percentage points; counts in objects",
                       classes={str(c["id"]): c["name"] for c in gt["categories"]}, score_for_counts=SCORE,
                       confusion_columns=[1, 2, 3, "miss"], confusion_rows=[1, 2, 3],
                       unmatched_definition="all score>=0.25 detections other than the single geometry-matched "
                                            "winner per frame; class_aware_FP counts predictions minus same-class hits",
                       bootstrap=dict(replicates=N_DRAWS, rng_seed=RNG_SEED, distinct_weight_vectors=len(unique),
                                      recording_order=recs, recording_GT_counts=gtc.tolist(),
                                      draws_sha256=sha256(draws.astype("<i4").tobytes()).hexdigest(),
                                      statistic="paired percentile interval across recording draws, conditional on "
                                                "the three fixed training seeds and nested training membership"),
                       seed_audit=seed_audit, endpoints=run_reports, means=summaries, mean_counts=mean_counts,
                       contrasts=contrasts, seed_contrasts=seed_contrasts,
                       threshold_90=estimates, conclusion=conclusions(summaries, contrasts, estimates))
    as_json(out, return_data)
    print(return_data["conclusion"]["verdict"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="optional JSON with rows (seed, budget, arm, folder)")
    parser.add_argument("--out", type=Path, default=HERE/"val725-results.json")
    parser.add_argument("--self-test", action="store_true", help="validate saved Core420 predictions and three cloned draws")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        evaluate(args.manifest, args.out)
