"""Decompose already saved Val725 candidates and recompute leave-one-recording-out AP50."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path.insert(0, str(STUDY))
import evaluate as parent


ARMS = ("A210", "C210", "A420", "C420")
CONTRASTS = (("C210", "A420"), ("C210", "A210"), ("C420", "A420"))
IOUS = (.50, .75)
STATES = ("no_geometric_match_at_01", "wrong_class_only_at_01", "same_class_below_25", "same_class_hit_at_25")
CLASSES = ("pooled", "1", "2", "3")
RANK_FIELDS = ("any_geometry", "any_correct", "overall_top_geometry", "overall_top_correct",
               "highest_geometric_correct", "correct_outranked_by_wrong_geometric",
               "correct_exists_but_overall_top_off_target")
FIELDS = list(STATES) + [f"{s}_{k}" for s in ("01", "25") for k in RANK_FIELDS]


def classify(predictions, annotation, cutoff):
    label, bbox = annotation["category_id"], annotation["bbox"]
    scored = [(d["score"], d["category_id"] == label, parent.iou(d["bbox"], bbox) >= cutoff)
              for d in sorted(predictions, key=lambda d: -d["score"])]
    result = {}
    for tag, threshold in (("01", .01), ("25", .25)):
        kept = [r for r in scored if r[0] >= threshold]
        spatial = [r for r in kept if r[2]]
        same_class = any(r[1] for r in spatial)
        top_geo = bool(kept and kept[0][2])
        top_correct = bool(kept and kept[0][1] and kept[0][2])
        best_geo_correct = bool(spatial and spatial[0][1])
        values = (bool(spatial), same_class, top_geo, top_correct, best_geo_correct,
                  same_class and not best_geo_correct, same_class and not top_geo)
        result.update({f"{tag}_{k}": int(v) for k, v in zip(RANK_FIELDS, values)})
    if result["25_any_correct"]:
        state = 3
    elif result["01_any_correct"]:
        state = 2
    elif result["01_any_geometry"]:
        state = 1
    else:
        state = 0
    return [int(i == state) for i in range(4)] + [result[k] for k in FIELDS[4:]]


def measures(indices, frame_stats):
    return {k: int(v) for k, v in zip(FIELDS, frame_stats[indices].sum(axis=0))}


def sensitivities(truth, predictions, rec_id, recs):
    values = {}
    for r, name in enumerate(recs):
        reduced = dict(truth, images=[im for im in truth["images"] if rec_id[im["id"]] != r],
                       annotations=[a for a in truth["annotations"] if rec_id[a["image_id"]] != r])
        remaining = [d for d in predictions if rec_id[d["image_id"]] != r]
        _, scores = parent.official(reduced, remaining)
        values[name] = float(scores[1])
    return values


def compare_group(left, right, data, cat_mask, rec_masks, w_recs, full_ap, seed_loo):
    stats = {}
    for j, threshold in enumerate(IOUS):
        stats[threshold] = {}
        for category, mask in cat_mask.items():
            record_counts = np.array([np.count_nonzero(mask & sel) for sel in rec_masks])
            # Store sums by seed, recording, and feature for this class. Difference in the
            # fixed paired bootstrap draw is the difference of the recomputed pooled rates.
            by_rec, transitions = [], []
            for s in range(3):
                l, r = data[left, s][j], data[right, s][j]
                by_rec.append(np.array([(l[mask & sel] - r[mask & sel]).sum(axis=0) for sel in rec_masks]))
                before, after = r[mask, :4].argmax(axis=1), l[mask, :4].argmax(axis=1)
                transitions.append(np.bincount(4*before+after, minlength=16).reshape(4, 4))
            frame_diff = np.array(by_rec)
            denom = record_counts.sum()
            means = frame_diff.sum(axis=1).mean(axis=0)
            sampled = 100 * (w_recs @ frame_diff.mean(axis=0)) / (w_recs @ record_counts)[:, None]
            lo, hi = np.percentile(sampled, [2.5, 97.5], axis=0)
            stats[threshold][category] = dict(
                gt_count=int(denom), transitions_mean_frames_right_rows_left_columns=np.mean(transitions, axis=0).tolist(),
                mean_frames=dict(zip(FIELDS, means.tolist())),
                rate_difference_pp=dict(zip(FIELDS, (100*means/denom).tolist())),
                paired_recording_ci95_pp={k: [float(a), float(b)] for k, a, b in zip(FIELDS, lo, hi)},
                per_seed_frames=[dict(zip(FIELDS, rows.tolist())) for rows in frame_diff.sum(axis=1)])
    names = list(seed_loo[left, 0])
    leave_out = {n: [seed_loo[left, s][n]-seed_loo[right, s][n] for s in range(3)] for n in names}
    return dict(left_minus_right=f"{left}-{right}", diagnostics=stats,
                AP50_full_pp_by_seed=[full_ap[left, s]-full_ap[right, s] for s in range(3)],
                AP50_omitted_pp_by_seed=leave_out,
                AP50_omitted_mean_pp={n: float(np.mean(v)) for n, v in leave_out.items()})


def main():
    truth, anns, recs, rec_id, counts = parent.ground_truth()
    ids = sorted(anns)
    labels = np.array([anns[i]["category_id"] for i in ids])
    rec_masks = [np.array([rec_id[i] == idx for i in ids]) for idx in range(len(recs))]
    cat_masks = {c: np.ones(len(ids), dtype=bool) if c == "pooled" else labels == int(c) for c in CLASSES}
    master = parent.read(STUDY/"val725-results.json")
    endpoint, full_ap, lod, features = {}, {}, {}, {}
    for arm in ARMS:
        for s in range(3):
            name = f"{arm}_seed{s}"
            folder = STUDY/f"seed-{s}/budget-{arm[1:]}/{arm[0].lower()}"
            reference = master["endpoints"][name]
            path = folder/"predictions.json"
            assert parent.digest(path) == reference["predictions_sha256"]
            assert sorted(parent.read(folder/"evaluated-ids.json")) == ids
            predictions = parent.read(path)
            by_image = defaultdict(list)
            for p in predictions:
                by_image[p["image_id"]].append(p)
            mats = [np.array([classify(by_image[i], anns[i], t) for i in ids]) for t in IOUS]
            for m in mats:
                assert np.all(m[:, :4].sum(axis=1) == 1)
            _, official = parent.official(truth, predictions)
            r50 = mats[0][:, 3].mean()*100
            assert abs(official[1]-reference["AP50"]) < 1e-9 and abs(r50-reference["R50"]) < 1e-9
            assert all(abs(mats[0][cat_masks[str(c)], 3].mean()*100-reference[f"R50_{c}"]) < 1e-9
                       for c in (1, 2, 3))
            features[arm, s] = mats
            lod[arm, s] = sensitivities(truth, predictions, rec_id, recs)
            full_ap[arm, s] = float(official[1])
            endpoint[name] = dict(predictions_sha256=reference["predictions_sha256"], AP50=float(official[1]), R50=r50,
                AP50_omitted=lod[arm, s],
                by_IoU={t: {"by_class": {c: measures(mask, m) for c, mask in cat_masks.items()},
                             "by_recording": {r: measures(mask, m) for r, mask in zip(recs, rec_masks)}}
                        for t, m in zip(IOUS, mats)})
    draws = parent.make_draws(counts)
    contrasts = {f"{l}-{r}": compare_group(l, r, features, cat_masks, rec_masks, draws, full_ap, lod)
                 for l, r in CONTRASTS}
    parent.as_json(HERE/"results.json", dict(
        source=parent.digest(STUDY/"val725-results.json"), code=parent.digest(Path(__file__)), gt_sha256=parent.GT_HASH,
        seed_order=[0, 1, 2], IoU=IOUS, states=STATES, recording_order=recs,
        gt_counts_per_recording_and_class=counts.tolist(),
        scope="Archived post-NMS detections at score >= .01; lower scores and suppressed proposals unavailable",
        bootstrap=dict(replicates=parent.N_DRAWS, rng_seed=parent.RNG_SEED, stratification="recording within class"),
        endpoints=endpoint, contrasts=contrasts))
    print("All 12 full Val725 AP50, pooled R50 and per-class R50 estimates reproduced; 108 leave-one-recording-out evaluations.")


if __name__ == "__main__":
    main()
