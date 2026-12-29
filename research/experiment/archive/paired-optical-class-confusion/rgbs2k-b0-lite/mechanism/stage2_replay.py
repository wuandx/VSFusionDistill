"""Replay frame-global classification logit shifts on frozen RGBS2K development caches."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.special import logit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "eval"))
import evaluate as ev


SOURCES = {"baseline": "a", "true": "b", "shuffle": "b-shuf"}
BRANCHES = (*SOURCES, "true_mean", "true_residual", "shuffle_residual",
            "true_mean_shuffle_residual", "reconstruct_true", "reconstruct_shuffle")
COMPARISONS = [(name, "baseline", name) for name in BRANCHES if name != "baseline"] + [
    ("swap_to_true", "true_mean_shuffle_residual", "true"),
    ("shuffle_to_true_residual", "shuffle_residual", "true_residual"),
    ("shuffle_to_true", "shuffle", "true"),
]


def offsets(p, q):
    valid = (p >= 1e-7) & (p <= 1-1e-4) & (q >= 1e-7) & (q <= 1-1e-4)
    fewest = int(np.min(valid.sum(axis=0)))
    if fewest < 32:
        raise ValueError(f"Too few interior cells for median: {fewest}")
    if np.array_equal(p, q):
        return np.zeros(p.shape[1]), fewest, 0.
    delta = np.empty(p.shape[1])
    p99 = 0.
    for j in range(p.shape[1]):
        mask = valid[:, j]
        d = logit(q[mask, j].astype(np.float64)) - logit(p[mask, j].astype(np.float64))
        delta[j] = np.median(d)
        p99 = max(p99, float(np.quantile(abs(d - delta[j]), .99)))
    return delta, fewest, p99


def replay(array, delta):
    if not np.any(delta):
        return array
    ans = array.copy()
    p = array[:, 5:].astype(np.float64)
    numerator = p * np.exp(delta)
    ans[:, 5:] = numerator / (1.0 - p + numerator)
    return ans


def compare(left, right, objects):
    return Counter(ev.transition(left.get(o["id"]), right.get(o["id"]), o["category_id"])
                   for o in objects)


def group_summary(ids, order, aps, counts, transitions):
    weights = np.asarray([int(fid in ids) for fid in order])
    arms = {}
    for name, ap in aps.items():
        score, classes = ap.score(weights)
        tally = ev.total(counts[name], ids, next(iter(counts[name].values())).keys())
        arms[name] = dict(ev.arm_rates(tally), AP50=score, AP50_by_category_id=classes)
    comparisons = {}
    for name, first, second in COMPARISONS:
        tally = ev.total(transitions[name], ids, ev.QUADRANTS)
        m = sum(tally[k] for k in ev.QUADRANTS[:4])
        comparisons[name] = dict(tally, first=first, second=second, common_localized=m,
                                 net_correction_rate=ev.ratio(tally["wrong_to_correct"]-tally["correct_to_wrong"], m),
                                 delta_AP50=arms[second]["AP50"]-arms[first]["AP50"])
    return dict(frames=len(ids), arms=arms, comparisons=comparisons)


def metric_differences(want, got, tolerance=0.):
    errors = {}
    for key, expected in want.items():
        actual = got[key]
        if key == "AP50_by_category_id":
            for c, v in expected.items():
                w = actual.get(c, actual.get(int(c)))
                if (v is None) != (w is None) or (v is not None and abs(w-v) > tolerance):
                    errors[f"{key}.{c}"] = [v, w]
        elif key == "AP50":
            if abs(actual-expected) > tolerance:
                errors[key] = [expected, actual]
        elif actual != expected:
            errors[key] = [expected, actual]
    return errors


def run_seed(seed, gt, frames, cats, objects, selected):
    folder = ROOT / "runs" / f"seed-{seed}"
    export = folder / "export"
    old = ev.read(folder / "scores.json")
    receipt = ev.read(export / "export.json")
    if old["gt_sha256"] != ev.digest(ROOT / "data/sonar-val.json") or old["manifest_sha256"] != ev.digest(ROOT / "data/freeze.json"):
        raise ValueError("Different GT or data freeze")
    counts = defaultdict(dict)
    transitions = defaultdict(dict)
    preds = {name: [] for name in BRANCHES}
    quality = {n: dict(min_stable_cells=8400, max_p99_logit_error=0., max_probability_error=0.,
                       zero_delta_frames=0, frame_parameters=[]) for n in ("true", "shuffle")}
    recorded = {fr["image_id"]: {o["annotation_id"]: o for o in fr["gt"]}
                for fr in old["matched_gt_by_seed"][str(seed)]}
    old_arm = {"baseline": "baseline", "true": "fusion", "shuffle": "shuffled", "absent": "no_rgb"}
    validation = {}
    with ExitStack() as stack:
        sources = {n: ev.Prediction(export/(file+".json"), frames, cats, stack)
                   for n, file in {**SOURCES, "absent": "b_no_rgb"}.items()}
        for n, src in sources.items():
            expected = old["inputs"][str(seed)][old_arm[n]]
            if (src.source["sha256"] != expected["sha256"] or src.source["npz_sha256"] != expected["npz_sha256"]
                    or src.source["npz_sha256"] != receipt["cache_sha256"][Path(src.source["npz_file"]).stem]
                    or src.declared_seed != seed or not np.array_equal(src.categories, cats)):
                raise ValueError(f"Export identity differs for {seed=} {n=}")
        for iid in sorted(frames):
            indices, base = sources["baseline"].raw(iid)
            if base.shape != (8400, 15):
                raise ValueError(f"Unexpected grid shape at {iid}: {base.shape}")
            if hashlib.sha256(np.ascontiguousarray(base).tobytes()).hexdigest() != sources["absent"].absent_hashes[str(iid)]:
                raise ValueError(f"Independent absent-RGB raw output differs at {iid}")
            arrays = {"baseline": base}
            shifts = {}
            for n in ("true", "shuffle"):
                ix, arr = sources[n].raw(iid)
                if not np.array_equal(indices, ix) or not np.array_equal(base[:, :5], arr[:, :5]):
                    raise ValueError(f"Grid, boxes or objectness differ at {iid}")
                arrays[n] = arr
                delta, stable, p99 = offsets(base[:, 5:], arr[:, 5:])
                rest = replay(base, delta)
                arrays["reconstruct_"+n] = rest
                shifts[n] = delta
                q = quality[n]
                q["min_stable_cells"] = min(q["min_stable_cells"], stable)
                q["max_p99_logit_error"] = max(q["max_p99_logit_error"], p99)
                error = float(np.max(abs(rest[:, 5:]-arr[:, 5:])))
                q["max_probability_error"] = max(q["max_probability_error"], error)
                q["zero_delta_frames"] += int(not np.any(delta))
                q["frame_parameters"].append({"image_id": iid, "mu": float(delta.mean()), "delta": delta.tolist()})
            mu = shifts["true"].mean()
            rt = shifts["true"]-mu
            rs = shifts["shuffle"]-shifts["shuffle"].mean()
            arrays.update(true_mean=replay(base, mu), true_residual=replay(base, rt),
                          shuffle_residual=replay(base, rs), true_mean_shuffle_residual=replay(base, mu+rs))
            matches = {}
            for name in BRANCHES:
                arr = arrays[name]
                ap = ev.reduce_raw(indices, arr, sources["baseline"].categories, diagnostic=False)
                op = ev.reduce_raw(indices, arr, sources["baseline"].categories, diagnostic=True)
                preds[name].extend(dict(image_id=iid, category_id=c, score=s, bbox=b) for _, c, s, b in ap)
                m = ev.match(objects[iid], op)
                counts[name][iid] = ev.frame_counts(objects[iid], m, len(op))
                matches[name] = m
                if name in SOURCES and any(o[old_arm[name]] != m.get(aid) for aid, o in recorded[iid].items()):
                    raise ValueError(f"Original matched-GT ledger differs: {seed=} {iid=} {name=}")
            for name, first, second in COMPARISONS:
                transitions[name][iid] = compare(matches[first], matches[second], objects[iid])

    aps = {n: ev.PooledAP(gt, rows) for n, rows in preds.items()}
    groups = {}
    for label, ids in selected.items():
        summary = group_summary(ids, aps["baseline"].ids, aps, counts, transitions)
        groups[label] = summary
        saved = old["groups"][label]["seedwise"][str(seed)]
        for name in SOURCES:
            errors = metric_differences(saved["arms"][old_arm[name]], summary["arms"][name], 1e-12)
            if errors:
                raise ValueError(f"Original {seed=} {label=} {name=} cannot be reproduced: {errors}")
        for name in ("true", "shuffle"):
            want = summary["arms"][name]
            got = summary["arms"]["reconstruct_"+name]
            differences = metric_differences(want, got, tolerance=1e-6)
            comp1, comp2 = summary["comparisons"][name], summary["comparisons"]["reconstruct_"+name]
            for k in ev.QUADRANTS:
                if comp1[k] != comp2[k]:
                    differences[k] = [comp1[k], comp2[k]]
            if quality[name]["max_probability_error"] > 2e-6:
                differences["max_probability_error"] = quality[name]["max_probability_error"]
            validation[f"{label}/{name}"] = {"passed": not differences, "differences": differences}
    return dict(groups=groups, quality=quality, reconstruction=validation,
                original_scoring_verified=True, scores_sha256=ev.digest(folder/"scores.json"),
                export_sha256=ev.digest(export/"export.json"))


def main():
    gt_path, freeze_path = ROOT / "data/sonar-val.json", ROOT / "data/freeze.json"
    gt = ev.read(gt_path)
    manifest = ev.load_manifest(freeze_path, gt, ev.digest(gt_path))
    frames, cats, objects = ev.validated_gt(gt, manifest)
    selected = {"all": set(frames), "complex_shared_multiclass": {i for i,f in frames.items() if f["complex_shared_multiclass"]}}
    assert len(frames) == 92 and len(selected["complex_shared_multiclass"]) == 90 and len(cats) == 10
    seeds = {}
    for seed in (0,1,2):
        print(f"Replaying seed {seed}", flush=True)
        seeds[seed] = run_seed(seed, gt, frames, cats, objects, selected)
    means = {}
    for group in selected:
        rows = [s["groups"][group] for s in seeds.values()]
        means[group] = {
            "arms": {name: {k: float(np.mean([r["arms"][name][k] for r in rows]))
                            for k in ("AP50","localization_recall","correct_class_recall","unmatched_predictions","class_false_positives")}
                     for name in BRANCHES},
            "comparisons": {name: {k: float(np.mean([r["comparisons"][name][k] for r in rows]))
                                   for k in ("delta_AP50","net_correction_rate")}
                            for name, _, _ in COMPARISONS}}
    valid = all(v["passed"] for s in seeds.values() for v in s["reconstruction"].values())
    outcome = dict(units="AP50 and rates are fractions, FP are counts", verified=valid,
                   freeze_sha256=ev.digest(freeze_path), gt_sha256=ev.digest(gt_path),
                   evaluator_sha256=ev.digest(ROOT/"eval/evaluate.py"), script_sha256=ev.digest(Path(__file__)),
                   protocol_sha256=ev.digest(HERE/"stage2-protocol.md"), seeds=seeds, equal_seed_means=means)
    ev.write_result(HERE/"stage2-results.json", outcome)
    print(f"Reconstruction verified: {valid}", flush=True)
    if not valid:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
