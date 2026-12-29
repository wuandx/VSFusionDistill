"""Leave-one-recording-out replay of frozen UXO detector outputs (stage 3)."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
N_PRIOR = 5
GAP_CUTOFF = 0.10
BOOTSTRAPS = 10_000
SEED = 121003
ARMS = ("paired", "camera_summary", "shifted_sonar_summary")
CONTROLS = ("camera", "sonar", "fewest", "scene_hard")


def fewest(cam, sonar):
    if cam["n"] == 0 and sonar["n"] > 0:
        return "sonar"
    if sonar["n"] > 0 and sonar["n"] < cam["n"]:
        return "sonar"
    return "camera"


def key_for(cam, sonar, camera_only):
    def count_gap(side):
        count = side["n"]
        close = count >= 2 and side["gap"] < GAP_CUTOFF
        return (min(count, 2), bool(close))

    if camera_only:
        return count_gap(cam)
    if not cam["n"] or not sonar["n"]:
        agreement = "empty"
    elif cam["top_class"] == sonar["top_class"]:
        agreement = "agree"
    else:
        agreement = "conflict"
    return (*count_gap(cam), *count_gap(sonar), agreement)


def fit_table(rows, camera_only=False):
    """Fit expected FP+FN of each complete list in fixed, predeclared bins."""
    totals = {"n": 0, "camera": 0, "sonar": 0}
    cells = {}
    for row in rows:
        cam, sonar = row["camera"], row["sonar"]
        key = key_for(cam, sonar, camera_only)
        if key not in cells:
            cells[key] = {"n": 0, "camera": 0, "sonar": 0}
        for entry in (cells[key], totals):
            entry["n"] += 1
            for name, side in (("camera", cam), ("sonar", sonar)):
                entry[name] += side["fp"] + int(not side["hit"])
    assert totals["n"] > 0
    return {"cells": cells, "totals": totals, "camera_only": camera_only}


def choose(table, cam, sonar):
    """Return the selected side. Only detector-output summaries are used."""
    camera_only = table["camera_only"]
    key = key_for(cam, sonar, camera_only)
    totals = table["totals"]
    cell = table["cells"].get(key, {"camera": 0, "sonar": 0})
    # Compare posterior mean errors with integer arithmetic to preserve exact ties.
    diff = (cell["camera"] - cell["sonar"]) * totals["n"]
    diff += N_PRIOR * (totals["camera"] - totals["sonar"])
    if diff != 0:
        return "camera" if diff < 0 else "sonar"
    return "camera" if camera_only else fewest(cam, sonar)


def serial_table(table):
    return {
        "global": table["totals"],
        "cells": [{"key": list(k), **v} for k, v in sorted(table["cells"].items())],
    }


def frame_order(row):
    return int(row["sample"].rsplit("_", 1)[-1])


def impact(selected, reference):
    new, old = Counter(selected["fp_keys"]), Counter(reference["fp_keys"])
    return {
        "g": int(selected["hit"] and not reference["hit"]),
        "l": int(reference["hit"] and not selected["hit"]),
        "fp_added": sum((new - old).values()),
        "fp_removed": sum((old - new).values()),
    }


def summary(rows, method):
    total = Counter({"n": 0, "tp": 0, "fn": 0, "fp": 0, "select_camera": 0, "select_sonar": 0})
    errors = Counter()
    for row, routes in rows:
        side = routes[method]
        report = row[side]
        total.update({
            "n": 1, "tp": int(report["hit"]), "fn": int(not report["hit"]),
            "fp": report["fp"], "select_" + side: 1,
        })
        errors.update(key.split(":")[0] for key in report["fp_keys"])
    assert sum(errors.values()) == total["fp"]
    return {**total, "fp_types": errors}


def paired_totals(rows, method, reference):
    sums = Counter({"n": len(rows), "g": 0, "l": 0, "fp_added": 0, "fp_removed": 0})
    for row, routes in rows:
        sums.update(impact(row[routes[method]], row[routes[reference]]))
    sums["net_hits"] = sums["g"] - sums["l"]
    sums["net_fp_saved"] = sums["fp_removed"] - sums["fp_added"]
    sums["total_errors_saved"] = sums["net_hits"] + sums["net_fp_saved"]
    return sums


def uncertainty(by_rec, cluster_weights):
    keys = ("net_hits", "net_fp_saved", "total_errors_saved")
    records = sorted(by_rec)
    table = np.asarray([[by_rec[r][k] for k in ("n", *keys)] for r in records])
    # Each row of 'cluster_weights' resamples whole paired recordings.
    bootstrap = cluster_weights @ table
    rates = 100.0 * bootstrap[:, 1:] / bootstrap[:, :1]
    ci = np.percentile(rates, [2.5, 97.5], axis=0)
    macro = np.mean(100.0 * table[:, 1:] / table[:, :1], axis=0)
    biggest = sorted(records, key=lambda r: (-by_rec[r]["total_errors_saved"], r))[0]
    return {
        "macro_mean_per_100": dict(zip(keys, macro.tolist())),
        "cluster_ci95_per_100": {k: ci[:, i].tolist() for i, k in enumerate(keys)},
        "largest_gain_recording": biggest,
        "total_without_largest_gain": {k: sum(by_rec[r][k] for r in records if r != biggest) for k in keys},
        "positive_error_saving_recordings": sum(by_rec[r]["total_errors_saved"] > 0 for r in records),
    }


def dump(path, obj, compact=False):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=None if compact else 2) + "\n", encoding="utf-8")


def main():
    src = HERE / "uxo-frames.jsonl"
    inputs = src.read_bytes()
    stage2_bytes = (HERE / "stage2.json").read_bytes()
    stage2 = json.loads(stage2_bytes)
    rows = [json.loads(s) for s in inputs.splitlines() if s]
    groups = defaultdict(list)
    for row in rows:
        groups[row["level"], row["recording"]].append(row)
        for side in ("camera", "sonar"):
            det = row[side]
            assert det["n"] - int(det["hit"]) == det["fp"] == len(det["fp_keys"])
    levels = sorted({level for level, _ in groups})
    recs = sorted({rec for _, rec in groups})
    assert len(recs) == 9 and len(levels) == 5 and "d0" in levels
    d0_ids = {r["sample"] for r in rows if r["level"] == "d0"}
    assert len(d0_ids) == 725 and len(rows) == 5 * 725
    for level in levels:
        assert {r["sample"] for r in rows if r["level"] == level} == d0_ids
    folds, decisions, rows_by_level = {}, {}, defaultdict(list)
    for rec in recs:
        calibration = [r for r in rows if r["level"] == "d0" and r["recording"] != rec]
        tables = {"paired": fit_table(calibration), "camera_summary": fit_table(calibration, camera_only=True)}
        assert {r["recording"] for r in calibration} == set(recs) - {rec}
        folds[rec] = {"training_recordings": sorted(set(recs) - {rec}), "n_calibration": len(calibration),
                      **{arm: serial_table(t) for arm, t in tables.items()}}
        for level in levels:
            evaluation = sorted(groups[level, rec], key=frame_order)
            clean_ids = {r["sample"] for r in groups["d0", rec]}
            assert clean_ids == {r["sample"] for r in evaluation}
            assert len(evaluation) == len(clean_ids)
            assert len({frame_order(r) for r in evaluation}) == len(evaluation)
            n = len(evaluation)
            shift = n // 2
            assert shift > 1
            details, unseen = [], Counter()
            changed_cell, changed_route = 0, 0
            distances = []
            for idx, row in enumerate(evaluation):
                donor = evaluation[(idx + shift) % n]
                assert donor["sample"] != row["sample"]
                distances.append(abs(frame_order(row) - frame_order(donor)))
                cam, sonar, other = row["camera"], row["sonar"], donor["sonar"]
                arms = {"paired": choose(tables["paired"], cam, sonar),
                        "camera_summary": choose(tables["camera_summary"], cam, None),
                        "shifted_sonar_summary": choose(tables["paired"], cam, other)}
                changed_cell += key_for(cam, sonar, False) != key_for(cam, other, False)
                changed_route += arms["paired"] != arms["shifted_sonar_summary"]
                for label, table_name, s in (("paired","paired",sonar), ("camera_summary","camera_summary",None),
                                             ("shifted_sonar_summary","paired",other)):
                    t = tables[table_name]
                    unseen[label] += int(key_for(cam, s, t["camera_only"]) not in t["cells"])
                routes = {"camera": "camera", "sonar": "sonar", "fewest": fewest(cam, sonar),
                          "scene_hard": row["hard_source"], **arms}
                assert all(a in ("camera", "sonar") for a in routes.values())
                rows_by_level[level].append((row, routes))
                details.append([row["sample"], donor["sample"], *[routes[arm] for arm in ARMS]])
            decisions.setdefault(level, {})[rec] = {
                "n": n, "shift_selected_positions": shift,
                "min_abs_source_frame_difference": min(distances), "max_abs_source_frame_difference": max(distances),
                "shift_changed_joint_cell": changed_cell, "shift_changed_route": changed_route,
                "unseen_bins": dict(unseen), "rows": details,
            }
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(recs), [1.0 / len(recs)] * len(recs), size=BOOTSTRAPS)
    pooled, recordings, contrasts = {}, {}, {}
    for level in levels:
        observations = rows_by_level[level]
        grouped = {rec: [p for p in observations if p[0]["recording"] == rec] for rec in recs}
        pooled[level] = {a: summary(observations, a) for a in (*ARMS, *CONTROLS)}
        for arm, stage2_arm in (("camera", "camera"), ("sonar", "sonar"),
                                ("fewest", "fewer"), ("scene_hard", "hard")):
            saved = stage2["pooled"][level][stage2_arm]
            assert all(pooled[level][arm][key] == saved[key] for key in ("tp", "fn", "fp"))
            if arm not in ("camera", "sonar"):
                for base in ("camera", "sonar"):
                    here = paired_totals(observations, arm, base)
                    theirs = saved["vs_" + base]
                    assert all(here[k] == theirs[k] for k in ("g", "l", "fp_added", "fp_removed"))
        recordings[level] = {r: {a: summary(grouped[r], a) for a in (*ARMS, *CONTROLS)} for r in recs}
        pairs = [(a, b) for a in ARMS for b in CONTROLS] + [
            ("paired","camera_summary"), ("paired","shifted_sonar_summary")]
        contrasts[level] = {}
        for arm, base in pairs:
            by_rec = {r: paired_totals(grouped[r], arm, base) for r in recs}
            overall = paired_totals(observations, arm, base)
            totals = pooled[level]
            assert overall["net_hits"] == totals[arm]["tp"] - totals[base]["tp"]
            assert overall["net_fp_saved"] == totals[base]["fp"] - totals[arm]["fp"]
            for k in overall:
                assert sum(d[k] for d in by_rec.values()) == overall[k]
            contrasts[level][f"{arm}_vs_{base}"] = {
                "pooled": overall, "by_recording": by_rec, **uncertainty(by_rec, weights),
            }
    full_d0 = [row for row in rows if row["level"] == "d0"]
    export = HERE / "stage3-fit-all.json"
    dump(export, {"input_sha256": sha256(inputs).hexdigest(),
        "calibration_level": "d0", "recordings": recs,
        "paired": serial_table(fit_table(full_d0)),
        "camera_summary": serial_table(fit_table(full_d0, camera_only=True)),
        "pseudo_observations": N_PRIOR, "gap_strictly_below": GAP_CUTOFF})
    dump(HERE / "stage3.json", {
        "input_sha256": sha256(inputs).hexdigest(), "stage2_sha256": sha256(stage2_bytes).hexdigest(),
        "fit_all_sha256": sha256(export.read_bytes()).hexdigest(), "pseudo_observations": N_PRIOR,
        "gap_strictly_below": GAP_CUTOFF, "uncertainty": {"cluster": "recording", "paired": True,
        "resamples": BOOTSTRAPS, "seed": SEED, "interval": "percentile", "unit": "per 100 frames",
        "model_fixed_out_of_fold_outputs": True, "stratified": False},
        "pooled": pooled, "by_recording": recordings, "contrasts": contrasts,
        "shift_check": {lv: {k: sum(v[k] for v in dd.values()) for k in
            ("n", "shift_changed_joint_cell", "shift_changed_route")} for lv, dd in decisions.items()},
    })
    dump(HERE / "stage3-folds.json", folds)
    dump(HERE / "stage3-decisions.json", {"column_order": ["sample", "shifted_sonar_donor", *ARMS],
        "delivery": "always score the selected full list from the current frame", "levels": decisions}, compact=True)


if __name__ == "__main__":
    main()
