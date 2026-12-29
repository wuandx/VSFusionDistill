"""Paired tests for the frozen 210-frame loss factorial and 315-frame budget."""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
import evaluate as ev

NAMES = ev.MEASURES + ["mortar_to_grenade", "grenade_no_match"]


def stats(point, samples):
    lower, upper = np.percentile(samples, [2.5, 97.5], axis=0)
    return {name: dict(mean=float(x), ci95=[float(lo), float(hi)])
            for name, x, lo, hi in zip(NAMES, point, lower, upper)}


def source(group, seed):
    if group in ("cls-only", "obj-only"):
        return HERE / "components" / group / f"seed-{seed}/budget-210/c"
    budget = int(group[-3:])
    root = HERE / "mid315" if budget == 315 else BASE
    if group.startswith("supervised"):
        return root / f"shared/seed-{seed}/budget-{budget}/stage1"
    return root / f"seed-{seed}/budget-{budget}" / group[0].lower()


def read_endpoint(folder, gt_parts, draws, unique, inverse):
    gt, ann, recs, rec_id, counts = gt_parts
    receipt = ev.read(folder / "complete.json")
    assert receipt["updates"] == 550 and receipt["gt_sha256"] == ev.GT_HASH
    assert receipt["predictions_sha256"] == ev.digest(folder / "predictions.json")
    assert sorted(ev.read(folder / "evaluated-ids.json")) == sorted(ann)
    p, report, ordered, det = ev.prepare_endpoint(*gt_parts, ev.read(folder / "predictions.json"))
    weighted = np.array([ev.weighted_point(ordered, counts, det, w)[0] for w in unique])[inverse]
    confusion = np.array(report["confusion"])
    sampled_confusion = np.tensordot(draws, det[0], axes=(1, 0))
    extra = np.array([confusion[1, 2], confusion[2, 3]])
    extra_draws = sampled_confusion[:, [1, 2], [2, 3]]
    return np.r_[p, extra], np.column_stack((weighted, extra_draws)), receipt, report


def run(mode):
    gt_parts = ev.ground_truth()
    draws = ev.make_draws(gt_parts[-1])
    original = ev.read(BASE / "val725-results.json")
    draws_sha = hashlib.sha256(draws.astype("<i4").tobytes()).hexdigest()
    assert draws_sha == original["bootstrap"]["draws_sha256"]
    unique, inverse = np.unique(draws, axis=0, return_inverse=True)
    if mode == "components":
        groups = ["A210", "cls-only", "obj-only", "C210"]
        effects = {
            "cls_minus_A": {"cls-only": 1, "A210": -1},
            "obj_minus_A": {"obj-only": 1, "A210": -1},
            "C_minus_A": {"C210": 1, "A210": -1},
            "C_minus_cls": {"C210": 1, "cls-only": -1},
            "C_minus_obj": {"C210": 1, "obj-only": -1},
            "interaction": {"C210": 1, "cls-only": -1, "obj-only": -1, "A210": 1}}
    else:
        groups = [f"{arm}{b}" for b in (210, 315, 420) for arm in ("A", "C", "supervised")]
        effects = {f"C{lo}_minus_A{hi}": {f"C{lo}": 1, f"A{hi}": -1}
                   for lo, hi in [(210, 315), (315, 315), (315, 420), (210, 420)]}
    points, replicates, endpoint_reports, metadata = {}, {}, {}, {}
    for group in groups:
        points[group], replicates[group], metadata[group] = [], [], []
        for seed in (0, 1, 2):
            folder = source(group, seed)
            point, sampled, info, report = read_endpoint(folder, gt_parts, draws, unique, inverse)
            assert info["seed"] == seed
            if group in ("cls-only", "obj-only"):
                term = group.split("-")[0]
                verified = ev.read(folder / "component-verified.json")
                audit = ev.read(folder / "gradient-audit.json")
                assert verified["matched"] and verified["term"] == audit["term"] == term
                assert verified["endpoint_sha256"] == ev.digest(folder / "complete.json")
                assert verified["gradient_audit"] == audit and audit["teacher_frozen"]
                assert audit["optical_gradient_norm"][term] > 0
                assert audit["optical_gradient_norm"][audit["excluded_term"]] == 0
            if not group.startswith("supervised"):
                assert info["total_updates"] == 1100
            points[group].append(point)
            replicates[group].append(sampled)
            metadata[group].append(info)
            endpoint_reports[f"{group}-seed{seed}"] = dict(path=folder.relative_to(BASE).as_posix(),
                    sha256=info["predictions_sha256"], **report)
        if group in original["means"]:
            np.testing.assert_allclose(np.mean(points[group], axis=0)[:len(ev.MEASURES)],
                [original["means"][group][k]["point"] for k in ev.MEASURES], rtol=0, atol=1e-9)
    for seed in (0, 1, 2):
        if mode == "components":
            parent_id = metadata["C210"][seed]
            for arm in ("obj-only", "cls-only", "A210"):
                for key in ("initial_sha256", "schedule_sha256", "visits_sha256", "mask_sha256", "pseudo_sha256",
                            "core_sha256", "validation_sha256"):
                    assert metadata[arm][seed][key] == parent_id[key], (seed, arm, key)
            assert parent_id["teacher_sha256"]
            assert all(metadata[g][seed]["teacher_sha256"] == parent_id["teacher_sha256"]
                       for g in ("cls-only", "obj-only"))
        else:
            core = metadata["supervised315"][seed]
            assert core["initial_sha256"] == metadata["supervised210"][seed]["initial_sha256"]
            assert core["initial_sha256"] == metadata["supervised420"][seed]["initial_sha256"]
            a, c = (metadata[g][seed] for g in ("A315", "C315"))
            assert a["initial_sha256"] == c["initial_sha256"] == core["weight_sha256"]
            assert all(a[k] == c[k] for k in ("schedule_sha256", "mask_sha256", "pseudo_sha256", "visits_sha256"))
            assert not a["teacher_sha256"] and c["teacher_sha256"] == metadata["C210"][seed]["teacher_sha256"]
            verified = ev.read(source("A315", seed).parent / "pair-verified.json")
            assert verified["passed"] and verified["budget"] == 315 and verified["seed"] == seed
            assert verified["evaluated_frames"] == len(gt_parts[1]) and verified["updates_per_arm"] == 550
            assert verified["paired_visits"] == a["visits_sha256"]
            assert verified["shared_initial"] == a["initial_sha256"] and verified["kd_pairs"] == c["kd_pairs"]
    means = {g: stats(np.mean(points[g], axis=0), np.mean(replicates[g], axis=0)) for g in groups}
    contrasts = {}
    for name, coeff in effects.items():
        paired = sum(v * np.array(points[g]) for g, v in coeff.items())
        distribution = sum(v * np.mean(replicates[g], axis=0) for g, v in coeff.items())
        contrasts[name] = dict(contrast=coeff, by_seed=[dict(zip(NAMES, s.tolist())) for s in paired],
                               **stats(paired.mean(axis=0), distribution))
    out = dict(stage=mode, draws_sha256=draws_sha, protocol_sha256=ev.digest(BASE.parents[1]/"experiment/plans/sonar-budget-mechanisms.md"),
               evaluator_sha256=ev.digest(Path(__file__)), means=means, contrasts=contrasts,
               units="AP/R in percent, contrasts in points. Error count point estimates on 725 frames averaged over seeds, interval counts use each resampled set's frame count.",
               by_seed=endpoint_reports)
    if mode == "budgets":
        minima = {}
        for arm in ("A", "C"):
            passed = [b for b in (210, 315, 420) if means[f"{arm}{b}"]["AP50"]["mean"] >= 90]
            minima[arm] = min(passed, default=None)
        decisions = {}
        for low, high in ((210, 315), (315, 420), (210, 420)):
            gap = contrasts[f"C{low}_minus_A{high}"]
            checks = dict(low_A_upper_below_target=means[f"A{low}"]["AP50"]["ci95"][1] < 90,
                          low_C_lower_reaches_target=means[f"C{low}"]["AP50"]["ci95"][0] >= 90,
                          high_A_lower_reaches_target=means[f"A{high}"]["AP50"]["ci95"][0] >= 90,
                          AP50_noninferior=gap["AP50"]["ci95"][0] >= -1,
                          low_supervised_below_target=means[f"supervised{low}"]["AP50"]["mean"] < 90,
                          high_A_adequate=means[f"A{high}"]["AP50"]["mean"] >= means[f"supervised{high}"]["AP50"]["mean"]-1)
            checks.update({f"R50_{c}_noninferior": gap[f"R50_{c}"]["ci95"][0] >= -2 for c in (1,2,3)})
            decisions[f"{low}_vs_{high}"] = dict(checks=checks, supported=all(checks.values()))
        observed_pair = f"{minima['C']}_vs_{minima['A']}"
        supported_saving = observed_pair in decisions and decisions[observed_pair]["supported"]
        out.update(minimum_observed_budget=minima, prespecified_decisions=decisions,
                   minimum_budget_saving_supported=supported_saving)
    ev.as_json(HERE / f"{mode}-results.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["components", "budgets"])
    run(parser.parse_args().mode)
