"""Recording-cluster bootstrap on Val885 for phase 2.7: B0 vs DA-CMOLD-Lite.

Pre-registered in experiment/plans/da-cmold-phase27-cluster-bootstrap.md.
Reads already-saved Val885 predictions only; no training, no inference, and
Test885 is never touched.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from contextlib import redirect_stdout
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
DATA_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
OUT_PATH = ROOT / "runs/da-cmold-phase27/cluster_bootstrap_val885.json"
PLAN = ROOT / "experiment/plans/da-cmold-phase27-cluster-bootstrap.md"

FREEZE_SHA256 = "a5c24647cffc5679ca00970dacd088b1adc254083c95ca84cadd97a30b439476"
VAL_IMAGES = 885
VAL_ANNOTATIONS = 885
VAL_RECORDINGS = 11
CLASS_STRATA = {"100lbs_aircraft_bomb": 5, "mortar_shell": 2, "incindiary_grenade": 4}
SEEDS = (0, 1, 2)
LEVELS = ("d0", "d1", "d2", "d3", "d4", "dinf")
ALL_LEVELS = LEVELS + ("cast",)
RNG_SEED = 20261210
POINT_TOL = 1e-6

B0_DIRS = {
    0: ROOT / "runs/da-cmold-phase1/b0-sonar",
    1: ROOT / "runs/da-cmold-phase25/seed-1/b0-sonar",
    2: ROOT / "runs/da-cmold-phase25/seed-2/b0-sonar",
}
LITE_DIRS = {s: ROOT / f"runs/da-cmold-phase27/seed-{s}/b0-gatecls" for s in SEEDS}

_STATE: Dict[str, Any] = {}


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def coco_map(gt_coco: COCO, preds: Sequence[Dict[str, Any]]) -> Tuple[float, float, float]:
    with redirect_stdout(StringIO()):
        if preds:
            dt = gt_coco.loadRes(deepcopy(list(preds)))
        else:
            dt = COCO()
            dt.dataset = {
                "images": gt_coco.dataset["images"],
                "categories": gt_coco.dataset["categories"],
                "annotations": [],
            }
            dt.createIndex()
        ev = COCOeval(gt_coco, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return float(ev.stats[0]), float(ev.stats[1]), float(ev.stats[2])


def load_gt() -> Tuple[COCO, Dict[str, Any]]:
    freeze = read_json(DATA_DIR / "freeze.json")
    assert file_sha256(DATA_DIR / "freeze.json") == FREEZE_SHA256, "6:2:2 freeze.json is not the frozen copy"
    son_path = DATA_DIR / "sonar_val_coco.json"
    assert file_sha256(son_path) == freeze["manifest_sha256"]["sonar_val_coco.json"], "sonar_val_coco.json mismatch"
    coco = COCO(str(son_path))
    dataset = coco.dataset
    assert len(dataset["images"]) == VAL_IMAGES, len(dataset["images"])
    assert len(dataset["annotations"]) == VAL_ANNOTATIONS, len(dataset["annotations"])
    assert len({im["recording"] for im in dataset["images"]}) == VAL_RECORDINGS
    return coco, freeze


def stratify(gt_coco: COCO) -> Dict[str, List[str]]:
    names = {c["id"]: c["name"] for c in gt_coco.dataset["categories"]}
    img_rec = {im["id"]: im["recording"] for im in gt_coco.dataset["images"]}
    rec_classes: Dict[str, set] = defaultdict(set)
    for ann in gt_coco.dataset["annotations"]:
        rec_classes[img_rec[ann["image_id"]]].add(names[ann["category_id"]])
    strata: Dict[str, List[str]] = defaultdict(list)
    for rec in sorted(rec_classes):
        assert len(rec_classes[rec]) == 1, f"recording {rec} spans classes: {rec_classes[rec]}"
        strata[next(iter(rec_classes[rec]))].append(rec)
    assert {k: len(v) for k, v in strata.items()} == CLASS_STRATA, {k: len(v) for k, v in strata.items()}
    return dict(strata)


def load_predictions() -> Dict[str, Any]:
    preds: Dict[str, Any] = {"b0": {}, "lite": {}}
    for seed in SEEDS:
        b0_path = B0_DIRS[seed] / "val885_d0_predictions.json"
        assert b0_path.exists(), b0_path
        preds["b0"][seed] = read_json(b0_path)
        preds["lite"][seed] = {}
        for level in ALL_LEVELS:
            p = LITE_DIRS[seed] / f"val885_{level}_predictions.json"
            assert p.exists(), p
            preds["lite"][seed][level] = read_json(p)
    return preds


def recorded_metrics() -> Dict[str, Any]:
    out: Dict[str, Any] = {"b0": {}, "lite": {}}
    for seed in SEEDS:
        b0_status = read_json(B0_DIRS[seed] / "status.json")
        out["b0"][seed] = b0_status["val_history"]["50"]["d0"]
        lite_status = read_json(LITE_DIRS[seed] / "status.json")
        out["lite"][seed] = {
            "levels": lite_status["final_val885"]["levels"],
            "mean_d0_dinf": lite_status["final_val885"]["summary"]["mean_d0_dinf"],
        }
    return out


def selfcheck_points(gt_coco: COCO, preds: Dict[str, Any], recorded: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute the recorded Val885 readings from saved predictions (tolerance 1e-6)."""
    checks: Dict[str, Any] = {"b0": {}, "lite": {}}
    for seed in SEEDS:
        mAP, AP50, AP75 = coco_map(gt_coco, preds["b0"][seed])
        rec = recorded["b0"][seed]
        deltas = [abs(mAP - rec["mAP"]), abs(AP50 - rec["AP50"]), abs(AP75 - rec["AP75"])]
        assert max(deltas) < POINT_TOL, f"B0 seed {seed} replay mismatch: {deltas}"
        checks["b0"][seed] = {"mAP": mAP, "AP50": AP50, "AP75": AP75, "max_abs_delta": max(deltas)}

        checks["lite"][seed] = {}
        spectrum = []
        for level in ALL_LEVELS:
            mAP, AP50, AP75 = coco_map(gt_coco, preds["lite"][seed][level])
            rec = recorded["lite"][seed]["levels"][level]
            deltas = [abs(mAP - rec["mAP"]), abs(AP50 - rec["AP50"]), abs(AP75 - rec["AP75"])]
            assert max(deltas) < POINT_TOL, f"Lite seed {seed} {level} replay mismatch: {deltas}"
            checks["lite"][seed][level] = {"mAP": mAP, "AP50": AP50, "AP75": AP75, "max_abs_delta": max(deltas)}
            if level in LEVELS:
                spectrum.append(mAP)
        mean_spectrum = float(np.mean(spectrum))
        delta = abs(mean_spectrum - recorded["lite"][seed]["mean_d0_dinf"])
        assert delta < POINT_TOL, f"Lite seed {seed} avg(d0:dinf) mismatch: {delta}"
        checks["lite"][seed]["avg_d0_dinf"] = {"mAP": mean_spectrum, "max_abs_delta": delta}
    return checks


def _init_worker(state: Dict[str, Any]) -> None:
    global _STATE
    _STATE = state


def _resample_draws(idx: int, strata: Dict[str, List[str]]) -> List[str]:
    rng = np.random.default_rng([RNG_SEED, idx])
    draws: List[str] = []
    for name in sorted(strata):
        pool = strata[name]
        picks = rng.integers(0, len(pool), size=len(pool))
        draws.extend(pool[i] for i in picks)
    return draws


def _build_resample(gt: Dict[str, Any], draws: Sequence[str]) -> Tuple[COCO, Dict[Tuple[int, int], int], Dict[int, int]]:
    images: List[Dict[str, Any]] = []
    anns: List[Dict[str, Any]] = []
    id_map: Dict[Tuple[int, int], int] = {}
    new_id = 1
    ann_id = 1
    for k, rec in enumerate(draws):
        for im in gt["images_by_rec"][rec]:
            copy_im = dict(im)
            copy_im["id"] = new_id
            id_map[(k, im["id"])] = new_id
            images.append(copy_im)
            for ann in gt["anns_by_img"][im["id"]]:
                copy_ann = dict(ann)
                copy_ann["id"] = ann_id
                copy_ann["image_id"] = new_id
                anns.append(copy_ann)
                ann_id += 1
            new_id += 1
    coco = COCO()
    coco.dataset = {"images": images, "annotations": anns, "categories": gt["categories"]}
    coco.createIndex()
    gt_counts = Counter(a["category_id"] for a in anns)
    return coco, id_map, gt_counts


def _remap(preds_by_img: Dict[int, List[Dict[str, Any]]], draws: Sequence[str],
           gt: Dict[str, Any], id_map: Dict[Tuple[int, int], int]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for k, rec in enumerate(draws):
        for im in gt["images_by_rec"][rec]:
            for p in preds_by_img.get(im["id"], ()):
                out.append({
                    "image_id": id_map[(k, im["id"])],
                    "category_id": p["category_id"],
                    "bbox": p["bbox"],
                    "score": p["score"],
                })
    return out


def _worker(idx: int) -> Dict[str, Any]:
    gt = _STATE["gt"]
    preds_by_img = _STATE["preds_by_img"]
    cat_ids = [c["id"] for c in gt["categories"]]
    draws = _resample_draws(idx, gt["strata"])
    coco, id_map, gt_counts = _build_resample(gt, draws)
    if any(gt_counts.get(cid, 0) == 0 for cid in cat_ids):
        return {"idx": idx, "degenerate": True}

    row: Dict[str, Any] = {"idx": idx, "degenerate": False, "b0": {}, "lite": {}}
    for seed in SEEDS:
        b0_preds = _remap(preds_by_img["b0"][seed], draws, gt, id_map)
        row["b0"][seed] = coco_map(coco, b0_preds)[0]
        row["lite"][seed] = {}
        for level in ALL_LEVELS:
            lite_preds = _remap(preds_by_img["lite"][seed][level], draws, gt, id_map)
            row["lite"][seed][level] = coco_map(coco, lite_preds)[0]
    return row


def summarize(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {
        "mean": float(arr.mean()),
        "std_ddof1": float(arr.std(ddof=1)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--dry-run", action="store_true", help="self-checks only, no resampling")
    args = parser.parse_args()

    gt_coco, freeze = load_gt()
    strata = stratify(gt_coco)
    preds = load_predictions()
    recorded = recorded_metrics()
    checks = selfcheck_points(gt_coco, preds, recorded)

    state = {
        "gt": {
            "images_by_rec": {
                rec: [im for im in gt_coco.dataset["images"] if im["recording"] == rec]
                for rec in sorted({im["recording"] for im in gt_coco.dataset["images"]})
            },
            "anns_by_img": {
                im["id"]: [a for a in gt_coco.dataset["annotations"] if a["image_id"] == im["id"]]
                for im in gt_coco.dataset["images"]
            },
            "categories": gt_coco.dataset["categories"],
            "strata": strata,
        },
        "preds_by_img": {
            "b0": {seed: _group(preds["b0"][seed]) for seed in SEEDS},
            "lite": {
                seed: {level: _group(preds["lite"][seed][level]) for level in ALL_LEVELS}
                for seed in SEEDS
            },
        },
    }

    if args.dry_run:
        print(json.dumps({"selfcheck": checks, "strata": strata}, indent=2, ensure_ascii=False))
        return

    with Pool(args.workers, initializer=_init_worker, initargs=(state,)) as pool:
        rows = pool.map(_worker, range(args.resamples), chunksize=8)

    degenerate = [r["idx"] for r in rows if r["degenerate"]]
    valid = [r for r in rows if not r["degenerate"]]
    assert len(degenerate) / args.resamples <= 0.05, f"degenerate resamples {len(degenerate)}/{args.resamples}"

    out: Dict[str, Any] = {
        "plan": str(PLAN.relative_to(ROOT)),
        "plan_sha256": file_sha256(PLAN),
        "script_sha256": file_sha256(Path(__file__)),
        "resamples": args.resamples,
        "valid_resamples": len(valid),
        "degenerate_resamples": len(degenerate),
        "rng_seed": RNG_SEED,
        "strata": strata,
        "val_spec": {"images": VAL_IMAGES, "annotations": VAL_ANNOTATIONS, "recordings": VAL_RECORDINGS},
        "freeze_sha256": FREEZE_SHA256,
        "point_selfcheck": checks,
        "note_b0_levels": "B0 is pure sonar; its saved d0 predictions are reused for every level.",
        "test_content_read": False,
        "per_level": {},
        "per_seed": {},
    }

    for level in ALL_LEVELS:
        b0_mean = [float(np.mean([r["b0"][s] for s in SEEDS])) for r in valid]
        lite_mean = [float(np.mean([r["lite"][s][level] for s in SEEDS])) for r in valid]
        delta = [a - b for a, b in zip(lite_mean, b0_mean)]
        out["per_level"][level] = {
            "b0_3seed_mean": summarize(b0_mean),
            "lite_3seed_mean": summarize(lite_mean),
            "delta_3seed_mean": {**summarize(delta), "frac_delta_gt_0": float(np.mean(np.asarray(delta) > 0))},
        }

    spectrum_b0 = [float(np.mean([r["b0"][s] for s in SEEDS])) for r in valid]
    spectrum_lite = [
        float(np.mean([np.mean([r["lite"][s][lv] for lv in LEVELS]) for s in SEEDS])) for r in valid
    ]
    spectrum_delta = [a - b for a, b in zip(spectrum_lite, spectrum_b0)]
    out["per_level"]["avg_d0_dinf"] = {
        "b0_3seed_mean": summarize(spectrum_b0),
        "lite_3seed_mean": summarize(spectrum_lite),
        "delta_3seed_mean": {
            **summarize(spectrum_delta),
            "frac_delta_gt_0": float(np.mean(np.asarray(spectrum_delta) > 0)),
        },
    }

    for seed in SEEDS:
        per_seed: Dict[str, Any] = {}
        for level in LEVELS:
            b0 = [r["b0"][seed] for r in valid]
            lite = [r["lite"][seed][level] for r in valid]
            delta = [a - b for a, b in zip(lite, b0)]
            per_seed[level] = {
                "b0": summarize(b0),
                "lite": summarize(lite),
                "delta": {**summarize(delta), "frac_delta_gt_0": float(np.mean(np.asarray(delta) > 0))},
            }
        b0 = [r["b0"][seed] for r in valid]
        lite = [float(np.mean([r["lite"][seed][lv] for lv in LEVELS])) for r in valid]
        delta = [a - b for a, b in zip(lite, b0)]
        per_seed["avg_d0_dinf"] = {
            "b0": summarize(b0),
            "lite": summarize(lite),
            "delta": {**summarize(delta), "frac_delta_gt_0": float(np.mean(np.asarray(delta) > 0))},
        }
        out["per_seed"][str(seed)] = per_seed

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT_PATH}")


def _group(preds: Sequence[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for p in preds:
        grouped[int(p["image_id"])].append(p)
    return dict(grouped)


if __name__ == "__main__":
    main()
