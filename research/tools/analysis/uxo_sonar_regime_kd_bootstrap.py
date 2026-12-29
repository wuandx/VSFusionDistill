"""Stage 1 paired cluster bootstrap on Val1531, by recording.

Pre-registered in experiment/plans/uxo-sonar-regime-kd.md section 7: per-seed
`C1 - B0` on val AP50 and wrong-class frames, resampling the 19 validation
recordings with replacement 2,000 times, 95% percentile intervals, both KD forms
reported side by side against the same `B0-sN`.

Running 2,000 x 9 arms of full COCOeval is not affordable, so the per-image
matching (the expensive part) is computed once per arm with pycocotools and only
the aggregation is redone per resample. `ap50_from_matches` reproduces
COCOeval.accumulate for IoU=0.5 / area=all / maxDets=100 and is checked against
each arm's recorded `final_pooled.AP50` before any resampling happens.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
STAGE1 = ROOT / "runs/uxo-sonar-regime-kd"
STAGE0 = ROOT / "runs/uxo-sonar-regime-shift"
SPLIT_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"

sys.path.insert(0, str(ROOT / "tools/baselines"))
import run_uxo_sonar_regime_shift as R  # noqa: E402

KEEP_TRAIN_REGIME = {
    "100lbs_aircraft_bomb": "clean_arc",
    "mortar_shell": "bright_large",
    "incindiary_grenade": "clean_bright",
}
ARMS = {
    "B0-s0": STAGE0 / "b0-sonar",
    "B0-s1": STAGE1 / "b0-sonar-seed1",
    "B0-s2": STAGE1 / "b0-sonar-seed2",
    "C1-orig-s0": STAGE1 / "c1-orig-seed0",
    "C1-orig-s1": STAGE1 / "c1-orig-seed1",
    "C1-orig-s2": STAGE1 / "c1-orig-seed2",
    "C1-zs-s0": STAGE1 / "c1-zs-seed0",
    "C1-zs-s1": STAGE1 / "c1-zs-seed1",
    "C1-zs-s2": STAGE1 / "c1-zs-seed2",
}
SEEDS = (0, 1, 2)
FORMS = ("orig", "zs")
PAIRS = [("C1-orig", "B0"), ("C1-zs", "B0")]


def regime_of_recording() -> Dict[str, str]:
    out: Dict[str, str] = {}
    with (SPLIT_DIR / "recordings.csv").open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            out[row["recording"]] = row["sonar_regime"]
    return out


def ap50_from_matches(scores: np.ndarray, tps: np.ndarray, npig: int,
                      rec_thrs: np.ndarray) -> float:
    """COCOeval.accumulate at IoU=0.5, areaRng='all', maxDets=100, for one category."""
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    tps = tps[order]
    tp_sum = np.cumsum(tps, dtype=float)
    fp_sum = np.cumsum(~tps, dtype=float)
    rc = tp_sum / npig
    pr = tp_sum / (fp_sum + tp_sum + np.spacing(1))
    pr = np.maximum.accumulate(pr[::-1])[::-1]
    inds = np.searchsorted(rc, rec_thrs, side="left")
    q = np.zeros(len(rec_thrs))
    ok = inds < len(pr)
    q[ok] = pr[inds[ok]]
    return float(q.mean())


class ArmEval:
    """Per-image detection matches for one arm, keyed by image_id."""

    def __init__(self, name: str, pred_path: Path, gt_coco: COCO, rec_thrs: np.ndarray):
        self.name = name
        preds = json.loads(pred_path.read_text(encoding="utf-8"))
        self.preds = preds
        self.rec_thrs = rec_thrs

        with R.P.redirect_stdout(R.P.StringIO()):
            if preds:
                dt = gt_coco.loadRes(deepcopy(preds))
            else:
                dt = COCO()
                dt.dataset = {"images": gt_coco.dataset["images"],
                              "categories": gt_coco.dataset["categories"],
                              "annotations": []}
                dt.createIndex()
            ev = COCOeval(gt_coco, dt, "bbox")
            ev.evaluate()

        pe = ev._paramsEval
        self.cats = list(pe.catIds)
        self.img_ids = list(pe.imgIds)
        n_img, n_area = len(pe.imgIds), len(pe.areaRng)
        self.per_cat: Dict[int, Dict[int, Tuple[np.ndarray, np.ndarray, int]]] = {}
        for k, cid in enumerate(self.cats):
            table: Dict[int, Tuple[np.ndarray, np.ndarray, int]] = {}
            for i, iid in enumerate(self.img_ids):
                e = ev.evalImgs[(k * n_area + 0) * n_img + i]
                if e is None:
                    continue
                sc = np.asarray(e["dtScores"][:100], dtype=float)
                tm = np.asarray(e["dtMatches"][0, :100], dtype=float)
                table[iid] = (sc, tm > 0, int(np.count_nonzero(np.asarray(e["gtIgnore"]) == 0)))
            self.per_cat[cid] = table

        self._fop_cache: Dict[int, Tuple[int, int, int]] = {}

    def ap50(self, image_ids: Sequence[int]) -> float:
        vals = []
        for cid in self.cats:
            table = self.per_cat[cid]
            scs, tps, npig = [], [], 0
            for iid in image_ids:
                entry = table.get(iid)
                if entry is None:
                    continue
                scs.append(entry[0])
                tps.append(entry[1])
                npig += entry[2]
            if npig == 0:
                continue
            sc = np.concatenate(scs) if scs else np.zeros(0)
            tp = np.concatenate(tps) if tps else np.zeros(0, dtype=bool)
            vals.append(ap50_from_matches(sc, tp, npig, self.rec_thrs))
        return float(np.mean(vals)) if vals else 0.0

    def fixed_op(self, image_ids: Sequence[int], gt_xyxy: Dict[int, Tuple[int, np.ndarray]]):
        """wrong_top1 frames, R50 hits and misses summed over the given image ids."""
        wrong = hit = miss = 0
        for iid in image_ids:
            key = self._fop_cache.get(iid)
            if key is None:
                gc, gb = gt_xyxy[iid]
                gb = gb[0]
                ps = sorted((p for p in self.preds
                             if int(p["image_id"]) == iid and p["score"] >= 0.25),
                            key=lambda p: -p["score"])
                w = h = m = 0
                if not ps:
                    m = 1
                else:
                    if ps[0]["category_id"] != gc:
                        w = 1
                    for p in ps:
                        b = np.array([p["bbox"][0], p["bbox"][1],
                                      p["bbox"][0] + p["bbox"][2], p["bbox"][1] + p["bbox"][3]])
                        if p["category_id"] == gc and R.box_iou(b, gb) >= 0.50:
                            h = 1
                            break
                key = (w, h, m)
                self._fop_cache[iid] = key
            wrong += key[0]
            hit += key[1]
            miss += key[2]
        return wrong, hit, miss


def ci95(v: np.ndarray) -> Tuple[float, float]:
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()

    regime_of = regime_of_recording()
    val_recs = R.load_split_records("val")
    gt_coco = R.build_gt_coco(val_recs, "sonar")
    gt_xyxy = R.gt_xyxy_map(val_recs, "sonar")
    rec_thrs = np.linspace(0.0, 1.0, 101)

    id_by_rec: Dict[str, List[int]] = {}
    for r in val_recs:
        id_by_rec.setdefault(r["recording"], []).append(r["image_id"])
    recordings = sorted(id_by_rec)

    seen_ids = [r["image_id"] for r in val_recs
                if KEEP_TRAIN_REGIME[R.CLASS_NAMES[r["category_id"] - 1]] == regime_of[r["recording"]]]
    unseen_ids = [r["image_id"] for r in val_recs if r["image_id"] not in set(seen_ids)]
    all_ids = [r["image_id"] for r in val_recs]

    arms: Dict[str, ArmEval] = {}
    for name, d in ARMS.items():
        p = d / "val1531_d0_predictions.json"
        if not p.exists():
            raise SystemExit(f"missing predictions for {name}: {p}")
        arms[name] = ArmEval(name, p, gt_coco, rec_thrs)

    # Fidelity check: the fast aggregation must reproduce each arm's recorded AP50.
    fidelity = {}
    for name, a in arms.items():
        status = json.loads((ARMS[name] / "status.json").read_text(encoding="utf-8"))
        recorded = status["final_pooled"]["AP50"]
        fast = a.ap50(all_ids)
        fidelity[name] = {"recorded": recorded, "recomputed": fast,
                          "abs_diff": abs(recorded - fast)}
        assert abs(recorded - fast) < 1e-6, f"{name}: {recorded} vs {fast}"

    # Point estimates on the full val set.
    point: Dict[str, Dict[str, float]] = {}
    for name, a in arms.items():
        w_all, h_all, m_all = a.fixed_op(all_ids, gt_xyxy)
        w_un, h_un, m_un = a.fixed_op(unseen_ids, gt_xyxy)
        point[name] = {
            "AP50_all": a.ap50(all_ids),
            "AP50_unseen": a.ap50(unseen_ids),
            "wrong_all": w_all,
            "wrong_unseen": w_un,
            "R50_all": h_all / len(all_ids),
            "R50_unseen": h_un / len(unseen_ids),
        }

    rng = np.random.default_rng(args.seed)
    track: Dict[str, List[float]] = {}
    for _ in range(args.iters):
        picked = rng.choice(len(recordings), size=len(recordings), replace=True)
        ids_all, ids_unseen = [], []
        for j in picked:
            ids_all.extend(id_by_rec[recordings[j]])
        un_set = set(unseen_ids)
        ids_unseen = [i for i in ids_all if i in un_set]
        cur = {}
        for name, a in arms.items():
            w, h, m = a.fixed_op(ids_all, gt_xyxy)
            wu, hu, mu = a.fixed_op(ids_unseen, gt_xyxy)
            cur[name] = (a.ap50(ids_all), a.ap50(ids_unseen), w, wu, h / len(ids_all))
        for form, base in PAIRS:
            for s in SEEDS:
                key = f"{form}-s{s}"
                b = f"{base}-s{s}"
                for idx, label in ((0, "AP50_all"), (1, "AP50_unseen"),
                                   (2, "wrong_all"), (3, "wrong_unseen"), (4, "R50_all")):
                    track.setdefault(f"{key}|{label}", []).append(cur[key][idx] - cur[b][idx])
            for idx, label in ((0, "AP50_all"), (1, "AP50_unseen"),
                               (2, "wrong_all"), (3, "wrong_unseen"), (4, "R50_all")):
                track.setdefault(f"{form}|mean|{label}", []).append(
                    float(np.mean([cur[f"{form}-s{s}"][idx] - cur[f"{base}-s{s}"][idx]
                                   for s in SEEDS])))

    results: Dict[str, Dict[str, float]] = {}
    for key, vals in track.items():
        v = np.asarray(vals)
        lo, hi = ci95(v)
        results[key] = {"point": float(v.mean()), "ci_lo": lo, "ci_hi": hi}

    out = {
        "iters": args.iters,
        "bootstrap_seed": args.seed,
        "val_frames": len(all_ids),
        "unseen_frames": len(unseen_ids),
        "recordings": len(recordings),
        "fidelity_check": fidelity,
        "point_estimates": point,
        "deltas": results,
        "note": (
            "Resampling unit is the validation recording. Each resample rebuilds the "
            "pooled AP50 and the fixed operating point from the same sampled frames, "
            "so all arms in one iteration share the sample. Deltas are C1 - B0."
        ),
    }
    (STAGE1 / "bootstrap.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"fidelity max abs diff = {max(f['abs_diff'] for f in fidelity.values()):.2e}")
    print(f"val {len(all_ids)} frames / unseen {len(unseen_ids)} frames / "
          f"{len(recordings)} recordings / {args.iters} resamples\n")
    for key in sorted(results):
        r = results[key]
        # AP50 and R50 are fractions; the wrong-class entries are raw frame counts.
        scale = 100.0 if "wrong" not in key else 1.0
        unit = "%" if "wrong" not in key else " 帧"
        print(f"  {key:34s} {r['point']*scale:+8.3f}{unit}  "
              f"[{r['ci_lo']*scale:+8.3f}{unit}, {r['ci_hi']*scale:+8.3f}{unit}]")


if __name__ == "__main__":
    main()
