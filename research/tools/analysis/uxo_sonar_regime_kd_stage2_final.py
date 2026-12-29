"""Stage-2 final analysis: the pre-registered judgement on the 24 completed runs.

Implements plan sections 6 and 7. The primary judgement is the paired t interval over
the 8 seeds on pooled AP50; the unseen-regime and per-recording-mean endpoints are
reported alongside and are not judged. The validation-recording cluster bootstrap is
computed on the same readings so the two intervals can be compared: the bootstrap holds
the weights fixed, so the gap between the two is the training variance the stage-1
criterion ignored.

Per-image matching is computed once per arm with pycocotools and only the aggregation is
redone per resample; `ap50_from_matches` is checked against each arm's recorded
`final_pooled.AP50` before anything is reported.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
STAGE2 = ROOT / "runs/uxo-sonar-regime-kd-stage2"

sys.path.insert(0, str(ROOT / "tools/analysis"))
sys.path.insert(0, str(ROOT / "tools/baselines"))
import run_uxo_sonar_regime_shift as R  # noqa: E402
from uxo_sonar_regime_kd_bootstrap import (  # noqa: E402
    KEEP_TRAIN_REGIME, ArmEval, regime_of_recording,
)

FORMS = ("orig", "zs")
SEEDS = tuple(range(8))
PRIMARY_ENDPOINT = "pooled_AP50"


def arm_dir(kind: str, seed: int) -> Path:
    name = f"b0-sonar-seed{seed}" if kind == "b0" else f"c1-{kind}-seed{seed}"
    return STAGE2 / name


def arm_name(kind: str, seed: int) -> str:
    return arm_dir(kind, seed).name


def t_multipliers(n: int) -> Dict[str, float]:
    """t-based multipliers at df = n - 1.

    At the pre-registered n = 8 (df = 7) these reproduce the plan's constants exactly:
    CI half-width 0.836 per SD and minimum detectable effect 1.153 per SD.
    """
    from scipy import stats
    df = n - 1
    t975 = float(stats.t.ppf(0.975, df))
    t80 = float(stats.t.ppf(0.80, df))
    return {"t975": t975, "t80": t80,
            "ci_half_per_sd": t975 / math.sqrt(n),
            "mde_per_sd": (t975 + t80) / math.sqrt(n)}


def paired_t(deltas: Sequence[float], judged: bool) -> Dict[str, Any]:
    n = len(deltas)
    if n < 2:
        return {"n": n, "deltas_points": [round(d * 100, 2) for d in deltas]}
    mean = statistics.fmean(deltas)
    sd = statistics.stdev(deltas)
    m = t_multipliers(n)
    half = m["ci_half_per_sd"] * sd
    lo, hi = mean - half, mean + half
    if not judged:
        verdict = "只报告，不判定"
    elif lo > 0:
        verdict = "AP50 有提升"
    elif hi < 0:
        verdict = "AP50 有降低"
    else:
        verdict = "无法判定"
    return {
        "n": n,
        "deltas_points": [round(d * 100, 2) for d in deltas],
        "mean_points": round(mean * 100, 2),
        "sd_points": round(sd * 100, 2),
        "ci95_points": [round(lo * 100, 2), round(hi * 100, 2)],
        "ci95_half_width_points": round(half * 100, 2),
        "min_detectable_effect_points": round(m["mde_per_sd"] * sd * 100, 2),
        "interval_excludes_zero": bool(lo > 0 or hi < 0),
        "negatives": sum(1 for d in deltas if d < 0),
        "verdict": verdict,
    }


def sign_test_p(deltas: Sequence[float]) -> float:
    """Exact two-sided sign test; ties are dropped."""
    vals = [d for d in deltas if d != 0]
    n = len(vals)
    if n == 0:
        return 1.0
    k = min(sum(1 for d in vals if d < 0), sum(1 for d in vals if d > 0))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def ci95(v: np.ndarray) -> List[float]:
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out", type=str, default="final-analysis.json")
    ap.add_argument("--allow-partial", action="store_true",
                    help="Smoke test only: analyse whichever seeds are complete. The "
                         "reported run must not use this flag.")
    args = ap.parse_args()

    kinds = ("b0", "orig", "zs")
    if args.allow_partial:
        seeds = tuple(s for s in SEEDS
                      if all((arm_dir(k, s) / "status.json").exists() for k in kinds))
        print(f"[冒烟] 仅分析已完成的 seed {seeds}，结果不作判定")
    else:
        seeds = SEEDS

    regime_of = regime_of_recording()
    val_recs = R.load_split_records("val")
    gt_coco = R.build_gt_coco(val_recs, "sonar")
    gt_xyxy = R.gt_xyxy_map(val_recs, "sonar")
    rec_thrs = np.linspace(0.0, 1.0, 101)

    id_by_rec: Dict[str, List[int]] = {}
    for r in val_recs:
        id_by_rec.setdefault(r["recording"], []).append(r["image_id"])
    recordings = sorted(id_by_rec)
    all_ids = [r["image_id"] for r in val_recs]
    seen_set = {r["image_id"] for r in val_recs
                if KEEP_TRAIN_REGIME[R.CLASS_NAMES[r["category_id"] - 1]] == regime_of[r["recording"]]}
    unseen_ids = [i for i in all_ids if i not in seen_set]

    arms: Dict[str, ArmEval] = {}
    status: Dict[str, Any] = {}
    for kind in kinds:
        for seed in seeds:
            name = arm_name(kind, seed)
            d = arm_dir(kind, seed)
            pred = d / "val1531_d0_predictions.json"
            if not pred.exists() or not (d / "status.json").exists():
                raise SystemExit(f"missing outputs for {name}")
            s = json.loads((d / "status.json").read_text(encoding="utf-8"))
            if int(s.get("updates", -1)) != 9050 or s.get("deterministic") is not True:
                raise SystemExit(f"{name}: updates/deterministic check failed")
            status[name] = s
            arms[name] = ArmEval(name, pred, gt_coco, rec_thrs)

    fidelity = {}
    for name, a in arms.items():
        recorded = status[name]["final_pooled"]["AP50"]
        fast = a.ap50(all_ids)
        fidelity[name] = {"recorded": recorded, "recomputed": fast,
                          "abs_diff": abs(recorded - fast)}
        if abs(recorded - fast) >= 1e-6:
            raise SystemExit(f"fidelity check failed for {name}: {recorded} vs {fast}")

    per_arm: Dict[str, Any] = {}
    for name, a in arms.items():
        s = status[name]
        per_rec = [a.ap50(id_by_rec[rec]) for rec in recordings]
        w_all, h_all, m_all = a.fixed_op(all_ids, gt_xyxy)
        w_un, h_un, m_un = a.fixed_op(unseen_ids, gt_xyxy)
        per_arm[name] = {
            "pooled_AP50": s["final_pooled"]["AP50"],
            "pooled_AP75": s["final_pooled"]["AP75"],
            "pooled_mAP": s["final_pooled"]["mAP"],
            "unseen_AP50": a.ap50(unseen_ids),
            "unseen_R50": h_un / len(unseen_ids),
            "unseen_wrong_frames": w_un,
            "per_recording_mean_AP50": float(np.mean(per_rec)),
            "per_recording_AP50": {rec: v for rec, v in zip(recordings, per_rec)},
            "fixed_op_overall": s["final_fixed_op"]["overall"],
            "fixed_op_per_class": s["final_fixed_op"]["per_class"],
            "wrong_frames_all": w_all,
            "miss_frames_all": m_all,
        }

    def delta(kind: str, seed: int, key: str) -> float:
        return per_arm[arm_name(kind, seed)][key] - per_arm[arm_name("b0", seed)][key]

    endpoints = ("pooled_AP50", "unseen_AP50", "per_recording_mean_AP50")
    paired: Dict[str, Any] = {}
    for form in FORMS:
        paired[form] = {}
        for key in endpoints:
            ds = [delta(form, s, key) for s in seeds]
            entry = paired_t(ds, judged=(key == PRIMARY_ENDPOINT))
            entry["sign_test_p_two_sided"] = round(sign_test_p(ds), 4)
            paired[form][key] = entry

    # Cluster bootstrap over the 19 validation recordings, weights fixed.
    rng = np.random.default_rng(args.seed)
    track: Dict[str, List[float]] = {}
    for _ in range(args.iters):
        picked = rng.choice(len(recordings), size=len(recordings), replace=True)
        ids = []
        for j in picked:
            ids.extend(id_by_rec[recordings[j]])
        un = set(unseen_ids)
        ids_un = [i for i in ids if i in un]
        cur = {name: (a.ap50(ids), a.ap50(ids_un)) for name, a in arms.items()}
        for form in FORMS:
            for idx, label in ((0, "pooled_AP50"), (1, "unseen_AP50")):
                track.setdefault(f"{form}|{label}", []).append(float(np.mean(
                    [cur[arm_name(form, s)][idx] - cur[arm_name("b0", s)][idx] for s in seeds])))
    bootstrap = {}
    for key, vals in track.items():
        v = np.asarray(vals)
        lo, hi = ci95(v)
        bootstrap[key] = {"point_points": round(float(v.mean()) * 100, 2),
                          "ci95_points": [round(lo * 100, 2), round(hi * 100, 2)]}

    b0_vals = [per_arm[arm_name("b0", s)]["pooled_AP50"] for s in seeds]
    b0_sd = statistics.stdev(b0_vals)
    mult = t_multipliers(len(seeds))

    report = {
        "val_frames": len(all_ids),
        "unseen_frames": len(unseen_ids),
        "recordings": len(recordings),
        "seeds": list(seeds),
        "bootstrap_iters": args.iters,
        "bootstrap_seed": args.seed,
        "t_multipliers": mult,
        "primary_endpoint": PRIMARY_ENDPOINT,
        "fidelity_check": fidelity,
        "per_arm": per_arm,
        "paired": paired,
        "cluster_bootstrap_mean_delta": bootstrap,
        "b0_marginal": {
            "n": len(b0_vals),
            "values_points": [round(v * 100, 2) for v in b0_vals],
            "sd_points": round(b0_sd * 100, 2),
            "min_detectable_effect_points": round(mult["mde_per_sd"] * b0_sd * 100, 2),
        },
        "notes": [
            "主判据只按 pooled AP50 的配对 t 区间；unseen 与逐录音均值并列报告，不做通过/不通过判定。",
            "两套 KD 不做优劣判定：差别同时落在标准化方式与有效权重（2.0 vs 1.0）上。",
            "簇重采样以验证录音为单位、权重固定，因此不覆盖训练运行间方差；与配对 t 区间之差即两者方差的相对大小。",
            "簇重采样的点估计是重采样分布的均值，与全样本配对均值不同，因为重采样改变了帧构成；两者并列即可看出区间宽度之差。",
            "确定性分支下本阶段读数与阶段 1 不可比。",
        ],
    }
    out = STAGE2 / args.out
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"保真度最大偏差 {max(f['abs_diff'] for f in fidelity.values()):.2e}  "
          f"val {len(all_ids)} 帧 / unseen {len(unseen_ids)} 帧 / {len(recordings)} 录音 / "
          f"{args.iters} 次重采样\n")
    print(f"{'臂':18s} {'pooled AP50':>12s} {'AP75':>7s} {'mAP':>7s} {'unseen AP50':>12s} {'逐录音均值':>10s}")
    for name in sorted(per_arm):
        p = per_arm[name]
        print(f"{name:18s} {p['pooled_AP50']*100:12.2f} {p['pooled_AP75']*100:7.2f} "
              f"{p['pooled_mAP']*100:7.2f} {p['unseen_AP50']*100:12.2f} "
              f"{p['per_recording_mean_AP50']*100:10.2f}")
    for form in FORMS:
        print(f"\n=== C1-{form} − B0 ===")
        for key in endpoints:
            e = paired[form][key]
            print(f"  {key:26s} n={e['n']} 均值 {e['mean_points']:+6.2f}  "
                  f"95% t 区间 [{e['ci95_points'][0]:+6.2f}, {e['ci95_points'][1]:+6.2f}]  "
                  f"σ_d {e['sd_points']:.2f}  最小可检出 {e['min_detectable_effect_points']:.2f}  "
                  f"负值 {e['negatives']}/{e['n']}  符号检验 p={e['sign_test_p_two_sided']}  "
                  f"→ {e['verdict']}")
    print("\n=== 方差分解：配对 t 区间 vs 验证录音簇重采样区间（同一组读数）===")
    for form in FORMS:
        for key in ("pooled_AP50", "unseen_AP50"):
            t_ci = paired[form][key]["ci95_points"]
            b = bootstrap[f"{form}|{key}"]
            b_ci = b["ci95_points"]
            print(f"  {form:4s} {key:12s} t 区间宽 {t_ci[1]-t_ci[0]:6.2f}  "
                  f"重采样区间宽 {b_ci[1]-b_ci[0]:6.2f}  "
                  f"重采样点 {b['point_points']:+6.2f}  配对均值 {paired[form][key]['mean_points']:+6.2f}")
    print(f"\nB0 边际 SD {b0_sd*100:.2f} 点（n={len(b0_vals)}）")
    print(f"写入 {out}")


if __name__ == "__main__":
    main()
