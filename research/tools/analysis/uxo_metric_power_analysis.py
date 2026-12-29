#!/usr/bin/env python
"""从阶段 2 已完成的 24 次确定性运行里，重算各项终点指标的配对统计与所需种子数。

只读分析。输出 runs/uxo-teacher-cache-info/metric-power-analysis.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
FA = ROOT / "runs/uxo-sonar-regime-kd-stage2/final-analysis.json"
OUT = ROOT / "runs/uxo-teacher-cache-info/metric-power-analysis.json"

METRICS = ["pooled_AP50", "pooled_AP75", "pooled_mAP", "unseen_AP50", "per_recording_mean_AP50"]
ARMS = ["b0-sonar", "c1-orig", "c1-zs"]
SEEDS = list(range(8))


def mean(xs):
    return sum(xs) / len(xs)


def sd(xs):
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def t975(n):
    # df = n-1 的双侧 95% t 分位数，n<=30 用精确表，否则用 1.96 近似
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
             8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
             15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
             25: 2.060, 30: 2.042}
    df = n - 1
    if df in table:
        return table[df]
    if df > 30:
        return 1.96
    lo = max(k for k in table if k < df)
    hi = min(k for k in table if k > df)
    return table[lo] + (table[hi] - table[lo]) * (df - lo) / (hi - lo)


def main() -> None:
    d = json.loads(FA.read_text(encoding="utf-8"))
    per = d["per_arm"]

    vals = {}
    for arm in ARMS:
        for s in SEEDS:
            key = f"{arm}-seed{s}"
            vals[(arm, s)] = {m: per[key][m] * 100.0 for m in METRICS}

    out = {"source": str(FA), "unit": "百分点", "arms": ARMS, "seeds": SEEDS, "metrics": {}}

    for m in METRICS:
        block = {"b0": {}}
        b0 = [vals[("b0-sonar", s)][m] for s in SEEDS]
        block["b0"] = {"values": [round(v, 2) for v in b0], "mean": round(mean(b0), 2), "sd": round(sd(b0), 2)}
        for arm in ("c1-orig", "c1-zs"):
            deltas = [vals[(arm, s)][m] - vals[("b0-sonar", s)][m] for s in SEEDS]
            n = len(deltas)
            sdd = sd(deltas)
            t = t975(n)
            half = t * sdd / math.sqrt(n)
            md = mean(deltas)
            # 检出效应所需 n（80% 把握，双侧 0.05）：n = (1.96+0.842)^2 * sd^2 / delta^2
            n_for = {}
            for target in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
                n_for[str(target)] = math.ceil(7.849 * sdd ** 2 / target ** 2)
            block[arm] = {
                "deltas": [round(v, 2) for v in deltas],
                "mean": round(md, 2),
                "sd": round(sdd, 2),
                "ci95": [round(md - half, 2), round(md + half, 2)],
                "ci95_half_width": round(half, 2),
                "n_negative": sum(1 for v in deltas if v < 0),
                "n_positive": sum(1 for v in deltas if v > 0),
                "fraction_positive": round(sum(1 for v in deltas if v > 0) / n, 3),
                "min_detectable_effect_n8": round(1.1528 * sdd, 2),
                "n_runs_per_arm_for_80pct_power": n_for,
            }
        out["metrics"][m] = block

    # 用户的「80% 配对种子为正」判据隐含的真实效应量
    implied = {}
    for m in METRICS:
        for arm in ("c1-orig", "c1-zs"):
            sdd = out["metrics"][m][arm]["sd"]
            # P(Δ>0) = Φ(μ/σ) = 0.80  =>  μ = 0.8416 σ
            implied[f"{m}|{arm}"] = round(0.8416 * sdd, 2)
    out["criterion_80pct_positive_implies_true_effect"] = {
        "note": "判据『至少 80% 配对种子为正』要求真实效应 ≥ 0.84σ；与『均值≥1 点』并不矛盾，但 1 点门槛远松于 80% 门槛，"
                "实际约束是后者。下表是把 80% 门槛换算成所需真实效应（百分点）。",
        "required_true_effect_points": implied,
    }

    # 每条录音的贡献集中度（泛化判据）：B0 在 val 各录音上的 AP50
    rec_ap = {}
    for arm in ARMS:
        for s in SEEDS:
            rec_ap[(arm, s)] = per[f"{arm}-seed{s}"]["per_recording_AP50"]
    recs = sorted(rec_ap[("b0-sonar", 0)].keys())
    b0_mean_by_rec = {r: round(mean([rec_ap[("b0-sonar", s)][r] * 100 for s in SEEDS]), 1) for r in recs}
    out["b0_per_recording_mean_AP50"] = b0_mean_by_rec

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
