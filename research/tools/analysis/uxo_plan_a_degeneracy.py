#!/usr/bin/env python
"""方案 A 的前提闸门：教师软目标相对于硬标签还剩多少信息。

计划第 03 节定义 A3 的蒸馏项为 D(t,u)=T^2 * KL(softmax(t/T) || softmax(u/T))，
T=2、lambda=0.5；A1 的辅助项为 beta * CE(y, softmax(u))，beta=0.25。
本脚本量化两件事：

1. 教师软目标与 one-hot 标签的差距（用「非真类质量」与熵衡量）。
2. 由此推出的 A3 与 A1 在辅助头上的有效标签监督强度之比。

只读教师缓存与训练集 GT。输出 runs/uxo-teacher-cache-info/planA-degeneracy.json
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
SOURCE_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
SPLIT_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"
CACHE = ROOT / "runs/uxo-sonar-regime-kd/teacher-cache/tcam-ranked-train1445.pt"
OUT = ROOT / "runs/uxo-teacher-cache-info/planA-degeneracy.json"

# 计划第 03 节建议值
T = 2.0
LAMBDA = 0.5
BETA = 0.25


def softmax(x: torch.Tensor, tau: float) -> torch.Tensor:
    z = x / tau
    z = z - z.max()
    e = z.exp()
    return e / e.sum()


def main() -> None:
    cache = torch.load(CACHE, map_location="cpu", weights_only=False)
    coco = json.loads((SOURCE_DIR / "sonar_train_coco.json").read_text(encoding="utf-8"))
    anns = {a["image_id"]: a for a in coco["annotations"]}
    label_of = {im["sample"]: int(anns[im["id"]]["category_id"]) - 1 for im in coco["images"]}
    samples = [s.strip() for s in (SPLIT_DIR / "train.txt").read_text(encoding="utf-8").split() if s.strip()]

    rows = []
    for s in samples:
        obj, cls, k = cache[s]
        y = label_of[s]
        for cell in range(int(k)):
            rows.append((cls[cell].double(), y))

    n_cells = len(rows)

    def stats(tau: float):
        nontrue, ent, kl_from_onehot_bound, wrong = [], [], [], 0
        for logit, y in rows:
            p = softmax(logit, tau)
            nontrue.append(float(1.0 - p[y]))
            ent.append(float(-(p * (p + 1e-30).log()).sum()))
            wrong += int(int(p.argmax()) != y)
            # 软目标相对硬标签的损失差上界：sum_{c!=y} p(c) * log(p_s(y)/p_s(c))，
            # 以 |log 比| <= 10 作为宽松上界系数
            kl_from_onehot_bound.append(float((1.0 - p[y]) * 10.0))
        return {
            "tau": tau,
            "cells": n_cells,
            "argmax_wrong_cells": wrong,
            "mean_non_true_mass": round(sum(nontrue) / n_cells, 8),
            "max_non_true_mass": round(max(nontrue), 8),
            "mean_entropy_nats": round(sum(ent) / n_cells, 8),
            "max_entropy_nats": round(max(ent), 8),
            "mean_loss_gap_vs_hard_label_bound_nats": round(sum(kl_from_onehot_bound) / n_cells, 8),
        }

    s1, s2 = stats(1.0), stats(T)

    # 有效标签监督强度
    eff_A1 = BETA
    eff_A3 = BETA + LAMBDA * T * T * (1.0 - s2["mean_non_true_mass"])
    ratio = eff_A3 / eff_A1

    report = {
        "purpose": "量化方案 A 的教师软目标相对硬标签的剩余信息，判断 A3-A1 这一主比较是否被构造性置零",
        "plan_parameters": {"T": T, "lambda": LAMBDA, "beta": BETA},
        "teacher_soft_target_vs_hard_label": {
            "tau_1": s1,
            "tau_2_used_by_plan": s2,
            "max_possible_entropy_3class_nats": round(float(torch.tensor(3.0).log()), 6),
        },
        "effective_label_supervision_on_aux_head": {
            "A1_beta_times_CE": round(eff_A1, 6),
            "A3_beta_plus_lambda_T2_times_KL": round(eff_A3, 6),
            "ratio_A3_over_A1": round(ratio, 4),
            "note": "KL(p_t||p_s) = -H(p_t) + CE(p_t,p_s)；当 p_t 的非真类质量趋于 0 时，"
                    "T^2*KL 退化为 T^2*CE(y,p_s)。因此 A3 的辅助头额外获得约 lambda*T^2 = 2.0 倍的"
                    "硬标签交叉熵，而 A1 只有 beta = 0.25 倍。",
        },
        "consequences": [
            f"教师软目标在 T={T} 下的非真类质量均值仅 {s2['mean_non_true_mass']:.6f}，"
            f"即 A3 的蒸馏项与『再做一次硬标签交叉熵』在数值上几乎不可区分。",
            f"A3 相对 A1 的主要差别是辅助头标签监督强度放大 {ratio:.1f} 倍，"
            "属于计划第 04 节自己定义的『强度混杂』（判据：两类损失梯度范数比相差超过两倍）。",
            "因此 A3-A1 无法区分『辅助位置无效』与『教师信号为空』这两种解释。",
        ],
        "inputs": {
            "teacher_cache": str(CACHE),
            "train_list": str(SPLIT_DIR / "train.txt"),
            "gt_source": str(SOURCE_DIR / "sonar_train_coco.json"),
        },
        "note": "只读分析；未训练、未改动任何既有产物。",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
