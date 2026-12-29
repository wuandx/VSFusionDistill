#!/usr/bin/env python
"""量化教师响应缓存里「超出标注」的信息量。

目的：回答一个前置问题——光学教师提供给声呐学生的监督，有多少是学生自己的
标注里没有的？这决定「可迁移知识分解」（方案二）是否有可分解的对象。

只读教师缓存与训练集 GT，不训练、不改任何既有产物。
输出 runs/uxo-teacher-cache-info/teacher-cache-information.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
SOURCE_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
SPLIT_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"
CACHE = ROOT / "runs/uxo-sonar-regime-kd/teacher-cache/tcam-ranked-train1445.pt"
OUT = ROOT / "runs/uxo-teacher-cache-info/teacher-cache-information.json"

CLASS_NAMES = ["100lbs_aircraft_bomb", "mortar_shell", "incindiary_grenade"]


def softmax(x: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    z = x / tau
    z = z - z.max()
    e = z.exp()
    return e / e.sum()


def main() -> None:
    cache = torch.load(CACHE, map_location="cpu", weights_only=False)

    # 训练集 GT（声呐侧与相机侧同标签，脚本里有 assert）
    coco = json.loads((SOURCE_DIR / "sonar_train_coco.json").read_text(encoding="utf-8"))
    anns = {a["image_id"]: a for a in coco["annotations"]}
    label_of = {im["sample"]: int(anns[im["id"]]["category_id"]) - 1 for im in coco["images"]}
    train_samples = [
        s.strip() for s in (SPLIT_DIR / "train.txt").read_text(encoding="utf-8").split() if s.strip()
    ]

    n_cells = []
    top1_agree = 0
    entropy_t1, entropy_t2 = [], []
    margin_top12 = []
    obj_probs, obj_min = [], []
    per_class_vec = {c: [] for c in range(3)}
    cls_top1_vec = []
    cls_top1_label = []
    cells_per_frame_nonempty = 0

    for sample in train_samples:
        obj, cls, k = cache[sample]
        n_cells.append(int(k))
        obj = obj.double()
        cls = cls.double()
        lab = label_of[sample]

        # top-1 格的类别预测 vs GT
        pred = int(cls[0].argmax())
        top1_agree += int(pred == lab)

        p1 = softmax(cls[0], 1.0)
        p2 = softmax(cls[0], 2.0)
        entropy_t1.append(float(-(p1 * (p1 + 1e-12).log()).sum()))
        entropy_t2.append(float(-(p2 * (p2 + 1e-12).log()).sum()))
        srt = cls[0].sort(descending=True).values
        margin_top12.append(float(srt[0] - srt[1]))

        pr = obj.sigmoid()
        obj_probs.append(float(pr.mean()))
        obj_min.append(float(pr.min()))

        cls_top1_vec.append(cls[0].tolist())
        cls_top1_label.append(lab)
        per_class_vec[lab].append(cls[0].tolist())
        cells_per_frame_nonempty += int(k > 0)

    n = len(train_samples)
    # 类别可解释方差占比：top-1 格类别 logit 向量的总方差里，有多少由标签解释
    V = torch.tensor(cls_top1_vec, dtype=torch.float64)
    grand = V.mean(0)
    tot_ss = float(((V - grand) ** 2).sum())
    between_ss = 0.0
    within_ss = 0.0
    class_means = {}
    for c in range(3):
        idx = [i for i, l in enumerate(cls_top1_label) if l == c]
        sub = V[idx]
        mu = sub.mean(0)
        class_means[CLASS_NAMES[c]] = [round(float(v), 4) for v in mu]
        between_ss += len(idx) * float(((mu - grand) ** 2).sum())
        within_ss += float(((sub - mu) ** 2).sum())

    # 每帧内 9 个格的类别 logit 是否一致（是否只是同一个物体的 9 个锚框）
    within_frame_cls_spread = []
    for sample in train_samples[:400]:
        obj, cls, k = cache[sample]
        cls = cls.double()
        within_frame_cls_spread.append(float(cls.std(0).mean()))

    report = {
        "purpose": "量化教师缓存中超出训练集标注的信息量，作为评估「可迁移知识分解」是否有可分解对象的前置证据",
        "frames": n,
        "cells_per_frame": {
            "min": min(n_cells),
            "max": max(n_cells),
            "mean": round(sum(n_cells) / n, 4),
            "frames_with_zero_cells": int(sum(1 for c in n_cells if c == 0)),
        },
        "class_signal": {
            "top1_matches_gt_label_frames": int(top1_agree),
            "top1_matches_gt_label_rate": round(top1_agree / n, 6),
            "mean_softmax_entropy_tau1": round(sum(entropy_t1) / n, 6),
            "max_possible_entropy_3class": round(math.log(3), 6),
            "mean_softmax_entropy_tau2": round(sum(entropy_t2) / n, 6),
            "mean_top1_minus_top2_logit_margin": round(sum(margin_top12) / n, 4),
            "min_top1_minus_top2_logit_margin": round(min(margin_top12), 4),
            "top1_class_logit_mean_by_gt_class": class_means,
            "variance_explained_by_label": round(between_ss / tot_ss, 6),
            "within_class_variance_fraction": round(within_ss / tot_ss, 6),
        },
        "objectness_signal": {
            "mean_sigmoid_over_cells": round(sum(obj_probs) / n, 6),
            "mean_min_sigmoid_over_cells": round(sum(obj_min) / n, 6),
        },
        "within_frame": {
            "mean_std_of_class_logits_across_cells_first400": round(
                sum(within_frame_cls_spread) / len(within_frame_cls_spread), 6
            ),
        },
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
    sys.exit(main())
