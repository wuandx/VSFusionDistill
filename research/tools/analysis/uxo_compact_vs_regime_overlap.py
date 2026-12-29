#!/usr/bin/env python
"""核实 sonar/camera_compact_trainval 与 recording-pairs-sonar-regime-20261212 的样本重叠与录音分布。

只读分析。输出 runs/uxo-teacher-cache-info/compact-vs-regime-overlap.json
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
SPLIT_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"
OUT = ROOT / "runs/uxo-teacher-cache-info/compact-vs-regime-overlap.json"


def read_list(p: Path) -> set[str]:
    return {s.strip() for s in p.read_text(encoding="utf-8").split() if s.strip()}


def main() -> None:
    son_tr = json.loads((ROOT / "DataSet/sonar_compact_trainval/sonar-train-coco.json").read_text(encoding="utf-8"))
    son_va = json.loads((ROOT / "DataSet/sonar_compact_trainval/sonar-val-coco.json").read_text(encoding="utf-8"))
    cam_tr = json.loads((ROOT / "DataSet/camera_compact_trainval/camera-train-coco.json").read_text(encoding="utf-8"))

    # 两侧是否同一批 sample
    s_tr = {im["sample"] for im in son_tr["images"]}
    s_va = {im["sample"] for im in son_va["images"]}
    c_tr = {im["sample"] for im in cam_tr["images"]}
    c_va = {im["sample"] for im in json.loads(
        (ROOT / "DataSet/camera_compact_trainval/camera-val-coco.json").read_text(encoding="utf-8")
    )["images"]}

    compact_all = s_tr | s_va

    regime_train = read_list(SPLIT_DIR / "train.txt")
    regime_val = read_list(SPLIT_DIR / "val.txt")
    # test 清单不读（硬规矩 7）；只统计 compact 里属于 train/val 录音的样本
    son_ann = {a["image_id"]: a for a in son_tr["annotations"]}
    rec_of = {im["sample"]: im["recording"] for im in son_tr["images"]}

    # compact_train 里属于 regime train 录音 / val 录音的样本数
    import csv
    rows = list(csv.DictReader((SPLIT_DIR / "recordings.csv").open(encoding="utf-8-sig")))
    role_of = {r["recording"]: r["role"] for r in rows}

    compact_tr_by_role = Counter(role_of.get(rec_of[s], "UNKNOWN") for s in s_tr)
    compact_va_by_role = Counter(role_of.get(
        {im["sample"]: im["recording"] for im in son_va["images"]}[s], "UNKNOWN") for s in s_va)

    # 关键：compact_train 中属于 regime-train 录音的样本，在 regime train.txt 里已用了多少
    by_rec_compact = Counter(rec_of[s] for s in s_tr)
    by_rec_regime_train = Counter()
    for s in regime_train:
        # sample id 形如 2023-09-20_175000_0135
        by_rec_regime_train[".".join(s.split("_")[:3])] += 1

    per_rec = {}
    for rec, n_compact in by_rec_compact.items():
        role = role_of.get(rec, "UNKNOWN")
        per_rec[rec] = {
            "role_in_regime_split": role,
            "compact_train_samples": n_compact,
            "regime_train_samples": by_rec_regime_train.get(rec, 0),
            "unused_extra": n_compact - by_rec_regime_train.get(rec, 0) if role == "train" else None,
        }

    extra_total = sum(v["unused_extra"] or 0 for v in per_rec.values() if v["role_in_regime_split"] == "train")

    report = {
        "purpose": "核实 compact_trainval 包与 regime 划分的样本重叠，判断是否有更多未使用的配对可用",
        "compact_trainval": {
            "sonar_train_images": len(son_tr["images"]),
            "sonar_val_images": len(son_va["images"]),
            "camera_train_images": len(cam_tr["images"]),
            "camera_val_images": len(c_va),
            "sonar_camera_train_sample_identical": s_tr == c_tr,
            "sonar_camera_val_sample_identical": s_va == c_va,
            "train_val_overlap": len(s_tr & s_va),
        },
        "regime_split": {
            "train_samples": len(regime_train),
            "val_samples": len(regime_val),
            "test_list_read": False,
        },
        "overlap": {
            "compact_train_in_regime_train": len(s_tr & regime_train),
            "compact_train_in_regime_val": len(s_tr & regime_val),
            "compact_train_in_regime_test_list": "not_read",
            "regime_train_not_in_compact_train": len(regime_train - s_tr),
            "regime_val_in_compact_val": len(s_va & regime_val),
        },
        "compact_train_by_regime_role": dict(compact_tr_by_role),
        "compact_val_by_regime_role": dict(compact_va_by_role),
        "extra_unused_train_samples_in_train_recordings": extra_total,
        "per_recording": per_rec,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
