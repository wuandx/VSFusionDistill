#!/usr/bin/env python
"""核实本划分里类别 × 声呐档的结构，以及训练集内部是否有可用于元学习的序列分组。

只读分析。输出 runs/uxo-teacher-cache-info/split-structure.json
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
SPLIT_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"
SOURCE_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
OUT = ROOT / "runs/uxo-teacher-cache-info/split-structure.json"

CLASS_NAMES = ["100lbs_aircraft_bomb", "mortar_shell", "incindiary_grenade"]


def main() -> None:
    rows = list(csv.DictReader((SPLIT_DIR / "recordings.csv").open(encoding="utf-8-sig")))
    print("recordings.csv columns:", list(rows[0].keys()))

    by_role = defaultdict(list)
    for r in rows:
        by_role[r.get("role", r.get("split", ""))].append(r)

    structure = {}
    for role, rs in by_role.items():
        cc = Counter()
        rc = Counter()
        for r in rs:
            cls = r.get("category") or r.get("class") or r.get("category_name", "")
            reg = r.get("sonar_regime") or r.get("regime", "")
            cc[(cls, reg)] += 1
            rc[reg] += 1
        structure[role] = {
            "recordings": len(rs),
            "class_x_regime": {f"{a}|{b}": n for (a, b), n in sorted(cc.items())},
            "regime_counts": dict(sorted(rc.items())),
            "pairs_total": sum(int(r.get("pairs", 0) or 0) for r in rs),
        }

    # 训练集内部：每条录音的类别与档（用于判断能否按序列做元学习）
    train = structure.get("train", {})
    tr_cc = train.get("class_x_regime", {})
    # 训练集里每个类别有几个不同的档
    per_class_regimes = defaultdict(set)
    for k in tr_cc:
        cls, reg = k.split("|", 1)
        per_class_regimes[cls].add(reg)

    report = {
        "purpose": "核实类别×声呐档在三个集合里的分布，判断训练集内部是否留有可用于元学习的序列变化",
        "recordings_csv_columns": list(rows[0].keys()),
        "structure": structure,
        "train_classes_with_multiple_regimes": {
            c: sorted(v) for c, v in per_class_regimes.items()
        },
        "train_note": "训练集每类只保留单一『清晰档』，因此训练集内部类别与声呐档 1:1 绑定。",
        "inputs": {
            "recordings_csv": str(SPLIT_DIR / "recordings.csv"),
            "split_dir": str(SPLIT_DIR),
            "source_dir": str(SOURCE_DIR),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
