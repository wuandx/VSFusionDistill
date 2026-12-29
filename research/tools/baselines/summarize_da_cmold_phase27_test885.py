"""Aggregate the recorded phase-2.7 Test885 scores into a 3-seed summary.

Reads runs/da-cmold-phase27/seed-{0,1,2}/test885/completion.json (written once by
score_da_cmold_phase27_test885.py) and writes runs/da-cmold-phase27/test885_summary.json.
Aggregation only: no inference, no recomputation, no overwrite of a recorded score.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
OUT_ROOT = ROOT / "runs/da-cmold-phase27"
SEEDS = (0, 1, 2)
KEYS = ("mAP", "AP50", "AP75")
CLASSES = ("100lbs_aircraft_bomb", "mortar_shell", "incindiary_grenade")


def mean_std(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)), "per_seed": [float(v) for v in arr]}


def main() -> None:
    per_seed: Dict[str, Any] = {}
    pooled: Dict[str, Dict[str, List[float]]] = {"b0": {k: [] for k in KEYS}, "lite": {k: [] for k in KEYS}}
    deltas: Dict[str, List[float]] = {k: [] for k in KEYS}
    gates: List[float] = []
    per_class: Dict[str, Dict[str, List[float]]] = {
        arm: {name: [] for name in CLASSES} for arm in ("b0", "lite")
    }
    per_recording: Dict[str, Dict[str, List[float]]] = {}

    for seed in SEEDS:
        seed_dir = OUT_ROOT / f"seed-{seed}/test885"
        completion = json.loads((seed_dir / "completion.json").read_text(encoding="utf-8"))
        assert completion["seed"] == seed
        entry: Dict[str, Any] = {"gate": completion["test885"]["lite_gate"]}
        for arm in ("b0", "lite"):
            metrics = json.loads((seed_dir / arm / "metrics.json").read_text(encoding="utf-8"))
            assert metrics["counts"]["images"] == metrics["counts"]["gt"] == 885
            entry[arm] = {k: metrics["pooled"][k] for k in KEYS}
            for k in KEYS:
                pooled[arm][k].append(metrics["pooled"][k])
            for name in CLASSES:
                per_class[arm][name].append(metrics["per_class"][name]["mAP"])
            for rec, values in metrics["per_recording"].items():
                per_recording.setdefault(rec, {k: [] for k in KEYS})
                for k in KEYS:
                    per_recording[rec][k].append(values[k])
        for k in KEYS:
            deltas[k].append(completion["test885"]["lite_minus_b0"][k])
        gates.append(completion["test885"]["lite_gate"]["mean"])
        per_seed[str(seed)] = entry

    summary = {
        "protocol": "Train2655/Val885 selection, frozen 6:2:2 Test885, d0 only, one inference per image",
        "seeds": list(SEEDS),
        "std_convention": "sample standard deviation (ddof=1) over 3 seeds",
        "test_content_read": True,
        "viewed": "Test885 was scored once per completed model; scores are recorded and not used for selection",
        "aggregated": {
            "b0": {k: mean_std(pooled["b0"][k]) for k in KEYS},
            "lite": {k: mean_std(pooled["lite"][k]) for k in KEYS},
            "lite_minus_b0": {k: mean_std(deltas[k]) for k in KEYS},
            "lite_gate_mean": mean_std(gates),
            "per_class_mAP": {
                arm: {name: mean_std(values) for name, values in per_class[arm].items()} for arm in ("b0", "lite")
            },
            "per_recording_mAP": {
                rec: {k: mean_std(values[k]) for k in KEYS} for rec, values in sorted(per_recording.items())
            },
        },
        "per_seed": per_seed,
    }
    out = OUT_ROOT / "test885_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    agg = summary["aggregated"]
    print(json.dumps({
        "b0_mAP": round(100 * agg["b0"]["mAP"]["mean"], 2),
        "lite_mAP": round(100 * agg["lite"]["mAP"]["mean"], 2),
        "delta_mAP": round(100 * agg["lite_minus_b0"]["mAP"]["mean"], 2),
        "delta_AP50": round(100 * agg["lite_minus_b0"]["AP50"]["mean"], 2),
        "delta_AP75": round(100 * agg["lite_minus_b0"]["AP75"]["mean"], 2),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
