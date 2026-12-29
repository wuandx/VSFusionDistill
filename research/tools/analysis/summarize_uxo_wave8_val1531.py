"""Summarize Wave 8A (UXO-Wave8-SF-DQE-Pilot) 3-seed Val1531 results & Go/No-Go gate verdict.

Strictly read-only on Val1531 (test_content_read = False).
Compares:
  1. w8-b0-sfdqe-nogconf vs wave1/w1-1-nogconf  (Target A: g_vis standalone OOD rejection)
  2. w8-sonaraug-sfdqe   vs wave2-sonaraug-lite (Target B: main-line non-degradation & OOD safety)
  3. w8-b0-sfdqe         vs 8seed-b8 B0+DA-BLOG (Table 5 alignment vs spatial-only DQE-v2)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
RUN_ROOT = ROOT / "runs/uxo-sonar-regime-fusion-lite"
W8_ROOT = RUN_ROOT / "wave8-sf-dqe-pilot"
SEEDS = (0, 1, 2)
LEVELS_10 = ("d0", "d1", "d2", "d3", "d4", "dinf", "cast", "ood_d5_veil", "ood_marine_snow", "ood_mud_occlude")


def read_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def paired_stats(vals_a: List[float], vals_b: List[float]) -> Dict[str, Any]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    d = a - b
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    t_crit = 4.302652729911275  # df=2, 95% two-sided
    half = t_crit * sd_d / math.sqrt(len(d)) if len(d) > 1 else 0.0
    return {
        "a_mean": float(np.mean(a)),
        "b_mean": float(np.mean(b)),
        "delta_mean": mean_d,
        "delta_sd": sd_d,
        "ci95": [mean_d - half, mean_d + half],
        "per_seed_delta": [float(x) for x in d],
        "pos_count": int(np.sum(d > 0)),
        "neg_count": int(np.sum(d < 0)),
    }


def load_arm_levels(paths: Dict[int, Path]) -> Dict[int, Dict[str, Any]]:
    out = {}
    for s, p in paths.items():
        st = read_json(p)
        assert st.get("updates") == 3620, f"Incomplete run: {p}"
        assert st.get("test_content_read") is False
        out[s] = st
    return out


def agg_arm(statuses: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    per_lv: Dict[str, Any] = {}
    for lv in LEVELS_10:
        ap50 = [statuses[s]["val_history"]["20"]["levels"][lv]["AP50"] * 100.0 for s in SEEDS]
        map_ = [statuses[s]["val_history"]["20"]["levels"][lv]["mAP"] * 100.0 for s in SEEDS]
        ge = [statuses[s]["val_history"]["20"]["levels"][lv]["gate_mean"] for s in SEEDS]
        entry: Dict[str, Any] = {
            "AP50_mean": float(np.mean(ap50)),
            "AP50_std": float(np.std(ap50, ddof=1)),
            "AP50_per_seed": ap50,
            "mAP_mean": float(np.mean(map_)),
            "mAP_std": float(np.std(map_, ddof=1)),
            "gate_mean": float(np.mean(ge)),
            "gate_per_seed": ge,
            "gate_max_seed": float(np.max(ge)),
        }
        if "gvis_mean" in statuses[0]["val_history"]["20"]["levels"][lv]:
            gv = [statuses[s]["val_history"]["20"]["levels"][lv]["gvis_mean"] for s in SEEDS]
            gv_max = [statuses[s]["val_history"]["20"]["levels"][lv]["gvis_max"] for s in SEEDS]
            entry["gvis_mean"] = float(np.mean(gv))
            entry["gvis_per_seed"] = gv
            entry["gvis_max_frame_per_seed"] = gv_max
        per_lv[lv] = entry
    return {
        "levels": per_lv,
        "trainable_params": statuses[0].get("trainable_params"),
        "learned_beta_mean": float(np.mean([statuses[s]["learned_beta"] for s in SEEDS])),
        "fps_mean": (
            float(np.mean([statuses[s]["latency_rtx5090"]["fps"] for s in SEEDS]))
            if "latency_rtx5090" in statuses[0]
            else None
        ),
    }


def main() -> None:
    w8_nogconf = load_arm_levels({s: W8_ROOT / f"w8-b0-sfdqe-nogconf/seed{s}/status.json" for s in SEEDS})
    w8_sa = load_arm_levels({s: W8_ROOT / f"w8-sonaraug-sfdqe/seed{s}/status.json" for s in SEEDS})
    w8_b0 = load_arm_levels({s: W8_ROOT / f"w8-b0-sfdqe/seed{s}/status.json" for s in SEEDS})

    ref_nogconf = load_arm_levels({s: RUN_ROOT / f"wave1/w1-1-nogconf/seed{s}/status.json" for s in SEEDS})
    ref_sa = load_arm_levels({s: RUN_ROOT / f"wave2-sonaraug-lite/b0-sonaraug-seed{s}/status.json" for s in SEEDS})
    ref_b0 = load_arm_levels({s: RUN_ROOT / f"8seed-b8/b0-sonar-seed{s}/status.json" for s in SEEDS})

    arms = {
        "w8_b0_sfdqe_nogconf": agg_arm(w8_nogconf),
        "ref_w1_1_nogconf": agg_arm(ref_nogconf),
        "w8_sonaraug_sfdqe": agg_arm(w8_sa),
        "ref_wave2_sonaraug_lite": agg_arm(ref_sa),
        "w8_b0_sfdqe": agg_arm(w8_b0),
        "ref_8seed_b0_dablog": agg_arm(ref_b0),
    }

    # Gate A: Mechanism improvement (w8-b0-sfdqe-nogconf vs w1-1-nogconf)
    ng_w8 = arms["w8_b0_sfdqe_nogconf"]["levels"]
    ng_ref = arms["ref_w1_1_nogconf"]["levels"]
    gate_a_snow_lt_0008 = ng_w8["ood_marine_snow"]["gate_mean"] < 0.0080
    gate_a_snow_3of3 = all(
        ng_w8["ood_marine_snow"]["gate_per_seed"][i] < ng_ref["ood_marine_snow"]["gate_per_seed"][i]
        for i in range(3)
    )
    gate_a_snow_max_lt_0015 = ng_w8["ood_marine_snow"]["gate_max_seed"] < 0.015
    gate_a_d5_mud_lt_0010 = (
        ng_w8["ood_d5_veil"]["gate_mean"] < 0.010 and ng_w8["ood_mud_occlude"]["gate_mean"] < 0.010
    )
    gate_a_d0_ok = (ng_w8["d0"]["AP50_mean"] - ng_ref["d0"]["AP50_mean"]) >= -0.50
    gate_a_passed = all([
        gate_a_snow_lt_0008, gate_a_snow_3of3, gate_a_snow_max_lt_0015, gate_a_d5_mud_lt_0010, gate_a_d0_ok
    ])

    # Gate B: Main-line non-degradation (w8-sonaraug-sfdqe vs wave2-sonaraug-lite)
    sa_w8 = arms["w8_sonaraug_sfdqe"]["levels"]
    sa_ref = arms["ref_wave2_sonaraug_lite"]["levels"]
    d0_delta_sa = sa_w8["d0"]["AP50_mean"] - sa_ref["d0"]["AP50_mean"]
    cast_delta_sa = sa_w8["cast"]["AP50_mean"] - sa_ref["cast"]["AP50_mean"]
    ap50_seq = [sa_w8[lv]["AP50_mean"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")]
    gate_b_d0_cast_ok = (d0_delta_sa >= -0.30) and (cast_delta_sa >= -0.30)
    gate_b_mono = all(ap50_seq[i] > ap50_seq[i + 1] for i in range(len(ap50_seq) - 1))
    gate_b_cast_inv = abs(sa_w8["cast"]["gate_mean"] - sa_w8["d0"]["gate_mean"]) <= 0.010
    gate_b_ood_gate_ok = all(sa_w8[lv]["gate_mean"] < 0.008 for lv in ("ood_d5_veil", "ood_marine_snow", "ood_mud_occlude"))
    gate_b_ood_drop_ok = all(
        (sa_w8[lv]["AP50_mean"] - sa_w8["dinf"]["AP50_mean"]) >= -0.05
        for lv in ("ood_d5_veil", "ood_marine_snow", "ood_mud_occlude")
    )
    fps_ok = (arms["w8_sonaraug_sfdqe"]["fps_mean"] or 0.0) >= 30.0
    gate_b_passed = all([gate_b_d0_cast_ok, gate_b_mono, gate_b_cast_inv, gate_b_ood_gate_ok, gate_b_ood_drop_ok, fps_ok])

    verdict = "GO" if (gate_a_passed and gate_b_passed) else "NO-GO"

    summary = {
        "experiment": "UXO-Wave8-SF-DQE-Pilot",
        "test_content_read": False,
        "verdict": verdict,
        "gates": {
            "gate_a_mechanism": {
                "passed": gate_a_passed,
                "snow_gate_mean_lt_0008": gate_a_snow_lt_0008,
                "snow_3of3_lower_than_w1_1": gate_a_snow_3of3,
                "snow_max_seed_lt_0015": gate_a_snow_max_lt_0015,
                "d5_and_mud_lt_0010": gate_a_d5_mud_lt_0010,
                "d0_ap50_delta_ge_neg050": gate_a_d0_ok,
                "snow_gate_paired": paired_stats(
                    ng_w8["ood_marine_snow"]["gate_per_seed"],
                    ng_ref["ood_marine_snow"]["gate_per_seed"],
                ),
                "mud_gate_paired": paired_stats(
                    ng_w8["ood_mud_occlude"]["gate_per_seed"],
                    ng_ref["ood_mud_occlude"]["gate_per_seed"],
                ),
                "d5_gate_paired": paired_stats(
                    ng_w8["ood_d5_veil"]["gate_per_seed"],
                    ng_ref["ood_d5_veil"]["gate_per_seed"],
                ),
            },
            "gate_b_mainline": {
                "passed": gate_b_passed,
                "d0_ap50_delta": round(d0_delta_sa, 4),
                "cast_ap50_delta": round(cast_delta_sa, 4),
                "d0_cast_ok": gate_b_d0_cast_ok,
                "strictly_monotonic_6lv": gate_b_mono,
                "cast_gate_invariance_ok": gate_b_cast_inv,
                "ood_gates_lt_0008": gate_b_ood_gate_ok,
                "ood_drop_le_005pp": gate_b_ood_drop_ok,
                "fps_ge_30": fps_ok,
                "d0_ap50_paired": paired_stats(sa_w8["d0"]["AP50_per_seed"], sa_ref["d0"]["AP50_per_seed"]),
            },
        },
        "arms": arms,
    }
    out_path = W8_ROOT / "wave8_val1531_3seed_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({"verdict": verdict, "gates": summary["gates"]}, indent=2, ensure_ascii=False))
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
