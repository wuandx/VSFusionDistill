"""Summarize 8-seed Val1531 results for Wave 2C (B0-SonarAug + B0-SonarAug + DA-CMOLD-Lite)
and compare against 8seed-b8 (B0 + B0 + DA-CMOLD-Lite) with df=7 paired t-tests.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
T975_DF7 = 2.3646242515927844
SEEDS = tuple(range(8))
CONDITIONS = (
    "d0",
    "d1",
    "d2",
    "d3",
    "d4",
    "dinf",
    "cast",
    "ood_d5_veil",
    "ood_marine_snow",
    "ood_mud_occlude",
)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def paired(xs: List[float], ys: List[float]) -> Dict[str, Any]:
    diffs = np.array(xs, dtype=np.float64) - np.array(ys, dtype=np.float64)
    m = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    hw = T975_DF7 * sd / math.sqrt(len(diffs))
    return {
        "n": len(diffs),
        "mean": round(m, 4),
        "sd": round(sd, 4),
        "ci95": [round(m - hw, 4), round(m + hw, 4)],
        "pos_count": int(np.sum(diffs > 0)),
        "per_seed": [round(float(x), 4) for x in diffs],
    }


def main() -> None:
    run_root = ROOT / "runs/uxo-sonar-regime-fusion-lite"
    w2_dir = run_root / "wave2/b0-sonaraug"
    lite_dir = run_root / "wave2-sonaraug-lite"
    b8_dir = run_root / "8seed-b8"

    # 1. Verify all 8 B0-SonarAug + 8 B0-SonarAug+Lite checkpoints
    w2_ap50, w2_map = [], []
    lite_levels: Dict[str, List[Dict[str, float]]] = {c: [] for c in CONDITIONS}
    betas = []

    for s in SEEDS:
        st_w2 = json.loads((w2_dir / f"seed{s}/status.json").read_text())
        ck_w2 = w2_dir / f"seed{s}/raw_epoch_9050steps.pth"
        assert st_w2["updates"] == 9050
        assert st_w2["new_test_read"] is False
        assert sha256(ck_w2) == st_w2["raw_sha256"], f"w2 sha mismatch seed{s}"
        w2_ap50.append(st_w2["final_pooled"]["AP50"] * 100.0)
        w2_map.append(st_w2["final_pooled"]["mAP"] * 100.0)

        st_l = json.loads((lite_dir / f"b0-sonaraug-seed{s}/status.json").read_text())
        ck_l = lite_dir / f"b0-sonaraug-seed{s}/raw_epoch_20.pth"
        assert st_l["updates"] == 3620
        assert st_l["test_content_read"] is False
        assert sha256(ck_l) == st_l["raw_sha256"], f"lite sha mismatch seed{s}"
        betas.append(float(st_l["learned_beta"]))
        lv = st_l["final_val1531"]["levels"]
        for c in CONDITIONS:
            lite_levels[c].append({
                "AP50": lv[c]["AP50"] * 100.0,
                "mAP": lv[c]["mAP"] * 100.0,
                "AP75": lv[c]["AP75"] * 100.0,
                "gate_mean": float(lv[c]["gate_mean"]),
            })

    # Load 8seed-b8 B0 + Lite for paired comparison
    b8_b0_d0_ap50, b8_b0_dinf_ap50 = [], []
    b8_b0_d0_map, b8_b0_dinf_map = [], []
    for s in SEEDS:
        st_b8 = json.loads((b8_dir / f"b0-sonar-seed{s}/status.json").read_text())
        lv8 = st_b8["final_val1531"]["levels"]
        b8_b0_d0_ap50.append(lv8["d0"]["AP50"] * 100.0)
        b8_b0_dinf_ap50.append(lv8["dinf"]["AP50"] * 100.0)
        b8_b0_d0_map.append(lv8["d0"]["mAP"] * 100.0)
        b8_b0_dinf_map.append(lv8["dinf"]["mAP"] * 100.0)

    print("=== Wave 2C Val1531 8-seed Summary (AP50 / mAP %) ===")
    print(f"learned_beta: {np.mean(betas):.3f} +- {np.std(betas, ddof=1):.3f}")
    print(f"B0-SonarAug (raw): AP50={np.mean(w2_ap50):.2f} +- {np.std(w2_ap50, ddof=1):.2f} | mAP={np.mean(w2_map):.2f} +- {np.std(w2_map, ddof=1):.2f}")

    cond_summary = {}
    for c in CONDITIONS:
        ap50 = [x["AP50"] for x in lite_levels[c]]
        mp = [x["mAP"] for x in lite_levels[c]]
        gm = [x["gate_mean"] for x in lite_levels[c]]
        cond_summary[c] = {
            "AP50_mean": round(float(np.mean(ap50)), 4),
            "AP50_sd": round(float(np.std(ap50, ddof=1)), 4),
            "mAP_mean": round(float(np.mean(mp)), 4),
            "mAP_sd": round(float(np.std(mp, ddof=1)), 4),
            "gate_mean": round(float(np.mean(gm)), 6),
        }
        print(f"  {c:16s}: AP50={np.mean(ap50):6.2f} +- {np.std(ap50, ddof=1):5.2f} | mAP={np.mean(mp):6.2f} +- {np.std(mp, ddof=1):5.2f} | gate={np.mean(gm):.4f}")

    lite_d0_ap50 = [x["AP50"] for x in lite_levels["d0"]]
    lite_dinf_ap50 = [x["AP50"] for x in lite_levels["dinf"]]
    lite_d0_map = [x["mAP"] for x in lite_levels["d0"]]
    lite_dinf_map = [x["mAP"] for x in lite_levels["dinf"]]

    comparisons = {
        "B0_SonarAug_dinf_vs_old_B0_AP50": paired(lite_dinf_ap50, b8_b0_dinf_ap50),
        "B0_SonarAug_Lite_d0_vs_dinf_AP50": paired(lite_d0_ap50, lite_dinf_ap50),
        "B0_SonarAug_Lite_d0_vs_dinf_mAP": paired(lite_d0_map, lite_dinf_map),
        "B0_SonarAug_Lite_d0_vs_old_B0_Lite_d0_AP50": paired(lite_d0_ap50, b8_b0_d0_ap50),
        "B0_SonarAug_Lite_d0_vs_old_B0_Lite_d0_mAP": paired(lite_d0_map, b8_b0_d0_map),
        "B0_SonarAug_Lite_d0_vs_old_B0_dinf_AP50": paired(lite_d0_ap50, b8_b0_dinf_ap50),
    }

    print("\n=== Paired Comparisons (df=7, t=2.3646) ===")
    for k, v in comparisons.items():
        print(f"  {k}: {v['mean']:+.2f} +- {v['sd']:.2f} pp, 95% CI [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}], pos={v['pos_count']}/8")

    out = {
        "seeds": list(SEEDS),
        "learned_beta": {"mean": round(float(np.mean(betas)), 4), "sd": round(float(np.std(betas, ddof=1)), 4)},
        "b0_sonaraug_raw": {"AP50": [round(x, 4) for x in w2_ap50], "mAP": [round(x, 4) for x in w2_map]},
        "conditions": cond_summary,
        "comparisons": comparisons,
    }
    out_path = lite_dir / "val1531_8seed_summary.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
