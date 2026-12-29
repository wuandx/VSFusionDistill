"""Verify all 24 Wave 2 SonarAug single-stream runs (b0-sonaraug, c1-orig-sonaraug, c1-zs-sonaraug x seed 0..7)
and summarize 8-seed Val1531 results with df=7 paired t-tests.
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
ARMS = ("b0-sonaraug", "c1-orig-sonaraug", "c1-zs-sonaraug")
EXPECTED_INIT_SHA = "4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760"
EXPECTED_TCAM_SHA = "fb29b3916d13bae2e75cce416cd112769678170d81bd923ef705c590037d58e5"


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


def agg_arm(runs: List[Dict[str, float]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in ("AP50", "mAP", "AP75", "AR100"):
        vals = [r[k] for r in runs]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        out[f"{k}_sd"] = round(float(np.std(vals, ddof=1)), 4)
        out[f"{k}_per_seed"] = [round(v, 4) for v in vals]
    return out


def main() -> None:
    wave2_dir = ROOT / "runs/uxo-sonar-regime-fusion-lite/wave2"
    b8_dir = ROOT / "runs/uxo-sonar-regime-fusion-lite/8seed-b8"

    per_arm: Dict[str, List[Dict[str, float]]] = {arm: [] for arm in ARMS}
    integrity: Dict[str, Dict[str, Any]] = {}

    for arm in ARMS:
        for s in SEEDS:
            run_dir = wave2_dir / arm / f"seed{s}"
            st = json.loads((run_dir / "status.json").read_text())
            ckpt = run_dir / "raw_epoch_9050steps.pth"
            assert st.get("updates") == 9050, f"{arm} seed{s} updates={st.get('updates')}"
            assert st.get("deterministic") is True, f"{arm} seed{s} deterministic={st.get('deterministic')}"
            assert st.get("new_test_read") is False, f"{arm} seed{s} new_test_read={st.get('new_test_read')}"
            assert st.get("test_content_read", False) is False, f"{arm} seed{s} test_content_read"
            assert st.get("init_sha256") == EXPECTED_INIT_SHA, f"{arm} seed{s} init_sha256 mismatch"
            if arm != "b0-sonaraug":
                assert st.get("teacher_sha256_start") == EXPECTED_TCAM_SHA, f"{arm} seed{s} tcam start mismatch"
                assert st.get("teacher_sha256_end") == EXPECTED_TCAM_SHA, f"{arm} seed{s} tcam end mismatch"
            actual_sha = sha256(ckpt)
            assert actual_sha == st.get("raw_sha256"), f"{arm} seed{s} raw_sha256 mismatch"

            fp = st["final_pooled"]
            per_arm[arm].append({
                "AP50": fp["AP50"] * 100.0,
                "mAP": fp["mAP"] * 100.0,
                "AP75": fp["AP75"] * 100.0,
                "AR100": fp["AR100"] * 100.0,
            })
            integrity[f"{arm}-seed{s}"] = {
                "updates": st["updates"],
                "deterministic": st["deterministic"],
                "raw_sha256": actual_sha,
                "init_sha256": st["init_sha256"],
                "new_test_read": st["new_test_read"],
            }

    print("[Verify] All 24/24 Wave 2 SonarAug checkpoints passed updates/deterministic/SHA-256/no-test checks.")

    # Load no-aug 8seed-b8 dinf for cross-comparison
    noaug: Dict[str, List[Dict[str, float]]] = {}
    for arm_b8, arm_lbl in (("b0-sonar", "B0"), ("c1-orig", "C1-orig"), ("c1-zs", "C1-zs")):
        noaug[arm_lbl] = []
        for s in SEEDS:
            st8 = json.loads((b8_dir / f"{arm_b8}-seed{s}/status.json").read_text())
            dinf = st8["final_val1531"]["levels"]["dinf"]
            noaug[arm_lbl].append({
                "AP50": dinf["AP50"] * 100.0,
                "mAP": dinf["mAP"] * 100.0,
                "AP75": dinf["AP75"] * 100.0,
                "AR100": dinf["AR100"] * 100.0,
            })

    summary = {
        "protocol": "wave2d_val1531_8seed_summary",
        "integrity_24_runs_verified": True,
        "arms": {arm: agg_arm(per_arm[arm]) for arm in ARMS},
        "noaug_arms": {k: agg_arm(v) for k, v in noaug.items()},
        "paired_within_sonaraug": {
            "c1_orig_minus_b0": {
                k: paired([r[k] for r in per_arm["c1-orig-sonaraug"]], [r[k] for r in per_arm["b0-sonaraug"]])
                for k in ("AP50", "mAP", "AP75", "AR100")
            },
            "c1_zs_minus_b0": {
                k: paired([r[k] for r in per_arm["c1-zs-sonaraug"]], [r[k] for r in per_arm["b0-sonaraug"]])
                for k in ("AP50", "mAP", "AP75", "AR100")
            },
            "c1_zs_minus_c1_orig": {
                k: paired([r[k] for r in per_arm["c1-zs-sonaraug"]], [r[k] for r in per_arm["c1-orig-sonaraug"]])
                for k in ("AP50", "mAP", "AP75", "AR100")
            },
        },
        "paired_sonaraug_minus_noaug": {
            "b0_sonaraug_minus_b0": {
                k: paired([r[k] for r in per_arm["b0-sonaraug"]], [r[k] for r in noaug["B0"]])
                for k in ("AP50", "mAP")
            },
            "c1_orig_sonaraug_minus_c1_orig": {
                k: paired([r[k] for r in per_arm["c1-orig-sonaraug"]], [r[k] for r in noaug["C1-orig"]])
                for k in ("AP50", "mAP")
            },
            "c1_zs_sonaraug_minus_c1_zs": {
                k: paired([r[k] for r in per_arm["c1-zs-sonaraug"]], [r[k] for r in noaug["C1-zs"]])
                for k in ("AP50", "mAP")
            },
        },
        "integrity": integrity,
    }

    out_path = wave2_dir / "wave2d_val1531_8seed_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[DONE] Saved {out_path}")
    for arm in ARMS:
        a = summary["arms"][arm]
        print(f"  {arm:18s}: AP50={a['AP50_mean']:.2f}±{a['AP50_sd']:.2f}% | mAP={a['mAP_mean']:.2f}±{a['mAP_sd']:.2f}% | AP75={a['AP75_mean']:.2f}±{a['AP75_sd']:.2f}% | AR100={a['AR100_mean']:.2f}±{a['AR100_sd']:.2f}%")
    for cname, cd in summary["paired_within_sonaraug"].items():
        ap = cd["AP50"]
        mp = cd["mAP"]
        print(f"  {cname:22s}: dAP50={ap['mean']:+.2f}±{ap['sd']:.2f} {ap['ci95']} ({ap['pos_count']}/8) | dmAP={mp['mean']:+.2f}±{mp['sd']:.2f} {mp['ci95']} ({mp['pos_count']}/8)")


if __name__ == "__main__":
    main()
