"""One-shot held-out Test1449 (and clean-13 subset) scoring for finalized Wave 2D
single-stream SonarAug models ({b0-sonaraug, c1-orig-sonaraug, c1-zs-sonaraug} x seed 0..7).

Strictly follows one-shot test scoring rules:
  - Scores ONLY finalized completed models (24 runs, updates == 9050, deterministic == True).
  - Never trains, tunes, or selects models based on Test1449.
  - Refuses to overwrite if output summary already exists.
  - Verifies zero sample/recording overlap across train/val/test and SHA-256 of all 24 checkpoints.
  - Evaluates BOTH full Test1449 (20 recordings, 1,449 pairs) AND clean-13 (13 recordings, 885 pairs)
    from the exact same single inference pass per model.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))

import run_uxo_sonar_regime_shift as regime  # noqa: E402
from run_da_cmold_phase1 import (  # noqa: E402
    SingleModalityDataset,
    coco_eval,
    collate_single,
    preds_to_coco,
    preload_image_bytes,
    write_json,
)
from score_uxo_regime_8seed_test1449 import (  # noqa: E402
    load_test1449_and_clean13,
    paired_summary,
    sha256_file,
)

SEEDS = tuple(range(8))
ARMS = ("b0-sonaraug", "c1-orig-sonaraug", "c1-zs-sonaraug")
EXPECTED_INIT_SHA = "4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760"
EXPECTED_TCAM_SHA = "fb29b3916d13bae2e75cce416cd112769678170d81bd923ef705c590037d58e5"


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
    out_path = wave2_dir / "wave2d_test1449_8seed_summary.json"
    if out_path.exists():
        raise SystemExit(f"Refusing to overwrite existing one-shot summary: {out_path}")

    t0 = time.time()
    records, coco_full, coco_clean13, clean13_iids, split_meta = load_test1449_and_clean13()
    print(
        f"[Pre-flight] Verified Test1449 ({len(records)} pairs, 20 recs) & clean-13 ({len(clean13_iids)} pairs, 13 recs).",
        flush=True,
    )

    ckpt_meta: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-seed{seed}"
            run_dir = wave2_dir / arm / f"seed{seed}"
            st = json.loads((run_dir / "status.json").read_text())
            assert st.get("updates") == 9050, f"Incomplete updates for {name}: {st.get('updates')}"
            assert st.get("deterministic") is True, f"deterministic not True for {name}"
            assert st.get("new_test_read") is False, f"new_test_read not False for {name}"
            assert st.get("test_content_read", False) is False, f"test_content_read not False for {name}"
            assert st.get("init_sha256") == EXPECTED_INIT_SHA, f"init_sha256 mismatch for {name}"
            if arm != "b0-sonaraug":
                assert st.get("teacher_sha256_start") == EXPECTED_TCAM_SHA, f"tcam start mismatch for {name}"
                assert st.get("teacher_sha256_end") == EXPECTED_TCAM_SHA, f"tcam end mismatch for {name}"
            ckpt = run_dir / "raw_epoch_9050steps.pth"
            assert ckpt.exists(), f"Missing {ckpt}"
            actual_sha = sha256_file(ckpt)
            assert actual_sha == st["raw_sha256"], f"SHA mismatch for {name}: {actual_sha} != {st['raw_sha256']}"
            ckpt_meta[name] = {"raw_sha256": actual_sha, "updates": st["updates"]}
    print("[Pre-flight] All 24/24 Wave 2 SonarAug checkpoints SHA-256 verified.", flush=True)

    img_cache = preload_image_bytes(records, ("sonar_path",))
    ds = SingleModalityDataset(records, modality="sonar", train=False, fixed_level="d0", use_deg_aug=False, use_flip=False, img_cache=img_cache)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=False, collate_fn=collate_single)
    cached_batches = list(loader)
    print(f"[Data] Prepared {len(cached_batches)} sonar batches in {time.time() - t0:.1f}s.", flush=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = regime.StreamYOLOX(arch="s", num_classes=3).to(device)
    model.eval()

    per_run: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-seed{seed}"
            ckpt = wave2_dir / arm / f"seed{seed}" / "raw_epoch_9050steps.pth"
            sd = torch.load(str(ckpt), map_location="cpu", weights_only=True)
            model.load_state_dict(sd.get("state_dict", sd), strict=True)
            model.eval()

            preds_full: List[Dict[str, Any]] = []
            with torch.no_grad():
                for batch in cached_batches:
                    imgs = batch["imgs"].to(device, non_blocking=False)
                    outs = model.predict(imgs, batch["metas"], rescale=True)
                    preds_full.extend(preds_to_coco(outs, [int(m["image_id"]) for m in batch["metas"]]))

            preds_clean = [p for p in preds_full if int(p["image_id"]) in clean13_iids]
            m_full = coco_eval(coco_full, preds_full)
            m_clean = coco_eval(coco_clean13, preds_clean)
            per_run[name] = {
                "arm": arm,
                "seed": seed,
                "raw_sha256": ckpt_meta[name]["raw_sha256"],
                "test1449": m_full,
                "clean13": m_clean,
            }
            print(
                f"  [{name:24s}] Test1449 AP50={m_full['AP50']*100:5.2f}% mAP={m_full['mAP']*100:5.2f}% | "
                f"clean-13 AP50={m_clean['AP50']*100:5.2f}% mAP={m_clean['mAP']*100:5.2f}%",
                flush=True,
            )

    b8_path = ROOT / "runs/uxo-sonar-regime-fusion-lite/8seed-b8/test1449_summary.json"
    b8_runs = json.loads(b8_path.read_text())["per_run"] if b8_path.is_file() else None

    agg: Dict[str, Any] = {}
    for scope in ("test1449", "clean13"):
        arms_data: Dict[str, List[Dict[str, float]]] = {}
        for arm in ARMS:
            arms_data[arm] = [
                {
                    "AP50": per_run[f"{arm}-seed{s}"][scope]["AP50"] * 100.0,
                    "mAP": per_run[f"{arm}-seed{s}"][scope]["mAP"] * 100.0,
                    "AP75": per_run[f"{arm}-seed{s}"][scope]["AP75"] * 100.0,
                    "AR100": per_run[f"{arm}-seed{s}"][scope]["AR100"] * 100.0,
                }
                for s in SEEDS
            ]
        scope_obj: Dict[str, Any] = {
            "arms": {arm: agg_arm(arms_data[arm]) for arm in ARMS},
            "paired_within_sonaraug": {
                "c1_orig_minus_b0": {
                    k: paired_summary([r[k] for r in arms_data["c1-orig-sonaraug"]], [r[k] for r in arms_data["b0-sonaraug"]])
                    for k in ("AP50", "mAP", "AP75", "AR100")
                },
                "c1_zs_minus_b0": {
                    k: paired_summary([r[k] for r in arms_data["c1-zs-sonaraug"]], [r[k] for r in arms_data["b0-sonaraug"]])
                    for k in ("AP50", "mAP", "AP75", "AR100")
                },
                "c1_zs_minus_c1_orig": {
                    k: paired_summary([r[k] for r in arms_data["c1-zs-sonaraug"]], [r[k] for r in arms_data["c1-orig-sonaraug"]])
                    for k in ("AP50", "mAP", "AP75", "AR100")
                },
            },
        }
        if b8_runs is not None:
            noaug_data = {}
            for arm_b8, arm_lbl in (("b0-sonar", "B0"), ("c1-orig", "C1-orig"), ("c1-zs", "C1-zs")):
                noaug_data[arm_lbl] = [
                    {
                        "AP50": b8_runs[f"{arm_b8}-seed{s}"][scope]["dinf"]["AP50"] * 100.0,
                        "mAP": b8_runs[f"{arm_b8}-seed{s}"][scope]["dinf"]["mAP"] * 100.0,
                    }
                    for s in SEEDS
                ]
            scope_obj["paired_sonaraug_minus_noaug"] = {
                "b0_sonaraug_minus_b0": {
                    k: paired_summary([r[k] for r in arms_data["b0-sonaraug"]], [r[k] for r in noaug_data["B0"]])
                    for k in ("AP50", "mAP")
                },
                "c1_orig_sonaraug_minus_c1_orig": {
                    k: paired_summary([r[k] for r in arms_data["c1-orig-sonaraug"]], [r[k] for r in noaug_data["C1-orig"]])
                    for k in ("AP50", "mAP")
                },
                "c1_zs_sonaraug_minus_c1_zs": {
                    k: paired_summary([r[k] for r in arms_data["c1-zs-sonaraug"]], [r[k] for r in noaug_data["C1-zs"]])
                    for k in ("AP50", "mAP")
                },
            }
        agg[scope] = scope_obj

    summary = {
        "protocol": "one_shot_test1449_and_clean13_wave2d_8seed",
        "elapsed_seconds": round(time.time() - t0, 2),
        "split_meta": split_meta,
        "checkpoints": ckpt_meta,
        "summary": agg,
        "per_run": per_run,
    }
    write_json(out_path, summary)
    print(f"\n[DONE] Saved one-shot summary to {out_path} in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
