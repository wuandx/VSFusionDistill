"""One-shot held-out Test1449 (and clean-13 subset) scoring for finalized Wave 2C
B0-SonarAug + DA-CMOLD-Lite 8-seed models (seed 0..7).

Strictly follows one-shot test scoring rules:
  - Scores ONLY finalized completed models (8 runs: b0-sonaraug-seed0..7).
  - Never trains, tunes, or selects models based on Test1449.
  - Refuses to overwrite if output summary already exists.
  - Verifies zero sample/recording overlap across train/val/test and SHA-256 of all 8 checkpoints.
  - Evaluates BOTH full Test1449 (20 recordings, 1,449 pairs) AND clean-13 (13 recordings, 885 pairs)
    across all 10 conditions from the exact same single inference pass.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))

import da_cmold_phase27 as lite  # noqa: E402
from da_cmold_phase25 import PairedPhase25Dataset, collate_p25  # noqa: E402
from run_da_cmold_phase1 import coco_eval, preds_to_coco, preload_image_bytes, write_json  # noqa: E402
from score_uxo_regime_8seed_test1449 import (  # noqa: E402
    load_test1449_and_clean13,
    paired_summary,
    sha256_file,
)

SEEDS = tuple(range(8))
CONDITIONS = (
    "dinf",
    "d0",
    "d1",
    "d2",
    "d3",
    "d4",
    "cast",
    "ood_d5_veil",
    "ood_marine_snow",
    "ood_mud_occlude",
)


def main() -> None:
    run_root = ROOT / "runs/uxo-sonar-regime-fusion-lite/wave2-sonaraug-lite"
    out_path = run_root / "test1449_8seed_summary.json"
    if out_path.exists():
        raise SystemExit(f"Refusing to overwrite existing one-shot summary: {out_path}")

    t0 = time.time()
    records, coco_full, coco_clean13, clean13_iids, split_meta = load_test1449_and_clean13()
    print(
        f"[Pre-flight] Verified Test1449 ({len(records)} pairs, 20 recs) & clean-13 ({len(clean13_iids)} pairs, 13 recs).",
        flush=True,
    )

    ckpt_meta: Dict[str, Dict[str, Any]] = {}
    for seed in SEEDS:
        name = f"b0-sonaraug-seed{seed}"
        st = json.loads((run_root / name / "status.json").read_text())
        assert st.get("updates") == 3620, f"Incomplete updates for {name}: {st.get('updates')}"
        assert st.get("test_content_read") is False, f"test_content_read not False for {name}"
        ckpt = run_root / name / "raw_epoch_20.pth"
        assert ckpt.exists(), f"Missing {ckpt}"
        actual_sha = sha256_file(ckpt)
        assert actual_sha == st["raw_sha256"], f"SHA mismatch for {name}: {actual_sha} != {st['raw_sha256']}"
        ckpt_meta[name] = {
            "raw_sha256": actual_sha,
            "b0_sha256": st["b0_sha256"],
            "learned_beta": float(st["learned_beta"]),
        }
    print("[Pre-flight] All 8/8 Wave 2C checkpoints SHA-256 verified.", flush=True)

    img_cache = preload_image_bytes(records, ("sonar_path", "camera_path"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    per_run: Dict[str, Dict[str, Any]] = {}
    for seed in SEEDS:
        name = f"b0-sonaraug-seed{seed}"
        per_run[name] = {
            "arm": "b0-sonaraug-lite",
            "seed": seed,
            "learned_beta": ckpt_meta[name]["learned_beta"],
            "raw_sha256": ckpt_meta[name]["raw_sha256"],
            "test1449": {},
            "clean13": {},
        }

    model = lite.DACMOLDLiteModel(num_classes=3, beta_min=1.0, beta_max=12.0, beta_init=8.0).to(device)
    model.eval()

    for cond in CONDITIONS:
        t_cond = time.time()
        ds = PairedPhase25Dataset(records, train=False, fixed_level=cond, return_d0_pair=False, img_cache=img_cache)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=False, collate_fn=collate_p25
        )
        cached_batches = list(loader)
        print(f"\n[Cond {cond:15s}] Prepared {len(cached_batches)} batches in {time.time() - t_cond:.1f}s.", flush=True)

        for seed in SEEDS:
            name = f"b0-sonaraug-seed{seed}"
            sd = torch.load(str(run_root / name / "raw_epoch_20.pth"), map_location="cpu", weights_only=False)
            model.load_state_dict(sd.get("state_dict", sd), strict=True)
            model.eval()

            preds_full: List[Dict[str, Any]] = []
            gates_full: List[float] = []
            gates_clean: List[float] = []
            with torch.no_grad():
                for batch in cached_batches:
                    son_imgs = batch["son_imgs"].to(device)
                    cam_imgs = batch["cam_imgs"].to(device)
                    cam_iqm = batch["iqm_vecs"].to(device)
                    cam_valid_hw = batch["cam_valid_hw"]
                    son_metas = batch["son_metas"]
                    cam_valid = batch["cam_valid"].to(device)
                    iids = [int(m["image_id"]) for m in son_metas]

                    out = model.forward_detailed(
                        son_imgs, cam_imgs, cam_iqm, cam_valid_hw, camera_valid=cam_valid
                    )
                    fused_cls, son_bbox, son_obj = out["fused_outs"]
                    gate_vals = out["gate"].detach().cpu().tolist()
                    for iid, gv in zip(iids, gate_vals):
                        gates_full.append(float(gv))
                        if iid in clean13_iids:
                            gates_clean.append(float(gv))

                    preds = model.sonar.bbox_head.predict_by_feat(
                        fused_cls, son_bbox, son_obj, batch_img_metas=son_metas, rescale=True
                    )
                    preds_full.extend(preds_to_coco(preds, iids))

            preds_clean = [p for p in preds_full if int(p["image_id"]) in clean13_iids]
            m_full = coco_eval(coco_full, preds_full)
            m_full["gate_mean"] = float(np.mean(gates_full))
            m_clean = coco_eval(coco_clean13, preds_clean)
            m_clean["gate_mean"] = float(np.mean(gates_clean))
            per_run[name]["test1449"][cond] = m_full
            per_run[name]["clean13"][cond] = m_clean

        del cached_batches
        t_ap = np.mean([per_run[f"b0-sonaraug-seed{s}"]["test1449"][cond]["AP50"] * 100 for s in SEEDS])
        c_ap = np.mean([per_run[f"b0-sonaraug-seed{s}"]["clean13"][cond]["AP50"] * 100 for s in SEEDS])
        print(f"[Cond {cond:15s} DONE in {time.time()-t_cond:4.1f}s] T1449={t_ap:5.2f}% | C13={c_ap:5.2f}%", flush=True)

    # Compare against 8seed-b8 if available for paired 8-seed cross-arm comparison
    b8_path = ROOT / "runs/uxo-sonar-regime-fusion-lite/8seed-b8/test1449_summary.json"
    b8_runs = json.loads(b8_path.read_text())["per_run"] if b8_path.is_file() else None

    agg: Dict[str, Any] = {}
    for scope in ("test1449", "clean13"):
        agg[scope] = {"per_cond": {}, "paired_d0_vs_dinf": {}, "paired_vs_b0_lite": {}, "paired_vs_b0": {}}
        for cond in CONDITIONS:
            ap50 = [per_run[f"b0-sonaraug-seed{s}"][scope][cond]["AP50"] * 100.0 for s in SEEDS]
            mp = [per_run[f"b0-sonaraug-seed{s}"][scope][cond]["mAP"] * 100.0 for s in SEEDS]
            ap75 = [per_run[f"b0-sonaraug-seed{s}"][scope][cond]["AP75"] * 100.0 for s in SEEDS]
            gm = [per_run[f"b0-sonaraug-seed{s}"][scope][cond]["gate_mean"] for s in SEEDS]
            agg[scope]["per_cond"][cond] = {
                "AP50_mean": round(float(np.mean(ap50)), 4),
                "AP50_sd": round(float(np.std(ap50, ddof=1)), 4),
                "mAP_mean": round(float(np.mean(mp)), 4),
                "mAP_sd": round(float(np.std(mp, ddof=1)), 4),
                "AP75_mean": round(float(np.mean(ap75)), 4),
                "gate_mean": round(float(np.mean(gm)), 6),
            }
        d0_ap = [per_run[f"b0-sonaraug-seed{s}"][scope]["d0"]["AP50"] * 100.0 for s in SEEDS]
        di_ap = [per_run[f"b0-sonaraug-seed{s}"][scope]["dinf"]["AP50"] * 100.0 for s in SEEDS]
        d0_m = [per_run[f"b0-sonaraug-seed{s}"][scope]["d0"]["mAP"] * 100.0 for s in SEEDS]
        di_m = [per_run[f"b0-sonaraug-seed{s}"][scope]["dinf"]["mAP"] * 100.0 for s in SEEDS]
        agg[scope]["paired_d0_vs_dinf"] = {
            "AP50": paired_summary(d0_ap, di_ap),
            "mAP": paired_summary(d0_m, di_m),
        }
        if b8_runs is not None:
            b0_lite_d0_ap = [b8_runs[f"b0-sonar-seed{s}"][scope]["d0"]["AP50"] * 100.0 for s in SEEDS]
            b0_lite_d0_m = [b8_runs[f"b0-sonar-seed{s}"][scope]["d0"]["mAP"] * 100.0 for s in SEEDS]
            b0_dinf_ap = [b8_runs[f"b0-sonar-seed{s}"][scope]["dinf"]["AP50"] * 100.0 for s in SEEDS]
            b0_dinf_m = [b8_runs[f"b0-sonar-seed{s}"][scope]["dinf"]["mAP"] * 100.0 for s in SEEDS]
            agg[scope]["paired_vs_b0_lite"] = {
                "AP50": paired_summary(d0_ap, b0_lite_d0_ap),
                "mAP": paired_summary(d0_m, b0_lite_d0_m),
            }
            agg[scope]["paired_vs_b0"] = {
                "B0_SonarAug_dinf_vs_B0_AP50": paired_summary(di_ap, b0_dinf_ap),
                "B0_SonarAug_Lite_d0_vs_B0_AP50": paired_summary(d0_ap, b0_dinf_ap),
                "B0_SonarAug_Lite_d0_vs_B0_mAP": paired_summary(d0_m, b0_dinf_m),
            }

    summary = {
        "protocol": "one_shot_test1449_and_clean13_wave2c_8seed",
        "elapsed_seconds": round(time.time() - t0, 2),
        "conditions": list(CONDITIONS),
        "split_meta": split_meta,
        "checkpoints": ckpt_meta,
        "summary": agg,
        "per_run": per_run,
    }
    write_json(out_path, summary)
    print(f"\n[DONE] Saved one-shot summary to {out_path} in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
