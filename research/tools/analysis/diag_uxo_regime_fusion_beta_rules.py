"""Zero-training beta sweep (Val1531 d0) and 4-family rule baselines (Val1531 10 levels)
for the UXO sonar-regime fusion pilot (B0, C1-orig, C1-zs x seed 0..2).
Read-only on existing checkpoints; never touches Test885 or Test1449.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))

import da_cmold_phase27 as lite
import run_uxo_sonar_regime_shift as regime
from da_cmold_phase25 import PairedPhase25Dataset, collate_p25
from da_cmold_phase2 import OOD_LEVELS, degrade_any_bgr
from run_da_cmold_phase1 import LEVELS, apply_rule_rescoring, coco_eval, preds_to_coco, read_json, write_json


def compute_iqm(img_bgr: np.ndarray) -> Dict[str, float]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    avg_grad = float(np.mean(np.hypot(gx, gy)))
    rms_contrast = float(gray.std())
    img_f = img_bgr.astype(np.float64) / 255.0
    min_ch = np.min(img_f, axis=2)
    kernel = np.ones((15, 15), np.uint8)
    dark = cv2.erode(min_ch, kernel)
    flat_dark = dark.ravel()
    n_top = max(1, int(0.001 * flat_dark.size))
    top_idx = np.argpartition(flat_dark, -n_top)[-n_top:]
    flat_img = img_f.reshape(-1, 3)
    A = np.maximum(flat_img[top_idx].mean(axis=0), 1e-3)
    norm_dark = cv2.erode(np.min(img_f / A[None, None, :], axis=2), kernel)
    dcp_trans = float(np.clip(1.0 - 0.95 * np.mean(norm_dark), 0.0, 1.0))
    return {"lap_var": lap_var, "avg_grad": avg_grad, "rms_contrast": rms_contrast, "dcp_trans": dcp_trans}

ARMS = ("b0-sonar", "c1-orig", "c1-zs")
SEEDS = (0, 1, 2)
BETAS = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0)


def eval_beta_sweep_d0(
    val_recs: List[Dict[str, Any]],
    son_coco: COCO,
    run_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    ds = PairedPhase25Dataset(val_recs, train=False, fixed_level="d0", return_d0_pair=False)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=False, collate_fn=collate_p25
    )
    gt_cat_by_iid = {int(a["image_id"]): int(a["category_id"]) for a in son_coco.anns.values()}

    results: Dict[str, Any] = {}
    cam_stats_logged = False
    cam_stats: Dict[str, Any] = {}

    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-seed{seed}"
            ckpt_path = run_dir / "pilot" / name / "raw_epoch_20.pth"
            model = lite.DACMOLDLiteModel(num_classes=3, beta_min=0.20, beta_max=10.0, beta_init=2.0).to(device)
            sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            model.load_state_dict(sd.get("state_dict", sd), strict=True)
            model.eval()
            learned_beta = float(model.cls_gate.current_beta().item())

            preds_by_beta: Dict[str, List[Dict[str, Any]]] = {f"{b:.1f}": [] for b in BETAS}
            cam_correct = 0
            cam_active = 0
            total_frames = 0

            with torch.no_grad():
                for batch in loader:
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
                    son_cls, son_bbox, son_obj = out["raw_head_outs"]
                    cam_evid = out["cam_evid"]
                    cam_max_obj = out["cam_conf"][:, 0]
                    gate = out["gate"]

                    if not cam_stats_logged:
                        evid_sum = cam_evid.sum(dim=-1)
                        has_fg = (cam_max_obj > 0.05) & (evid_sum > 1e-6)
                        pred_cls = cam_evid.argmax(dim=-1).cpu().tolist()
                        for iid, fg, pc in zip(iids, has_fg.cpu().tolist(), pred_cls):
                            total_frames += 1
                            if fg:
                                cam_active += 1
                                if int(pc) + 1 == gt_cat_by_iid[int(iid)]:
                                    cam_correct += 1

                    evid_sum = cam_evid.sum(dim=-1, keepdim=True)
                    has_fg = ((cam_max_obj > 0.05) & (evid_sum.squeeze(-1) > 1e-6)).to(gate.dtype)
                    p_cam = cam_evid / evid_sum.clamp_min(1e-6)
                    sign_term = 2.0 * p_cam[:, :, None, None] - 1.0

                    for b in BETAS:
                        if b == 0.0:
                            fused_cls = son_cls
                        else:
                            w = (b * gate * has_fg)[:, None, None, None]
                            active = w > 0.0
                            delta = w * sign_term
                            fused_cls = [torch.where(active, cl + delta, cl) for cl in son_cls]
                        preds = model.sonar.bbox_head.predict_by_feat(
                            fused_cls, son_bbox, son_obj, batch_img_metas=son_metas, rescale=True
                        )
                        preds_by_beta[f"{b:.1f}"].extend(preds_to_coco(preds, iids))

            if not cam_stats_logged:
                cam_stats = {
                    "total_frames": total_frames,
                    "cam_active_frames": cam_active,
                    "cam_top1_correct_among_active": cam_correct,
                    "cam_top1_acc_all_frames": cam_correct / max(total_frames, 1),
                    "cam_top1_acc_active_frames": cam_correct / max(cam_active, 1),
                }
                cam_stats_logged = True
                print(
                    f"[Cam d0 evid] active={cam_active}/{total_frames}, "
                    f"top1_acc_all={cam_stats['cam_top1_acc_all_frames']*100:.2f}%, "
                    f"top1_acc_active={cam_stats['cam_top1_acc_active_frames']*100:.2f}%",
                    flush=True,
                )

            beta_metrics: Dict[str, Any] = {}
            summary_str = []
            for b in BETAS:
                bk = f"{b:.1f}"
                m = coco_eval(son_coco, preds_by_beta[bk])
                beta_metrics[bk] = m
                summary_str.append(f"b={bk}:{m['AP50']*100:.2f}")
            results[name] = {
                "learned_beta": learned_beta,
                "beta_sweep_d0": beta_metrics,
            }
            print(f"[BetaSweep {name:14s}] learned={learned_beta:.2f} | " + " ".join(summary_str), flush=True)

    return {"camera_d0_evidence_stats": cam_stats, "arms": results}


def eval_rule_baselines_10levels(
    val_recs: List[Dict[str, Any]],
    son_coco: COCO,
    run_dir: Path,
) -> Dict[str, Any]:
    all_levels = list(LEVELS) + list(OOD_LEVELS)
    iqm_cache = run_dir / "val1531_iqm_10levels.json"
    if iqm_cache.exists():
        raw_iqm = read_json(iqm_cache)
        iqm_by_lv = {lv: {int(k): v for k, v in d.items()} for lv, d in raw_iqm.items()}
    else:
        print("[IQM] Computing 10-level IQM for Val1531...", flush=True)
        iqm_by_lv = {lv: {} for lv in all_levels}
        for rec in val_recs:
            bgr = cv2.imread(rec["camera_path"], cv2.IMREAD_COLOR)
            iid, sid = int(rec["image_id"]), rec["sample_id"]
            for lv in all_levels:
                if lv == "dinf":
                    iqm_by_lv[lv][iid] = {"lap_var": 0.0, "avg_grad": 0.0, "rms_contrast": 0.0, "dcp_trans": 0.0}
                else:
                    deg = degrade_any_bgr(bgr, sample_id=sid, level=lv, seed=0)
                    iqm_by_lv[lv][iid] = compute_iqm(deg)
        write_json(iqm_cache, {lv: {str(k): v for k, v in d.items()} for lv, d in iqm_by_lv.items()})

    ref_lap = float(np.median([v["lap_var"] for v in iqm_by_lv["d0"].values()]))
    ref_grad = float(np.median([v["avg_grad"] for v in iqm_by_lv["d0"].values()]))
    ref_rms = float(np.median([v["rms_contrast"] for v in iqm_by_lv["d0"].values()]))

    cam_top1_by_lv: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for lv in all_levels:
        p_path = run_dir / "camera-sweep" / "bcam-deg-regime" / f"{lv}-predictions.json"
        t1: Dict[int, Dict[str, Any]] = {}
        for p in read_json(p_path):
            iid = int(p["image_id"])
            if iid not in t1 or p["score"] > t1[iid]["score"]:
                t1[iid] = p
        cam_top1_by_lv[lv] = t1

    w_by_rule_lv: Dict[str, Dict[str, Dict[int, float]]] = {
        r: {} for r in ("Rule-Fixed", "Rule-Fixed-a060", "Rule-Hard", "Rule-IQM", "Rule-DCP")
    }
    for lv in all_levels:
        w_fixed = {int(rec["image_id"]): (0.0 if lv == "dinf" else 1.0) for rec in val_recs}
        w_hard, w_iqm, w_dcp = {}, {}, {}
        for rec in val_recs:
            iid = int(rec["image_id"])
            q = iqm_by_lv[lv][iid]
            if lv == "dinf":
                w_hard[iid] = w_iqm[iid] = w_dcp[iid] = 0.0
                continue
            r_lap = min(1.0, q["lap_var"] / max(ref_lap, 1e-6))
            r_grad = min(1.0, q["avg_grad"] / max(ref_grad, 1e-6))
            r_rms = min(1.0, q["rms_contrast"] / max(ref_rms, 1e-6))
            w_hard[iid] = 1.0 if (q["lap_var"] >= 0.35 * ref_lap and q["avg_grad"] >= 0.50 * ref_grad) else 0.0
            w_iqm[iid] = float(np.clip((r_lap * r_grad * r_rms) ** (1.0 / 3.0) * q["dcp_trans"], 0.0, 1.0))
            w_dcp[iid] = float(np.clip(q["dcp_trans"], 0.0, 1.0))
        w_by_rule_lv["Rule-Fixed"][lv] = w_fixed
        w_by_rule_lv["Rule-Fixed-a060"][lv] = w_fixed
        w_by_rule_lv["Rule-Hard"][lv] = w_hard
        w_by_rule_lv["Rule-IQM"][lv] = w_iqm
        w_by_rule_lv["Rule-DCP"][lv] = w_dcp

    rule_specs = (
        ("Rule-Fixed", 0.25),
        ("Rule-Fixed-a060", 0.60),
        ("Rule-Hard", 0.25),
        ("Rule-IQM", 0.25),
        ("Rule-DCP", 0.25),
    )

    out: Dict[str, Any] = {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-seed{seed}"
            base_preds = read_json(run_dir / "pilot" / name / "val1531_dinf_predictions.json")
            arm_res: Dict[str, Dict[str, Any]] = {r: {} for r, _ in rule_specs}
            for lv in all_levels:
                for rname, alpha in rule_specs:
                    wmap = w_by_rule_lv[rname][lv]
                    fused = apply_rule_rescoring(base_preds, cam_top1_by_lv[lv], wmap, alpha=alpha)
                    m = coco_eval(son_coco, fused)
                    arm_res[rname][lv] = {**m, "mean_w": float(np.mean(list(wmap.values())))}
            out[name] = arm_res
            print(
                f"[Rules {name:14s}] d0 AP50: "
                + " ".join(f"{r}={arm_res[r]['d0']['AP50']*100:.2f}" for r, _ in rule_specs)
                + " | ood_d5 AP50: "
                + " ".join(f"{r}={arm_res[r]['ood_d5_veil']['AP50']*100:.2f}" for r, _ in rule_specs),
                flush=True,
            )
    return out


def main() -> None:
    t0 = time.time()
    inputs = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    run_dir = ROOT / "runs/uxo-sonar-regime-fusion-lite"

    val_recs = regime.load_split_records("val")
    if len(val_recs) != 1531:
        raise ValueError(f"Expected 1531 val records, got {len(val_recs)}")
    son_coco = regime.build_gt_coco(val_recs, "sonar")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    beta_res = eval_beta_sweep_d0(val_recs, son_coco, run_dir, device)
    rule_res = eval_rule_baselines_10levels(val_recs, son_coco, run_dir)

    out_path = run_dir / "diag-beta-rules-val1531.json"
    write_json(
        out_path,
        {
            "split": "Val1531",
            "test_content_read": False,
            "elapsed_sec": round(time.time() - t0, 1),
            "beta_sweep_d0": beta_res,
            "rule_baselines_10levels": rule_res,
        },
    )
    print(f"DONE in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
