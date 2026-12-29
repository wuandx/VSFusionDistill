"""Zero-training fusion controls & ablations on frozen 8-seed B0-SonarAug + DA-BLOG (Val1531 only).

Covers Verification 3 (pre-registered in experiment/plans/uxo-sonaraug-fusion-controls-20261225.md):
  0) Pre-flight parity gates:
       - camera branch bitwise identical between wave2-sonaraug-lite and 8seed-b8
       - local 10-level Bcam-deg-regime AP50 matches historical Val1531 figures
       - Rule-Fixed on 8seed-b8/b0-sonar-seed0 matches diag-rules-val1531.json
       - seed 0..2 Oracle-Cls matches wave2/b0-sonaraug/oracle-cls-val1531.json
  1) 8-seed Oracle-Cls (overall + per sonar_regime breakdown)
  2) 8-seed x 10-level 5 rule baselines (Rule-Fixed, Rule-Fixed-a060, Rule-Hard, Rule-IQM, Rule-DCP)
  3) 8-seed x 10-level Post-NMS ablation using exact trained DQE-v2 gate (alpha=0.25 primary + alpha=0.60 check)
  4) 8-seed beta sensitivity sweep on Val1531 d0 (beta in {0,1,2,4,6,8,10,12,15,20} + learned_beta)

Read-only on existing checkpoints; NEVER touches Test1449 (test_content_read = False).
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))
sys.path.insert(0, str(ROOT / "tools/analysis"))

import da_cmold_phase27 as lite
import run_uxo_sonar_regime_shift as regime
from da_cmold_models import summarize_camera_head
from da_cmold_phase2 import OOD_LEVELS, degrade_any_bgr
from da_cmold_phase25 import PairedPhase25Dataset, collate_p25
from diag_uxo_regime_fusion_beta_rules import compute_iqm
from run_da_cmold_phase1 import (
    LEVELS,
    apply_rule_rescoring,
    coco_eval,
    letterbox_bgr,
    preds_to_coco,
    read_json,
    write_json,
)

SEEDS = tuple(range(8))
ALL_LEVELS = tuple(LEVELS) + tuple(OOD_LEVELS)
BETAS = (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0)
RULE_SPECS = (
    ("Rule-Fixed", 0.25),
    ("Rule-Fixed-a060", 0.60),
    ("Rule-Hard", 0.25),
    ("Rule-IQM", 0.25),
    ("Rule-DCP", 0.25),
)
# Two-sided t_0.975 for df=1..7
T_CRIT_95 = {
    1: 12.7062,
    2: 4.3027,
    3: 3.1824,
    4: 2.7764,
    5: 2.5706,
    6: 2.4469,
    7: 2.3646,
}


def mean_sd(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(arr.mean()), "sd": sd, "n": int(len(arr))}


def paired_ci(a: List[float], b: List[float]) -> Dict[str, Any]:
    diffs = [float(x - y) for x, y in zip(a, b)]
    n = len(diffs)
    arr = np.asarray(diffs, dtype=np.float64)
    mu = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    t_val = T_CRIT_95[n - 1]
    half = t_val * sd / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mu,
        "sd": sd,
        "ci95": [mu - half, mu + half],
        "pos_count": int(sum(1 for d in diffs if d > 0.0)),
        "per_seed": diffs,
    }


def load_lite_model(ckpt_path: Path, device: torch.device) -> lite.DACMOLDLiteModel:
    model = lite.DACMOLDLiteModel(num_classes=3, beta_min=1.0, beta_max=12.0, beta_init=8.0).to(device)
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(sd.get("state_dict", sd), strict=True)
    model.eval()
    return model


def build_subset_coco(records: List[Dict[str, Any]], modality: str = "sonar") -> COCO:
    return regime.build_gt_coco(records, modality)


@torch.no_grad()
def compute_camera_10level_predictions(
    model_cam: torch.nn.Module,
    val_recs: List[Dict[str, Any]],
    cam_coco: COCO,
    device: torch.device,
    cache_dir: Path,
) -> Tuple[Dict[str, Dict[int, Dict[str, Any]]], Dict[str, Dict[str, float]]]:
    """Run frozen Bcam-deg-regime on Val1531 10 levels (exact SingleModalityDataset letterbox)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    summary_path = cache_dir / "bcam_deg_10levels_metrics.json"
    top1_path = cache_dir / "bcam_deg_10levels_top1.json"

    if summary_path.is_file() and top1_path.is_file():
        raw_t1 = read_json(top1_path)
        top1_by_lv = {lv: {int(k): v for k, v in d.items()} for lv, d in raw_t1.items()}
        return top1_by_lv, read_json(summary_path)

    model_cam.eval()
    top1_by_lv: Dict[str, Dict[int, Dict[str, Any]]] = {}
    metrics_by_lv: Dict[str, Dict[str, float]] = {}

    # Pre-read clean camera BGR once into RAM (~1531 x 640x360, ~1 GB? Better: read per level or cache bytes)
    cam_bytes: Dict[str, bytes] = {}
    for rec in val_recs:
        p = rec["camera_path"]
        if p not in cam_bytes:
            cam_bytes[p] = Path(p).read_bytes()

    for lv in ALL_LEVELS:
        if lv == "dinf":
            top1_by_lv[lv] = {}
            metrics_by_lv[lv] = coco_eval(cam_coco, [])
            print(f"  [Bcam-deg {lv:15s}] AP50={metrics_by_lv[lv]['AP50']*100:.2f}% mAP={metrics_by_lv[lv]['mAP']*100:.2f}%", flush=True)
            continue

        preds_all: List[Dict[str, Any]] = []
        batch_imgs: List[torch.Tensor] = []
        batch_metas: List[Dict[str, Any]] = []

        def flush_batch() -> None:
            if not batch_imgs:
                return
            x = torch.stack(batch_imgs, dim=0).to(device)
            outs = model_cam.predict(x, batch_metas, rescale=True)
            preds_all.extend(preds_to_coco(outs, [int(m["image_id"]) for m in batch_metas]))
            batch_imgs.clear()
            batch_metas.clear()

        for rec in val_recs:
            buf = np.frombuffer(cam_bytes[rec["camera_path"]], dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            deg = degrade_any_bgr(bgr, sample_id=rec["sample_id"], level=lv, seed=0)
            oh, ow = deg.shape[:2]
            pad, r, nh, nw = letterbox_bgr(deg, size=640)
            batch_imgs.append(torch.from_numpy(pad).permute(2, 0, 1).float())
            batch_metas.append(
                {
                    "img_shape": (nh, nw),
                    "ori_shape": (oh, ow),
                    "pad_shape": (640, 640),
                    "scale_factor": (r, r),
                    "image_id": int(rec["image_id"]),
                    "sample_id": rec["sample_id"],
                }
            )
            if len(batch_imgs) == 16:
                flush_batch()
        flush_batch()

        m = coco_eval(cam_coco, preds_all)
        metrics_by_lv[lv] = m
        t1: Dict[int, Dict[str, Any]] = {}
        for p in preds_all:
            iid = int(p["image_id"])
            if iid not in t1 or p["score"] > t1[iid]["score"]:
                t1[iid] = p
        top1_by_lv[lv] = t1
        print(f"  [Bcam-deg {lv:15s}] AP50={m['AP50']*100:.2f}% mAP={m['mAP']*100:.2f}% (top1={len(t1)})", flush=True)

    write_json(summary_path, metrics_by_lv)
    write_json(top1_path, {lv: {str(k): v for k, v in d.items()} for lv, d in top1_by_lv.items()})
    return top1_by_lv, metrics_by_lv


def compute_iqm_10levels(val_recs: List[Dict[str, Any]], cache_path: Path) -> Dict[str, Dict[int, Dict[str, float]]]:
    if cache_path.is_file():
        raw = read_json(cache_path)
        return {lv: {int(k): v for k, v in d.items()} for lv, d in raw.items()}

    print("[IQM] Computing 10-level classical IQM for Val1531...", flush=True)
    iqm_by_lv: Dict[str, Dict[int, Dict[str, float]]] = {lv: {} for lv in ALL_LEVELS}
    for rec in val_recs:
        bgr = cv2.imread(rec["camera_path"], cv2.IMREAD_COLOR)
        iid, sid = int(rec["image_id"]), rec["sample_id"]
        for lv in ALL_LEVELS:
            if lv == "dinf":
                iqm_by_lv[lv][iid] = {"lap_var": 0.0, "avg_grad": 0.0, "rms_contrast": 0.0, "dcp_trans": 0.0}
            else:
                deg = degrade_any_bgr(bgr, sample_id=sid, level=lv, seed=0)
                iqm_by_lv[lv][iid] = compute_iqm(deg)
    write_json(cache_path, {lv: {str(k): v for k, v in d.items()} for lv, d in iqm_by_lv.items()})
    return iqm_by_lv


def build_rule_weights(
    val_recs: List[Dict[str, Any]],
    iqm_by_lv: Dict[str, Dict[int, Dict[str, float]]],
) -> Dict[str, Dict[str, Dict[int, float]]]:
    ref_lap = float(np.median([v["lap_var"] for v in iqm_by_lv["d0"].values()]))
    ref_grad = float(np.median([v["avg_grad"] for v in iqm_by_lv["d0"].values()]))
    ref_rms = float(np.median([v["rms_contrast"] for v in iqm_by_lv["d0"].values()]))

    w_by_rule_lv: Dict[str, Dict[str, Dict[int, float]]] = {r: {} for r, _ in RULE_SPECS}
    for lv in ALL_LEVELS:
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
    return w_by_rule_lv


def run_oracle_cls_8seed(
    val_recs: List[Dict[str, Any]],
    son_coco: COCO,
    lite_root: Path,
) -> Dict[str, Any]:
    annotations = son_coco.imgToAnns
    seen_regimes = {"clean_arc", "bright_large", "clean_bright"}
    recs_by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in val_recs:
        reg = r["sonar_regime"]
        recs_by_group[reg].append(r)
        recs_by_group["seen" if reg in seen_regimes else "unseen"].append(r)

    coco_by_group = {g: build_subset_coco(rs, "sonar") for g, rs in recs_by_group.items()}
    iids_by_group = {g: {int(r["image_id"]) for r in rs} for g, rs in recs_by_group.items()}

    per_seed: Dict[str, Any] = {}
    for s in SEEDS:
        preds = read_json(lite_root / f"b0-sonaraug-seed{s}" / "val1531_dinf_predictions.json")
        revised: List[Dict[str, Any]] = []
        changed_frames = set()
        tp_frames = set()
        wrong_cls_frames = set()
        any_box_frames = set()

        for p in preds:
            iid = int(p["image_id"])
            any_box_frames.add(iid)
            target, = annotations[iid]
            ov = regime.box_iou(
                regime.P.xywh_to_xyxy(p["bbox"]).reshape(4),
                regime.P.xywh_to_xyxy(target["bbox"]).reshape(4),
            )
            if ov >= 0.5:
                if p["category_id"] == target["category_id"]:
                    tp_frames.add(iid)
                else:
                    wrong_cls_frames.add(iid)
                    changed_frames.add(iid)
                    p = dict(p, category_id=target["category_id"])
            revised.append(p)

        base_m = coco_eval(son_coco, preds)
        ora_m = coco_eval(son_coco, revised)

        grp_res: Dict[str, Any] = {}
        for g, g_coco in coco_by_group.items():
            g_iids = iids_by_group[g]
            p_sub = [p for p in preds if int(p["image_id"]) in g_iids]
            r_sub = [p for p in revised if int(p["image_id"]) in g_iids]
            bm = coco_eval(g_coco, p_sub)
            om = coco_eval(g_coco, r_sub)
            n_frames = len(g_iids)
            n_tp = len(tp_frames & g_iids)
            n_wc = len((wrong_cls_frames - tp_frames) & g_iids)
            n_miss = n_frames - n_tp - n_wc
            grp_res[g] = {
                "frames": n_frames,
                "base_AP50": bm["AP50"] * 100.0,
                "oracle_AP50": om["AP50"] * 100.0,
                "headroom_AP50": (om["AP50"] - bm["AP50"]) * 100.0,
                "base_mAP": bm["mAP"] * 100.0,
                "oracle_mAP": om["mAP"] * 100.0,
                "tp_frames": n_tp,
                "wrong_cls_only_frames": n_wc,
                "loc_miss_frames": n_miss,
            }

        per_seed[f"seed{s}"] = {
            "base": base_m,
            "oracle": ora_m,
            "frames_with_relabel": len(changed_frames),
            "groups": grp_res,
        }
        print(
            f"  [Oracle-Cls s{s}] base={base_m['AP50']*100:.2f}% -> oracle={ora_m['AP50']*100:.2f}% "
            f"(+{ (ora_m['AP50']-base_m['AP50'])*100:.2f} pp, relabel={len(changed_frames)})",
            flush=True,
        )

    base_ap8 = [per_seed[f"seed{s}"]["base"]["AP50"] * 100.0 for s in SEEDS]
    ora_ap8 = [per_seed[f"seed{s}"]["oracle"]["AP50"] * 100.0 for s in SEEDS]
    base_m8 = [per_seed[f"seed{s}"]["base"]["mAP"] * 100.0 for s in SEEDS]
    ora_m8 = [per_seed[f"seed{s}"]["oracle"]["mAP"] * 100.0 for s in SEEDS]

    group_summary = {}
    for g in coco_by_group:
        group_summary[g] = {
            "frames": len(iids_by_group[g]),
            "base_AP50": mean_sd([per_seed[f"seed{s}"]["groups"][g]["base_AP50"] for s in SEEDS]),
            "oracle_AP50": mean_sd([per_seed[f"seed{s}"]["groups"][g]["oracle_AP50"] for s in SEEDS]),
            "headroom_AP50": paired_ci(
                [per_seed[f"seed{s}"]["groups"][g]["oracle_AP50"] for s in SEEDS],
                [per_seed[f"seed{s}"]["groups"][g]["base_AP50"] for s in SEEDS],
            ),
            "tp_mean": float(np.mean([per_seed[f"seed{s}"]["groups"][g]["tp_frames"] for s in SEEDS])),
            "wrong_cls_only_mean": float(np.mean([per_seed[f"seed{s}"]["groups"][g]["wrong_cls_only_frames"] for s in SEEDS])),
            "loc_miss_mean": float(np.mean([per_seed[f"seed{s}"]["groups"][g]["loc_miss_frames"] for s in SEEDS])),
        }

    return {
        "per_seed": per_seed,
        "summary_8seed": {
            "base_AP50": mean_sd(base_ap8),
            "oracle_AP50": mean_sd(ora_ap8),
            "headroom_AP50": paired_ci(ora_ap8, base_ap8),
            "base_mAP": mean_sd(base_m8),
            "oracle_mAP": mean_sd(ora_m8),
            "headroom_mAP": paired_ci(ora_m8, base_m8),
            "groups": group_summary,
        },
        "summary_3seed": {
            "base_AP50": mean_sd(base_ap8[:3]),
            "oracle_AP50": mean_sd(ora_ap8[:3]),
        },
    }


def run_rule_baselines_8seed(
    son_coco: COCO,
    lite_root: Path,
    cam_top1_by_lv: Dict[str, Dict[int, Dict[str, Any]]],
    w_by_rule_lv: Dict[str, Dict[str, Dict[int, float]]],
) -> Dict[str, Any]:
    per_seed: Dict[str, Any] = {}
    for s in SEEDS:
        base_preds = read_json(lite_root / f"b0-sonaraug-seed{s}" / "val1531_dinf_predictions.json")
        res_s: Dict[str, Dict[str, Any]] = {r: {} for r, _ in RULE_SPECS}
        for lv in ALL_LEVELS:
            for rname, alpha in RULE_SPECS:
                wmap = w_by_rule_lv[rname][lv]
                fused = apply_rule_rescoring(base_preds, cam_top1_by_lv[lv], wmap, alpha=alpha)
                m = coco_eval(son_coco, fused)
                res_s[rname][lv] = {**m, "mean_w": float(np.mean(list(wmap.values())))}
        per_seed[f"seed{s}"] = res_s
        print(
            f"  [Rules s{s}] d0: "
            + " ".join(f"{r}={res_s[r]['d0']['AP50']*100:.2f}" for r, _ in RULE_SPECS)
            + " | ood_d5: "
            + " ".join(f"{r}={res_s[r]['ood_d5_veil']['AP50']*100:.2f}" for r, _ in RULE_SPECS),
            flush=True,
        )

    summary_8: Dict[str, Any] = {}
    summary_3: Dict[str, Any] = {}
    for rname, _ in RULE_SPECS:
        summary_8[rname] = {}
        summary_3[rname] = {}
        for lv in ALL_LEVELS:
            ap8 = [per_seed[f"seed{s}"][rname][lv]["AP50"] * 100.0 for s in SEEDS]
            m8 = [per_seed[f"seed{s}"][rname][lv]["mAP"] * 100.0 for s in SEEDS]
            mw = float(per_seed["seed0"][rname][lv]["mean_w"])
            summary_8[rname][lv] = {"AP50": mean_sd(ap8), "mAP": mean_sd(m8), "mean_w": mw}
            summary_3[rname][lv] = {"AP50": mean_sd(ap8[:3]), "mAP": mean_sd(m8[:3]), "mean_w": mw}

    return {"per_seed": per_seed, "summary_8seed": summary_8, "summary_3seed": summary_3}


@torch.no_grad()
def run_postnms_and_betasweep_8seed(
    val_recs: List[Dict[str, Any]],
    son_coco: COCO,
    lite_root: Path,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Single clean pass over Val1531 to evaluate:
       - Post-NMS (alpha=0.25 & alpha=0.60) on all 10 levels for all 8 seeds (using exact trained DQE-v2 gate)
       - Beta sweep on d0 for all 8 seeds (plus exact check at learned_beta vs saved val1531_d0_predictions.json)
    """
    # Preload image bytes into RAM once to make 8 seeds x 10 levels blazing fast
    img_cache: Dict[str, bytes] = {}
    for rec in val_recs:
        for key in ("sonar_path", "camera_path"):
            p = rec[key]
            if p not in img_cache:
                img_cache[p] = Path(p).read_bytes()

    # Load all 8 models' lightweight DQE/gate info & run per-level camera backbone ONCE!
    # Wait: every seed's model.camera is IDENTICAL frozen Bcam-deg-regime!
    # Verify bitwise equality of model.camera across all 8 seeds, then extract (cam_feats, cam_evid, cam_conf) once per level!
    models: Dict[int, lite.DACMOLDLiteModel] = {}
    for s in SEEDS:
        models[s] = load_lite_model(lite_root / f"b0-sonaraug-seed{s}" / "raw_epoch_20.pth", device)

    # Assert bitwise equality of camera across all 8 seeds
    ref_cam_sd = models[0].camera.state_dict()
    for s in SEEDS[1:]:
        cur_sd = models[s].camera.state_dict()
        max_d = max(float((ref_cam_sd[k] - cur_sd[k]).abs().max().item()) for k in ref_cam_sd)
        assert max_d == 0.0, f"Camera weights differ for seed {s}: {max_d}"
    print("[Gate] Verified model.camera bitwise identical across all 8 B0-SonarAug+DA-BLOG checkpoints.", flush=True)

    # Load saved dinf predictions for Post-NMS base (matches exact raw_head_outs predict_by_feat; we'll verify seed0 diff == 0)
    dinf_preds_by_seed = {
        s: read_json(lite_root / f"b0-sonaraug-seed{s}" / "val1531_dinf_predictions.json")
        for s in SEEDS
    }

    postnms_per_seed: Dict[str, Dict[str, Dict[str, Any]]] = {
        f"seed{s}": {"alpha_0.25": {}, "alpha_0.60": {}} for s in SEEDS
    }
    beta_per_seed: Dict[str, Any] = {}

    # 1) Beta sweep on d0 (streaming batch-by-batch across all 8 seeds to save RAM)
    print("[BetaSweep] Running 8-seed beta sweep on Val1531 d0...", flush=True)
    ds_d0 = PairedPhase25Dataset(val_recs, train=False, fixed_level="d0", return_d0_pair=False, img_cache=img_cache)
    dl_d0 = torch.utils.data.DataLoader(
        ds_d0, batch_size=16, shuffle=False, num_workers=0, pin_memory=False, collate_fn=collate_p25
    )

    learned_betas = {s: float(models[s].cls_gate.current_beta().item()) for s in SEEDS}
    preds_by_seed_key: Dict[int, Dict[str, List[Dict[str, Any]]]] = {
        s: {**{f"{b:.1f}": [] for b in BETAS}, "learned": []} for s in SEEDS
    }

    for batch in dl_d0:
        son_imgs = batch["son_imgs"].to(device)
        cam_imgs = batch["cam_imgs"].to(device)
        cam_iqm = batch["iqm_vecs"].to(device)
        cam_valid = batch["cam_valid"].to(device)
        cam_valid_hw = batch["cam_valid_hw"]
        son_metas = batch["son_metas"]
        iids = [int(meta["image_id"]) for meta in son_metas]

        cam_img_max = cam_imgs.amax(dim=(1, 2, 3))
        cam_feats = models[0].camera.extract_feat(cam_imgs)
        cam_cls, _, cam_obj = models[0].camera.bbox_head(cam_feats)
        cam_evid, cam_conf = summarize_camera_head(cam_cls, cam_obj, cam_valid_hw)

        cam_max_obj = cam_conf[:, 0]
        evid_sum = cam_evid.sum(dim=-1, keepdim=True)
        has_fg = ((cam_max_obj > 0.05) & (evid_sum.squeeze(-1) > 1e-6)).to(cam_valid.dtype)
        p_cam = cam_evid / evid_sum.clamp_min(1e-6)
        sign_term = 2.0 * p_cam[:, :, None, None] - 1.0

        for s in SEEDS:
            m_s = models[s]
            son_feats = m_s.sonar.extract_feat(son_imgs)
            son_cls, son_bbox, son_obj = m_s.sonar.bbox_head(son_feats)
            gate, _ = m_s.dqe(
                cam_feats=cam_feats,
                iqm_vec=cam_iqm,
                cam_conf=cam_conf,
                camera_valid=cam_valid,
                cam_img_max=cam_img_max,
            )

            all_betas = list(BETAS) + [learned_betas[s]]
            for b_idx, b in enumerate(all_betas):
                key = "learned" if b_idx == len(BETAS) else f"{b:.1f}"
                if b == 0.0:
                    fused_cls = son_cls
                else:
                    w = (b * gate * has_fg)[:, None, None, None]
                    active = w > 0.0
                    delta = w * sign_term
                    fused_cls = [torch.where(active, cl + delta, cl) for cl in son_cls]
                preds = m_s.sonar.bbox_head.predict_by_feat(
                    fused_cls, son_bbox, son_obj, batch_img_metas=son_metas, rescale=True
                )
                preds_by_seed_key[s][key].extend(preds_to_coco(preds, iids))

    for s in SEEDS:
        learned_beta = learned_betas[s]
        metrics_s: Dict[str, Any] = {}
        for b in BETAS:
            bk = f"{b:.1f}"
            metrics_s[bk] = coco_eval(son_coco, preds_by_seed_key[s][bk])
        learned_m = coco_eval(son_coco, preds_by_seed_key[s]["learned"])

        # Parity check against archived status.json
        arch_status = read_json(lite_root / f"b0-sonaraug-seed{s}" / "status.json")
        arch_levels = arch_status["final_val1531"]["levels"]
        arch_d0_ap50 = arch_levels["d0"]["AP50"] * 100.0
        arch_dinf_ap50 = arch_levels["dinf"]["AP50"] * 100.0
        diff_d0 = abs(learned_m["AP50"] * 100.0 - arch_d0_ap50)
        diff_dinf = abs(metrics_s["0.0"]["AP50"] * 100.0 - arch_dinf_ap50)
        assert diff_d0 < 0.05, f"seed{s} learned_beta d0 mismatch: {learned_m['AP50']*100:.4f} vs {arch_d0_ap50:.4f}"
        assert diff_dinf < 0.05, f"seed{s} beta=0 dinf mismatch: {metrics_s['0.0']['AP50']*100:.4f} vs {arch_dinf_ap50:.4f}"

        beta_per_seed[f"seed{s}"] = {
            "learned_beta": learned_beta,
            "learned_metrics": learned_m,
            "archived_d0_AP50": arch_d0_ap50,
            "parity_diff_d0_pp": diff_d0,
            "parity_diff_dinf_pp": diff_dinf,
            "sweep": metrics_s,
        }
        print(
            f"  [BetaSweep s{s}] learned={learned_beta:.3f} ({learned_m['AP50']*100:.2f}%, diff={diff_d0:.4f}) | "
            + " ".join(f"b{int(b)}={metrics_s[f'{b:.1f}']['AP50']*100:.2f}" for b in (0, 2, 4, 6, 8, 10, 12, 15, 20)),
            flush=True,
        )

    # 2) Post-NMS ablation across all 10 levels & all 8 seeds (reuse single camera pass per level!)
    print("[Post-NMS] Running 8-seed x 10-level Post-NMS ablation using exact trained DQE-v2 gates...", flush=True)
    for lv in ALL_LEVELS:
        ds_lv = PairedPhase25Dataset(val_recs, train=False, fixed_level=lv, return_d0_pair=False, img_cache=img_cache)
        dl_lv = torch.utils.data.DataLoader(
            ds_lv, batch_size=16, shuffle=False, num_workers=0, pin_memory=False, collate_fn=collate_p25
        )
        # Extract shared camera evidence & per-seed DQE gate for this level
        cam_top1_by_iid: Dict[int, Dict[str, Any]] = {}
        eff_w_by_seed: Dict[int, Dict[int, float]] = {s: {} for s in SEEDS}
        gate_vals_by_seed: Dict[int, List[float]] = {s: [] for s in SEEDS}

        for batch in dl_lv:
            cam_imgs = batch["cam_imgs"].to(device)
            cam_iqm = batch["iqm_vecs"].to(device)
            cam_valid = batch["cam_valid"].to(device)
            cam_valid_hw = batch["cam_valid_hw"]
            son_metas = batch["son_metas"]

            cam_img_max = cam_imgs.amax(dim=(1, 2, 3))
            cam_feats = models[0].camera.extract_feat(cam_imgs)
            cam_cls, _, cam_obj = models[0].camera.bbox_head(cam_feats)
            cam_evid, cam_conf = summarize_camera_head(cam_cls, cam_obj, cam_valid_hw)

            cam_max_obj = cam_conf[:, 0]
            evid_sum = cam_evid.sum(dim=-1, keepdim=True)
            has_fg_t = ((cam_max_obj > 0.05) & (evid_sum.squeeze(-1) > 1e-6)).to(cam_valid.dtype)
            p_cam_list = (cam_evid / evid_sum.clamp_min(1e-6)).cpu().tolist()

            for meta, pc in zip(son_metas, p_cam_list):
                iid = int(meta["image_id"])
                best_c = int(max(range(len(pc)), key=lambda idx: pc[idx]))
                cam_top1_by_iid[iid] = {"category_id": best_c + 1, "score": float(pc[best_c])}

            for s in SEEDS:
                g, _ = models[s].dqe(
                    cam_feats=cam_feats,
                    iqm_vec=cam_iqm,
                    cam_conf=cam_conf,
                    camera_valid=cam_valid,
                    cam_img_max=cam_img_max,
                )
                eff_w = (g * has_fg_t).cpu().tolist()
                g_list = g.cpu().tolist()
                for meta, gv, wv in zip(son_metas, g_list, eff_w):
                    iid = int(meta["image_id"])
                    gate_vals_by_seed[s].append(float(gv))
                    eff_w_by_seed[s][iid] = float(wv)

        for s in SEEDS:
            base_preds = dinf_preds_by_seed[s]
            g_mean = float(np.mean(gate_vals_by_seed[s]))
            for alpha in (0.25, 0.60):
                post_preds = apply_rule_rescoring(base_preds, cam_top1_by_iid, eff_w_by_seed[s], alpha=alpha)
                m = coco_eval(son_coco, post_preds)
                m["gate_mean"] = g_mean
                postnms_per_seed[f"seed{s}"][f"alpha_{alpha:.2f}"][lv] = m

        ap_025 = [postnms_per_seed[f"seed{s}"]["alpha_0.25"][lv]["AP50"] * 100.0 for s in SEEDS]
        ap_060 = [postnms_per_seed[f"seed{s}"]["alpha_0.60"][lv]["AP50"] * 100.0 for s in SEEDS]
        g_avg = float(np.mean([postnms_per_seed[f"seed{s}"]["alpha_0.25"][lv]["gate_mean"] for s in SEEDS]))
        print(
            f"  [Post-NMS {lv:15s}] 8-seed AP50: a0.25={np.mean(ap_025):.2f}% | a0.60={np.mean(ap_060):.2f}% | g={g_avg:.4f}",
            flush=True,
        )

    # Summarize Post-NMS & Beta sweep
    postnms_sum8: Dict[str, Any] = {"alpha_0.25": {}, "alpha_0.60": {}}
    postnms_sum3: Dict[str, Any] = {"alpha_0.25": {}, "alpha_0.60": {}}
    for ak in ("alpha_0.25", "alpha_0.60"):
        for lv in ALL_LEVELS:
            ap8 = [postnms_per_seed[f"seed{s}"][ak][lv]["AP50"] * 100.0 for s in SEEDS]
            m8 = [postnms_per_seed[f"seed{s}"][ak][lv]["mAP"] * 100.0 for s in SEEDS]
            g8 = [postnms_per_seed[f"seed{s}"][ak][lv]["gate_mean"] for s in SEEDS]
            postnms_sum8[ak][lv] = {"AP50": mean_sd(ap8), "mAP": mean_sd(m8), "gate_mean": float(np.mean(g8))}
            postnms_sum3[ak][lv] = {"AP50": mean_sd(ap8[:3]), "mAP": mean_sd(m8[:3]), "gate_mean": float(np.mean(g8[:3]))}

    beta_sum8: Dict[str, Any] = {}
    beta_sum3: Dict[str, Any] = {}
    for b in BETAS:
        bk = f"{b:.1f}"
        ap8 = [beta_per_seed[f"seed{s}"]["sweep"][bk]["AP50"] * 100.0 for s in SEEDS]
        m8 = [beta_per_seed[f"seed{s}"]["sweep"][bk]["mAP"] * 100.0 for s in SEEDS]
        beta_sum8[bk] = {"AP50": mean_sd(ap8), "mAP": mean_sd(m8)}
        beta_sum3[bk] = {"AP50": mean_sd(ap8[:3]), "mAP": mean_sd(m8[:3])}
    learned_ap8 = [beta_per_seed[f"seed{s}"]["learned_metrics"]["AP50"] * 100.0 for s in SEEDS]
    learned_m8 = [beta_per_seed[f"seed{s}"]["learned_metrics"]["mAP"] * 100.0 for s in SEEDS]
    beta_sum8["learned"] = {
        "beta": mean_sd([beta_per_seed[f"seed{s}"]["learned_beta"] for s in SEEDS]),
        "AP50": mean_sd(learned_ap8),
        "mAP": mean_sd(learned_m8),
    }
    beta_sum3["learned"] = {
        "beta": mean_sd([beta_per_seed[f"seed{s}"]["learned_beta"] for s in SEEDS[:3]]),
        "AP50": mean_sd(learned_ap8[:3]),
        "mAP": mean_sd(learned_m8[:3]),
    }

    return (
        {"per_seed": postnms_per_seed, "summary_8seed": postnms_sum8, "summary_3seed": postnms_sum3},
        {"betas": list(BETAS), "per_seed": beta_per_seed, "summary_8seed": beta_sum8, "summary_3seed": beta_sum3},
    )


def main() -> None:
    t0 = time.time()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    inputs = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    run_root = ROOT / "runs/uxo-sonar-regime-fusion-lite"
    lite_root = run_root / "wave2-sonaraug-lite"
    out_dir = lite_root / "controls-val1531"
    out_dir.mkdir(parents=True, exist_ok=True)

    val_recs = regime.load_split_records("val")
    assert len(val_recs) == 1531, f"Expected 1531 val recs, got {len(val_recs)}"
    # Attach sonar_regime from recordings.csv
    rec_to_regime: Dict[str, str] = {}
    with open(regime.SPLIT_DIR / "recordings.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rec_to_regime[row["recording"]] = row["sonar_regime"]
    for r in val_recs:
        r["sonar_regime"] = rec_to_regime[r["recording"]]
    son_coco = regime.build_gt_coco(val_recs, "sonar")
    cam_coco = regime.build_gt_coco(val_recs, "camera")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ---- Gate 0: Camera branch parity between wave2-sonaraug-lite and 8seed-b8 ----
    print("[Gate 0] Checking camera weight parity between wave2-sonaraug-lite and 8seed-b8...", flush=True)
    m_aug0 = load_lite_model(lite_root / "b0-sonaraug-seed0/raw_epoch_20.pth", device)
    m_b0 = load_lite_model(run_root / "8seed-b8/b0-sonar-seed0/raw_epoch_20.pth", device)
    cam_max_diff = max(
        float((m_aug0.camera.state_dict()[k] - m_b0.camera.state_dict()[k]).abs().max().item())
        for k in m_aug0.camera.state_dict()
    )
    assert cam_max_diff == 0.0, f"Camera weights differ vs 8seed-b8: {cam_max_diff}"
    print(f"  [PASS] camera max diff vs 8seed-b8 = {cam_max_diff}", flush=True)

    # ---- Compute 10-level Bcam-deg-regime predictions & IQM ----
    print("[Camera] Running frozen Bcam-deg-regime 10-level predictions on Val1531...", flush=True)
    cam_top1_by_lv, cam_metrics_by_lv = compute_camera_10level_predictions(
        m_aug0.camera, val_recs, cam_coco, device, out_dir / "bcam_cache"
    )
    # Parity check against published Bcam-deg Val1531 numbers (92.69 / 93.96 / 93.32 / 7.03)
    expected_cam = {"d0": 92.69, "d2": 93.96, "cast": 93.32, "ood_d5_veil": 7.03}
    cam_parity = {}
    for lv, exp_val in expected_cam.items():
        got = cam_metrics_by_lv[lv]["AP50"] * 100.0
        diff = abs(got - exp_val)
        cam_parity[lv] = {"expected": exp_val, "got": got, "abs_diff_pp": diff}
        assert diff < 0.10, f"Bcam-deg {lv} mismatch: got {got:.4f}% vs expected {exp_val:.2f}%"
    print(f"  [PASS] Bcam-deg 10-level parity verified: {cam_parity}", flush=True)

    iqm_by_lv = compute_iqm_10levels(val_recs, out_dir / "val1531_iqm_10levels.json")
    w_by_rule_lv = build_rule_weights(val_recs, iqm_by_lv)

    # ---- Gate 1: Verify Rule-Fixed parity against 5090 diag-rules-val1531.json on b0-sonar-seed0 ----
    print("[Gate 1] Verifying Rule-Fixed parity against historical 5090 diag-rules-val1531.json...", flush=True)
    hist_rules = read_json(run_root / "diag-rules-val1531.json")["rule_baselines_10levels"]["b0-sonar-seed0"]
    # Generate b0-sonar-seed0 dinf predictions once using m_b0.sonar
    ds_s0 = PairedPhase25Dataset(val_recs, train=False, fixed_level="dinf", return_d0_pair=False)
    dl_s0 = torch.utils.data.DataLoader(
        ds_s0, batch_size=16, shuffle=False, num_workers=0, pin_memory=False, collate_fn=collate_p25
    )
    b0_s0_preds = []
    with torch.no_grad():
        for batch in dl_s0:
            outs = m_b0.sonar.predict(batch["son_imgs"].to(device), batch["son_metas"], rescale=True)
            b0_s0_preds.extend(preds_to_coco(outs, [int(m["image_id"]) for m in batch["son_metas"]]))
    rule_parity = {}
    for lv in ("d0", "ood_d5_veil", "ood_marine_snow"):
        fused = apply_rule_rescoring(b0_s0_preds, cam_top1_by_lv[lv], w_by_rule_lv["Rule-Fixed"][lv], alpha=0.25)
        got = coco_eval(son_coco, fused)["AP50"] * 100.0
        exp = hist_rules["Rule-Fixed"][lv]["AP50"] * 100.0
        diff = abs(got - exp)
        rule_parity[lv] = {"historical_5090": exp, "local_recompute": got, "abs_diff_pp": diff}
        assert diff < 0.05, f"Rule-Fixed parity failed on {lv}: {got:.4f} vs {exp:.4f}"
    print(f"  [PASS] Historical 5090 Rule-Fixed parity verified: {rule_parity}", flush=True)
    del m_aug0, m_b0
    torch.cuda.empty_cache()

    # ---- Task 3.1: 8-seed Oracle-Cls ----
    print("\n[Task 3.1] Running 8-seed Oracle-Cls on B0-SonarAug...", flush=True)
    oracle_res = run_oracle_cls_8seed(val_recs, son_coco, lite_root)
    hist_ora3 = read_json(run_root / "wave2/b0-sonaraug/oracle-cls-val1531.json")["summary"]["oracle_AP50_mean"]
    ora3_diff = abs(oracle_res["summary_3seed"]["oracle_AP50"]["mean"] - hist_ora3)
    assert ora3_diff < 0.01, f"3-seed Oracle-Cls mismatch: {oracle_res['summary_3seed']['oracle_AP50']['mean']} vs {hist_ora3}"
    print(f"  [PASS] 3-seed Oracle-Cls parity diff = {ora3_diff:.6f} pp", flush=True)

    # ---- Task 3.2: 8-seed 5 Rule Baselines x 10 levels ----
    print("\n[Task 3.2] Running 8-seed x 10-level 5 rule baselines on B0-SonarAug...", flush=True)
    rules_res = run_rule_baselines_8seed(son_coco, lite_root, cam_top1_by_lv, w_by_rule_lv)

    # ---- Task 3.3 & 3.4: Post-NMS (10 levels) & Beta sweep (d0) ----
    print("\n[Task 3.3 & 3.4] Running 8-seed Post-NMS & Beta sweep on B0-SonarAug+DA-BLOG...", flush=True)
    postnms_res, beta_res = run_postnms_and_betasweep_8seed(val_recs, son_coco, lite_root, device)

    # ---- Paired comparisons vs archived 8-seed DA-BLOG ----
    dablog_d0_ap = []
    dablog_d0_m = []
    dablog_dinf_ap = []
    dablog_ood_d5_ap = []
    dablog_snow_ap = []
    for s in SEEDS:
        st = read_json(lite_root / f"b0-sonaraug-seed{s}/status.json")["final_val1531"]["levels"]
        dablog_d0_ap.append(st["d0"]["AP50"] * 100.0)
        dablog_d0_m.append(st["d0"]["mAP"] * 100.0)
        dablog_dinf_ap.append(st["dinf"]["AP50"] * 100.0)
        dablog_ood_d5_ap.append(st["ood_d5_veil"]["AP50"] * 100.0)
        dablog_snow_ap.append(st["ood_marine_snow"]["AP50"] * 100.0)

    ora_ap = [oracle_res["per_seed"][f"seed{s}"]["oracle"]["AP50"] * 100.0 for s in SEEDS]
    post025_d0_ap = [postnms_res["per_seed"][f"seed{s}"]["alpha_0.25"]["d0"]["AP50"] * 100.0 for s in SEEDS]
    post025_d0_m = [postnms_res["per_seed"][f"seed{s}"]["alpha_0.25"]["d0"]["mAP"] * 100.0 for s in SEEDS]
    post060_d0_ap = [postnms_res["per_seed"][f"seed{s}"]["alpha_0.60"]["d0"]["AP50"] * 100.0 for s in SEEDS]
    post060_d0_m = [postnms_res["per_seed"][f"seed{s}"]["alpha_0.60"]["d0"]["mAP"] * 100.0 for s in SEEDS]

    paired = {
        "DABLOG_d0_vs_dinf_AP50": paired_ci(dablog_d0_ap, dablog_dinf_ap),
        "DABLOG_d0_vs_OracleCls_AP50": paired_ci(dablog_d0_ap, ora_ap),
        "DABLOG_d0_vs_PostNMS_a025_AP50": paired_ci(dablog_d0_ap, post025_d0_ap),
        "DABLOG_d0_vs_PostNMS_a025_mAP": paired_ci(dablog_d0_m, post025_d0_m),
        "DABLOG_d0_vs_PostNMS_a060_AP50": paired_ci(dablog_d0_ap, post060_d0_ap),
        "DABLOG_d0_vs_PostNMS_a060_mAP": paired_ci(dablog_d0_m, post060_d0_m),
    }
    for rname, _ in RULE_SPECS:
        r_d0 = [rules_res["per_seed"][f"seed{s}"][rname]["d0"]["AP50"] * 100.0 for s in SEEDS]
        r_d5 = [rules_res["per_seed"][f"seed{s}"][rname]["ood_d5_veil"]["AP50"] * 100.0 for s in SEEDS]
        paired[f"DABLOG_d0_vs_{rname}_AP50"] = paired_ci(dablog_d0_ap, r_d0)
        paired[f"DABLOG_ood_d5_vs_{rname}_AP50"] = paired_ci(dablog_ood_d5_ap, r_d5)
        paired[f"{rname}_d0_vs_dinf_AP50"] = paired_ci(r_d0, dablog_dinf_ap)
        paired[f"{rname}_ood_d5_vs_dinf_AP50"] = paired_ci(r_d5, dablog_dinf_ap)

    # Save concise summary + full details
    full_out = {
        "experiment": "uxo-sonaraug-fusion-controls-val1531",
        "split": "Val1531",
        "seeds": list(SEEDS),
        "test_content_read": False,
        "elapsed_seconds": round(time.time() - t0, 2),
        "parity_gates": {
            "camera_max_diff_vs_8seed_b8": cam_max_diff,
            "camera_10level_parity": cam_parity,
            "rule_fixed_5090_parity": rule_parity,
            "oracle_cls_3seed_diff_pp": ora3_diff,
            "all_passed": True,
        },
        "bcam_deg_10levels": cam_metrics_by_lv,
        "dablog_archived_8seed": {
            "d0_AP50": mean_sd(dablog_d0_ap),
            "d0_mAP": mean_sd(dablog_d0_m),
            "dinf_AP50": mean_sd(dablog_dinf_ap),
            "ood_d5_AP50": mean_sd(dablog_ood_d5_ap),
            "ood_snow_AP50": mean_sd(dablog_snow_ap),
        },
        "paired_comparisons_8seed": paired,
        "oracle_cls": oracle_res,
        "rule_baselines_10levels": rules_res,
        "postnms_10levels": postnms_res,
        "beta_sweep_d0": beta_res,
    }
    write_json(out_dir / "summary.json", full_out)
    print(f"\nALL DONE in {time.time() - t0:.1f}s -> {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
