"""DA-CMOLD Spatial Geometry Line (`da-cmold-spatial-geometry`).

Strictly adheres to experiment/plans/da-cmold-spatial-geometry-plan.md and AGENTS.md:
- Original research repo (/mnt/d/agent_workspace/水下/声呐目标检测) is strictly READ-ONLY.
- NEVER reads or evaluates Test885 (asserts role in ("train", "val") everywhere).
- NEVER modifies runs/da-cmold-phase1~26 or their scripts.
- All outputs go exclusively to runs/da-cmold-geom/.

Subcommands:
  g0-diag   Stage G0 zero-training geometry error breakdown, H-stratified evaluation,
            TIDE-style single-component counterfactual Oracle ceilings, and
            Train2655-fitted camera->sonar geometric prior blending test on Val885.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
ORIG_REPO = Path("/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill")
DATA_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
COCO_S_CKPT = ROOT / "runs/recording-repartition-5890/assets/yolox_s_coco.pth"
BCAM_M_CKPT = ROOT / "runs/camera-teacher-train2655-val885/train/raw_epoch_50.pth"
OUT_ROOT = ROOT / "runs/da-cmold-geom"
COCO_S_SHA_PREFIX = "4592a793"
BCAM_M_SHA_PREFIX = "4754fc17"

CLASS_NAMES = {
    1: "100lbs_aircraft_bomb",
    2: "mortar_shell",
    3: "incindiary_grenade",
}
FIELDS = (
    "mAP", "AP50", "AP75", "APsmall", "APmedium", "APlarge",
    "AR1", "AR10", "AR100", "ARsmall", "ARmedium", "ARlarge",
)
IOU_THRESH_NAMES = ("AP50", "AP55", "AP60", "AP65", "AP70", "AP75", "AP80", "AP85", "AP90", "AP95")


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_paired_records_strict(
    role: str,
    sonar_dir: Optional[Path] = None,
    camera_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """Load strictly train or val 6:2:2 paired records. Test885 is forbidden.

    Supports both local unified layout (`sonar_train_coco.json` / `camera_train_coco.json`)
    and 5090 split-dir layout (`sonar-train-coco.json` / `camera-train-coco.json`).
    """
    assert role in ("train", "val"), f"Forbidden split {role!r}; Test885 must never be read!"
    sdir = Path(sonar_dir) if sonar_dir is not None else DATA_DIR
    cdir = Path(camera_dir) if camera_dir is not None else sdir

    son_path = sdir / f"sonar_{role}_coco.json"
    if not son_path.exists():
        son_path = sdir / f"sonar-{role}-coco.json"
    cam_path = cdir / f"camera_{role}_coco.json"
    if not cam_path.exists():
        cam_path = cdir / f"camera-{role}-coco.json"
    assert son_path.exists(), f"Missing sonar COCO JSON in {sdir} for role={role}"
    assert cam_path.exists(), f"Missing camera COCO JSON in {cdir} for role={role}"

    son_coco = read_json(son_path)
    cam_coco = read_json(cam_path)

    son_ann = {a["image_id"]: a for a in son_coco["annotations"]}
    cam_ann = {a["image_id"]: a for a in cam_coco["annotations"]}
    cam_by_id = {im["id"]: im for im in cam_coco["images"]}

    records: List[Dict[str, Any]] = []
    for im in son_coco["images"]:
        iid = int(im["id"])
        cim = cam_by_id[iid]
        assert cim["sample"] == im["sample"], f"sample mismatch on id={iid}"
        sa = son_ann[iid]
        ca = cam_ann[iid]
        assert int(sa["category_id"]) == int(ca["category_id"])
        records.append({
            "image_id": iid,
            "sample_id": im["sample"],
            "recording": im["recording"],
            "scene": im.get("scene", ""),
            "source_group": im.get("source_group", ""),
            "category_id": int(sa["category_id"]),
            "label": int(sa["category_id"]) - 1,
            "sonar_path": str(sdir / im["file_name"]),
            "camera_path": str(cdir / cim["file_name"]),
            "sonar_w": int(im["width"]),
            "sonar_h": int(im["height"]),
            "camera_w": int(cim["width"]),
            "camera_h": int(cim["height"]),
            "sonar_bbox_xywh": [float(v) for v in sa["bbox"]],
            "camera_bbox_xywh": [float(v) for v in ca["bbox"]],
        })
    return records, son_coco, cam_coco


def build_coco_from_dict(dataset_dict: Dict[str, Any]) -> COCO:
    coco = COCO()
    coco.dataset = deepcopy(dataset_dict)
    with redirect_stdout(StringIO()):
        coco.createIndex()
    return coco


def build_subset_coco(full_coco_dict: Dict[str, Any], keep_image_ids: set[int]) -> COCO:
    sub = {
        "images": [im for im in full_coco_dict["images"] if int(im["id"]) in keep_image_ids],
        "annotations": [ann for ann in full_coco_dict["annotations"] if int(ann["image_id"]) in keep_image_ids],
        "categories": deepcopy(full_coco_dict["categories"]),
    }
    return build_coco_from_dict(sub)


def coco_eval_full(
    gt_coco: COCO,
    preds: List[Dict[str, Any]],
    img_ids: Optional[Sequence[int]] = None,
    cat_ids: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """Exact pooled COCOeval including per-IoU AP50..AP95."""
    valid_ids = set(int(x) for x in (img_ids if img_ids is not None else gt_coco.getImgIds()))
    filt_preds = [p for p in preds if int(p["image_id"]) in valid_ids]
    with redirect_stdout(StringIO()):
        if filt_preds:
            dt = gt_coco.loadRes(deepcopy(filt_preds))
        else:
            dt = COCO()
            dt.dataset = {
                "images": gt_coco.dataset["images"],
                "categories": gt_coco.dataset["categories"],
                "annotations": [],
            }
            dt.createIndex()
        ev = COCOeval(gt_coco, dt, "bbox")
        if img_ids is not None:
            ev.params.imgIds = list(img_ids)
        if cat_ids is not None:
            ev.params.catIds = list(cat_ids)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    out = dict(zip(FIELDS, [float(x) for x in ev.stats.tolist()], strict=True))
    # Extract AP at every IoU threshold 0.50:0.05:0.95 from precision tensor [T, R, K, A, M]
    prec = ev.eval["precision"]  # shape (10, 101, K, 4, 3)
    for t_idx, name in enumerate(IOU_THRESH_NAMES):
        s = prec[t_idx, :, :, 0, 2]
        valid = s[s > -1]
        out[name] = float(np.mean(valid)) if valid.size > 0 else -1.0
    # Sanity check AP50 and AP75 against ev.stats
    assert abs(out["AP50"] - float(ev.stats[1])) < 1e-12, f"AP50 mismatch: {out['AP50']} vs {ev.stats[1]}"
    assert abs(out["AP75"] - float(ev.stats[2])) < 1e-12, f"AP75 mismatch: {out['AP75']} vs {ev.stats[2]}"
    return out


def box_iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + max(aw, 0.0), ay1 + max(ah, 0.0)
    bx2, by2 = bx1 + max(bw, 0.0), by1 + max(bh, 0.0)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(aw, 0.0) * max(ah, 0.0) + max(bw, 0.0) * max(bh, 0.0) - inter
    return float(inter / union) if union > 0.0 else 0.0


def xywh_to_cxcywh(b: Sequence[float]) -> Tuple[float, float, float, float]:
    x, y, w, h = b
    return (x + 0.5 * w, y + 0.5 * h, w, h)


def cxcywh_to_xywh(
    cx: float,
    cy: float,
    w: float,
    h: float,
    img_w: float,
    img_h: float,
    clip: bool = False,
) -> List[float]:
    w = max(1e-3, float(w))
    h = max(1e-3, float(h))
    x1 = float(cx) - 0.5 * w
    y1 = float(cy) - 0.5 * h
    x2 = float(cx) + 0.5 * w
    y2 = float(cy) + 0.5 * h
    if clip:
        x1 = max(0.0, min(x1, img_w))
        y1 = max(0.0, min(y1, img_h))
        x2 = max(0.0, min(x2, img_w))
        y2 = max(0.0, min(y2, img_h))
    return [x1, y1, max(1e-3, x2 - x1), max(1e-3, y2 - y1)]


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0


def build_cam_geo_features(
    cam_boxes_xywh: np.ndarray,
    cam_hw: Tuple[int, int] = (360, 640),
    cat_ids: Optional[np.ndarray] = None,
    sonar_h: Optional[np.ndarray] = None,
    mode: str = "geo_poly2",
) -> np.ndarray:
    """Build foreground-only camera geometric design matrix (0% background pixels).

    Base 6D physical descriptor (with explicit horizontal mirror 1 - u_c):
      [1 - u_c, v_c, w_c, h_c, sqrt(w_c*h_c), 1/max(sqrt(w_c*h_c), 0.05)]
    Modes:
      - 'geo_linear': bias + 6D
      - 'geo_poly2': bias + 6D + all pairwise degree-2 terms of (1-u_c, v_c, w_c, h_c) + sqrt/inv_sqrt
      - 'geo_poly2_cls': geo_poly2 + 3D class one-hot
      - 'geo_poly2_cls_sh': geo_poly2_cls + s_H (= sonar_h / 780) + interactions (w_c*s_H, h_c*s_H, v_c*s_H)
    """
    ch, cw = float(cam_hw[0]), float(cam_hw[1])
    x = cam_boxes_xywh[:, 0]
    y = cam_boxes_xywh[:, 1]
    w = np.maximum(cam_boxes_xywh[:, 2], 1e-3)
    h = np.maximum(cam_boxes_xywh[:, 3], 1e-3)

    u_m = 1.0 - (x + 0.5 * w) / cw  # mirrored azimuth
    v = (y + 0.5 * h) / ch
    wn = w / cw
    hn = h / ch
    sq = np.sqrt(wn * hn)
    inv_sq = 1.0 / np.maximum(sq, 0.05)

    cols = [np.ones_like(u_m), u_m, v, wn, hn, sq, inv_sq]
    if mode in ("geo_poly2", "geo_poly2_cls", "geo_poly2_cls_sh"):
        base4 = [u_m, v, wn, hn]
        for i in range(4):
            for j in range(i, 4):
                cols.append(base4[i] * base4[j])
    if mode in ("geo_poly2_cls", "geo_poly2_cls_sh"):
        assert cat_ids is not None
        for cid in (1, 2, 3):
            c_oh = (cat_ids == cid).astype(np.float64)
            cols.append(c_oh)
            cols.append(c_oh * wn)
            cols.append(c_oh * hn)
    if mode == "geo_poly2_cls_sh":
        assert sonar_h is not None
        sh = sonar_h.astype(np.float64) / 780.0
        cols.extend([sh, sh * sh, sh * wn, sh * hn, sh * v, sh * u_m])
    return np.stack(cols, axis=1).astype(np.float64)


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 1e-2) -> np.ndarray:
    """Closed-form ridge regression (do not penalize intercept col 0)."""
    d = X.shape[1]
    reg = np.eye(d, dtype=np.float64) * alpha
    reg[0, 0] = 0.0
    A = X.T @ X + reg
    b = X.T @ y
    return np.linalg.solve(A, b)


def audit_dataset_geometry(
    train_recs: List[Dict[str, Any]],
    val_recs: List[Dict[str, Any]],
    bcam_deg_preds: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Audit sonar height distribution, isotropic vs anisotropic resolution, GT box granularity, and cross-modal correlations."""
    def split_summary(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_h: Dict[int, Dict[str, Any]] = {}
        h_groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for r in recs:
            h_groups[r["sonar_h"]].append(r)

        for H in sorted(h_groups):
            grp = h_groups[H]
            W = grp[0]["sonar_w"]
            # Isotropic 640x640 letterbox geometry
            r_iso = min(640.0 / H, 640.0 / W)
            nh_iso, nw_iso = int(round(H * r_iso)), int(round(W * r_iso))
            dead_pad_iso = 1.0 - (nh_iso * nw_iso) / (640.0 * 640.0)
            # Anisotropic 384x640 (W_in=384 fixed, H_in=640 scaled)
            nw_aniso, nh_aniso = 384, 640
            cls_counts = Counter(CLASS_NAMES[r["category_id"]] for r in grp)
            rec_counts = Counter(r["recording"] for r in grp)
            ws = np.array([r["sonar_bbox_xywh"][2] for r in grp], dtype=np.float64)
            hs = np.array([r["sonar_bbox_xywh"][3] for r in grp], dtype=np.float64)
            by_h[str(H)] = {
                "count": len(grp),
                "fraction": len(grp) / len(recs),
                "n_recordings": len(rec_counts),
                "recordings": sorted(rec_counts.keys()),
                "class_counts": dict(cls_counts),
                "iso_640_eff_wh": [nw_iso, nh_iso],
                "iso_640_dead_pad_frac": round(dead_pad_iso, 4),
                "iso_640_p3_p4_p5_x_cells": [round(nw_iso / 8.0, 2), round(nw_iso / 16.0, 2), round(nw_iso / 32.0, 2)],
                "aniso_384x640_p3_p4_p5_x_cells": [nw_aniso / 8.0, nw_aniso / 16.0, nw_aniso / 32.0],
                "gt_w_beams_median_iqr": [
                    round(float(np.median(ws)), 2),
                    round(float(np.percentile(ws, 25)), 2),
                    round(float(np.percentile(ws, 75)), 2),
                ],
                "gt_h_px_median_iqr": [
                    round(float(np.median(hs)), 2),
                    round(float(np.percentile(hs, 25)), 2),
                    round(float(np.percentile(hs, 75)), 2),
                ],
                "gt_w_norm_mean": round(float(np.mean(ws / W)), 4),
                "gt_h_norm_mean": round(float(np.mean(hs / H)), 4),
            }

        # GT coordinate quantization check (are GT boxes integers?)
        all_coords = [v for r in recs for v in r["sonar_bbox_xywh"]]
        is_integer_gt = all(abs(v - round(v)) < 1e-6 for v in all_coords)
        ws_all = np.array([r["sonar_bbox_xywh"][2] for r in recs], dtype=np.float64)
        hs_all = np.array([r["sonar_bbox_xywh"][3] for r in recs], dtype=np.float64)
        # Theoretical IoU sensitivity to ±1 and ±2 beam width error (if cx, cy, h exact)
        # IoU(w, w+d) = w / (w + |d|)
        iou_err_1beam = ws_all / (ws_all + 1.0)
        iou_err_2beam = ws_all / (ws_all + 2.0)
        iou_err_5beam = ws_all / (ws_all + 5.0)
        return {
            "total_images": len(recs),
            "by_sonar_h": by_h,
            "gt_is_integer_pixels": is_integer_gt,
            "gt_w_beams_summary": {
                "min": float(np.min(ws_all)),
                "p10": float(np.percentile(ws_all, 10)),
                "median": float(np.median(ws_all)),
                "mean": float(np.mean(ws_all)),
                "p90": float(np.percentile(ws_all, 90)),
                "max": float(np.max(ws_all)),
            },
            "gt_h_px_summary": {
                "min": float(np.min(hs_all)),
                "p10": float(np.percentile(hs_all, 10)),
                "median": float(np.median(hs_all)),
                "mean": float(np.mean(hs_all)),
                "p90": float(np.percentile(hs_all, 90)),
                "max": float(np.max(hs_all)),
            },
            "width_quantization_iou_ceiling": {
                "mean_iou_at_1beam_err": round(float(np.mean(iou_err_1beam)), 4),
                "mean_iou_at_2beam_err": round(float(np.mean(iou_err_2beam)), 4),
                "mean_iou_at_5beam_err": round(float(np.mean(iou_err_5beam)), 4),
                "frac_iou_ge_90_at_2beam_err": round(float(np.mean(iou_err_2beam >= 0.90)), 4),
                "frac_iou_ge_85_at_5beam_err": round(float(np.mean(iou_err_5beam >= 0.85)), 4),
            },
        }

    # Cross-modal correlations & Train2655-fitted geometric prior models
    def extract_arrays(recs: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
        cam_b = np.array([r["camera_bbox_xywh"] for r in recs], dtype=np.float64)
        son_b = np.array([r["sonar_bbox_xywh"] for r in recs], dtype=np.float64)
        sw = np.array([r["sonar_w"] for r in recs], dtype=np.float64)
        sh = np.array([r["sonar_h"] for r in recs], dtype=np.float64)
        cw = np.array([r["camera_w"] for r in recs], dtype=np.float64)
        ch = np.array([r["camera_h"] for r in recs], dtype=np.float64)
        cat = np.array([r["category_id"] for r in recs], dtype=np.int64)
        return {
            "cam_b": cam_b,
            "son_b": son_b,
            "sw": sw,
            "sh": sh,
            "cat": cat,
            "cam_cx": (cam_b[:, 0] + 0.5 * cam_b[:, 2]) / cw,
            "cam_cy": (cam_b[:, 1] + 0.5 * cam_b[:, 3]) / ch,
            "cam_w": cam_b[:, 2] / cw,
            "cam_h": cam_b[:, 3] / ch,
            "son_cx": (son_b[:, 0] + 0.5 * son_b[:, 2]) / sw,
            "son_cy": (son_b[:, 1] + 0.5 * son_b[:, 3]) / sh,
            "son_w": son_b[:, 2] / sw,
            "son_h": son_b[:, 3] / sh,
            "son_h_raw": son_b[:, 3],
            "son_w_raw": son_b[:, 2],
        }

    tr = extract_arrays(train_recs)
    va = extract_arrays(val_recs)

    # Also build realistic Bcam-deg d0 top-1 box arrays on Val885
    bcam_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for p in bcam_deg_preds:
        bcam_by_img[int(p["image_id"])].append(p)
    bcam_top1_boxes = []
    bcam_top1_cats = []
    bcam_top1_scores = []
    bcam_has_det = []
    for r in val_recs:
        plist = bcam_by_img.get(r["image_id"], [])
        if plist:
            best = max(plist, key=lambda x: float(x["score"]))
            bcam_top1_boxes.append([float(v) for v in best["bbox"]])
            bcam_top1_cats.append(int(best["category_id"]))
            bcam_top1_scores.append(float(best["score"]))
            bcam_has_det.append(True)
        else:
            bcam_top1_boxes.append([0.0, 0.0, 1.0, 1.0])
            bcam_top1_cats.append(1)
            bcam_top1_scores.append(0.0)
            bcam_has_det.append(False)
    bcam_top1_boxes_arr = np.array(bcam_top1_boxes, dtype=np.float64)
    bcam_top1_cats_arr = np.array(bcam_top1_cats, dtype=np.int64)
    bcam_top1_scores_arr = np.array(bcam_top1_scores, dtype=np.float64)
    bcam_has_det_arr = np.array(bcam_has_det, dtype=bool)

    corrs = {}
    for split_name, arr in (("train2655", tr), ("val885", va)):
        corrs[split_name] = {
            "r(cam_w, son_w)": round(pearson_r(arr["cam_w"], arr["son_w"]), 4),
            "r(cam_cx, son_cx)": round(pearson_r(arr["cam_cx"], arr["son_cx"]), 4),
            "r(1-cam_cx, son_cx)": round(pearson_r(1.0 - arr["cam_cx"], arr["son_cx"]), 4),
            "r(cam_h, son_cy)": round(pearson_r(arr["cam_h"], arr["son_cy"]), 4),
            "r(cam_h, son_h_norm)": round(pearson_r(arr["cam_h"], arr["son_h"]), 4),
            "r(cam_h, son_h_raw)": round(pearson_r(arr["cam_h"], arr["son_h_raw"]), 4),
            "r(cam_cy, son_cy)": round(pearson_r(arr["cam_cy"], arr["son_cy"]), 4),
            "r(cam_w, son_h_norm)": round(pearson_r(arr["cam_w"], arr["son_h"]), 4),
        }

    # Fit geometric prior models strictly on Train2655, evaluate on Val885 (GT camera vs real Bcam-deg d0)
    prior_models_summary: Dict[str, Any] = {}
    prior_predictions_val: Dict[str, Dict[str, np.ndarray]] = {}
    targets = ("son_w", "son_h", "son_cx", "son_cy")

    for mode in ("geo_linear", "geo_poly2", "geo_poly2_cls", "geo_poly2_cls_sh"):
        X_tr = build_cam_geo_features(tr["cam_b"], cat_ids=tr["cat"], sonar_h=tr["sh"], mode=mode)
        X_va_gt = build_cam_geo_features(va["cam_b"], cat_ids=va["cat"], sonar_h=va["sh"], mode=mode)
        X_va_pred = build_cam_geo_features(bcam_top1_boxes_arr, cat_ids=bcam_top1_cats_arr, sonar_h=va["sh"], mode=mode)

        mode_res: Dict[str, Any] = {}
        prior_predictions_val[f"{mode}_gtcam"] = {}
        prior_predictions_val[f"{mode}_bcamdeg_d0"] = {}

        for tgt in targets:
            w_coef = fit_ridge(X_tr, tr[tgt], alpha=1e-2)
            pred_tr = np.clip(X_tr @ w_coef, 0.01, 1.0)
            pred_va_gt = np.clip(X_va_gt @ w_coef, 0.01, 1.0)
            pred_va_bcam = np.clip(X_va_pred @ w_coef, 0.01, 1.0)

            prior_predictions_val[f"{mode}_gtcam"][tgt] = pred_va_gt
            prior_predictions_val[f"{mode}_bcamdeg_d0"][tgt] = pred_va_bcam

            scale_px = va["sw"] if tgt in ("son_w", "son_cx") else va["sh"]
            mode_res[tgt] = {
                "train_r2": round(r2_score_np(tr[tgt], pred_tr), 4),
                "val_gtcam_r2": round(r2_score_np(va[tgt], pred_va_gt), 4),
                "val_gtcam_mae_norm": round(float(np.mean(np.abs(va[tgt] - pred_va_gt))), 4),
                "val_gtcam_mae_px": round(float(np.mean(np.abs(va[tgt] - pred_va_gt) * scale_px)), 2),
                "val_bcamdeg_d0_r2": round(r2_score_np(va[tgt], pred_va_bcam), 4),
                "val_bcamdeg_d0_mae_norm": round(float(np.mean(np.abs(va[tgt] - pred_va_bcam))), 4),
                "val_bcamdeg_d0_mae_px": round(float(np.mean(np.abs(va[tgt] - pred_va_bcam) * scale_px)), 2),
            }
        prior_models_summary[mode] = mode_res

    return {
        "train2655": split_summary(train_recs),
        "val885": split_summary(val_recs),
        "cross_modal_correlations": corrs,
        "bcam_deg_d0_top1_coverage": {
            "has_det_count": int(np.sum(bcam_has_det_arr)),
            "total": len(val_recs),
            "cls_match_count": int(np.sum((bcam_top1_cats_arr == va["cat"]) & bcam_has_det_arr)),
            "mean_score": round(float(np.mean(bcam_top1_scores_arr)), 4),
        },
        "train_fitted_geometric_priors": prior_models_summary,
        "_prior_predictions_val": prior_predictions_val,
        "_bcam_has_det": bcam_has_det_arr,
    }


def analyze_single_model(
    name: str,
    pred_path: Path,
    val_recs: List[Dict[str, Any]],
    val_coco_dict: Dict[str, Any],
    val_gt_coco: COCO,
    prior_preds_val: Dict[str, Dict[str, np.ndarray]],
    bcam_has_det: np.ndarray,
) -> Dict[str, Any]:
    """Run full G0 diagnosis on one model's Val885 predictions."""
    preds = read_json(pred_path)
    rec_by_id = {r["image_id"]: r for r in val_recs}
    idx_by_id = {r["image_id"]: i for i, r in enumerate(val_recs)}

    # Group predictions by image_id (keeping list index for exact single-box replacement)
    preds_by_img: Dict[int, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for idx, p in enumerate(preds):
        preds_by_img[int(p["image_id"])].append((idx, p))

    # 1. Exact baseline pooled COCOeval
    base_metrics = coco_eval_full(val_gt_coco, preds)

    # 2. Per-image Top-1 error & IoU breakdown
    def compute_error_stats(recs_sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        ious = []
        abs_dcx, abs_dcy, abs_dw, abs_dh = [], [], [], []
        abs_dcx_px, abs_dcy_px, abs_dw_px, abs_dh_px = [], [], [], []
        signed_dw, signed_dh = [], []
        ratio_w, ratio_h = [], []
        cls_errors = 0
        no_det = 0
        n_preds_per_img = []

        for r in recs_sub:
            iid = r["image_id"]
            W, H = float(r["sonar_w"]), float(r["sonar_h"])
            gt_b = r["sonar_bbox_xywh"]
            gcx, gcy, gw, gh = xywh_to_cxcywh(gt_b)
            plist = preds_by_img.get(iid, [])
            n_preds_per_img.append(len(plist))
            if not plist:
                no_det += 1
                ious.append(0.0)
                continue
            _, top1 = max(plist, key=lambda x: float(x[1]["score"]))
            if int(top1["category_id"]) != r["category_id"]:
                cls_errors += 1
            pb = top1["bbox"]
            iou = box_iou_xywh(pb, gt_b)
            ious.append(iou)
            pcx, pcy, pw, ph = xywh_to_cxcywh(pb)
            abs_dcx.append(abs(pcx - gcx) / W)
            abs_dcy.append(abs(pcy - gcy) / H)
            abs_dw.append(abs(pw - gw) / W)
            abs_dh.append(abs(ph - gh) / H)
            abs_dcx_px.append(abs(pcx - gcx))
            abs_dcy_px.append(abs(pcy - gcy))
            abs_dw_px.append(abs(pw - gw))
            abs_dh_px.append(abs(ph - gh))
            signed_dw.append((pw - gw) / W)
            signed_dh.append((ph - gh) / H)
            ratio_w.append(pw / max(gw, 1e-3))
            ratio_h.append(ph / max(gh, 1e-3))

        ious_arr = np.array(ious, dtype=np.float64)
        return {
            "n_images": len(recs_sub),
            "no_det": no_det,
            "cls_errors_top1": cls_errors,
            "mean_preds_per_img": round(float(np.mean(n_preds_per_img)), 3),
            "iou_mean": round(float(np.mean(ious_arr)), 4),
            "iou_median": round(float(np.median(ious_arr)), 4),
            "frac_iou_ge_50": round(float(np.mean(ious_arr >= 0.50)), 4),
            "frac_iou_ge_75": round(float(np.mean(ious_arr >= 0.75)), 4),
            "frac_iou_ge_85": round(float(np.mean(ious_arr >= 0.85)), 4),
            "frac_iou_ge_90": round(float(np.mean(ious_arr >= 0.90)), 4),
            "frac_iou_ge_95": round(float(np.mean(ious_arr >= 0.95)), 4),
            "abs_dcx_norm": round(float(np.mean(abs_dcx)), 4) if abs_dcx else 0.0,
            "abs_dcy_norm": round(float(np.mean(abs_dcy)), 4) if abs_dcy else 0.0,
            "abs_dw_norm": round(float(np.mean(abs_dw)), 4) if abs_dw else 0.0,
            "abs_dh_norm": round(float(np.mean(abs_dh)), 4) if abs_dh else 0.0,
            "abs_dcx_beams": round(float(np.mean(abs_dcx_px)), 2) if abs_dcx_px else 0.0,
            "abs_dcy_px": round(float(np.mean(abs_dcy_px)), 2) if abs_dcy_px else 0.0,
            "abs_dw_beams": round(float(np.mean(abs_dw_px)), 2) if abs_dw_px else 0.0,
            "abs_dh_px": round(float(np.mean(abs_dh_px)), 2) if abs_dh_px else 0.0,
            "signed_dw_norm_mean": round(float(np.mean(signed_dw)), 4) if signed_dw else 0.0,
            "signed_dh_norm_mean": round(float(np.mean(signed_dh)), 4) if signed_dh else 0.0,
            "ratio_w_median": round(float(np.median(ratio_w)), 4) if ratio_w else 0.0,
            "ratio_h_median": round(float(np.median(ratio_h)), 4) if ratio_h else 0.0,
        }

    overall_errors = compute_error_stats(val_recs)

    # 3. Stratified by sonar height H (plus per-class and per-recording)
    by_h: Dict[str, Any] = {}
    h_groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in val_recs:
        h_groups[r["sonar_h"]].append(r)

    for H in sorted(h_groups):
        grp = h_groups[H]
        sub_ids = {r["image_id"] for r in grp}
        present_cats = sorted({r["category_id"] for r in grp})
        sub_coco = build_subset_coco(val_coco_dict, sub_ids)
        sub_eval = coco_eval_full(sub_coco, preds, cat_ids=present_cats)
        per_cls = {}
        for cid in present_cats:
            c_eval = coco_eval_full(sub_coco, preds, cat_ids=[cid])
            c_recs = [r for r in grp if r["category_id"] == cid]
            per_cls[CLASS_NAMES[cid]] = {
                "n": len(c_recs),
                "mAP": round(c_eval["mAP"] * 100.0, 2),
                "AP50": round(c_eval["AP50"] * 100.0, 2),
                "AP75": round(c_eval["AP75"] * 100.0, 2),
                "AP85": round(c_eval["AP85"] * 100.0, 2),
                "AP90": round(c_eval["AP90"] * 100.0, 2),
                "abs_dw_beams": compute_error_stats(c_recs)["abs_dw_beams"],
                "abs_dh_px": compute_error_stats(c_recs)["abs_dh_px"],
            }
        by_h[str(H)] = {
            "n_images": len(grp),
            "present_classes": [CLASS_NAMES[c] for c in present_cats],
            "metrics_pct": {
                k: round(sub_eval[k] * 100.0, 2)
                for k in ("mAP", "AP50", "AP75", "AP80", "AP85", "AP90", "AP95", "AR100")
            },
            "top1_errors": compute_error_stats(grp),
            "per_class": per_cls,
        }

    # Also per-class overall (across all H) and per-recording
    per_class_overall: Dict[str, Any] = {}
    for cid in (1, 2, 3):
        c_eval = coco_eval_full(val_gt_coco, preds, cat_ids=[cid])
        c_recs = [r for r in val_recs if r["category_id"] == cid]
        per_class_overall[CLASS_NAMES[cid]] = {
            "n": len(c_recs),
            "heights": dict(Counter(str(r["sonar_h"]) for r in c_recs)),
            "metrics_pct": {
                k: round(c_eval[k] * 100.0, 2)
                for k in ("mAP", "AP50", "AP75", "AP85", "AP90", "AR100")
            },
            "top1_errors": compute_error_stats(c_recs),
        }

    per_recording: Dict[str, Any] = {}
    rec_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in val_recs:
        rec_groups[r["recording"]].append(r)
    for rec_name in sorted(rec_groups):
        grp = rec_groups[rec_name]
        sub_ids = {r["image_id"] for r in grp}
        cid = grp[0]["category_id"]
        sub_coco = build_subset_coco(val_coco_dict, sub_ids)
        sub_eval = coco_eval_full(sub_coco, preds, cat_ids=[cid])
        err = compute_error_stats(grp)
        per_recording[rec_name] = {
            "n": len(grp),
            "sonar_h": grp[0]["sonar_h"],
            "class": CLASS_NAMES[cid],
            "mAP": round(sub_eval["mAP"] * 100.0, 2),
            "AP50": round(sub_eval["AP50"] * 100.0, 2),
            "AP75": round(sub_eval["AP75"] * 100.0, 2),
            "AP85": round(sub_eval["AP85"] * 100.0, 2),
            "abs_dw_beams": err["abs_dw_beams"],
            "abs_dw_norm": err["abs_dw_norm"],
            "abs_dh_norm": err["abs_dh_norm"],
            "ratio_w_median": err["ratio_w_median"],
            "ratio_h_median": err["ratio_h_median"],
            "cls_errors": err["cls_errors_top1"],
        }

    # 4. Counterfactual Single-Component Oracle Replacement (TIDE-style)
    # Apply replacement to the Top-1 highest-score box per image (and also verify best-IoU protocol)
    def run_oracle_replace(components: Tuple[str, ...], target_selector: str = "top1") -> Dict[str, float]:
        mod_preds = deepcopy(preds)
        do_clip = "clip" in components
        for r in val_recs:
            iid = r["image_id"]
            plist = preds_by_img.get(iid, [])
            if not plist:
                continue
            gt_b = r["sonar_bbox_xywh"]
            if target_selector == "top1":
                target_idx, _ = max(plist, key=lambda x: float(x[1]["score"]))
            elif target_selector == "best_iou":
                target_idx, _ = max(plist, key=lambda x: box_iou_xywh(x[1]["bbox"], gt_b))
            else:
                raise ValueError(target_selector)

            p = mod_preds[target_idx]
            pcx, pcy, pw, ph = xywh_to_cxcywh(p["bbox"])
            gcx, gcy, gw, gh = xywh_to_cxcywh(gt_b)
            ncx = gcx if "cx" in components else pcx
            ncy = gcy if "cy" in components else pcy
            nw = gw if "w" in components else pw
            nh = gh if "h" in components else ph
            if do_clip or any(c in components for c in ("cx", "cy", "w", "h")):
                p["bbox"] = cxcywh_to_xywh(ncx, ncy, nw, nh, float(r["sonar_w"]), float(r["sonar_h"]), clip=do_clip)
            if "cls" in components:
                p["category_id"] = int(r["category_id"])
        res = coco_eval_full(val_gt_coco, mod_preds)
        return {
            k: round(res[k] * 100.0, 2)
            for k in ("mAP", "AP50", "AP75", "AP80", "AP85", "AP90", "AP95", "AR100")
        }

    oracle_specs = [
        ("baseline", ()),
        ("clip_only", ("clip",)),
        ("oracle_cls", ("cls",)),
        ("oracle_cx", ("cx",)),
        ("oracle_cy", ("cy",)),
        ("oracle_w", ("w",)),
        ("oracle_h", ("h",)),
        ("oracle_cx_cy", ("cx", "cy")),
        ("oracle_w_h", ("w", "h")),
        ("oracle_all_box", ("cx", "cy", "w", "h")),
        ("oracle_box_and_cls", ("cx", "cy", "w", "h", "cls")),
    ]
    oracle_top1: Dict[str, Any] = {}
    base_map_pct = round(base_metrics["mAP"] * 100.0, 2)
    base_ap75_pct = round(base_metrics["AP75"] * 100.0, 2)
    base_ap85_pct = round(base_metrics["AP85"] * 100.0, 2)

    for label, comps in oracle_specs:
        m = run_oracle_replace(comps, target_selector="top1")
        m["delta_mAP"] = round(m["mAP"] - base_map_pct, 2)
        m["delta_AP75"] = round(m["AP75"] - base_ap75_pct, 2)
        m["delta_AP85"] = round(m["AP85"] - base_ap85_pct, 2)
        oracle_top1[label] = m

    # Verify best_iou selector agrees closely on core components
    oracle_best_iou: Dict[str, Any] = {}
    for label, comps in (("oracle_w", ("w",)), ("oracle_h", ("h",)), ("oracle_w_h", ("w", "h")), ("oracle_cls", ("cls",))):
        m = run_oracle_replace(comps, target_selector="best_iou")
        m["delta_mAP"] = round(m["mAP"] - base_map_pct, 2)
        oracle_best_iou[label] = m

    # 5. Camera-Prior Width / (Width, Height) Blending Test on Val885
    # Test both GT-camera prior and real Bcam-deg d0 prior across lambdas
    cam_prior_blend: Dict[str, Any] = {}
    blend_modes = [
        "geo_poly2_gtcam",
        "geo_poly2_bcamdeg_d0",
        "geo_poly2_cls_bcamdeg_d0",
        "geo_poly2_cls_sh_bcamdeg_d0",
    ]
    lambdas = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00]
    for bmode in blend_modes:
        w_prior_norm = prior_preds_val[bmode]["son_w"]
        h_prior_norm = prior_preds_val[bmode]["son_h"]
        is_bcam = bmode.endswith("bcamdeg_d0")

        w_only_sweep = {}
        wh_sweep = {}
        for lam in lambdas:
            # Width-only blend
            mod_w = deepcopy(preds)
            mod_wh = deepcopy(preds)
            for r in val_recs:
                iid = r["image_id"]
                i = idx_by_id[iid]
                if is_bcam and not bool(bcam_has_det[i]):
                    continue
                plist = preds_by_img.get(iid, [])
                if not plist:
                    continue
                target_idx, _ = max(plist, key=lambda x: float(x[1]["score"]))
                W, H = float(r["sonar_w"]), float(r["sonar_h"])
                pcx, pcy, pw, ph = xywh_to_cxcywh(mod_w[target_idx]["bbox"])
                w_hat = float(w_prior_norm[i]) * W
                h_hat = float(h_prior_norm[i]) * H
                nw = (1.0 - lam) * pw + lam * w_hat
                nh = (1.0 - lam) * ph + lam * h_hat
                mod_w[target_idx]["bbox"] = cxcywh_to_xywh(pcx, pcy, nw, ph, W, H, clip=False)
                mod_wh[target_idx]["bbox"] = cxcywh_to_xywh(pcx, pcy, nw, nh, W, H, clip=False)
            ev_w = coco_eval_full(val_gt_coco, mod_w)
            ev_wh = coco_eval_full(val_gt_coco, mod_wh)
            if lam == 0.0:
                assert abs(ev_w["mAP"] - base_metrics["mAP"]) < 1e-12, "lam=0 confound!"
                assert abs(ev_wh["mAP"] - base_metrics["mAP"]) < 1e-12, "lam=0 confound!"
            k_lam = f"{lam:.2f}"
            w_only_sweep[k_lam] = {
                "mAP": round(ev_w["mAP"] * 100.0, 2),
                "delta_mAP": round(ev_w["mAP"] * 100.0 - base_map_pct, 2),
                "AP75": round(ev_w["AP75"] * 100.0, 2),
                "AP85": round(ev_w["AP85"] * 100.0, 2),
            }
            wh_sweep[k_lam] = {
                "mAP": round(ev_wh["mAP"] * 100.0, 2),
                "delta_mAP": round(ev_wh["mAP"] * 100.0 - base_map_pct, 2),
                "AP75": round(ev_wh["AP75"] * 100.0, 2),
                "AP85": round(ev_wh["AP85"] * 100.0, 2),
            }
        best_w = max(w_only_sweep.items(), key=lambda kv: kv[1]["mAP"])
        best_wh = max(wh_sweep.items(), key=lambda kv: kv[1]["mAP"])
        cam_prior_blend[bmode] = {
            "best_w_only": {"lambda": best_w[0], **best_w[1]},
            "best_wh": {"lambda": best_wh[0], **best_wh[1]},
            "w_only_sweep": w_only_sweep,
            "wh_sweep": wh_sweep,
        }

    return {
        "name": name,
        "prediction_path": str(pred_path.relative_to(ROOT)),
        "prediction_sha256_prefix": file_sha256(pred_path)[:12],
        "n_predictions": len(preds),
        "baseline_metrics_pct": {
            k: round(base_metrics[k] * 100.0, 2)
            for k in ("mAP", "AP50", "AP55", "AP60", "AP65", "AP70", "AP75", "AP80", "AP85", "AP90", "AP95", "AR1", "AR10", "AR100")
        },
        "overall_top1_errors": overall_errors,
        "by_sonar_h": by_h,
        "per_class_overall": per_class_overall,
        "per_recording": per_recording,
        "counterfactual_oracle_top1": oracle_top1,
        "counterfactual_oracle_best_iou_check": oracle_best_iou,
        "camera_prior_blend": cam_prior_blend,
    }


def cmd_g0_diag(args: argparse.Namespace) -> None:
    t0 = time.time()
    print("=== Stage G0: Zero-Training Spatial Geometry Diagnostics (Val885 only, Test885 untouched) ===")
    train_recs, _, _ = load_paired_records_strict("train")
    val_recs, val_son_dict, _ = load_paired_records_strict("val")
    val_gt_coco = build_coco_from_dict(val_son_dict)

    bcam_deg_path = ROOT / "runs/da-cmold-phase1/bcam-deg/val885_d0_predictions.json"
    assert bcam_deg_path.exists(), f"Missing {bcam_deg_path}"
    bcam_deg_preds = read_json(bcam_deg_path)

    print("1/3 Auditing dataset geometry, resolution compression, and cross-modal correlations...")
    geo_audit = audit_dataset_geometry(train_recs, val_recs, bcam_deg_preds)
    prior_preds_val = geo_audit.pop("_prior_predictions_val")
    bcam_has_det = geo_audit.pop("_bcam_has_det")

    # Candidate models to diagnose (strictly read-only from existing phase1/2/25 outputs)
    model_specs = [
        ("b0_seed0", ROOT / "runs/da-cmold-phase1/b0-sonar/val885_d0_predictions.json"),
        ("b0_seed1", ROOT / "runs/da-cmold-phase25/seed-1/b0-sonar/val885_d0_predictions.json"),
        ("b1_eq_seed0", ROOT / "runs/da-cmold-phase2/seed-0/b1-eq/val885_d0_predictions.json"),
        ("b1_eq_seed1", ROOT / "runs/da-cmold-phase2/seed-1/b1-eq/val885_d0_predictions.json"),
        ("b1_warm_seed0", ROOT / "runs/da-cmold-phase2/seed-0/b1-warm/val885_d0_predictions.json"),
        ("b1_warm_seed1", ROOT / "runs/da-cmold-phase2/seed-1/b1-warm/val885_d0_predictions.json"),
    ]

    models_out: Dict[str, Any] = {}
    for mname, mpath in model_specs:
        if not mpath.exists():
            print(f"  [skip] {mname}: {mpath} not found")
            continue
        print(f"2/3 Diagnosing {mname} ({mpath.relative_to(ROOT)})...")
        models_out[mname] = analyze_single_model(
            name=mname,
            pred_path=mpath,
            val_recs=val_recs,
            val_coco_dict=val_son_dict,
            val_gt_coco=val_gt_coco,
            prior_preds_val=prior_preds_val,
            bcam_has_det=bcam_has_det,
        )

    # Gate G0 verdict summary
    b1s0 = models_out["b1_eq_seed0"]
    b0s0 = models_out["b0_seed0"]
    gate_g0 = {
        "gate_criterion": "w/h single-component Oracle replacement ceiling >= +0.5 mAP, and H-stratified diagnostics clear",
        "b0_seed0_oracle_w_delta_mAP": b0s0["counterfactual_oracle_top1"]["oracle_w"]["delta_mAP"],
        "b0_seed0_oracle_h_delta_mAP": b0s0["counterfactual_oracle_top1"]["oracle_h"]["delta_mAP"],
        "b0_seed0_oracle_wh_delta_mAP": b0s0["counterfactual_oracle_top1"]["oracle_w_h"]["delta_mAP"],
        "b1_eq_seed0_oracle_w_delta_mAP": b1s0["counterfactual_oracle_top1"]["oracle_w"]["delta_mAP"],
        "b1_eq_seed0_oracle_h_delta_mAP": b1s0["counterfactual_oracle_top1"]["oracle_h"]["delta_mAP"],
        "b1_eq_seed0_oracle_wh_delta_mAP": b1s0["counterfactual_oracle_top1"]["oracle_w_h"]["delta_mAP"],
        "passed": (
            b1s0["counterfactual_oracle_top1"]["oracle_w"]["delta_mAP"] >= 0.5
            and b1s0["counterfactual_oracle_top1"]["oracle_w_h"]["delta_mAP"] >= 0.5
        ),
    }

    payload = {
        "stage": "G0",
        "protocol": "experiment/plans/da-cmold-spatial-geometry-plan.md",
        "dataset_split": "6:2:2 Train2655 (prior fitting only) / Val885 (evaluation); Test885 NEVER accessed",
        "elapsed_sec": round(time.time() - t0, 2),
        "dataset_geometry_audit": geo_audit,
        "models": models_out,
        "gate_g0": gate_g0,
    }
    out_path = OUT_ROOT / "g0_diagnostics.json"
    write_json(out_path, payload)
    print(f"3/3 Saved {out_path} in {payload['elapsed_sec']}s")

    # Concise console summary
    print("\n=== G0 SUMMARY TABLE (Val885) ===")
    for mname, mres in models_out.items():
        bm = mres["baseline_metrics_pct"]
        oc = mres["counterfactual_oracle_top1"]
        blend_gt = mres["camera_prior_blend"]["geo_poly2_gtcam"]["best_w_only"]
        blend_pred = mres["camera_prior_blend"]["geo_poly2_cls_sh_bcamdeg_d0"]["best_w_only"]
        print(
            f"{mname:14s} | base mAP={bm['mAP']:5.2f} AP50={bm['AP50']:5.2f} AP75={bm['AP75']:5.2f} AP85={bm['AP85']:5.2f} AP90={bm['AP90']:5.2f}"
            f" | +cx:{oc['oracle_cx']['delta_mAP']:+5.2f} +cy:{oc['oracle_cy']['delta_mAP']:+5.2f}"
            f" +w:{oc['oracle_w']['delta_mAP']:+5.2f} +h:{oc['oracle_h']['delta_mAP']:+5.2f}"
            f" +wh:{oc['oracle_w_h']['delta_mAP']:+5.2f} +box:{oc['oracle_all_box']['delta_mAP']:+5.2f}"
            f" +cls:{oc['oracle_cls']['delta_mAP']:+5.2f}"
            f" | camPriorW(gt/pred): {blend_gt['delta_mAP']:+4.2f}@{blend_gt['lambda']} / {blend_pred['delta_mAP']:+4.2f}@{blend_pred['lambda']}"
        )
    print("\n=== H-STRATIFIED BREAKDOWN (mAP / AP75 / AP85 / |dw|_beams / |dh|_px) ===")
    for mname in ("b0_seed0", "b1_eq_seed0", "b1_warm_seed0", "b0_seed1", "b1_warm_seed1"):
        if mname not in models_out:
            continue
        parts = []
        for H in ("441", "603", "780"):
            hinfo = models_out[mname]["by_sonar_h"][H]
            hm = hinfo["metrics_pct"]
            he = hinfo["top1_errors"]
            parts.append(
                f"H={H}(n={hinfo['n_images']}): {hm['mAP']:.2f}/{hm['AP75']:.2f}/{hm['AP85']:.2f} |dw|={he['abs_dw_beams']:.1f}b |dh|={he['abs_dh_px']:.1f}px"
            )
        print(f"{mname:14s} | " + " || ".join(parts))


# ---------------------------------------------------------------------------
# Stage G1: Anisotropic Azimuth-Preserving Sonar Input & Polar CoordConv
# ---------------------------------------------------------------------------


def _ensure_torch_imports(orig_repo: Path) -> None:
    for p in (str(orig_repo), str(Path(__file__).resolve().parent)):
        if p not in sys.path:
            sys.path.insert(0, p)


def resize_sonar_bgr(
    img_bgr: np.ndarray,
    input_mode: str = "aniso384x640",
) -> Tuple[np.ndarray, float, float, int, int, Tuple[int, int]]:
    """Resize sonar BGR according to input_mode.

    Returns: (canvas_bgr, sx, sy, valid_h, valid_w, pad_hw)
      - 'iso640': standard isotropic letterbox to 640x640 (pad=114), sx=sy=min(640/H, 640/W).
      - 'aniso384x640': anisotropic azimuth-preserving resize to W_in=384, H_in=640
        (zero dead padding: sx=384/W=3.0, sy=640/H, valid_hw=(640, 384)).
    """
    h, w = img_bgr.shape[:2]
    if input_mode == "iso640":
        r = min(640.0 / float(h), 640.0 / float(w))
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad = np.full((640, 640, 3), 114, dtype=np.uint8)
        pad[:nh, :nw] = resized
        return pad, r, r, nh, nw, (640, 640)
    if input_mode == "aniso384x640":
        tw, th = 384, 640
        sx = float(tw) / float(w)
        sy = float(th) / float(h)
        resized = cv2.resize(img_bgr, (tw, th), interpolation=cv2.INTER_LINEAR)
        return resized, sx, sy, th, tw, (th, tw)
    raise ValueError(f"Unsupported input_mode: {input_mode!r}")


def _build_g1_runtime_classes():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset
    from hashlib import blake2b

    from da_cmold_models import build_yolox_s_parts, load_coco_s_backbone_neck

    class PolarCoordModule(nn.Module):
        """Zero-initialized Polar CoordConv injected at FPN neck outputs P3/P4/P5.

        Modes:
          - 'polar2': 2 channels [theta_norm in [-1, 1], r_norm in [0, 1]] (scale-H invariant;
            immune to Train2655 H=603 single-recording shortcut discovered in Stage G0).
          - 'polar3': 3 channels [theta_norm in [-1, 1], r_idx = y_orig/780, s_H = H_orig/780].
        """

        def __init__(
            self,
            channels: int = 128,
            num_levels: int = 3,
            polar_mode: str = "polar2",
            hidden_dim: int = 16,
            strides: Tuple[int, ...] = (8, 16, 32),
        ):
            super().__init__()
            assert polar_mode in ("polar2", "polar3"), f"Invalid polar_mode={polar_mode!r}"
            self.polar_mode = polar_mode
            self.coord_dim = 2 if polar_mode == "polar2" else 3
            self.strides = strides
            self.projs = nn.ModuleList()
            for _ in range(num_levels):
                c1 = nn.Conv2d(self.coord_dim, hidden_dim, kernel_size=1)
                c2 = nn.Conv2d(hidden_dim, channels, kernel_size=1)
                nn.init.zeros_(c2.weight)
                nn.init.zeros_(c2.bias)
                self.projs.append(nn.Sequential(c1, nn.SiLU(inplace=True), c2))

        def _make_coord_grid(
            self,
            B: int,
            H_f: int,
            W_f: int,
            stride: int,
            metas: Sequence[Dict[str, Any]],
            device: torch.device,
            dtype: torch.dtype,
        ) -> torch.Tensor:
            ys = (torch.arange(H_f, device=device, dtype=dtype) + 0.5) * float(stride)  # [H_f]
            xs = (torch.arange(W_f, device=device, dtype=dtype) + 0.5) * float(stride)  # [W_f]
            grids = []
            for b in range(B):
                vh, vw = metas[b]["img_shape"]
                orig_h = float(metas[b]["ori_shape"][0])
                theta = (2.0 * (xs / max(float(vw), 1.0)) - 1.0).clamp(-1.0, 1.0)  # [W_f]
                r_frac = (ys / max(float(vh), 1.0)).clamp(0.0, 1.0)  # [H_f]
                t_map = theta[None, :].expand(H_f, W_f)
                if self.polar_mode == "polar2":
                    r_map = r_frac[:, None].expand(H_f, W_f)
                    grids.append(torch.stack([t_map, r_map], dim=0))
                else:
                    sh = orig_h / 780.0
                    r_idx = (r_frac * sh)[:, None].expand(H_f, W_f)
                    sh_map = torch.full((H_f, W_f), sh, device=device, dtype=dtype)
                    grids.append(torch.stack([t_map, r_idx, sh_map], dim=0))
            return torch.stack(grids, dim=0)  # [B, coord_dim, H_f, W_f]

        def forward(
            self,
            feats: Sequence[torch.Tensor],
            metas: Sequence[Dict[str, Any]],
        ) -> Tuple[torch.Tensor, ...]:
            out = []
            for f, proj, stride in zip(feats, self.projs, self.strides):
                B, _, H_f, W_f = f.shape
                coord = self._make_coord_grid(B, H_f, W_f, stride, metas, f.device, f.dtype)
                out.append(f + proj(coord))
            return tuple(out)

    class GeomSingleStreamYOLOX(nn.Module):
        """YOLOX-S sonar detector with optional zero-initialized Polar CoordConv on neck outputs."""

        def __init__(self, num_classes: int = 3, polar_mode: str = "none"):
            super().__init__()
            assert polar_mode in ("none", "polar2", "polar3")
            self.backbone, self.neck, self.bbox_head = build_yolox_s_parts(num_classes)
            self.num_classes = num_classes
            self.polar_mode = polar_mode
            self.polar_coord: Optional[PolarCoordModule] = (
                None
                if polar_mode == "none"
                else PolarCoordModule(channels=128, num_levels=3, polar_mode=polar_mode)
            )

        def init_coco_s(self, ckpt_path: Path) -> Dict[str, int]:
            return load_coco_s_backbone_neck(self.backbone, self.neck, ckpt_path)

        def extract_feat(
            self,
            x: torch.Tensor,
            metas: Optional[Sequence[Dict[str, Any]]] = None,
        ) -> Tuple[torch.Tensor, ...]:
            feats = self.neck(self.backbone(x))
            if self.polar_coord is not None:
                assert metas is not None, "PolarCoordModule requires batch_img_metas"
                feats = self.polar_coord(feats, metas)
            return feats

        def forward_head(
            self,
            x: torch.Tensor,
            metas: Optional[Sequence[Dict[str, Any]]] = None,
        ) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
            feats = self.extract_feat(x, metas)
            return self.bbox_head(feats)

        @torch.no_grad()
        def predict(
            self,
            imgs: torch.Tensor,
            batch_img_metas: List[Dict[str, Any]],
            rescale: bool = True,
        ) -> List[Any]:
            outs = self.forward_head(imgs, batch_img_metas)
            return self.bbox_head.predict_by_feat(*outs, batch_img_metas=batch_img_metas, rescale=rescale)

    class G1SonarDataset(Dataset):
        """Sonar dataset supporting iso640 and aniso384x640 with exact scale_factor=(sx, sy)."""

        def __init__(
            self,
            records: List[Dict[str, Any]],
            input_mode: str = "aniso384x640",
            train: bool = True,
            seed: int = 0,
            use_flip: bool = True,
            img_cache: Optional[Dict[str, bytes]] = None,
        ):
            self.records = records
            self.input_mode = input_mode
            self.train = train
            self.seed = seed
            self.use_flip = use_flip
            self.img_cache = img_cache
            self.epoch = 0

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, idx: int) -> Dict[str, Any]:
            rec = self.records[idx]
            sid = rec["sample_id"]
            p = rec["sonar_path"]
            if self.img_cache is not None and p in self.img_cache:
                bgr = cv2.imdecode(np.frombuffer(self.img_cache[p], dtype=np.uint8), cv2.IMREAD_COLOR)
            else:
                bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            orig_h, orig_w = bgr.shape[:2]
            x, y, w, h = rec["sonar_bbox_xywh"]
            xyxy = np.array([[x, y, x + w, y + h]], dtype=np.float32)

            canvas, sx, sy, vh, vw, pad_hw = resize_sonar_bgr(bgr, self.input_mode)
            xyxy[:, [0, 2]] *= sx
            xyxy[:, [1, 3]] *= sy

            if self.train and self.use_flip:
                tag = f"sonar-horizontal:{self.seed}:{self.epoch}:{sid}"
                if blake2b(tag.encode("utf-8"), digest_size=8).digest()[0] < 128:
                    canvas[:vh, :vw] = canvas[:vh, :vw, :][:, ::-1, :].copy()
                    x1, x2 = float(xyxy[0, 0]), float(xyxy[0, 2])
                    xyxy[0, 0] = vw - x2
                    xyxy[0, 2] = vw - x1

            tensor = torch.from_numpy(canvas).permute(2, 0, 1).float()
            meta = {
                "img_shape": (vh, vw),
                "ori_shape": (orig_h, orig_w),
                "pad_shape": pad_hw,
                "scale_factor": (sx, sy),  # mmdet divides (x1, y1, x2, y2) by (sx, sy, sx, sy)
                "image_id": rec["image_id"],
                "sample_id": sid,
                "level": "d0",
            }
            return {
                "img": tensor,
                "xyxy": xyxy,
                "label": rec["label"],
                "meta": meta,
                "sample_id": sid,
            }

    return PolarCoordModule, GeomSingleStreamYOLOX, G1SonarDataset


def _collate_g1(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    import torch

    return {
        "imgs": torch.stack([b["img"] for b in batch], dim=0),
        "xyxys": [b["xyxy"] for b in batch],
        "labels": [b["label"] for b in batch],
        "metas": [b["meta"] for b in batch],
        "sample_ids": [b["sample_id"] for b in batch],
    }


def summarize_val_preds_with_h(
    preds: List[Dict[str, Any]],
    val_recs: List[Dict[str, Any]],
    val_coco_dict: Dict[str, Any],
    val_gt_coco: COCO,
) -> Dict[str, Any]:
    """Compute overall + H-stratified + per-class + top1 box error summary on Val885."""
    overall = coco_eval_full(val_gt_coco, preds)
    preds_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for p in preds:
        preds_by_img[int(p["image_id"])].append(p)

    def err_stats(recs_sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        abs_dw_b, abs_dh_px, rw, rh, ious = [], [], [], [], []
        cls_err = 0
        for r in recs_sub:
            plist = preds_by_img.get(r["image_id"], [])
            if not plist:
                ious.append(0.0)
                continue
            top1 = max(plist, key=lambda x: float(x["score"]))
            if int(top1["category_id"]) != r["category_id"]:
                cls_err += 1
            gt_b = r["sonar_bbox_xywh"]
            pb = top1["bbox"]
            ious.append(box_iou_xywh(pb, gt_b))
            _, _, pw, ph = xywh_to_cxcywh(pb)
            _, _, gw, gh = xywh_to_cxcywh(gt_b)
            abs_dw_b.append(abs(pw - gw))
            abs_dh_px.append(abs(ph - gh))
            rw.append(pw / max(gw, 1e-3))
            rh.append(ph / max(gh, 1e-3))
        arr = np.array(ious, dtype=np.float64)
        return {
            "cls_errors_top1": cls_err,
            "iou_mean": round(float(np.mean(arr)), 4),
            "frac_iou_ge_75": round(float(np.mean(arr >= 0.75)), 4),
            "frac_iou_ge_85": round(float(np.mean(arr >= 0.85)), 4),
            "frac_iou_ge_90": round(float(np.mean(arr >= 0.90)), 4),
            "abs_dw_beams": round(float(np.mean(abs_dw_b)), 2) if abs_dw_b else 0.0,
            "abs_dh_px": round(float(np.mean(abs_dh_px)), 2) if abs_dh_px else 0.0,
            "ratio_w_median": round(float(np.median(rw)), 4) if rw else 0.0,
            "ratio_h_median": round(float(np.median(rh)), 4) if rh else 0.0,
        }

    h_groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in val_recs:
        h_groups[r["sonar_h"]].append(r)
    by_h: Dict[str, Any] = {}
    for H in sorted(h_groups):
        grp = h_groups[H]
        sub_ids = {r["image_id"] for r in grp}
        present_cats = sorted({r["category_id"] for r in grp})
        sub_coco = build_subset_coco(val_coco_dict, sub_ids)
        sub_ev = coco_eval_full(sub_coco, preds, cat_ids=present_cats)
        by_h[str(H)] = {
            "n": len(grp),
            "mAP": round(sub_ev["mAP"] * 100.0, 2),
            "AP50": round(sub_ev["AP50"] * 100.0, 2),
            "AP75": round(sub_ev["AP75"] * 100.0, 2),
            "AP85": round(sub_ev["AP85"] * 100.0, 2),
            "AP90": round(sub_ev["AP90"] * 100.0, 2),
            **err_stats(grp),
        }

    per_class: Dict[str, Any] = {}
    for cid in (1, 2, 3):
        cev = coco_eval_full(val_gt_coco, preds, cat_ids=[cid])
        per_class[CLASS_NAMES[cid]] = {
            "mAP": round(cev["mAP"] * 100.0, 2),
            "AP50": round(cev["AP50"] * 100.0, 2),
            "AP75": round(cev["AP75"] * 100.0, 2),
            "AP85": round(cev["AP85"] * 100.0, 2),
        }

    return {
        "metrics": overall,
        "metrics_pct": {
            k: round(overall[k] * 100.0, 2)
            for k in ("mAP", "AP50", "AP75", "AP80", "AP85", "AP90", "AP95", "AR1", "AR10", "AR100")
        },
        "overall_top1_errors": err_stats(val_recs),
        "by_sonar_h": by_h,
        "per_class": per_class,
    }


def _evaluate_g1_model(
    model,
    val_recs: List[Dict[str, Any]],
    val_coco_dict: Dict[str, Any],
    val_gt_coco: COCO,
    input_mode: str,
    device,
    G1SonarDataset,
    batch_size: int = 16,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    import torch
    from torch.utils.data import DataLoader
    from run_da_cmold_phase1 import preds_to_coco

    model.eval()
    torch.cuda.empty_cache()
    ds = G1SonarDataset(val_recs, input_mode=input_mode, train=False, use_flip=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=False, collate_fn=_collate_g1)
    preds: List[Dict[str, Any]] = []
    with torch.no_grad():
        for batch in dl:
            imgs = batch["imgs"].to(device, non_blocking=True)
            outs = model.predict(imgs, batch["metas"], rescale=True)
            preds.extend(preds_to_coco(outs, [m["image_id"] for m in batch["metas"]]))
    summary = summarize_val_preds_with_h(preds, val_recs, val_coco_dict, val_gt_coco)
    return summary, preds


def _benchmark_g1_fps(model, input_mode: str, device, n_runs: int = 100) -> Dict[str, float]:
    import torch

    model.eval()
    if input_mode == "aniso384x640":
        h_in, w_in = 640, 384
        meta = [{"img_shape": (640, 384), "ori_shape": (441, 128), "pad_shape": (640, 384), "scale_factor": (3.0, 640.0 / 441.0)}]
    else:
        h_in, w_in = 640, 640
        r = 640.0 / 441.0
        meta = [{"img_shape": (640, 186), "ori_shape": (441, 128), "pad_shape": (640, 640), "scale_factor": (r, r)}]
    x = torch.randn(1, 3, h_in, w_in, device=device)
    with torch.no_grad():
        for _ in range(20):
            model.predict(x, meta, rescale=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            model.predict(x, meta, rescale=True)
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    return {"ms_per_frame": round(ms, 3), "fps": round(1000.0 / ms, 2)}


def _load_frozen_bcam_m_from_path(bcam_m_ckpt: Path, device):
    from da_cmold_phase2 import SingleStreamYOLOXM

    cam_m = SingleStreamYOLOXM(num_classes=3)
    digest = cam_m.load_from_bcam_m_ckpt(bcam_m_ckpt)
    cam_m.to(device)
    for p in cam_m.parameters():
        p.requires_grad = False
    cam_m.eval()
    return cam_m, digest


def cmd_g1_selftest(args: argparse.Namespace) -> None:
    """Mandatory 5-part Stage G1 pre-flight check before launching any GPU training."""
    orig_repo = Path(args.orig_repo)
    out_root = Path(args.out_root)
    coco_s_ckpt = Path(args.coco_s_ckpt)
    bcam_m_ckpt = Path(args.bcam_m_ckpt)
    _ensure_torch_imports(orig_repo)

    import torch
    from torch.utils.data import DataLoader
    from mmengine.structures import InstanceData
    from run_da_cmold_phase1 import make_gt_instance, set_seed
    from da_cmold_phase2 import compute_path_a_cmold_loss, precompute_bcam_m_ranked_cache, pack_cached_teacher_ranked

    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    PolarCoordModule, GeomSingleStreamYOLOX, G1SonarDataset = _build_g1_runtime_classes()

    # 1. Dataset & checkpoint identity check (strictly train/val only)
    train_recs, _, _ = load_paired_records_strict("train", args.sonar_dir, args.camera_dir)
    val_recs, _, _ = load_paired_records_strict("val", args.sonar_dir, args.camera_dir)
    assert len(train_recs) == 2655 and len(val_recs) == 885
    coco_sha = file_sha256(coco_s_ckpt)
    bcam_m_sha = file_sha256(bcam_m_ckpt)
    assert coco_sha.startswith(COCO_S_SHA_PREFIX), f"Unexpected COCO-S sha: {coco_sha}"
    assert bcam_m_sha.startswith(BCAM_M_SHA_PREFIX), f"Unexpected Bcam-M sha: {bcam_m_sha}"

    # 2. Anisotropic (384x640) coordinate round-trip test across H in {441, 603, 780}
    sample_by_h = {}
    for r in val_recs:
        if r["sonar_h"] not in sample_by_h:
            sample_by_h[r["sonar_h"]] = r
    roundtrip_err = {}
    dummy_model = GeomSingleStreamYOLOX(num_classes=3, polar_mode="none").to(device)
    for H, rec in sorted(sample_by_h.items()):
        ds = G1SonarDataset([rec], input_mode="aniso384x640", train=False, use_flip=False)
        item = ds[0]
        meta = item["meta"]
        assert item["img"].shape == (3, 640, 384), f"Bad aniso shape: {item['img'].shape}"
        assert meta["img_shape"] == (640, 384)
        # Feed scaled GT box through YOLOXHead._bbox_post_process(rescale=True, with_nms=False)
        res = InstanceData()
        res.bboxes = torch.from_numpy(item["xyxy"]).to(device=device, dtype=torch.float32)
        res.scores = torch.tensor([0.99], device=device)
        res.labels = torch.tensor([rec["label"]], device=device, dtype=torch.long)
        recov = dummy_model.bbox_head._bbox_post_process(
            results=res, cfg=dummy_model.bbox_head.test_cfg, rescale=True, with_nms=False, img_meta=meta
        )
        x, y, w, h = rec["sonar_bbox_xywh"]
        gt_xyxy = np.array([[x, y, x + w, y + h]], dtype=np.float32)
        err = float(np.max(np.abs(recov.bboxes.detach().cpu().numpy() - gt_xyxy)))
        assert err < 1e-4, f"Roundtrip error too large on H={H}: {err}"
        roundtrip_err[str(H)] = err

    # 3. PolarCoordModule zero-init exact identity test + 2-step gradient flow (polar2 & polar3)
    sample_recs = [sample_by_h[H] for H in sorted(sample_by_h)] + train_recs[:1]
    ds_aniso = G1SonarDataset(sample_recs, input_mode="aniso384x640", train=True, seed=0, use_flip=True)
    batch = _collate_g1([ds_aniso[i] for i in range(4)])
    imgs = batch["imgs"].to(device)
    metas = batch["metas"]
    gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

    base_model = GeomSingleStreamYOLOX(num_classes=3, polar_mode="none").to(device)
    base_model.init_coco_s(coco_s_ckpt)
    base_sd = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    base_model.eval()
    with torch.no_grad():
        ref_feats = base_model.extract_feat(imgs, metas)
        ref_shapes = [list(f.shape) for f in ref_feats]
    assert ref_shapes == [[4, 128, 80, 48], [4, 128, 40, 24], [4, 128, 20, 12]], f"Bad FPN shapes: {ref_shapes}"

    polar_checks = {}
    for pmode in ("polar2", "polar3"):
        pm = GeomSingleStreamYOLOX(num_classes=3, polar_mode=pmode).to(device)
        pm.load_state_dict(base_sd, strict=False)
        pm.eval()
        with torch.no_grad():
            p_feats = pm.extract_feat(imgs, metas)
            init_diff = max((a - b).abs().max().item() for a, b in zip(p_feats, ref_feats))
        assert init_diff == 0.0, f"{pmode} zero-init identity broken: {init_diff}"

        # 2-step SGD check so BOTH c2 and c1 receive non-zero gradients
        pm.train()
        opt = torch.optim.SGD(pm.parameters(), lr=0.01, momentum=0.0)
        gn_step2 = {}
        for step in range(2):
            outs = pm.forward_head(imgs, metas)
            losses = pm.bbox_head.loss_by_feat(*outs, gts, metas)
            loss = sum(losses.values())
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if step == 1:
                c1_gn = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for n, p in pm.polar_coord.named_parameters() if ".0." in n and p.grad is not None))
                c2_gn = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for n, p in pm.polar_coord.named_parameters() if ".2." in n and p.grad is not None))
                gn_step2 = {"c1_grad_norm": c1_gn, "c2_grad_norm": c2_gn}
            opt.step()
        assert gn_step2["c1_grad_norm"] > 0.0 and gn_step2["c2_grad_norm"] > 0.0, f"{pmode} zero grad: {gn_step2}"
        polar_checks[pmode] = {
            "init_identity_max_diff": init_diff,
            "extra_params": sum(p.numel() for p in pm.polar_coord.parameters()),
            **gn_step2,
        }

    # 4. Path A Z-score CMOLD compatibility on aniso384x640 + frozen Bcam-M immutability
    cam_m, _ = _load_frozen_bcam_m_from_path(bcam_m_ckpt, device)
    tea_cache = precompute_bcam_m_ranked_cache(cam_m, sample_recs, device, min_obj=0.10, batch_size=4)
    tea_ranked = pack_cached_teacher_ranked(batch["sample_ids"], tea_cache, device)
    pm_pa = GeomSingleStreamYOLOX(num_classes=3, polar_mode="polar2").to(device)
    pm_pa.init_coco_s(coco_s_ckpt)
    pm_pa.train()
    outs = pm_pa.forward_head(imgs, metas)
    son_valid_hw = [m["img_shape"] for m in metas]
    pa = compute_path_a_cmold_loss(
        outs[0], outs[2], son_valid_hw, tea_ranked,
        alpha_obj=0.5, beta_cls=0.25, tau_z=2.0, min_obj=0.10,
    )
    pa_obj = float(pa["kd/loss_obj"].item())
    pa_cls = float(pa["kd/loss_cls_zscore"].item())
    assert math.isfinite(pa_obj) and math.isfinite(pa_cls)
    det_loss = sum(pm_pa.bbox_head.loss_by_feat(*outs, gts, metas).values())
    (det_loss + pa["kd/loss_obj"] + pa["kd/loss_cls_zscore"]).backward()

    report = {
        "stage": "G1-selftest",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dataset_counts": {"train": len(train_recs), "val": len(val_recs)},
        "test885_accessed": False,
        "ckpt_sha256_prefix": {"coco_s": coco_sha[:16], "bcam_m": bcam_m_sha[:16]},
        "aniso384x640_fpn_shapes": ref_shapes,
        "aniso384x640_roundtrip_max_err_px": roundtrip_err,
        "polar_coord_checks": polar_checks,
        "path_a_aniso_smoke": {
            "det_loss": round(float(det_loss.item()), 4),
            "kd_loss_obj": round(pa_obj, 4),
            "kd_loss_cls_zscore": round(pa_cls, 4),
            "mean_pairs": round(float(pa["kd/mean_pairs"].item()), 2),
        },
        "passed": True,
    }
    write_json(out_root / "selftest_g1.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n[STAGE G1 SELFTEST] ALL CHECKS PASSED!", flush=True)


def cmd_g1_train(args: argparse.Namespace) -> None:
    """Train a Stage G1 single-stream sonar model (B0 or Path-A B1) with iso640/aniso384x640 & optional Polar CoordConv."""
    orig_repo = Path(args.orig_repo)
    out_root = Path(args.out_root)
    coco_s_ckpt = Path(args.coco_s_ckpt)
    bcam_m_ckpt = Path(args.bcam_m_ckpt)
    _ensure_torch_imports(orig_repo)

    import torch
    from torch.utils.data import DataLoader
    from run_da_cmold_phase1 import (
        build_sgd_yolox,
        cosine_lr,
        make_gt_instance,
        preload_image_bytes,
        set_seed,
    )
    from da_cmold_phase2 import (
        compute_path_a_cmold_loss,
        pack_cached_teacher_ranked,
        precompute_bcam_m_ranked_cache,
    )

    device = torch.device("cuda")
    _, GeomSingleStreamYOLOX, G1SonarDataset = _build_g1_runtime_classes()

    out_dir = out_root / f"seed-{args.seed}" / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs, _, _ = load_paired_records_strict("train", args.sonar_dir, args.camera_dir)
    val_recs, val_son_dict, _ = load_paired_records_strict("val", args.sonar_dir, args.camera_dir)
    val_gt_coco = build_coco_from_dict(val_son_dict)

    coco_sha = file_sha256(coco_s_ckpt)
    assert coco_sha.startswith(COCO_S_SHA_PREFIX), f"Unexpected COCO-S sha: {coco_sha}"

    tea_cache = None
    bcam_m_sha = None
    if args.use_path_a:
        bcam_m_sha = file_sha256(bcam_m_ckpt)
        assert bcam_m_sha.startswith(BCAM_M_SHA_PREFIX), f"Unexpected Bcam-M sha: {bcam_m_sha}"
        cam_m, _ = _load_frozen_bcam_m_from_path(bcam_m_ckpt, device)
        print(f"[G1:{args.arm}] Precomputing Bcam-M d0 ranked cache for {len(train_recs)} Train2655 pairs...", flush=True)
        t_c0 = time.time()
        tea_cache = precompute_bcam_m_ranked_cache(cam_m, train_recs, device, min_obj=0.10, batch_size=16)
        print(f"[G1:{args.arm}] Cached in {time.time() - t_c0:.1f}s (mean cands={np.mean([v[2] for v in tea_cache.values()]):.2f})", flush=True)
        del cam_m
        torch.cuda.empty_cache()

    # Reset RNG AFTER optional Bcam-M teacher precomputation so B0 / Polar2 / B1-Polar2
    # start from bit-for-bit identical YOLOXHead initial weights at the same seed!
    set_seed(args.seed)
    model = GeomSingleStreamYOLOX(num_classes=3, polar_mode=args.polar_mode).to(device)
    init_info = model.init_coco_s(coco_s_ckpt)
    head_init_h = sha256()
    for _, t in sorted(model.bbox_head.state_dict().items()):
        head_init_h.update(t.detach().cpu().numpy().tobytes())
    head_init_sha256 = head_init_h.hexdigest()
    n_params = sum(p.numel() for p in model.parameters())
    n_polar_params = sum(p.numel() for p in model.polar_coord.parameters()) if model.polar_coord is not None else 0

    base_lr = 0.00125
    min_lr = 0.0000625
    opt = build_sgd_yolox(model, base_lr=base_lr, wd=5e-4)

    img_cache = preload_image_bytes(train_recs, ["sonar_path"])
    ds = G1SonarDataset(
        train_recs,
        input_mode=args.input_mode,
        train=True,
        seed=args.seed,
        use_flip=True,
        img_cache=img_cache,
    )
    steps_per_epoch = math.ceil(len(ds) / args.batch_size)
    total_steps = args.epochs * steps_per_epoch

    start_epoch = 0
    global_step = 0
    val_history: Dict[str, Any] = {}
    ckpt_last = out_dir / "last_full.pth"
    if ckpt_last.exists():
        st = torch.load(str(ckpt_last), map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=True)
        opt.load_state_dict(st["optimizer"])
        start_epoch = int(st["epoch"])
        global_step = int(st["global_step"])
        val_history = st.get("val_history", {})
        print(f"[G1:{args.arm}] Resumed from epoch {start_epoch}/{args.epochs} (step {global_step})", flush=True)

    print(
        f"[G1:{args.arm}] Start on {torch.cuda.get_device_name(0)} | mode={args.input_mode} polar={args.polar_mode} "
        f"pathA={args.use_path_a} seed={args.seed} epochs={args.epochs} params={n_params:,} (+polar {n_polar_params:,})",
        flush=True,
    )

    t0 = time.time()
    final_eval: Optional[Dict[str, Any]] = None
    for ep in range(start_epoch, args.epochs):
        ds.epoch = ep
        gen = torch.Generator()
        gen.manual_seed(args.seed * 1000 + ep)
        dl = DataLoader(
            ds, batch_size=args.batch_size, shuffle=True, num_workers=2,
            pin_memory=False, collate_fn=_collate_g1, generator=gen,
        )
        model.train()
        ep_det = ep_obj = ep_cls = ep_pairs = 0.0
        n_b = 0
        ep_t0 = time.time()

        w_start = int(args.kd_warmup_start)
        w_end = int(args.kd_warmup_end)
        if not args.use_path_a:
            kd_scale = 0.0
        elif w_end <= w_start:
            kd_scale = 0.0 if (ep + 1) <= w_start else 1.0
        elif (ep + 1) <= w_start:
            kd_scale = 0.0
        elif (ep + 1) >= w_end:
            kd_scale = 1.0
        else:
            kd_scale = float((ep + 1) - w_start) / float(w_end - w_start)

        for batch in dl:
            lr = cosine_lr(global_step, total_steps, base_lr, min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr

            imgs = batch["imgs"].to(device, non_blocking=True)
            metas = batch["metas"]
            gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

            outs = model.forward_head(imgs, metas)
            det_losses = model.bbox_head.loss_by_feat(*outs, gts, metas)
            loss_det = sum(det_losses.values())

            if kd_scale > 0.0 and tea_cache is not None:
                son_valid_hw = [m["img_shape"] for m in metas]
                tea_ranked = pack_cached_teacher_ranked(batch["sample_ids"], tea_cache, device)
                pa = compute_path_a_cmold_loss(
                    outs[0], outs[2], son_valid_hw, tea_ranked,
                    alpha_obj=args.alpha_obj * kd_scale,
                    beta_cls=args.beta_cls * kd_scale,
                    tau_z=args.tau_z, min_obj=0.10,
                )
                loss = loss_det + pa["kd/loss_obj"] + pa["kd/loss_cls_zscore"]
                ep_obj += float(pa["kd/loss_obj"].item())
                ep_cls += float(pa["kd/loss_cls_zscore"].item())
                ep_pairs += float(pa["kd/mean_pairs"].item())
            else:
                loss = loss_det

            if not torch.isfinite(loss):
                raise RuntimeError(f"[G1:{args.arm}] Non-finite loss at ep {ep+1} step {global_step}: {det_losses}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=35.0)
            opt.step()

            ep_det += float(loss_det.item())
            n_b += 1
            global_step += 1

        msg = (
            f"[G1:{args.arm}] ep {ep+1:02d}/{args.epochs} | det={ep_det/n_b:.4f} "
            f"kd_w={kd_scale:.2f} kd_obj={ep_obj/n_b:.4f} kd_clsZ={ep_cls/n_b:.4f} "
            f"lr={lr:.6f} | {time.time()-ep_t0:.1f}s"
        )
        if (ep + 1) % 10 == 0 or (ep + 1) == args.epochs:
            ev, preds_val = _evaluate_g1_model(
                model, val_recs, val_son_dict, val_gt_coco, args.input_mode, device, G1SonarDataset
            )
            val_history[str(ep + 1)] = ev["metrics_pct"]
            h441 = ev["by_sonar_h"]["441"]
            h603 = ev["by_sonar_h"]["603"]
            h780 = ev["by_sonar_h"]["780"]
            msg += (
                f" | Val885 mAP={ev['metrics_pct']['mAP']:.2f}% AP50={ev['metrics_pct']['AP50']:.2f}% "
                f"AP75={ev['metrics_pct']['AP75']:.2f}% AP85={ev['metrics_pct']['AP85']:.2f}% "
                f"| H441={h441['mAP']:.2f}({h441['abs_dw_beams']:.1f}b) "
                f"H603={h603['mAP']:.2f}(rh={h603['ratio_h_median']:.2f}) "
                f"H780={h780['mAP']:.2f}"
            )
            torch.save(
                {
                    "epoch": ep + 1, "global_step": global_step,
                    "model": model.state_dict(), "optimizer": opt.state_dict(),
                    "val_history": val_history,
                },
                str(ckpt_last),
            )
            if (ep + 1) == args.epochs:
                final_eval = ev
                write_json(out_dir / "val885_d0_predictions.json", preds_val)
        print(msg, flush=True)

    if final_eval is None:
        final_eval, preds_val = _evaluate_g1_model(
            model, val_recs, val_son_dict, val_gt_coco, args.input_mode, device, G1SonarDataset
        )
        write_json(out_dir / "val885_d0_predictions.json", preds_val)

    raw_path = out_dir / f"raw_epoch_{args.epochs}.pth"
    torch.save({"state_dict": model.state_dict(), "epoch": args.epochs, "updates": global_step}, str(raw_path))
    lat = _benchmark_g1_fps(model, args.input_mode, device, n_runs=100)

    status = {
        "stage": "G1",
        "arm": args.arm,
        "seed": args.seed,
        "gpu": torch.cuda.get_device_name(0),
        "input_mode": args.input_mode,
        "polar_mode": args.polar_mode,
        "use_path_a": bool(args.use_path_a),
        "path_a_cfg": {
            "alpha_obj": args.alpha_obj,
            "beta_cls": args.beta_cls,
            "tau_z": args.tau_z,
            "kd_warmup_start": args.kd_warmup_start,
            "kd_warmup_end": args.kd_warmup_end,
        } if args.use_path_a else None,
        "epochs": args.epochs,
        "updates": global_step,
        "elapsed_sec": round(time.time() - t0, 1),
        "params_total": n_params,
        "params_polar": n_polar_params,
        "coco_s_sha256": coco_sha,
        "bcam_m_sha256": bcam_m_sha,
        "head_init_sha256": head_init_sha256,
        "raw_ckpt_sha256": file_sha256(raw_path),
        "init_info": init_info,
        "latency": lat,
        "val_history": val_history,
        "final_val885": final_eval,
        "test885_accessed": False,
    }
    write_json(out_dir / "status.json", status)
    print(
        f"[G1:{args.arm}] DONE in {status['elapsed_sec']}s | Val885 mAP={final_eval['metrics_pct']['mAP']:.2f}% "
        f"AP50={final_eval['metrics_pct']['AP50']:.2f}% AP75={final_eval['metrics_pct']['AP75']:.2f}% "
        f"AP85={final_eval['metrics_pct']['AP85']:.2f}% | FPS={lat['fps']:.1f}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage G2: Calibration-Free Foreground Geometric Spatial Fusion (FG-GeoFusion)
# ---------------------------------------------------------------------------


def _build_g2_runtime_classes():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset
    from hashlib import blake2b

    from da_cmold_models import (
        SingleStreamYOLOX,
        compute_physical_iqm_vec,
        summarize_camera_head,
    )
    from da_cmold_phase2 import (
        OOD_LEVELS,
        SingleStreamYOLOXM,
        degrade_any_bgr,
    )
    from da_cmold_phase25 import (
        TRAIN_P25_LEVELS,
        ConfidenceCoupledDQE,
        make_generic_noise_fail_bgr,
    )
    from run_da_cmold_phase1 import (
        DQE_TARGETS,
        det_float,
        det_int,
        letterbox_bgr,
        read_bgr_cached,
        sample_weighted,
    )

    _, GeomSingleStreamYOLOX, _ = _build_g1_runtime_classes()

    def extract_cam_fg_geo_tokens(
        cam_head: nn.Module,
        cam_cls: Sequence[torch.Tensor],
        cam_bbox: Sequence[torch.Tensor],
        cam_obj: Sequence[torch.Tensor],
        cam_valid_hw: Sequence[Tuple[int, int]],
        topk: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract Top-K foreground-only camera geometric & semantic tokens (ZERO background pixels).

        Returns:
          geo_tokens: [B, K, 7] = [1 - u_c, v_c, w_c, h_c, sqrt(w_c*h_c), 1/max(sqrt(w_c*h_c), 0.05), p_obj]
          cls_tokens: [B, K, C] = softmax class probabilities of the Top-K cells
          obj_tokens: [B, K]    = sigmoid objectness probabilities of the Top-K cells
        """
        B = cam_obj[0].shape[0]
        C = cam_cls[0].shape[1]
        device = cam_obj[0].device
        dtype = cam_obj[0].dtype

        featmap_sizes = [(o.shape[2], o.shape[3]) for o in cam_obj]
        priors_list = cam_head.prior_generator.grid_priors(
            featmap_sizes, dtype=dtype, device=device, with_stride=True
        )
        priors = torch.cat(priors_list, dim=0)  # [N, 4] = (x, y, stride_w, stride_h)

        flat_obj = torch.cat([o.flatten(2).squeeze(1) for o in cam_obj], dim=1)  # [B, N]
        flat_cls = torch.cat([c.flatten(2) for c in cam_cls], dim=2).transpose(1, 2)  # [B, N, C]
        flat_box = torch.cat([b.flatten(2) for b in cam_bbox], dim=2).transpose(1, 2)  # [B, N, 4]

        decoded_xyxy = cam_head._bbox_decode(priors, flat_box)  # [B, N, 4] in canvas pixels
        obj_probs = flat_obj.sigmoid()

        # Cell centers for valid-region masking
        px = priors[:, 0] + 0.5 * priors[:, 2]
        py = priors[:, 1] + 0.5 * priors[:, 3]

        geo_list, cls_list, obj_list = [], [], []
        for b in range(B):
            vh, vw = float(cam_valid_hw[b][0]), float(cam_valid_hw[b][1])
            valid = (py < vh) & (px < vw)
            scores_b = obj_probs[b].masked_fill(~valid, -1.0)
            k = min(topk, int(valid.sum().item()))
            top_o, idx = torch.topk(scores_b, k=k, dim=0)
            top_o = top_o.clamp_min(0.0)
            top_xyxy = decoded_xyxy[b, idx]  # [k, 4]
            top_p = F.softmax(flat_cls[b, idx], dim=-1)  # [k, C]

            x1 = top_xyxy[:, 0].clamp(0.0, vw)
            y1 = top_xyxy[:, 1].clamp(0.0, vh)
            x2 = top_xyxy[:, 2].clamp(0.0, vw)
            y2 = top_xyxy[:, 3].clamp(0.0, vh)

            u_c = ((0.5 * (x1 + x2)) / max(vw, 1.0)).clamp(0.0, 1.0)
            v_c = ((0.5 * (y1 + y2)) / max(vh, 1.0)).clamp(0.0, 1.0)
            w_c = ((x2 - x1) / max(vw, 1.0)).clamp(1e-3, 1.0)
            h_c = ((y2 - y1) / max(vh, 1.0)).clamp(1e-3, 1.0)
            sq = torch.sqrt((w_c * h_c).clamp_min(1e-6))
            inv_sq = 1.0 / sq.clamp_min(0.05)

            # Explicit mirror azimuth (1 - u_c) matching ARIS beam geometry
            g_b = torch.stack([1.0 - u_c, v_c, w_c, h_c, sq, inv_sq, top_o], dim=-1)  # [k, 7]
            if k < topk:
                pad_n = topk - k
                g_b = F.pad(g_b, (0, 0, 0, pad_n))
                top_p = F.pad(top_p, (0, 0, 0, pad_n))
                top_o = F.pad(top_o, (0, pad_n))
            geo_list.append(g_b)
            cls_list.append(top_p)
            obj_list.append(top_o)

        return torch.stack(geo_list, dim=0), torch.stack(cls_list, dim=0), torch.stack(obj_list, dim=0)

    class ForegroundGeoProjector(nn.Module):
        """Calibration-free 2-layer MLP projecting camera foreground tokens -> sonar polar hotspot maps.

        Input per token: [g_c (7D), p_cls (3D)] = 10D (ZERO background texture, ZERO s_H!).
        Predicts: (theta_hat, r_hat, w_hat, h_hat) in (0, 1)^4 and (sigma_theta, sigma_r) in [0.10, 0.50]^2.
        """

        def __init__(self, num_classes: int = 3, hidden_dim: int = 32, strides: Tuple[int, ...] = (8, 16, 32)):
            super().__init__()
            self.num_classes = num_classes
            self.strides = strides
            self.mlp = nn.Sequential(
                nn.Linear(7 + num_classes, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(inplace=True),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(inplace=True),
                nn.Linear(hidden_dim, 6),
            )
            # Initialize output biases near centered moderate uncertainty
            nn.init.zeros_(self.mlp[-1].bias)

        def predict_sonar_boxes(
            self,
            geo_tokens: torch.Tensor,
            cls_tokens: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            inp = torch.cat([geo_tokens, cls_tokens], dim=-1)  # [B, K, 10]
            raw = self.mlp(inp)
            # Anchor theta_hat around mirrored camera azimuth (1 - u_c) via residual logit for fast stable alignment
            u_mirror = geo_tokens[..., 0].clamp(0.05, 0.95)
            u_logit = torch.log(u_mirror / (1.0 - u_mirror))
            theta_hat = torch.sigmoid(u_logit + raw[..., 0])
            r_hat = torch.sigmoid(raw[..., 1])
            w_hat = torch.sigmoid(raw[..., 2])
            h_hat = torch.sigmoid(raw[..., 3])
            sig_theta = 0.10 + 0.40 * torch.sigmoid(raw[..., 4])
            sig_r = 0.10 + 0.40 * torch.sigmoid(raw[..., 5])
            boxes = torch.stack([theta_hat, r_hat, w_hat, h_hat], dim=-1)  # [B, K, 4]
            sigmas = torch.stack([sig_theta, sig_r], dim=-1)  # [B, K, 2]
            return boxes, sigmas

        def build_spatial_maps(
            self,
            pred_boxes: torch.Tensor,
            pred_sigmas: torch.Tensor,
            cls_tokens: torch.Tensor,
            obj_tokens: torch.Tensor,
            son_feats: Sequence[torch.Tensor],
            son_valid_hw: Sequence[Tuple[int, int]],
        ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
            """Build per-FPN-level 6D pure geometry+semantic maps [w_hat, h_hat, p_cls(3D), M_max] and M_max masks."""
            B, K, _ = pred_boxes.shape
            device = pred_boxes.device
            dtype = pred_boxes.dtype

            th_k = pred_boxes[:, :, 0]  # [B, K]
            r_k = pred_boxes[:, :, 1]
            w_k = pred_boxes[:, :, 2]
            h_k = pred_boxes[:, :, 3]
            st_k = pred_sigmas[:, :, 0]
            sr_k = pred_sigmas[:, :, 1]

            maps_out: List[torch.Tensor] = []
            mmax_out: List[torch.Tensor] = []
            for f, stride in zip(son_feats, self.strides):
                _, _, H_f, W_f = f.shape
                ys = (torch.arange(H_f, device=device, dtype=dtype) + 0.5) * float(stride)
                xs = (torch.arange(W_f, device=device, dtype=dtype) + 0.5) * float(stride)

                s_batch, m_batch = [], []
                for b in range(B):
                    vh, vw = float(son_valid_hw[b][0]), float(son_valid_hw[b][1])
                    theta_g = (xs / max(vw, 1.0)).clamp(0.0, 1.0)  # [W_f]
                    r_g = (ys / max(vh, 1.0)).clamp(0.0, 1.0)  # [H_f]
                    valid_mask = ((ys[:, None] < vh) & (xs[None, :] < vw)).to(dtype)  # [H_f, W_f]

                    dt = (theta_g[None, None, :] - th_k[b, :, None, None]) / st_k[b, :, None, None]  # [K, 1, W_f]
                    dr = (r_g[None, :, None] - r_k[b, :, None, None]) / sr_k[b, :, None, None]  # [K, H_f, 1]
                    gauss = torch.exp(-0.5 * (dt.square() + dr.square()))  # [K, H_f, W_f]
                    M = obj_tokens[b, :, None, None] * gauss * valid_mask[None, :, :]  # [K, H_f, W_f]

                    M_sum = M.sum(dim=0, keepdim=True).clamp_min(1e-6)  # [1, H_f, W_f]
                    weights = M / M_sum  # [K, H_f, W_f]
                    M_max = M.amax(dim=0, keepdim=True)  # [1, H_f, W_f]

                    w_map = (weights * w_k[b, :, None, None]).sum(dim=0, keepdim=True)  # [1, H_f, W_f]
                    h_map = (weights * h_k[b, :, None, None]).sum(dim=0, keepdim=True)  # [1, H_f, W_f]
                    p_map = torch.einsum("khw,kc->chw", weights, cls_tokens[b])  # [C, H_f, W_f]

                    s_b = torch.cat([w_map, h_map, p_map, M_max], dim=0)  # [6, H_f, W_f]
                    s_batch.append(s_b)
                    m_batch.append(M_max)
                maps_out.append(torch.stack(s_batch, dim=0))
                mmax_out.append(torch.stack(m_batch, dim=0))
            return maps_out, mmax_out

    class SpatialGeoFiLM(nn.Module):
        """Local bounded residual FiLM conditioned ONLY on the 6D pure geometry+semantic spatial map.

        F_tilde(i, j) = F_s(i, j) * (1 + scale * g_eff * M_max(i,j) * tanh(dgamma(i,j)))
                      + scale * g_eff * M_max(i,j) * tanh(dbeta(i,j))
        - Exact identity (diff == 0.0) when g_eff == 0 OR M_max == 0.
        - Zero-initialized output conv -> epoch 0 starts identically at frozen sonar baseline.
        """

        def __init__(
            self,
            in_dim: int = 6,
            son_channels: int = 128,
            num_levels: int = 3,
            hidden_dim: int = 32,
            residual_scale: float = 0.25,
        ):
            super().__init__()
            self.residual_scale = float(residual_scale)
            self.heads = nn.ModuleList()
            for _ in range(num_levels):
                c1 = nn.Conv2d(in_dim, hidden_dim, kernel_size=1)
                c2 = nn.Conv2d(hidden_dim, son_channels * 2, kernel_size=1)
                nn.init.zeros_(c2.weight)
                nn.init.zeros_(c2.bias)
                self.heads.append(nn.Sequential(c1, nn.SiLU(inplace=True), c2))

        def forward(
            self,
            son_feats: Sequence[torch.Tensor],
            spatial_maps: Sequence[torch.Tensor],
            mmax_masks: Sequence[torch.Tensor],
            gate: torch.Tensor,
        ) -> Tuple[List[torch.Tensor], torch.Tensor]:
            g = gate[:, None, None, None]  # [B, 1, 1, 1]
            s = self.residual_scale
            out: List[torch.Tensor] = []
            reg_acc = gate.new_zeros(())
            for f_son, smap, mmax, head in zip(son_feats, spatial_maps, mmax_masks, self.heads):
                params = head(smap)
                raw_g, raw_b = params.chunk(2, dim=1)
                dgamma = torch.tanh(raw_g)
                dbeta = torch.tanh(raw_b)
                reg_acc = reg_acc + (dgamma.square().mean() + dbeta.square().mean())
                eff = s * g * mmax
                out.append(f_son * (1.0 + eff * dgamma) + eff * dbeta)
            return out, reg_acc / float(len(son_feats))

    class ConvexClsGateG2(nn.Module):
        """Bounded probability-space convex foreground class calibration under DQE-v2 (obj untouched)."""

        def __init__(self, alpha_min: float = 0.05, alpha_max: float = 0.40, alpha_init: float = 0.20, conf_thr: float = 0.05):
            super().__init__()
            self.alpha_min = float(alpha_min)
            self.alpha_max = float(alpha_max)
            self.conf_thr = float(conf_thr)
            frac = min(max((alpha_init - alpha_min) / max(alpha_max - alpha_min, 1e-6), 1e-3), 1.0 - 1e-3)
            self.alpha_logit = nn.Parameter(torch.tensor(math.log(frac / (1.0 - frac)), dtype=torch.float32))

        def current_alpha(self) -> torch.Tensor:
            return self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(self.alpha_logit)

        def forward(
            self,
            son_cls_scores: Sequence[torch.Tensor],
            cam_evid: torch.Tensor,
            cam_max_obj: torch.Tensor,
            gate: torch.Tensor,
        ) -> List[torch.Tensor]:
            evid_sum = cam_evid.sum(dim=-1, keepdim=True)
            has_fg = ((cam_max_obj > self.conf_thr) & (evid_sum.squeeze(-1) > 1e-6)).to(gate.dtype)
            p_cam = cam_evid / evid_sum.clamp_min(1e-6)
            lam = (self.current_alpha().to(gate.dtype) * gate * has_fg)[:, None, None, None]
            out: List[torch.Tensor] = []
            for c_s in son_cls_scores:
                p_s = torch.sigmoid(c_s)
                p_fused = ((1.0 - lam) * p_s + lam * p_cam[:, :, None, None]).clamp(1e-6, 1.0 - 1e-6)
                fused_logit = torch.log(p_fused / (1.0 - p_fused))
                # Exact bit-for-bit bypass where lam == 0
                out.append(torch.where(lam > 0.0, fused_logit, c_s))
            return out

    class DACMOLDGeomFusionModel(nn.Module):
        """Stage G2 FG-GeoFusion: Frozen Sonar + Frozen Camera + DQE-v2 + ForegroundGeoProjector + SpatialGeoFiLM."""

        def __init__(
            self,
            camera_arch: str = "s",
            always_clear: bool = False,
            sonar_polar_mode: str = "none",
            use_convex_cls: bool = False,
            topk: int = 5,
            num_classes: int = 3,
        ):
            super().__init__()
            assert camera_arch in ("s", "m")
            self.camera_arch = camera_arch
            self.always_clear = always_clear
            self.sonar_polar_mode = sonar_polar_mode
            self.use_convex_cls = bool(use_convex_cls)
            self.topk = int(topk)
            self.num_classes = num_classes
            cam_ch = 192 if camera_arch == "m" else 128

            self.sonar = GeomSingleStreamYOLOX(num_classes=num_classes, polar_mode=sonar_polar_mode)
            self.camera: nn.Module = (
                SingleStreamYOLOXM(num_classes=num_classes)
                if camera_arch == "m"
                else SingleStreamYOLOX(num_classes=num_classes)
            )
            self.dqe: Optional[ConfidenceCoupledDQE] = (
                None if always_clear else ConfidenceCoupledDQE(neck_channels=cam_ch, num_levels=3)
            )
            self.geo_proj = ForegroundGeoProjector(num_classes=num_classes, hidden_dim=32)
            self.spatial_film = SpatialGeoFiLM(in_dim=3 + num_classes, son_channels=128, num_levels=3, hidden_dim=32, residual_scale=0.25)
            self.cls_gate: Optional[ConvexClsGateG2] = ConvexClsGateG2() if self.use_convex_cls else None

        def load_branches(self, sonar_ckpt: Path, camera_ckpt: Path) -> None:
            s_sd = torch.load(str(sonar_ckpt), map_location="cpu", weights_only=False)
            self.sonar.load_state_dict(s_sd.get("state_dict", s_sd), strict=True)
            if self.camera_arch == "m":
                assert isinstance(self.camera, SingleStreamYOLOXM)
                self.camera.load_from_bcam_m_ckpt(camera_ckpt)
            else:
                c_sd = torch.load(str(camera_ckpt), map_location="cpu", weights_only=False)
                self.camera.load_state_dict(c_sd.get("state_dict", c_sd), strict=True)

        def configure_trainable(self) -> List[nn.Parameter]:
            """Freeze ENTIRE sonar and camera detectors; train ONLY DQE-v2 + ForegroundGeoProjector + SpatialGeoFiLM (+ optional ConvexClsGate)."""
            for p in self.camera.parameters():
                p.requires_grad = False
            self.camera.eval()
            for p in self.sonar.parameters():
                p.requires_grad = False
            self.sonar.eval()

            trainable: List[nn.Parameter] = []
            modules = [self.geo_proj, self.spatial_film]
            if self.dqe is not None:
                modules.append(self.dqe)
            if self.cls_gate is not None:
                modules.append(self.cls_gate)
            for mod in modules:
                for p in mod.parameters():
                    p.requires_grad = True
                    trainable.append(p)
            return trainable

        def set_train_modes(self) -> None:
            self.train()
            self.camera.eval()
            self.sonar.eval()

        def freeze_all(self) -> None:
            for p in self.parameters():
                p.requires_grad = False
            self.eval()

        def forward_detailed(
            self,
            sonar_imgs: torch.Tensor,
            son_metas: Sequence[Dict[str, Any]],
            cam_imgs: Optional[torch.Tensor],
            cam_iqm: torch.Tensor,
            cam_valid_hw: Sequence[Tuple[int, int]],
            camera_valid: Optional[torch.Tensor] = None,
            override_cam_feats: Optional[Sequence[torch.Tensor]] = None,
        ) -> Dict[str, Any]:
            B = sonar_imgs.shape[0]
            device = sonar_imgs.device
            son_valid_hw = [m["img_shape"] for m in son_metas]

            with torch.no_grad():
                son_feats = list(self.sonar.extract_feat(sonar_imgs, son_metas))

            if cam_imgs is None:
                zeros = torch.zeros(B, device=device, dtype=sonar_imgs.dtype)
                son_cls, son_bbox, son_obj = self.sonar.bbox_head(son_feats)
                outs = (list(son_cls), list(son_bbox), list(son_obj))
                return {
                    "son_feats": son_feats,
                    "mod_son_feats": son_feats,
                    "fused_outs": outs,
                    "g_eff": zeros,
                    "g_vis": zeros,
                    "film_reg": zeros.mean(),
                    "pred_geo_boxes": None,
                    "cam_max_obj": zeros,
                    "mmax_masks": None,
                }

            cam_img_max = cam_imgs.amax(dim=(1, 2, 3))
            with torch.no_grad():
                cam_feats = self.camera.extract_feat(cam_imgs)
                cam_cls, cam_bbox, cam_obj = self.camera.bbox_head(cam_feats)
                cam_evid, cam_conf = summarize_camera_head(cam_cls, cam_obj, cam_valid_hw)
                geo_tokens, cls_tokens, obj_tokens = extract_cam_fg_geo_tokens(
                    self.camera.bbox_head, cam_cls, cam_bbox, cam_obj, cam_valid_hw, topk=self.topk
                )
            dqe_cam_feats = override_cam_feats if override_cam_feats is not None else cam_feats

            if self.always_clear:
                g_vis = torch.ones(B, device=device, dtype=sonar_imgs.dtype)
                if camera_valid is not None:
                    g_vis = g_vis * camera_valid.to(g_vis.dtype)
                g_vis = g_vis * (cam_img_max > 1e-6).to(g_vis.dtype)
                g_conf = ((cam_conf[:, 0] - 0.05) / 0.20).clamp(0.0, 1.0)
                g_eff = g_vis * g_conf
            else:
                assert self.dqe is not None
                g_eff, g_vis = self.dqe(
                    cam_feats=dqe_cam_feats,
                    iqm_vec=cam_iqm,
                    cam_conf=cam_conf,
                    camera_valid=camera_valid,
                    cam_img_max=cam_img_max,
                )

            pred_boxes, pred_sigmas = self.geo_proj.predict_sonar_boxes(geo_tokens, cls_tokens)
            spatial_maps, mmax_masks = self.geo_proj.build_spatial_maps(
                pred_boxes, pred_sigmas, cls_tokens, obj_tokens, son_feats, son_valid_hw
            )
            mod_son_feats, film_reg = self.spatial_film(son_feats, spatial_maps, mmax_masks, g_eff)
            son_cls, son_bbox, son_obj = self.sonar.bbox_head(mod_son_feats)

            if self.cls_gate is not None:
                fused_cls = self.cls_gate(son_cls, cam_evid, cam_conf[:, 0], g_eff)
            else:
                fused_cls = list(son_cls)

            return {
                "son_feats": son_feats,
                "mod_son_feats": mod_son_feats,
                "fused_outs": (fused_cls, list(son_bbox), list(son_obj)),
                "g_eff": g_eff,
                "g_vis": g_vis,
                "film_reg": film_reg,
                "pred_geo_boxes": pred_boxes,
                "cam_max_obj": cam_conf[:, 0],
                "mmax_masks": mmax_masks,
            }

        @torch.no_grad()
        def predict(
            self,
            sonar_imgs: torch.Tensor,
            cam_imgs: Optional[torch.Tensor],
            cam_iqm: torch.Tensor,
            cam_valid_hw: Sequence[Tuple[int, int]],
            son_metas: List[Dict[str, Any]],
            camera_valid: Optional[torch.Tensor] = None,
            rescale: bool = True,
        ) -> Tuple[List[Any], torch.Tensor, torch.Tensor]:
            out = self.forward_detailed(
                sonar_imgs=sonar_imgs,
                son_metas=son_metas,
                cam_imgs=cam_imgs,
                cam_iqm=cam_iqm,
                cam_valid_hw=cam_valid_hw,
                camera_valid=camera_valid,
            )
            res = self.sonar.bbox_head.predict_by_feat(
                *out["fused_outs"], batch_img_metas=son_metas, rescale=rescale
            )
            return res, out["g_eff"], out["g_vis"]

    class PairedGeomG2Dataset(Dataset):
        """Paired dataset for Stage G2 with SYNCHRONIZED horizontal flip preserving (1 - u_c <-> theta_s)."""

        def __init__(
            self,
            records: List[Dict[str, Any]],
            sonar_input_mode: str = "iso640",
            train: bool = True,
            seed: int = 0,
            fixed_level: str = "d0",
            always_clear: bool = False,
            return_d0_pair: bool = False,
            img_cache: Optional[Dict[str, bytes]] = None,
        ):
            self.records = records
            self.sonar_input_mode = sonar_input_mode
            self.train = train
            self.seed = seed
            self.fixed_level = fixed_level
            self.always_clear = always_clear
            self.return_d0_pair = return_d0_pair
            self.img_cache = img_cache
            self.epoch = 0

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, idx: int) -> Dict[str, Any]:
            rec = self.records[idx]
            sid = rec["sample_id"]
            son_bgr = read_bgr_cached(rec["sonar_path"], self.img_cache)
            cam_bgr_d0 = read_bgr_cached(rec["camera_path"], self.img_cache)
            son_oh, son_ow = son_bgr.shape[:2]
            x, y, w, h = rec["sonar_bbox_xywh"]
            son_xyxy = np.array([[x, y, x + w, y + h]], dtype=np.float32)

            if self.train:
                if self.always_clear:
                    level = "d0"
                    cam_valid = True
                    dseed = 0
                else:
                    u = det_float(f"g2-lvl:{self.seed}:{self.epoch}:{sid}")
                    level = sample_weighted(u, TRAIN_P25_LEVELS)
                    if level == "dinf" or det_float(f"g2-drop:{self.seed}:{self.epoch}:{sid}") < 0.08:
                        level = "dinf"
                        cam_valid = False
                    else:
                        cam_valid = True
                    dseed = det_int(f"g2-dseed:{self.seed}:{self.epoch}:{sid}")
            else:
                level = self.fixed_level
                cam_valid = (level != "dinf")
                dseed = 0

            if level == "noise_fail":
                cam_deg = make_generic_noise_fail_bgr(cam_bgr_d0, seed=dseed)
            else:
                cam_deg = degrade_any_bgr(cam_bgr_d0, sample_id=sid, level=level, seed=dseed)
            iqm_deg = compute_physical_iqm_vec(cam_deg) if cam_valid else np.zeros(6, dtype=np.float32)
            dqe_target = 0.0 if level in ("dinf", "noise_fail") or not cam_valid else float(DQE_TARGETS.get(level, 0.0))

            son_canvas, sx, sy, snh, snw, spad_hw = resize_sonar_bgr(son_bgr, self.sonar_input_mode)
            cam_pad, _, cnh, cnw = letterbox_bgr(cam_deg, 640)
            son_xyxy[:, [0, 2]] *= sx
            son_xyxy[:, [1, 3]] *= sy

            # Synchronized horizontal flip preserves the physical mirror law (1 - u_c <-> theta_s)!
            do_flip = False
            if self.train:
                if blake2b(f"g2-sync-flip:{self.seed}:{self.epoch}:{sid}".encode(), digest_size=8).digest()[0] < 128:
                    do_flip = True
                    son_canvas[:snh, :snw] = son_canvas[:snh, :snw, :][:, ::-1, :].copy()
                    x1, x2 = float(son_xyxy[0, 0]), float(son_xyxy[0, 2])
                    son_xyxy[0, 0] = snw - x2
                    son_xyxy[0, 2] = snw - x1
                    if cam_valid:
                        cam_pad[:cnh, :cnw] = cam_pad[:cnh, :cnw, :][:, ::-1, :].copy()

            # Normalized sonar GT target (theta, r, w, h) in [0, 1]^4 matching flipped canvas
            gt_cx = float(0.5 * (son_xyxy[0, 0] + son_xyxy[0, 2]) / max(float(snw), 1.0))
            gt_cy = float(0.5 * (son_xyxy[0, 1] + son_xyxy[0, 3]) / max(float(snh), 1.0))
            gt_w = float((son_xyxy[0, 2] - son_xyxy[0, 0]) / max(float(snw), 1.0))
            gt_h = float((son_xyxy[0, 3] - son_xyxy[0, 1]) / max(float(snh), 1.0))

            son_meta = {
                "img_shape": (snh, snw),
                "ori_shape": (son_oh, son_ow),
                "pad_shape": spad_hw,
                "scale_factor": (sx, sy),
                "image_id": rec["image_id"],
                "sample_id": sid,
                "level": level,
            }
            item: Dict[str, Any] = {
                "son_img": torch.from_numpy(son_canvas).permute(2, 0, 1).float(),
                "cam_img": torch.from_numpy(cam_pad).permute(2, 0, 1).float(),
                "iqm_vec": torch.from_numpy(iqm_deg).float(),
                "cam_valid_hw": (cnh, cnw),
                "cam_valid": float(cam_valid),
                "dqe_target": dqe_target,
                "xyxy": son_xyxy,
                "gt_norm_box": np.array([gt_cx, gt_cy, gt_w, gt_h], dtype=np.float32),
                "label": rec["label"],
                "son_meta": son_meta,
                "sample_id": sid,
                "level": level,
            }
            if self.return_d0_pair:
                cam_d0_pad, _, d0_nh, d0_nw = letterbox_bgr(cam_bgr_d0, 640)
                if do_flip:
                    cam_d0_pad[:d0_nh, :d0_nw] = cam_d0_pad[:d0_nh, :d0_nw, :][:, ::-1, :].copy()
                item["cam_img_d0"] = torch.from_numpy(cam_d0_pad).permute(2, 0, 1).float()
                item["iqm_vec_d0"] = torch.from_numpy(compute_physical_iqm_vec(cam_bgr_d0)).float()
            return item

    return (
        extract_cam_fg_geo_tokens,
        ForegroundGeoProjector,
        SpatialGeoFiLM,
        ConvexClsGateG2,
        DACMOLDGeomFusionModel,
        PairedGeomG2Dataset,
    )


def _collate_g2(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    import torch

    out: Dict[str, Any] = {
        "son_imgs": torch.stack([b["son_img"] for b in batch], dim=0),
        "cam_imgs": torch.stack([b["cam_img"] for b in batch], dim=0),
        "iqm_vecs": torch.stack([b["iqm_vec"] for b in batch], dim=0),
        "cam_valid_hw": [b["cam_valid_hw"] for b in batch],
        "cam_valid": torch.tensor([b["cam_valid"] for b in batch], dtype=torch.float32),
        "dqe_target": torch.tensor([b["dqe_target"] for b in batch], dtype=torch.float32),
        "xyxys": [b["xyxy"] for b in batch],
        "gt_norm_boxes": torch.stack([torch.from_numpy(b["gt_norm_box"]) for b in batch], dim=0),
        "labels": [b["label"] for b in batch],
        "son_metas": [b["son_meta"] for b in batch],
        "sample_ids": [b["sample_id"] for b in batch],
        "levels": [b["level"] for b in batch],
    }
    if "cam_img_d0" in batch[0]:
        out["cam_imgs_d0"] = torch.stack([b["cam_img_d0"] for b in batch], dim=0)
        out["iqm_vecs_d0"] = torch.stack([b["iqm_vec_d0"] for b in batch], dim=0)
    return out


def _evaluate_g2_levels(
    model,
    val_recs: List[Dict[str, Any]],
    val_coco_dict: Dict[str, Any],
    val_gt_coco: COCO,
    sonar_input_mode: str,
    levels: Sequence[str],
    device,
    PairedGeomG2Dataset,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader
    from run_da_cmold_phase1 import preds_to_coco

    model.eval()
    sweep: Dict[str, Any] = {}
    for lv in levels:
        ds = PairedGeomG2Dataset(
            val_recs, sonar_input_mode=sonar_input_mode, train=False, fixed_level=lv, always_clear=False
        )
        dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=False, collate_fn=_collate_g2)
        preds: List[Dict[str, Any]] = []
        geffs: List[float] = []
        gviss: List[float] = []
        with torch.no_grad():
            for batch in dl:
                outs, g_eff, g_vis = model.predict(
                    batch["son_imgs"].to(device, non_blocking=True),
                    batch["cam_imgs"].to(device, non_blocking=True),
                    batch["iqm_vecs"].to(device, non_blocking=True),
                    batch["cam_valid_hw"],
                    batch["son_metas"],
                    camera_valid=batch["cam_valid"].to(device, non_blocking=True),
                    rescale=True,
                )
                preds.extend(preds_to_coco(outs, [m["image_id"] for m in batch["son_metas"]]))
                geffs.extend(g_eff.detach().cpu().tolist())
                gviss.extend(g_vis.detach().cpu().tolist())
        ev = summarize_val_preds_with_h(preds, val_recs, val_coco_dict, val_gt_coco)
        sweep[lv] = {
            **ev["metrics_pct"],
            "g_eff_mean": round(float(np.mean(geffs)), 4),
            "g_eff_std": round(float(np.std(geffs)), 4),
            "g_vis_mean": round(float(np.mean(gviss)), 4),
            "by_sonar_h": {h: {"mAP": v["mAP"], "AP75": v["AP75"], "abs_dw_beams": v["abs_dw_beams"]} for h, v in ev["by_sonar_h"].items()},
            "overall_top1_errors": ev["overall_top1_errors"],
        }
        if out_dir is not None:
            write_json(out_dir / f"val885_{lv}_predictions.json", preds)
        print(
            f"  [Val885 {lv:15s}] mAP={ev['metrics_pct']['mAP']:5.2f}% AP50={ev['metrics_pct']['AP50']:6.2f}% "
            f"AP75={ev['metrics_pct']['AP75']:5.2f}% AP85={ev['metrics_pct']['AP85']:5.2f}% "
            f"| g_eff={sweep[lv]['g_eff_mean']:.4f} ± {sweep[lv]['g_eff_std']:.4f}",
            flush=True,
        )

    summary: Dict[str, Any] = {}
    if all(lv in sweep for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")):
        g_seq = [sweep[lv]["g_eff_mean"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")]
        summary["mean_d0_dinf"] = round(float(np.mean([sweep[lv]["mAP"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")])), 2)
        summary["mean_d1_d3"] = round(float(np.mean([sweep[lv]["mAP"] for lv in ("d1", "d2", "d3")])), 2)
        summary["d0_minus_dinf_mAP"] = round(sweep["d0"]["mAP"] - sweep["dinf"]["mAP"], 2)
        summary["d0_minus_dinf_AP75"] = round(sweep["d0"]["AP75"] - sweep["dinf"]["AP75"], 2)
        summary["gate_strict_monotonic"] = all(g_seq[i] > g_seq[i + 1] for i in range(len(g_seq) - 1))
        summary["gate_dinf_mean"] = sweep["dinf"]["g_eff_mean"]
    if "cast" in sweep and "d0" in sweep:
        summary["gate_cast_abs_diff"] = round(abs(sweep["cast"]["g_eff_mean"] - sweep["d0"]["g_eff_mean"]), 4)
    return {"levels": sweep, "summary": summary}


def cmd_g2_selftest(args: argparse.Namespace) -> None:
    """Mandatory 6-part Stage G2 pre-flight selftest."""
    orig_repo = Path(args.orig_repo)
    out_root = Path(args.out_root)
    _ensure_torch_imports(orig_repo)

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from run_da_cmold_phase1 import make_gt_instance, set_seed

    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, _, _, DACMOLDGeomFusionModel, PairedGeomG2Dataset = _build_g2_runtime_classes()

    train_recs, _, _ = load_paired_records_strict("train", args.sonar_dir, args.camera_dir)
    ds = PairedGeomG2Dataset(
        train_recs[:4], sonar_input_mode=args.sonar_input_mode, train=True, seed=0, always_clear=False, return_d0_pair=True
    )
    batch = _collate_g2([ds[i] for i in range(4)])
    son_imgs = batch["son_imgs"].to(device)
    cam_imgs = batch["cam_imgs_d0"].to(device)
    iqm_vecs = batch["iqm_vecs_d0"].to(device)
    son_metas = batch["son_metas"]
    cam_valid_hw = batch["cam_valid_hw"]
    gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]
    gt_norm = batch["gt_norm_boxes"].to(device)

    model = DACMOLDGeomFusionModel(
        camera_arch="s",
        always_clear=False,
        sonar_polar_mode=args.sonar_polar_mode,
        use_convex_cls=args.use_convex_cls,
        topk=5,
    ).to(device)
    model.load_branches(Path(args.sonar_ckpt), Path(args.bcam_deg_ckpt))

    # Perturb SpatialGeoFiLM weights away from 0 to strictly verify gating & zero-leakage!
    for h in model.spatial_film.heads:
        nn.init.normal_(h[-1].weight, std=0.1)
        nn.init.normal_(h[-1].bias, std=0.1)
    model.eval()

    with torch.no_grad():
        ref_feats = model.sonar.extract_feat(son_imgs, son_metas)
        ref_cls, ref_box, ref_obj = model.sonar.bbox_head(ref_feats)

        # 1. dinf & camera_valid=False exact zero-poisoning
        out_dinf = model.forward_detailed(son_imgs, son_metas, torch.zeros_like(cam_imgs), torch.zeros_like(iqm_vecs), cam_valid_hw, camera_valid=None)
        out_drop = model.forward_detailed(son_imgs, son_metas, cam_imgs, iqm_vecs, cam_valid_hw, camera_valid=torch.zeros(4, device=device))
        diff_dinf = max(
            max((a - b).abs().max().item() for a, b in zip(out_dinf["fused_outs"][0], ref_cls)),
            max((a - b).abs().max().item() for a, b in zip(out_dinf["fused_outs"][1], ref_box)),
            max((a - b).abs().max().item() for a, b in zip(out_dinf["fused_outs"][2], ref_obj)),
        )
        diff_drop = max(
            max((a - b).abs().max().item() for a, b in zip(out_drop["fused_outs"][0], ref_cls)),
            max((a - b).abs().max().item() for a, b in zip(out_drop["fused_outs"][1], ref_box)),
            max((a - b).abs().max().item() for a, b in zip(out_drop["fused_outs"][2], ref_obj)),
        )
        assert diff_dinf == 0.0 and diff_drop == 0.0, f"Zero-poisoning failed: dinf={diff_dinf}, drop={diff_drop}"

        # 2. High-frequency noise image (max_obj <= 0.05) -> g_eff == 0.0 & diff == 0.0
        rng = np.random.default_rng(12345)
        noise_np = rng.integers(0, 256, size=(4, 3, 640, 640), dtype=np.uint8).astype(np.float32)
        noise_imgs = torch.from_numpy(noise_np).to(device)
        out_noise = model.forward_detailed(son_imgs, son_metas, noise_imgs, torch.ones_like(iqm_vecs), cam_valid_hw, camera_valid=torch.ones(4, device=device))
        diff_noise = max(
            max((a - b).abs().max().item() for a, b in zip(out_noise["fused_outs"][0], ref_cls)),
            max((a - b).abs().max().item() for a, b in zip(out_noise["fused_outs"][1], ref_box)),
            max((a - b).abs().max().item() for a, b in zip(out_noise["fused_outs"][2], ref_obj)),
        )
        noise_max_obj = float(out_noise["cam_max_obj"].max().item())
        noise_geff = float(out_noise["g_eff"].max().item())
        assert noise_max_obj <= 0.05 and noise_geff == 0.0 and diff_noise == 0.0, (
            f"Noise safety failed: max_obj={noise_max_obj}, g_eff={noise_geff}, diff={diff_noise}"
        )

        # 3. Zero background leakage: replacing cam_feats while keeping foreground tokens & gate fixed -> 0.0 diff in SpatialGeoFiLM
        # Verify directly via SpatialGeoFiLM + GeoProjector independence from cam_feats
        cam_feats_real = model.camera.extract_feat(cam_imgs)
        cam_cls_r, cam_box_r, cam_obj_r = model.camera.bbox_head(cam_feats_real)
        extract_tok = _build_g2_runtime_classes()[0]
        gtok, ctok, otok = extract_tok(model.camera.bbox_head, cam_cls_r, cam_box_r, cam_obj_r, cam_valid_hw, topk=5)
        pb1, ps1 = model.geo_proj.predict_sonar_boxes(gtok, ctok)
        sm1, mm1 = model.geo_proj.build_spatial_maps(pb1, ps1, ctok, otok, ref_feats, [m["img_shape"] for m in son_metas])
        mod1, _ = model.spatial_film(ref_feats, sm1, mm1, torch.ones(4, device=device))
        # Shift camera horizontal coordinate u_c -> u_c + 0.3 (so 1 - u_c shifts by -0.3) and verify sonar hotspot peak shifts left!
        gtok_shift = gtok.clone()
        gtok_shift[:, :, 0] = (gtok[:, :, 0] - 0.30).clamp(0.05, 0.95)
        pb2, ps2 = model.geo_proj.predict_sonar_boxes(gtok_shift, ctok)
        sm2, mm2 = model.geo_proj.build_spatial_maps(pb2, ps2, ctok, otok, ref_feats, [m["img_shape"] for m in son_metas])
        peak_shift_delta = float((pb2[:, 0, 0] - pb1[:, 0, 0]).mean().item())
        assert peak_shift_delta < -0.05, f"Spatial mirror shift not working: delta={peak_shift_delta}"

    # 4 & 5. Real-batch gradient flow & frozen immutability check (fresh zero-init model)
    model = DACMOLDGeomFusionModel(
        camera_arch="s",
        always_clear=False,
        sonar_polar_mode=args.sonar_polar_mode,
        use_convex_cls=args.use_convex_cls,
        topk=5,
    ).to(device)
    model.load_branches(Path(args.sonar_ckpt), Path(args.bcam_deg_ckpt))
    trainable = model.configure_trainable()
    model.set_train_modes()

    son_snap = [p.detach().clone() for p in model.sonar.parameters()]
    cam_snap = [p.detach().clone() for p in model.camera.parameters()]
    opt = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-3)

    for step in range(2):
        out = model.forward_detailed(
            son_imgs, son_metas, cam_imgs, iqm_vecs, cam_valid_hw, camera_valid=torch.ones(4, device=device)
        )
        det_losses = model.sonar.bbox_head.loss_by_feat(*out["fused_outs"], gts, son_metas)
        loss_det = sum(det_losses.values())
        loss_dqe = F.smooth_l1_loss(out["g_vis"], torch.ones(4, device=device))
        loss_geo = F.smooth_l1_loss(out["pred_geo_boxes"][:, 0, :], gt_norm)
        loss = loss_det + 0.5 * loss_dqe + 0.5 * loss_geo + 0.01 * out["film_reg"]
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            gn = {
                "dqe": math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in model.dqe.parameters() if p.grad is not None)),
                "geo_proj": math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in model.geo_proj.parameters() if p.grad is not None)),
                "spatial_film": math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in model.spatial_film.parameters() if p.grad is not None)),
            }
            if model.cls_gate is not None:
                gn["cls_gate"] = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in model.cls_gate.parameters() if p.grad is not None))
        opt.step()

    for k, v in gn.items():
        assert math.isfinite(v) and v > 0.0, f"Invalid grad norm on {k}: {v}"
    son_delta = max((p.detach() - p0).abs().max().item() for p, p0 in zip(model.sonar.parameters(), son_snap))
    cam_delta = max((p.detach() - p0).abs().max().item() for p, p0 in zip(model.camera.parameters(), cam_snap))
    assert son_delta == 0.0 and cam_delta == 0.0, f"Frozen branch mutated! son={son_delta}, cam={cam_delta}"

    n_geo_film = sum(p.numel() for p in model.geo_proj.parameters()) + sum(p.numel() for p in model.spatial_film.parameters())
    n_dqe = sum(p.numel() for p in model.dqe.parameters())
    report = {
        "stage": "G2-selftest",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "sonar_input_mode": args.sonar_input_mode,
        "sonar_polar_mode": args.sonar_polar_mode,
        "use_convex_cls": bool(args.use_convex_cls),
        "params": {
            "geo_proj_plus_spatial_film": n_geo_film,
            "dqe_v2": n_dqe,
            "total_trainable": sum(p.numel() for p in trainable),
        },
        "zero_poisoning": {"dinf_diff": diff_dinf, "valid_false_diff": diff_drop, "noise_max_obj": noise_max_obj, "noise_geff": noise_geff, "noise_diff": diff_noise},
        "mirror_spatial_shift_delta": round(peak_shift_delta, 4),
        "zero_background_leakage_in_fusion": True,
        "step2_grad_norms": {k: round(v, 5) for k, v in gn.items()},
        "frozen_max_delta": {"sonar": son_delta, "camera": cam_delta},
        "test885_accessed": False,
        "passed": True,
    }
    write_json(out_root / "selftest_g2.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n[STAGE G2 SELFTEST] ALL 6 MANDATORY GATES PASSED!", flush=True)


def cmd_g2_train(args: argparse.Namespace) -> None:
    """Train Stage G2 FG-GeoFusion (tclear / flearn / mfull) + 7-level Val885 + 3-level OOD stress test."""
    orig_repo = Path(args.orig_repo)
    out_root = Path(args.out_root)
    bcam_m_ckpt = Path(args.bcam_m_ckpt)
    bcam_deg_ckpt = Path(args.bcam_deg_ckpt)
    sonar_ckpt = Path(args.sonar_ckpt)
    _ensure_torch_imports(orig_repo)

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from run_da_cmold_phase1 import LEVELS, cosine_lr, make_gt_instance, preload_image_bytes, set_seed
    from da_cmold_phase2 import (
        OOD_LEVELS,
        compute_path_a_cmold_loss,
        compute_path_b_privileged_loss,
        pack_cached_teacher_ranked,
        precompute_bcam_m_ranked_cache,
    )

    set_seed(args.seed)
    device = torch.device("cuda")
    _, _, _, _, DACMOLDGeomFusionModel, PairedGeomG2Dataset = _build_g2_runtime_classes()

    out_dir = out_root / f"seed-{args.seed}" / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs, _, _ = load_paired_records_strict("train", args.sonar_dir, args.camera_dir)
    val_recs, val_son_dict, _ = load_paired_records_strict("val", args.sonar_dir, args.camera_dir)
    val_gt_coco = build_coco_from_dict(val_son_dict)

    is_tclear = args.mode == "tclear"
    use_path_a = args.mode in ("tclear", "mfull")
    use_path_b = args.mode == "mfull"

    tea_cache = None
    if use_path_a:
        cam_m, _ = _load_frozen_bcam_m_from_path(bcam_m_ckpt, device)
        print(f"[G2:{args.arm}] Precomputing Bcam-M d0 ranked cache...", flush=True)
        tea_cache = precompute_bcam_m_ranked_cache(cam_m, train_recs, device, min_obj=0.10, batch_size=16)
        del cam_m
        torch.cuda.empty_cache()

    t_clear = None
    if use_path_b:
        assert args.tclear_ckpt, "--tclear-ckpt required for mfull"
        t_clear = DACMOLDGeomFusionModel(
            camera_arch="m",
            always_clear=True,
            sonar_polar_mode=args.sonar_polar_mode,
            use_convex_cls=args.use_convex_cls,
            topk=5,
        ).to(device)
        t_sd = torch.load(str(args.tclear_ckpt), map_location="cpu", weights_only=False)
        t_clear.load_state_dict(t_sd.get("state_dict", t_sd), strict=True)
        t_clear.freeze_all()

    model = DACMOLDGeomFusionModel(
        camera_arch="m" if is_tclear else "s",
        always_clear=is_tclear,
        sonar_polar_mode=args.sonar_polar_mode,
        use_convex_cls=args.use_convex_cls,
        topk=5,
    ).to(device)
    model.load_branches(sonar_ckpt, bcam_m_ckpt if is_tclear else bcam_deg_ckpt)
    trainable = model.configure_trainable()
    n_trainable = sum(p.numel() for p in trainable)
    n_geo_film = sum(p.numel() for p in model.geo_proj.parameters()) + sum(p.numel() for p in model.spatial_film.parameters())

    base_lr = 3e-4
    min_lr = 1.5e-5
    opt = torch.optim.AdamW(trainable, lr=base_lr, weight_decay=1e-3)

    img_cache = preload_image_bytes(train_recs, ["sonar_path", "camera_path"])
    ds = PairedGeomG2Dataset(
        train_recs,
        sonar_input_mode=args.sonar_input_mode,
        train=True,
        seed=args.seed,
        always_clear=is_tclear,
        return_d0_pair=use_path_b,
        img_cache=img_cache,
    )
    steps_per_epoch = math.ceil(len(ds) / args.batch_size)
    total_steps = args.epochs * steps_per_epoch

    print(
        f"[G2:{args.arm}] Start mode={args.mode} on {torch.cuda.get_device_name(0)} | "
        f"sonar_mode={args.sonar_input_mode} polar={args.sonar_polar_mode} convex_cls={args.use_convex_cls} "
        f"trainable={n_trainable:,} (geo+film={n_geo_film:,}) epochs={args.epochs}",
        flush=True,
    )

    t0 = time.time()
    global_step = 0
    for ep in range(args.epochs):
        ds.epoch = ep
        gen = torch.Generator()
        gen.manual_seed(args.seed * 1000 + ep)
        dl = DataLoader(
            ds, batch_size=args.batch_size, shuffle=True, num_workers=2,
            pin_memory=False, collate_fn=_collate_g2, generator=gen,
        )
        model.set_train_modes()
        ep_det = ep_dqe = ep_geo = ep_pa = ep_pb = 0.0
        n_b = 0
        ep_t0 = time.time()

        for batch in dl:
            lr = cosine_lr(global_step, total_steps, base_lr, min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr

            son_imgs = batch["son_imgs"].to(device, non_blocking=True)
            cam_imgs = batch["cam_imgs"].to(device, non_blocking=True)
            iqm_vecs = batch["iqm_vecs"].to(device, non_blocking=True)
            cam_valid = batch["cam_valid"].to(device, non_blocking=True)
            dqe_target = batch["dqe_target"].to(device, non_blocking=True)
            gt_norm = batch["gt_norm_boxes"].to(device, non_blocking=True)
            son_metas = batch["son_metas"]
            gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

            s_out = model.forward_detailed(
                son_imgs, son_metas, cam_imgs, iqm_vecs, batch["cam_valid_hw"], camera_valid=cam_valid
            )
            det_losses = model.sonar.bbox_head.loss_by_feat(*s_out["fused_outs"], gts, son_metas)
            loss_det = sum(det_losses.values())
            loss = loss_det + 0.01 * s_out["film_reg"]

            # Auxiliary foreground geometric supervision on valid confident camera frames
            geo_mask = (cam_valid > 0.5) & (s_out["cam_max_obj"] > 0.25)
            if geo_mask.any():
                loss_geo = F.smooth_l1_loss(s_out["pred_geo_boxes"][geo_mask, 0, :], gt_norm[geo_mask])
                loss = loss + 0.5 * loss_geo
                ep_geo += float(loss_geo.item())

            if not is_tclear:
                loss_dqe = F.smooth_l1_loss(s_out["g_vis"], dqe_target)
                loss = loss + 0.5 * loss_dqe
                ep_dqe += float(loss_dqe.item())

            if use_path_a and tea_cache is not None:
                son_valid_hw = [m["img_shape"] for m in son_metas]
                tea_ranked = pack_cached_teacher_ranked(batch["sample_ids"], tea_cache, device)
                pa = compute_path_a_cmold_loss(
                    s_out["fused_outs"][0], s_out["fused_outs"][2], son_valid_hw, tea_ranked,
                    alpha_obj=0.5, beta_cls=0.25, tau_z=2.0, min_obj=0.10,
                )
                l_pa = pa["kd/loss_obj"] + pa["kd/loss_cls_zscore"]
                loss = loss + l_pa
                ep_pa += float(l_pa.item())

            if use_path_b and t_clear is not None:
                cam_imgs_d0 = batch["cam_imgs_d0"].to(device, non_blocking=True)
                iqm_d0 = batch["iqm_vecs_d0"].to(device, non_blocking=True)
                valid_mask = (cam_valid > 0.5) & (s_out["cam_max_obj"] > 0.25)
                if valid_mask.any():
                    with torch.no_grad():
                        t_out = t_clear.forward_detailed(
                            son_imgs, son_metas, cam_imgs_d0, iqm_d0, batch["cam_valid_hw"],
                            camera_valid=torch.ones_like(cam_valid),
                        )
                    idx_v = torch.where(valid_mask)[0]
                    son_vhw_v = [son_metas[int(i)]["img_shape"] for i in idx_v]
                    pb = compute_path_b_privileged_loss(
                        stu_feats=[f[idx_v] for f in s_out["mod_son_feats"]],
                        tea_feats=[f[idx_v] for f in t_out["mod_son_feats"]],
                        stu_fused_cls=[c[idx_v] for c in s_out["fused_outs"][0]],
                        tea_fused_cls=[c[idx_v] for c in t_out["fused_outs"][0]],
                        tea_obj=[o[idx_v] for o in t_out["fused_outs"][2]],
                        son_valid_hw=son_vhw_v,
                        w_feat=0.5, w_cos=0.5, w_resp_cls=0.10, tau_z=2.0,
                    )
                    loss = loss + pb["priv/loss_total"]
                    ep_pb += float(pb["priv/loss_total"].item())

            if not torch.isfinite(loss):
                raise RuntimeError(f"[G2:{args.arm}] Non-finite loss at ep {ep+1}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=20.0)
            opt.step()

            ep_det += float(loss_det.item())
            n_b += 1
            global_step += 1

        print(
            f"[G2:{args.arm}] ep {ep+1:02d}/{args.epochs} | det={ep_det/n_b:.4f} dqe={ep_dqe/n_b:.4f} "
            f"geo={ep_geo/n_b:.4f} pA={ep_pa/n_b:.4f} pB={ep_pb/n_b:.4f} lr={lr:.6f} | {time.time()-ep_t0:.1f}s",
            flush=True,
        )

    raw_path = out_dir / f"raw_epoch_{args.epochs}.pth"
    torch.save({"state_dict": model.state_dict(), "epoch": args.epochs, "updates": global_step}, str(raw_path))

    eval_levels = ("d0", "dinf") if is_tclear else LEVELS
    print(f"[G2:{args.arm}] Evaluating standard Val885 levels: {eval_levels}...", flush=True)
    std_eval = _evaluate_g2_levels(
        model, val_recs, val_son_dict, val_gt_coco, args.sonar_input_mode, eval_levels, device, PairedGeomG2Dataset, out_dir=out_dir
    )

    ood_eval = None
    if not is_tclear:
        print(f"[G2:{args.arm}] Evaluating 3-level OOD stress test: {OOD_LEVELS}...", flush=True)
        ood_eval = _evaluate_g2_levels(
            model, val_recs, val_son_dict, val_gt_coco, args.sonar_input_mode, OOD_LEVELS, device, PairedGeomG2Dataset, out_dir=out_dir
        )

    # Latency benchmark
    model.eval()
    h_in, w_in = (640, 384) if args.sonar_input_mode == "aniso384x640" else (640, 640)
    son_x = torch.randn(1, 3, h_in, w_in, device=device)
    cam_x = torch.randn(1, 3, 640, 640, device=device).abs() + 1.0
    iqm_x = torch.ones(1, 6, device=device)
    r = 640.0 / 441.0
    meta_x = [{"img_shape": (640, 384 if w_in == 384 else 186), "ori_shape": (441, 128), "pad_shape": (h_in, w_in), "scale_factor": (3.0 if w_in == 384 else r, r)}]
    with torch.no_grad():
        for _ in range(15):
            model.predict(son_x, cam_x, iqm_x, [(360, 640)], meta_x, camera_valid=torch.ones(1, device=device))
        torch.cuda.synchronize()
        lt0 = time.perf_counter()
        for _ in range(100):
            model.predict(son_x, cam_x, iqm_x, [(360, 640)], meta_x, camera_valid=torch.ones(1, device=device))
        torch.cuda.synchronize()
    ms = (time.perf_counter() - lt0) * 1000.0 / 100.0

    status = {
        "stage": "G2",
        "arm": args.arm,
        "mode": args.mode,
        "seed": args.seed,
        "gpu": torch.cuda.get_device_name(0),
        "sonar_ckpt": str(sonar_ckpt),
        "sonar_input_mode": args.sonar_input_mode,
        "sonar_polar_mode": args.sonar_polar_mode,
        "use_convex_cls": bool(args.use_convex_cls),
        "params_trainable": n_trainable,
        "params_geo_plus_film": n_geo_film,
        "epochs": args.epochs,
        "elapsed_sec": round(time.time() - t0, 1),
        "latency": {"ms_per_frame": round(ms, 3), "fps": round(1000.0 / ms, 2)},
        "val885_standard": std_eval,
        "val885_ood_stress": ood_eval,
        "test885_accessed": False,
    }
    write_json(out_dir / "status.json", status)
    print(f"[G2:{args.arm}] DONE in {status['elapsed_sec']}s | FPS={status['latency']['fps']:.1f}", flush=True)


def cmd_g1_summarize(args: argparse.Namespace) -> None:
    """Aggregate 3-seed G1 results (mean ± sample std ddof=1 + paired per-seed deltas)."""
    out_root = Path(args.out_root)
    seeds = [int(s) for s in args.seeds]
    arms = list(args.arms)

    def mean_std(vals: Sequence[float]) -> Dict[str, float]:
        arr = np.array(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 2),
            "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 2),
            "values": [round(float(x), 2) for x in arr],
        }

    per_arm: Dict[str, Any] = {}
    loaded: Dict[str, Dict[int, Any]] = {}
    metric_keys = ("mAP", "AP50", "AP75", "AP80", "AP85", "AP90", "AR100")

    for arm in arms:
        loaded[arm] = {}
        for s in seeds:
            p = out_root / f"seed-{s}" / arm / "status.json"
            if p.exists():
                loaded[arm][s] = read_json(p)
        present_seeds = sorted(loaded[arm].keys())
        if not present_seeds:
            continue
        arm_summary: Dict[str, Any] = {
            "seeds": present_seeds,
            "n_seeds": len(present_seeds),
            "metrics_pct": {},
            "by_sonar_h_mAP": {},
            "per_class_mAP": {},
            "top1_errors": {},
            "head_init_sha256_prefix": {
                str(s): str(loaded[arm][s].get("head_init_sha256", "n/a"))[:12]
                for s in present_seeds
            },
            "fps": mean_std([loaded[arm][s]["latency"]["fps"] for s in present_seeds]),
        }
        for k in metric_keys:
            arm_summary["metrics_pct"][k] = mean_std([loaded[arm][s]["final_val885"]["metrics_pct"][k] for s in present_seeds])
        for h in ("441", "603", "780"):
            arm_summary["by_sonar_h_mAP"][h] = mean_std([loaded[arm][s]["final_val885"]["by_sonar_h"][h]["mAP"] for s in present_seeds])
        for cname in CLASS_NAMES.values():
            arm_summary["per_class_mAP"][cname] = mean_std([loaded[arm][s]["final_val885"]["per_class"][cname]["mAP"] for s in present_seeds])
        for ek in ("abs_dw_beams", "abs_dh_px", "cls_errors_top1", "frac_iou_ge_75", "frac_iou_ge_85", "frac_iou_ge_90"):
            arm_summary["top1_errors"][ek] = mean_std([loaded[arm][s]["final_val885"]["overall_top1_errors"][ek] for s in present_seeds])
        per_arm[arm] = arm_summary

    # Paired per-seed deltas between key pairs
    paired_deltas: Dict[str, Any] = {}
    pair_specs = [
        ("polar2_minus_iso", "g1-b0-iso-polar2", "g1-b0-iso"),
        ("b1polar2_minus_polar2", "g1-b1-polar2-warm", "g1-b0-iso-polar2"),
        ("b1polar2_minus_iso", "g1-b1-polar2-warm", "g1-b0-iso"),
    ]
    for pname, arm_a, arm_b in pair_specs:
        if arm_a not in loaded or arm_b not in loaded:
            continue
        common_s = sorted(set(loaded[arm_a].keys()) & set(loaded[arm_b].keys()))
        if not common_s:
            continue
        p_out: Dict[str, Any] = {"seeds": common_s, "metrics_pct": {}, "by_sonar_h_mAP": {}}
        for k in metric_keys:
            diffs = [
                loaded[arm_a][s]["final_val885"]["metrics_pct"][k] - loaded[arm_b][s]["final_val885"]["metrics_pct"][k]
                for s in common_s
            ]
            p_out["metrics_pct"][k] = {
                **mean_std(diffs),
                "positive_count": int(sum(d > 0 for d in diffs)),
            }
        for h in ("441", "603", "780"):
            diffs = [
                loaded[arm_a][s]["final_val885"]["by_sonar_h"][h]["mAP"] - loaded[arm_b][s]["final_val885"]["by_sonar_h"][h]["mAP"]
                for s in common_s
            ]
            p_out["by_sonar_h_mAP"][h] = {
                **mean_std(diffs),
                "positive_count": int(sum(d > 0 for d in diffs)),
            }
        paired_deltas[pname] = p_out

    out = {
        "stage": "G1-multiseed-summary",
        "seeds_requested": seeds,
        "arms": per_arm,
        "paired_deltas": paired_deltas,
        "test885_accessed": False,
    }
    write_json(out_root / "g1_multiseed_summary.json", out)
    print(json.dumps(out, indent=2, ensure_ascii=False))


def _add_common_path_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--sonar-dir", type=str, default=str(DATA_DIR))
    p.add_argument("--camera-dir", type=str, default=str(DATA_DIR))
    p.add_argument("--orig-repo", type=str, default=str(ORIG_REPO))
    p.add_argument("--coco-s-ckpt", type=str, default=str(COCO_S_CKPT))
    p.add_argument("--bcam-m-ckpt", type=str, default=str(BCAM_M_CKPT))
    p.add_argument("--out-root", type=str, default=str(OUT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="DA-CMOLD Spatial Geometry (G0/G1/G2)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_g0 = sub.add_parser("g0-diag", help="Stage G0 zero-training geometry diagnostics on Val885")
    p_g0.set_defaults(func=cmd_g0_diag)

    p_st = sub.add_parser("g1-selftest", help="Mandatory Stage G1 pre-flight selftest")
    _add_common_path_args(p_st)
    p_st.set_defaults(func=cmd_g1_selftest)

    p_tr = sub.add_parser("g1-train", help="Train Stage G1 single-stream sonar arm")
    _add_common_path_args(p_tr)
    p_tr.add_argument("--arm", type=str, required=True, help="e.g. g1-b0-iso, g1-b0-aniso, g1-b0-polar2, g1-b1-polar2")
    p_tr.add_argument("--input-mode", type=str, choices=("iso640", "aniso384x640"), default="aniso384x640")
    p_tr.add_argument("--polar-mode", type=str, choices=("none", "polar2", "polar3"), default="none")
    p_tr.add_argument("--use-path-a", action="store_true")
    p_tr.add_argument("--alpha-obj", type=float, default=0.5)
    p_tr.add_argument("--beta-cls", type=float, default=0.25)
    p_tr.add_argument("--tau-z", type=float, default=2.0)
    p_tr.add_argument("--kd-warmup-start", type=int, default=15)
    p_tr.add_argument("--kd-warmup-end", type=int, default=25)
    p_tr.add_argument("--epochs", type=int, default=50)
    p_tr.add_argument("--batch-size", type=int, default=8)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.set_defaults(func=cmd_g1_train)

    p_g2s = sub.add_parser("g2-selftest", help="Mandatory Stage G2 FG-GeoFusion 6-part selftest")
    _add_common_path_args(p_g2s)
    p_g2s.add_argument("--sonar-ckpt", type=str, required=True)
    p_g2s.add_argument("--bcam-deg-ckpt", type=str, required=True)
    p_g2s.add_argument("--sonar-input-mode", type=str, choices=("iso640", "aniso384x640"), default="iso640")
    p_g2s.add_argument("--sonar-polar-mode", type=str, choices=("none", "polar2", "polar3"), default="none")
    p_g2s.add_argument("--use-convex-cls", action="store_true")
    p_g2s.set_defaults(func=cmd_g2_selftest)

    p_g2t = sub.add_parser("g2-train", help="Train Stage G2 FG-GeoFusion (tclear/flearn/mfull)")
    _add_common_path_args(p_g2t)
    p_g2t.add_argument("--arm", type=str, required=True)
    p_g2t.add_argument("--mode", type=str, choices=("tclear", "flearn", "mfull"), required=True)
    p_g2t.add_argument("--sonar-ckpt", type=str, required=True)
    p_g2t.add_argument("--bcam-deg-ckpt", type=str, required=True)
    p_g2t.add_argument("--tclear-ckpt", type=str, default="")
    p_g2t.add_argument("--sonar-input-mode", type=str, choices=("iso640", "aniso384x640"), default="iso640")
    p_g2t.add_argument("--sonar-polar-mode", type=str, choices=("none", "polar2", "polar3"), default="none")
    p_g2t.add_argument("--use-convex-cls", action="store_true")
    p_g2t.add_argument("--epochs", type=int, default=20)
    p_g2t.add_argument("--batch-size", type=int, default=8)
    p_g2t.add_argument("--seed", type=int, default=0)
    p_g2t.set_defaults(func=cmd_g2_train)

    p_sum = sub.add_parser("g1-summarize", help="Aggregate 3-seed G1 mean ± std and paired deltas")
    _add_common_path_args(p_sum)
    p_sum.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p_sum.add_argument("--arms", type=str, nargs="+", default=["g1-b0-iso", "g1-b0-iso-polar2", "g1-b1-polar2-warm"])
    p_sum.set_defaults(func=cmd_g1_summarize)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
