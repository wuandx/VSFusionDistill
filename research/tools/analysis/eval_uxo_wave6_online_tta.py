"""Wave 6 (Pre-registered): DA-BLOG Degradation-Gated Online Test-Time Self-Distillation (Online TTA-KD).

Strictly adheres to experiment/plans/2026_12_18/step2_wave6_dablog_online_tta_kd.md & AGENTS.md:
  - Original research repo (/mnt/d/agent_workspace/水下/声呐目标检测) is strictly read-only.
  - Evaluates ONLY on Val1531 (19 recordings) using finalized frozen weights; NEVER reads Test1449.
  - Sorts each recording strictly ascending by sample_id frame number, splitting into:
      * First 40% adaptation segment (no GT accessed, frame-by-frame online TTA-KD);
      * Last 60% black-water evaluation segment (camera forced to dinf, v_cam=0, no updates).
  - Enforces 4 hard runtime assertions:
      1. Adaptation payloads contain zero GT fields.
      2. Frozen backbone, neck, cls_convs, reg_convs, conv_reg, conv_obj, camera, DQE,
         BayesianLogOddsGate, and snapshot teacher have exact 0.0 max weight delta.
      3. Logs updated/skipped frame counts and g_eff statistics per recording and globally.
      4. Reports pooled COCOeval AP50 & mAP@[.5:.95] across all / seen / unseen / gray_fog / floor_ellipse.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("UXO_DETERMINISTIC", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pycocotools.coco import COCO

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
ORIG_REPO = Path("/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill")
SOURCE_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
SPLIT_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"
FUSION_ROOT = ROOT / "runs/uxo-sonar-regime-fusion-lite"
DEFAULT_OUT_DIR = FUSION_ROOT / "wave6-online-tta"

sys.path.insert(0, str(ORIG_REPO))
sys.path.insert(0, str(ROOT / "tools/baselines"))

import da_cmold_phase27 as lite  # noqa: E402
import run_uxo_sonar_regime_shift as regime  # noqa: E402
from da_cmold_models import compute_physical_iqm_vec  # noqa: E402
from da_cmold_phase2 import degrade_any_bgr, standardize_logits  # noqa: E402
from run_da_cmold_phase1 import (  # noqa: E402
    coco_eval,
    enable_determinism,
    letterbox_bgr,
    preds_to_coco,
    preload_image_bytes,
    read_bgr_cached,
    read_json,
    set_seed,
    write_json,
)

FORBIDDEN_GT_KEYS = frozenset({
    "xyxy",
    "xyxys",
    "label",
    "labels",
    "sonar_bbox_xywh",
    "camera_bbox_xywh",
    "category_id",
    "gt",
    "gt_instances",
    "annotations",
    "sonar_gt",
})
ALLOWED_SON_KEYS = frozenset({
    "image_id",
    "sample_id",
    "recording",
    "son_u8",
    "son_meta",
})
ALLOWED_CAM_KEYS = frozenset({
    "image_id",
    "sample_id",
    "recording",
    "cam_u8",
    "iqm",
    "cam_valid_hw",
    "cam_valid",
})
BETA_CALIBRATED = (1.0, 12.0, 8.0)
CONT_PERM_SEEDS = (101, 202, 303)
SUBGROUP_NAMES = ("all", "seen", "unseen", "gray_fog", "floor_ellipse")
KEEP_TRAIN_REGIMES = frozenset({"clean_arc", "bright_large", "clean_bright"})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_frame_number(sample_id: str) -> int:
    return int(sample_id.rsplit("_", 1)[1])


def assert_no_gt_in_adapt_payload(payload: Dict[str, Any], allowed: Optional[frozenset[str]] = None) -> None:
    keys = set(payload.keys())
    bad = keys & FORBIDDEN_GT_KEYS
    assert not bad, f"GT leak detected in adaptation payload: {sorted(bad)}"
    allow = allowed if allowed is not None else (ALLOWED_SON_KEYS | ALLOWED_CAM_KEYS)
    unexpected = keys - allow
    assert not unexpected, f"Unexpected keys in adaptation payload: {sorted(unexpected)}"


def load_val1531_splits() -> Dict[str, Any]:
    """Load Val1531 recordings, verify zero overlap with train, and split 40% adapt / 60% eval.

    Never reads test.txt, test rows of recordings.csv, or any source test COCO.
    """
    regime.SOURCE_DIR = SOURCE_DIR
    regime.SPLIT_DIR = SPLIT_DIR

    val_recs = regime.load_split_records("val")
    assert len(val_recs) == 1531, f"Expected 1531 val frames, got {len(val_recs)}"

    # Read sonar_regime ONLY for val recordings (never touch test rows)
    rec_regime: Dict[str, str] = {}
    with (SPLIT_DIR / "recordings.csv").open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row["role"] == "val" and int(row["selected_pairs"]) > 0:
                rec_regime[row["recording"]] = row["sonar_regime"]

    by_rec: Dict[str, List[Dict[str, Any]]] = {}
    for r in val_recs:
        by_rec.setdefault(r["recording"], []).append(r)

    assert len(by_rec) == 19, f"Expected 19 val recordings, got {len(by_rec)}"
    assert set(by_rec.keys()) == set(rec_regime.keys()), "Mismatch between val.txt and recordings.csv"

    rec_splits: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
    adapt_recs: List[Dict[str, Any]] = []
    eval_recs: List[Dict[str, Any]] = []
    recording_meta: Dict[str, Dict[str, Any]] = {}

    for rec in sorted(by_rec.keys()):
        rs = sorted(by_rec[rec], key=lambda x: parse_frame_number(x["sample_id"]))
        fnums = [parse_frame_number(x["sample_id"]) for x in rs]
        assert len(set(fnums)) == len(fnums), f"Duplicate frame numbers in {rec}"
        assert fnums == sorted(fnums) and all(fnums[i] < fnums[i + 1] for i in range(len(fnums) - 1))

        n_adapt = int(len(rs) * 0.4)
        assert 0 < n_adapt < len(rs), f"Invalid 40/60 split for {rec}: {n_adapt}/{len(rs)}"
        ad_r, ev_r = rs[:n_adapt], rs[n_adapt:]
        assert parse_frame_number(ad_r[-1]["sample_id"]) < parse_frame_number(ev_r[0]["sample_id"])

        reg = rec_regime[rec]
        is_seen = reg in KEEP_TRAIN_REGIMES
        rec_splits[rec] = (ad_r, ev_r)
        adapt_recs.extend(ad_r)
        eval_recs.extend(ev_r)
        recording_meta[rec] = {
            "recording": rec,
            "sonar_regime": reg,
            "seen": is_seen,
            "total_frames": len(rs),
            "adapt_frames": len(ad_r),
            "eval_frames": len(ev_r),
            "frame_range": [fnums[0], fnums[-1]],
            "adapt_range": [fnums[0], parse_frame_number(ad_r[-1]["sample_id"])],
            "eval_range": [parse_frame_number(ev_r[0]["sample_id"]), fnums[-1]],
        }

    # Build subgroup image_id sets & pooled GT COCO evaluators STRICTLY on the 60% eval segment
    subset_recs: Dict[str, List[Dict[str, Any]]] = {
        "all": eval_recs,
        "seen": [r for r in eval_recs if recording_meta[r["recording"]]["seen"]],
        "unseen": [r for r in eval_recs if not recording_meta[r["recording"]]["seen"]],
        "gray_fog": [r for r in eval_recs if recording_meta[r["recording"]]["sonar_regime"] == "gray_fog"],
        "floor_ellipse": [r for r in eval_recs if recording_meta[r["recording"]]["sonar_regime"] == "floor_ellipse"],
    }
    subset_iids = {k: frozenset(int(r["image_id"]) for r in rs) for k, rs in subset_recs.items()}
    subset_cocos = {k: regime.build_gt_coco(rs, "sonar") for k, rs in subset_recs.items()}

    assert len(subset_iids["seen"]) + len(subset_iids["unseen"]) == len(subset_iids["all"])

    # Continual recording orders: forward sorted + 3 deterministic random permutations
    base_order = sorted(rec_splits.keys())
    orders: Dict[str, List[str]] = {"forward": list(base_order)}
    for idx, ps in enumerate(CONT_PERM_SEEDS, start=1):
        perm = list(base_order)
        random.Random(ps).shuffle(perm)
        assert perm not in orders.values(), f"Duplicate permutation generated for seed {ps}"
        orders[f"perm{idx}_seed{ps}"] = perm

    return {
        "val_recs": val_recs,
        "rec_splits": rec_splits,
        "adapt_recs": adapt_recs,
        "eval_recs": eval_recs,
        "recording_meta": recording_meta,
        "subset_iids": subset_iids,
        "subset_cocos": subset_cocos,
        "continual_orders": orders,
    }


def build_sonar_inputs(
    recs: Sequence[Dict[str, Any]],
    img_cache: Dict[str, bytes],
    for_adapt: bool,
) -> Dict[str, Dict[str, Any]]:
    """Build compact uint8 sonar tensors + metadata ONCE with ZERO GT fields."""
    out: Dict[str, Dict[str, Any]] = {}
    for r in recs:
        sid = r["sample_id"]
        son_bgr = read_bgr_cached(r["sonar_path"], img_cache)
        soh, sow = son_bgr.shape[:2]
        son_pad, sr, snh, snw = letterbox_bgr(son_bgr, 640)
        payload = {
            "image_id": int(r["image_id"]),
            "sample_id": sid,
            "recording": r["recording"],
            "son_u8": torch.from_numpy(son_pad).permute(2, 0, 1).contiguous(),
            "son_meta": {
                "img_shape": (snh, snw),
                "ori_shape": (soh, sow),
                "pad_shape": (640, 640),
                "scale_factor": (sr, sr),
                "image_id": int(r["image_id"]),
                "sample_id": sid,
            },
        }
        if for_adapt:
            assert_no_gt_in_adapt_payload(payload, ALLOWED_SON_KEYS)
        out[sid] = payload
    return out


def build_camera_inputs(
    recs: Sequence[Dict[str, Any]],
    cam_level: str,
    img_cache: Dict[str, bytes],
    for_adapt: bool,
) -> Dict[str, Dict[str, Any]]:
    """Build compact uint8 degraded camera tensors + IQM with ZERO GT fields."""
    out: Dict[str, Dict[str, Any]] = {}
    for r in recs:
        sid = r["sample_id"]
        if cam_level == "dinf":
            cam_pad = np.zeros((640, 640, 3), dtype=np.uint8)
            iqm = np.zeros(6, dtype=np.float32)
            cnh, cnw = 360, 640
            cval = 0.0
        else:
            cam_d0 = read_bgr_cached(r["camera_path"], img_cache)
            cam_deg = degrade_any_bgr(cam_d0, sample_id=sid, level=cam_level, seed=0)
            iqm = compute_physical_iqm_vec(cam_deg)
            cam_pad, _, cnh, cnw = letterbox_bgr(cam_deg, 640)
            cval = 1.0

        payload = {
            "image_id": int(r["image_id"]),
            "sample_id": sid,
            "recording": r["recording"],
            "cam_u8": torch.from_numpy(cam_pad).permute(2, 0, 1).contiguous(),
            "iqm": torch.from_numpy(iqm),
            "cam_valid_hw": (cnh, cnw),
            "cam_valid": float(cval),
        }
        if for_adapt:
            assert_no_gt_in_adapt_payload(payload, ALLOWED_CAM_KEYS)
        out[sid] = payload
    return out


class SnapshotVerifier:
    """Runtime assertion #2: tracks and verifies strict 0.0 diff on all frozen components."""

    def __init__(self, student: lite.DACMOLDLiteModel, teacher: lite.DACMOLDLiteModel):
        self.student = student
        self.teacher = teacher
        self.refs: Dict[str, List[Tuple[str, torch.Tensor]]] = {
            "sonar_backbone": self._clone_params(student.sonar.backbone),
            "sonar_neck": self._clone_params(student.sonar.neck),
            "sonar_cls_convs": self._clone_params(student.sonar.bbox_head.multi_level_cls_convs),
            "sonar_reg_convs": self._clone_params(student.sonar.bbox_head.multi_level_reg_convs),
            "sonar_conv_reg": self._clone_params(student.sonar.bbox_head.multi_level_conv_reg),
            "sonar_conv_obj": self._clone_params(student.sonar.bbox_head.multi_level_conv_obj),
            "camera_branch": self._clone_params(student.camera),
            "dqe_v2": self._clone_params(student.dqe),
            "cls_gate": self._clone_params(student.cls_gate),
            "teacher_snapshot": self._clone_params(teacher),
        }
        self.live_mods: Dict[str, nn.Module] = {
            "sonar_backbone": student.sonar.backbone,
            "sonar_neck": student.sonar.neck,
            "sonar_cls_convs": student.sonar.bbox_head.multi_level_cls_convs,
            "sonar_reg_convs": student.sonar.bbox_head.multi_level_reg_convs,
            "sonar_conv_reg": student.sonar.bbox_head.multi_level_conv_reg,
            "sonar_conv_obj": student.sonar.bbox_head.multi_level_conv_obj,
            "camera_branch": student.camera,
            "dqe_v2": student.dqe,
            "cls_gate": student.cls_gate,
            "teacher_snapshot": teacher,
        }
        self.theta_cls_0 = [
            p.detach().clone() for p in student.sonar.bbox_head.multi_level_conv_cls.parameters()
        ]

    @staticmethod
    def _clone_params(mod: nn.Module) -> List[Tuple[str, torch.Tensor]]:
        return [(n, p.detach().clone()) for n, p in mod.named_parameters()]

    def verify_all_zero(self) -> Dict[str, float]:
        diffs: Dict[str, float] = {}
        for group_name, mod in self.live_mods.items():
            max_d = 0.0
            for (n_cur, p_cur), (n_ref, p_ref) in zip(mod.named_parameters(), self.refs[group_name]):
                assert n_cur == n_ref
                assert not p_cur.requires_grad, f"Frozen param unexpectedly trainable: {group_name}.{n_cur}"
                d = float((p_cur.detach() - p_ref).abs().max().item())
                if d > max_d:
                    max_d = d
            assert max_d == 0.0, f"Frozen weight drift detected in {group_name}: max_diff={max_d}"
            diffs[group_name] = max_d
        return diffs

    def cls_drift_stats(self) -> Dict[str, float]:
        sq_sum = 0.0
        max_d = 0.0
        for p, p0 in zip(self.student.sonar.bbox_head.multi_level_conv_cls.parameters(), self.theta_cls_0):
            diff = (p.detach() - p0).abs()
            sq_sum += float(diff.square().sum().item())
            max_d = max(max_d, float(diff.max().item()))
        return {"l2_drift": math.sqrt(sq_sum), "max_abs_drift": max_d}


def resolve_ckpt_path(base_type: str, seed: int) -> Tuple[Path, Path, str]:
    if base_type == "sonaraug":
        d = FUSION_ROOT / "wave2-sonaraug-lite" / f"b0-sonaraug-seed{seed}"
    elif base_type == "b0":
        d = FUSION_ROOT / "8seed-b8" / f"b0-sonar-seed{seed}"
    else:
        raise ValueError(f"Unknown base_type {base_type!r}")
    ckpt = d / "raw_epoch_20.pth"
    status_path = d / "status.json"
    assert ckpt.is_file() and status_path.is_file(), f"Missing artifacts in {d}"
    st = read_json(status_path)
    assert st.get("test_content_read") is False
    actual_sha = sha256_file(ckpt)
    assert actual_sha == st["raw_sha256"], f"SHA mismatch on {ckpt}: {actual_sha} != {st['raw_sha256']}"
    return ckpt, status_path, actual_sha


def load_student_and_teacher(
    ckpt_path: Path,
    device: torch.device,
) -> Tuple[lite.DACMOLDLiteModel, lite.DACMOLDLiteModel, Dict[str, Any]]:
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = sd.get("state_dict", sd)

    teacher = lite.DACMOLDLiteModel(num_classes=3, beta_min=BETA_CALIBRATED[0], beta_max=BETA_CALIBRATED[1], beta_init=BETA_CALIBRATED[2]).to(device)
    teacher.load_state_dict(state_dict, strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = lite.DACMOLDLiteModel(num_classes=3, beta_min=BETA_CALIBRATED[0], beta_max=BETA_CALIBRATED[1], beta_init=BETA_CALIBRATED[2]).to(device)
    student.load_state_dict(state_dict, strict=True)
    student.eval()
    for p in student.parameters():
        p.requires_grad = False
    for p in student.sonar.bbox_head.multi_level_conv_cls.parameters():
        p.requires_grad = True

    init_cls_sd = copy.deepcopy(student.sonar.bbox_head.multi_level_conv_cls.state_dict())
    return student, teacher, init_cls_sd


@torch.no_grad()
def extract_eval_cache(
    teacher: lite.DACMOLDLiteModel,
    eval_recs: Sequence[Dict[str, Any]],
    son_inputs: Dict[str, Dict[str, Any]],
    cam_dinf_inputs: Dict[str, Dict[str, Any]],
    cam_d0_inputs: Dict[str, Dict[str, Any]],
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Extract constant frozen features on eval frames + Oracle-Clear-DABLOG predictions."""
    teacher.eval()
    eval_by_rec: Dict[str, Dict[str, Any]] = {}
    oracle_preds: List[Dict[str, Any]] = []
    oracle_gates: List[float] = []
    dinf_max_gate = 0.0
    dinf_max_identity_diff = 0.0

    rec_groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in eval_recs:
        rec_groups.setdefault(r["recording"], []).append(r)

    for rec, rs in rec_groups.items():
        cls_feats_all: List[List[torch.Tensor]] = [[], [], []]
        bboxes_all: List[List[torch.Tensor]] = [[], [], []]
        objs_all: List[List[torch.Tensor]] = [[], [], []]
        metas_all: List[Dict[str, Any]] = []

        for st in range(0, len(rs), batch_size):
            batch_rs = rs[st : st + batch_size]
            sids = [r["sample_id"] for r in batch_rs]
            son_imgs = torch.stack([son_inputs[s]["son_u8"] for s in sids]).to(device).float()
            metas = [son_inputs[s]["son_meta"] for s in sids]

            son_feats = teacher.sonar.extract_feat(son_imgs)
            cls_feats = [cc(f) for f, cc in zip(son_feats, teacher.sonar.bbox_head.multi_level_cls_convs)]
            raw_cls, son_bbox, son_obj = teacher.sonar.bbox_head(son_feats)

            # Assert exact dinf identity bypass on teacher
            cam_z = torch.stack([cam_dinf_inputs[s]["cam_u8"] for s in sids]).to(device).float()
            iqm_z = torch.stack([cam_dinf_inputs[s]["iqm"] for s in sids]).to(device)
            cval_z = torch.tensor([cam_dinf_inputs[s]["cam_valid"] for s in sids], device=device, dtype=torch.float32)
            out_z = teacher.forward_detailed(
                son_imgs, cam_z, iqm_z, [cam_dinf_inputs[s]["cam_valid_hw"] for s in sids], camera_valid=cval_z
            )
            dinf_max_gate = max(dinf_max_gate, float(out_z["gate"].abs().max().item()))
            for a, b in zip(out_z["fused_outs"][0], raw_cls):
                dinf_max_identity_diff = max(dinf_max_identity_diff, float((a - b).abs().max().item()))

            for l_idx in range(3):
                cls_feats_all[l_idx].append(cls_feats[l_idx].cpu())
                bboxes_all[l_idx].append(son_bbox[l_idx].cpu())
                objs_all[l_idx].append(son_obj[l_idx].cpu())
            metas_all.extend(metas)

            # Oracle-Clear-DABLOG (d0 camera fed on eval segment)
            cam_d0 = torch.stack([cam_d0_inputs[s]["cam_u8"] for s in sids]).to(device).float()
            iqm_d0 = torch.stack([cam_d0_inputs[s]["iqm"] for s in sids]).to(device)
            cval_d0 = torch.tensor([cam_d0_inputs[s]["cam_valid"] for s in sids], device=device, dtype=torch.float32)
            chw_d0 = [cam_d0_inputs[s]["cam_valid_hw"] for s in sids]
            res_o, g_o = teacher.predict(son_imgs, cam_d0, iqm_d0, chw_d0, metas, camera_valid=cval_d0, rescale=True)
            oracle_preds.extend(preds_to_coco(res_o, [m["image_id"] for m in metas]))
            oracle_gates.extend(g_o.detach().cpu().tolist())

        eval_by_rec[rec] = {
            "cls_feats": [torch.cat(cls_feats_all[l], dim=0) for l in range(3)],
            "bbox": [torch.cat(bboxes_all[l], dim=0) for l in range(3)],
            "obj": [torch.cat(objs_all[l], dim=0) for l in range(3)],
            "metas": metas_all,
        }

    assert dinf_max_gate == 0.0 and dinf_max_identity_diff == 0.0, (
        f"dinf zero-bypass violated: gate={dinf_max_gate}, diff={dinf_max_identity_diff}"
    )
    return {
        "eval_by_rec": eval_by_rec,
        "oracle_preds": oracle_preds,
        "oracle_gate_mean": float(np.mean(oracle_gates)),
        "dinf_max_gate": dinf_max_gate,
        "dinf_max_identity_diff": dinf_max_identity_diff,
    }


@torch.no_grad()
def extract_adapt_sonar_cache(
    teacher: lite.DACMOLDLiteModel,
    adapt_recs: Sequence[Dict[str, Any]],
    son_inputs: Dict[str, Dict[str, Any]],
    fg_obj_thr: float,
    device: torch.device,
) -> Dict[str, Dict[str, Any]]:
    """Extract frame-by-frame (batch=1) frozen sonar cls_feats, raw_cls, and foreground masks on GPU."""
    teacher.eval()
    cache: Dict[str, Dict[str, Any]] = {}
    for r in adapt_recs:
        s = r["sample_id"]
        assert_no_gt_in_adapt_payload(son_inputs[s], ALLOWED_SON_KEYS)
        son_img = son_inputs[s]["son_u8"].unsqueeze(0).to(device).float()
        son_feats = teacher.sonar.extract_feat(son_img)
        cls_feats = [cc(f) for f, cc in zip(son_feats, teacher.sonar.bbox_head.multi_level_cls_convs)]
        raw_cls, _, son_obj = teacher.sonar.bbox_head(son_feats)

        vh, vw = son_inputs[s]["son_meta"]["img_shape"]
        fg_masks, fg_weights = [], []
        n_fg_cells = 0
        for o_l, strd in zip(son_obj, (8, 16, 32)):
            H, W = o_l.shape[2], o_l.shape[3]
            ys = (torch.arange(H, device=device) + 0.5) * strd
            xs = (torch.arange(W, device=device) + 0.5) * strd
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            valid = (gy < vh) & (gx < vw)
            p0 = torch.sigmoid(o_l[0, 0])
            fg = valid & (p0 >= fg_obj_thr)
            if fg.any():
                n_fg_cells += int(fg.sum().item())
                fg_masks.append(fg)
                fg_weights.append(p0[fg].contiguous())
            else:
                fg_masks.append(None)
                fg_weights.append(None)

        cache[s] = {
            "cls_feats": cls_feats,
            "raw_cls": raw_cls,
            "fg_masks": fg_masks,
            "fg_weights": fg_weights,
            "n_fg_cells": n_fg_cells,
        }
    return cache


@torch.no_grad()
def extract_adapt_teacher_cache(
    teacher: lite.DACMOLDLiteModel,
    adapt_recs: Sequence[Dict[str, Any]],
    cam_inputs: Dict[str, Dict[str, Any]],
    adapt_son_cache: Dict[str, Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Dict[str, Any]]:
    """Pre-extract frozen teacher snapshot outputs (gate + corrected class logits) at batch=1."""
    teacher.eval()
    cache: Dict[str, Dict[str, Any]] = {}
    for r in adapt_recs:
        s = r["sample_id"]
        assert_no_gt_in_adapt_payload(cam_inputs[s], ALLOWED_CAM_KEYS)
        son_item = adapt_son_cache[s]
        raw_cls = son_item["raw_cls"]

        cam_img = cam_inputs[s]["cam_u8"].unsqueeze(0).to(device).float()
        iqm = cam_inputs[s]["iqm"].unsqueeze(0).to(device)
        cval = torch.tensor([cam_inputs[s]["cam_valid"]], device=device, dtype=torch.float32)
        chw = [cam_inputs[s]["cam_valid_hw"]]

        cam_img_max = cam_img.amax(dim=(1, 2, 3))
        cam_feats = teacher.camera.extract_feat(cam_img)
        cam_cls, _, cam_obj = teacher.camera.bbox_head(cam_feats)
        cam_evid, cam_conf = lite.summarize_camera_head(cam_cls, cam_obj, chw)
        gate, gate_vis = teacher.dqe(cam_feats, iqm, cam_conf, camera_valid=cval, cam_img_max=cam_img_max)
        tilde_gated = teacher.cls_gate(raw_cls, cam_evid, cam_conf[:, 0], gate)
        tilde_ungated = teacher.cls_gate(raw_cls, cam_evid, cam_conf[:, 0], torch.ones_like(gate))

        fg_tg, fg_tu = [], []
        for fg, tg_l, tu_l in zip(son_item["fg_masks"], tilde_gated, tilde_ungated):
            if fg is not None:
                fg_tg.append(tg_l[0, :, fg].transpose(0, 1).contiguous())
                fg_tu.append(tu_l[0, :, fg].transpose(0, 1).contiguous())
            else:
                fg_tg.append(None)
                fg_tu.append(None)

        cache[s] = {
            "sample_id": s,
            "recording": cam_inputs[s]["recording"],
            "gate": float(gate[0].item()),
            "gate_vis": float(gate_vis[0].item()),
            "fg_tg": fg_tg,
            "fg_tu": fg_tu,
        }
    return cache


@torch.no_grad()
def verify_equivalence_full_vs_cached(
    student: lite.DACMOLDLiteModel,
    rec_name: str,
    ev_recs: Sequence[Dict[str, Any]],
    son_inputs: Dict[str, Dict[str, Any]],
    eval_rec_cache: Dict[str, Any],
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, float]:
    """Assert 0.0 numerical difference between full student.sonar forward and cached eval_cache."""
    student.eval()
    n_chk = min(batch_size, len(ev_recs))
    sids = [r["sample_id"] for r in ev_recs[:n_chk]]
    son_imgs = torch.stack([son_inputs[s]["son_u8"] for s in sids]).to(device).float()
    metas = [son_inputs[s]["son_meta"] for s in sids]

    full_cls, full_box, full_obj = student.sonar.forward_head(son_imgs)
    cf = [eval_rec_cache["cls_feats"][l][:n_chk].to(device) for l in range(3)]
    cached_cls = [conv(f) for conv, f in zip(student.sonar.bbox_head.multi_level_conv_cls, cf)]
    cached_box = [eval_rec_cache["bbox"][l][:n_chk].to(device) for l in range(3)]
    cached_obj = [eval_rec_cache["obj"][l][:n_chk].to(device) for l in range(3)]

    cls_diff = max((a - b).abs().max().item() for a, b in zip(full_cls, cached_cls))
    box_diff = max((a - b).abs().max().item() for a, b in zip(full_box, cached_box))
    obj_diff = max((a - b).abs().max().item() for a, b in zip(full_obj, cached_obj))
    assert cls_diff == 0.0 and box_diff == 0.0 and obj_diff == 0.0, (
        f"Head equivalence failed on {rec_name}: cls={cls_diff}, box={box_diff}, obj={obj_diff}"
    )

    p_full = preds_to_coco(student.sonar.predict(son_imgs, metas, rescale=True), [m["image_id"] for m in metas])
    p_cached = preds_to_coco(
        student.sonar.bbox_head.predict_by_feat(cached_cls, cached_box, cached_obj, batch_img_metas=metas, rescale=True),
        [m["image_id"] for m in metas],
    )
    assert len(p_full) == len(p_cached)
    pred_diff = 0.0
    for a, b in zip(p_full, p_cached):
        assert a["image_id"] == b["image_id"] and a["category_id"] == b["category_id"]
        pred_diff = max(pred_diff, abs(a["score"] - b["score"]), max(abs(x - y) for x, y in zip(a["bbox"], b["bbox"])))
    assert pred_diff == 0.0, f"COCO prediction equivalence failed: pred_diff={pred_diff}"
    return {"cls_diff": cls_diff, "box_diff": box_diff, "obj_diff": obj_diff, "pred_diff": pred_diff}


@torch.no_grad()
def eval_recording_cached(
    student: lite.DACMOLDLiteModel,
    rec_eval_cache: Dict[str, Any],
    device: torch.device,
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    student.eval()
    metas = rec_eval_cache["metas"]
    n = len(metas)
    preds: List[Dict[str, Any]] = []
    for st in range(0, n, batch_size):
        ed = min(st + batch_size, n)
        cf = [x[st:ed].to(device) for x in rec_eval_cache["cls_feats"]]
        bx = [x[st:ed].to(device) for x in rec_eval_cache["bbox"]]
        ob = [x[st:ed].to(device) for x in rec_eval_cache["obj"]]
        c_s = [conv(f) for conv, f in zip(student.sonar.bbox_head.multi_level_conv_cls, cf)]
        outs = student.sonar.bbox_head.predict_by_feat(c_s, bx, ob, batch_img_metas=metas[st:ed], rescale=True)
        preds.extend(preds_to_coco(outs, [m["image_id"] for m in metas[st:ed]]))
    return preds


def adapt_recording_frames(
    student: lite.DACMOLDLiteModel,
    opt: torch.optim.Optimizer,
    verifier: SnapshotVerifier,
    ad_rs: Sequence[Dict[str, Any]],
    son_inputs: Dict[str, Dict[str, Any]],
    cam_inputs: Dict[str, Dict[str, Any]],
    adapt_son_cache: Dict[str, Dict[str, Any]],
    tea_cache: Dict[str, Dict[str, Any]],
    *,
    ungated: bool,
    gate_thr: float,
    anchor_lambda: float,
    tau_z: float,
) -> Dict[str, Any]:
    """Run frame-by-frame online TTA-KD over one recording's 40% adaptation segment."""
    conv_cls = student.sonar.bbox_head.multi_level_conv_cls
    theta_0 = verifier.theta_cls_0
    n_adapt = len(ad_rs)
    n_updated = 0
    n_skipped_gate = 0
    n_skipped_no_fg = 0
    gates: List[float] = []
    fg_counts: List[int] = []
    loss_z_vals: List[float] = []
    loss_anc_vals: List[float] = []

    for r in ad_rs:
        sid = r["sample_id"]
        assert_no_gt_in_adapt_payload(son_inputs[sid], ALLOWED_SON_KEYS)
        assert_no_gt_in_adapt_payload(cam_inputs[sid], ALLOWED_CAM_KEYS)
        son_item = adapt_son_cache[sid]
        item = tea_cache[sid]
        g_raw = item["gate"]
        gates.append(g_raw)
        g_eff = 1.0 if ungated else g_raw

        if (not ungated) and g_eff < gate_thr:
            n_skipped_gate += 1
            continue

        cs_list, ct_list, w_list = [], [], []
        for l_idx in range(3):
            fg_mask = son_item["fg_masks"][l_idx]
            if fg_mask is None:
                continue
            conv = conv_cls[l_idx]
            cs_map = conv(son_item["cls_feats"][l_idx])
            cs_fg = cs_map[0, :, fg_mask].transpose(0, 1)
            cs_list.append(cs_fg)
            ct_list.append(item["fg_tu" if ungated else "fg_tg"][l_idx])
            w_list.append(son_item["fg_weights"][l_idx])

        if not cs_list:
            n_skipped_no_fg += 1
            continue

        cs_cat = torch.cat(cs_list, dim=0)
        ct_cat = torch.cat(ct_list, dim=0)
        w_cat = torch.cat(w_list, dim=0)

        zs = standardize_logits(cs_cat) / tau_z
        zt = standardize_logits(ct_cat) / tau_z
        kl = F.kl_div(F.log_softmax(zs, dim=-1), F.softmax(zt, dim=-1), reduction="none").sum(dim=-1)
        loss_z = (tau_z ** 2) * (w_cat * kl).sum() / w_cat.sum().clamp_min(1e-6)

        if anchor_lambda > 0.0:
            loss_anc = sum((p - p0).square().sum() for p, p0 in zip(conv_cls.parameters(), theta_0))
        else:
            loss_anc = loss_z.new_zeros(())

        loss = g_eff * loss_z + anchor_lambda * loss_anc
        assert torch.isfinite(loss), f"Non-finite TTA loss on {sid}: {loss}"

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        n_updated += 1
        fg_counts.append(son_item["n_fg_cells"])
        loss_z_vals.append(float(loss_z.item()))
        loss_anc_vals.append(float(loss_anc.item()))

    drift = verifier.cls_drift_stats()
    return {
        "n_adapt": n_adapt,
        "n_updated": n_updated,
        "n_skipped": n_adapt - n_updated,
        "n_skipped_gate": n_skipped_gate,
        "n_skipped_no_fg": n_skipped_no_fg,
        "g_eff_mean": float(np.mean(gates)) if gates else 0.0,
        "g_eff_min": float(np.min(gates)) if gates else 0.0,
        "g_eff_max": float(np.max(gates)) if gates else 0.0,
        "g_eff_std": float(np.std(gates)) if gates else 0.0,
        "mean_fg_cells": float(np.mean(fg_counts)) if fg_counts else 0.0,
        "mean_loss_cls_z": float(np.mean(loss_z_vals)) if loss_z_vals else 0.0,
        "mean_loss_anchor": float(np.mean(loss_anc_vals)) if loss_anc_vals else 0.0,
        **drift,
    }


def eval_subgroups(
    preds_all: List[Dict[str, Any]],
    subset_iids: Dict[str, frozenset[int]],
    subset_cocos: Dict[str, COCO],
) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for sg in SUBGROUP_NAMES:
        iids = subset_iids[sg]
        sub_preds = preds_all if sg == "all" else [p for p in preds_all if int(p["image_id"]) in iids]
        m = coco_eval(subset_cocos[sg], sub_preds)
        out[sg] = {
            "AP50": float(m["AP50"]),
            "mAP": float(m["mAP"]),
            "AP75": float(m["AP75"]),
            "AR100": float(m["AR100"]),
        }
    return out


def aggregate_global_adapt_stats(per_rec_stats: Dict[str, Dict[str, Any]], verifier: SnapshotVerifier) -> Dict[str, Any]:
    n_adapt = sum(v["n_adapt"] for v in per_rec_stats.values())
    n_upd = sum(v["n_updated"] for v in per_rec_stats.values())
    n_sk_g = sum(v["n_skipped_gate"] for v in per_rec_stats.values())
    n_sk_fg = sum(v["n_skipped_no_fg"] for v in per_rec_stats.values())
    g_means = [v["g_eff_mean"] for v in per_rec_stats.values()]
    g_weights = [v["n_adapt"] for v in per_rec_stats.values()]
    return {
        "n_adapt_frames": n_adapt,
        "n_updated": n_upd,
        "n_skipped": n_adapt - n_upd,
        "n_skipped_gate": n_sk_g,
        "n_skipped_no_fg": n_sk_fg,
        "update_frac": n_upd / max(n_adapt, 1),
        "g_eff_mean": float(np.average(g_means, weights=g_weights)),
        "g_eff_min": float(min(v["g_eff_min"] for v in per_rec_stats.values())),
        "g_eff_max": float(max(v["g_eff_max"] for v in per_rec_stats.values())),
        "final_cls_drift": verifier.cls_drift_stats(),
    }


def _run_online_tta_stream(
    student: lite.DACMOLDLiteModel,
    init_cls_sd: Dict[str, Any],
    verifier: SnapshotVerifier,
    rec_splits: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]],
    rec_order: Sequence[str],
    son_inputs: Dict[str, Dict[str, Any]],
    cam_inputs: Dict[str, Dict[str, Any]],
    adapt_son_cache: Dict[str, Dict[str, Any]],
    tea_cache: Dict[str, Dict[str, Any]],
    eval_by_rec: Dict[str, Any],
    subset_iids: Dict[str, frozenset[int]],
    subset_cocos: Dict[str, COCO],
    device: torch.device,
    *,
    reset_per_recording: bool,
    ungated: bool,
    gate_thr: float,
    anchor_lambda: float,
    lr: float,
    tau_z: float = 2.0,
) -> Dict[str, Any]:
    """Shared Episodic/Continual online TTA-KD loop over a sequence of recordings."""
    if not reset_per_recording:
        student.sonar.bbox_head.multi_level_conv_cls.load_state_dict(init_cls_sd)
        opt = torch.optim.Adam(student.sonar.bbox_head.multi_level_conv_cls.parameters(), lr=lr)

    preds_all: List[Dict[str, Any]] = []
    per_rec_stats: Dict[str, Dict[str, Any]] = {}
    max_frozen_delta = 0.0

    for rec in rec_order:
        if reset_per_recording:
            student.sonar.bbox_head.multi_level_conv_cls.load_state_dict(init_cls_sd)
            opt = torch.optim.Adam(student.sonar.bbox_head.multi_level_conv_cls.parameters(), lr=lr)

        d_pre = verifier.verify_all_zero()
        max_frozen_delta = max(max_frozen_delta, max(d_pre.values()))

        ad_rs, _ = rec_splits[rec]
        rec_stat = adapt_recording_frames(
            student,
            opt,
            verifier,
            ad_rs,
            son_inputs,
            cam_inputs,
            adapt_son_cache,
            tea_cache,
            ungated=ungated,
            gate_thr=gate_thr,
            anchor_lambda=anchor_lambda,
            tau_z=tau_z,
        )
        d_post = verifier.verify_all_zero()
        max_frozen_delta = max(max_frozen_delta, max(d_post.values()))

        per_rec_stats[rec] = rec_stat
        preds_all.extend(eval_recording_cached(student, eval_by_rec[rec], device))

    return {
        "metrics": eval_subgroups(preds_all, subset_iids, subset_cocos),
        "adapt_stats": aggregate_global_adapt_stats(per_rec_stats, verifier),
        "per_recording_adapt": per_rec_stats,
        "max_frozen_delta": max_frozen_delta,
    }


def run_online_tta_episode(
    student: lite.DACMOLDLiteModel,
    init_cls_sd: Dict[str, Any],
    verifier: SnapshotVerifier,
    rec_splits: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]],
    rec_order: Sequence[str],
    son_inputs: Dict[str, Dict[str, Any]],
    cam_inputs: Dict[str, Dict[str, Any]],
    adapt_son_cache: Dict[str, Dict[str, Any]],
    tea_cache: Dict[str, Dict[str, Any]],
    eval_by_rec: Dict[str, Any],
    subset_iids: Dict[str, frozenset[int]],
    subset_cocos: Dict[str, COCO],
    device: torch.device,
    *,
    ungated: bool,
    gate_thr: float,
    anchor_lambda: float,
    lr: float,
    tau_z: float = 2.0,
) -> Dict[str, Any]:
    """Episodic TTA: resets student conv_cls and Adam before every recording."""
    return _run_online_tta_stream(
        student, init_cls_sd, verifier, rec_splits, rec_order,
        son_inputs, cam_inputs, adapt_son_cache, tea_cache, eval_by_rec,
        subset_iids, subset_cocos, device,
        reset_per_recording=True, ungated=ungated, gate_thr=gate_thr,
        anchor_lambda=anchor_lambda, lr=lr, tau_z=tau_z,
    )


def run_online_tta_continual(
    student: lite.DACMOLDLiteModel,
    init_cls_sd: Dict[str, Any],
    verifier: SnapshotVerifier,
    rec_splits: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]],
    rec_order: Sequence[str],
    son_inputs: Dict[str, Dict[str, Any]],
    cam_inputs: Dict[str, Dict[str, Any]],
    adapt_son_cache: Dict[str, Dict[str, Any]],
    tea_cache: Dict[str, Dict[str, Any]],
    eval_by_rec: Dict[str, Any],
    subset_iids: Dict[str, frozenset[int]],
    subset_cocos: Dict[str, COCO],
    device: torch.device,
    *,
    ungated: bool,
    gate_thr: float,
    anchor_lambda: float,
    lr: float,
    tau_z: float = 2.0,
) -> Dict[str, Any]:
    """Continual TTA: NO reset across all 19 recordings in rec_order."""
    return _run_online_tta_stream(
        student, init_cls_sd, verifier, rec_splits, rec_order,
        son_inputs, cam_inputs, adapt_son_cache, tea_cache, eval_by_rec,
        subset_iids, subset_cocos, device,
        reset_per_recording=False, ungated=ungated, gate_thr=gate_thr,
        anchor_lambda=anchor_lambda, lr=lr, tau_z=tau_z,
    )


def agg_seed_stats(values: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64) * 100.0
    return {
        "mean_pct": round(float(arr.mean()), 4),
        "sd_pct": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "per_seed_pct": [round(float(x), 4) for x in arr],
    }


def agg_paired_delta(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, Any]:
    diffs = (np.asarray(xs, dtype=np.float64) - np.asarray(ys, dtype=np.float64)) * 100.0
    return {
        "mean_pp": round(float(diffs.mean()), 4),
        "sd_pp": round(float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0, 4),
        "pos_count": int(np.sum(diffs > 0.0)),
        "n": int(len(diffs)),
        "per_seed_pp": [round(float(x), 4) for x in diffs],
    }


def summarize_base_results(
    base_type: str,
    seeds: Sequence[int],
    per_seed_runs: Dict[str, Any],
    order_names: Sequence[str],
) -> Dict[str, Any]:
    """Summarize 3-seed mean ± SD and paired deltas vs Frozen-Base."""
    arms_ep = ("Frozen-Base", "Ungated-TTA", "NoAnchor-TTA", "DQE-Online-TTA-KD")
    summary: Dict[str, Any] = {
        "base_type": base_type,
        "seeds": list(seeds),
        "episodic": {},
        "continual": {},
        "oracle_clear_dablog": {},
    }

    for sg in SUBGROUP_NAMES:
        summary["oracle_clear_dablog"][sg] = {
            "AP50": agg_seed_stats([per_seed_runs[str(s)]["oracle"][sg]["AP50"] for s in seeds]),
            "mAP": agg_seed_stats([per_seed_runs[str(s)]["oracle"][sg]["mAP"] for s in seeds]),
        }

    for lv in ("d0", "ood_marine_snow", "ood_d5_veil"):
        summary["episodic"][lv] = {}
        arms_here = (*arms_ep, "Oracle-Clear-DABLOG") if lv == "d0" else arms_ep
        for arm in arms_here:
            arm_d: Dict[str, Any] = {"subgroups": {}}
            for sg in SUBGROUP_NAMES:
                if arm == "Frozen-Base":
                    vals_ap = [per_seed_runs[str(s)]["frozen"][sg]["AP50"] for s in seeds]
                    vals_mp = [per_seed_runs[str(s)]["frozen"][sg]["mAP"] for s in seeds]
                elif arm == "Oracle-Clear-DABLOG":
                    vals_ap = [per_seed_runs[str(s)]["oracle"][sg]["AP50"] for s in seeds]
                    vals_mp = [per_seed_runs[str(s)]["oracle"][sg]["mAP"] for s in seeds]
                else:
                    vals_ap = [per_seed_runs[str(s)]["episodic"][lv][arm]["metrics"][sg]["AP50"] for s in seeds]
                    vals_mp = [per_seed_runs[str(s)]["episodic"][lv][arm]["metrics"][sg]["mAP"] for s in seeds]

                fr_ap = [per_seed_runs[str(s)]["frozen"][sg]["AP50"] for s in seeds]
                fr_mp = [per_seed_runs[str(s)]["frozen"][sg]["mAP"] for s in seeds]
                arm_d["subgroups"][sg] = {
                    "AP50": agg_seed_stats(vals_ap),
                    "mAP": agg_seed_stats(vals_mp),
                    "delta_vs_frozen_AP50": agg_paired_delta(vals_ap, fr_ap),
                    "delta_vs_frozen_mAP": agg_paired_delta(vals_mp, fr_mp),
                }

            if arm not in ("Frozen-Base", "Oracle-Clear-DABLOG"):
                st_list = [per_seed_runs[str(s)]["episodic"][lv][arm]["adapt_stats"] for s in seeds]
                arm_d["adapt_stats"] = {
                    "n_adapt_frames": int(st_list[0]["n_adapt_frames"]),
                    "n_updated_mean": round(float(np.mean([x["n_updated"] for x in st_list])), 2),
                    "n_skipped_mean": round(float(np.mean([x["n_skipped"] for x in st_list])), 2),
                    "g_eff_mean": round(float(np.mean([x["g_eff_mean"] for x in st_list])), 6),
                    "g_eff_max": round(float(max(x["g_eff_max"] for x in st_list)), 6),
                }
            summary["episodic"][lv][arm] = arm_d

    # Continual summary: per order + averaged across the 3 random permutations & all 4 orders
    for lv in ("d0", "ood_marine_snow", "ood_d5_veil"):
        summary["continual"][lv] = {"per_order": {}, "mean_over_4_orders": {}, "mean_over_3_perms": {}}
        for oname in order_names:
            summary["continual"][lv]["per_order"][oname] = {}
            for arm in ("Ungated-TTA", "NoAnchor-TTA", "DQE-Online-TTA-KD"):
                arm_d = {"subgroups": {}}
                for sg in SUBGROUP_NAMES:
                    vals_ap = [per_seed_runs[str(s)]["continual"][lv][oname][arm]["metrics"][sg]["AP50"] for s in seeds]
                    vals_mp = [per_seed_runs[str(s)]["continual"][lv][oname][arm]["metrics"][sg]["mAP"] for s in seeds]
                    fr_ap = [per_seed_runs[str(s)]["frozen"][sg]["AP50"] for s in seeds]
                    fr_mp = [per_seed_runs[str(s)]["frozen"][sg]["mAP"] for s in seeds]
                    arm_d["subgroups"][sg] = {
                        "AP50": agg_seed_stats(vals_ap),
                        "mAP": agg_seed_stats(vals_mp),
                        "delta_vs_frozen_AP50": agg_paired_delta(vals_ap, fr_ap),
                        "delta_vs_frozen_mAP": agg_paired_delta(vals_mp, fr_mp),
                    }
                st_list = [per_seed_runs[str(s)]["continual"][lv][oname][arm]["adapt_stats"] for s in seeds]
                arm_d["adapt_stats"] = {
                    "n_updated_mean": round(float(np.mean([x["n_updated"] for x in st_list])), 2),
                    "n_skipped_mean": round(float(np.mean([x["n_skipped"] for x in st_list])), 2),
                    "g_eff_mean": round(float(np.mean([x["g_eff_mean"] for x in st_list])), 6),
                }
                summary["continual"][lv]["per_order"][oname][arm] = arm_d

        perm_names = [o for o in order_names if o != "forward"]
        for label, olist in (("mean_over_4_orders", list(order_names)), ("mean_over_3_perms", perm_names)):
            for arm in ("Ungated-TTA", "NoAnchor-TTA", "DQE-Online-TTA-KD"):
                summary["continual"][lv][label][arm] = {}
                for sg in SUBGROUP_NAMES:
                    # Per seed, average over olist first, then aggregate across seeds
                    vals_ap = [
                        float(np.mean([per_seed_runs[str(s)]["continual"][lv][o][arm]["metrics"][sg]["AP50"] for o in olist]))
                        for s in seeds
                    ]
                    vals_mp = [
                        float(np.mean([per_seed_runs[str(s)]["continual"][lv][o][arm]["metrics"][sg]["mAP"] for o in olist]))
                        for s in seeds
                    ]
                    fr_ap = [per_seed_runs[str(s)]["frozen"][sg]["AP50"] for s in seeds]
                    fr_mp = [per_seed_runs[str(s)]["frozen"][sg]["mAP"] for s in seeds]
                    summary["continual"][lv][label][arm][sg] = {
                        "AP50": agg_seed_stats(vals_ap),
                        "mAP": agg_seed_stats(vals_mp),
                        "delta_vs_frozen_AP50": agg_paired_delta(vals_ap, fr_ap),
                        "delta_vs_frozen_mAP": agg_paired_delta(vals_mp, fr_mp),
                    }
    return summary


def evaluate_go_nogo(summaries: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate Section 6 Go/No-Go criteria on Val1531 60% black-water eval segment."""
    checks: Dict[str, Any] = {}
    if "sonaraug" in summaries:
        sa = summaries["sonaraug"]
        d_sa = sa["episodic"]["d0"]["DQE-Online-TTA-KD"]["subgroups"]["all"]["delta_vs_frozen_AP50"]
        checks["1a_sonaraug_episodic_d0_ge_3pp_3of3"] = {
            "mean_pp": d_sa["mean_pp"],
            "pos_count": d_sa["pos_count"],
            "threshold_pp": 3.0,
            "passed": (d_sa["mean_pp"] >= 3.0) and (d_sa["pos_count"] == d_sa["n"]),
        }
        snow_sa = sa["episodic"]["ood_marine_snow"]["DQE-Online-TTA-KD"]["subgroups"]["all"]["delta_vs_frozen_AP50"]
        veil_sa = sa["episodic"]["ood_d5_veil"]["DQE-Online-TTA-KD"]["subgroups"]["all"]["delta_vs_frozen_AP50"]
        snow_upd = sa["episodic"]["ood_marine_snow"]["DQE-Online-TTA-KD"]["adapt_stats"]["n_updated_mean"]
        veil_upd = sa["episodic"]["ood_d5_veil"]["DQE-Online-TTA-KD"]["adapt_stats"]["n_updated_mean"]
        checks["2_sonaraug_ood_zero_poison"] = {
            "snow_delta_pp": snow_sa["mean_pp"],
            "snow_updated_mean": snow_upd,
            "veil_delta_pp": veil_sa["mean_pp"],
            "veil_updated_mean": veil_upd,
            "passed": (snow_sa["mean_pp"] >= -0.05) and (veil_sa["mean_pp"] >= -0.05) and (snow_upd == 0.0) and (veil_upd == 0.0),
        }
        cont_4_all = sa["continual"]["d0"]["mean_over_4_orders"]["DQE-Online-TTA-KD"]["all"]["delta_vs_frozen_AP50"]
        cont_4_seen = sa["continual"]["d0"]["mean_over_4_orders"]["DQE-Online-TTA-KD"]["seen"]["delta_vs_frozen_AP50"]
        cont_fwd_seen = sa["continual"]["d0"]["per_order"]["forward"]["DQE-Online-TTA-KD"]["subgroups"]["seen"]["delta_vs_frozen_AP50"]
        min_seen_delta = min(
            sa["continual"]["d0"]["per_order"][o]["DQE-Online-TTA-KD"]["subgroups"]["seen"]["delta_vs_frozen_AP50"]["mean_pp"]
            for o in sa["continual"]["d0"]["per_order"]
        )
        checks["3_sonaraug_continual_stability"] = {
            "mean4_all_delta_pp": cont_4_all["mean_pp"],
            "mean4_seen_delta_pp": cont_4_seen["mean_pp"],
            "forward_seen_delta_pp": cont_fwd_seen["mean_pp"],
            "worst_order_seen_delta_pp": min_seen_delta,
            "passed": (min_seen_delta >= -1.0) and (cont_4_all["mean_pp"] > 0.0),
        }

    if "b0" in summaries:
        b0 = summaries["b0"]
        d_b0 = b0["episodic"]["d0"]["DQE-Online-TTA-KD"]["subgroups"]["all"]["delta_vs_frozen_AP50"]
        checks["1b_b0_episodic_d0_ge_6pp"] = {
            "mean_pp": d_b0["mean_pp"],
            "pos_count": d_b0["pos_count"],
            "threshold_pp": 6.0,
            "passed": (d_b0["mean_pp"] >= 6.0) and (d_b0["pos_count"] == d_b0["n"]),
        }
        snow_b0 = b0["episodic"]["ood_marine_snow"]["DQE-Online-TTA-KD"]["subgroups"]["all"]["delta_vs_frozen_AP50"]
        veil_b0 = b0["episodic"]["ood_d5_veil"]["DQE-Online-TTA-KD"]["subgroups"]["all"]["delta_vs_frozen_AP50"]
        checks["2b_b0_ood_zero_poison"] = {
            "snow_delta_pp": snow_b0["mean_pp"],
            "veil_delta_pp": veil_b0["mean_pp"],
            "passed": (snow_b0["mean_pp"] >= -0.05) and (veil_b0["mean_pp"] >= -0.05),
        }
        cont_4_all_b0 = b0["continual"]["d0"]["mean_over_4_orders"]["DQE-Online-TTA-KD"]["all"]["delta_vs_frozen_AP50"]
        min_seen_b0 = min(
            b0["continual"]["d0"]["per_order"][o]["DQE-Online-TTA-KD"]["subgroups"]["seen"]["delta_vs_frozen_AP50"]["mean_pp"]
            for o in b0["continual"]["d0"]["per_order"]
        )
        checks["3b_b0_continual_stability"] = {
            "mean4_all_delta_pp": cont_4_all_b0["mean_pp"],
            "worst_order_seen_delta_pp": min_seen_b0,
            "passed": (min_seen_b0 >= -1.0) and (cont_4_all_b0["mean_pp"] > 0.0),
        }

    all_passed = bool(checks) and all(c["passed"] for c in checks.values())
    verdict = "GO" if all_passed else "NO-GO_OR_DIAGNOSTIC"
    return {"verdict": verdict, "all_passed": all_passed, "checks": checks}


def run_preflight(args: argparse.Namespace) -> None:
    """Verify checkpoints, Val1531 40/60 split, GT guard, frozen immutability, and 0.0 equivalence."""
    set_seed(0)
    deterministic = enable_determinism()
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = load_val1531_splits()
    ckpt_records: Dict[str, Any] = {}
    for bt in ("sonaraug", "b0"):
        for s in (0, 1, 2):
            ck, st_p, sha = resolve_ckpt_path(bt, s)
            ckpt_records[f"{bt}-seed{s}"] = {"ckpt": str(ck), "status": str(st_p), "sha256": sha}

    # Negative test on GT leak guard
    gt_guard_rejected = False
    try:
        assert_no_gt_in_adapt_payload({"sample_id": "x", "xyxy": [0, 0, 1, 1]})
    except AssertionError:
        gt_guard_rejected = True
    assert gt_guard_rejected, "GT guard failed to reject forbidden key"

    # Load one real model and verify dinf identity + full vs cached equivalence (pre and post 1 step)
    first_rec = sorted(splits["rec_splits"].keys())[0]
    ad_r, ev_r = splits["rec_splits"][first_rec]
    sub_recs = ad_r[:4] + ev_r[:4]
    img_cache = preload_image_bytes(sub_recs, ["sonar_path", "camera_path"])
    son_in = build_sonar_inputs(sub_recs, img_cache, for_adapt=True)
    cam_ad_d0 = build_camera_inputs(ad_r[:4], "d0", img_cache, for_adapt=True)
    cam_ev_dinf = build_camera_inputs(ev_r[:4], "dinf", img_cache, for_adapt=False)
    cam_ev_d0 = build_camera_inputs(ev_r[:4], "d0", img_cache, for_adapt=False)

    ckpt0 = Path(ckpt_records["sonaraug-seed0"]["ckpt"])
    student, teacher, init_cls_sd = load_student_and_teacher(ckpt0, device)
    verifier = SnapshotVerifier(student, teacher)
    pre_frozen = verifier.verify_all_zero()

    eval_info = extract_eval_cache(teacher, ev_r[:4], son_in, cam_ev_dinf, cam_ev_d0, device, batch_size=16)
    eq_pre = verify_equivalence_full_vs_cached(
        student, first_rec, ev_r[:4], son_in, eval_info["eval_by_rec"][first_rec], device, batch_size=16
    )

    adapt_son_cache = extract_adapt_sonar_cache(teacher, ad_r[:4], son_in, args.fg_obj_thr, device)
    tea_cache = extract_adapt_teacher_cache(teacher, ad_r[:4], cam_ad_d0, adapt_son_cache, device)
    # Verify exact 0.0 Conv2d equivalence on adapt fg cells at batch_size=1
    fg_cls_diff = 0.0
    for r in ad_r[:4]:
        s = r["sample_id"]
        son_img_1 = son_in[s]["son_u8"].unsqueeze(0).to(device).float()
        with torch.no_grad():
            full_ad_cls, _, _ = student.sonar.forward_head(son_img_1)
        for l_idx, fc_l in enumerate(full_ad_cls):
            fg = adapt_son_cache[s]["fg_masks"][l_idx]
            if fg is not None:
                conv = student.sonar.bbox_head.multi_level_conv_cls[l_idx]
                c_cached = conv(adapt_son_cache[s]["cls_feats"][l_idx])[0, :, fg].transpose(0, 1)
                c_full = fc_l[0, :, fg].transpose(0, 1)
                fg_cls_diff = max(fg_cls_diff, float((c_cached - c_full).abs().max().item()))
    assert fg_cls_diff == 0.0, f"fg Conv2d equivalence failed: {fg_cls_diff}"

    # Run 4 adapt steps and verify frozen diffs == 0.0 + post-adapt eval equivalence == 0.0
    opt = torch.optim.Adam(student.sonar.bbox_head.multi_level_conv_cls.parameters(), lr=args.lr)
    adapt_stat = adapt_recording_frames(
        student, opt, verifier, ad_r[:4], son_in, cam_ad_d0, adapt_son_cache, tea_cache,
        ungated=False, gate_thr=args.gate_thr, anchor_lambda=args.anchor_lambda, tau_z=args.tau_z
    )
    post_frozen = verifier.verify_all_zero()
    eq_post = verify_equivalence_full_vs_cached(
        student, first_rec, ev_r[:4], son_in, eval_info["eval_by_rec"][first_rec], device, batch_size=16
    )
    student.sonar.bbox_head.multi_level_conv_cls.load_state_dict(init_cls_sd)

    report = {
        "deterministic": deterministic,
        "test_content_read": False,
        "new_test_read": False,
        "val1531_counts": {
            "recordings": len(splits["rec_splits"]),
            "adapt_frames": len(splits["adapt_recs"]),
            "eval_frames": len(splits["eval_recs"]),
            "subgroups": {k: len(v) for k, v in splits["subset_iids"].items()},
        },
        "checkpoints_verified": ckpt_records,
        "gt_guard_rejected_forbidden_keys": gt_guard_rejected,
        "dinf_identity": {
            "max_gate": eval_info["dinf_max_gate"],
            "max_identity_diff": eval_info["dinf_max_identity_diff"],
        },
        "equivalence_pre_adapt": eq_pre,
        "equivalence_fg_conv2d": fg_cls_diff,
        "equivalence_post_adapt": eq_post,
        "frozen_diffs_pre": pre_frozen,
        "frozen_diffs_post": post_frozen,
        "smoke_adapt_stat": adapt_stat,
        "passed": True,
    }
    write_json(out_dir / "preflight.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def run_full_suite(args: argparse.Namespace) -> None:
    os.environ["UXO_DETERMINISTIC"] = "1"
    set_seed(0)
    deterministic = enable_determinism()
    device = torch.device("cuda")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    splits = load_val1531_splits()
    val_recs = splits["val_recs"]
    rec_splits = splits["rec_splits"]
    adapt_recs = splits["adapt_recs"]
    eval_recs = splits["eval_recs"]
    subset_iids = splits["subset_iids"]
    subset_cocos = splits["subset_cocos"]
    orders = splits["continual_orders"]

    print(
        f"[Wave6] Val1531 loaded: 19 recordings | adapt={len(adapt_recs)} | eval={len(eval_recs)} "
        f"| seen_eval={len(subset_iids['seen'])} unseen_eval={len(subset_iids['unseen'])} "
        f"gray_fog_eval={len(subset_iids['gray_fog'])} floor_ellipse_eval={len(subset_iids['floor_ellipse'])}",
        flush=True,
    )

    img_cache = preload_image_bytes(val_recs, ["sonar_path", "camera_path"])
    adapt_levels = tuple(args.adapt_levels)
    son_inputs = build_sonar_inputs(val_recs, img_cache, for_adapt=True)
    cam_adapt_by_lv = {
        lv: build_camera_inputs(adapt_recs, lv, img_cache, for_adapt=True) for lv in adapt_levels
    }
    cam_eval_dinf = build_camera_inputs(eval_recs, "dinf", img_cache, for_adapt=False)
    cam_eval_d0 = build_camera_inputs(eval_recs, "d0", img_cache, for_adapt=False)
    del img_cache
    print(f"[Wave6] Prebuilt sanitized inputs for {adapt_levels} + eval(dinf, d0) in {time.time() - t_start:.1f}s", flush=True)

    # Support singular --base-type / --adapt-level aliases from pre-registration doc
    if args.base_type is not None:
        args.base_types = [args.base_type]
    if args.adapt_level is not None:
        args.adapt_levels = [args.adapt_level]

    seeds = [int(s) for s in args.seeds]
    base_types = list(args.base_types)
    summaries: Dict[str, Any] = {}
    all_runs: Dict[str, Any] = {}
    equiv_checks: Dict[str, Any] = {}
    post_adapt_equiv_checked = False

    for base_type in base_types:
        per_seed_runs: Dict[str, Any] = {}
        for seed in seeds:
            t_seed = time.time()
            ckpt, status_path, ckpt_sha = resolve_ckpt_path(base_type, seed)
            student, teacher, init_cls_sd = load_student_and_teacher(ckpt, device)
            verifier = SnapshotVerifier(student, teacher)
            verifier.verify_all_zero()

            eval_info = extract_eval_cache(teacher, eval_recs, son_inputs, cam_eval_dinf, cam_eval_d0, device)
            eval_by_rec = eval_info["eval_by_rec"]
            adapt_son_cache = extract_adapt_sonar_cache(teacher, adapt_recs, son_inputs, args.fg_obj_thr, device)

            # Verify strict 0.0 numerical equivalence between full forward and cached eval_by_rec
            first_rec = sorted(rec_splits.keys())[0]
            eq_check = verify_equivalence_full_vs_cached(
                student, first_rec, rec_splits[first_rec][1], son_inputs, eval_by_rec[first_rec], device
            )
            equiv_checks[f"{base_type}-seed{seed}"] = {
                **eq_check,
                "dinf_max_gate": eval_info["dinf_max_gate"],
                "dinf_max_identity_diff": eval_info["dinf_max_identity_diff"],
            }

            # 1. Frozen-Base (0 updates, pure sonar / dinf on eval_recs)
            frozen_preds: List[Dict[str, Any]] = []
            student.sonar.bbox_head.multi_level_conv_cls.load_state_dict(init_cls_sd)
            for rec in sorted(rec_splits.keys()):
                frozen_preds.extend(eval_recording_cached(student, eval_by_rec[rec], device))
            frozen_metrics = eval_subgroups(frozen_preds, subset_iids, subset_cocos)
            oracle_metrics = eval_subgroups(eval_info["oracle_preds"], subset_iids, subset_cocos)

            seed_out: Dict[str, Any] = {
                "base_type": base_type,
                "seed": seed,
                "ckpt": str(ckpt),
                "ckpt_sha256": ckpt_sha,
                "learned_beta": float(teacher.cls_gate.current_beta().item()),
                "frozen": frozen_metrics,
                "oracle": oracle_metrics,
                "oracle_gate_mean": eval_info["oracle_gate_mean"],
                "episodic": {},
                "continual": {},
            }

            print(
                f"\n=== [{base_type} seed={seed}] Frozen AP50={frozen_metrics['all']['AP50']*100:.2f}% "
                f"(mAP={frozen_metrics['all']['mAP']*100:.2f}%, unseen={frozen_metrics['unseen']['AP50']*100:.2f}%) | "
                f"Oracle AP50={oracle_metrics['all']['AP50']*100:.2f}% ===",
                flush=True,
            )

            for lv in adapt_levels:
                tea_cache = extract_adapt_teacher_cache(
                    teacher, adapt_recs, cam_adapt_by_lv[lv], adapt_son_cache, device
                )

                # Episodic (forward sorted recording list; each recording resets independently)
                seed_out["episodic"][lv] = {}
                for arm_name, ungated, anc in (
                    ("Ungated-TTA", True, args.anchor_lambda),
                    ("NoAnchor-TTA", False, 0.0),
                    ("DQE-Online-TTA-KD", False, args.anchor_lambda),
                ):
                    res_ep = run_online_tta_episode(
                        student,
                        init_cls_sd,
                        verifier,
                        rec_splits,
                        orders["forward"],
                        son_inputs,
                        cam_adapt_by_lv[lv],
                        adapt_son_cache,
                        tea_cache,
                        eval_by_rec,
                        subset_iids,
                        subset_cocos,
                        device,
                        ungated=ungated,
                        gate_thr=args.gate_thr,
                        anchor_lambda=anc,
                        lr=args.lr,
                        tau_z=args.tau_z,
                    )
                    seed_out["episodic"][lv][arm_name] = res_ep
                    if (not post_adapt_equiv_checked) and arm_name == "DQE-Online-TTA-KD" and lv == "d0":
                        # student currently holds adapted weights from the last recording in orders["forward"]
                        last_rec = orders["forward"][-1]
                        post_eq = verify_equivalence_full_vs_cached(
                            student, last_rec, rec_splits[last_rec][1], son_inputs, eval_by_rec[last_rec], device
                        )
                        equiv_checks[f"{base_type}-seed{seed}_post_adapt"] = post_eq
                        post_adapt_equiv_checked = True
                    ap_all = res_ep["metrics"]["all"]["AP50"] * 100.0
                    d_all = (res_ep["metrics"]["all"]["AP50"] - frozen_metrics["all"]["AP50"]) * 100.0
                    ap_un = res_ep["metrics"]["unseen"]["AP50"] * 100.0
                    st = res_ep["adapt_stats"]
                    print(
                        f"  [Ep  {lv:15s} | {arm_name:18s}] all={ap_all:5.2f}% ({d_all:+6.2f}pp) "
                        f"unseen={ap_un:5.2f}% | upd={st['n_updated']}/{st['n_adapt_frames']} "
                        f"g_mean={st['g_eff_mean']:.4f} frozen_diff={res_ep['max_frozen_delta']:.1f}",
                        flush=True,
                    )

                # Continual across 4 orders (forward + 3 random permutations)
                seed_out["continual"][lv] = {}
                for oname, r_order in orders.items():
                    seed_out["continual"][lv][oname] = {}
                    for arm_name, ungated, anc in (
                        ("Ungated-TTA", True, args.anchor_lambda),
                        ("NoAnchor-TTA", False, 0.0),
                        ("DQE-Online-TTA-KD", False, args.anchor_lambda),
                    ):
                        res_ct = run_online_tta_continual(
                            student,
                            init_cls_sd,
                            verifier,
                            rec_splits,
                            r_order,
                            son_inputs,
                            cam_adapt_by_lv[lv],
                            adapt_son_cache,
                            tea_cache,
                            eval_by_rec,
                            subset_iids,
                            subset_cocos,
                            device,
                            ungated=ungated,
                            gate_thr=args.gate_thr,
                            anchor_lambda=anc,
                            lr=args.lr,
                            tau_z=args.tau_z,
                        )
                        seed_out["continual"][lv][oname][arm_name] = res_ct
                    if oname == "forward" or lv == "d0":
                        c_dqe = seed_out["continual"][lv][oname]["DQE-Online-TTA-KD"]
                        d_all = (c_dqe["metrics"]["all"]["AP50"] - frozen_metrics["all"]["AP50"]) * 100.0
                        d_seen = (c_dqe["metrics"]["seen"]["AP50"] - frozen_metrics["seen"]["AP50"]) * 100.0
                        print(
                            f"  [Con {lv:15s} | {oname:14s}] DQE all={c_dqe['metrics']['all']['AP50']*100:5.2f}% ({d_all:+6.2f}pp) "
                            f"seen={c_dqe['metrics']['seen']['AP50']*100:5.2f}% ({d_seen:+6.2f}pp)",
                            flush=True,
                        )

            del eval_by_rec, eval_info, adapt_son_cache, tea_cache, student, teacher, verifier
            torch.cuda.empty_cache()

            per_seed_runs[str(seed)] = seed_out
            write_json(out_dir / f"{base_type}_seed{seed}.json", seed_out)
            print(f"  -> Completed {base_type}-seed{seed} in {time.time() - t_seed:.1f}s", flush=True)

        summaries[base_type] = summarize_base_results(base_type, seeds, per_seed_runs, list(orders.keys()))
        all_runs[base_type] = per_seed_runs

    go_nogo = evaluate_go_nogo(summaries)
    master = {
        "protocol": "UXO-Wave6-DABLOG-Online-TTA-KD",
        "plan_doc": "experiment/plans/2026_12_18/step2_wave6_dablog_online_tta_kd.md",
        "deterministic": deterministic,
        "test_content_read": False,
        "new_test_read": False,
        "hyperparams": {
            "adapt_fraction": 0.4,
            "eval_fraction": 0.6,
            "gate_thr": args.gate_thr,
            "fg_obj_thr": args.fg_obj_thr,
            "anchor_lambda": args.anchor_lambda,
            "lr": args.lr,
            "tau_z": args.tau_z,
            "trainable_module": "sonar.bbox_head.multi_level_conv_cls",
            "trainable_params_per_model": 1161,
        },
        "recording_meta": splits["recording_meta"],
        "continual_orders": orders,
        "eval_subgroup_counts": {k: len(v) for k, v in subset_iids.items()},
        "equivalence_and_dinf_checks": equiv_checks,
        "summaries": summaries,
        "go_nogo": go_nogo,
        "elapsed_seconds": round(time.time() - t_start, 2),
    }
    write_json(out_dir / "wave6_summary.json", master)
    print("\n=== Wave 6 Go / No-Go Verdict ===", flush=True)
    print(json.dumps(go_nogo, indent=2, ensure_ascii=False), flush=True)
    print(f"\n[Wave6 DONE] Total elapsed: {time.time() - t_start:.1f}s -> {out_dir / 'wave6_summary.json'}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Wave 6: DQE-v2 Gated Online TTA-KD on Val1531")
    ap.add_argument("--base-type", type=str, default=None, choices=["sonaraug", "b0"])
    ap.add_argument("--base-types", nargs="+", default=["sonaraug", "b0"], choices=["sonaraug", "b0"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--adapt-level", type=str, default=None, choices=["d0", "ood_marine_snow", "ood_d5_veil"])
    ap.add_argument(
        "--adapt-levels",
        nargs="+",
        default=["d0", "ood_marine_snow", "ood_d5_veil"],
        choices=["d0", "ood_marine_snow", "ood_d5_veil"],
    )
    ap.add_argument("--gate-thr", type=float, default=0.35)
    ap.add_argument("--fg-obj-thr", type=float, default=0.25)
    ap.add_argument("--anchor-lambda", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tau-z", type=float, default=2.0)
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--preflight-only", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    parsed = parse_args()
    if parsed.preflight_only:
        run_preflight(parsed)
    else:
        run_full_suite(parsed)
