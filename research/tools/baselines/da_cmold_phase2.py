"""DA-CMOLD Phase 2: Upgraded Cross-Modal Privileged Distillation & 2x2 Attribution.

Strictly adheres to experiment/plans/da-cmold-phase2.md:
- Platform: frozen 6:2:2 paired release (Train2655 / Val885). Test885 is NEVER read.
- Original repo (/mnt/d/agent_workspace/水下/声呐目标检测) is strictly read-only.
- Single local GPU (RTX 5060 Ti), FP32, seed 0 first (supports --seed for multi-seed).

Key Phase 2 upgrades over Phase 1:
  1. OrderPreservingTADFHead (TADF-ClsOnly): refines ONLY class logits under g_cam;
     strictly leaves spatial sonar objectness logits untouched (max diff == 0.0).
  2. Path A (Sonar Floor Distillation): CMOLD objectness ranking MSE + Logit
     Standardization Z-score soft classification KL (CVPR 2024, tau_z=2.0) from
     frozen clear YOLOX-M camera teacher Bcam-M, avoiding tau=2 one-hot collapse.
  3. Path B (Privileged Feature Distillation): valid-sonar-masked, teacher-foreground-
     weighted multi-scale fused neck feature alignment (MSE + Cosine) + aligned
     Z-score class calibration from frozen fusion teacher (T-Clear or T-SameCap).
  4. Zero-training OOD severe turbidity / marine-snow / mud-occlusion stress test
     comparing Rule-Fixed / Rule-Hard / Rule-IQM / Rule-DCP vs M-Full (DQE).

Subcommands:
  selftest          Mandatory 4-part pre-flight verification -> selftest.json
  train-b1          Train B1 (50 ep pure sonar + Path A upgraded CMOLD KD)
  train-tclear      Train & freeze T-Clear (20 ep d0 clear fusion teacher, Bcam-M)
  train-flearn-v2   Train & freeze F-Learn-v2 / T-SameCap (20 ep no-Path-B fusion)
  train-student     Train M-Cap / M-Priv / M-Full (--arm m-cap|m-priv|m-full)
  eval-stress       Zero-training F-Rule-B1 (7 std + 3 OOD) & M-Full OOD stress test
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import blake2b, sha256
from io import StringIO
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from pycocotools.coco import COCO

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
ORIG_REPO = Path("/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill")
DATA_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"

COCO_S_CKPT = ROOT / "runs/recording-repartition-5890/assets/yolox_s_coco.pth"
B0_PHASE1_CKPT = ROOT / "runs/da-cmold-phase1/b0-sonar/raw_epoch_50.pth"
BCAM_DEG_CKPT = ROOT / "runs/da-cmold-phase1/bcam-deg/raw_epoch_50.pth"
BCAM_M_CKPT = ROOT / "runs/camera-teacher-train2655-val885/train/raw_epoch_50.pth"

EXPECTED_SHA_PREFIXES = {
    COCO_S_CKPT: "4592a793",
    B0_PHASE1_CKPT: "2c4fb40c",
    BCAM_DEG_CKPT: "8ed6f7c3",
    BCAM_M_CKPT: "4754fc17",
}

OUT_ROOT = ROOT / "runs/da-cmold-phase2"

sys.path.insert(0, str(ORIG_REPO))
sys.path.insert(0, str(ROOT / "tools/baselines"))
sys.path.insert(0, str(ROOT / "tools/analysis"))

from aodet.datasets.transforms.camera_degradation import (  # noqa: E402
    DegradationParams,
    apply_params,
    degrade_camera,
)
from da_cmold_models import (  # noqa: E402
    DegradationQualityEstimator,
    GatedGlobalFiLM,
    SingleStreamYOLOX,
    compute_physical_iqm_vec,
    register_mmdet,
    summarize_camera_head,
)
from run_da_cmold_phase1 import (  # noqa: E402
    DQE_TARGETS,
    FIELDS,
    LEVELS,
    TRAIN_FUSION_LEVELS,
    apply_rule_rescoring,
    build_sgd_yolox,
    coco_eval,
    cosine_lr,
    degrade_bgr,
    det_float,
    det_int,
    file_sha256,
    letterbox_bgr,
    load_paired_records,
    make_gt_instance,
    preds_to_coco,
    preload_image_bytes,
    read_bgr_cached,
    read_json,
    sample_weighted,
    set_seed,
    write_json,
    xywh_to_xyxy,
)

OOD_LEVELS = ("ood_d5_veil", "ood_marine_snow", "ood_mud_occlude")


# ---------------------------------------------------------------------------
# Checkpoint integrity & YOLOX-M camera teacher loader
# ---------------------------------------------------------------------------


def verify_frozen_ckpt(path: Path) -> str:
    assert path.exists(), f"Missing frozen checkpoint: {path}"
    digest = file_sha256(path)
    expected = EXPECTED_SHA_PREFIXES.get(path)
    if expected is not None:
        assert digest.startswith(expected), (
            f"SHA-256 mismatch for {path}: got {digest[:12]}, expected prefix {expected}"
        )
    return digest


def build_yolox_m_parts(num_classes: int = 3) -> Tuple[nn.Module, nn.Module, nn.Module]:
    """Build exact YOLOX-M CSPDarknet + YOLOXPAFPN + YOLOXHead matching Bcam-M."""
    register_mmdet()
    from mmengine.config import ConfigDict
    from mmdet.registry import MODELS

    backbone = MODELS.build(dict(
        type="CSPDarknet",
        deepen_factor=0.67,
        widen_factor=0.75,
        out_indices=(2, 3, 4),
    ))
    neck = MODELS.build(dict(
        type="YOLOXPAFPN",
        in_channels=[192, 384, 768],
        out_channels=192,
        num_csp_blocks=2,
    ))
    head = MODELS.build(dict(
        type="YOLOXHead",
        num_classes=num_classes,
        in_channels=192,
        feat_channels=192,
        train_cfg=ConfigDict(
            assigner=ConfigDict(
                type="SimOTAAssigner",
                center_radius=2.5,
                candidate_topk=10,
            )
        ),
        test_cfg=ConfigDict(
            score_thr=0.01,
            nms=ConfigDict(type="nms", iou_threshold=0.65),
            nms_pre=1000,
            max_per_img=100,
            min_bbox_size=0,
        ),
    ))
    head.init_weights()
    return backbone, neck, head


class SingleStreamYOLOXM(nn.Module):
    """Exact YOLOX-M detector for frozen 6:2:2 clear camera teacher Bcam-M."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.backbone, self.neck, self.bbox_head = build_yolox_m_parts(num_classes)
        self.num_classes = num_classes

    def load_from_bcam_m_ckpt(self, ckpt_path: Path) -> str:
        digest = verify_frozen_ckpt(ckpt_path)
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = raw.get("state_dict", raw)
        mapped: Dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k.startswith("camera_backbone."):
                mapped["backbone." + k[len("camera_backbone."):]] = v
            elif k.startswith("camera_neck."):
                mapped["neck." + k[len("camera_neck."):]] = v
            elif k.startswith("camera_head."):
                mapped["bbox_head." + k[len("camera_head."):]] = v
        res = self.load_state_dict(mapped, strict=True)
        assert not res.missing_keys and not res.unexpected_keys
        return digest

    def extract_feat(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        return self.neck(self.backbone(x))

    def forward_head(
        self, x: torch.Tensor
    ) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
        return self.bbox_head(self.extract_feat(x))


def load_frozen_bcam_m(device: torch.device) -> Tuple[SingleStreamYOLOXM, str]:
    cam_m = SingleStreamYOLOXM(num_classes=3)
    digest = cam_m.load_from_bcam_m_ckpt(BCAM_M_CKPT)
    cam_m.to(device)
    for p in cam_m.parameters():
        p.requires_grad = False
    cam_m.eval()
    return cam_m, digest


# ---------------------------------------------------------------------------
# Phase 2 Model: Order-Preserving TADF (Pure Class Residual) + Global-FiLM + DQE
# ---------------------------------------------------------------------------


class OrderPreservingTADFHead(nn.Module):
    """Module 3 (Phase 2): Pure Class Order-Preserving Residual TADF Head.

    Fixes the Phase 1 finding where modifying spatial objectness logits with
    coordinate-free camera evidence perturbed adjacent high-IoU NMS ranking
    (d0 AP75 -1.51 pts).

    - Reads [c_s, p_s, o_s, sig_o, cam_evid, cam_max_obj, agree] at each cell.
    - Refines ONLY class logits: fused_cls = c_s + g_cam * dc.
    - Strictly preserves spatial objectness logits: fused_obj == son_obj_scores
      identically (exact 0.0 difference at every cell and turbidity level).
    - Zero-initialized output conv ensures exact identity at epoch 0 & g_cam=0.
    """

    def __init__(self, num_classes: int = 3, hidden_dim: int = 32):
        super().__init__()
        self.num_classes = num_classes
        in_dim = 3 * num_classes + 4
        self.mlp = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.SiLU(inplace=True),
        )
        self.out_conv = nn.Conv2d(hidden_dim, num_classes, kernel_size=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(
        self,
        son_cls_scores: Sequence[torch.Tensor],
        son_obj_scores: Sequence[torch.Tensor],
        cam_evid: torch.Tensor,
        cam_max_obj: torch.Tensor,
        gate: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        B = gate.shape[0]
        g = gate[:, None, None, None]  # [B, 1, 1, 1]
        fused_cls: List[torch.Tensor] = []
        # Spatial objectness is NEVER modified!
        fused_obj: List[torch.Tensor] = [o_s for o_s in son_obj_scores]

        for c_s, o_s in zip(son_cls_scores, son_obj_scores):
            H, W = c_s.shape[2], c_s.shape[3]
            p_s = F.softmax(c_s, dim=1)
            sig_o = torch.sigmoid(o_s)
            e_map = cam_evid[:, :, None, None].expand(B, self.num_classes, H, W)
            co_map = cam_max_obj[:, None, None, None].expand(B, 1, H, W)
            agree = (p_s * e_map).sum(dim=1, keepdim=True)

            inp = torch.cat([c_s, p_s, o_s, sig_o, e_map, co_map, agree], dim=1)
            dc = self.out_conv(self.mlp(inp))
            fused_cls.append(c_s + g * dc)

        return fused_cls, fused_obj


class DACMOLDPhase2Model(nn.Module):
    """Unified DA-CMOLD Phase 2 Dual-Stream Detector.

    Supports:
      - T-Clear teacher: camera_arch='m', always_clear=True (Bcam-M 25M, g_cam=1 on d0)
      - F-Learn-v2 / T-SameCap / M-Cap / M-Priv / M-Full students:
        camera_arch='s', always_clear=False (Bcam-deg 9M + DQE + Global-FiLM + TADF-ClsOnly)
    """

    def __init__(
        self,
        camera_arch: str = "s",
        always_clear: bool = False,
        num_classes: int = 3,
    ):
        super().__init__()
        if camera_arch not in ("s", "m"):
            raise ValueError(f"camera_arch must be 's' or 'm', got {camera_arch!r}")
        self.camera_arch = camera_arch
        self.always_clear = always_clear
        self.num_classes = num_classes
        cam_ch = 192 if camera_arch == "m" else 128

        self.sonar = SingleStreamYOLOX(num_classes=num_classes)
        self.camera: nn.Module = (
            SingleStreamYOLOXM(num_classes=num_classes)
            if camera_arch == "m"
            else SingleStreamYOLOX(num_classes=num_classes)
        )
        self.dqe = (
            None
            if always_clear
            else DegradationQualityEstimator(neck_channels=cam_ch, num_levels=3)
        )
        self.film = GatedGlobalFiLM(cam_channels=cam_ch, son_channels=128, num_levels=3)
        self.tadf = OrderPreservingTADFHead(num_classes=num_classes, hidden_dim=32)

    def load_branches(self, sonar_ckpt: Path, camera_ckpt: Path) -> None:
        s_sd = torch.load(str(sonar_ckpt), map_location="cpu", weights_only=False)
        self.sonar.load_state_dict(s_sd.get("state_dict", s_sd), strict=True)
        if self.camera_arch == "m":
            assert isinstance(self.camera, SingleStreamYOLOXM)
            self.camera.load_from_bcam_m_ckpt(camera_ckpt)
        else:
            c_sd = torch.load(str(camera_ckpt), map_location="cpu", weights_only=False)
            self.camera.load_state_dict(c_sd.get("state_dict", c_sd), strict=True)

    def configure_trainable(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        """Freeze camera & sonar backbone; train fusion modules (1x) + sonar neck/head (0.1x)."""
        for p in self.camera.parameters():
            p.requires_grad = False
        self.camera.eval()

        for p in self.sonar.backbone.parameters():
            p.requires_grad = False
        self.sonar.backbone.eval()

        fusion_params: List[nn.Parameter] = []
        if self.dqe is not None:
            for p in self.dqe.parameters():
                p.requires_grad = True
                fusion_params.append(p)
        for p in self.film.parameters():
            p.requires_grad = True
            fusion_params.append(p)
        for p in self.tadf.parameters():
            p.requires_grad = True
            fusion_params.append(p)

        sonar_lowlr_params: List[nn.Parameter] = []
        for p in self.sonar.neck.parameters():
            p.requires_grad = True
            sonar_lowlr_params.append(p)
        for p in self.sonar.bbox_head.parameters():
            p.requires_grad = True
            sonar_lowlr_params.append(p)

        return fusion_params, sonar_lowlr_params

    def freeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def set_train_modes(self) -> None:
        self.train()
        self.camera.eval()
        self.sonar.backbone.eval()

    def forward_detailed(
        self,
        sonar_imgs: torch.Tensor,
        cam_imgs: Optional[torch.Tensor],
        cam_iqm: torch.Tensor,
        cam_valid_hw: Sequence[Tuple[int, int]],
        camera_valid: Optional[torch.Tensor] = None,
        sonar_cls_drop_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        B = sonar_imgs.shape[0]
        device = sonar_imgs.device

        with torch.no_grad():
            son_bb = self.sonar.backbone(sonar_imgs)
        son_feats = list(self.sonar.neck(son_bb))

        if cam_imgs is None:
            gate = torch.zeros(B, device=device, dtype=sonar_imgs.dtype)
            son_cls, son_bbox, son_obj = self.sonar.bbox_head(son_feats)
            outs = (list(son_cls), list(son_bbox), list(son_obj))
            return {
                "son_feats": son_feats,
                "mod_son_feats": son_feats,
                "raw_head_outs": outs,
                "fused_outs": outs,
                "gate": gate,
            }

        cam_img_max = cam_imgs.amax(dim=(1, 2, 3))
        with torch.no_grad():
            cam_feats = self.camera.extract_feat(cam_imgs)
            cam_cls, _, cam_obj = self.camera.bbox_head(cam_feats)
            cam_evid, cam_conf = summarize_camera_head(cam_cls, cam_obj, cam_valid_hw)

        if self.always_clear:
            gate = torch.ones(B, device=device, dtype=sonar_imgs.dtype)
            if camera_valid is not None:
                gate = gate * camera_valid.to(gate.dtype)
            gate = gate * (cam_img_max > 1e-6).to(gate.dtype)
        else:
            assert self.dqe is not None
            gate = self.dqe(
                cam_feats=cam_feats,
                iqm_vec=cam_iqm,
                cam_conf=cam_conf,
                camera_valid=camera_valid,
                cam_img_max=cam_img_max,
            )

        mod_son_feats = self.film(cam_feats, son_feats, gate)
        son_cls, son_bbox, son_obj = self.sonar.bbox_head(mod_son_feats)

        # Training-only symmetric sonar class attenuation before TADF-ClsOnly
        # (never modifies sonar pixels or objectness!)
        if sonar_cls_drop_mask is not None and self.training:
            scale = (1.0 - 0.75 * sonar_cls_drop_mask)[:, None, None, None]
            son_cls_in = [c * scale for c in son_cls]
        else:
            son_cls_in = list(son_cls)

        fused_cls, fused_obj = self.tadf(
            son_cls_scores=son_cls_in,
            son_obj_scores=son_obj,
            cam_evid=cam_evid,
            cam_max_obj=cam_conf[:, 0],
            gate=gate,
        )
        return {
            "son_feats": son_feats,
            "mod_son_feats": mod_son_feats,
            "raw_head_outs": (list(son_cls), list(son_bbox), list(son_obj)),
            "fused_outs": (fused_cls, list(son_bbox), fused_obj),
            "gate": gate,
        }

    @torch.no_grad()
    def predict(
        self,
        sonar_imgs: torch.Tensor,
        cam_imgs: Optional[torch.Tensor],
        cam_iqm: torch.Tensor,
        cam_valid_hw: Sequence[Tuple[int, int]],
        batch_sonar_metas: List[Dict[str, Any]],
        camera_valid: Optional[torch.Tensor] = None,
        rescale: bool = True,
    ) -> Tuple[List[Any], torch.Tensor]:
        out = self.forward_detailed(
            sonar_imgs=sonar_imgs,
            cam_imgs=cam_imgs,
            cam_iqm=cam_iqm,
            cam_valid_hw=cam_valid_hw,
            camera_valid=camera_valid,
            sonar_cls_drop_mask=None,
        )
        preds = self.sonar.bbox_head.predict_by_feat(
            *out["fused_outs"], batch_img_metas=batch_sonar_metas, rescale=rescale
        )
        return preds, out["gate"]


# ---------------------------------------------------------------------------
# Path A (Upgraded CMOLD: Objectness Ranking + Z-Score De-saturated Cls KL)
# & Path B (Privileged Multi-Scale Fused Feature + Aligned Z-Score Response KD)
# ---------------------------------------------------------------------------


def standardize_logits(z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-candidate Z-score logit standardization (Sun et al., CVPR 2024)."""
    mean = z.mean(dim=-1, keepdim=True)
    std = z.std(dim=-1, unbiased=False, keepdim=True).clamp_min(eps)
    return (z - mean) / std


def select_confident_ranked(
    cls_scores: Sequence[torch.Tensor],
    obj_scores: Sequence[torch.Tensor],
    valid_hw: Sequence[Tuple[int, int]],
    min_obj: float = 0.10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select all valid-region cells with sigmoid(obj) >= min_obj, sorted desc.

    Matches rank_kd_runtime.select_confident exactly (same stride centers & stable sort).
    Returns:
      ranked_obj: [B, W] raw objectness logits
      ranked_cls: [B, W, C] raw class logits
      counts:     [B] int64 number of valid confident cells
    """
    B = obj_scores[0].shape[0]
    C = cls_scores[0].shape[1]
    device = obj_scores[0].device
    strides = (8, 16, 32)

    flat_obj = torch.cat([o.flatten(1) for o in obj_scores], dim=1)  # [B, N]
    flat_cls = torch.cat([c.flatten(2) for c in cls_scores], dim=2).transpose(1, 2)  # [B, N, C]

    # Build valid-region mask across FPN levels
    centers_list = []
    for o, s in zip(obj_scores, strides):
        H, W = o.shape[2], o.shape[3]
        ys = (torch.arange(H, device=device, dtype=flat_obj.dtype) + 0.5) * s
        xs = (torch.arange(W, device=device, dtype=flat_obj.dtype) + 0.5) * s
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        centers_list.append(torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1))
    centers = torch.cat(centers_list, dim=0)  # [N, 2] as (y, x)
    hw = flat_obj.new_tensor(valid_hw)  # [B, 2] as (vh, vw)
    valid = (centers[None, :, :] < hw[:, None, :]).all(dim=-1)  # [B, N]

    probs = flat_obj.detach().sigmoid()
    keep = valid & (probs >= min_obj)
    counts = keep.sum(dim=1)
    width = max(1, int(counts.max().item()))
    idx = probs.masked_fill(~keep, -float("inf")).argsort(dim=1, descending=True, stable=True)[:, :width]
    ranked_obj = flat_obj.gather(1, idx)
    ranked_cls = flat_cls.gather(1, idx[..., None].expand(-1, -1, C))
    return ranked_obj, ranked_cls, counts


def compute_path_a_cmold_loss(
    stu_cls: Sequence[torch.Tensor],
    stu_obj: Sequence[torch.Tensor],
    stu_valid_hw: Sequence[Tuple[int, int]],
    tea_ranked: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    alpha_obj: float = 0.5,
    beta_cls: float = 0.05,
    tau_z: float = 2.0,
    min_obj: float = 0.10,
) -> Dict[str, torch.Tensor]:
    """Path A: CMOLD Objectness ranking MSE + Z-score de-saturated soft cls KL."""
    so, sc, sn = select_confident_ranked(stu_cls, stu_obj, stu_valid_hw, min_obj=min_obj)
    to, tc, tn = tea_ranked
    to = to.detach()
    tc = tc.detach()

    width = min(so.shape[1], to.shape[1])
    counts = torch.minimum(sn, tn)
    matched = torch.arange(width, device=so.device)[None, :] < counts[:, None]
    denom = counts.clamp_min(1).to(so.dtype)

    obj_err = (so[:, :width].sigmoid() - to[:, :width].sigmoid()).square()
    loss_obj = alpha_obj * (obj_err.masked_fill(~matched, 0.0).sum(dim=1) / denom).mean()

    if beta_cls > 0.0:
        zs = standardize_logits(sc[:, :width]) / tau_z
        zt = standardize_logits(tc[:, :width]) / tau_z
        kl = F.kl_div(
            F.log_softmax(zs, dim=-1),
            F.softmax(zt, dim=-1),
            reduction="none",
        ).sum(dim=-1)
        loss_cls = (beta_cls * (tau_z ** 2)) * (kl.masked_fill(~matched, 0.0).sum(dim=1) / denom).mean()
    else:
        loss_cls = so.new_zeros(())

    return {
        "kd/loss_obj": loss_obj,
        "kd/loss_cls_zscore": loss_cls,
        "kd/mean_pairs": counts.float().mean(),
        "kd/active_frac": (counts > 0).float().mean(),
        "kd/stu_cands": sn.float().mean(),
        "kd/tea_cands": tn.float().mean(),
    }


def compute_path_b_privileged_loss(
    stu_feats: Sequence[torch.Tensor],
    tea_feats: Sequence[torch.Tensor],
    stu_fused_cls: Sequence[torch.Tensor],
    tea_fused_cls: Sequence[torch.Tensor],
    tea_obj: Sequence[torch.Tensor],
    son_valid_hw: Sequence[Tuple[int, int]],
    w_feat: float = 0.5,
    w_cos: float = 0.5,
    w_resp_cls: float = 0.10,
    tau_z: float = 2.0,
    fg_obj_thr: float = 0.10,
) -> Dict[str, torch.Tensor]:
    """Path B: Privileged multi-scale fused neck feature alignment + Z-score cls calibration.

    - Masks out right/bottom letterbox padding (~71% of 640x640 sonar canvas).
    - Foreground-weights valid sonar cells by 1 + 4 * sigmoid(tea_obj).
    - Completely bypasses softmax saturation via continuous MSE + Cosine alignment
      plus Z-score standardized class KL on teacher foreground cells.
    """
    device = stu_feats[0].device
    dtype = stu_feats[0].dtype
    B = stu_feats[0].shape[0]
    strides = (8, 16, 32)
    hw_t = torch.tensor(son_valid_hw, device=device, dtype=dtype)  # [B, 2]

    mse_acc = torch.zeros((), device=device, dtype=dtype)
    cos_acc = torch.zeros((), device=device, dtype=dtype)
    resp_kl_sum = torch.zeros((), device=device, dtype=dtype)
    resp_fg_count = torch.zeros((), device=device, dtype=dtype)

    for fs, ft, cs, ct, ot, s in zip(
        stu_feats, tea_feats, stu_fused_cls, tea_fused_cls, tea_obj, strides
    ):
        ft = ft.detach()
        ct = ct.detach()
        ot = ot.detach()
        H, W = fs.shape[2], fs.shape[3]
        ys = (torch.arange(H, device=device, dtype=dtype) + 0.5) * s
        xs = (torch.arange(W, device=device, dtype=dtype) + 0.5) * s
        valid_y = ys[None, :, None] < hw_t[:, 0:1, None]  # [B, H, 1]
        valid_x = xs[None, None, :] < hw_t[:, 1:2, None]  # [B, 1, W]
        valid = (valid_y & valid_x).unsqueeze(1).to(dtype)  # [B, 1, H, W]

        sig_ot = torch.sigmoid(ot)  # [B, 1, H, W]
        w_map = valid * (1.0 + 4.0 * sig_ot)
        w_norm = w_map / w_map.sum(dim=(2, 3), keepdim=True).clamp_min(1e-6)

        mse_map = (fs - ft).square().mean(dim=1, keepdim=True)
        cos_map = 1.0 - F.cosine_similarity(fs, ft, dim=1, eps=1e-6).unsqueeze(1)
        mse_acc = mse_acc + (w_norm * mse_map).sum(dim=(2, 3)).mean()
        cos_acc = cos_acc + (w_norm * cos_map).sum(dim=(2, 3)).mean()

        # Spatially aligned Z-score class calibration on teacher foreground cells
        fg_mask = (valid > 0.5) & (sig_ot >= fg_obj_thr)  # [B, 1, H, W]
        n_fg = fg_mask.sum()
        if n_fg.item() > 0:
            idx = fg_mask.squeeze(1)  # [B, H, W]
            cs_fg = cs.permute(0, 2, 3, 1)[idx]  # [N_fg, C]
            ct_fg = ct.permute(0, 2, 3, 1)[idx]  # [N_fg, C]
            zs = standardize_logits(cs_fg) / tau_z
            zt = standardize_logits(ct_fg) / tau_z
            kl_fg = F.kl_div(
                F.log_softmax(zs, dim=-1),
                F.softmax(zt, dim=-1),
                reduction="none",
            ).sum(dim=-1)
            resp_kl_sum = resp_kl_sum + kl_fg.sum()
            resp_fg_count = resp_fg_count + n_fg.to(dtype)

    n_lv = float(len(stu_feats))
    loss_mse = mse_acc / n_lv
    loss_cos = cos_acc / n_lv
    if resp_fg_count.item() > 0:
        loss_resp = (tau_z ** 2) * (resp_kl_sum / resp_fg_count.clamp_min(1.0))
    else:
        loss_resp = torch.zeros((), device=device, dtype=dtype)

    total = w_feat * (loss_mse + w_cos * loss_cos) + w_resp_cls * loss_resp
    return {
        "priv/loss_total": total,
        "priv/loss_feat_mse": loss_mse,
        "priv/loss_feat_cos": loss_cos,
        "priv/loss_resp_cls": loss_resp,
        "priv/fg_cells": resp_fg_count / float(B),
    }


# ---------------------------------------------------------------------------
# OOD Severe Turbidity / Camera-Failure Stress Degradation (Zero Extra Training)
# ---------------------------------------------------------------------------


def degrade_ood_bgr(img_bgr: np.ndarray, sample_id: str, ood_level: str, seed: int = 0) -> np.ndarray:
    """Deterministic physical OOD severe camera-failure stress transforms (Val885)."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    sid_crc = zlib.crc32(sample_id.encode("utf-8"))
    lvl_idx = OOD_LEVELS.index(ood_level) + 101
    rng = np.random.default_rng(np.random.SeedSequence([sid_crc, lvl_idx, int(seed)]))

    if ood_level == "ood_d5_veil":
        # Extrapolated beyond d4: severe attenuation, heavy scatter veil, strong blur
        j = lambda v: float(v * rng.uniform(0.92, 1.08))
        beta_k = j(0.30)
        beta = (beta_k * 4.0, beta_k * 1.6, beta_k * 0.8)
        veil_a = j(1.00)
        veil = tuple(float(np.clip(veil_a * c, 0.0, 1.0)) for c in (0.10, 0.28, 0.40))
        p = DegradationParams(
            level="ood_d5_veil",
            range_m=j(3.0),
            c_light=j(0.45),
            beta_rgb=beta,
            veil_rgb=veil,
            sigma_blur=j(8.0),
        )
        out_f = apply_params(rgb, p)
        out_rgb = np.clip(out_f * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

    if ood_level == "ood_marine_snow":
        # d4 turbidity + high-ISO sensor noise (std=35) + 2% bright marine-snow backscatter
        d4_rgb = degrade_camera(rgb, sample_id=sample_id, level="d4", seed=seed).astype(np.float32)
        noise = rng.normal(0.0, 35.0, size=d4_rgb.shape).astype(np.float32)
        noisy = np.clip(d4_rgb + noise, 0.0, 255.0)
        h, w = noisy.shape[:2]
        mask = rng.random((h, w)) < 0.020
        if mask.any():
            n_pts = int(mask.sum())
            bright = rng.uniform(210.0, 255.0, size=(n_pts, 1)).astype(np.float32)
            # Slightly blue-green tinted backscatter particles
            tint = np.array([0.85, 0.96, 1.00], dtype=np.float32)[None, :]
            noisy[mask] = np.clip(bright * tint, 0.0, 255.0)
        out_rgb = noisy.astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

    if ood_level == "ood_mud_occlude":
        # Severe dark mud haze + extreme defocus blur (sigma=14) + partial lens fouling blotches
        J = rgb.astype(np.float32) / 255.0
        t = np.array([0.04, 0.08, 0.10], dtype=np.float32)[None, None, :]
        A = np.array([0.14, 0.18, 0.16], dtype=np.float32)[None, None, :]
        I = np.clip(J * t + A * (1.0 - t), 0.0, 1.0)
        I8 = (I * 255.0 + 0.5).astype(np.uint8)
        I8 = cv2.GaussianBlur(I8, ksize=(0, 0), sigmaX=14.0)
        # Add 3 deterministic soft dark mud blotches (keeps frame non-zero!)
        h, w = I8.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        att = np.ones((h, w), dtype=np.float32)
        for _ in range(3):
            cy = float(rng.uniform(0.15 * h, 0.85 * h))
            cx = float(rng.uniform(0.15 * w, 0.85 * w))
            rad = float(rng.uniform(0.15, 0.30) * min(h, w))
            dist2 = ((yy - cy) ** 2 + (xx - cx) ** 2) / max(rad * rad, 1.0)
            att *= (1.0 - 0.65 * np.exp(-0.5 * dist2))
        out_rgb = np.clip(I8.astype(np.float32) * att[:, :, None], 1.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

    raise ValueError(f"Unknown OOD level {ood_level!r}")


def degrade_any_bgr(img_bgr: np.ndarray, sample_id: str, level: str, seed: int = 0) -> np.ndarray:
    if level in OOD_LEVELS:
        return degrade_ood_bgr(img_bgr, sample_id=sample_id, ood_level=level, seed=seed)
    return degrade_bgr(img_bgr, sample_id=sample_id, level=level, seed=seed)


# ---------------------------------------------------------------------------
# Datasets for Phase 2 (B1 sonar KD & Paired Clear/Degraded Dual-Stream)
# ---------------------------------------------------------------------------


class SonarWithCleanCamDataset(Dataset):
    """Dataset for B1 (pure sonar + Path A KD from frozen Bcam-M on clean d0).

    Uses the EXACT same sonar flip tag & preprocessing as Phase 1 B0!
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        seed: int = 0,
        use_flip: bool = True,
        img_cache: Optional[Dict[str, bytes]] = None,
        return_cam_img: bool = True,
    ):
        self.records = records
        self.seed = seed
        self.use_flip = use_flip
        self.img_cache = img_cache
        self.return_cam_img = return_cam_img
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        sid = rec["sample_id"]
        son_bgr = read_bgr_cached(rec["sonar_path"], self.img_cache)
        son_oh, son_ow = son_bgr.shape[:2]
        son_xyxy = xywh_to_xyxy(rec["sonar_bbox_xywh"])
        son_pad, sr, snh, snw = letterbox_bgr(son_bgr, 640)
        son_xyxy = son_xyxy * sr

        if self.use_flip:
            tag = f"sonar-horizontal:{self.seed}:{self.epoch}:{sid}"
            if blake2b(tag.encode("utf-8"), digest_size=8).digest()[0] < 128:
                son_pad[:snh, :snw] = son_pad[:snh, :snw, :][:, ::-1, :].copy()
                x1, x2 = son_xyxy[0, 0], son_xyxy[0, 2]
                son_xyxy[0, 0] = snw - x2
                son_xyxy[0, 2] = snw - x1

        item: Dict[str, Any] = {
            "son_img": torch.from_numpy(son_pad).permute(2, 0, 1).float(),
            "xyxy": son_xyxy,
            "label": rec["label"],
            "sample_id": sid,
            "son_meta": {
                "img_shape": (snh, snw),
                "ori_shape": (son_oh, son_ow),
                "pad_shape": (640, 640),
                "scale_factor": (sr, sr),
                "image_id": rec["image_id"],
                "sample_id": sid,
            },
        }
        if self.return_cam_img:
            cam_bgr = read_bgr_cached(rec["camera_path"], self.img_cache)
            cam_pad, _, cnh, cnw = letterbox_bgr(cam_bgr, 640)
            item["cam_img_d0"] = torch.from_numpy(cam_pad).permute(2, 0, 1).float()
            item["cam_valid_hw"] = (cnh, cnw)
        return item


def collate_b1(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {
        "son_imgs": torch.stack([b["son_img"] for b in batch], dim=0),
        "xyxys": [b["xyxy"] for b in batch],
        "labels": [b["label"] for b in batch],
        "sample_ids": [b["sample_id"] for b in batch],
        "son_metas": [b["son_meta"] for b in batch],
    }
    if "cam_img_d0" in batch[0]:
        out["cam_imgs_d0"] = torch.stack([b["cam_img_d0"] for b in batch], dim=0)
        out["cam_valid_hw"] = [b["cam_valid_hw"] for b in batch]
    return out


class PairedPhase2Dataset(Dataset):
    """Paired dataset returning BOTH degraded student camera AND clean d0 teacher camera.

    Key Phase 2 improvements:
      - Zero pixel-level sonar speckle noise (fixes Phase 1 dinf -0.31 drift).
      - Teacher & student share the EXACT SAME sonar image and flip state, ensuring
        1-to-1 spatial grid alignment for Path B multi-scale feature distillation.
      - Supports standard 7 levels (d0..d4, dinf, cast) AND 3 OOD stress levels.
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        train: bool,
        seed: int = 0,
        fixed_level: str = "d0",
        always_clear: bool = False,
        return_d0_pair: bool = False,
        son_cls_drop_prob: float = 0.30,
        img_cache: Optional[Dict[str, bytes]] = None,
    ):
        self.records = records
        self.train = train
        self.seed = seed
        self.fixed_level = fixed_level
        self.always_clear = always_clear
        self.return_d0_pair = return_d0_pair
        self.son_cls_drop_prob = son_cls_drop_prob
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
        son_xyxy = xywh_to_xyxy(rec["sonar_bbox_xywh"])

        if self.train:
            if self.always_clear:
                level = "d0"
                cam_valid = True
                dseed = 0
            else:
                u = det_float(f"p2-fusion-lvl:{self.seed}:{self.epoch}:{sid}")
                level = sample_weighted(u, TRAIN_FUSION_LEVELS)
                cam_valid = not (
                    level == "dinf"
                    or det_float(f"p2-fusion-drop:{self.seed}:{self.epoch}:{sid}") < 0.111
                )
                if not cam_valid:
                    level = "dinf"
                dseed = det_int(f"p2-fusion-dseed:{self.seed}:{self.epoch}:{sid}")
        else:
            level = self.fixed_level
            cam_valid = (level != "dinf")
            dseed = 0

        cam_deg = degrade_any_bgr(cam_bgr_d0, sample_id=sid, level=level, seed=dseed)
        iqm_deg = compute_physical_iqm_vec(cam_deg) if cam_valid else np.zeros(6, dtype=np.float32)

        son_cls_drop = 0.0
        if self.train and cam_valid and level in ("d0", "cast", "d1", "d2", "d3"):
            if det_float(f"p2-son-drop:{self.seed}:{self.epoch}:{sid}") < self.son_cls_drop_prob:
                son_cls_drop = 1.0

        son_pad, sr, snh, snw = letterbox_bgr(son_bgr, 640)
        cam_pad, _, cnh, cnw = letterbox_bgr(cam_deg, 640)
        son_xyxy = son_xyxy * sr

        cam_flip = False
        if self.train:
            if blake2b(f"sonar-horizontal:{self.seed}:{self.epoch}:{sid}".encode(), digest_size=8).digest()[0] < 128:
                son_pad[:snh, :snw] = son_pad[:snh, :snw, :][:, ::-1, :].copy()
                x1, x2 = son_xyxy[0, 0], son_xyxy[0, 2]
                son_xyxy[0, 0] = snw - x2
                son_xyxy[0, 2] = snw - x1
            if cam_valid and blake2b(f"cam-horizontal:{self.seed}:{self.epoch}:{sid}".encode(), digest_size=8).digest()[0] < 128:
                cam_pad[:cnh, :cnw] = cam_pad[:cnh, :cnw, :][:, ::-1, :].copy()
                cam_flip = True

        son_meta = {
            "img_shape": (snh, snw),
            "ori_shape": (son_oh, son_ow),
            "pad_shape": (640, 640),
            "scale_factor": (sr, sr),
            "image_id": rec["image_id"],
            "sample_id": sid,
            "level": level,
        }
        item: Dict[str, Any] = {
            "son_img": torch.from_numpy(son_pad).permute(2, 0, 1).float(),
            "cam_img": torch.from_numpy(cam_pad).permute(2, 0, 1).float(),
            "iqm_vec": torch.from_numpy(iqm_deg).float(),
            "cam_valid_hw": (cnh, cnw),
            "cam_valid": float(cam_valid),
            "dqe_target": float(DQE_TARGETS.get(level, 0.0)),
            "son_cls_drop": float(son_cls_drop),
            "xyxy": son_xyxy,
            "label": rec["label"],
            "son_meta": son_meta,
            "sample_id": sid,
            "level": level,
        }
        if self.return_d0_pair:
            cam_d0_pad, _, d0_nh, d0_nw = letterbox_bgr(cam_bgr_d0, 640)
            if cam_flip:
                cam_d0_pad[:d0_nh, :d0_nw] = cam_d0_pad[:d0_nh, :d0_nw, :][:, ::-1, :].copy()
            iqm_d0 = compute_physical_iqm_vec(cam_bgr_d0)
            item["cam_img_d0"] = torch.from_numpy(cam_d0_pad).permute(2, 0, 1).float()
            item["iqm_vec_d0"] = torch.from_numpy(iqm_d0).float()
        return item


def collate_paired_p2(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "son_imgs": torch.stack([b["son_img"] for b in batch], dim=0),
        "cam_imgs": torch.stack([b["cam_img"] for b in batch], dim=0),
        "iqm_vecs": torch.stack([b["iqm_vec"] for b in batch], dim=0),
        "cam_valid_hw": [b["cam_valid_hw"] for b in batch],
        "cam_valid": torch.tensor([b["cam_valid"] for b in batch], dtype=torch.float32),
        "dqe_target": torch.tensor([b["dqe_target"] for b in batch], dtype=torch.float32),
        "son_cls_drop": torch.tensor([b["son_cls_drop"] for b in batch], dtype=torch.float32),
        "xyxys": [b["xyxy"] for b in batch],
        "labels": [b["label"] for b in batch],
        "son_metas": [b["son_meta"] for b in batch],
        "sample_ids": [b["sample_id"] for b in batch],
        "levels": [b["level"] for b in batch],
    }
    if "cam_img_d0" in batch[0]:
        out["cam_imgs_d0"] = torch.stack([b["cam_img_d0"] for b in batch], dim=0)
        out["iqm_vecs_d0"] = torch.stack([b["iqm_vec_d0"] for b in batch], dim=0)
    return out


# ---------------------------------------------------------------------------
# Pre-extract deterministic Bcam-M (d0) teacher ranked responses for Path A
# ---------------------------------------------------------------------------


@torch.no_grad()
def precompute_bcam_m_ranked_cache(
    cam_m: SingleStreamYOLOXM,
    records: List[Dict[str, Any]],
    device: torch.device,
    min_obj: float = 0.10,
    batch_size: int = 16,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, int]]:
    """Precompute deterministic Bcam-M d0 top-K (obj, cls, count) on Train2655.

    Exact bit-for-bit match to live eval forward on unflipped d0 images; eliminates
    redundant Bcam-M forward passes across 50 epochs of B1 and 20 epochs of M-Full.
    """
    cam_m.eval()
    cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, int]] = {}
    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        imgs, hws = [], []
        for rec in chunk:
            bgr = cv2.imread(rec["camera_path"], cv2.IMREAD_COLOR)
            pad, _, nh, nw = letterbox_bgr(bgr, 640)
            imgs.append(torch.from_numpy(pad).permute(2, 0, 1).float())
            hws.append((nh, nw))
        x = torch.stack(imgs, dim=0).to(device, non_blocking=True)
        cls_scores, _, obj_scores = cam_m.forward_head(x)
        ro, rc, cnt = select_confident_ranked(cls_scores, obj_scores, hws, min_obj=min_obj)
        for i, rec in enumerate(chunk):
            c = int(cnt[i].item())
            k = max(1, c)
            cache[rec["sample_id"]] = (
                ro[i, :k].detach().cpu().clone(),
                rc[i, :k].detach().cpu().clone(),
                c,
            )
    return cache


def pack_cached_teacher_ranked(
    sample_ids: Sequence[str],
    cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(sample_ids)
    items = [cache[sid] for sid in sample_ids]
    max_k = max(max(1, c) for _, _, c in items)
    C = items[0][1].shape[-1]
    to = torch.zeros((B, max_k), dtype=torch.float32)
    tc = torch.zeros((B, max_k, C), dtype=torch.float32)
    tn = torch.zeros((B,), dtype=torch.long)
    for i, (o_i, c_i, n_i) in enumerate(items):
        k = o_i.shape[0]
        to[i, :k] = o_i
        tc[i, :k] = c_i
        tn[i] = n_i
    return to.to(device, non_blocking=True), tc.to(device, non_blocking=True), tn.to(device, non_blocking=True)


# ---------------------------------------------------------------------------
# Evaluation & Latency Benchmark Utilities
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_sonar_only(
    model: SingleStreamYOLOX,
    val_recs: List[Dict[str, Any]],
    son_coco: COCO,
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    model.eval()
    ds = SonarWithCleanCamDataset(val_recs, seed=0, use_flip=False, return_cam_img=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_b1)
    preds: List[Dict[str, Any]] = []
    for batch in dl:
        son_imgs = batch["son_imgs"].to(device, non_blocking=True)
        outs = model.predict(son_imgs, batch["son_metas"], rescale=True)
        preds.extend(preds_to_coco(outs, [m["image_id"] for m in batch["son_metas"]]))
    return coco_eval(son_coco, preds), preds


@torch.no_grad()
def evaluate_dual_stream_levels(
    model: DACMOLDPhase2Model,
    val_recs: List[Dict[str, Any]],
    son_coco: COCO,
    device: torch.device,
    levels: Sequence[str] = LEVELS,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    model.eval()
    sweep: Dict[str, Any] = {}
    for lv in levels:
        ds = PairedPhase2Dataset(
            val_recs, train=False, fixed_level=lv, always_clear=False, return_d0_pair=False
        )
        dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_paired_p2)
        preds: List[Dict[str, Any]] = []
        gates: List[float] = []
        for batch in dl:
            son_imgs = batch["son_imgs"].to(device, non_blocking=True)
            cam_imgs = batch["cam_imgs"].to(device, non_blocking=True)
            iqm_vecs = batch["iqm_vecs"].to(device, non_blocking=True)
            cam_valid = batch["cam_valid"].to(device, non_blocking=True)
            outs, g = model.predict(
                son_imgs, cam_imgs, iqm_vecs, batch["cam_valid_hw"],
                batch["son_metas"], camera_valid=cam_valid, rescale=True,
            )
            preds.extend(preds_to_coco(outs, [m["image_id"] for m in batch["son_metas"]]))
            gates.extend(g.detach().cpu().tolist())
        m = coco_eval(son_coco, preds)
        sweep[lv] = {
            **m,
            "gate_mean": float(np.mean(gates)),
            "gate_std": float(np.std(gates)),
        }
        if out_dir is not None:
            write_json(out_dir / f"val885_{lv}_predictions.json", preds)
        print(
            f"  [Val885 {lv:15s}] mAP={m['mAP']*100:5.2f}% AP50={m['AP50']*100:6.2f}% "
            f"AP75={m['AP75']*100:5.2f}% | g_cam={sweep[lv]['gate_mean']:.4f} ± {sweep[lv]['gate_std']:.4f}",
            flush=True,
        )

    summary: Dict[str, Any] = {}
    if all(lv in sweep for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")):
        g_seq = [sweep[lv]["gate_mean"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")]
        summary["mean_d0_dinf"] = float(np.mean([sweep[lv]["mAP"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")]))
        summary["mean_d1_d3"] = float(np.mean([sweep[lv]["mAP"] for lv in ("d1", "d2", "d3")]))
        summary["activity_d0_minus_dinf"] = sweep["d0"]["mAP"] - sweep["dinf"]["mAP"]
        summary["ap75_d0_minus_dinf"] = sweep["d0"]["AP75"] - sweep["dinf"]["AP75"]
        summary["gate_strict_monotonic"] = all(g_seq[i] > g_seq[i + 1] for i in range(len(g_seq) - 1))
        summary["gate_dinf_mean"] = sweep["dinf"]["gate_mean"]
    if "cast" in sweep and "d0" in sweep:
        summary["gate_cast_abs_diff"] = abs(sweep["cast"]["gate_mean"] - sweep["d0"]["gate_mean"])
    return {"levels": sweep, "summary": summary}


@torch.no_grad()
def benchmark_latency_p2(model: DACMOLDPhase2Model, device: torch.device, n_runs: int = 100) -> Dict[str, float]:
    model.eval()
    son = torch.randn(1, 3, 640, 640, device=device)
    cam = torch.randn(1, 3, 640, 640, device=device).abs() + 1.0
    iqm = torch.ones(1, 6, device=device)
    meta = [{"img_shape": (640, 186), "ori_shape": (441, 128), "pad_shape": (640, 640), "scale_factor": (1.45, 1.45)}]
    for _ in range(15):
        model.predict(son, cam, iqm, [(360, 640)], meta, camera_valid=torch.ones(1, device=device))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model.predict(son, cam, iqm, [(360, 640)], meta, camera_valid=torch.ones(1, device=device))
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    return {"ms_per_frame": ms, "fps": 1000.0 / ms}


# ---------------------------------------------------------------------------
# Subcommand 1: Mandatory Pre-flight Self-Test
# ---------------------------------------------------------------------------


def cmd_selftest(args) -> None:
    """Mandatory 4-part pre-flight verification before any Phase 2 training."""
    set_seed(0)
    device = torch.device("cuda")
    records = load_paired_records("train")[:8]
    ds = PairedPhase2Dataset(records, train=True, seed=0, always_clear=False, return_d0_pair=True)
    dl = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_paired_p2)
    batch = next(iter(dl))

    son_imgs = batch["son_imgs"].to(device)
    cam_imgs = batch["cam_imgs"].to(device)
    cam_imgs_d0 = batch["cam_imgs_d0"].to(device)
    iqm_vecs = batch["iqm_vecs"].to(device)
    iqm_vecs_d0 = batch["iqm_vecs_d0"].to(device)
    cam_valid_hw = batch["cam_valid_hw"]
    son_valid_hw = [m["img_shape"] for m in batch["son_metas"]]
    gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

    # 1. Verify frozen checkpoints & strict load Bcam-M
    sha_map = {
        name: verify_frozen_ckpt(path)
        for name, path in (
            ("coco_s", COCO_S_CKPT),
            ("b0_sonar", B0_PHASE1_CKPT),
            ("bcam_deg", BCAM_DEG_CKPT),
            ("bcam_m", BCAM_M_CKPT),
        )
    }
    cam_m, _ = load_frozen_bcam_m(device)

    # Check Z-score de-saturation on real Train2655 batch from Bcam-M
    with torch.no_grad():
        tm_cls, _, tm_obj = cam_m.forward_head(cam_imgs_d0)
        to, tc, tn = select_confident_ranked(tm_cls, tm_obj, cam_valid_hw, min_obj=0.10)
        # Collect matched foreground logits
        mask_t = torch.arange(tc.shape[1], device=device)[None, :] < tn[:, None]
        raw_tc = tc[mask_t]
        assert raw_tc.shape[0] > 0, "Bcam-M produced zero confident candidates on real batch!"
        p_raw_t2 = F.softmax(raw_tc / 2.0, dim=-1)
        p_z_t2 = F.softmax(standardize_logits(raw_tc) / 2.0, dim=-1)
        z_maxp_mean = float(p_z_t2.max(dim=-1).values.mean().item())
        z_frac_099 = float((p_z_t2.max(dim=-1).values >= 0.99).float().mean().item())
        z_norm_ent = float((-(p_z_t2 * p_z_t2.clamp_min(1e-12).log()).sum(dim=-1) / math.log(3.0)).mean().item())
        raw_t2_frac_099 = float((p_raw_t2.max(dim=-1).values >= 0.99).float().mean().item())
        assert z_frac_099 < 0.05 and z_norm_ent > 0.50, (
            f"Z-score soft targets still saturated: frac>=0.99={z_frac_099}, ent={z_norm_ent}"
        )

    # Verify precompute_bcam_m_ranked_cache matches live forward bit-for-bit
    live_cache = precompute_bcam_m_ranked_cache(cam_m, records[:4], device, min_obj=0.10, batch_size=4)
    # Compare against unflipped d0 batch
    unflip_imgs, unflip_hws = [], []
    for rec in records[:4]:
        pad, _, nh, nw = letterbox_bgr(cv2.imread(rec["camera_path"], cv2.IMREAD_COLOR), 640)
        unflip_imgs.append(torch.from_numpy(pad).permute(2, 0, 1).float())
        unflip_hws.append((nh, nw))
    with torch.no_grad():
        uc, _, uo = cam_m.forward_head(torch.stack(unflip_imgs, dim=0).to(device))
        ro_live, rc_live, cnt_live = select_confident_ranked(uc, uo, unflip_hws, min_obj=0.10)
    ro_c, rc_c, cnt_c = pack_cached_teacher_ranked([r["sample_id"] for r in records[:4]], live_cache, device)
    cache_diff = max(
        (ro_live - ro_c).abs().max().item(),
        (rc_live - rc_c).abs().max().item(),
        int((cnt_live - cnt_c).abs().max().item()),
    )
    assert cache_diff < 1e-6, f"Bcam-M cache parity failed: {cache_diff}"

    # 2. Zero-poisoning bypass (<1e-6) + TADF-ClsOnly exact spatial objectness invariance
    stu_test = DACMOLDPhase2Model(camera_arch="s", always_clear=False, num_classes=3).to(device)
    stu_test.load_branches(B0_PHASE1_CKPT, BCAM_DEG_CKPT)
    # Inject random non-zero weights into film & tadf to prove TRUE mathematical gating & obj invariance!
    nn.init.normal_(stu_test.tadf.out_conv.weight, std=0.25)
    nn.init.normal_(stu_test.tadf.out_conv.bias, std=0.25)
    for h in stu_test.film.film_heads:
        nn.init.normal_(h.weight, std=0.25)
        nn.init.normal_(h.bias, std=0.25)
    stu_test.eval()

    with torch.no_grad():
        ref_feats = stu_test.sonar.extract_feat(son_imgs)
        ref_cls, ref_box, ref_obj = stu_test.sonar.bbox_head(ref_feats)

        # (A) dinf all-zero camera
        out_z = stu_test.forward_detailed(
            son_imgs, torch.zeros_like(cam_imgs_d0), torch.zeros_like(iqm_vecs_d0), cam_valid_hw, camera_valid=None
        )
        diff_dinf = max(
            max((a - b).abs().max().item() for a, b in zip(out_z["fused_outs"][0], ref_cls)),
            max((a - b).abs().max().item() for a, b in zip(out_z["fused_outs"][1], ref_box)),
            max((a - b).abs().max().item() for a, b in zip(out_z["fused_outs"][2], ref_obj)),
        )
        gate_dinf = float(out_z["gate"].abs().max().item())

        # (B) camera_valid=False with NON-ZERO d0 camera
        out_f = stu_test.forward_detailed(
            son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw,
            camera_valid=torch.zeros(son_imgs.shape[0], device=device),
        )
        diff_valid_false = max(
            max((a - b).abs().max().item() for a, b in zip(out_f["fused_outs"][0], ref_cls)),
            max((a - b).abs().max().item() for a, b in zip(out_f["fused_outs"][1], ref_box)),
            max((a - b).abs().max().item() for a, b in zip(out_f["fused_outs"][2], ref_obj)),
        )
        gate_valid_false = float(out_f["gate"].abs().max().item())

        # (C) Active camera (g_cam > 0): TADF-ClsOnly MUST modify cls (>0) and NEVER modify obj (== 0.0)
        out_a = stu_test.forward_detailed(
            son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw,
            camera_valid=torch.ones(son_imgs.shape[0], device=device),
        )
        tadf_cls_diff = max(
            (a - b).abs().max().item() for a, b in zip(out_a["fused_outs"][0], out_a["raw_head_outs"][0])
        )
        tadf_obj_diff = max(
            (a - b).abs().max().item() for a, b in zip(out_a["fused_outs"][2], out_a["raw_head_outs"][2])
        )
        assert diff_dinf < 1e-6 and gate_dinf == 0.0, f"dinf bypass failed: diff={diff_dinf}, gate={gate_dinf}"
        assert diff_valid_false < 1e-6 and gate_valid_false == 0.0, f"valid=False bypass failed: {diff_valid_false}"
        assert tadf_cls_diff > 1e-4, f"TADF-ClsOnly failed to modify cls logits: {tadf_cls_diff}"
        assert tadf_obj_diff == 0.0, f"TADF-ClsOnly modified objectness! max_diff={tadf_obj_diff}"

        # Also test OOD transforms produce finite, valid uint8 non-zero images
        sample_bgr = cv2.imread(records[0]["camera_path"], cv2.IMREAD_COLOR)
        ood_check = {}
        for olv in OOD_LEVELS:
            ob = degrade_ood_bgr(sample_bgr, sample_id=records[0]["sample_id"], ood_level=olv, seed=0)
            assert ob.shape == sample_bgr.shape and ob.dtype == np.uint8 and ob.max() > 0
            ood_check[olv] = {"min": int(ob.min()), "max": int(ob.max()), "mean": float(ob.mean())}

    # 3 & 4. Full Path A + Path B forward/backward gradient & frozen-teacher immutability check
    t_clear = DACMOLDPhase2Model(camera_arch="m", always_clear=True, num_classes=3).to(device)
    t_clear.load_branches(B0_PHASE1_CKPT, BCAM_M_CKPT)
    # Give T-Clear small non-zero FiLM/TADF weights so teacher features differ slightly from raw B0
    nn.init.normal_(t_clear.tadf.out_conv.weight, std=0.05)
    for h in t_clear.film.film_heads:
        nn.init.normal_(h.weight, std=0.05)
    t_clear.freeze_all()

    student = DACMOLDPhase2Model(camera_arch="s", always_clear=False, num_classes=3).to(device)
    student.load_branches(B0_PHASE1_CKPT, BCAM_DEG_CKPT)
    fusion_params, son_params = student.configure_trainable()
    student.set_train_modes()

    # Snapshot frozen parameters before optimizer step
    frozen_snap = {
        "cam_m": [p.detach().clone() for p in cam_m.parameters()],
        "t_clear": [p.detach().clone() for p in t_clear.parameters()],
        "stu_cam": [p.detach().clone() for p in student.camera.parameters()],
        "stu_son_bb": [p.detach().clone() for p in student.sonar.backbone.parameters()],
    }

    opt = torch.optim.AdamW([
        {"params": fusion_params, "lr": 1e-3, "weight_decay": 1e-4},
        {"params": son_params, "lr": 1e-4, "weight_decay": 1e-4},
    ])

    valid_true = torch.ones(son_imgs.shape[0], device=device)
    with torch.no_grad():
        t_out = t_clear.forward_detailed(son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw, camera_valid=valid_true)

    s_out = student.forward_detailed(
        son_imgs, cam_imgs, iqm_vecs, cam_valid_hw,
        camera_valid=valid_true,
        sonar_cls_drop_mask=torch.ones(son_imgs.shape[0], device=device),
    )
    det_losses = student.sonar.bbox_head.loss_by_feat(*s_out["fused_outs"], gts, batch["son_metas"])
    loss_det = det_losses["loss_cls"] + det_losses["loss_obj"] + det_losses["loss_bbox"]

    # Path A on uncoupled pure-sonar head (g_cam=0 branch)
    raw_son_cls, raw_son_bbox, raw_son_obj = student.sonar.bbox_head(s_out["son_feats"])
    pa = compute_path_a_cmold_loss(
        raw_son_cls, raw_son_obj, son_valid_hw, (to, tc, tn),
        alpha_obj=0.5, beta_cls=0.05, tau_z=2.0, min_obj=0.10,
    )
    loss_pa = pa["kd/loss_obj"] + pa["kd/loss_cls_zscore"]

    # Path B privileged feature + aligned Z-score cls distillation
    pb = compute_path_b_privileged_loss(
        stu_feats=s_out["mod_son_feats"],
        tea_feats=t_out["mod_son_feats"],
        stu_fused_cls=s_out["fused_outs"][0],
        tea_fused_cls=t_out["fused_outs"][0],
        tea_obj=t_out["fused_outs"][2],
        son_valid_hw=son_valid_hw,
        w_feat=0.5, w_cos=0.5, w_resp_cls=0.10, tau_z=2.0,
    )
    loss_dqe = F.smooth_l1_loss(s_out["gate"], batch["dqe_target"].to(device))
    total_loss = loss_det + loss_pa + pb["priv/loss_total"] + 0.5 * loss_dqe

    assert torch.isfinite(total_loss), f"Non-finite total loss: {total_loss}"
    assert float(pa["kd/loss_obj"].item()) > 0.0 and float(pa["kd/loss_cls_zscore"].item()) > 0.0, f"Zero Path A: {pa}"
    assert float(pb["priv/loss_feat_mse"].item()) > 0.0 and float(pb["priv/loss_feat_cos"].item()) > 0.0, f"Zero Path B feat: {pb}"
    assert float(pb["priv/loss_resp_cls"].item()) > 0.0, f"Zero Path B resp: {pb}"

    opt.zero_grad(set_to_none=True)
    total_loss.backward()

    def grad_norm(mod: nn.Module) -> float:
        sq = sum(float(p.grad.pow(2).sum().item()) for p in mod.parameters() if p.grad is not None)
        return math.sqrt(sq)

    gn = {
        "dqe": grad_norm(student.dqe),
        "film": grad_norm(student.film),
        "tadf": grad_norm(student.tadf),
        "sonar_neck": grad_norm(student.sonar.neck),
        "sonar_head": grad_norm(student.sonar.bbox_head),
    }
    for k, v in gn.items():
        assert math.isfinite(v) and v > 0.0, f"Module {k} has invalid grad norm: {v}"

    opt.step()

    # Assert ALL frozen teachers & frozen student branches had grad=None and 0.0 param delta!
    frozen_checks = {}
    for name, mod in (
        ("cam_m", cam_m),
        ("t_clear", t_clear),
        ("stu_cam", student.camera),
        ("stu_son_bb", student.sonar.backbone),
    ):
        any_grad = any(p.grad is not None for p in mod.parameters())
        max_delta = max(
            (p.detach() - p0).abs().max().item()
            for p, p0 in zip(mod.parameters(), frozen_snap[name])
        )
        assert not any_grad and max_delta == 0.0, f"Frozen module {name} mutated! grad={any_grad}, delta={max_delta}"
        frozen_checks[name] = {"any_grad": any_grad, "max_param_delta": max_delta}

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "frozen_ckpts_sha256_verified": {k: v[:16] for k, v in sha_map.items()},
        "bcam_m_cache_parity_max_diff": cache_diff,
        "zscore_desaturation_check": {
            "raw_tau2_frac_ge_099": raw_t2_frac_099,
            "zscore_tau2_max_p_mean": z_maxp_mean,
            "zscore_tau2_frac_ge_099": z_frac_099,
            "zscore_tau2_norm_ent": z_norm_ent,
        },
        "zero_poisoning_gate": {
            "dinf_max_diff": diff_dinf,
            "dinf_gate_max": gate_dinf,
            "camera_valid_false_max_diff": diff_valid_false,
            "camera_valid_false_gate_max": gate_valid_false,
        },
        "tadf_order_preserving_gate": {
            "active_cls_max_diff": tadf_cls_diff,
            "active_obj_max_diff": tadf_obj_diff,
        },
        "smoke_losses": {
            "det_total": float(loss_det.item()),
            "path_a_obj": float(pa["kd/loss_obj"].item()),
            "path_a_cls_zscore": float(pa["kd/loss_cls_zscore"].item()),
            "path_a_mean_pairs": float(pa["kd/mean_pairs"].item()),
            "path_b_feat_mse": float(pb["priv/loss_feat_mse"].item()),
            "path_b_feat_cos": float(pb["priv/loss_feat_cos"].item()),
            "path_b_resp_cls": float(pb["priv/loss_resp_cls"].item()),
            "path_b_total": float(pb["priv/loss_total"].item()),
            "dqe": float(loss_dqe.item()),
            "total": float(total_loss.item()),
        },
        "trainable_grad_norms": gn,
        "frozen_immutability": frozen_checks,
        "ood_stress_sanity": ood_check,
        "student_params": {
            "total": sum(p.numel() for p in student.parameters()),
            "trainable_fusion": sum(p.numel() for p in fusion_params),
            "trainable_sonar_neck_head": sum(p.numel() for p in son_params),
        },
        "t_clear_params": {
            "total": sum(p.numel() for p in t_clear.parameters()),
        },
        "test_content_read": False,
        "passed": True,
    }
    write_json(OUT_ROOT / "selftest.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n[PHASE 2 SELFTEST] ALL 4 MANDATORY GATES PASSED!", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: Train B1 (Pure Sonar + Path A Upgraded CMOLD Distillation)
# ---------------------------------------------------------------------------


def cmd_train_b1(args) -> None:
    set_seed(args.seed)
    device = torch.device("cuda")
    out_dir = OUT_ROOT / f"seed-{args.seed}" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs = load_paired_records("train")
    val_recs = load_paired_records("val")
    son_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))

    cam_m, cam_m_sha = load_frozen_bcam_m(device)
    print(f"[B1] Precomputing deterministic Bcam-M d0 ranked targets for {len(train_recs)} Train2655 pairs...", flush=True)
    t_cache0 = time.time()
    tea_cache = precompute_bcam_m_ranked_cache(cam_m, train_recs, device, min_obj=0.10, batch_size=16)
    print(f"[B1] Cached Bcam-M targets in {time.time() - t_cache0:.1f}s (mean cands="
          f"{np.mean([v[2] for v in tea_cache.values()]):.2f})", flush=True)
    del cam_m
    torch.cuda.empty_cache()

    model = SingleStreamYOLOX(num_classes=3).to(device)
    coco_sha = verify_frozen_ckpt(COCO_S_CKPT)
    init_info = model.init_coco_s(COCO_S_CKPT)

    base_lr = 0.00125
    min_lr = 0.0000625
    opt = build_sgd_yolox(model, base_lr=base_lr, wd=5e-4)

    img_cache = preload_image_bytes(train_recs, ["sonar_path"])
    ds = SonarWithCleanCamDataset(
        train_recs, seed=args.seed, use_flip=True, img_cache=img_cache, return_cam_img=False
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
        print(f"[B1] Resumed from epoch {start_epoch} (step {global_step}/{total_steps})", flush=True)

    t0 = time.time()
    for ep in range(start_epoch, args.epochs):
        ds.epoch = ep
        gen = torch.Generator()
        gen.manual_seed(args.seed * 1000 + ep)
        dl = DataLoader(
            ds, batch_size=args.batch_size, shuffle=True, num_workers=4,
            pin_memory=True, collate_fn=collate_b1, generator=gen,
        )
        model.train()
        ep_det = ep_obj = ep_cls = ep_pairs = ep_act = 0.0
        n_b = 0
        ep_t0 = time.time()
        # Linear KD warmup schedule (default 0..0 -> constant 1.0, backward compatible)
        w_start = int(getattr(args, "kd_warmup_start", 0))
        w_end = int(getattr(args, "kd_warmup_end", 0))
        if w_end <= w_start:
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

            son_imgs = batch["son_imgs"].to(device, non_blocking=True)
            gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]
            son_valid_hw = [m["img_shape"] for m in batch["son_metas"]]

            stu_outs = model.forward_head(son_imgs)
            det_losses = model.bbox_head.loss_by_feat(*stu_outs, gts, batch["son_metas"])
            loss_det = sum(det_losses.values())

            if kd_scale > 0.0:
                tea_ranked = pack_cached_teacher_ranked(batch["sample_ids"], tea_cache, device)
                pa = compute_path_a_cmold_loss(
                    stu_outs[0], stu_outs[2], son_valid_hw, tea_ranked,
                    alpha_obj=args.alpha_obj * kd_scale,
                    beta_cls=args.beta_cls * kd_scale,
                    tau_z=args.tau_z, min_obj=0.10,
                )
                loss = loss_det + pa["kd/loss_obj"] + pa["kd/loss_cls_zscore"]
                ep_obj += float(pa["kd/loss_obj"].item())
                ep_cls += float(pa["kd/loss_cls_zscore"].item())
                ep_pairs += float(pa["kd/mean_pairs"].item())
                ep_act += float(pa["kd/active_frac"].item())
            else:
                loss = loss_det
            if not torch.isfinite(loss):
                raise RuntimeError(f"[B1] Non-finite loss at ep {ep+1} step {global_step}: {det_losses}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=35.0)
            opt.step()

            ep_det += float(loss_det.item())
            n_b += 1
            global_step += 1

        msg = (
            f"[B1] ep {ep+1:02d}/{args.epochs} | det={ep_det/n_b:.4f} "
            f"kd_w={kd_scale:.2f} kd_obj={ep_obj/n_b:.4f} kd_clsZ={ep_cls/n_b:.4f} "
            f"pairs={ep_pairs/n_b:.2f} act={ep_act/n_b*100:.1f}% | lr={lr:.6f} | {time.time()-ep_t0:.1f}s"
        )
        if (ep + 1) % 10 == 0 or (ep + 1) == args.epochs:
            m_val, preds_val = evaluate_sonar_only(model, val_recs, son_coco, device)
            val_history[str(ep + 1)] = m_val
            msg += (
                f" | Val885 mAP={m_val['mAP']*100:.2f}% "
                f"AP50={m_val['AP50']*100:.2f}% AP75={m_val['AP75']*100:.2f}%"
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
                write_json(out_dir / "val885_d0_predictions.json", preds_val)
        print(msg, flush=True)

    raw_path = out_dir / f"raw_epoch_{args.epochs}.pth"
    torch.save({"state_dict": model.state_dict(), "epoch": args.epochs, "updates": global_step}, str(raw_path))
    status = {
        "arm": args.tag,
        "seed": args.seed,
        "epochs": args.epochs,
        "updates": global_step,
        "batch_size": args.batch_size,
        "alpha_obj": args.alpha_obj,
        "beta_cls": args.beta_cls,
        "tau_z": args.tau_z,
        "kd_warmup_start": int(getattr(args, "kd_warmup_start", 0)),
        "kd_warmup_end": int(getattr(args, "kd_warmup_end", 0)),
        "coco_init_ckpt": str(COCO_S_CKPT),
        "coco_init_sha256": coco_sha,
        "init_info": init_info,
        "teacher_bcam_m_ckpt": str(BCAM_M_CKPT),
        "teacher_bcam_m_sha256": cam_m_sha,
        "raw_ckpt": str(raw_path),
        "raw_sha256": file_sha256(raw_path),
        "elapsed_seconds": time.time() - t0,
        "gpu": torch.cuda.get_device_name(0),
        "val_history": val_history,
        "final_val885": val_history[str(args.epochs)],
        "test_content_read": False,
    }
    write_json(out_dir / "status.json", status)
    f = status["final_val885"]
    print(f"[{args.tag} DONE] Val885 mAP={f['mAP']*100:.2f}% AP50={f['AP50']*100:.2f}% AP75={f['AP75']*100:.2f}%", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3: Train & Freeze T-Clear (Clear High-Capacity Fusion Teacher)
# ---------------------------------------------------------------------------


def cmd_train_tclear(args) -> None:
    set_seed(args.seed)
    device = torch.device("cuda")
    seed_dir = OUT_ROOT / f"seed-{args.seed}"
    b1_ckpt = seed_dir / args.b1_tag / "raw_epoch_50.pth"
    assert b1_ckpt.exists(), f"Train B1 ({args.b1_tag}) first! Missing {b1_ckpt}"
    verify_frozen_ckpt(BCAM_M_CKPT)

    out_dir = seed_dir / "t-clear"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs = load_paired_records("train")
    val_recs = load_paired_records("val")
    son_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))

    model = DACMOLDPhase2Model(camera_arch="m", always_clear=True, num_classes=3).to(device)
    model.load_branches(b1_ckpt, BCAM_M_CKPT)
    fusion_params, son_params = model.configure_trainable()
    opt = torch.optim.AdamW([
        {"params": fusion_params, "lr": args.lr, "weight_decay": 1e-4},
        {"params": son_params, "lr": args.lr * 0.1, "weight_decay": 1e-4},
    ])

    img_cache = preload_image_bytes(train_recs, ["sonar_path", "camera_path"])
    ds = PairedPhase2Dataset(
        train_recs, train=True, seed=args.seed, always_clear=True,
        return_d0_pair=False, son_cls_drop_prob=0.30, img_cache=img_cache,
    )
    steps_per_epoch = math.ceil(len(ds) / args.batch_size)
    total_steps = args.epochs * steps_per_epoch

    t0 = time.time()
    global_step = 0
    val_hist: Dict[str, Any] = {}
    for ep in range(args.epochs):
        ds.epoch = ep
        gen = torch.Generator()
        gen.manual_seed(args.seed * 1000 + ep)
        dl = DataLoader(
            ds, batch_size=args.batch_size, shuffle=True, num_workers=4,
            pin_memory=True, collate_fn=collate_paired_p2, generator=gen,
        )
        model.set_train_modes()
        ep_det = 0.0
        n_b = 0
        ep_t0 = time.time()
        for batch in dl:
            lr_now = cosine_lr(global_step, total_steps, args.lr, args.lr * 0.05)
            opt.param_groups[0]["lr"] = lr_now
            opt.param_groups[1]["lr"] = lr_now * 0.1

            son_imgs = batch["son_imgs"].to(device, non_blocking=True)
            cam_imgs = batch["cam_imgs"].to(device, non_blocking=True)
            iqm_vecs = batch["iqm_vecs"].to(device, non_blocking=True)
            cam_valid = batch["cam_valid"].to(device, non_blocking=True)
            son_drop = batch["son_cls_drop"].to(device, non_blocking=True)
            gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

            out = model.forward_detailed(
                son_imgs, cam_imgs, iqm_vecs, batch["cam_valid_hw"],
                camera_valid=cam_valid, sonar_cls_drop_mask=son_drop,
            )
            det_losses = model.sonar.bbox_head.loss_by_feat(*out["fused_outs"], gts, batch["son_metas"])
            loss = det_losses["loss_cls"] + det_losses["loss_obj"] + det_losses["loss_bbox"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"[T-Clear] Non-finite loss at ep {ep+1}: {det_losses}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]], max_norm=10.0
            )
            opt.step()
            ep_det += float(loss.item())
            n_b += 1
            global_step += 1

        print(f"[T-Clear] ep {ep+1:02d}/{args.epochs} | det={ep_det/n_b:.4f} | lr={lr_now:.6f} | {time.time()-ep_t0:.1f}s", flush=True)
        if (ep + 1) in (10, args.epochs):
            val_hist[str(ep + 1)] = evaluate_dual_stream_levels(
                model, val_recs, son_coco, device, levels=("d0", "dinf"),
                out_dir=out_dir if (ep + 1) == args.epochs else None,
            )

    raw_path = out_dir / f"raw_epoch_{args.epochs}.pth"
    torch.save(
        {"state_dict": model.state_dict(), "camera_arch": "m", "always_clear": True, "epochs": args.epochs, "updates": global_step},
        str(raw_path),
    )
    status = {
        "arm": "T-Clear",
        "seed": args.seed,
        "epochs": args.epochs,
        "updates": global_step,
        "b1_tag": args.b1_tag,
        "b1_ckpt": str(b1_ckpt),
        "b1_sha256": file_sha256(b1_ckpt),
        "bcam_m_ckpt": str(BCAM_M_CKPT),
        "bcam_m_sha256": file_sha256(BCAM_M_CKPT),
        "raw_ckpt": str(raw_path),
        "raw_sha256": file_sha256(raw_path),
        "total_params": sum(p.numel() for p in model.parameters()),
        "elapsed_seconds": time.time() - t0,
        "val_history": val_hist,
        "final_val885": val_hist[str(args.epochs)],
        "test_content_read": False,
    }
    write_json(out_dir / "status.json", status)
    d0 = status["final_val885"]["levels"]["d0"]
    print(f"[T-Clear DONE] Val885 d0 mAP={d0['mAP']*100:.2f}% AP50={d0['AP50']*100:.2f}% AP75={d0['AP75']*100:.2f}%", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 4 & 5: Train F-Learn-v2 / M-Cap / M-Priv / M-Full
# ---------------------------------------------------------------------------


def train_dual_student(
    arm: str,
    b1_tag: str,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    w_feat: float,
    w_resp_cls: float,
    alpha_obj: float,
    beta_cls: float,
    tau_z: float,
) -> None:
    """Unified trainer for F-Learn-v2 (T-SameCap), M-Cap, M-Priv, and M-Full."""
    assert arm in ("f-learn-v2", "m-cap", "m-priv", "m-full")
    set_seed(seed)
    device = torch.device("cuda")
    seed_dir = OUT_ROOT / f"seed-{seed}"
    b1_ckpt = seed_dir / b1_tag / "raw_epoch_50.pth"
    assert b1_ckpt.exists(), f"Train B1 ({b1_tag}) first! Missing {b1_ckpt}"
    verify_frozen_ckpt(BCAM_DEG_CKPT)

    out_dir = seed_dir / arm
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs = load_paired_records("train")
    val_recs = load_paired_records("val")
    son_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))

    # Load frozen fusion teacher (for Path B) & Bcam-M cache (for Path A in M-Full)
    fusion_teacher: Optional[DACMOLDPhase2Model] = None
    teacher_ckpt_path: Optional[Path] = None
    teacher_sees_d0 = False
    tea_ranked_cache: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor, int]]] = None

    if arm in ("m-cap", "m-priv"):
        teacher_ckpt_path = seed_dir / "f-learn-v2/raw_epoch_20.pth"
        assert teacher_ckpt_path.exists(), f"Train f-learn-v2 (T-SameCap) first! Missing {teacher_ckpt_path}"
        fusion_teacher = DACMOLDPhase2Model(camera_arch="s", always_clear=False, num_classes=3).to(device)
        t_sd = torch.load(str(teacher_ckpt_path), map_location="cpu", weights_only=False)
        fusion_teacher.load_state_dict(t_sd["state_dict"], strict=True)
        fusion_teacher.freeze_all()
        teacher_sees_d0 = (arm == "m-priv")
    elif arm == "m-full":
        teacher_ckpt_path = seed_dir / "t-clear/raw_epoch_20.pth"
        assert teacher_ckpt_path.exists(), f"Train T-Clear first! Missing {teacher_ckpt_path}"
        fusion_teacher = DACMOLDPhase2Model(camera_arch="m", always_clear=True, num_classes=3).to(device)
        t_sd = torch.load(str(teacher_ckpt_path), map_location="cpu", weights_only=False)
        fusion_teacher.load_state_dict(t_sd["state_dict"], strict=True)
        fusion_teacher.freeze_all()
        teacher_sees_d0 = True

        # Precompute Bcam-M d0 targets for Path A floor distillation
        cam_m, _ = load_frozen_bcam_m(device)
        tea_ranked_cache = precompute_bcam_m_ranked_cache(cam_m, train_recs, device, min_obj=0.10, batch_size=16)
        del cam_m
        torch.cuda.empty_cache()

    model = DACMOLDPhase2Model(camera_arch="s", always_clear=False, num_classes=3).to(device)
    model.load_branches(b1_ckpt, BCAM_DEG_CKPT)
    fusion_params, son_params = model.configure_trainable()
    opt = torch.optim.AdamW([
        {"params": fusion_params, "lr": lr, "weight_decay": 1e-4},
        {"params": son_params, "lr": lr * 0.1, "weight_decay": 1e-4},
    ])

    img_cache = preload_image_bytes(train_recs, ["sonar_path", "camera_path"])
    ds = PairedPhase2Dataset(
        train_recs, train=True, seed=seed, always_clear=False,
        return_d0_pair=teacher_sees_d0, son_cls_drop_prob=0.30, img_cache=img_cache,
    )
    steps_per_epoch = math.ceil(len(ds) / batch_size)
    total_steps = epochs * steps_per_epoch

    t0 = time.time()
    global_step = 0
    val_hist: Dict[str, Any] = {}
    for ep in range(epochs):
        ds.epoch = ep
        gen = torch.Generator()
        gen.manual_seed(seed * 1000 + ep)
        dl = DataLoader(
            ds, batch_size=batch_size, shuffle=True, num_workers=4,
            pin_memory=True, collate_fn=collate_paired_p2, generator=gen,
        )
        model.set_train_modes()
        ep_det = ep_dqe = ep_pa = ep_pb = 0.0
        n_b = 0
        ep_t0 = time.time()
        for batch in dl:
            lr_now = cosine_lr(global_step, total_steps, lr, lr * 0.05)
            opt.param_groups[0]["lr"] = lr_now
            opt.param_groups[1]["lr"] = lr_now * 0.1

            son_imgs = batch["son_imgs"].to(device, non_blocking=True)
            cam_imgs = batch["cam_imgs"].to(device, non_blocking=True)
            iqm_vecs = batch["iqm_vecs"].to(device, non_blocking=True)
            cam_valid = batch["cam_valid"].to(device, non_blocking=True)
            dqe_tgt = batch["dqe_target"].to(device, non_blocking=True)
            son_drop = batch["son_cls_drop"].to(device, non_blocking=True)
            son_valid_hw = [m["img_shape"] for m in batch["son_metas"]]
            gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

            s_out = model.forward_detailed(
                son_imgs, cam_imgs, iqm_vecs, batch["cam_valid_hw"],
                camera_valid=cam_valid, sonar_cls_drop_mask=son_drop,
            )
            det_losses = model.sonar.bbox_head.loss_by_feat(*s_out["fused_outs"], gts, batch["son_metas"])
            loss_det = det_losses["loss_cls"] + det_losses["loss_obj"] + det_losses["loss_bbox"]

            v_mask = cam_valid > 0.5
            loss_dqe = F.smooth_l1_loss(s_out["gate"][v_mask], dqe_tgt[v_mask]) if v_mask.any() else son_imgs.new_zeros(())

            loss = loss_det + 0.5 * loss_dqe
            loss_pa_val = 0.0
            loss_pb_val = 0.0

            # Path B: Multi-scale fused feature + aligned Z-score cls distillation
            if fusion_teacher is not None:
                with torch.no_grad():
                    if teacher_sees_d0:
                        t_cam = batch["cam_imgs_d0"].to(device, non_blocking=True)
                        t_iqm = batch["iqm_vecs_d0"].to(device, non_blocking=True)
                        t_valid = torch.ones_like(cam_valid)
                    else:
                        t_cam = cam_imgs
                        t_iqm = iqm_vecs
                        t_valid = cam_valid
                    t_out = fusion_teacher.forward_detailed(
                        son_imgs, t_cam, t_iqm, batch["cam_valid_hw"],
                        camera_valid=t_valid, sonar_cls_drop_mask=None,
                    )
                pb = compute_path_b_privileged_loss(
                    stu_feats=s_out["mod_son_feats"],
                    tea_feats=t_out["mod_son_feats"],
                    stu_fused_cls=s_out["fused_outs"][0],
                    tea_fused_cls=t_out["fused_outs"][0],
                    tea_obj=t_out["fused_outs"][2],
                    son_valid_hw=son_valid_hw,
                    w_feat=w_feat, w_cos=0.5, w_resp_cls=w_resp_cls, tau_z=tau_z,
                )
                loss = loss + pb["priv/loss_total"]
                loss_pb_val = float(pb["priv/loss_total"].item())

            # Path A (M-Full only): Pure-sonar (g_cam=0) floor distillation + light det anchor
            if arm == "m-full" and tea_ranked_cache is not None:
                raw_son_outs = model.sonar.bbox_head(s_out["son_feats"])
                tea_ranked = pack_cached_teacher_ranked(batch["sample_ids"], tea_ranked_cache, device)
                pa = compute_path_a_cmold_loss(
                    raw_son_outs[0], raw_son_outs[2], son_valid_hw, tea_ranked,
                    alpha_obj=alpha_obj, beta_cls=beta_cls, tau_z=tau_z, min_obj=0.10,
                )
                det_son_only = model.sonar.bbox_head.loss_by_feat(*raw_son_outs, gts, batch["son_metas"])
                loss_son_anchor = 0.25 * (det_son_only["loss_cls"] + det_son_only["loss_obj"] + det_son_only["loss_bbox"])
                loss_pa = pa["kd/loss_obj"] + pa["kd/loss_cls_zscore"] + loss_son_anchor
                loss = loss + loss_pa
                loss_pa_val = float(loss_pa.item())

            if not torch.isfinite(loss):
                raise RuntimeError(f"[{arm}] Non-finite loss at ep {ep+1}: det={loss_det} dqe={loss_dqe}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]], max_norm=10.0
            )
            opt.step()

            ep_det += float(loss_det.item())
            ep_dqe += float(loss_dqe.item())
            ep_pa += loss_pa_val
            ep_pb += loss_pb_val
            n_b += 1
            global_step += 1

        print(
            f"[{arm}] ep {ep+1:02d}/{epochs} | det={ep_det/n_b:.4f} dqe={ep_dqe/n_b:.4f} "
            f"pathA={ep_pa/n_b:.4f} pathB={ep_pb/n_b:.4f} | lr={lr_now:.6f} | {time.time()-ep_t0:.1f}s",
            flush=True,
        )
        if (ep + 1) in (10, epochs):
            val_hist[str(ep + 1)] = evaluate_dual_stream_levels(
                model, val_recs, son_coco, device, levels=LEVELS,
                out_dir=out_dir if (ep + 1) == epochs else None,
            )

    raw_path = out_dir / f"raw_epoch_{epochs}.pth"
    torch.save(
        {"state_dict": model.state_dict(), "arm": arm, "epochs": epochs, "updates": global_step},
        str(raw_path),
    )
    lat = benchmark_latency_p2(model, device)
    status = {
        "arm": arm,
        "seed": seed,
        "epochs": epochs,
        "updates": global_step,
        "b1_tag": b1_tag,
        "b1_ckpt": str(b1_ckpt),
        "b1_sha256": file_sha256(b1_ckpt),
        "bcam_deg_ckpt": str(BCAM_DEG_CKPT),
        "bcam_deg_sha256": file_sha256(BCAM_DEG_CKPT),
        "fusion_teacher_ckpt": str(teacher_ckpt_path) if teacher_ckpt_path else None,
        "fusion_teacher_sha256": file_sha256(teacher_ckpt_path) if teacher_ckpt_path else None,
        "teacher_sees_d0": teacher_sees_d0,
        "uses_path_a": (arm == "m-full"),
        "uses_path_b": (fusion_teacher is not None),
        "hyperparams": {
            "lr": lr, "w_feat": w_feat, "w_resp_cls": w_resp_cls,
            "alpha_obj": alpha_obj, "beta_cls": beta_cls, "tau_z": tau_z,
        },
        "raw_ckpt": str(raw_path),
        "raw_sha256": file_sha256(raw_path),
        "total_params": sum(p.numel() for p in model.parameters()),
        "fusion_module_params": sum(p.numel() for p in fusion_params),
        "latency_rtx5060ti": lat,
        "elapsed_seconds": time.time() - t0,
        "val_history": val_hist,
        "final_val885": val_hist[str(epochs)],
        "test_content_read": False,
    }
    write_json(out_dir / "status.json", status)
    s = status["final_val885"]["summary"]
    print(
        f"[{arm} DONE] avg(d0:dinf)={s['mean_d0_dinf']*100:.2f}% avg(d1:d3)={s['mean_d1_d3']*100:.2f}% "
        f"d0-dinf={s['activity_d0_minus_dinf']*100:+.2f}% | FPS={lat['fps']:.1f}",
        flush=True,
    )


def cmd_train_flearn_v2(args) -> None:
    train_dual_student(
        arm="f-learn-v2", b1_tag=args.b1_tag, seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, w_feat=0.0, w_resp_cls=0.0, alpha_obj=0.0, beta_cls=0.0, tau_z=2.0,
    )


def cmd_train_student(args) -> None:
    train_dual_student(
        arm=args.arm, b1_tag=args.b1_tag, seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, w_feat=args.w_feat, w_resp_cls=args.w_resp_cls,
        alpha_obj=args.alpha_obj, beta_cls=args.beta_cls, tau_z=args.tau_z,
    )


# ---------------------------------------------------------------------------
# Subcommand 6: Fair F-Rule-B1 + Zero-Training OOD Stress Test
# ---------------------------------------------------------------------------


def cmd_eval_stress(args) -> None:
    """Zero-training F-Rule-B1 (7 std + 3 OOD levels) & M-Full OOD stress comparison."""
    device = torch.device("cuda")
    seed_dir = OUT_ROOT / f"seed-{args.seed}"
    b1_pred_path = seed_dir / args.b1_tag / "val885_d0_predictions.json"
    assert b1_pred_path.exists(), f"Missing B1 ({args.b1_tag}) Val885 predictions: {b1_pred_path}"
    out_dir = seed_dir / ("stress-test" if args.b1_tag == "b1-eq" else f"stress-test-{args.b1_tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    val_recs = load_paired_records("val")
    son_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))
    cam_coco = COCO(str(DATA_DIR / "camera_val_coco.json"))
    gt_by_id = {a["image_id"]: a["category_id"] for a in son_coco.dataset["annotations"]}
    b1_preds = read_json(b1_pred_path)
    b1_m = coco_eval(son_coco, b1_preds)
    print(f"[Stress] B1 Val885: mAP={b1_m['mAP']*100:.2f}% AP50={b1_m['AP50']*100:.2f}% AP75={b1_m['AP75']*100:.2f}%", flush=True)

    # Load frozen Bcam-deg to run standalone inference on the 3 OOD levels
    bcam = SingleStreamYOLOX(num_classes=3).to(device)
    verify_frozen_ckpt(BCAM_DEG_CKPT)
    c_sd = torch.load(str(BCAM_DEG_CKPT), map_location="cpu", weights_only=False)
    bcam.load_state_dict(c_sd.get("state_dict", c_sd), strict=True)
    bcam.eval()

    all_levels = list(LEVELS) + list(OOD_LEVELS)

    # 1. Compute classical IQM metrics across all 10 levels (same formula as Phase 0/1)
    from run_da_cmold_phase0 import compute_iqm
    iqm_by_lv: Dict[str, Dict[int, Dict[str, float]]] = {lv: {} for lv in all_levels}
    for rec in val_recs:
        bgr = cv2.imread(rec["camera_path"], cv2.IMREAD_COLOR)
        iid, sid = rec["image_id"], rec["sample_id"]
        for lv in all_levels:
            if lv == "dinf":
                iqm_by_lv[lv][iid] = {"lap_var": 0.0, "avg_grad": 0.0, "rms_contrast": 0.0, "dcp_trans": 0.0}
            else:
                deg = degrade_any_bgr(bgr, sample_id=sid, level=lv, seed=0)
                iqm_by_lv[lv][iid] = compute_iqm(deg)

    ref_lap = float(np.median([v["lap_var"] for v in iqm_by_lv["d0"].values()]))
    ref_grad = float(np.median([v["avg_grad"] for v in iqm_by_lv["d0"].values()]))
    ref_rms = float(np.median([v["rms_contrast"] for v in iqm_by_lv["d0"].values()]))

    # 2. Obtain Bcam-deg predictions on all 10 levels (reuse Phase 1 JSON for 7 std levels; run live for 3 OOD)
    bcam_summary: Dict[str, Any] = {}
    cam_preds_by_lv: Dict[str, List[Dict[str, Any]]] = {}
    for lv in all_levels:
        if lv in LEVELS:
            p_path = ROOT / f"runs/da-cmold-phase1/bcam-deg/val885_{lv}_predictions.json"
            preds_lv = read_json(p_path)
        else:
            preds_lv = []
            for start in range(0, len(val_recs), 16):
                chunk = val_recs[start:start + 16]
                imgs, metas = [], []
                for rec in chunk:
                    bgr = cv2.imread(rec["camera_path"], cv2.IMREAD_COLOR)
                    deg = degrade_ood_bgr(bgr, sample_id=rec["sample_id"], ood_level=lv, seed=0)
                    oh, ow = deg.shape[:2]
                    pad, r, nh, nw = letterbox_bgr(deg, 640)
                    imgs.append(torch.from_numpy(pad).permute(2, 0, 1).float())
                    metas.append({
                        "img_shape": (nh, nw), "ori_shape": (oh, ow),
                        "pad_shape": (640, 640), "scale_factor": (r, r),
                        "image_id": rec["image_id"],
                    })
                with torch.no_grad():
                    outs = bcam.predict(torch.stack(imgs, dim=0).to(device), metas, rescale=True)
                preds_lv.extend(preds_to_coco(outs, [m["image_id"] for m in metas]))
            write_json(out_dir / f"bcam_deg_{lv}_predictions.json", preds_lv)

        cam_preds_by_lv[lv] = preds_lv
        cm = coco_eval(cam_coco, preds_lv)
        top1: Dict[int, Dict[str, Any]] = {}
        for p in preds_lv:
            iid = p["image_id"]
            if iid not in top1 or p["score"] > top1[iid]["score"]:
                top1[iid] = p
        conf_n = sum(1 for p in top1.values() if p["score"] >= 0.25)
        wrong_n = sum(1 for iid, p in top1.items() if p["score"] >= 0.25 and p["category_id"] != gt_by_id[iid])
        bcam_summary[lv] = {**cm, "top1_conf_ge_025": conf_n, "top1_wrong_class_ge_025": wrong_n}
        if lv in OOD_LEVELS:
            print(f"[Bcam-deg {lv:15s}] mAP={cm['mAP']*100:5.2f}% AP50={cm['AP50']*100:6.2f}% "
                  f"| conf>=.25={conf_n:3d} wrong_cls={wrong_n:3d}", flush=True)

    # 3. Evaluate F-Rule-B1 across all 10 levels (alpha=0.25 & Rule-Fixed-a060)
    rule_names = ("Rule-Fixed", "Rule-Fixed-a060", "Rule-Hard", "Rule-IQM", "Rule-DCP")
    rule_results: Dict[str, Dict[str, Any]] = {r: {} for r in rule_names}
    for lv in all_levels:
        cam_top1: Dict[int, Dict[str, Any]] = {}
        for p in cam_preds_by_lv[lv]:
            iid = p["image_id"]
            if iid not in cam_top1 or p["score"] > cam_top1[iid]["score"]:
                cam_top1[iid] = p

        w_fixed = {rec["image_id"]: (0.0 if lv == "dinf" else 1.0) for rec in val_recs}
        w_hard, w_iqm, w_dcp = {}, {}, {}
        for rec in val_recs:
            iid = rec["image_id"]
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

        for rname, wmap, alpha in (
            ("Rule-Fixed", w_fixed, 0.25),
            ("Rule-Fixed-a060", w_fixed, 0.60),
            ("Rule-Hard", w_hard, 0.25),
            ("Rule-IQM", w_iqm, 0.25),
            ("Rule-DCP", w_dcp, 0.25),
        ):
            fused = apply_rule_rescoring(b1_preds, cam_top1, wmap, alpha=alpha)
            m = coco_eval(son_coco, fused)
            rule_results[rname][lv] = {**m, "mean_w": float(np.mean(list(wmap.values())))}

    # 4. Evaluate completed Phase 2 dual-stream models on the 3 OOD stress levels
    dual_ood: Dict[str, Any] = {}
    for arm in ("f-learn-v2", "m-cap", "m-priv", "m-full"):
        ckpt = seed_dir / arm / "raw_epoch_20.pth"
        if not ckpt.exists():
            continue
        print(f"\n[Stress OOD] Evaluating {arm} on {OOD_LEVELS}...", flush=True)
        mdl = DACMOLDPhase2Model(camera_arch="s", always_clear=False, num_classes=3).to(device)
        sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        mdl.load_state_dict(sd["state_dict"], strict=True)
        dual_ood[arm] = evaluate_dual_stream_levels(
            mdl, val_recs, son_coco, device, levels=OOD_LEVELS, out_dir=out_dir / arm
        )

    # Summarize standard & OOD tables
    rule_summary = {}
    for rname in rule_names:
        rule_summary[rname] = {
            "std_mean_d0_dinf": float(np.mean([rule_results[rname][lv]["mAP"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")])),
            "std_mean_d1_d3": float(np.mean([rule_results[rname][lv]["mAP"] for lv in ("d1", "d2", "d3")])),
            "ood_mean": float(np.mean([rule_results[rname][lv]["mAP"] for lv in OOD_LEVELS])),
        }

    report = {
        "seed": args.seed,
        "b1_tag": args.b1_tag,
        "b1_val885": b1_m,
        "bcam_deg_10levels": bcam_summary,
        "f_rule_b1_10levels": rule_results,
        "f_rule_b1_summary": rule_summary,
        "dual_models_ood": dual_ood,
        "test_content_read": False,
    }
    write_json(out_dir / "stress_summary.json", report)
    print("\n=== OOD Stress Summary (mAP % | mean weight/gate) ===", flush=True)
    for rname in rule_names:
        parts = " | ".join(
            f"{lv}={rule_results[rname][lv]['mAP']*100:.2f}% (w={rule_results[rname][lv]['mean_w']:.2f})"
            for lv in OOD_LEVELS
        )
        print(f"  {rname:16s}: {parts}")
    for arm, res in dual_ood.items():
        parts = " | ".join(
            f"{lv}={res['levels'][lv]['mAP']*100:.2f}% (g={res['levels'][lv]['gate_mean']:.3f})"
            for lv in OOD_LEVELS
        )
        print(f"  {arm:16s}: {parts}")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    register_mmdet()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest")

    p_b1 = sub.add_parser("train-b1")
    p_b1.add_argument("--tag", type=str, default="b1-light")
    p_b1.add_argument("--epochs", type=int, default=50)
    p_b1.add_argument("--batch-size", type=int, default=8)
    p_b1.add_argument("--seed", type=int, default=0)
    p_b1.add_argument("--alpha-obj", type=float, default=0.5)
    p_b1.add_argument("--beta-cls", type=float, default=0.05)
    p_b1.add_argument("--tau-z", type=float, default=2.0)
    p_b1.add_argument("--kd-warmup-start", type=int, default=0)
    p_b1.add_argument("--kd-warmup-end", type=int, default=0)

    p_tc = sub.add_parser("train-tclear")
    p_tc.add_argument("--b1-tag", type=str, default="b1-light")
    p_tc.add_argument("--epochs", type=int, default=20)
    p_tc.add_argument("--batch-size", type=int, default=8)
    p_tc.add_argument("--lr", type=float, default=1e-3)
    p_tc.add_argument("--seed", type=int, default=0)

    p_fl = sub.add_parser("train-flearn-v2")
    p_fl.add_argument("--b1-tag", type=str, default="b1-light")
    p_fl.add_argument("--epochs", type=int, default=20)
    p_fl.add_argument("--batch-size", type=int, default=8)
    p_fl.add_argument("--lr", type=float, default=1e-3)
    p_fl.add_argument("--seed", type=int, default=0)

    p_st = sub.add_parser("train-student")
    p_st.add_argument("--arm", choices=["m-cap", "m-priv", "m-full"], required=True)
    p_st.add_argument("--b1-tag", type=str, default="b1-light")
    p_st.add_argument("--epochs", type=int, default=20)
    p_st.add_argument("--batch-size", type=int, default=8)
    p_st.add_argument("--lr", type=float, default=1e-3)
    p_st.add_argument("--seed", type=int, default=0)
    p_st.add_argument("--w-feat", type=float, default=0.5)
    p_st.add_argument("--w-resp-cls", type=float, default=0.10)
    p_st.add_argument("--alpha-obj", type=float, default=0.5)
    p_st.add_argument("--beta-cls", type=float, default=0.05)
    p_st.add_argument("--tau-z", type=float, default=2.0)

    p_od = sub.add_parser("eval-stress")
    p_od.add_argument("--b1-tag", type=str, default="b1-light")
    p_od.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()
    if args.cmd == "selftest":
        cmd_selftest(args)
    elif args.cmd == "train-b1":
        cmd_train_b1(args)
    elif args.cmd == "train-tclear":
        cmd_train_tclear(args)
    elif args.cmd == "train-flearn-v2":
        cmd_train_flearn_v2(args)
    elif args.cmd == "train-student":
        cmd_train_student(args)
    elif args.cmd == "eval-stress":
        cmd_eval_stress(args)


if __name__ == "__main__":
    main()
