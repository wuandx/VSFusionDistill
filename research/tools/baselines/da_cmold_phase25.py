"""DA-CMOLD Phase 2.5: Frozen B1-eq Sonar Floor + Bounded Global-FiLM + Confidence-Coupled DQE-v2.

Strictly adheres to experiment/plans/da-cmold-phase25.md:
- Reuses frozen Phase 2 winning B1* (b1-eq, Val885 66.13% mAP / 78.87% AP75),
  frozen Phase 1 Bcam-deg (9M), and frozen 6:2:2 Bcam-M (25M).
- NEVER reads or evaluates Test885; original repo remains strictly read-only.

Three targeted fixes over Phase 2:
  1. Freeze ENTIRE B1-eq sonar detector (backbone + neck + bbox_head in eval() mode)
     + BoundedGlobalFiLM (0.25 * tanh(dgamma), 0.25 * tanh(dbeta), L2 regularized):
     guarantees exact dinf == B1-eq (66.13% / 78.87%, diff = 0.0) by construction!
  2. Strong-teacher T-Clear-v25 trained on frozen B1-eq + frozen Bcam-M with consistent
     L_det + L_PathA(Bcam-M, b1-eq ratio) equilibrium objective.
  3. Confidence-coupled DQE-v2: g_eff = g_vis * clamp((max_obj - 0.05) / 0.20, 0, 1) * valid
     + 8% generic training-only noise/blur failure negatives supervising g_vis -> 0.

Subcommands:
  selftest          Mandatory 5-part pre-flight check -> runs/da-cmold-phase25/selftest.json
  train-tclear      Train & freeze T-Clear-v25 (20 ep, d0 only, frozen B1-eq + Bcam-M)
  train-flearn      Train & freeze F-Learn-v25 / T-SameCap-v25 (20 ep, no Path A/B)
  train-student     Train M-Cap-v25 / M-Priv-v25 / M-Full-v25
  eval-stress       Zero-training 3-level OOD stress test vs F-Rule-B1
"""

from __future__ import annotations

import argparse
from hashlib import blake2b
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

BCAM_DEG_CKPT = ROOT / "runs/da-cmold-phase1/bcam-deg/raw_epoch_50.pth"
BCAM_M_CKPT = ROOT / "runs/camera-teacher-train2655-val885/train/raw_epoch_50.pth"
B1_EQ_CKPT = ROOT / "runs/da-cmold-phase2/seed-0/b1-eq/raw_epoch_50.pth"
B1_EQ_SHA_PREFIX = "57d95de5"

OUT_ROOT = ROOT / "runs/da-cmold-phase25"

sys.path.insert(0, str(ORIG_REPO))
sys.path.insert(0, str(ROOT / "tools/baselines"))
sys.path.insert(0, str(ROOT / "tools/analysis"))

from da_cmold_models import (  # noqa: E402
    DegradationQualityEstimator,
    SingleStreamYOLOX,
    compute_physical_iqm_vec,
    register_mmdet,
    summarize_camera_head,
)
from run_da_cmold_phase1 import (  # noqa: E402
    DQE_TARGETS,
    LEVELS,
    coco_eval,
    cosine_lr,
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
    train_single_stream,
    write_json,
    xywh_to_xyxy,
)
from da_cmold_phase2 import (  # noqa: E402
    OOD_LEVELS,
    OrderPreservingTADFHead,
    SingleStreamYOLOXM,
    compute_path_a_cmold_loss,
    compute_path_b_privileged_loss,
    degrade_any_bgr,
    load_frozen_bcam_m,
    pack_cached_teacher_ranked,
    precompute_bcam_m_ranked_cache,
    verify_frozen_ckpt,
)

# Generic training turbidity spectrum including 8% generic noise/blur failure negatives
TRAIN_P25_LEVELS = (
    ("d0", 0.20),
    ("cast", 0.14),
    ("d1", 0.14),
    ("d2", 0.14),
    ("d3", 0.14),
    ("d4", 0.08),
    ("noise_fail", 0.08),
    ("dinf", 0.08),
)


# ---------------------------------------------------------------------------
# Phase 2.5 Modules: Confidence-Coupled DQE-v2 & Bounded Global-FiLM
# ---------------------------------------------------------------------------


class ConfidenceCoupledDQE(nn.Module):
    """DQE-v2: Hybrid visual quality gate coupled with smooth camera max_obj safety gate.

    g_vis  = sigmoid(MLP(cam_neck_stats, iqm_vec, cam_conf))
    g_conf = clamp((cam_max_obj - conf_low) / (conf_high - conf_low), 0, 1)
    g_eff  = g_vis * g_conf * valid_mask

    Returns BOTH g_eff (used for fusion) and g_vis (supervised by DQE target so
    g_vis itself learns turbidity monotonicity, cast invariance, and generic
    noise/blur rejection).
    """

    def __init__(
        self,
        neck_channels: int = 128,
        num_levels: int = 3,
        iqm_dim: int = 6,
        conf_dim: int = 4,
        conf_low: float = 0.05,
        conf_high: float = 0.25,
    ):
        super().__init__()
        self.base = DegradationQualityEstimator(
            neck_channels=neck_channels,
            num_levels=num_levels,
            iqm_dim=iqm_dim,
            conf_dim=conf_dim,
        )
        self.conf_low = float(conf_low)
        self.conf_high = float(conf_high)

    def forward(
        self,
        cam_feats: Sequence[torch.Tensor],
        iqm_vec: torch.Tensor,
        cam_conf: torch.Tensor,
        camera_valid: Optional[torch.Tensor] = None,
        cam_img_max: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g_vis = self.base(
            cam_feats=cam_feats,
            iqm_vec=iqm_vec,
            cam_conf=cam_conf,
            camera_valid=camera_valid,
            cam_img_max=cam_img_max,
        )
        cam_max_obj = cam_conf[:, 0]
        g_conf = ((cam_max_obj - self.conf_low) / max(self.conf_high - self.conf_low, 1e-6)).clamp(0.0, 1.0)
        g_eff = g_vis * g_conf
        return g_eff, g_vis


class BoundedGlobalFiLM(nn.Module):
    """Bounded residual Global-FiLM for frozen B1-eq sonar neck/head stability.

    F_tilde_l = F_son_l * (1 + scale * g * tanh(dgamma_l)) + scale * g * tanh(dbeta_l)
    - Exact identity at g == 0 (diff == 0.0).
    - Zero-initialized heads so epoch 0 starts identically at B1-eq (66.13% / 78.87%).
    - Returns (modulated_feats, residual_reg) for smooth L2 regularization.
    """

    def __init__(
        self,
        cam_channels: int = 128,
        son_channels: int = 128,
        num_levels: int = 3,
        residual_scale: float = 0.25,
    ):
        super().__init__()
        self.residual_scale = float(residual_scale)
        in_dim = cam_channels * 2 * num_levels
        self.ctx = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
        )
        self.film_heads = nn.ModuleList()
        for _ in range(num_levels):
            lin = nn.Linear(128, son_channels * 2)
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.film_heads.append(lin)

    def forward(
        self,
        cam_feats: Sequence[torch.Tensor],
        son_feats: Sequence[torch.Tensor],
        gate: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        pooled = [torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1) for f in cam_feats]
        ctx = self.ctx(torch.cat(pooled, dim=1))
        g = gate[:, None, None, None]
        s = self.residual_scale

        out: List[torch.Tensor] = []
        reg_acc = ctx.new_zeros(())
        for f_son, head in zip(son_feats, self.film_heads):
            params = head(ctx)
            raw_g, raw_b = params.chunk(2, dim=1)
            dgamma = torch.tanh(raw_g)
            dbeta = torch.tanh(raw_b)
            reg_acc = reg_acc + (dgamma.square().mean() + dbeta.square().mean())
            f_mod = f_son * (1.0 + s * g * dgamma[:, :, None, None]) + (s * g * dbeta[:, :, None, None])
            out.append(f_mod)
        return out, reg_acc / float(len(son_feats))


class DACMOLDPhase25Model(nn.Module):
    """Phase 2.5 Dual-Stream Model with 100% Frozen B1-eq Sonar + DQE-v2 + BoundedGlobalFiLM (+ optional TADF)."""

    def __init__(
        self,
        camera_arch: str = "s",
        always_clear: bool = False,
        num_classes: int = 3,
        film_scale: float = 0.25,
        use_tadf: bool = True,
    ):
        super().__init__()
        assert camera_arch in ("s", "m")
        self.camera_arch = camera_arch
        self.always_clear = always_clear
        self.num_classes = num_classes
        self.use_tadf = use_tadf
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
            else ConfidenceCoupledDQE(neck_channels=cam_ch, num_levels=3, conf_low=0.05, conf_high=0.25)
        )
        self.film = BoundedGlobalFiLM(
            cam_channels=cam_ch, son_channels=128, num_levels=3, residual_scale=film_scale
        )
        self.tadf = OrderPreservingTADFHead(num_classes=num_classes, hidden_dim=32) if use_tadf else None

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
        """Freeze ENTIRE camera branch AND ENTIRE B1-eq sonar branch (backbone+neck+head)."""
        for p in self.camera.parameters():
            p.requires_grad = False
        self.camera.eval()

        for p in self.sonar.parameters():
            p.requires_grad = False
        self.sonar.eval()

        fusion_params: List[nn.Parameter] = []
        if self.dqe is not None:
            for p in self.dqe.parameters():
                p.requires_grad = True
                fusion_params.append(p)
        for p in self.film.parameters():
            p.requires_grad = True
            fusion_params.append(p)
        if self.tadf is not None:
            for p in self.tadf.parameters():
                p.requires_grad = True
                fusion_params.append(p)
        return fusion_params

    def freeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def set_train_modes(self) -> None:
        self.train()
        self.camera.eval()
        self.sonar.eval()  # Keeps ALL sonar BN stats & weights strictly frozen!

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

        # Frozen B1-eq sonar backbone + neck in no_grad (exact dinf floor!)
        with torch.no_grad():
            son_feats = list(self.sonar.extract_feat(sonar_imgs))

        if cam_imgs is None:
            gate = torch.zeros(B, device=device, dtype=sonar_imgs.dtype)
            with torch.no_grad():
                son_cls, son_bbox, son_obj = self.sonar.bbox_head(son_feats)
            outs = (list(son_cls), list(son_bbox), list(son_obj))
            return {
                "son_feats": son_feats,
                "mod_son_feats": son_feats,
                "raw_head_outs": outs,
                "fused_outs": outs,
                "gate": gate,
                "gate_vis": gate,
                "film_reg": sonar_imgs.new_zeros(()),
            }

        cam_img_max = cam_imgs.amax(dim=(1, 2, 3))
        with torch.no_grad():
            cam_feats = self.camera.extract_feat(cam_imgs)
            cam_cls, _, cam_obj = self.camera.bbox_head(cam_feats)
            cam_evid, cam_conf = summarize_camera_head(cam_cls, cam_obj, cam_valid_hw)

        if self.always_clear:
            gate_vis = torch.ones(B, device=device, dtype=sonar_imgs.dtype)
            if camera_valid is not None:
                gate_vis = gate_vis * camera_valid.to(gate_vis.dtype)
            gate_vis = gate_vis * (cam_img_max > 1e-6).to(gate_vis.dtype)
            gate = gate_vis
        else:
            assert self.dqe is not None
            gate, gate_vis = self.dqe(
                cam_feats=cam_feats,
                iqm_vec=cam_iqm,
                cam_conf=cam_conf,
                camera_valid=camera_valid,
                cam_img_max=cam_img_max,
            )

        mod_son_feats, film_reg = self.film(cam_feats, son_feats, gate)
        # Forward through frozen bbox_head WITH autograd so gradients flow into BoundedGlobalFiLM & DQE-v2!
        son_cls, son_bbox, son_obj = self.sonar.bbox_head(mod_son_feats)

        if self.tadf is not None:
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
        else:
            fused_cls = list(son_cls)
            fused_obj = list(son_obj)
        return {
            "son_feats": son_feats,
            "mod_son_feats": mod_son_feats,
            "raw_head_outs": (list(son_cls), list(son_bbox), list(son_obj)),
            "fused_outs": (fused_cls, list(son_bbox), fused_obj),
            "gate": gate,
            "gate_vis": gate_vis,
            "cam_max_obj": cam_conf[:, 0],
            "film_reg": film_reg,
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
# Generic Training-Only Failure Negative Transform (Independent of OOD Eval)
# ---------------------------------------------------------------------------


def make_generic_noise_fail_bgr(img_bgr: np.ndarray, seed: int) -> np.ndarray:
    """Generic camera failure sample (heavy blur OR strong sensor noise) for DQE-v2 training."""
    rng = np.random.default_rng(seed)
    if rng.random() < 0.5:
        # Generic heavy Gaussian sensor noise (teaches DQE-v2 not to trust Laplacian spikes!)
        std = float(rng.uniform(25.0, 60.0))
        att = float(rng.uniform(0.15, 0.50))
        base = img_bgr.astype(np.float32) * att + float(rng.uniform(30.0, 120.0)) * (1.0 - att)
        noisy = base + rng.normal(0.0, std, size=img_bgr.shape).astype(np.float32)
        return np.clip(noisy, 1.0, 255.0).astype(np.uint8)
    else:
        # Generic heavy defocus blur + low contrast
        sigma = float(rng.uniform(6.0, 12.0))
        att = float(rng.uniform(0.10, 0.35))
        veil = float(rng.uniform(20.0, 90.0))
        base = np.clip(img_bgr.astype(np.float32) * att + veil * (1.0 - att), 1.0, 255.0).astype(np.uint8)
        return cv2.GaussianBlur(base, ksize=(0, 0), sigmaX=sigma)


class PairedPhase25Dataset(Dataset):
    """Paired dataset for Phase 2.5 with optional generic noise_fail negatives."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        train: bool,
        seed: int = 0,
        fixed_level: str = "d0",
        always_clear: bool = False,
        return_d0_pair: bool = False,
        son_cls_drop_prob: float = 0.25,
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
                u = det_float(f"p25-lvl:{self.seed}:{self.epoch}:{sid}")
                level = sample_weighted(u, TRAIN_P25_LEVELS)
                cam_valid = (level != "dinf")
                dseed = det_int(f"p25-dseed:{self.seed}:{self.epoch}:{sid}")
        else:
            level = self.fixed_level
            cam_valid = (level != "dinf")
            dseed = 0

        if level == "noise_fail":
            cam_deg = make_generic_noise_fail_bgr(cam_bgr_d0, seed=dseed)
            dqe_tgt = 0.0
        else:
            cam_deg = degrade_any_bgr(cam_bgr_d0, sample_id=sid, level=level, seed=dseed)
            dqe_tgt = float(DQE_TARGETS.get(level, 0.0))

        iqm_deg = compute_physical_iqm_vec(cam_deg) if cam_valid else np.zeros(6, dtype=np.float32)

        son_cls_drop = 0.0
        if self.train and cam_valid and level in ("d0", "cast", "d1", "d2", "d3"):
            if det_float(f"p25-son-drop:{self.seed}:{self.epoch}:{sid}") < self.son_cls_drop_prob:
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
            "dqe_target": dqe_tgt,
            "is_usable_cam": float(cam_valid and level != "noise_fail"),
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


def collate_p25(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "son_imgs": torch.stack([b["son_img"] for b in batch], dim=0),
        "cam_imgs": torch.stack([b["cam_img"] for b in batch], dim=0),
        "iqm_vecs": torch.stack([b["iqm_vec"] for b in batch], dim=0),
        "cam_valid_hw": [b["cam_valid_hw"] for b in batch],
        "cam_valid": torch.tensor([b["cam_valid"] for b in batch], dtype=torch.float32),
        "dqe_target": torch.tensor([b["dqe_target"] for b in batch], dtype=torch.float32),
        "is_usable_cam": torch.tensor([b["is_usable_cam"] for b in batch], dtype=torch.float32),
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
# Eval & Latency Helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_p25_levels(
    model: DACMOLDPhase25Model,
    val_recs: List[Dict[str, Any]],
    son_coco: COCO,
    device: torch.device,
    levels: Sequence[str] = LEVELS,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    model.eval()
    sweep: Dict[str, Any] = {}
    for lv in levels:
        ds = PairedPhase25Dataset(val_recs, train=False, fixed_level=lv, always_clear=False, return_d0_pair=False)
        dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_p25)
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
            f"AP75={m['AP75']*100:5.2f}% | g_eff={sweep[lv]['gate_mean']:.4f} ± {sweep[lv]['gate_std']:.4f}",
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
def benchmark_latency_p25(model: DACMOLDPhase25Model, device: torch.device, n_runs: int = 100) -> Dict[str, float]:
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
# Subcommand 1: Mandatory 5-Part Pre-flight Self-Test
# ---------------------------------------------------------------------------


def cmd_selftest(args) -> None:
    set_seed(0)
    device = torch.device("cuda")
    b1_sha = file_sha256(B1_EQ_CKPT)
    assert b1_sha.startswith(B1_EQ_SHA_PREFIX), f"B1-eq SHA mismatch: {b1_sha}"
    cam_deg_sha = verify_frozen_ckpt(BCAM_DEG_CKPT)
    cam_m, cam_m_sha = load_frozen_bcam_m(device)

    records = load_paired_records("train")[:8]
    ds = PairedPhase25Dataset(records, train=True, seed=0, always_clear=False, return_d0_pair=True)
    dl = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_p25)
    batch = next(iter(dl))

    son_imgs = batch["son_imgs"].to(device)
    cam_imgs = batch["cam_imgs"].to(device)
    cam_imgs_d0 = batch["cam_imgs_d0"].to(device)
    iqm_vecs = batch["iqm_vecs"].to(device)
    iqm_vecs_d0 = batch["iqm_vecs_d0"].to(device)
    cam_valid_hw = batch["cam_valid_hw"]
    son_valid_hw = [m["img_shape"] for m in batch["son_metas"]]
    gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

    # 1, 2, 3: Zero-poisoning bypass + TADF-ClsOnly obj invariance + DQE-v2 max_obj<=0.05 confidence safety
    stu = DACMOLDPhase25Model(camera_arch="s", always_clear=False, num_classes=3, film_scale=0.25).to(device)
    stu.load_branches(B1_EQ_CKPT, BCAM_DEG_CKPT)
    nn.init.normal_(stu.tadf.out_conv.weight, std=0.25)
    nn.init.normal_(stu.tadf.out_conv.bias, std=0.25)
    for h in stu.film.film_heads:
        nn.init.normal_(h.weight, std=0.25)
        nn.init.normal_(h.bias, std=0.25)
    stu.eval()

    with torch.no_grad():
        ref_cls, ref_box, ref_obj = stu.sonar.forward_head(son_imgs)

        # (A) dinf all-zero camera
        out_z = stu.forward_detailed(
            son_imgs, torch.zeros_like(cam_imgs_d0), torch.zeros_like(iqm_vecs_d0), cam_valid_hw, camera_valid=None
        )
        diff_dinf = max(
            max((a - b).abs().max().item() for a, b in zip(out_z["fused_outs"][0], ref_cls)),
            max((a - b).abs().max().item() for a, b in zip(out_z["fused_outs"][1], ref_box)),
            max((a - b).abs().max().item() for a, b in zip(out_z["fused_outs"][2], ref_obj)),
        )
        # (B) camera_valid=False with non-zero d0 camera
        out_f = stu.forward_detailed(
            son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw,
            camera_valid=torch.zeros(son_imgs.shape[0], device=device),
        )
        diff_vf = max(
            max((a - b).abs().max().item() for a, b in zip(out_f["fused_outs"][0], ref_cls)),
            max((a - b).abs().max().item() for a, b in zip(out_f["fused_outs"][1], ref_box)),
            max((a - b).abs().max().item() for a, b in zip(out_f["fused_outs"][2], ref_obj)),
        )
        # (C) Active d0 camera: TADF-ClsOnly modifies cls, NEVER modifies spatial obj
        out_a = stu.forward_detailed(
            son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw,
            camera_valid=torch.ones(son_imgs.shape[0], device=device),
        )
        tadf_cls_diff = max((a - b).abs().max().item() for a, b in zip(out_a["fused_outs"][0], out_a["raw_head_outs"][0]))
        tadf_obj_diff = max((a - b).abs().max().item() for a, b in zip(out_a["fused_outs"][2], out_a["raw_head_outs"][2]))

        # (D) High-frequency pure noise image (non-zero, huge Laplacian, camera blind max_obj < 0.05)
        rng = np.random.default_rng(42)
        noise_imgs, noise_iqms = [], []
        for _ in range(son_imgs.shape[0]):
            n_bgr = rng.integers(10, 245, size=(360, 640, 3), dtype=np.uint8)
            noise_iqms.append(torch.from_numpy(compute_physical_iqm_vec(n_bgr)).float())
            pad, _, _, _ = letterbox_bgr(n_bgr, 640)
            noise_imgs.append(torch.from_numpy(pad).permute(2, 0, 1).float())
        noise_cam = torch.stack(noise_imgs, dim=0).to(device)
        noise_iqm = torch.stack(noise_iqms, dim=0).to(device)
        out_n = stu.forward_detailed(
            son_imgs, noise_cam, noise_iqm, cam_valid_hw,
            camera_valid=torch.ones(son_imgs.shape[0], device=device),
        )
        noise_max_obj = float(out_n["cam_max_obj"].max().item())
        noise_gate_eff = float(out_n["gate"].abs().max().item())
        noise_diff = max(
            max((a - b).abs().max().item() for a, b in zip(out_n["fused_outs"][0], ref_cls)),
            max((a - b).abs().max().item() for a, b in zip(out_n["fused_outs"][1], ref_box)),
            max((a - b).abs().max().item() for a, b in zip(out_n["fused_outs"][2], ref_obj)),
        )

        assert diff_dinf == 0.0 and float(out_z["gate"].abs().max()) == 0.0
        assert diff_vf == 0.0 and float(out_f["gate"].abs().max()) == 0.0
        assert tadf_cls_diff > 1e-4 and tadf_obj_diff == 0.0
        assert noise_max_obj < 0.05 and noise_gate_eff == 0.0 and noise_diff == 0.0, (
            f"DQE-v2 noise safety failed: max_obj={noise_max_obj}, g_eff={noise_gate_eff}, diff={noise_diff}"
        )

    # 4 & 5: Gradient flow through frozen B1-eq bbox_head + 100% frozen immutability after opt.step()
    t_clear = DACMOLDPhase25Model(camera_arch="m", always_clear=True, num_classes=3, film_scale=0.25).to(device)
    t_clear.load_branches(B1_EQ_CKPT, BCAM_M_CKPT)
    nn.init.normal_(t_clear.tadf.out_conv.weight, std=0.05)
    for h in t_clear.film.film_heads:
        nn.init.normal_(h.weight, std=0.05)
    t_clear.freeze_all()

    student = DACMOLDPhase25Model(camera_arch="s", always_clear=False, num_classes=3, film_scale=0.25).to(device)
    student.load_branches(B1_EQ_CKPT, BCAM_DEG_CKPT)
    fusion_params = student.configure_trainable()
    student.set_train_modes()

    frozen_snap = {
        "stu_sonar_all": [p.detach().clone() for p in student.sonar.parameters()],
        "stu_camera_all": [p.detach().clone() for p in student.camera.parameters()],
        "t_clear_all": [p.detach().clone() for p in t_clear.parameters()],
        "bcam_m_all": [p.detach().clone() for p in cam_m.parameters()],
    }

    opt = torch.optim.AdamW(fusion_params, lr=3e-4, weight_decay=1e-3)
    valid_true = torch.ones(son_imgs.shape[0], device=device)

    with torch.no_grad():
        tm_cls, _, tm_obj = cam_m.forward_head(cam_imgs_d0)
        from da_cmold_phase2 import select_confident_ranked
        tea_ranked = select_confident_ranked(tm_cls, tm_obj, cam_valid_hw, min_obj=0.10)
        t_out = t_clear.forward_detailed(son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw, camera_valid=valid_true)

    s_out = student.forward_detailed(
        son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw,
        camera_valid=valid_true, sonar_cls_drop_mask=valid_true,
    )
    det_losses = student.sonar.bbox_head.loss_by_feat(*s_out["fused_outs"], gts, batch["son_metas"])
    loss_det = det_losses["loss_cls"] + det_losses["loss_obj"] + det_losses["loss_bbox"]
    pa = compute_path_a_cmold_loss(
        s_out["fused_outs"][0], s_out["fused_outs"][2], son_valid_hw, tea_ranked,
        alpha_obj=0.5, beta_cls=0.25, tau_z=2.0, min_obj=0.10,
    )
    pb = compute_path_b_privileged_loss(
        stu_feats=s_out["mod_son_feats"],
        tea_feats=t_out["mod_son_feats"],
        stu_fused_cls=s_out["fused_outs"][0],
        tea_fused_cls=t_out["fused_outs"][0],
        tea_obj=t_out["fused_outs"][2],
        son_valid_hw=son_valid_hw,
        w_feat=0.5, w_cos=0.5, w_resp_cls=0.10, tau_z=2.0,
    )
    loss_dqe = F.smooth_l1_loss(s_out["gate_vis"], batch["dqe_target"].to(device))
    loss_total = loss_det + pa["kd/loss_obj"] + pa["kd/loss_cls_zscore"] + pb["priv/loss_total"] + 0.5 * loss_dqe + 0.01 * s_out["film_reg"]
    assert torch.isfinite(loss_total)

    opt.zero_grad(set_to_none=True)
    loss_total.backward()

    def grad_norm(mod: nn.Module) -> float:
        return math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in mod.parameters() if p.grad is not None))

    gn = {"dqe": grad_norm(student.dqe), "film": grad_norm(student.film), "tadf": grad_norm(student.tadf)}
    for k, v in gn.items():
        assert math.isfinite(v) and v > 0.0, f"Invalid grad norm on {k}: {v}"

    opt.step()

    frozen_checks = {}
    for name, mod in (
        ("stu_sonar_all", student.sonar),
        ("stu_camera_all", student.camera),
        ("t_clear_all", t_clear),
        ("bcam_m_all", cam_m),
    ):
        any_grad = any(p.grad is not None for p in mod.parameters())
        max_delta = max((p.detach() - p0).abs().max().item() for p, p0 in zip(mod.parameters(), frozen_snap[name]))
        assert not any_grad and max_delta == 0.0, f"{name} mutated! grad={any_grad}, delta={max_delta}"
        frozen_checks[name] = {"any_grad": any_grad, "max_param_delta": max_delta}

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "frozen_ckpts_sha256": {
            "b1_eq": b1_sha[:16],
            "bcam_deg": cam_deg_sha[:16],
            "bcam_m": cam_m_sha[:16],
        },
        "zero_poisoning_gate": {"dinf_max_diff": diff_dinf, "camera_valid_false_max_diff": diff_vf},
        "tadf_order_preserving_gate": {"active_cls_max_diff": tadf_cls_diff, "active_obj_max_diff": tadf_obj_diff},
        "dqe_v2_noise_safety_gate": {
            "noise_cam_max_obj": noise_max_obj,
            "noise_gate_eff_max": noise_gate_eff,
            "noise_sonar_max_diff": noise_diff,
        },
        "smoke_losses": {
            "det": float(loss_det.item()),
            "path_a_obj": float(pa["kd/loss_obj"].item()),
            "path_a_clsZ": float(pa["kd/loss_cls_zscore"].item()),
            "path_b_total": float(pb["priv/loss_total"].item()),
            "dqe": float(loss_dqe.item()),
            "total": float(loss_total.item()),
        },
        "trainable_grad_norms": gn,
        "trainable_params": sum(p.numel() for p in fusion_params),
        "frozen_immutability": frozen_checks,
        "test_content_read": False,
        "passed": True,
    }
    write_json(OUT_ROOT / "selftest.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n[PHASE 2.5 SELFTEST] ALL 5 MANDATORY GATES PASSED!", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: Train & Freeze T-Clear-v25
# ---------------------------------------------------------------------------


def resolve_b1_ckpt(seed: int) -> Tuple[Path, str]:
    """Resolve per-seed frozen B1-eq checkpoint (strictly matching seed; verifies SHA on seed 0)."""
    ckpt = ROOT / f"runs/da-cmold-phase2/seed-{seed}/b1-eq/raw_epoch_50.pth"
    assert ckpt.exists(), f"Missing seed-{seed} B1-eq checkpoint: {ckpt}"
    sha = file_sha256(ckpt)
    if seed == 0:
        assert sha.startswith(B1_EQ_SHA_PREFIX), (
            f"Seed-0 B1-eq SHA mismatch: got {sha[:12]}, expected {B1_EQ_SHA_PREFIX}"
        )
    return ckpt, sha


def cmd_train_b0(args) -> None:
    """Train pure-sonar B0 baseline for seed > 0 (reuses exact Phase 1 train_single_stream)."""
    assert args.seed > 0, "Seed 0 B0 already exists at runs/da-cmold-phase1/b0-sonar/raw_epoch_50.pth"
    out_dir = OUT_ROOT / f"seed-{args.seed}/b0-sonar"
    train_single_stream(
        modality="sonar",
        out_dir=out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        use_deg_aug=False,
        use_flip=True,
    )


def cmd_train_tclear(args) -> None:
    set_seed(args.seed)
    device = torch.device("cuda")
    b1_ckpt, b1_sha = resolve_b1_ckpt(args.seed)
    cam_m, cam_m_sha = load_frozen_bcam_m(device)

    use_tadf = not args.no_tadf
    arm_name = "t-clear-film" if not use_tadf else "t-clear-v25"
    out_dir = OUT_ROOT / f"seed-{args.seed}" / arm_name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs = load_paired_records("train")
    val_recs = load_paired_records("val")
    son_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))

    tea_ranked_cache = precompute_bcam_m_ranked_cache(cam_m, train_recs, device, min_obj=0.10, batch_size=16)
    del cam_m
    torch.cuda.empty_cache()

    model = DACMOLDPhase25Model(
        camera_arch="m", always_clear=True, num_classes=3, film_scale=args.film_scale, use_tadf=use_tadf
    ).to(device)
    model.load_branches(b1_ckpt, BCAM_M_CKPT)
    fusion_params = model.configure_trainable()
    opt = torch.optim.AdamW(fusion_params, lr=args.lr, weight_decay=1e-3)

    img_cache = preload_image_bytes(train_recs, ["sonar_path", "camera_path"])
    ds = PairedPhase25Dataset(
        train_recs, train=True, seed=args.seed, always_clear=True,
        return_d0_pair=False, son_cls_drop_prob=(0.25 if use_tadf else 0.0), img_cache=img_cache,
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
            pin_memory=True, collate_fn=collate_p25, generator=gen,
        )
        model.set_train_modes()
        ep_det = ep_pa = ep_reg = 0.0
        n_b = 0
        ep_t0 = time.time()
        for batch in dl:
            lr_now = cosine_lr(global_step, total_steps, args.lr, args.lr * 0.05)
            opt.param_groups[0]["lr"] = lr_now

            son_imgs = batch["son_imgs"].to(device, non_blocking=True)
            cam_imgs = batch["cam_imgs"].to(device, non_blocking=True)
            iqm_vecs = batch["iqm_vecs"].to(device, non_blocking=True)
            cam_valid = batch["cam_valid"].to(device, non_blocking=True)
            son_drop = batch["son_cls_drop"].to(device, non_blocking=True)
            son_valid_hw = [m["img_shape"] for m in batch["son_metas"]]
            gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

            out = model.forward_detailed(
                son_imgs, cam_imgs, iqm_vecs, batch["cam_valid_hw"],
                camera_valid=cam_valid, sonar_cls_drop_mask=son_drop,
            )
            det_losses = model.sonar.bbox_head.loss_by_feat(*out["fused_outs"], gts, batch["son_metas"])
            loss_det = det_losses["loss_cls"] + det_losses["loss_obj"] + det_losses["loss_bbox"]

            tea_ranked = pack_cached_teacher_ranked(batch["sample_ids"], tea_ranked_cache, device)
            pa = compute_path_a_cmold_loss(
                out["fused_outs"][0], out["fused_outs"][2], son_valid_hw, tea_ranked,
                alpha_obj=0.5, beta_cls=0.25, tau_z=2.0, min_obj=0.10,
            )
            loss_pa = pa["kd/loss_obj"] + pa["kd/loss_cls_zscore"]
            loss = loss_det + loss_pa + args.lambda_film * out["film_reg"]

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fusion_params, max_norm=5.0)
            opt.step()

            ep_det += float(loss_det.item())
            ep_pa += float(loss_pa.item())
            ep_reg += float(out["film_reg"].item())
            n_b += 1
            global_step += 1

        print(
            f"[T-Clear-v25] ep {ep+1:02d}/{args.epochs} | det={ep_det/n_b:.4f} pathA={ep_pa/n_b:.4f} "
            f"film_reg={ep_reg/n_b:.4f} | lr={lr_now:.6f} | {time.time()-ep_t0:.1f}s",
            flush=True,
        )
        if (ep + 1) in (10, args.epochs):
            val_hist[str(ep + 1)] = evaluate_p25_levels(
                model, val_recs, son_coco, device, levels=("d0", "dinf"),
                out_dir=out_dir if (ep + 1) == args.epochs else None,
            )

    raw_path = out_dir / f"raw_epoch_{args.epochs}.pth"
    torch.save(
        {
            "state_dict": model.state_dict(), "camera_arch": "m", "always_clear": True,
            "film_scale": args.film_scale, "use_tadf": use_tadf,
        },
        str(raw_path),
    )
    status = {
        "arm": arm_name,
        "use_tadf": use_tadf,
        "seed": args.seed,
        "epochs": args.epochs,
        "updates": global_step,
        "b1_ckpt": str(b1_ckpt),
        "b1_sha256": b1_sha,
        "bcam_m_ckpt": str(BCAM_M_CKPT),
        "bcam_m_sha256": cam_m_sha,
        "trainable_params": sum(p.numel() for p in fusion_params),
        "film_scale": args.film_scale,
        "lambda_film": args.lambda_film,
        "lr": args.lr,
        "raw_ckpt": str(raw_path),
        "raw_sha256": file_sha256(raw_path),
        "elapsed_seconds": time.time() - t0,
        "val_history": val_hist,
        "final_val885": val_hist[str(args.epochs)],
        "test_content_read": False,
    }
    write_json(out_dir / "status.json", status)
    d0 = status["final_val885"]["levels"]["d0"]
    di = status["final_val885"]["levels"]["dinf"]
    print(f"[T-Clear-v25 DONE] d0={d0['mAP']*100:.2f}% (AP75={d0['AP75']*100:.2f}%) | dinf={di['mAP']*100:.2f}%", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3 & 4: Train F-Learn-v25 / M-Cap-v25 / M-Priv-v25 / M-Full-v25
# ---------------------------------------------------------------------------


def train_p25_student(
    arm: str,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    film_scale: float,
    lambda_film: float,
    w_feat: float,
    w_resp_cls: float,
    use_tadf: bool = True,
) -> None:
    assert arm in ("f-learn-v25", "m-cap-v25", "m-priv-v25", "m-full-v25", "f-learn-film", "m-cap-film", "m-priv-film", "m-full-film")
    set_seed(seed)
    device = torch.device("cuda")
    b1_ckpt, b1_sha = resolve_b1_ckpt(seed)
    cam_deg_sha = verify_frozen_ckpt(BCAM_DEG_CKPT)

    seed_dir = OUT_ROOT / f"seed-{seed}"
    out_dir = seed_dir / arm
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs = load_paired_records("train")
    val_recs = load_paired_records("val")
    son_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))

    fusion_teacher: Optional[DACMOLDPhase25Model] = None
    teacher_ckpt: Optional[Path] = None
    teacher_sees_d0 = False
    tea_ranked_cache = None

    if arm in ("m-cap-v25", "m-priv-v25", "m-cap-film", "m-priv-film"):
        same_t_name = "f-learn-film" if arm.endswith("-film") else "f-learn-v25"
        teacher_ckpt = seed_dir / same_t_name / "raw_epoch_20.pth"
        assert teacher_ckpt.exists(), f"Train {same_t_name} first! Missing {teacher_ckpt}"
        t_sd = torch.load(str(teacher_ckpt), map_location="cpu", weights_only=False)
        fusion_teacher = DACMOLDPhase25Model(
            camera_arch="s", always_clear=False, num_classes=3,
            film_scale=t_sd.get("film_scale", film_scale), use_tadf=t_sd.get("use_tadf", use_tadf),
        ).to(device)
        fusion_teacher.load_state_dict(t_sd["state_dict"], strict=True)
        fusion_teacher.freeze_all()
        teacher_sees_d0 = arm.startswith("m-priv")
    elif arm in ("m-full-v25", "m-full-film"):
        clear_t_name = "t-clear-film" if arm.endswith("-film") else "t-clear-v25"
        teacher_ckpt = seed_dir / clear_t_name / "raw_epoch_20.pth"
        assert teacher_ckpt.exists(), f"Train {clear_t_name} first! Missing {teacher_ckpt}"
        t_sd = torch.load(str(teacher_ckpt), map_location="cpu", weights_only=False)
        fusion_teacher = DACMOLDPhase25Model(
            camera_arch="m", always_clear=True, num_classes=3,
            film_scale=t_sd.get("film_scale", film_scale), use_tadf=t_sd.get("use_tadf", use_tadf),
        ).to(device)
        fusion_teacher.load_state_dict(t_sd["state_dict"], strict=True)
        fusion_teacher.freeze_all()
        teacher_sees_d0 = True

        cam_m, _ = load_frozen_bcam_m(device)
        tea_ranked_cache = precompute_bcam_m_ranked_cache(cam_m, train_recs, device, min_obj=0.10, batch_size=16)
        del cam_m
        torch.cuda.empty_cache()

    model = DACMOLDPhase25Model(
        camera_arch="s", always_clear=False, num_classes=3, film_scale=film_scale, use_tadf=use_tadf
    ).to(device)
    model.load_branches(b1_ckpt, BCAM_DEG_CKPT)
    fusion_params = model.configure_trainable()
    opt = torch.optim.AdamW(fusion_params, lr=lr, weight_decay=1e-3)

    img_cache = preload_image_bytes(train_recs, ["sonar_path", "camera_path"])
    ds = PairedPhase25Dataset(
        train_recs, train=True, seed=seed, always_clear=False,
        return_d0_pair=teacher_sees_d0, son_cls_drop_prob=(0.25 if use_tadf else 0.0), img_cache=img_cache,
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
            pin_memory=True, collate_fn=collate_p25, generator=gen,
        )
        model.set_train_modes()
        ep_det = ep_dqe = ep_pa = ep_pb = ep_reg = 0.0
        n_b = 0
        ep_t0 = time.time()
        for batch in dl:
            lr_now = cosine_lr(global_step, total_steps, lr, lr * 0.05)
            opt.param_groups[0]["lr"] = lr_now

            son_imgs = batch["son_imgs"].to(device, non_blocking=True)
            cam_imgs = batch["cam_imgs"].to(device, non_blocking=True)
            iqm_vecs = batch["iqm_vecs"].to(device, non_blocking=True)
            cam_valid = batch["cam_valid"].to(device, non_blocking=True)
            dqe_tgt = batch["dqe_target"].to(device, non_blocking=True)
            usable_mask = batch["is_usable_cam"].to(device, non_blocking=True) > 0.5
            son_drop = batch["son_cls_drop"].to(device, non_blocking=True)
            son_valid_hw = [m["img_shape"] for m in batch["son_metas"]]
            gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

            s_out = model.forward_detailed(
                son_imgs, cam_imgs, iqm_vecs, batch["cam_valid_hw"],
                camera_valid=cam_valid, sonar_cls_drop_mask=son_drop,
            )
            det_losses = model.sonar.bbox_head.loss_by_feat(*s_out["fused_outs"], gts, batch["son_metas"])
            loss_det = det_losses["loss_cls"] + det_losses["loss_obj"] + det_losses["loss_bbox"]

            # Supervise g_vis on all non-dinf samples (including noise_fail -> 0.0!)
            v_mask = cam_valid > 0.5
            loss_dqe = (
                F.smooth_l1_loss(s_out["gate_vis"][v_mask], dqe_tgt[v_mask])
                if v_mask.any()
                else son_imgs.new_zeros(())
            )

            loss = loss_det + 0.5 * loss_dqe + lambda_film * s_out["film_reg"]
            loss_pa_v = 0.0
            loss_pb_v = 0.0

            # Path B ONLY on usable camera frames (d0..d4, cast; not dinf/noise_fail where g=0)
            if fusion_teacher is not None and usable_mask.any():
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
                u_idx = torch.nonzero(usable_mask, as_tuple=False).squeeze(-1)
                u_hw = [son_valid_hw[i] for i in u_idx.tolist()]
                pb = compute_path_b_privileged_loss(
                    stu_feats=[f[u_idx] for f in s_out["mod_son_feats"]],
                    tea_feats=[f[u_idx] for f in t_out["mod_son_feats"]],
                    stu_fused_cls=[c[u_idx] for c in s_out["fused_outs"][0]],
                    tea_fused_cls=[c[u_idx] for c in t_out["fused_outs"][0]],
                    tea_obj=[o[u_idx] for o in t_out["fused_outs"][2]],
                    son_valid_hw=u_hw,
                    w_feat=w_feat, w_cos=0.5, w_resp_cls=w_resp_cls, tau_z=2.0,
                )
                loss = loss + pb["priv/loss_total"]
                loss_pb_v = float(pb["priv/loss_total"].item())

            # Path A on fused head for M-Full (consistent b1-eq equilibrium on usable camera frames!)
            if arm in ("m-full-v25", "m-full-film") and tea_ranked_cache is not None and usable_mask.any():
                u_idx = torch.nonzero(usable_mask, as_tuple=False).squeeze(-1)
                u_ids = [batch["sample_ids"][i] for i in u_idx.tolist()]
                u_hw = [son_valid_hw[i] for i in u_idx.tolist()]
                tea_ranked = pack_cached_teacher_ranked(u_ids, tea_ranked_cache, device)
                pa = compute_path_a_cmold_loss(
                    [c[u_idx] for c in s_out["fused_outs"][0]],
                    [o[u_idx] for o in s_out["fused_outs"][2]],
                    u_hw, tea_ranked,
                    alpha_obj=0.5, beta_cls=0.25, tau_z=2.0, min_obj=0.10,
                )
                loss_pa = pa["kd/loss_obj"] + pa["kd/loss_cls_zscore"]
                loss = loss + loss_pa
                loss_pa_v = float(loss_pa.item())

            if not torch.isfinite(loss):
                raise RuntimeError(f"[{arm}] Non-finite loss at ep {ep+1}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fusion_params, max_norm=5.0)
            opt.step()

            ep_det += float(loss_det.item())
            ep_dqe += float(loss_dqe.item())
            ep_pa += loss_pa_v
            ep_pb += loss_pb_v
            ep_reg += float(s_out["film_reg"].item())
            n_b += 1
            global_step += 1

        print(
            f"[{arm}] ep {ep+1:02d}/{epochs} | det={ep_det/n_b:.4f} dqe={ep_dqe/n_b:.4f} "
            f"pathA={ep_pa/n_b:.4f} pathB={ep_pb/n_b:.4f} reg={ep_reg/n_b:.4f} | lr={lr_now:.6f} | {time.time()-ep_t0:.1f}s",
            flush=True,
        )
        if (ep + 1) in (10, epochs):
            val_hist[str(ep + 1)] = evaluate_p25_levels(
                model, val_recs, son_coco, device, levels=LEVELS,
                out_dir=out_dir if (ep + 1) == epochs else None,
            )

    raw_path = out_dir / f"raw_epoch_{epochs}.pth"
    torch.save(
        {
            "state_dict": model.state_dict(), "arm": arm, "film_scale": film_scale,
            "use_tadf": use_tadf, "epochs": epochs, "updates": global_step,
        },
        str(raw_path),
    )
    lat = benchmark_latency_p25(model, device)
    status = {
        "arm": arm,
        "use_tadf": use_tadf,
        "seed": seed,
        "epochs": epochs,
        "updates": global_step,
        "b1_ckpt": str(b1_ckpt),
        "b1_sha256": b1_sha,
        "bcam_deg_ckpt": str(BCAM_DEG_CKPT),
        "bcam_deg_sha256": cam_deg_sha,
        "fusion_teacher_ckpt": str(teacher_ckpt) if teacher_ckpt else None,
        "fusion_teacher_sha256": file_sha256(teacher_ckpt) if teacher_ckpt else None,
        "teacher_sees_d0": teacher_sees_d0,
        "uses_path_a": arm in ("m-full-v25", "m-full-film"),
        "uses_path_b": (fusion_teacher is not None),
        "hyperparams": {
            "lr": lr, "film_scale": film_scale, "lambda_film": lambda_film,
            "w_feat": w_feat, "w_resp_cls": w_resp_cls,
        },
        "raw_ckpt": str(raw_path),
        "raw_sha256": file_sha256(raw_path),
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_fusion_params": sum(p.numel() for p in fusion_params),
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
        f"d0-dinf={s['activity_d0_minus_dinf']*100:+.2f}% AP75(d0-dinf)={s['ap75_d0_minus_dinf']*100:+.2f}% | FPS={lat['fps']:.1f}",
        flush=True,
    )


def cmd_train_flearn(args) -> None:
    use_tadf = not args.no_tadf
    arm = "f-learn-film" if not use_tadf else "f-learn-v25"
    train_p25_student(
        arm=arm, seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, film_scale=args.film_scale, lambda_film=args.lambda_film,
        w_feat=0.0, w_resp_cls=0.0, use_tadf=use_tadf,
    )


def cmd_train_student(args) -> None:
    use_tadf = not args.arm.endswith("-film")
    train_p25_student(
        arm=args.arm, seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, film_scale=args.film_scale, lambda_film=args.lambda_film,
        w_feat=args.w_feat, w_resp_cls=args.w_resp_cls, use_tadf=use_tadf,
    )


# ---------------------------------------------------------------------------
# Subcommand 5: Zero-Training OOD Stress Test (Exact Same 3 OOD Levels as Phase 2)
# ---------------------------------------------------------------------------


def cmd_eval_stress(args) -> None:
    device = torch.device("cuda")
    seed_dir = OUT_ROOT / f"seed-{args.seed}"
    out_dir = seed_dir / ("stress-test-film" if args.film_only else "stress-test")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Reuse exact Phase 2 F-Rule-B1 & Bcam-deg OOD baseline table for strict apples-to-apples comparison
    p2_stress_path = ROOT / f"runs/da-cmold-phase2/seed-{args.seed}/stress-test/stress_summary.json"
    p2_stress = read_json(p2_stress_path)

    val_recs = load_paired_records("val")
    son_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))

    arm_list = ("f-learn-film", "m-cap-film", "m-priv-film", "m-full-film") if args.film_only else ("f-learn-v25", "m-cap-v25", "m-priv-v25", "m-full-v25")
    dual_ood: Dict[str, Any] = {}
    for arm in arm_list:
        ckpt = seed_dir / arm / "raw_epoch_20.pth"
        if not ckpt.exists():
            continue
        print(f"\n[Stress-v25 OOD] Evaluating {arm} on {OOD_LEVELS}...", flush=True)
        sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        mdl = DACMOLDPhase25Model(
            camera_arch="s", always_clear=False, num_classes=3,
            film_scale=sd.get("film_scale", 0.25), use_tadf=sd.get("use_tadf", not arm.endswith("-film")),
        ).to(device)
        mdl.load_state_dict(sd["state_dict"], strict=True)
        dual_ood[arm] = evaluate_p25_levels(mdl, val_recs, son_coco, device, levels=OOD_LEVELS, out_dir=out_dir / arm)

    report = {
        "seed": args.seed,
        "b1_val885": p2_stress["b1_val885"],
        "bcam_deg_ood": {lv: p2_stress["bcam_deg_10levels"][lv] for lv in OOD_LEVELS},
        "f_rule_b1_ood": {
            rname: {lv: p2_stress["f_rule_b1_10levels"][rname][lv] for lv in OOD_LEVELS}
            for rname in p2_stress["f_rule_b1_10levels"]
        },
        "dual_models_ood": dual_ood,
        "test_content_read": False,
    }
    write_json(out_dir / "stress_summary.json", report)

    print("\n=== Phase 2.5 OOD Stress Summary (mAP % / AP75 % | g_eff or w) ===", flush=True)
    for rname, rdict in report["f_rule_b1_ood"].items():
        parts = " | ".join(
            f"{lv}={rdict[lv]['mAP']*100:.2f}/{rdict[lv]['AP75']*100:.2f} (w={rdict[lv]['mean_w']:.3f})"
            for lv in OOD_LEVELS
        )
        print(f"  {rname:16s}: {parts}")
    for arm, res in dual_ood.items():
        parts = " | ".join(
            f"{lv}={res['levels'][lv]['mAP']*100:.2f}/{res['levels'][lv]['AP75']*100:.2f} (g={res['levels'][lv]['gate_mean']:.4f})"
            for lv in OOD_LEVELS
        )
        print(f"  {arm:16s}: {parts}")


def cmd_summarize_multiseed(args) -> None:
    """Aggregate 3-seed Val885 & OOD stress results into multiseed_summary.json."""
    seeds = [int(x) for x in args.seeds]

    def stats(vals: List[float]) -> Dict[str, Any]:
        arr = np.array(vals, dtype=np.float64)
        return {
            "values": [float(v) for v in vals],
            "mean": float(arr.mean()),
            "std_ddof1": float(arr.std(ddof=1)) if len(vals) > 1 else 0.0,
            "std_ddof0": float(arr.std(ddof=0)),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    per_seed: Dict[str, Any] = {}
    for s in seeds:
        b0_path = (
            ROOT / "runs/da-cmold-phase1/b0-sonar/status.json"
            if s == 0
            else OUT_ROOT / f"seed-{s}/b0-sonar/status.json"
        )
        b1_path = ROOT / f"runs/da-cmold-phase2/seed-{s}/b1-eq/status.json"
        tc_path = OUT_ROOT / f"seed-{s}/t-clear-film/status.json"
        fl_path = OUT_ROOT / f"seed-{s}/f-learn-film/status.json"
        mf_path = OUT_ROOT / f"seed-{s}/m-full-film/status.json"
        p2_st_path = ROOT / f"runs/da-cmold-phase2/seed-{s}/stress-test/stress_summary.json"
        p25_st_path = OUT_ROOT / f"seed-{s}/stress-test-film/stress_summary.json"

        b0_st = read_json(b0_path)
        b1_st = read_json(b1_path)
        tc_st = read_json(tc_path)
        fl_st = read_json(fl_path)
        mf_st = read_json(mf_path)
        p2_st = read_json(p2_st_path)
        p25_st = read_json(p25_st_path)

        b0_m = b0_st["val_history"]["50"]["d0"]
        b1_m = b1_st["final_val885"]
        per_seed[str(s)] = {
            "b0": b0_m,
            "b1_eq": b1_m,
            "t_clear_film": {
                "d0": tc_st["final_val885"]["levels"]["d0"],
                "dinf": tc_st["final_val885"]["levels"]["dinf"],
            },
            "f_learn_film": fl_st["final_val885"],
            "m_full_film": mf_st["final_val885"],
            "f_rule_b1_std": p2_st["f_rule_b1_summary"],
            "f_rule_b1_10levels": p2_st["f_rule_b1_10levels"],
            "ood_film": p25_st["dual_models_ood"],
            "fps": {
                "f_learn_film": fl_st["latency_rtx5060ti"]["fps"],
                "m_full_film": mf_st["latency_rtx5060ti"]["fps"],
            },
            "ckpts": {
                "b0_sha256": b0_st["raw_sha256"],
                "b1_eq_sha256": b1_st["raw_sha256"],
                "t_clear_film_sha256": tc_st["raw_sha256"],
                "f_learn_film_sha256": fl_st["raw_sha256"],
                "m_full_film_sha256": mf_st["raw_sha256"],
            },
        }

    # Aggregate standard Val885 metrics
    agg: Dict[str, Any] = {
        "b0": {k: stats([per_seed[str(s)]["b0"][k] for s in seeds]) for k in ("mAP", "AP50", "AP75", "AR100")},
        "b1_eq": {k: stats([per_seed[str(s)]["b1_eq"][k] for s in seeds]) for k in ("mAP", "AP50", "AP75", "AR100")},
        "t_clear_film": {
            "d0": {k: stats([per_seed[str(s)]["t_clear_film"]["d0"][k] for s in seeds]) for k in ("mAP", "AP50", "AP75", "AR100")},
            "dinf": {k: stats([per_seed[str(s)]["t_clear_film"]["dinf"][k] for s in seeds]) for k in ("mAP", "AP50", "AP75", "AR100")},
        },
    }

    for arm in ("f_learn_film", "m_full_film"):
        agg[arm] = {
            "levels": {
                lv: {
                    k: stats([per_seed[str(s)][arm]["levels"][lv][k] for s in seeds])
                    for k in ("mAP", "AP50", "AP75", "AR100", "gate_mean")
                }
                for lv in LEVELS
            },
            "summary": {
                k: stats([per_seed[str(s)][arm]["summary"][k] for s in seeds])
                for k in ("mean_d0_dinf", "mean_d1_d3", "activity_d0_minus_dinf", "ap75_d0_minus_dinf", "gate_cast_abs_diff")
            },
            "all_strict_monotonic": all(per_seed[str(s)][arm]["summary"]["gate_strict_monotonic"] for s in seeds),
            "fps": stats([per_seed[str(s)]["fps"][arm] for s in seeds]),
        }

    # Aggregate F-Rule-B1 standard & OOD
    rule_names = ("Rule-Fixed", "Rule-Fixed-a060", "Rule-Hard", "Rule-IQM", "Rule-DCP")
    agg["f_rule_b1"] = {}
    for rn in rule_names:
        agg["f_rule_b1"][rn] = {
            "std_mean_d0_dinf": stats([per_seed[str(s)]["f_rule_b1_std"][rn]["std_mean_d0_dinf"] for s in seeds]),
            "std_mean_d1_d3": stats([per_seed[str(s)]["f_rule_b1_std"][rn]["std_mean_d1_d3"] for s in seeds]),
            "ood_mean": stats([per_seed[str(s)]["f_rule_b1_std"][rn]["ood_mean"] for s in seeds]),
            "levels": {
                lv: {
                    "mAP": stats([per_seed[str(s)]["f_rule_b1_10levels"][rn][lv]["mAP"] for s in seeds]),
                    "AP75": stats([per_seed[str(s)]["f_rule_b1_10levels"][rn][lv]["AP75"] for s in seeds]),
                    "mean_w": stats([per_seed[str(s)]["f_rule_b1_10levels"][rn][lv]["mean_w"] for s in seeds]),
                }
                for lv in list(LEVELS) + list(OOD_LEVELS)
            },
        }

    # Aggregate OOD dual models
    agg["ood_dual"] = {}
    for arm_key in ("f-learn-film", "m-full-film"):
        agg["ood_dual"][arm_key] = {
            "levels": {
                lv: {
                    k: stats([per_seed[str(s)]["ood_film"][arm_key]["levels"][lv][k] for s in seeds])
                    for k in ("mAP", "AP50", "AP75", "gate_mean")
                }
                for lv in OOD_LEVELS
            },
            "ood_mean": stats([
                float(np.mean([per_seed[str(s)]["ood_film"][arm_key]["levels"][lv]["mAP"] for lv in OOD_LEVELS]))
                for s in seeds
            ]),
        }

    # Paired per-seed deltas (most informative for 3-seed stability)
    agg["paired_deltas"] = {
        "b1_eq_minus_b0_mAP": stats([per_seed[str(s)]["b1_eq"]["mAP"] - per_seed[str(s)]["b0"]["mAP"] for s in seeds]),
        "b1_eq_minus_b0_AP75": stats([per_seed[str(s)]["b1_eq"]["AP75"] - per_seed[str(s)]["b0"]["AP75"] for s in seeds]),
        "tclear_d0_minus_b1_mAP": stats([per_seed[str(s)]["t_clear_film"]["d0"]["mAP"] - per_seed[str(s)]["b1_eq"]["mAP"] for s in seeds]),
        "mfull_d0_minus_b0_mAP": stats([per_seed[str(s)]["m_full_film"]["levels"]["d0"]["mAP"] - per_seed[str(s)]["b0"]["mAP"] for s in seeds]),
        "mfull_d0_minus_b0_AP75": stats([per_seed[str(s)]["m_full_film"]["levels"]["d0"]["AP75"] - per_seed[str(s)]["b0"]["AP75"] for s in seeds]),
        "mfull_d0_minus_b1_mAP": stats([per_seed[str(s)]["m_full_film"]["levels"]["d0"]["mAP"] - per_seed[str(s)]["b1_eq"]["mAP"] for s in seeds]),
        "mfull_d0_minus_b1_AP75": stats([per_seed[str(s)]["m_full_film"]["levels"]["d0"]["AP75"] - per_seed[str(s)]["b1_eq"]["AP75"] for s in seeds]),
        "mfull_avg_minus_b1_mAP": stats([per_seed[str(s)]["m_full_film"]["summary"]["mean_d0_dinf"] - per_seed[str(s)]["b1_eq"]["mAP"] for s in seeds]),
        "mfull_avg_minus_flearn_mAP": stats([per_seed[str(s)]["m_full_film"]["summary"]["mean_d0_dinf"] - per_seed[str(s)]["f_learn_film"]["summary"]["mean_d0_dinf"] for s in seeds]),
        "mfull_d0_minus_flearn_mAP": stats([per_seed[str(s)]["m_full_film"]["levels"]["d0"]["mAP"] - per_seed[str(s)]["f_learn_film"]["levels"]["d0"]["mAP"] for s in seeds]),
        "mfull_d0_minus_flearn_AP75": stats([per_seed[str(s)]["m_full_film"]["levels"]["d0"]["AP75"] - per_seed[str(s)]["f_learn_film"]["levels"]["d0"]["AP75"] for s in seeds]),
        "mfull_avg_minus_rule_iqm_mAP": stats([per_seed[str(s)]["m_full_film"]["summary"]["mean_d0_dinf"] - per_seed[str(s)]["f_rule_b1_std"]["Rule-IQM"]["std_mean_d0_dinf"] for s in seeds]),
        "mfull_ood_d5_minus_rule_fixed": stats([
            per_seed[str(s)]["ood_film"]["m-full-film"]["levels"]["ood_d5_veil"]["mAP"]
            - per_seed[str(s)]["f_rule_b1_10levels"]["Rule-Fixed"]["ood_d5_veil"]["mAP"]
            for s in seeds
        ]),
        "mfull_ood_d5_minus_rule_fixed_a060": stats([
            per_seed[str(s)]["ood_film"]["m-full-film"]["levels"]["ood_d5_veil"]["mAP"]
            - per_seed[str(s)]["f_rule_b1_10levels"]["Rule-Fixed-a060"]["ood_d5_veil"]["mAP"]
            for s in seeds
        ]),
    }

    summary = {
        "seeds": seeds,
        "std_convention": "sample std (ddof=1) reported primarily; ddof=0 also stored",
        "shared_frozen_frontends": {
            "bcam_m_ckpt": str(BCAM_M_CKPT),
            "bcam_deg_ckpt": str(BCAM_DEG_CKPT),
        },
        "aggregated": agg,
        "per_seed": per_seed,
        "test_content_read": False,
    }
    out_path = OUT_ROOT / "multiseed_summary.json"
    write_json(out_path, summary)
    print(f"[Multi-Seed Summary Written] -> {out_path}", flush=True)
    for k, v in agg["paired_deltas"].items():
        print(f"  {k:34s}: {v['mean']*100:+.2f} ± {v['std_ddof1']*100:.2f}% | per-seed={[round(x*100,2) for x in v['values']]}")


def main() -> None:
    register_mmdet()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest")

    p_b0 = sub.add_parser("train-b0")
    p_b0.add_argument("--epochs", type=int, default=50)
    p_b0.add_argument("--batch-size", type=int, default=8)
    p_b0.add_argument("--seed", type=int, required=True)

    p_tc = sub.add_parser("train-tclear")
    p_tc.add_argument("--no-tadf", action="store_true")
    p_tc.add_argument("--epochs", type=int, default=20)
    p_tc.add_argument("--batch-size", type=int, default=8)
    p_tc.add_argument("--lr", type=float, default=3e-4)
    p_tc.add_argument("--film-scale", type=float, default=0.25)
    p_tc.add_argument("--lambda-film", type=float, default=0.01)
    p_tc.add_argument("--seed", type=int, default=0)

    p_fl = sub.add_parser("train-flearn")
    p_fl.add_argument("--no-tadf", action="store_true")
    p_fl.add_argument("--epochs", type=int, default=20)
    p_fl.add_argument("--batch-size", type=int, default=8)
    p_fl.add_argument("--lr", type=float, default=3e-4)
    p_fl.add_argument("--film-scale", type=float, default=0.25)
    p_fl.add_argument("--lambda-film", type=float, default=0.01)
    p_fl.add_argument("--seed", type=int, default=0)

    p_st = sub.add_parser("train-student")
    p_st.add_argument("--arm", choices=["m-cap-v25", "m-priv-v25", "m-full-v25", "m-cap-film", "m-priv-film", "m-full-film"], required=True)
    p_st.add_argument("--epochs", type=int, default=20)
    p_st.add_argument("--batch-size", type=int, default=8)
    p_st.add_argument("--lr", type=float, default=3e-4)
    p_st.add_argument("--film-scale", type=float, default=0.25)
    p_st.add_argument("--lambda-film", type=float, default=0.01)
    p_st.add_argument("--w-feat", type=float, default=0.5)
    p_st.add_argument("--w-resp-cls", type=float, default=0.10)
    p_st.add_argument("--seed", type=int, default=0)

    p_od = sub.add_parser("eval-stress")
    p_od.add_argument("--film-only", action="store_true")
    p_od.add_argument("--seed", type=int, default=0)

    p_ms = sub.add_parser("summarize-multiseed")
    p_ms.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])

    args = ap.parse_args()
    if args.cmd == "selftest":
        cmd_selftest(args)
    elif args.cmd == "train-b0":
        cmd_train_b0(args)
    elif args.cmd == "train-tclear":
        cmd_train_tclear(args)
    elif args.cmd == "train-flearn":
        cmd_train_flearn(args)
    elif args.cmd == "train-student":
        cmd_train_student(args)
    elif args.cmd == "eval-stress":
        cmd_eval_stress(args)
    elif args.cmd == "summarize-multiseed":
        cmd_summarize_multiseed(args)


if __name__ == "__main__":
    main()
