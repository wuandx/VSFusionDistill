"""DA-CMOLD Phase 1 modular detectors and degradation-aware fusion blocks.

Strictly built on mmdet's exact CSPDarknet + YOLOXPAFPN + YOLOXHead modules
so backbone/neck/head architecture, COCO-S initialization, SimOTA assignment,
and COCO decoding match VSFusionDistill's TwoStreamYOLOX exactly.

Modules:
  1. SingleStreamYOLOX: YOLOX-S detector for B0 (sonar) and Bcam-deg (camera).
  2. DegradationQualityEstimator (DQE): Hybrid multi-scale camera neck stats +
     6-dim classical physical/grayscale IQM stats + camera head confidence ->
     scalar visibility gate g_cam in [0, 1], hard-zeroed when camera_valid=False
     or input frame is all-zero (dinf).
  3. GatedGlobalFiLM (Module 2): Spatially alignment-free global camera-to-sonar
     FiLM feature modulation strictly gated by g_cam (exact identity at g_cam=0).
  4. TADFFusionHead (Module 3): Differentiable decision-level dynamic fusion on
     sonar objectness & class logits strictly gated by g_cam (exact identity at
     g_cam=0; zero-initialized residual so epoch 0 starts cleanly at B0).
  5. DACMOLDPhase1Model: Unified dual-stream model supporting mode='l2'
     (F-Learn-L2: DQE + TADF) and mode='full' (F-Learn-Full: DQE + Global-FiLM
     + TADF).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def register_mmdet() -> None:
    from mmdet.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    from aodet.cuda_compat import install_nms_cpu_fallback
    install_nms_cpu_fallback()


def build_yolox_s_parts(num_classes: int = 3) -> Tuple[nn.Module, nn.Module, nn.Module]:
    """Build exact YOLOX-S CSPDarknet, YOLOXPAFPN, YOLOXHead via mmdet registry."""
    register_mmdet()
    from mmengine.config import ConfigDict
    from mmdet.registry import MODELS

    backbone = MODELS.build(dict(
        type="CSPDarknet",
        deepen_factor=0.33,
        widen_factor=0.5,
        out_indices=(2, 3, 4),
    ))
    neck = MODELS.build(dict(
        type="YOLOXPAFPN",
        in_channels=[128, 256, 512],
        out_channels=128,
        num_csp_blocks=1,
    ))
    head = MODELS.build(dict(
        type="YOLOXHead",
        num_classes=num_classes,
        in_channels=128,
        feat_channels=128,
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


def load_coco_s_backbone_neck(
    backbone: nn.Module,
    neck: nn.Module,
    ckpt_path: Path,
) -> Dict[str, int]:
    """Load only backbone.* and neck.* weights from COCO YOLOX-S checkpoint."""
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw)
    bb_sd = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    nk_sd = {k[len("neck."):]: v for k, v in sd.items() if k.startswith("neck.")}
    bb_res = backbone.load_state_dict(bb_sd, strict=True)
    nk_res = neck.load_state_dict(nk_sd, strict=True)
    assert not bb_res.missing_keys and not bb_res.unexpected_keys
    assert not nk_res.missing_keys and not nk_res.unexpected_keys
    return {"backbone_tensors": len(bb_sd), "neck_tensors": len(nk_sd)}


def compute_physical_iqm_vec(img_bgr: np.ndarray) -> np.ndarray:
    """Compute a 6-dim normalized physical/grayscale IQM vector for DQE.

    Note: on pure color-cast (`cast`), grayscale luma is preserved exactly, so
    features 0..4 stay invariant while feature 5 (RGB channel spread) changes.
    This gives DQE explicit physical visibility cues while allowing exact cast
    invariance.
    """
    if img_bgr.max() <= 0:
        return np.zeros(6, dtype=np.float32)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    avg_grad = float(np.mean(np.hypot(gx, gy)))
    rms_contrast = float(gray.std())
    mean_luma = float(gray.mean()) / 255.0

    # Fast downsampled dark-channel transmission (160x90) for speed & stability
    small = cv2.resize(img_bgr, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    min_ch = np.min(small, axis=2)
    kernel = np.ones((7, 7), np.uint8)
    dark = cv2.erode(min_ch, kernel)
    flat_dark = dark.ravel()
    n_top = max(1, int(0.005 * flat_dark.size))
    top_idx = np.argpartition(flat_dark, -n_top)[-n_top:]
    A = np.maximum(small.reshape(-1, 3)[top_idx].mean(axis=0), 1e-3)
    norm_dark = cv2.erode(np.min(small / A[None, None, :], axis=2), kernel)
    dcp_trans = float(np.clip(1.0 - 0.95 * float(np.mean(norm_dark)), 0.0, 1.0))

    # Color channel dispersion (helps distinguish cast vs turbidity veil)
    ch_means = small.reshape(-1, 3).mean(axis=0)
    rgb_spread = float(ch_means.std())

    return np.array([
        math.log1p(max(lap_var, 0.0)) / 8.0,
        math.log1p(max(avg_grad, 0.0)) / 5.0,
        rms_contrast / 64.0,
        dcp_trans,
        mean_luma,
        rgb_spread * 4.0,
    ], dtype=np.float32)


class _SpatialFreqFFTContext:
    """Precomputed 320x180 isotropic radial 2D-FFT context for zero-param SF-DQE features."""

    def __init__(self, h: int = 180, w: int = 320, n_bins: int = 36):
        self.h = h
        self.w = w
        self.n_bins = n_bins
        wy = np.hanning(h).astype(np.float32)
        wx = np.hanning(w).astype(np.float32)
        self.window = np.outer(wy, wx)

        fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
        fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
        fr = np.hypot(fy, fx)

        mult = np.full((h, w // 2 + 1), 2.0, dtype=np.float32)
        mult[:, 0] = 1.0
        if w % 2 == 0:
            mult[:, -1] = 1.0

        self.m_mid = (fr > 0.04) & (fr <= 0.16)
        self.m_ultra = (fr > 0.32) & (fr <= 0.50)
        self.w_mid = mult[self.m_mid]
        self.w_ultra = mult[self.m_ultra]

        bin_edges = np.geomspace(0.005, 0.50, n_bins + 1).astype(np.float32)
        bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])
        log_bin_centers = np.log10(bin_centers)
        bin_idx = np.searchsorted(bin_edges, fr, side="right") - 1
        valid = (bin_idx >= 0) & (bin_idx < n_bins)
        self.valid_flat = np.flatnonzero(valid)
        self.bin_idx_valid = bin_idx.ravel()[self.valid_flat]
        self.mult_valid = mult.ravel()[self.valid_flat]
        self.bin_counts = np.maximum(
            np.bincount(self.bin_idx_valid, weights=self.mult_valid, minlength=n_bins).astype(np.float64),
            1.0,
        )

        self.slope_mask = (bin_centers >= 0.02) & (bin_centers <= 0.45)
        xs = log_bin_centers[self.slope_mask]
        self.slope_x_centered = xs - xs.mean()
        self.slope_denom = float(np.sum(self.slope_x_centered ** 2))

    def compute_freq3(self, img_bgr: np.ndarray) -> np.ndarray:
        small = (
            img_bgr
            if (img_bgr.shape[0] == self.h and img_bgr.shape[1] == self.w)
            else cv2.resize(img_bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        mean_luma = float(gray.mean())
        ac_var = float(np.var(gray))

        F = np.fft.rfft2((gray - mean_luma) * self.window)
        P = (F.real * F.real + F.imag * F.imag) / float(self.h * self.w)

        e_mid = float(np.dot(P[self.m_mid], self.w_mid))
        e_ultra = float(np.dot(P[self.m_ultra], self.w_ultra))
        log_ultra_mid = math.log10((e_ultra + 1e-12) / (e_mid + 1e-12))
        u6 = float(np.clip(log_ultra_mid, -4.0, 2.0)) / 2.0

        p_valid = P.ravel()[self.valid_flat] * self.mult_valid
        bin_sum = np.bincount(self.bin_idx_valid, weights=p_valid, minlength=self.n_bins).astype(np.float64)
        radial_log_p = np.log10(bin_sum / self.bin_counts + 1e-12)
        ys = radial_log_p[self.slope_mask]
        alpha = -float(np.dot(self.slope_x_centered, ys - ys.mean()) / self.slope_denom)
        u7 = float(np.clip(alpha, 0.0, 6.0)) / 3.0

        ac_dc_log = math.log10((ac_var + 1e-8) / (mean_luma * mean_luma + 1e-4))
        u8 = float(np.clip(ac_dc_log, -5.0, 1.0)) / 3.0
        return np.array([u6, u7, u8], dtype=np.float32)


_SF_FFT_CTX: Optional[_SpatialFreqFFTContext] = None


def compute_spatial_freq_iqm_vec(img_bgr: np.ndarray) -> np.ndarray:
    """Compute 9-dim Spatial-Frequency physical IQM vector for SF-DQE.

    Dims 0..5: exact original 6-dim spatial physical IQM (`compute_physical_iqm_vec`).
    Dims 6..8: zero-parameter 320x180 2D-FFT descriptors (ultra/mid log ratio,
               1/f^alpha spectral roll-off slope, AC/DC log energy ratio).
    Returns exact zeros on all-black (dinf) frames.
    """
    global _SF_FFT_CTX
    if img_bgr.max() <= 0:
        return np.zeros(9, dtype=np.float32)
    base6 = compute_physical_iqm_vec(img_bgr)
    if _SF_FFT_CTX is None:
        _SF_FFT_CTX = _SpatialFreqFFTContext(h=180, w=320, n_bins=36)
    freq3 = _SF_FFT_CTX.compute_freq3(img_bgr)
    return np.concatenate([base6, freq3], axis=0).astype(np.float32, copy=False)


class SingleStreamYOLOX(nn.Module):
    """Exact single-stream YOLOX-S detector (for B0 sonar or Bcam-deg camera)."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.backbone, self.neck, self.bbox_head = build_yolox_s_parts(num_classes)
        self.num_classes = num_classes

    def init_coco_s(self, ckpt_path: Path) -> Dict[str, int]:
        return load_coco_s_backbone_neck(self.backbone, self.neck, ckpt_path)

    def extract_feat(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        return self.neck(self.backbone(x))

    def forward_head(self, x: torch.Tensor) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
        feats = self.extract_feat(x)
        return self.bbox_head(feats)

    def loss(
        self,
        imgs: torch.Tensor,
        batch_gt_instances: List[Any],
        batch_img_metas: List[Dict[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        outs = self.forward_head(imgs)
        return self.bbox_head.loss_by_feat(*outs, batch_gt_instances, batch_img_metas)

    @torch.no_grad()
    def predict(
        self,
        imgs: torch.Tensor,
        batch_img_metas: List[Dict[str, Any]],
        rescale: bool = True,
    ) -> List[Any]:
        outs = self.forward_head(imgs)
        return self.bbox_head.predict_by_feat(*outs, batch_img_metas=batch_img_metas, rescale=rescale)


def summarize_camera_head(
    cls_scores: Sequence[torch.Tensor],
    obj_scores: Sequence[torch.Tensor],
    valid_hw: Sequence[Tuple[int, int]],
    topk: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract frame-level camera evidence and confidence summary from head logits.

    Returns:
      cam_cls_evid: [B, C] objectness-weighted class probability summary (0 if no valid peaks)
      cam_conf_sum: [B, 4] = [max_obj, mean_top5_obj, top1_max_cls_prob, top1_norm_entropy]
    """
    B = obj_scores[0].shape[0]
    C = cls_scores[0].shape[1]
    device = obj_scores[0].device
    strides = (8, 16, 32)

    evid_list = []
    conf_list = []
    for b in range(B):
        vh, vw = valid_hw[b]
        objs_b, clss_b = [], []
        for cl, ob, s in zip(cls_scores, obj_scores, strides):
            H, W = ob.shape[2], ob.shape[3]
            ys = (torch.arange(H, device=device) + 0.5) * s
            xs = (torch.arange(W, device=device) + 0.5) * s
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            mask = (gy < vh) & (gx < vw)
            objs_b.append(torch.sigmoid(ob[b, 0][mask]))
            clss_b.append(cl[b, :, mask].transpose(0, 1))
        all_o = torch.cat(objs_b, dim=0)
        all_c = torch.cat(clss_b, dim=0)  # [N, C]

        k = min(topk, all_o.shape[0])
        top_o, idx = torch.topk(all_o, k=k, dim=0)
        top_c = all_c[idx]  # [k, C]
        top_p = F.softmax(top_c, dim=-1)  # [k, C]

        # Weight top-k class distributions by squared objectness (suppresses low-conf noise)
        w = top_o.pow(2)
        w_sum = w.sum().clamp_min(1e-6)
        # Scale by max_obj so empty/uncertain camera yields near-zero evidence
        max_o = top_o[0]
        evid = ((w[:, None] * top_p).sum(dim=0) / w_sum) * max_o  # [C]

        top1_p = top_p[0]
        top1_maxp = top1_p.max()
        top1_ent = -(top1_p * torch.log(top1_p.clamp_min(1e-12))).sum() / math.log(float(C))
        mean_top5 = top_o[: min(5, k)].mean()

        evid_list.append(evid)
        conf_list.append(torch.stack([max_o, mean_top5, top1_maxp, top1_ent]))

    return torch.stack(evid_list, dim=0), torch.stack(conf_list, dim=0)


class DegradationQualityEstimator(nn.Module):
    """Module 1 (DQE): Estimates scalar camera reliability gate g_cam in [0, 1].

    Hard mathematical zeroing when camera_valid is False or frame is all-zero
    (dinf), guaranteeing exact zero mutual poisoning at dinf.
    """

    def __init__(self, neck_channels: int = 128, num_levels: int = 3, iqm_dim: int = 6, conf_dim: int = 4):
        super().__init__()
        feat_dim = neck_channels * 2 * num_levels  # GAP + GMP across 3 FPN levels
        self.feat_proj = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )
        self.iqm_proj = nn.Sequential(
            nn.Linear(iqm_dim + conf_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(96, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        cam_feats: Sequence[torch.Tensor],
        iqm_vec: torch.Tensor,
        cam_conf: torch.Tensor,
        camera_valid: Optional[torch.Tensor] = None,
        cam_img_max: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pooled = []
        for f in cam_feats:
            gap = f.mean(dim=(2, 3))
            gmp = f.amax(dim=(2, 3))
            pooled.append(torch.cat([gap, gmp], dim=1))
        feat_h = self.feat_proj(torch.cat(pooled, dim=1))
        iqm_h = self.iqm_proj(torch.cat([iqm_vec, cam_conf], dim=1))
        logit = self.head(torch.cat([feat_h, iqm_h], dim=1)).squeeze(-1)  # [B]
        gate = torch.sigmoid(logit)

        # Hard safety switch for dinf / missing camera
        valid_mask = torch.ones_like(gate)
        if camera_valid is not None:
            valid_mask = valid_mask * camera_valid.to(gate.dtype)
        if cam_img_max is not None:
            valid_mask = valid_mask * (cam_img_max > 1e-6).to(gate.dtype)
        return gate * valid_mask


class GatedGlobalFiLM(nn.Module):
    """Module 2: Spatially alignment-free Global-FiLM camera-to-sonar modulation.

    F_tilde_l = F_son_l * (1 + g_cam * tanh(dgamma_l)) + g_cam * dbeta_l.
    When g_cam == 0, F_tilde_l == F_son_l identically (error = 0.0).
    Final projection is zero-initialized so training starts cleanly from B0.
    """

    def __init__(self, cam_channels: int = 128, son_channels: int = 128, num_levels: int = 3):
        super().__init__()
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
    ) -> List[torch.Tensor]:
        pooled = [torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1) for f in cam_feats]
        ctx = self.ctx(torch.cat(pooled, dim=1))  # [B, 128]
        g = gate[:, None, None, None]  # [B, 1, 1, 1]
        out: List[torch.Tensor] = []
        for f_son, head in zip(son_feats, self.film_heads):
            params = head(ctx)  # [B, 2C]
            dgamma, dbeta = params.chunk(2, dim=1)
            dgamma = torch.tanh(dgamma)[:, :, None, None]
            dbeta = dbeta[:, :, None, None]
            # Exact identity bypass when gate == 0
            f_mod = f_son * (1.0 + g * dgamma) + g * dbeta
            out.append(f_mod)
        return out


class TADFFusionHead(nn.Module):
    """Module 3 (TADF): Turbidity-Aware Dynamic Decision Fusion on YOLOX head logits.

    Refines sonar class logits and objectness logits at every grid cell using
    camera frame-level evidence, strictly gated by g_cam in [0, 1].
    Zero-initialized residual head guarantees exact identity at g_cam == 0 and
    smooth optimization starting at B0.
    """

    def __init__(self, num_classes: int = 3, hidden_dim: int = 32):
        super().__init__()
        self.num_classes = num_classes
        # Per-cell input:
        #   c_s (C), prob_s (C), o_s (1), sig_o_s (1),
        #   cam_evid (C), cam_max_obj (1), agree = sum(prob_s * cam_evid) (1)
        in_dim = 3 * num_classes + 4
        self.mlp = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.SiLU(inplace=True),
        )
        self.out_conv = nn.Conv2d(hidden_dim, num_classes + 1, kernel_size=1)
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
        fused_obj: List[torch.Tensor] = []

        for c_s, o_s in zip(son_cls_scores, son_obj_scores):
            H, W = c_s.shape[2], c_s.shape[3]
            p_s = F.softmax(c_s, dim=1)
            sig_o = torch.sigmoid(o_s)
            e_map = cam_evid[:, :, None, None].expand(B, self.num_classes, H, W)
            co_map = cam_max_obj[:, None, None, None].expand(B, 1, H, W)
            agree = (p_s * e_map).sum(dim=1, keepdim=True)

            inp = torch.cat([c_s, p_s, o_s, sig_o, e_map, co_map, agree], dim=1)
            delta = self.out_conv(self.mlp(inp))
            dc = delta[:, : self.num_classes]
            do = delta[:, self.num_classes :]

            fused_cls.append(c_s + g * dc)
            fused_obj.append(o_s + g * do)

        return fused_cls, fused_obj


class DACMOLDPhase1Model(nn.Module):
    """Unified DA-CMOLD Phase 1 dual-stream detector.

    Modes:
      - 'l2'   (F-Learn-L2):   frozen B0 + frozen Bcam-deg + trainable DQE + TADF
      - 'full' (F-Learn-Full): B0 + frozen Bcam-deg + trainable DQE + Global-FiLM
                               + TADF (+ low-LR sonar neck/head fine-tuning)
    """

    def __init__(self, mode: str = "l2", num_classes: int = 3):
        super().__init__()
        if mode not in ("l2", "full"):
            raise ValueError(f"mode must be 'l2' or 'full', got {mode!r}")
        self.mode = mode
        self.num_classes = num_classes

        self.sonar = SingleStreamYOLOX(num_classes=num_classes)
        self.camera = SingleStreamYOLOX(num_classes=num_classes)
        self.dqe = DegradationQualityEstimator(neck_channels=128, num_levels=3)
        self.film = GatedGlobalFiLM(cam_channels=128, son_channels=128, num_levels=3) if mode == "full" else None
        self.tadf = TADFFusionHead(num_classes=num_classes, hidden_dim=32)

    def load_branches(self, sonar_ckpt: Path, camera_ckpt: Path) -> None:
        s_sd = torch.load(str(sonar_ckpt), map_location="cpu", weights_only=False)
        c_sd = torch.load(str(camera_ckpt), map_location="cpu", weights_only=False)
        self.sonar.load_state_dict(s_sd.get("state_dict", s_sd), strict=True)
        self.camera.load_state_dict(c_sd.get("state_dict", c_sd), strict=True)

    def configure_trainable(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        """Freeze camera stream; return (fusion_params, sonar_lowlr_params)."""
        for p in self.camera.parameters():
            p.requires_grad = False
        self.camera.eval()

        fusion_params = list(self.dqe.parameters()) + list(self.tadf.parameters())
        if self.film is not None:
            fusion_params += list(self.film.parameters())

        sonar_lowlr_params: List[nn.Parameter] = []
        if self.mode == "l2":
            for p in self.sonar.parameters():
                p.requires_grad = False
            self.sonar.eval()
        else:
            # In 'full' mode, keep sonar backbone frozen (preserves dinf representation)
            # and fine-tune sonar neck + head with 0.1x LR so Global-FiLM adapts cleanly
            for p in self.sonar.backbone.parameters():
                p.requires_grad = False
            self.sonar.backbone.eval()
            for p in self.sonar.neck.parameters():
                p.requires_grad = True
                sonar_lowlr_params.append(p)
            for p in self.sonar.bbox_head.parameters():
                p.requires_grad = True
                sonar_lowlr_params.append(p)
        return fusion_params, sonar_lowlr_params

    def forward_fused_outputs(
        self,
        sonar_imgs: torch.Tensor,
        cam_imgs: Optional[torch.Tensor],
        cam_iqm: torch.Tensor,
        cam_valid_hw: Sequence[Tuple[int, int]],
        camera_valid: Optional[torch.Tensor] = None,
        sonar_cls_drop_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]], torch.Tensor]:
        """Run dual-stream forward and return (head_outputs, gate)."""
        B = sonar_imgs.shape[0]
        device = sonar_imgs.device

        # Sonar features
        if self.mode == "l2":
            with torch.no_grad():
                son_feats = self.sonar.extract_feat(sonar_imgs)
        else:
            with torch.no_grad():
                son_bb = self.sonar.backbone(sonar_imgs)
            son_feats = self.sonar.neck(son_bb)

        # Handle completely omitted camera tensor cleanly
        if cam_imgs is None:
            gate = torch.zeros(B, device=device, dtype=sonar_imgs.dtype)
            son_cls, son_bbox, son_obj = self.sonar.bbox_head(son_feats)
            return (list(son_cls), list(son_bbox), list(son_obj)), gate

        cam_img_max = cam_imgs.amax(dim=(1, 2, 3))
        with torch.no_grad():
            cam_feats = self.camera.extract_feat(cam_imgs)
            cam_cls, _, cam_obj = self.camera.bbox_head(cam_feats)
            cam_evid, cam_conf = summarize_camera_head(cam_cls, cam_obj, cam_valid_hw)

        gate = self.dqe(
            cam_feats=cam_feats,
            iqm_vec=cam_iqm,
            cam_conf=cam_conf,
            camera_valid=camera_valid,
            cam_img_max=cam_img_max,
        )

        # Module 2: Global-FiLM (optional in 'full' mode)
        if self.film is not None:
            mod_son_feats = self.film(cam_feats, son_feats, gate)
        else:
            mod_son_feats = list(son_feats)

        if self.mode == "l2":
            with torch.no_grad():
                son_cls, son_bbox, son_obj = self.sonar.bbox_head(mod_son_feats)
        else:
            son_cls, son_bbox, son_obj = self.sonar.bbox_head(mod_son_feats)

        # Training-only symmetric sonar class-logit attenuation (prevents fusion laziness!)
        if sonar_cls_drop_mask is not None and self.training:
            # sonar_cls_drop_mask: [B] float in {0, 1}; 1 = attenuate sonar cls logits to 0.25x
            scale = (1.0 - 0.75 * sonar_cls_drop_mask)[:, None, None, None]
            son_cls_in = [c * scale for c in son_cls]
        else:
            son_cls_in = list(son_cls)

        # Module 3: TADF decision fusion
        fused_cls, fused_obj = self.tadf(
            son_cls_scores=son_cls_in,
            son_obj_scores=son_obj,
            cam_evid=cam_evid,
            cam_max_obj=cam_conf[:, 0],
            gate=gate,
        )
        return (fused_cls, list(son_bbox), fused_obj), gate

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
        outs, gate = self.forward_fused_outputs(
            sonar_imgs=sonar_imgs,
            cam_imgs=cam_imgs,
            cam_iqm=cam_iqm,
            cam_valid_hw=cam_valid_hw,
            camera_valid=camera_valid,
            sonar_cls_drop_mask=None,
        )
        preds = self.sonar.bbox_head.predict_by_feat(
            *outs, batch_img_metas=batch_sonar_metas, rescale=rescale
        )
        return preds, gate
