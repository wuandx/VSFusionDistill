"""Zero-trainable-parameter PyTorch GPU Local Spatial Scattering Gate (g_spatial) for DA-BLOG v2.

Pre-registered specification:
  experiment/plans/wave9a-dablog-v2-gspatial-phaseA-20261228.md

Physics & non-circular calibration:
  - Operates on valid unpadded 640x360 optical frames (or dynamically resized to 640x360).
  - Partitions the frame into a fixed 4x8 = 32 non-overlapping grid of 90x80 tiles.
  - Combines 4 orthogonal physical spatial invariants using smooth Hermite transitions S(t)=t^2(3-2t):
      1) Coarse multi-pixel band-pass floor sigma3_p20 = p20_k(std(DoG(2.0, 5.0)_k))
         [plateau <= 2.05, saturated >= 3.05] (Train normal clean6 max = 1.969)
      2) Multi-scale white-noise scaling ratio rho32 = sigma3_p20 / (sigma2_p20 + 0.25)
         where sigma2_p20 = p20_k(std(DoG(1.0, 2.5)_k))
         [plateau <= 0.66, saturated >= 0.86] (2D white noise analytical law ~ 0.50; Train normal max = 0.629)
      3) Full-frame spatial tiling uniformity U3 = sigma3_p20 / (sigma3_p90 + 1e-4)
         [plateau <= 0.45, saturated >= 0.65] (separates full-frame snow from localized objects/reefs)
      4) Collapsed mid-scale structure-tensor directional coherence C_mid_p80 (sigma_d=1.8, rho=4.0)
         [plateau >= 0.28, saturated <= 0.16] (separates isotropic scattering from coherent edges/reefs)
  - Zero trainable parameters, zero exposure to synthetic marine snow during calibration,
    exact g_spatial == 1.0 on normal plateau and exact 0.0 on saturated isotropic scattering.
"""
from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_gaussian_1d(sigma: float, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact OpenCV CV_32F 1D Gaussian kernel (ksize = round(sigma * 4 * 2 + 1) | 1)."""
    ksize = int(round(sigma * 4.0 * 2.0 + 1.0)) | 1
    ksize = max(3, ksize)
    radius = ksize // 2
    coords = torch.arange(-radius, radius + 1, dtype=dtype)
    k = torch.exp(-0.5 * (coords / float(sigma)) ** 2)
    k = k / k.sum()
    return k


def _quantile_32(x: torch.Tensor, q: float) -> torch.Tensor:
    """Fast exact linear-interpolated quantile along dim=1 (matches np.percentile without quantile kernel overhead)."""
    xs, _ = torch.sort(x, dim=1)
    pos = q * (xs.shape[1] - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[:, lo]
    frac = pos - lo
    return xs[:, lo] * (1.0 - frac) + xs[:, hi] * frac


def _smoothstep(z: torch.Tensor) -> torch.Tensor:
    t = z.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _reflect101_pad_1d_h(x: torch.Tensor, pad: int) -> torch.Tensor:
    return F.pad(x, (0, 0, pad, pad), mode="reflect")


def _reflect101_pad_1d_w(x: torch.Tensor, pad: int) -> torch.Tensor:
    return F.pad(x, (pad, pad, 0, 0), mode="reflect")


class LocalSpatialScatteringGate(nn.Module):
    """Pure PyTorch GPU zero-parameter 3rd multiplicative safety gate g_spatial in [0, 1]."""

    def __init__(
        self,
        tile_rows: int = 4,
        tile_cols: int = 8,
        valid_hw: Tuple[int, int] = (360, 640),
        tau_floor: float = 2.05,
        delta_floor: float = 1.00,
        tau_scale: float = 0.66,
        delta_scale: float = 0.20,
        tau_unif: float = 0.45,
        delta_unif: float = 0.20,
        tau_coh: float = 0.28,
        delta_coh: float = 0.12,
    ):
        super().__init__()
        self.tile_rows = int(tile_rows)
        self.tile_cols = int(tile_cols)
        self.valid_h, self.valid_w = int(valid_hw[0]), int(valid_hw[1])
        assert self.valid_h % self.tile_rows == 0 and self.valid_w % self.tile_cols == 0
        self.tile_h = self.valid_h // self.tile_rows
        self.tile_w = self.valid_w // self.tile_cols
        self.n_tiles = self.tile_rows * self.tile_cols

        # Pre-registered frozen physical bounds (strictly Train-normal / analytical white-noise derived)
        self.tau_floor = float(tau_floor)
        self.delta_floor = float(delta_floor)
        self.tau_scale = float(tau_scale)
        self.delta_scale = float(delta_scale)
        self.tau_unif = float(tau_unif)
        self.delta_unif = float(delta_unif)
        self.tau_coh = float(tau_coh)
        self.delta_coh = float(delta_coh)

        # Register batched 5-scale separable 1D Gaussian buffers [5, 1, Kmax, 1] and [5, 1, 1, Kmax]
        # Order: 0=g10(1.0), 1=g18(1.8), 2=g20(2.0), 3=g25(2.5), 4=g50(5.0)
        sigmas5 = (1.0, 1.8, 2.0, 2.5, 5.0)
        ks5 = [_make_gaussian_1d(s) for s in sigmas5]
        kmax = max(k.numel() for k in ks5)
        k5_mat = torch.zeros((5, kmax), dtype=torch.float32)
        for idx_k, k in enumerate(ks5):
            off = (kmax - k.numel()) // 2
            k5_mat[idx_k, off : off + k.numel()] = k
        self.pad_g5 = kmax // 2
        self.register_buffer("k_g5_v", k5_mat.view(5, 1, kmax, 1), persistent=False)
        self.register_buffer("k_g5_h", k5_mat.view(5, 1, 1, kmax), persistent=False)

        k40 = _make_gaussian_1d(4.0)
        self.pad_g40 = k40.numel() // 2
        self.register_buffer("k_g40_v3", k40.view(1, 1, -1, 1).repeat(3, 1, 1, 1), persistent=False)
        self.register_buffer("k_g40_h3", k40.view(1, 1, 1, -1).repeat(3, 1, 1, 1), persistent=False)

        # Exact OpenCV 3x3 Sobel kernels (stacked [2, 1, 3, 3] for single conv2d call)
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32)
        sy = sx.t().contiguous()
        self.register_buffer("sobel_xy", torch.stack([sx, sy], dim=0).unsqueeze(1), persistent=False)

        # BGR -> Gray weights matching OpenCV cv2.COLOR_BGR2GRAY (0.114*B + 0.587*G + 0.299*R)
        self.register_buffer("bgr2gray", torch.tensor([0.114, 0.587, 0.299], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    def _tile_reshape(self, x: torch.Tensor) -> torch.Tensor:
        # [B, 1, H, W] -> [B, n_tiles, tile_h * tile_w]
        B = x.shape[0]
        return (
            x.view(B, self.tile_rows, self.tile_h, self.tile_cols, self.tile_w)
            .permute(0, 1, 3, 2, 4)
            .reshape(B, self.n_tiles, self.tile_h * self.tile_w)
        )

    @torch.no_grad()
    def extract_invariants(
        self,
        cam_bgr: torch.Tensor,
        valid_hw: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Extract the 4 physical invariants from a batch of BGR float tensors [B, 3, H, W] in [0, 255].

        Supports padded 640x640 letterbox tensors by cropping [:vh, :vw] automatically.
        """
        vh, vw = (self.valid_h, self.valid_w) if valid_hw is None else (int(valid_hw[0]), int(valid_hw[1]))
        x = cam_bgr[:, :, :vh, :vw].float()
        if (vh, vw) != (self.valid_h, self.valid_w):
            x = F.interpolate(x, size=(self.valid_h, self.valid_w), mode="bilinear", align_corners=False)

        gray = torch.round((x * self.bgr2gray).sum(dim=1, keepdim=True))  # Matches cv2.cvtColor uint8->float32

        # Single batched 5-scale separable Gaussian blur: [B, 1, H, W] -> [B, 5, H, W]
        g5_v = F.conv2d(_reflect101_pad_1d_h(gray, self.pad_g5), self.k_g5_v)
        g5 = F.conv2d(_reflect101_pad_1d_w(g5_v, self.pad_g5), self.k_g5_h, groups=5)
        g10, g18, g20, g25, g50 = g5[:, 0:1], g5[:, 1:2], g5[:, 2:3], g5[:, 3:4], g5[:, 4:5]

        d2_tiles = self._tile_reshape(g10 - g25)
        d3_tiles = self._tile_reshape(g20 - g50)
        # Population std (unbiased=False matches numpy .std())
        s2 = d2_tiles.std(dim=2, unbiased=False)  # [B, 32]
        s3 = d3_tiles.std(dim=2, unbiased=False)  # [B, 32]

        s2_sorted, _ = torch.sort(s2, dim=1)
        s3_sorted, _ = torch.sort(s3, dim=1)
        # 0.20 * 31 = 6.2, 0.90 * 31 = 27.9
        sigma2_p20 = s2_sorted[:, 6] * 0.8 + s2_sorted[:, 7] * 0.2
        sigma3_p20 = s3_sorted[:, 6] * 0.8 + s3_sorted[:, 7] * 0.2
        sigma3_p90 = s3_sorted[:, 27] * 0.1 + s3_sorted[:, 28] * 0.9

        rho32 = sigma3_p20 / (sigma2_p20 + 0.25)
        unif3 = sigma3_p20 / (sigma3_p90 + 1e-4)

        # 4. Mid-scale structure tensor directional coherence (sigma_d=1.8, rho=4.0)
        gxy = F.conv2d(F.pad(g18, (1, 1, 1, 1), mode="reflect"), self.sobel_xy)  # [B, 2, H, W]
        gx, gy = gxy[:, 0:1], gxy[:, 1:2]
        j_raw = torch.cat([gx * gx, gy * gy, gx * gy], dim=1)  # [B, 3, H, W]
        j_blur = F.conv2d(_reflect101_pad_1d_h(j_raw, self.pad_g40), self.k_g40_v3, groups=3)
        j_blur = F.conv2d(_reflect101_pad_1d_w(j_blur, self.pad_g40), self.k_g40_h3, groups=3)
        jxx, jyy, jxy = j_blur[:, 0:1], j_blur[:, 1:2], j_blur[:, 2:3]
        tr = jxx + jyy
        diff = jxx - jyy
        coh = (diff * diff + 4.0 * jxy * jxy) / (tr * tr + 1e-6)

        e_sum = self._tile_reshape(tr).sum(dim=2)
        ec_sum = self._tile_reshape(tr * coh).sum(dim=2)
        c_tiles = ec_sum / (e_sum + 1e-6)
        coh_mid_p80 = _quantile_32(c_tiles, 0.80)

        return {
            "sigma2_p20": sigma2_p20,
            "sigma3_p20": sigma3_p20,
            "sigma3_p90": sigma3_p90,
            "rho32": rho32,
            "unif3": unif3,
            "coh_mid_p80": coh_mid_p80,
        }

    @torch.no_grad()
    def forward(
        self,
        cam_bgr: torch.Tensor,
        valid_hw: Optional[Tuple[int, int]] = None,
        return_details: bool = False,
    ):
        """Return g_spatial in [0, 1] of shape [B]."""
        inv = self.extract_invariants(cam_bgr, valid_hw=valid_hw)
        f_floor = _smoothstep((inv["sigma3_p20"] - self.tau_floor) / self.delta_floor)
        f_scale = _smoothstep((inv["rho32"] - self.tau_scale) / self.delta_scale)
        f_unif = _smoothstep((inv["unif3"] - self.tau_unif) / self.delta_unif)
        f_coh = _smoothstep((self.tau_coh - inv["coh_mid_p80"]) / self.delta_coh)

        q_scatter = f_floor * f_scale * f_unif * f_coh
        # All-black frame bypass -> 1.0 (g_vis already forces exact 0.0 on black frames)
        is_black = cam_bgr.amax(dim=(1, 2, 3)) <= 1e-6
        g_spatial = torch.where(is_black, torch.ones_like(q_scatter), 1.0 - q_scatter)
        if return_details:
            return g_spatial, {
                **inv,
                "f_floor": f_floor,
                "f_scale": f_scale,
                "f_unif": f_unif,
                "f_coh": f_coh,
                "q_scatter": q_scatter,
            }
        return g_spatial


def selftest_gpu_vs_opencv() -> Dict[str, float]:
    """Verify exact numerical consistency vs OpenCV FourRungExtractor and benchmark RTX 5060 Ti latency."""
    import sys
    from pathlib import Path
    import cv2
    import numpy as np

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "tools/analysis"))
    from audit_wave8b_local_spatial_freq import FourRungExtractor, FEAT_IDX, generate_all_conditions, load_uxo_split

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gate = LocalSpatialScatteringGate().to(device).eval()
    assert sum(p.numel() for p in gate.parameters()) == 0, "g_spatial must have ZERO trainable parameters!"

    ext = FourRungExtractor()
    rows = load_uxo_split("train")[:5]
    max_errs = {"sigma2_p20": 0.0, "sigma3_p20": 0.0, "unif3": 0.0, "coh_mid_p80": 0.0, "g_spatial": 0.0}

    for sid, path in rows:
        d0 = cv2.imread(path, cv2.IMREAD_COLOR)
        imgs = generate_all_conditions(d0, sid)
        for cname in ("d0", "d4", "hard_clahe_sharp", "snow_blur1p5", "snow_bokeh_d4"):
            im = imgs[cname]
            ref = ext.extract_all(im)
            s2_ref = float(ref[FEAT_IDX["sp_mid_p20"]])
            s3_ref = float(ref[FEAT_IDX["sp_coarse_p20"]])
            u3_ref = float(ref[FEAT_IDX["sp_coarse_unif"]])
            cm_ref = float(ref[FEAT_IDX["sp_coh_mid_p80"]])
            r32_ref = s3_ref / (s2_ref + 0.25)

            def S_py(z: float) -> float:
                t = max(0.0, min(1.0, z))
                return t * t * (3.0 - 2.0 * t)

            q_ref = (
                S_py((s3_ref - 2.05) / 1.00)
                * S_py((r32_ref - 0.66) / 0.20)
                * S_py((u3_ref - 0.45) / 0.20)
                * S_py((0.28 - cm_ref) / 0.12)
            )
            g_ref = 1.0 - q_ref

            # Test padded 640x640 tensor input (matching DA-BLOG forward_detailed!)
            canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
            canvas[:360, :640] = im
            tx = torch.from_numpy(canvas).permute(2, 0, 1).unsqueeze(0).float().to(device)
            g_gpu, det = gate(tx, return_details=True)

            max_errs["sigma2_p20"] = max(max_errs["sigma2_p20"], abs(float(det["sigma2_p20"]) - s2_ref))
            max_errs["sigma3_p20"] = max(max_errs["sigma3_p20"], abs(float(det["sigma3_p20"]) - s3_ref))
            max_errs["unif3"] = max(max_errs["unif3"], abs(float(det["unif3"]) - u3_ref))
            max_errs["coh_mid_p80"] = max(max_errs["coh_mid_p80"], abs(float(det["coh_mid_p80"]) - cm_ref))
            max_errs["g_spatial"] = max(max_errs["g_spatial"], abs(float(g_gpu) - g_ref))

    # All-black frame bypass check
    z_black = torch.zeros((2, 3, 640, 640), device=device)
    g_black = gate(z_black)
    assert torch.allclose(g_black, torch.ones_like(g_black)), f"Black bypass failed: {g_black}"

    # GPU batch=1 latency benchmark (200 runs with CUDA sync)
    dummy = torch.rand((1, 3, 640, 640), device=device) * 255.0
    for _ in range(30):
        _ = gate(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_runs = 200
    for _ in range(n_runs):
        _ = gate(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_frame = (time.perf_counter() - t0) * 1000.0 / n_runs

    return {
        "device": str(device),
        "trainable_params": 0,
        "gpu_batch1_ms_per_frame": round(ms_per_frame, 4),
        "max_abs_err_vs_opencv": {k: round(v, 6) for k, v in max_errs.items()},
        "black_bypass_exact_1": True,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(selftest_gpu_vs_opencv(), indent=2))
