"""Wave 8B Zero-Training 4-Rung Spatial vs. Frequency Audit & DA-BLOG Gate Leakage Check.

Pre-registered protocol:
  experiment/plans/wave8b-local-spatial-freq-audit-20261228.md

Strict guarantees:
  - Zero training / zero weight updates / zero edits to frozen models or original research dir.
  - Zero Test contact (UXO Test1449/Test885, RGBS50 Test6382, RGBS2K test.txt are NEVER read;
    test_content_read = False).
  - Calibration strictly uses UXO Train1445 + stratified RGBS50 Train (2,000 frames).
  - Unseen evaluation strictly runs on UXO Val1531 (1,531), RGBS50 Val6518 dual (3,945),
    and independent 3rd underwater dataset RGBS2K Train (1,576).
  - Bit-for-bit consistency check against Codex's verified UXO/RGBS50 replay arrays
    (experiment/archive/uxo-wave8a-frequency-audit/joint-gate/replay.zip).

Run with project WSL GPU Python:
  /home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python -B -u tools/analysis/audit_wave8b_local_spatial_freq.py
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
import zipfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
BASE = ROOT / "tools/baselines"
RUN_ROOT = ROOT / "runs/uxo-sonar-regime-fusion-lite"
OUT_DIR = RUN_ROOT / "wave8b-local-sf-audit"
UXO_SPLIT_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"
UXO_SRC_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
RGBS50_DIR = ROOT / "DataSet/sources/rgbs50"
RGBS2K_DIR = Path("/mnt/d/pby/sonar_detection_workflow/rgbs2k")
CODEX_JOINT_ZIP = ROOT / "experiment/archive/uxo-wave8a-frequency-audit/joint-gate/replay.zip"
CODEX_ORIG_ZIP = ROOT / "experiment/archive/uxo-wave8a-frequency-audit/replay.zip"

sys.path.insert(0, str(BASE))
from da_cmold_models import _SpatialFreqFFTContext, compute_physical_iqm_vec  # noqa: E402
from da_cmold_phase2 import OOD_LEVELS, degrade_any_bgr  # noqa: E402

# Resolve local RGBS50 lossless 640x360 memmap cache (read-only)
_rgb_src_text = (BASE / "run_rgbs50_wave3_lite.py").read_text(encoding="utf-8")
_m_cache = re.search(r'--cache-dir", type=str, default="([^"]+)"', _rgb_src_text)
assert _m_cache is not None
RGBS50_CACHE = Path(os.getenv("RGB_VAL_CACHE") or _m_cache.group(1))

# Condition taxonomy (strictly pre-registered)
CLEAN_CONDITIONS = ("d0", "cast", "d1", "d2", "d3", "d4")
HARD_NORMAL_CONDITIONS = ("hard_sharpen", "hard_clahe_sharp", "hard_jpeg85", "hard_mild_iso")
ALL_NORMAL_CONDITIONS = CLEAN_CONDITIONS + HARD_NORMAL_CONDITIONS

CODEX_SNOW_CONDITIONS = ("ood_marine_snow", "d4_gauss_only", "d4_dots_only", "snow_blur1p5")
BLUR_SWEEP_EXTRA = ("snow_blur0p8", "snow_blur2p5")
BOKEH_SNOW_CONDITIONS = ("snow_bokeh_d4", "snow_bokeh_d2", "snow_bokeh_pure")
ALL_SNOW_CONDITIONS = (
    "ood_marine_snow",
    "d4_gauss_only",
    "d4_dots_only",
    "snow_blur0p8",
    "snow_blur1p5",
    "snow_blur2p5",
    "snow_bokeh_d4",
    "snow_bokeh_d2",
    "snow_bokeh_pure",
)
BLURRED_SNOW_SUBSET = (
    "snow_blur0p8",
    "snow_blur1p5",
    "snow_blur2p5",
    "snow_bokeh_d4",
    "snow_bokeh_d2",
    "snow_bokeh_pure",
)
SHARP_SNOW_SUBSET = ("ood_marine_snow", "d4_gauss_only", "d4_dots_only")

ALL_CONDITIONS = ALL_NORMAL_CONDITIONS + ALL_SNOW_CONDITIONS

# Feature schema (exact 4-rung separation)
RUNG1_NAMES = ("g_sigma_L",)
RUNG2_NAMES = ("g_r_um", "g_alpha", "g_acdc")
RUNG3_NAMES = (
    "sp_fine_p20",
    "sp_fine_med",
    "sp_fine_unif",
    "sp_mid_p20",
    "sp_mid_med",
    "sp_mid_unif",
    "sp_coarse_p20",
    "sp_coarse_med",
    "sp_coarse_unif",
    "sp_log_fine_mid",
    "sp_log_mid_coarse",
    "sp_coh_fine_med",
    "sp_coh_fine_p80",
    "sp_coh_mid_med",
    "sp_coh_mid_p80",
    "sp_incoh_mid_floor",
)
RUNG4_NAMES = (
    "fft_rum_p20",
    "fft_rum_med",
    "fft_rum_std",
    "fft_rhl_p20",
    "fft_rhl_med",
    "fft_rml_p20",
    "fft_rml_med",
    "fft_rml_std",
    "fft_bump_p20",
    "fft_bump_med",
    "fft_slope_med",
    "fft_slope_p80",
    "fft_pow_mh_p20",
    "fft_pow_mh_unif",
    "fft_ang_ent_p20",
    "fft_ang_ent_med",
)
ALL_FEATURE_NAMES = RUNG1_NAMES + RUNG2_NAMES + RUNG3_NAMES + RUNG4_NAMES
FEAT_IDX = {name: i for i, name in enumerate(ALL_FEATURE_NAMES)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def smoothstep(z: np.ndarray) -> np.ndarray:
    t = np.clip(z, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Exact Degradation & Stress Generators (Deterministic by sample_id CRC32)
# ---------------------------------------------------------------------------

def _codex_controls(d4_bgr: np.ndarray, sid: str, ref_snow_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact bit-for-bit reproduction of Codex frequency.py controls()."""
    rng = np.random.default_rng(
        np.random.SeedSequence([zlib.crc32(sid.encode("utf-8")), OOD_LEVELS.index("ood_marine_snow") + 101, 0])
    )
    clean = cv2.cvtColor(d4_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    noise = rng.normal(0.0, 35.0, size=clean.shape).astype(np.float32)
    gauss = np.clip(clean + noise, 0.0, 255.0)
    mask = rng.random(clean.shape[:2]) < 0.020
    dots = clean.copy()
    if mask.any():
        bright = rng.uniform(210.0, 255.0, size=(int(mask.sum()), 1)).astype(np.float32)
        dots[mask] = np.clip(bright * np.array([[0.85, 0.96, 1.00]], dtype=np.float32), 0.0, 255.0)
    both = gauss.copy()
    both[mask] = dots[mask]
    both_bgr = cv2.cvtColor(both.astype(np.uint8), cv2.COLOR_RGB2BGR)
    assert np.array_equal(both_bgr, ref_snow_bgr), f"Codex snow mismatch on {sid}"
    gauss_bgr = cv2.cvtColor(gauss.astype(np.uint8), cv2.COLOR_RGB2BGR)
    dots_bgr = cv2.cvtColor(dots.astype(np.uint8), cv2.COLOR_RGB2BGR)
    blur1p5 = cv2.GaussianBlur(ref_snow_bgr, (0, 0), sigmaX=1.5)
    return gauss_bgr, dots_bgr, blur1p5


def _make_hard_normals(d0_bgr: np.ndarray, sid: str) -> Dict[str, np.ndarray]:
    # 1. hard_sharpen: unsharp mask boosting real scene edges
    f = d0_bgr.astype(np.float32)
    blur12 = cv2.GaussianBlur(f, (0, 0), sigmaX=1.2)
    hard_sharpen = np.clip(f + 1.5 * (f - blur12), 0.0, 255.0).astype(np.uint8)

    # 2. hard_clahe_sharp: underwater automatic contrast enhancement (CLAHE on L + mild sharpen)
    lab = cv2.cvtColor(d0_bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    c_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR).astype(np.float32)
    c_blur = cv2.GaussianBlur(c_bgr, (0, 0), sigmaX=1.0)
    hard_clahe_sharp = np.clip(c_bgr + 1.0 * (c_bgr - c_blur), 0.0, 255.0).astype(np.uint8)

    # 3. hard_jpeg85: JPEG quality 85 round-trip
    ok, buf = cv2.imencode(".jpg", d0_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    hard_jpeg85 = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    # 4. hard_mild_iso: mild sensor noise std=10 (no marine snow, target clearly visible)
    rng = np.random.default_rng(np.random.SeedSequence([zlib.crc32(sid.encode("utf-8")), 301, 0]))
    iso = np.clip(f + rng.normal(0.0, 10.0, size=f.shape).astype(np.float32), 0.0, 255.0).astype(np.uint8)
    return {
        "hard_sharpen": hard_sharpen,
        "hard_clahe_sharp": hard_clahe_sharp,
        "hard_jpeg85": hard_jpeg85,
        "hard_mild_iso": iso,
    }


def _add_bokeh_marine_snow(
    base_bgr: np.ndarray,
    sid: str,
    tag: int,
    n_particles: int,
    r_buckets: Sequence[Tuple[float, float, float]],
    noise_std: float,
) -> np.ndarray:
    """Physically realistic defocused multi-pixel marine snow particles across full frame.

    Each depth bucket draws soft circular scatter discs on an alpha/color canvas and blurs
    with an optical PSF Gaussian proportional to particle radius before alpha-compositing.
    """
    rng = np.random.default_rng(np.random.SeedSequence([zlib.crc32(sid.encode("utf-8")), tag, 0]))
    h, w = base_bgr.shape[:2]
    out = base_bgr.astype(np.float32)
    # Blue-green underwater strobe backscatter tint in BGR order
    tint_bgr = np.array([1.00, 0.95, 0.82], dtype=np.float32)

    n_b = len(r_buckets)
    per_b = [n_particles // n_b] * n_b
    for i in range(n_particles - sum(per_b)):
        per_b[i] += 1

    for (r_lo, r_hi, psf_sigma), cnt in zip(r_buckets, per_b):
        alpha_map = np.zeros((h, w), dtype=np.float32)
        val_map = np.zeros((h, w), dtype=np.float32)
        ys = rng.uniform(0.0, float(h), size=cnt)
        xs = rng.uniform(0.0, float(w), size=cnt)
        rs = rng.uniform(r_lo, r_hi, size=cnt)
        alphas = rng.uniform(0.50, 0.92, size=cnt)
        brights = rng.uniform(170.0, 248.0, size=cnt)
        for x, y, r, al, br in zip(xs, ys, rs, alphas, brights):
            cx, cy = int(round(x)), int(round(y))
            rad = max(1, int(round(r)))
            cv2.circle(alpha_map, (cx, cy), rad, float(al), thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(val_map, (cx, cy), rad, float(br), thickness=-1, lineType=cv2.LINE_AA)
        alpha_blur = np.clip(cv2.GaussianBlur(alpha_map, (0, 0), sigmaX=psf_sigma), 0.0, 0.95)
        val_blur = cv2.GaussianBlur(val_map, (0, 0), sigmaX=psf_sigma)
        # Preserve particle core brightness after PSF feathering
        peak_val = np.where(alpha_blur > 1e-3, np.clip(val_blur / np.maximum(alpha_blur, 0.25), 0.0, 255.0), 0.0)
        part_bgr = peak_val[:, :, None] * tint_bgr[None, None, :]
        out = out * (1.0 - alpha_blur[:, :, None]) + part_bgr * alpha_blur[:, :, None]

    if noise_std > 0.0:
        out = out + rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def generate_all_conditions(d0_bgr: np.ndarray, sid: str) -> Dict[str, np.ndarray]:
    """Generate all 19 pre-registered conditions deterministically for one 640x360 BGR image."""
    assert d0_bgr.shape == (360, 640, 3) and d0_bgr.dtype == np.uint8
    imgs: Dict[str, np.ndarray] = {"d0": d0_bgr}
    for lv in ("cast", "d1", "d2", "d3", "d4", "ood_marine_snow"):
        imgs[lv] = degrade_any_bgr(d0_bgr, sid, lv, seed=0)

    gauss_bgr, dots_bgr, blur1p5 = _codex_controls(imgs["d4"], sid, imgs["ood_marine_snow"])
    imgs["d4_gauss_only"] = gauss_bgr
    imgs["d4_dots_only"] = dots_bgr
    imgs["snow_blur1p5"] = blur1p5
    imgs["snow_blur0p8"] = cv2.GaussianBlur(imgs["ood_marine_snow"], (0, 0), sigmaX=0.8)
    imgs["snow_blur2p5"] = cv2.GaussianBlur(imgs["ood_marine_snow"], (0, 0), sigmaX=2.5)

    imgs.update(_make_hard_normals(d0_bgr, sid))

    buckets_std = ((1.8, 2.6, 1.3), (2.6, 3.6, 1.9), (3.6, 4.6, 2.5))
    buckets_pure = ((2.0, 3.0, 1.6), (3.0, 4.0, 2.2), (4.0, 5.2, 2.8))
    imgs["snow_bokeh_d4"] = _add_bokeh_marine_snow(imgs["d4"], sid, tag=401, n_particles=220, r_buckets=buckets_std, noise_std=12.0)
    imgs["snow_bokeh_d2"] = _add_bokeh_marine_snow(imgs["d2"], sid, tag=402, n_particles=260, r_buckets=buckets_std, noise_std=12.0)
    imgs["snow_bokeh_pure"] = _add_bokeh_marine_snow(imgs["d4"], sid, tag=403, n_particles=260, r_buckets=buckets_pure, noise_std=0.0)
    return imgs


# ---------------------------------------------------------------------------
# 4-Rung Feature Extractor (Identical 4x8 = 32 Tiles of 90x80 for Rung 3 & Rung 4)
# ---------------------------------------------------------------------------

class FourRungExtractor:
    """Computes Rung 1 (Global Laplacian), Rung 2 (Global FFT),
    Rung 3 (Local Spatial-Only, zero FFT), and Rung 4 (Local Tiled FFT) on 640x360 BGR.
    """

    def __init__(self, rows: int = 4, cols: int = 8, tile_h: int = 90, tile_w: int = 80, n_ang: int = 8):
        self.rows = rows
        self.cols = cols
        self.tile_h = tile_h
        self.tile_w = tile_w
        self.n_tiles = rows * cols
        assert rows * tile_h == 360 and cols * tile_w == 640

        # Rung 2: exact Wave 8A / Codex 320x180 FFT context
        self.global_fft_ctx = _SpatialFreqFFTContext(180, 320, 36)

        # Rung 4: precomputed 90x80 local tile 2D-rFFT geometry
        wy = np.hanning(tile_h).astype(np.float32)
        wx = np.hanning(tile_w).astype(np.float32)
        self.tile_win = np.outer(wy, wx)[None, :, :]  # [1, 90, 80]

        fy = np.fft.fftfreq(tile_h).astype(np.float32)[:, None]
        fx = np.fft.rfftfreq(tile_w).astype(np.float32)[None, :]
        fr = np.hypot(fy, fx)  # [90, 41]
        ang = np.mod(np.arctan2(fy, fx), math.pi)  # [0, pi)

        mult = np.full((tile_h, tile_w // 2 + 1), 2.0, dtype=np.float32)
        mult[:, 0] = 1.0
        if tile_w % 2 == 0:
            mult[:, -1] = 1.0

        # Normalized band weights (mean power density per effective bin -> zero area bias!)
        def make_band(lo: float, hi: float) -> Tuple[np.ndarray, np.ndarray, float]:
            m = (fr > lo) & (fr <= hi)
            idx = np.flatnonzero(m)
            w = mult.ravel()[idx].astype(np.float64)
            return idx, w, float(w.sum())

        self.b_low = make_band(0.015, 0.06)
        self.b_mid = make_band(0.06, 0.18)
        self.b_high = make_band(0.18, 0.32)
        self.b_ultra = make_band(0.32, 0.50)

        # Radial log-power slope grid (16 log-spaced bins in [0.025, 0.45])
        n_rb = 16
        edges = np.geomspace(0.025, 0.45, n_rb + 1).astype(np.float32)
        centers = np.sqrt(edges[:-1] * edges[1:])
        self.rb_log_f = np.log10(centers).astype(np.float64)
        self.rb_xc = self.rb_log_f - self.rb_log_f.mean()
        self.rb_denom = float(np.sum(self.rb_xc ** 2))
        self.rb_idx_list: List[Tuple[np.ndarray, np.ndarray, float]] = []
        for k in range(n_rb):
            m = (fr >= edges[k]) & (fr < edges[k + 1])
            idx = np.flatnonzero(m)
            w = mult.ravel()[idx].astype(np.float64)
            self.rb_idx_list.append((idx, w, max(float(w.sum()), 1.0)))

        # 8-sector angular spectrum weights in mid+high ring (0.05 < fr <= 0.30)
        self.n_ang = n_ang
        self.ang_sectors: List[Tuple[np.ndarray, np.ndarray]] = []
        ring = (fr > 0.05) & (fr <= 0.30)
        for s in range(n_ang):
            a0 = s * (math.pi / n_ang)
            a1 = (s + 1) * (math.pi / n_ang)
            m = ring & (ang >= a0) & (ang < a1)
            idx = np.flatnonzero(m)
            w = mult.ravel()[idx].astype(np.float64)
            self.ang_sectors.append((idx, w))

    def _tile_view(self, arr2d: np.ndarray) -> np.ndarray:
        """Reshape (360, 640) -> (32, 90, 80) zero-copy view."""
        return arr2d.reshape(self.rows, self.tile_h, self.cols, self.tile_w).transpose(0, 2, 1, 3).reshape(
            self.n_tiles, self.tile_h, self.tile_w
        )

    def extract_rung1(self, gray: np.ndarray) -> np.ndarray:
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        u0 = math.log1p(max(float(lap.var()), 0.0)) / 8.0
        sigma_L = math.sqrt(math.expm1(8.0 * u0) / 20.0)
        return np.array([sigma_L], dtype=np.float64)

    def extract_rung2(self, img_bgr: np.ndarray) -> np.ndarray:
        f3 = self.global_fft_ctx.compute_freq3(img_bgr)
        return np.array([float(f3[0]) * 2.0, float(f3[1]) * 3.0, float(f3[2]) * 3.0], dtype=np.float64)

    def _structure_tensor_coherence(self, gray: np.ndarray, sigma_d: float, sigma_rho: float) -> Tuple[float, float]:
        g_s = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma_d)
        gx = cv2.Sobel(g_s, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g_s, cv2.CV_32F, 0, 1, ksize=3)
        jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigmaX=sigma_rho)
        jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigmaX=sigma_rho)
        jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigmaX=sigma_rho)
        tr = jxx + jyy
        diff = jxx - jyy
        coh = (diff * diff + 4.0 * jxy * jxy) / (tr * tr + 1e-6)
        # Per-tile energy-weighted directional coherence
        e_tiles = self._tile_view(tr)
        ec_tiles = self._tile_view(tr * coh)
        e_sum = e_tiles.sum(axis=(1, 2))
        ec_sum = ec_tiles.sum(axis=(1, 2))
        c_tiles = ec_sum / (e_sum + 1e-6)
        return float(np.median(c_tiles)), float(np.percentile(c_tiles, 80))

    def extract_rung3(self, gray: np.ndarray) -> np.ndarray:
        # 1. Fine scale: 4-neighbor Laplacian per tile
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        lap_t = self._tile_view(lap)
        s1 = np.sqrt(np.maximum(lap_t.var(axis=(1, 2)), 0.0) / 20.0)

        # 2. Multi-scale DoG (pure spatial band-pass for blurred/bokeh particles)
        g1 = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0)
        g2 = cv2.GaussianBlur(gray, (0, 0), sigmaX=2.0)
        g25 = cv2.GaussianBlur(gray, (0, 0), sigmaX=2.5)
        g5 = cv2.GaussianBlur(gray, (0, 0), sigmaX=5.0)
        d2 = g1 - g25
        d3 = g2 - g5
        s2 = self._tile_view(d2).std(axis=(1, 2))
        s3 = self._tile_view(d3).std(axis=(1, 2))

        def stats(v: np.ndarray) -> Tuple[float, float, float]:
            p20 = float(np.percentile(v, 20))
            med = float(np.median(v))
            p90 = float(np.percentile(v, 90))
            unif = p20 / (p90 + 1e-4)
            return p20, med, unif

        f_p20, f_med, f_unif = stats(s1)
        m_p20, m_med, m_unif = stats(s2)
        c_p20, c_med, c_unif = stats(s3)

        log_fm = math.log10((f_med + 1e-4) / (m_med + 1e-4))
        log_mc = math.log10((m_med + 1e-4) / (c_med + 1e-4))

        # 3. Multi-scale Structure Tensor directional coherence (ZERO FFT)
        coh_f_med, coh_f_p80 = self._structure_tensor_coherence(gray, sigma_d=0.8, sigma_rho=2.5)
        coh_m_med, coh_m_p80 = self._structure_tensor_coherence(gray, sigma_d=1.8, sigma_rho=4.0)
        incoh_mid_floor = m_p20 * (1.0 - coh_m_p80)

        return np.array(
            [
                f_p20, f_med, f_unif,
                m_p20, m_med, m_unif,
                c_p20, c_med, c_unif,
                log_fm, log_mc,
                coh_f_med, coh_f_p80,
                coh_m_med, coh_m_p80,
                incoh_mid_floor,
            ],
            dtype=np.float64,
        )

    def extract_rung4(self, gray: np.ndarray) -> np.ndarray:
        tiles = self._tile_view(gray * (1.0 / 255.0))  # [32, 90, 80]
        tiles = (tiles - tiles.mean(axis=(1, 2), keepdims=True)) * self.tile_win
        F = np.fft.rfft2(tiles, axes=(1, 2))
        P = (F.real * F.real + F.imag * F.imag) / float(self.tile_h * self.tile_w)
        P_flat = P.reshape(self.n_tiles, -1)

        # Mean power density per frequency bin in each radial band (eliminates bin-area bias)
        def band_density(b: Tuple[np.ndarray, np.ndarray, float]) -> np.ndarray:
            idx, w, wsum = b
            return (P_flat[:, idx] @ w) / wsum

        p_low = band_density(self.b_low)
        p_mid = band_density(self.b_mid)
        p_high = band_density(self.b_high)
        p_ultra = band_density(self.b_ultra)

        eps = 1e-12
        r_um = np.log10((p_ultra + eps) / (p_mid + eps))
        r_hl = np.log10((p_high + eps) / (p_low + eps))
        r_ml = np.log10((p_mid + eps) / (p_low + eps))
        bump = np.log10(p_mid + eps) - 0.5 * (np.log10(p_low + eps) + np.log10(p_ultra + eps))

        # Per-tile radial spectral slope alpha
        n_rb = len(self.rb_idx_list)
        rb_log_p = np.empty((self.n_tiles, n_rb), dtype=np.float64)
        for k, (idx, w, wsum) in enumerate(self.rb_idx_list):
            rb_log_p[:, k] = np.log10((P_flat[:, idx] @ w) / wsum + eps)
        ys = rb_log_p - rb_log_p.mean(axis=1, keepdims=True)
        slopes = -(ys @ self.rb_xc) / self.rb_denom

        # Tile mid+high total power (absolute spectral floor + tiling uniformity)
        e_mh = (P_flat[:, self.b_mid[0]] @ self.b_mid[1]) + (P_flat[:, self.b_high[0]] @ self.b_high[1])
        pow_mh_p20 = float(math.log10(float(np.percentile(e_mh, 20)) + eps))
        pow_mh_unif = float(np.percentile(e_mh, 20)) / (float(np.percentile(e_mh, 90)) + 1e-12)

        # 8-sector angular spectrum entropy per tile (isotropy measure in 0.05..0.30)
        ang_e = np.empty((self.n_tiles, self.n_ang), dtype=np.float64)
        for s, (idx, w) in enumerate(self.ang_sectors):
            ang_e[:, s] = P_flat[:, idx] @ w
        ang_sum = ang_e.sum(axis=1, keepdims=True) + eps
        ang_p = ang_e / ang_sum
        ang_ent = -np.sum(ang_p * np.log(np.maximum(ang_p, 1e-15)), axis=1) / math.log(self.n_ang)

        return np.array(
            [
                float(np.percentile(r_um, 20)), float(np.median(r_um)), float(np.std(r_um)),
                float(np.percentile(r_hl, 20)), float(np.median(r_hl)),
                float(np.percentile(r_ml, 20)), float(np.median(r_ml)), float(np.std(r_ml)),
                float(np.percentile(bump, 20)), float(np.median(bump)),
                float(np.median(slopes)), float(np.percentile(slopes, 80)),
                pow_mh_p20, pow_mh_unif,
                float(np.percentile(ang_ent, 20)), float(np.median(ang_ent)),
            ],
            dtype=np.float64,
        )

    def extract_all(self, img_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return np.concatenate([
            self.extract_rung1(gray),
            self.extract_rung2(img_bgr),
            self.extract_rung3(gray),
            self.extract_rung4(gray),
        ])


# ---------------------------------------------------------------------------
# Strict Non-Test Dataset Loaders
# ---------------------------------------------------------------------------

def load_uxo_split(role: str) -> List[Tuple[str, str]]:
    """Load strictly 'train' (1,445) or 'val' (1,531) UXO camera paths. NEVER reads test.txt."""
    assert role in ("train", "val"), f"Forbidden split {role!r}"
    txt = UXO_SPLIT_DIR / f"{role}.txt"
    ids = [x.strip() for x in txt.read_text(encoding="utf-8").splitlines() if x.strip()]
    expected = 1445 if role == "train" else 1531
    assert len(ids) == len(set(ids)) == expected, f"UXO {role} count mismatch: {len(ids)}"
    id_set = set(ids)
    # Cross-check zero overlap with opposite split
    other = "val" if role == "train" else "train"
    other_ids = set(x.strip() for x in (UXO_SPLIT_DIR / f"{other}.txt").read_text(encoding="utf-8").splitlines() if x.strip())
    assert id_set.isdisjoint(other_ids)

    sid_to_path: Dict[str, str] = {}
    with (UXO_SRC_DIR / "pairs.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            sid = r["sample"]
            if sid in id_set:
                p = UXO_SRC_DIR / r["camera"]["file_name"]
                assert p.is_file(), f"Missing UXO camera image: {p}"
                sid_to_path[sid] = str(p)
    assert len(sid_to_path) == expected
    return [(sid, sid_to_path[sid]) for sid in sorted(ids)]


def load_rgbs50_val_dual() -> Tuple[List[Tuple[str, int]], List[str]]:
    """Load strictly RGBS50 Val6518 dual-visible 3,945 frames via val_cam_640.npy. Never reads test."""
    sons = [json.loads(s) for s in (RGBS50_DIR / "val.jsonl").read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    cams = [json.loads(s) for s in (RGBS50_DIR / "val-camera.jsonl").read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    camids = [r["sample_id"] for r in cams]
    assert len(camids) == len(set(camids)) == 4082
    assert len(sons) == 6518
    idx_meta = json.loads((RGBS50_CACHE / "val_cam_640_idx.json").read_text(encoding="utf-8"))
    sid_to_idx = idx_meta["sid_to_idx"]
    assert sid_to_idx == {sid: i for i, sid in enumerate(camids)}
    out = [(r["sample_id"], sid_to_idx[r["sample_id"]]) for r in sons if r["sample_id"] in sid_to_idx]
    assert len(out) == 3945
    return out, camids


def load_rgbs50_train_stratified(target_n: int = 2000) -> List[Tuple[str, int]]:
    """Deterministically sample target_n stratified frames from RGBS50 train-camera.jsonl (12,330)."""
    cams = [json.loads(s) for s in (RGBS50_DIR / "train-camera.jsonl").read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    idx_meta = json.loads((RGBS50_CACHE / "train_cam_640_idx.json").read_text(encoding="utf-8"))
    sid_to_idx = idx_meta["sid_to_idx"]
    assert len(cams) == len(sid_to_idx) == 12330

    # Verify zero sequence/sample overlap with Val
    val_cams = [json.loads(s)["sample_id"] for s in (RGBS50_DIR / "val-camera.jsonl").read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    val_seqs = {s.split("/")[0] for s in val_cams}
    by_seq: Dict[str, List[Tuple[str, int]]] = {}
    for r in cams:
        sid = r["sample_id"]
        seq = sid.split("/")[0]
        assert seq not in val_seqs, f"Train/Val sequence leak: {seq}"
        by_seq.setdefault(seq, []).append((sid, sid_to_idx[sid]))

    # Proportional deterministic stride sampling per sequence
    seqs = sorted(by_seq.keys())
    total = sum(len(v) for v in by_seq.values())
    alloc = {s: max(1, int(round(target_n * len(by_seq[s]) / total))) for s in seqs}
    # Adjust rounding to match target_n exactly
    diff = target_n - sum(alloc.values())
    for s in sorted(seqs, key=lambda x: len(by_seq[x]), reverse=True):
        if diff == 0:
            break
        if diff > 0 and alloc[s] < len(by_seq[s]):
            alloc[s] += 1
            diff -= 1
        elif diff < 0 and alloc[s] > 1:
            alloc[s] -= 1
            diff += 1

    sampled: List[Tuple[str, int]] = []
    for s in seqs:
        items = sorted(by_seq[s], key=lambda kv: int(kv[0].split("/")[1]))
        k = alloc[s]
        pick = np.linspace(0, len(items) - 1, k, dtype=int)
        for p in pick:
            sampled.append(items[int(p)])
    assert len(sampled) == target_n and len({x[0] for x in sampled}) == target_n
    return sampled


def load_rgbs2k_train() -> List[Tuple[str, str]]:
    """Load strictly RGBS2K official train.txt (1,576 frames). NEVER reads test.txt."""
    tr_ids = [x.strip() for x in (RGBS2K_DIR / "train.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(tr_ids) == len(set(tr_ids)) == 1576
    zp = RGBS2K_DIR / "RGBS2K.zip"
    with zipfile.ZipFile(zp, "r") as zf:
        names = set(zf.namelist())
    rows: List[Tuple[str, str]] = []
    for sid in sorted(tr_ids):
        member = f"RGBS2K/RGB/Imgs/{sid}_RGB.png"
        assert member in names, f"Missing RGBS2K train member: {member}"
        rows.append((sid, member))
    return rows


# ---------------------------------------------------------------------------
# Multiprocessing Worker Context
# ---------------------------------------------------------------------------

_W_EXT: Optional[FourRungExtractor] = None
_W_MMAP: Optional[np.memmap] = None
_W_ZF: Optional[zipfile.ZipFile] = None
_W_MODE: str = ""


def _init_worker(mode: str, aux_path: Optional[str]) -> None:
    global _W_EXT, _W_MMAP, _W_ZF, _W_MODE
    cv2.setNumThreads(1)
    _W_MODE = mode
    _W_EXT = FourRungExtractor()
    _W_MMAP = None
    _W_ZF = None
    if mode == "mmap":
        assert aux_path is not None
        _W_MMAP = np.load(aux_path, mmap_mode="r")
    elif mode == "zip":
        assert aux_path is not None
        _W_ZF = zipfile.ZipFile(aux_path, "r")


def _load_d0_in_worker(key: Any) -> np.ndarray:
    if _W_MODE == "file":
        im = cv2.imread(str(key), cv2.IMREAD_COLOR)
        assert im is not None and im.shape == (360, 640, 3), f"Bad UXO image {key}"
        return im
    if _W_MODE == "mmap":
        assert _W_MMAP is not None
        im = np.asarray(_W_MMAP[int(key)])
        assert im.shape == (360, 640, 3)
        return im
    if _W_MODE == "zip":
        assert _W_ZF is not None
        raw = _W_ZF.read(str(key))
        im = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert im is not None
        h, w = im.shape[:2]
        if (h, w) != (360, 640):
            # Same resize_fit_bgr INTER_LINEAR convention as RGBS50 (1920x1080 -> 640x360)
            im = cv2.resize(im, (640, 360), interpolation=cv2.INTER_LINEAR)
        return im
    raise ValueError(f"Unknown worker mode {_W_MODE!r}")


def _process_one(item: Tuple[str, Any]) -> np.ndarray:
    assert _W_EXT is not None
    sid, key = item
    d0 = _load_d0_in_worker(key)
    imgs = generate_all_conditions(d0, sid)
    out = np.empty((len(ALL_CONDITIONS), len(ALL_FEATURE_NAMES)), dtype=np.float32)
    for ci, cname in enumerate(ALL_CONDITIONS):
        out[ci] = _W_EXT.extract_all(imgs[cname]).astype(np.float32)
    return out


def extract_dataset_features(
    name: str,
    rows: Sequence[Tuple[str, Any]],
    mode: str,
    aux_path: Optional[str],
    cache_npz: Path,
    workers: int = 10,
) -> np.ndarray:
    """Extract [N, n_cond, n_feat] float32 array with local cache reuse if exact IDs/schema match."""
    ids = [r[0] for r in rows]
    if cache_npz.is_file():
        with np.load(cache_npz, allow_pickle=False) as z:
            if (
                z["ids"].tolist() == ids
                and z["conditions"].tolist() == list(ALL_CONDITIONS)
                and z["features"].tolist() == list(ALL_FEATURE_NAMES)
            ):
                arr = np.array(z["data"], dtype=np.float32)
                print(f"  [Cache Hit] {name}: {arr.shape} <- {cache_npz.name}", flush=True)
                return arr

    t0 = time.time()
    n = len(rows)
    out = np.empty((n, len(ALL_CONDITIONS), len(ALL_FEATURE_NAMES)), dtype=np.float32)
    with mp.get_context("fork").Pool(workers, initializer=_init_worker, initargs=(mode, aux_path)) as pool:
        for i, mat in enumerate(pool.imap(_process_one, rows, chunksize=8)):
            out[i] = mat
            if (i + 1) % 500 == 0 or (i + 1) == n:
                print(f"  [Extract {name}] {i + 1}/{n} ({time.time() - t0:.1f}s)", flush=True)
    assert np.isfinite(out).all(), f"Non-finite feature in {name}"
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_npz,
        ids=np.array(ids),
        conditions=np.array(ALL_CONDITIONS),
        features=np.array(ALL_FEATURE_NAMES),
        data=out,
    )
    print(f"  [Saved] {name} -> {cache_npz.name} ({time.time() - t0:.1f}s)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Verification Against Codex & Latency Benchmark & Sample Montage
# ---------------------------------------------------------------------------

def verify_against_codex(uxo_val_arr: np.ndarray, uxo_ids: List[str], rgb_val_arr: np.ndarray, rgb_ids: List[str]) -> Dict[str, Any]:
    """Assert exact numerical agreement with Codex joint-gate replay arrays (UXO.npz & RGBS50.npz)."""
    report: Dict[str, Any] = {}
    with zipfile.ZipFile(CODEX_JOINT_ZIP, "r") as zf:
        for ds_name, arr, ids in (("UXO", uxo_val_arr, uxo_ids), ("RGBS50", rgb_val_arr, rgb_ids)):
            ref = dict(np.load(io.BytesIO(zf.read(f"{ds_name}.npz"))))
            assert ref["ids"].tolist() == ids, f"ID order mismatch vs Codex {ds_name}"
            ref_names = ref["names"].tolist()
            max_r_err = 0.0
            max_sig_err = 0.0
            checked: List[str] = []
            for lv in ("d0", "cast", "d1", "d2", "d3", "d4", "ood_marine_snow", "d4_gauss_only", "d4_dots_only", "snow_blur1p5"):
                rj = ref_names.index(lv)
                cj = ALL_CONDITIONS.index(lv)
                ref_r = ref["r"][:, rj].astype(np.float64)
                ref_sig = np.sqrt(np.expm1(8.0 * ref["u0"][:, rj].astype(np.float64)) / 20.0)
                cur_r = arr[:, cj, FEAT_IDX["g_r_um"]].astype(np.float64)
                cur_sig = arr[:, cj, FEAT_IDX["g_sigma_L"]].astype(np.float64)
                max_r_err = max(max_r_err, float(np.max(np.abs(cur_r - ref_r))))
                max_sig_err = max(max_sig_err, float(np.max(np.abs(cur_sig - ref_sig))))
                checked.append(lv)
            assert max_r_err < 1e-5, f"Codex r mismatch on {ds_name}: {max_r_err}"
            assert max_sig_err < 1e-4, f"Codex sigma_L mismatch on {ds_name}: {max_sig_err}"
            report[ds_name] = {
                "checked_levels": checked,
                "max_abs_r_diff": max_r_err,
                "max_abs_sigma_L_diff": max_sig_err,
                "passed": True,
            }
    return report


def benchmark_rung_latencies(sample_bgr: np.ndarray, n_runs: int = 80) -> Dict[str, float]:
    cv2.setNumThreads(1)
    ext = FourRungExtractor()
    gray = cv2.cvtColor(sample_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Warmup
    for _ in range(5):
        ext.extract_rung1(gray)
        ext.extract_rung2(sample_bgr)
        ext.extract_rung3(gray)
        ext.extract_rung4(gray)

    def bench(fn) -> float:
        t0 = time.perf_counter()
        for _ in range(n_runs):
            fn()
        return (time.perf_counter() - t0) * 1000.0 / n_runs

    t_r1 = bench(lambda: ext.extract_rung1(gray))
    t_r2 = bench(lambda: ext.extract_rung2(sample_bgr))
    t_r3 = bench(lambda: ext.extract_rung3(gray))
    t_r4 = bench(lambda: ext.extract_rung4(gray))
    return {
        "rung1_global_lap_ms": round(t_r1, 3),
        "rung2_global_fft320_ms": round(t_r2, 3),
        "rung3_local_spatial_ms": round(t_r3, 3),
        "rung4_local_fft_ms": round(t_r4, 3),
        "rung3_plus_rung4_ms": round(t_r3 + t_r4, 3),
    }


def save_sample_montage(uxo_row: Tuple[str, str], rgb_row: Tuple[str, int], rgbs2k_row: Tuple[str, str], out_png: Path) -> None:
    """Save a visual verification montage of key conditions across all 3 datasets."""
    mmap = np.load(RGBS50_CACHE / "val_cam_640.npy", mmap_mode="r")
    with zipfile.ZipFile(RGBS2K_DIR / "RGBS2K.zip", "r") as zf:
        im2k = cv2.imdecode(np.frombuffer(zf.read(rgbs2k_row[1]), np.uint8), cv2.IMREAD_COLOR)
        im2k = cv2.resize(im2k, (640, 360), interpolation=cv2.INTER_LINEAR)
    samples = [
        ("UXO", uxo_row[0], cv2.imread(uxo_row[1], cv2.IMREAD_COLOR)),
        ("RGBS50", rgb_row[0], np.asarray(mmap[rgb_row[1]])),
        ("RGBS2K", rgbs2k_row[0], im2k),
    ]
    show_conds = (
        "d0",
        "hard_sharpen",
        "hard_clahe_sharp",
        "hard_mild_iso",
        "ood_marine_snow",
        "snow_blur0p8",
        "snow_blur1p5",
        "snow_bokeh_d4",
        "snow_bokeh_d2",
        "snow_bokeh_pure",
    )
    tw, th = 224, 126
    pad = 4
    header_h = 22
    canvas_w = len(show_conds) * (tw + pad) + pad
    canvas_h = len(samples) * (th + header_h + pad) + pad
    canvas = np.full((canvas_h, canvas_w, 3), 245, dtype=np.uint8)
    for ri, (dname, sid, d0) in enumerate(samples):
        imgs = generate_all_conditions(d0, sid)
        y0 = pad + ri * (th + header_h + pad)
        for ci, c in enumerate(show_conds):
            x0 = pad + ci * (tw + pad)
            thumb = cv2.resize(imgs[c], (tw, th), interpolation=cv2.INTER_AREA)
            canvas[y0 + header_h : y0 + header_h + th, x0 : x0 + tw] = thumb
            lbl = f"{dname}:{c}" if ci == 0 else c
            cv2.putText(canvas, lbl, (x0 + 3, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (25, 25, 25), 1, cv2.LINE_AA)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), canvas)


# ---------------------------------------------------------------------------
# Strict Train-Only Calibration & Threshold-Free Evaluation Metrics
# ---------------------------------------------------------------------------

def exact_auroc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC via rank averaging (handles ties cleanly)."""
    from scipy.stats import rankdata

    n0 = len(neg_scores)
    n1 = len(pos_scores)
    both = np.concatenate([neg_scores, pos_scores])
    ranks = rankdata(both)
    r1 = float(np.sum(ranks[n0:]))
    return float((r1 - n1 * (n1 + 1) / 2.0) / (n0 * n1))


def tpr_at_fpr(neg_scores: np.ndarray, pos_scores: np.ndarray, target_fpr: float) -> Tuple[float, float]:
    """Compute exact TPR when threshold is set strictly so empirical FPR <= target_fpr."""
    if target_fpr <= 0.0:
        thr = float(np.max(neg_scores))
        tpr = float(np.mean(pos_scores > thr))
        return tpr, thr
    # Choose threshold such that fraction(neg > thr) <= target_fpr
    q = 1.0 - target_fpr
    thr = float(np.quantile(neg_scores, q, method="higher"))
    # Ensure empirical FPR <= target_fpr even with ties
    tpr = float(np.mean(pos_scores > thr))
    return tpr, thr


def fit_l2_logreg(X: np.ndarray, y: np.ndarray, C: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Deterministic L2-regularized Logistic Regression (balanced classes) using scipy.optimize.minimize."""
    from scipy.optimize import minimize

    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-6)
    Xs = (X - mu) / sd
    n, d = Xs.shape
    # Balanced sample weights so pos & neg contribute equally regardless of condition count
    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == 0))
    sw = np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg)
    reg = 1.0 / (C * n)

    def obj_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w = params[:-1]
        b = params[-1]
        z = Xs @ w + b
        # Numerically stable log(1 + exp(-y_signed * z))
        # loss_i = log1p(exp(z)) - y*z
        loss_i = np.logaddexp(0.0, z) - y * z
        loss = float(np.dot(sw, loss_i) + 0.5 * reg * np.dot(w, w))
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
        diff = sw * (p - y)
        gw = Xs.T @ diff + reg * w
        gb = float(np.sum(diff))
        return loss, np.append(gw, gb)

    res = minimize(obj_and_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-12})
    w = res.x[:-1]
    b = float(res.x[-1])
    return mu, sd, w, b


def apply_linear_scorer(X: np.ndarray, model: Tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    mu, sd, w, b = model
    return ((X - mu) / sd) @ w + b


def stack_conds(arr: np.ndarray, conds: Sequence[str], feat_indices: Sequence[int]) -> np.ndarray:
    c_idx = [ALL_CONDITIONS.index(c) for c in conds]
    sub = arr[:, c_idx, :][:, :, feat_indices]  # [N, C, F]
    return sub.reshape(-1, len(feat_indices)).astype(np.float64)


def evaluate_codex_rules(datasets: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Evaluate R1_lap_codex255, R2_codex_hard, R2_codex_soft identically to Codex (ZERO re-tuning)."""
    out: Dict[str, Any] = {}
    i_sig = FEAT_IDX["g_sigma_L"]
    i_r = FEAT_IDX["g_r_um"]
    r_hi = math.log10(2.0)

    for ds_name, arr in datasets.items():
        ds_res: Dict[str, Any] = {}
        for ci, c in enumerate(ALL_CONDITIONS):
            sig = arr[:, ci, i_sig].astype(np.float64)
            r = arr[:, ci, i_r].astype(np.float64)
            lap_hard = sig >= 25.5
            r_hard = r > 0.0
            joint_hard = (sig >= 25.5) & (r >= r_hi)
            sr = smoothstep(r / r_hi)
            sl = smoothstep((sig / 255.0 - 0.05) / 0.05)
            q_joint = sr * sl
            ds_res[c] = {
                "n": int(len(sig)),
                "sigma_min": round(float(sig.min()), 4),
                "sigma_med": round(float(np.median(sig)), 4),
                "sigma_max": round(float(sig.max()), 4),
                "r_min": round(float(r.min()), 4),
                "r_med": round(float(np.median(r)), 4),
                "r_max": round(float(r.max()), 4),
                "r_gt0_count": int(r_hard.sum()),
                "r_gt0_rate": round(float(r_hard.mean()), 5),
                "lap255_count": int(lap_hard.sum()),
                "lap255_rate": round(float(lap_hard.mean()), 5),
                "codex_joint_hard_count": int(joint_hard.sum()),
                "codex_joint_hard_rate": round(float(joint_hard.mean()), 5),
                "disagree_lap255_vs_joint": int(np.sum(lap_hard != joint_hard)),
                "lap_only_fp_saved_by_fft": int(np.sum(lap_hard & (~joint_hard))),
                "codex_joint_soft_nonzero": int((q_joint > 0.0).sum()),
                "codex_joint_soft_full": int((q_joint >= 1.0 - 1e-12).sum()),
                "codex_joint_soft_mean": round(float(q_joint.mean()), 5),
            }
        out[ds_name] = ds_res
    return out


def evaluate_four_rung_ladder(
    train_arr: np.ndarray,
    unseen_datasets: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Calibrate all 4 rungs strictly on Train, freeze weights/thresholds, and evaluate on unseen sets."""
    rung_specs = {
        "R1_global_lap": [FEAT_IDX[k] for k in RUNG1_NAMES],
        "R2_global_lap_fft": [FEAT_IDX[k] for k in RUNG1_NAMES + RUNG2_NAMES],
        "R3_local_spatial": [FEAT_IDX[k] for k in RUNG3_NAMES],
        "R4_local_fft": [FEAT_IDX[k] for k in RUNG4_NAMES],
        "R4_local_spatial_fft": [FEAT_IDX[k] for k in RUNG3_NAMES + RUNG4_NAMES],
        "R4_all_global_local": [FEAT_IDX[k] for k in ALL_FEATURE_NAMES],
    }

    protocols = {
        "P_all_snow": {
            "train_neg": ALL_NORMAL_CONDITIONS,
            "train_pos": ALL_SNOW_CONDITIONS,
            "desc": "Calibrated on Train (all 10 normal/hard-normal vs all 9 snow conditions)",
        },
        "P_blur_specialist": {
            "train_neg": ALL_NORMAL_CONDITIONS,
            "train_pos": BLURRED_SNOW_SUBSET,
            "desc": "Calibrated on Train (all 10 normal/hard-normal vs 6 blurred/bokeh snow conditions)",
        },
        "P_zeroshot_blur": {
            "train_neg": ALL_NORMAL_CONDITIONS,
            "train_pos": SHARP_SNOW_SUBSET,
            "desc": "Zero-shot blur transfer: calibrated ONLY on sharp snow (never sees blur/bokeh)",
        },
    }

    # Combine all 3 unseen datasets for pooled unseen evaluation as well as per-dataset
    pooled_unseen = np.concatenate(list(unseen_datasets.values()), axis=0)
    eval_sets = {**unseen_datasets, "POOLED_3DS": pooled_unseen}

    results: Dict[str, Any] = {"protocols": {}, "single_feature_unseen_pooled": {}}

    # 1. Completely parameter-free single-feature AUROC & TPR@0%FPR on POOLED_3DS
    # Negative pools: (a) clean 6 (d0..d4, cast); (b) clean 6 + hard_normal 4
    neg_clean_idx = [ALL_CONDITIONS.index(c) for c in CLEAN_CONDITIONS]
    neg_all_idx = [ALL_CONDITIONS.index(c) for c in ALL_NORMAL_CONDITIONS]
    for f_i, fname in enumerate(ALL_FEATURE_NAMES):
        f_rep: Dict[str, Any] = {}
        neg_clean = pooled_unseen[:, neg_clean_idx, f_i].ravel().astype(np.float64)
        neg_all = pooled_unseen[:, neg_all_idx, f_i].ravel().astype(np.float64)
        for target_name, target_conds in (
            ("ood_marine_snow", ("ood_marine_snow",)),
            ("snow_blur0p8", ("snow_blur0p8",)),
            ("snow_blur1p5", ("snow_blur1p5",)),
            ("snow_blur2p5", ("snow_blur2p5",)),
            ("snow_bokeh_d4", ("snow_bokeh_d4",)),
            ("snow_bokeh_d2", ("snow_bokeh_d2",)),
            ("snow_bokeh_pure", ("snow_bokeh_pure",)),
            ("all_blurred_6", BLURRED_SNOW_SUBSET),
            ("all_snow_9", ALL_SNOW_CONDITIONS),
        ):
            p_idx = [ALL_CONDITIONS.index(c) for c in target_conds]
            pos = pooled_unseen[:, p_idx, f_i].ravel().astype(np.float64)
            # Determine direction strictly on Train to avoid sign peeking!
            tr_neg = train_arr[:, neg_all_idx, f_i].ravel().astype(np.float64)
            tr_pos = train_arr[:, p_idx, f_i].ravel().astype(np.float64)
            sign = 1.0 if np.median(tr_pos) >= np.median(tr_neg) else -1.0
            auc_clean = exact_auroc(sign * neg_clean, sign * pos)
            auc_all = exact_auroc(sign * neg_all, sign * pos)
            tpr0_clean, _ = tpr_at_fpr(sign * neg_clean, sign * pos, 0.0)
            tpr1_all, _ = tpr_at_fpr(sign * neg_all, sign * pos, 0.01)
            f_rep[target_name] = {
                "sign": int(sign),
                "auroc_vs_clean6": round(auc_clean, 4),
                "auroc_vs_allnorm10": round(auc_all, 4),
                "tpr_at_0fpr_clean6": round(tpr0_clean, 4),
                "tpr_at_1fpr_allnorm10": round(tpr1_all, 4),
            }
        results["single_feature_unseen_pooled"][fname] = f_rep

    # 2. Train-calibrated 4-rung scorers
    trained_models: Dict[str, Dict[str, Any]] = {}
    for pname, pcfg in protocols.items():
        p_out: Dict[str, Any] = {"desc": pcfg["desc"], "rungs": {}, "deltas": {}}
        trained_models[pname] = {}
        for rname, f_idxs in rung_specs.items():
            X_neg_tr = stack_conds(train_arr, pcfg["train_neg"], f_idxs)
            X_pos_tr = stack_conds(train_arr, pcfg["train_pos"], f_idxs)
            X_tr = np.vstack([X_neg_tr, X_pos_tr])
            y_tr = np.concatenate([np.zeros(len(X_neg_tr)), np.ones(len(X_pos_tr))])

            model = fit_l2_logreg(X_tr, y_tr, C=0.5)
            # Freeze thresholds strictly on Train
            s_neg_tr_clean = apply_linear_scorer(stack_conds(train_arr, CLEAN_CONDITIONS, f_idxs), model)
            s_neg_tr_all = apply_linear_scorer(X_neg_tr, model)
            thr_zero_clean = float(np.max(s_neg_tr_clean)) + 1e-6
            thr_zero_all = float(np.max(s_neg_tr_all)) + 1e-6
            thr_1pct_all = float(np.quantile(s_neg_tr_all, 0.99, method="higher"))

            trained_models[pname][rname] = {
                "f_idxs": f_idxs,
                "model": model,
                "thr_zero_clean": thr_zero_clean,
                "thr_zero_all": thr_zero_all,
                "thr_1pct_all": thr_1pct_all,
            }

            r_res: Dict[str, Any] = {
                "n_features": len(f_idxs),
                "train_thresholds": {
                    "thr_zero_clean": round(thr_zero_clean, 5),
                    "thr_zero_all": round(thr_zero_all, 5),
                    "thr_1pct_all": round(thr_1pct_all, 5),
                },
                "datasets": {},
            }

            for ds_name, arr in eval_sets.items():
                # Score every condition
                cond_scores: Dict[str, np.ndarray] = {}
                for ci, c in enumerate(ALL_CONDITIONS):
                    X_c = arr[:, ci, :][:, f_idxs].astype(np.float64)
                    cond_scores[c] = apply_linear_scorer(X_c, model)

                neg_clean = np.concatenate([cond_scores[c] for c in CLEAN_CONDITIONS])
                neg_hard = np.concatenate([cond_scores[c] for c in HARD_NORMAL_CONDITIONS])
                neg_all = np.concatenate([neg_clean, neg_hard])
                pos_all = np.concatenate([cond_scores[c] for c in ALL_SNOW_CONDITIONS])
                pos_blur = np.concatenate([cond_scores[c] for c in BLURRED_SNOW_SUBSET])
                pos_sharp = np.concatenate([cond_scores[c] for c in SHARP_SNOW_SUBSET])

                # Per-condition trigger rates under Train-frozen thresholds + AUROC vs clean6 / allnorm10
                per_cond: Dict[str, Any] = {}
                for c in ALL_CONDITIONS:
                    sc = cond_scores[c]
                    entry = {
                        "rate_thr_zero_clean": round(float(np.mean(sc > thr_zero_clean)), 5),
                        "rate_thr_zero_all": round(float(np.mean(sc > thr_zero_all)), 5),
                        "rate_thr_1pct_all": round(float(np.mean(sc > thr_1pct_all)), 5),
                    }
                    if c in ALL_SNOW_CONDITIONS:
                        entry["auroc_vs_clean6"] = round(exact_auroc(neg_clean, sc), 4)
                        entry["auroc_vs_allnorm10"] = round(exact_auroc(neg_all, sc), 4)
                        entry["tpr_at_0fpr_clean6"] = round(tpr_at_fpr(neg_clean, sc, 0.0)[0], 4)
                        entry["tpr_at_0fpr_allnorm10"] = round(tpr_at_fpr(neg_all, sc, 0.0)[0], 4)
                        entry["tpr_at_1fpr_allnorm10"] = round(tpr_at_fpr(neg_all, sc, 0.01)[0], 4)
                    per_cond[c] = entry

                summary = {
                    "clean6_fpr_thr_zero_clean": round(float(np.mean(neg_clean > thr_zero_clean)), 5),
                    "clean6_fpr_thr_zero_all": round(float(np.mean(neg_clean > thr_zero_all)), 5),
                    "hard4_fpr_thr_zero_all": round(float(np.mean(neg_hard > thr_zero_all)), 5),
                    "allnorm10_fpr_thr_1pct_all": round(float(np.mean(neg_all > thr_1pct_all)), 5),
                    "all_snow_auroc_vs_clean6": round(exact_auroc(neg_clean, pos_all), 4),
                    "all_snow_auroc_vs_allnorm10": round(exact_auroc(neg_all, pos_all), 4),
                    "all_snow_tpr_at_0fpr_clean6": round(tpr_at_fpr(neg_clean, pos_all, 0.0)[0], 4),
                    "all_snow_tpr_at_1fpr_allnorm10": round(tpr_at_fpr(neg_all, pos_all, 0.01)[0], 4),
                    "blur6_auroc_vs_clean6": round(exact_auroc(neg_clean, pos_blur), 4),
                    "blur6_auroc_vs_allnorm10": round(exact_auroc(neg_all, pos_blur), 4),
                    "blur6_tpr_at_0fpr_clean6": round(tpr_at_fpr(neg_clean, pos_blur, 0.0)[0], 4),
                    "blur6_tpr_at_0fpr_allnorm10": round(tpr_at_fpr(neg_all, pos_blur, 0.0)[0], 4),
                    "blur6_tpr_at_1fpr_allnorm10": round(tpr_at_fpr(neg_all, pos_blur, 0.01)[0], 4),
                    "blur6_tpr_thr_zero_all": round(float(np.mean(pos_blur > thr_zero_all)), 4),
                    "blur6_tpr_thr_1pct_all": round(float(np.mean(pos_blur > thr_1pct_all)), 4),
                    "sharp3_tpr_at_0fpr_clean6": round(tpr_at_fpr(neg_clean, pos_sharp, 0.0)[0], 4),
                }
                r_res["datasets"][ds_name] = {"summary": summary, "per_condition": per_cond}
            p_out["rungs"][rname] = r_res

        # Compute explicit paired FFT net gains on POOLED_3DS & RGBS2K
        for ds_name in ("UXO_Val1531", "RGBS50_Val3945", "RGBS2K_Train1576", "POOLED_3DS"):
            def sget(rname: str, key: str) -> float:
                return float(p_out["rungs"][rname]["datasets"][ds_name]["summary"][key])

            def cget(rname: str, cond: str, key: str) -> float:
                return float(p_out["rungs"][rname]["datasets"][ds_name]["per_condition"][cond][key])

            p_out["deltas"][ds_name] = {
                "R2_minus_R1_blur6_tpr_0fpr_clean6_pp": round(100.0 * (sget("R2_global_lap_fft", "blur6_tpr_at_0fpr_clean6") - sget("R1_global_lap", "blur6_tpr_at_0fpr_clean6")), 2),
                "R2_minus_R1_blur6_tpr_1fpr_allnorm_pp": round(100.0 * (sget("R2_global_lap_fft", "blur6_tpr_at_1fpr_allnorm10") - sget("R1_global_lap", "blur6_tpr_at_1fpr_allnorm10")), 2),
                "R3_minus_R1_blur6_tpr_0fpr_clean6_pp": round(100.0 * (sget("R3_local_spatial", "blur6_tpr_at_0fpr_clean6") - sget("R1_global_lap", "blur6_tpr_at_0fpr_clean6")), 2),
                "R3_minus_R1_blur6_tpr_1fpr_allnorm_pp": round(100.0 * (sget("R3_local_spatial", "blur6_tpr_at_1fpr_allnorm10") - sget("R1_global_lap", "blur6_tpr_at_1fpr_allnorm10")), 2),
                "R4fft_minus_R3sp_blur6_tpr_0fpr_clean6_pp": round(100.0 * (sget("R4_local_fft", "blur6_tpr_at_0fpr_clean6") - sget("R3_local_spatial", "blur6_tpr_at_0fpr_clean6")), 2),
                "R4fft_minus_R3sp_blur6_tpr_1fpr_allnorm_pp": round(100.0 * (sget("R4_local_fft", "blur6_tpr_at_1fpr_allnorm10") - sget("R3_local_spatial", "blur6_tpr_at_1fpr_allnorm10")), 2),
                "R4comb_minus_R3sp_blur6_tpr_0fpr_clean6_pp": round(100.0 * (sget("R4_local_spatial_fft", "blur6_tpr_at_0fpr_clean6") - sget("R3_local_spatial", "blur6_tpr_at_0fpr_clean6")), 2),
                "R4comb_minus_R3sp_blur6_tpr_1fpr_allnorm_pp": round(100.0 * (sget("R4_local_spatial_fft", "blur6_tpr_at_1fpr_allnorm10") - sget("R3_local_spatial", "blur6_tpr_at_1fpr_allnorm10")), 2),
                "R4comb_minus_R3sp_snow_blur1p5_tpr_0fpr_clean6_pp": round(100.0 * (cget("R4_local_spatial_fft", "snow_blur1p5", "tpr_at_0fpr_clean6") - cget("R3_local_spatial", "snow_blur1p5", "tpr_at_0fpr_clean6")), 2),
                "R4comb_minus_R3sp_snow_blur1p5_tpr_1fpr_allnorm_pp": round(100.0 * (cget("R4_local_spatial_fft", "snow_blur1p5", "tpr_at_1fpr_allnorm10") - cget("R3_local_spatial", "snow_blur1p5", "tpr_at_1fpr_allnorm10")), 2),
            }
        results["protocols"][pname] = p_out
    return results, trained_models


# ---------------------------------------------------------------------------
# Frozen DA-BLOG Gate Leakage Audit on Local RTX 5060 Ti (Zero Retraining)
# ---------------------------------------------------------------------------

def _prep_cam_batch_worker(args: Tuple[np.ndarray, str, str]) -> Tuple[np.ndarray, np.ndarray]:
    d0_bgr, sid, cname = args
    deg = _generate_single_condition(d0_bgr, sid, cname)
    iqm = compute_physical_iqm_vec(deg)
    return deg, iqm


def run_frozen_dablog_leakage_audit(
    uxo_val_rows: List[Tuple[str, str]],
    uxo_val_arr: np.ndarray,
    rgb_val_rows: List[Tuple[str, int]],
    rgb_val_arr: np.ndarray,
    trained_models: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Measure real frozen DA-BLOG g_vis, g_conf, g_eff, and Online TTA trigger (g_eff >= 0.35)
    across normal, hard-normal, and blurred/bokeh marine snow conditions on UXO and RGBS50.
    Also caches compact camera summaries (stats, evid, conf, iqm, img_max) for fast Stage 2 COCOeval.
    """
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from da_cmold_phase25 import ConfidenceCoupledDQE, summarize_camera_head
    from da_cmold_phase27 import DACMOLDLiteModel
    from run_rgbs50_wave3_lite import (
        LitterDetector,
        check_freeze,
        dqe_forward_from_stats,
        pad_canvas_tensor,
        pool_neck_stats,
    )
    RGBS50_CLASSES = check_freeze()
    cam_cache_dir = OUT_DIR / "gpu_cam_cache"
    cam_cache_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Conditions to audit with real DA-BLOG forward
    audit_conds = (
        "d0",
        "cast",
        "d2",
        "d4",
        "hard_sharpen",
        "hard_clahe_sharp",
        "hard_jpeg85",
        "hard_mild_iso",
        "ood_marine_snow",
        "d4_gauss_only",
        "d4_dots_only",
        "snow_blur0p8",
        "snow_blur1p5",
        "snow_blur2p5",
        "snow_bokeh_d4",
        "snow_bokeh_d2",
        "snow_bokeh_pure",
    )

    # Helper to compute binary masks for Rung 1..4 on a dataset array for each condition
    def compute_gate_masks(ds_arr: np.ndarray, ci: int) -> Dict[str, np.ndarray]:
        sig = ds_arr[:, ci, FEAT_IDX["g_sigma_L"]].astype(np.float64)
        r = ds_arr[:, ci, FEAT_IDX["g_r_um"]].astype(np.float64)
        masks = {
            "none": np.ones(len(sig), dtype=np.float64),
            "R1_lap255": (sig < 25.5).astype(np.float64),
            "R2_codex_hard": (~((sig >= 25.5) & (r >= math.log10(2.0)))).astype(np.float64),
        }
        for pname in ("P_all_snow", "P_blur_specialist"):
            for rname in ("R3_local_spatial", "R4_local_fft", "R4_local_spatial_fft"):
                m = trained_models[pname][rname]
                sc = apply_linear_scorer(ds_arr[:, ci, :][:, m["f_idxs"]].astype(np.float64), m["model"])
                masks[f"{pname}:{rname}:T_zero_all"] = (sc <= m["thr_zero_all"]).astype(np.float64)
                masks[f"{pname}:{rname}:T_1pct_all"] = (sc <= m["thr_1pct_all"]).astype(np.float64)
        return masks

    def summarize_gate_vec(g: np.ndarray, g_vis: np.ndarray, g_conf: np.ndarray, masks: Dict[str, np.ndarray]) -> Dict[str, Any]:
        out = {
            "raw_g_vis_mean": round(float(g_vis.mean()), 5),
            "raw_g_vis_max": round(float(g_vis.max()), 5),
            "raw_g_conf_mean": round(float(g_conf.mean()), 5),
            "raw_g_eff_mean": round(float(g.mean()), 5),
            "raw_g_eff_max": round(float(g.max()), 5),
            "raw_pos_count": int((g > 0.0).sum()),
            "raw_tta_ge035_count": int((g >= 0.35).sum()),
            "after_gate": {},
        }
        for mname, mvec in masks.items():
            if mname == "none":
                continue
            gn = g * mvec
            out["after_gate"][mname] = {
                "mean": round(float(gn.mean()), 5),
                "max": round(float(gn.max()), 5),
                "pos_count": int((gn > 0.0).sum()),
                "tta_ge035_count": int((gn >= 0.35).sum()),
                "changed_pos_frames": int(((g > 0.0) & (gn != g)).sum()),
            }
        return out

    leak_report: Dict[str, Any] = {"device": str(device), "UXO": {}, "RGBS50": {}}

    # -------------------- 1. UXO Val1531 (shared camera, 6 frozen DQE heads) --------------------
    t0 = time.time()
    print("\n[Stage 1 GPU] Auditing frozen UXO DA-BLOG gate leakage (Val1531)...", flush=True)
    uxo_base_ckpt = RUN_ROOT / "wave2-sonaraug-lite/b0-sonaraug-seed0/raw_epoch_20.pth"
    uxo_model_cam = DACMOLDLiteModel(num_classes=3, beta_min=0.20, beta_max=10.0, beta_init=0.85)
    sd0 = torch.load(str(uxo_base_ckpt), map_location="cpu", weights_only=False)
    uxo_model_cam.load_state_dict(sd0.get("state_dict", sd0), strict=True)
    uxo_camera = uxo_model_cam.camera.to(device).eval()

    uxo_dqes: Dict[str, ConfidenceCoupledDQE] = {}
    uxo_ckpt_list = [
        ("sonaraug_s0", RUN_ROOT / "wave2-sonaraug-lite/b0-sonaraug-seed0/raw_epoch_20.pth"),
        ("sonaraug_s1", RUN_ROOT / "wave2-sonaraug-lite/b0-sonaraug-seed1/raw_epoch_20.pth"),
        ("sonaraug_s2", RUN_ROOT / "wave2-sonaraug-lite/b0-sonaraug-seed2/raw_epoch_20.pth"),
        ("b0_s0", RUN_ROOT / "8seed-b8/b0-sonar-seed0/raw_epoch_20.pth"),
        ("b0_s1", RUN_ROOT / "8seed-b8/b0-sonar-seed1/raw_epoch_20.pth"),
        ("b0_s2", RUN_ROOT / "8seed-b8/b0-sonar-seed2/raw_epoch_20.pth"),
    ]
    for tag, p in uxo_ckpt_list:
        sd = torch.load(str(p), map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        dqe_sd = {k[len("dqe."):]: v for k, v in sd.items() if k.startswith("dqe.")}
        dqe = ConfidenceCoupledDQE(neck_channels=128, num_levels=3, conf_low=0.05, conf_high=0.25)
        dqe.load_state_dict(dqe_sd, strict=True)
        uxo_dqes[tag] = dqe.to(device).eval()

    # Preload UXO Val1531 d0 images into RAM (~1 GB) for fast batched GPU forward
    uxo_d0_imgs = [cv2.imread(p, cv2.IMREAD_COLOR) for _, p in uxo_val_rows]
    uxo_sids = [sid for sid, _ in uxo_val_rows]

    with torch.no_grad(), ThreadPoolExecutor(max_workers=12) as ex:
        for cname in audit_conds:
            tc = time.time()
            n = len(uxo_sids)
            cfile = cam_cache_dir / f"uxo_{cname}.pt"
            if cfile.is_file():
                cached = torch.load(str(cfile), map_location="cpu", weights_only=True)
                stats_all = cached["stats"]
                evid_all = cached["evid"]
                iqm_all = cached["iqm"]
                conf_all = cached["conf"]
                max_all = cached["img_max"]
            else:
                stats_all = torch.empty((n, 768), dtype=torch.float32)
                evid_all = torch.empty((n, 3), dtype=torch.float32)
                iqm_all = torch.empty((n, 6), dtype=torch.float32)
                conf_all = torch.empty((n, 4), dtype=torch.float32)
                max_all = torch.empty((n,), dtype=torch.float32)

                bs = 32
                for st in range(0, n, bs):
                    ed = min(st + bs, n)
                    items = [(uxo_d0_imgs[j], uxo_sids[j], cname) for j in range(st, ed)]
                    prepped = list(ex.map(_prep_cam_batch_worker, items))
                    imgs_t = [pad_canvas_tensor(deg, 640, flip=False) for deg, _ in prepped]
                    iqms_t = [torch.from_numpy(iqm) for _, iqm in prepped]
                    hw_list = [(360, 640)] * (ed - st)
                    cx = torch.stack(imgs_t).to(device)
                    cmax = cx.amax(dim=(1, 2, 3))
                    cfeats = uxo_camera.neck(uxo_camera.backbone(cx))
                    ccls, _, cobj = uxo_camera.bbox_head(cfeats)
                    cevid, cconf = summarize_camera_head(ccls, cobj, hw_list)
                    cstats = pool_neck_stats(cfeats)
                    stats_all[st:ed] = cstats.cpu()
                    evid_all[st:ed] = cevid.cpu()
                    iqm_all[st:ed] = torch.stack(iqms_t)
                    conf_all[st:ed] = cconf.cpu()
                    max_all[st:ed] = cmax.cpu()
                torch.save(
                    {"stats": stats_all, "evid": evid_all, "iqm": iqm_all, "conf": conf_all, "img_max": max_all},
                    str(cfile),
                )

            ci = ALL_CONDITIONS.index(cname)
            masks = compute_gate_masks(uxo_val_arr, ci)
            cond_entry: Dict[str, Any] = {"per_model": {}}
            g_conf_np = ((conf_all[:, 0].numpy() - 0.05) / 0.20).clip(0.0, 1.0)
            for tag, dqe in uxo_dqes.items():
                ge, gv = dqe_forward_from_stats(
                    dqe,
                    stats_all.to(device),
                    iqm_all.to(device),
                    conf_all.to(device),
                    cam_img_max=max_all.to(device),
                )
                cond_entry["per_model"][tag] = summarize_gate_vec(
                    ge.cpu().numpy().astype(np.float64),
                    gv.cpu().numpy().astype(np.float64),
                    g_conf_np.astype(np.float64),
                    masks,
                )
            # Aggregate 3-seed means for sonaraug and b0
            for grp, keys in (("sonaraug_3seed_mean", ("sonaraug_s0", "sonaraug_s1", "sonaraug_s2")),
                              ("b0_3seed_mean", ("b0_s0", "b0_s1", "b0_s2"))):
                cond_entry[grp] = {
                    "raw_g_vis_mean": round(float(np.mean([cond_entry["per_model"][k]["raw_g_vis_mean"] for k in keys])), 5),
                    "raw_g_conf_mean": round(float(np.mean([cond_entry["per_model"][k]["raw_g_conf_mean"] for k in keys])), 5),
                    "raw_g_eff_mean": round(float(np.mean([cond_entry["per_model"][k]["raw_g_eff_mean"] for k in keys])), 5),
                    "raw_g_eff_max": round(float(np.max([cond_entry["per_model"][k]["raw_g_eff_max"] for k in keys])), 5),
                    "raw_pos_count_mean": round(float(np.mean([cond_entry["per_model"][k]["raw_pos_count"] for k in keys])), 1),
                    "raw_tta_ge035_mean": round(float(np.mean([cond_entry["per_model"][k]["raw_tta_ge035_count"] for k in keys])), 1),
                }
            leak_report["UXO"][cname] = cond_entry
            sa = cond_entry["sonaraug_3seed_mean"]
            print(
                f"  [UXO {cname:16s}] g_vis={sa['raw_g_vis_mean']:.4f} g_conf={sa['raw_g_conf_mean']:.4f} "
                f"g_eff={sa['raw_g_eff_mean']:.4f} (max={sa['raw_g_eff_max']:.4f}, >=0.35: {sa['raw_tta_ge035_mean']:.1f}) "
                f"({time.time() - tc:.1f}s)",
                flush=True,
            )

    del uxo_camera, uxo_model_cam, uxo_d0_imgs
    torch.cuda.empty_cache()

    # -------------------- 2. RGBS50 Val6518 dual 3,945 (shared bcam-deg-rgbs50, 3 frozen DQE heads) --------------------
    print("\n[Stage 1 GPU] Auditing frozen RGBS50 DA-BLOG gate leakage (Val6518 dual 3,945)...", flush=True)
    rgb_cam_ckpt = RUN_ROOT / "rgbs50-lite/bcam-deg-rgbs50/raw_epoch_10.pt"
    rgb_camera = LitterDetector(RGBS50_CLASSES, "m").to(device)
    rc_sd = torch.load(str(rgb_cam_ckpt), map_location="cpu", weights_only=False)
    rgb_camera.load_state_dict(rc_sd.get("model", rc_sd.get("state_dict", rc_sd)), strict=True)
    rgb_camera.eval()

    rgb_dqes: Dict[str, ConfidenceCoupledDQE] = {}
    for seed in (11, 23, 37):
        p = RUN_ROOT / f"rgbs50-lite/a0-lite-s{seed}/raw_epoch_12.pt"
        dqe = ConfidenceCoupledDQE(neck_channels=192, num_levels=3, conf_low=0.05, conf_high=0.25)
        dqe.load_state_dict(torch.load(str(p), map_location="cpu", weights_only=True)["dqe"], strict=True)
        rgb_dqes[f"s{seed}"] = dqe.to(device).eval()

    # Reuse verified val_cam_summary_10lv.pt for cached levels (d0, cast, d2, d4, ood_marine_snow)
    cc_path = RGBS50_CACHE / "val_cam_summary_10lv.pt"
    cc = torch.load(str(cc_path), map_location="cpu", weights_only=True)
    mmap_val = np.load(RGBS50_CACHE / "val_cam_640.npy", mmap_mode="r")
    dual_idx = [idx for _, idx in rgb_val_rows]
    rgb_sids = [sid for sid, _ in rgb_val_rows]

    with torch.no_grad(), ThreadPoolExecutor(max_workers=12) as ex:
        for cname in audit_conds:
            tc = time.time()
            n = len(rgb_sids)
            cfile = cam_cache_dir / f"rgbs50_{cname}.pt"
            if cname in cc["levels"]:
                lv_c = cc["levels"][cname]
                stats_all = lv_c["stats"][dual_idx]
                evid_all = lv_c["evid"][dual_idx]
                iqm_all = lv_c["iqm"][dual_idx]
                conf_all = lv_c["conf"][dual_idx]
                max_all = lv_c["img_max"][dual_idx]
            elif cfile.is_file():
                cached = torch.load(str(cfile), map_location="cpu", weights_only=True)
                stats_all = cached["stats"]
                evid_all = cached["evid"]
                iqm_all = cached["iqm"]
                conf_all = cached["conf"]
                max_all = cached["img_max"]
            else:
                stats_all = torch.empty((n, 1152), dtype=torch.float32)
                evid_all = torch.empty((n, len(RGBS50_CLASSES)), dtype=torch.float32)
                iqm_all = torch.empty((n, 6), dtype=torch.float32)
                conf_all = torch.empty((n, 4), dtype=torch.float32)
                max_all = torch.empty((n,), dtype=torch.float32)
                bs = 32
                for st in range(0, n, bs):
                    ed = min(st + bs, n)
                    items = [(np.asarray(mmap_val[dual_idx[j]]), rgb_sids[j], cname) for j in range(st, ed)]
                    prepped = list(ex.map(_prep_cam_batch_worker, items))
                    imgs_t = [pad_canvas_tensor(deg, 640, flip=False) for deg, _ in prepped]
                    iqms_t = [torch.from_numpy(iqm) for _, iqm in prepped]
                    hw_list = [(360, 640)] * (ed - st)
                    cx = torch.stack(imgs_t).to(device)
                    cmax = cx.amax(dim=(1, 2, 3))
                    cfeats = rgb_camera.neck(rgb_camera.backbone(cx))
                    ccls, _, cobj = rgb_camera.head(cfeats)
                    cevid, cconf = summarize_camera_head(ccls, cobj, hw_list)
                    cstats = pool_neck_stats(cfeats)
                    stats_all[st:ed] = cstats.cpu()
                    evid_all[st:ed] = cevid.cpu()
                    iqm_all[st:ed] = torch.stack(iqms_t)
                    conf_all[st:ed] = cconf.cpu()
                    max_all[st:ed] = cmax.cpu()
                torch.save(
                    {"stats": stats_all, "evid": evid_all, "iqm": iqm_all, "conf": conf_all, "img_max": max_all},
                    str(cfile),
                )

            ci = ALL_CONDITIONS.index(cname)
            masks = compute_gate_masks(rgb_val_arr, ci)
            cond_entry: Dict[str, Any] = {"per_model": {}}
            g_conf_np = ((conf_all[:, 0].numpy() - 0.05) / 0.20).clip(0.0, 1.0)
            for tag, dqe in rgb_dqes.items():
                ge, gv = dqe_forward_from_stats(
                    dqe,
                    stats_all.to(device),
                    iqm_all.to(device),
                    conf_all.to(device),
                    cam_img_max=max_all.to(device),
                )
                cond_entry["per_model"][tag] = summarize_gate_vec(
                    ge.cpu().numpy().astype(np.float64),
                    gv.cpu().numpy().astype(np.float64),
                    g_conf_np.astype(np.float64),
                    masks,
                )
            keys = ("s11", "s23", "s37")
            cond_entry["3seed_mean"] = {
                "raw_g_vis_mean": round(float(np.mean([cond_entry["per_model"][k]["raw_g_vis_mean"] for k in keys])), 5),
                "raw_g_conf_mean": round(float(np.mean([cond_entry["per_model"][k]["raw_g_conf_mean"] for k in keys])), 5),
                "raw_g_eff_mean": round(float(np.mean([cond_entry["per_model"][k]["raw_g_eff_mean"] for k in keys])), 5),
                "raw_g_eff_max": round(float(np.max([cond_entry["per_model"][k]["raw_g_eff_max"] for k in keys])), 5),
                "raw_pos_count_mean": round(float(np.mean([cond_entry["per_model"][k]["raw_pos_count"] for k in keys])), 1),
                "raw_tta_ge035_mean": round(float(np.mean([cond_entry["per_model"][k]["raw_tta_ge035_count"] for k in keys])), 1),
            }
            leak_report["RGBS50"][cname] = cond_entry
            sm = cond_entry["3seed_mean"]
            print(
                f"  [RGBS50 {cname:16s}] g_vis={sm['raw_g_vis_mean']:.4f} g_conf={sm['raw_g_conf_mean']:.4f} "
                f"g_eff={sm['raw_g_eff_mean']:.4f} (max={sm['raw_g_eff_max']:.4f}, >=0.35: {sm['raw_tta_ge035_mean']:.1f}) "
                f"({time.time() - tc:.1f}s)",
                flush=True,
            )

    print(f"[Stage 1 GPU] Completed frozen DA-BLOG leakage audit in {time.time() - t0:.1f}s", flush=True)
    return leak_report


def _generate_single_condition(d0_bgr: np.ndarray, sid: str, cname: str) -> np.ndarray:
    """Fast single-condition generator matching generate_all_conditions() bit-for-bit."""
    if cname == "d0":
        return d0_bgr
    if cname in ("cast", "d1", "d2", "d3", "d4", "ood_marine_snow"):
        return degrade_any_bgr(d0_bgr, sid, cname, seed=0)
    if cname in ("d4_gauss_only", "d4_dots_only", "snow_blur1p5", "snow_blur0p8", "snow_blur2p5"):
        d4 = degrade_any_bgr(d0_bgr, sid, "d4", seed=0)
        sn = degrade_any_bgr(d0_bgr, sid, "ood_marine_snow", seed=0)
        g, d, b15 = _codex_controls(d4, sid, sn)
        if cname == "d4_gauss_only":
            return g
        if cname == "d4_dots_only":
            return d
        if cname == "snow_blur1p5":
            return b15
        if cname == "snow_blur0p8":
            return cv2.GaussianBlur(sn, (0, 0), sigmaX=0.8)
        return cv2.GaussianBlur(sn, (0, 0), sigmaX=2.5)
    if cname in HARD_NORMAL_CONDITIONS:
        return _make_hard_normals(d0_bgr, sid)[cname]
    buckets_std = ((1.8, 2.6, 1.3), (2.6, 3.6, 1.9), (3.6, 4.6, 2.5))
    buckets_pure = ((2.0, 3.0, 1.6), (3.0, 4.0, 2.2), (4.0, 5.2, 2.8))
    if cname == "snow_bokeh_d4":
        return _add_bokeh_marine_snow(degrade_any_bgr(d0_bgr, sid, "d4", seed=0), sid, 401, 220, buckets_std, 12.0)
    if cname == "snow_bokeh_d2":
        return _add_bokeh_marine_snow(degrade_any_bgr(d0_bgr, sid, "d2", seed=0), sid, 402, 260, buckets_std, 12.0)
    if cname == "snow_bokeh_pure":
        return _add_bokeh_marine_snow(degrade_any_bgr(d0_bgr, sid, "d4", seed=0), sid, 403, 260, buckets_pure, 0.0)
    raise ValueError(f"Unknown condition {cname!r}")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest-only", action="store_true")
    parser.add_argument("--skip-gpu-leakage", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    uxo_tr_rows = load_uxo_split("train")
    uxo_val_rows = load_uxo_split("val")
    rgb_tr_rows = load_rgbs50_train_stratified(2000)
    rgb_val_rows, _ = load_rgbs50_val_dual()
    rgbs2k_tr_rows = load_rgbs2k_train()

    print(
        f"[Loaded strictly non-Test datasets] UXO_Train={len(uxo_tr_rows)}, RGBS50_TrainSub={len(rgb_tr_rows)}, "
        f"UXO_Val={len(uxo_val_rows)}, RGBS50_ValDual={len(rgb_val_rows)}, RGBS2K_Train={len(rgbs2k_tr_rows)}",
        flush=True,
    )

    # Generate visual verification montage & latency benchmark
    save_sample_montage(uxo_val_rows[100], rgb_val_rows[500], rgbs2k_tr_rows[100], OUT_DIR / "sample_conditions_montage.png")
    sample_bgr = cv2.imread(uxo_val_rows[0][1], cv2.IMREAD_COLOR)
    latencies = benchmark_rung_latencies(sample_bgr, n_runs=80)
    print("[Latency ms/frame]", json.dumps(latencies), flush=True)

    # Single-condition equivalence selftest
    imgs_all = generate_all_conditions(sample_bgr, uxo_val_rows[0][0])
    for cname in ALL_CONDITIONS:
        single = _generate_single_condition(sample_bgr, uxo_val_rows[0][0], cname)
        assert np.array_equal(imgs_all[cname], single), f"Single vs batch condition mismatch: {cname}"
    print("[Selftest] Single-condition bit-for-bit match PASSED across all 19 conditions.", flush=True)

    if args.selftest_only:
        # Also verify Codex match on first 5 UXO and first 5 RGBS50 frames
        ext = FourRungExtractor()
        with zipfile.ZipFile(CODEX_JOINT_ZIP, "r") as zf:
            u_ref = dict(np.load(io.BytesIO(zf.read("UXO.npz"))))
            u_names = u_ref["names"].tolist()
            for i in range(5):
                sid, path = uxo_val_rows[i]
                assert u_ref["ids"][i] == sid
                im = cv2.imread(path, cv2.IMREAD_COLOR)
                for lv in ("d0", "ood_marine_snow", "snow_blur1p5"):
                    deg = _generate_single_condition(im, sid, lv)
                    vec = ext.extract_all(deg)
                    j = u_names.index(lv)
                    ref_r = float(u_ref["r"][i, j])
                    ref_sig = math.sqrt(math.expm1(8.0 * float(u_ref["u0"][i, j])) / 20.0)
                    assert abs(vec[FEAT_IDX["g_r_um"]] - ref_r) < 1e-6
                    assert abs(vec[FEAT_IDX["g_sigma_L"]] - ref_sig) < 1e-5
        print("[Selftest] Codex 5-frame bit-for-bit check PASSED. Montage saved.", flush=True)
        return

    cache_dir = OUT_DIR / "feature_cache"
    uxo_tr_arr = extract_dataset_features("UXO_Train1445", uxo_tr_rows, "file", None, cache_dir / "uxo_train1445.npz", args.workers)
    rgb_tr_arr = extract_dataset_features(
        "RGBS50_Train2000", rgb_tr_rows, "mmap", str(RGBS50_CACHE / "train_cam_640.npy"), cache_dir / "rgbs50_train2000.npz", args.workers
    )
    uxo_val_arr = extract_dataset_features("UXO_Val1531", uxo_val_rows, "file", None, cache_dir / "uxo_val1531.npz", args.workers)
    rgb_val_arr = extract_dataset_features(
        "RGBS50_Val3945", rgb_val_rows, "mmap", str(RGBS50_CACHE / "val_cam_640.npy"), cache_dir / "rgbs50_val3945.npz", args.workers
    )
    rgbs2k_tr_arr = extract_dataset_features(
        "RGBS2K_Train1576", rgbs2k_tr_rows, "zip", str(RGBS2K_DIR / "RGBS2K.zip"), cache_dir / "rgbs2k_train1576.npz", args.workers
    )

    codex_verify = verify_against_codex(
        uxo_val_arr, [r[0] for r in uxo_val_rows], rgb_val_arr, [r[0] for r in rgb_val_rows]
    )
    print("[Verified bit-for-bit vs Codex]", json.dumps(codex_verify), flush=True)

    train_arr = np.concatenate([uxo_tr_arr, rgb_tr_arr], axis=0)
    unseen_datasets = {
        "UXO_Val1531": uxo_val_arr,
        "RGBS50_Val3945": rgb_val_arr,
        "RGBS2K_Train1576": rgbs2k_tr_arr,
    }

    codex_rule_eval = evaluate_codex_rules(unseen_datasets)
    ladder_eval, trained_models = evaluate_four_rung_ladder(train_arr, unseen_datasets)

    # Save trained calibration weights so Stage 2 (COCOeval) can reuse identical frozen rules
    saved_models: Dict[str, Any] = {}
    for pname, rdict in trained_models.items():
        saved_models[pname] = {}
        for rname, m in rdict.items():
            mu, sd, w, b = m["model"]
            saved_models[pname][rname] = {
                "f_idxs": m["f_idxs"],
                "feature_names": [ALL_FEATURE_NAMES[i] for i in m["f_idxs"]],
                "mu": mu.tolist(),
                "sd": sd.tolist(),
                "w": w.tolist(),
                "b": b,
                "thr_zero_clean": m["thr_zero_clean"],
                "thr_zero_all": m["thr_zero_all"],
                "thr_1pct_all": m["thr_1pct_all"],
            }
    (OUT_DIR / "calibrated_models_train_only.json").write_text(
        json.dumps(saved_models, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    stage1_summary = {
        "test_content_read": False,
        "elapsed_sec": round(time.time() - t_start, 2),
        "dataset_counts": {
            "train_calibration": {"UXO_Train1445": len(uxo_tr_rows), "RGBS50_Train2000": len(rgb_tr_rows), "total": int(len(train_arr))},
            "unseen_eval": {k: int(len(v)) for k, v in unseen_datasets.items()},
        },
        "conditions": {
            "clean6": list(CLEAN_CONDITIONS),
            "hard_normal4": list(HARD_NORMAL_CONDITIONS),
            "sharp_snow3": list(SHARP_SNOW_SUBSET),
            "blurred_snow6": list(BLURRED_SNOW_SUBSET),
        },
        "feature_groups": {
            "R1_global_lap": list(RUNG1_NAMES),
            "R2_global_fft": list(RUNG2_NAMES),
            "R3_local_spatial": list(RUNG3_NAMES),
            "R4_local_fft": list(RUNG4_NAMES),
        },
        "latency_ms_per_frame": latencies,
        "codex_replay_verification": codex_verify,
        "codex_frozen_rules_unseen": codex_rule_eval,
        "four_rung_ladder": ladder_eval,
    }
    (OUT_DIR / "stage1_summary.json").write_text(
        json.dumps(stage1_summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"\n[Saved] {OUT_DIR / 'stage1_summary.json'}", flush=True)

    if not args.skip_gpu_leakage:
        leak_report = run_frozen_dablog_leakage_audit(
            uxo_val_rows, uxo_val_arr, rgb_val_rows, rgb_val_arr, trained_models
        )
        leak_report["test_content_read"] = False
        (OUT_DIR / "stage1_dqe_leakage.json").write_text(
            json.dumps(leak_report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(f"[Saved] {OUT_DIR / 'stage1_dqe_leakage.json'}", flush=True)

    print(f"\n[DONE Stage 1] Total wall time: {time.time() - t_start:.1f}s (test_content_read=False)", flush=True)


if __name__ == "__main__":
    main()
