"""Zero-training frequency-domain degradation diagnosis on Val1531 (1,531 frames x 9 conditions).

Strictly read-only on Val1531 (never reads test.txt or any Test1449 sample; test_content_read=False).
Compares:
  1. Radial 2D-FFT power spectrum across d0, d1..d4, cast, ood_d5_veil, ood_marine_snow, ood_mud_occlude.
  2. Existing 6-dim spatial physical IQM (`compute_physical_iqm_vec`) vs zero-parameter frequency-domain
     descriptors (band ratios, spectral slope, spectral entropy, AC/DC ratio) on:
       - Cast invariance (|mean(cast) - mean(d0)| / std(d0))
       - Turbidity monotonicity (Spearman rho over d0..d4 -> ood_d5_veil)
       - OOD separability vs usable (d0 + cast) via exact AUROC (separately for veil, marine snow, mud)
  3. Quantitative verification of SDDA-Net's Fig. 2 amplitude/phase hypothesis on UXO Val1531:
       - Phase coherence & phase-only reconstruction correlation vs d0 across all degradations
       - Demonstrates where phase stays preserved (cast, mild turbidity) vs collapses (extreme OOD).
  4. Native 640x360 vs downsampled 320x180 / 160x90 speed & marine-snow sensitivity check.

Outputs (runs/uxo-sonar-regime-fusion-lite/freq-diag/):
  - val1531_freq_diag.json
  - fig_val1531_freq_degradation_diag.png
  - fig_val1531_phase_amp_strip.png
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
OUT_DIR = ROOT / "runs/uxo-sonar-regime-fusion-lite/freq-diag"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "tools/baselines"))
from da_cmold_models import compute_physical_iqm_vec  # noqa: E402
from da_cmold_phase2 import degrade_any_bgr  # noqa: E402

CONDITIONS = (
    "d0",
    "cast",
    "d1",
    "d2",
    "d3",
    "d4",
    "ood_d5_veil",
    "ood_marine_snow",
    "ood_mud_occlude",
)

COND_LABELS = {
    "d0": "d0 (Clear)",
    "cast": "cast (Color Cast)",
    "d1": "d1 (Mild)",
    "d2": "d2 (Moderate)",
    "d3": "d3 (Heavy)",
    "d4": "d4 (Severe)",
    "ood_d5_veil": "OOD Veil (d5)",
    "ood_marine_snow": "OOD Marine Snow",
    "ood_mud_occlude": "OOD Mud Occlude",
}

COND_COLORS = {
    "d0": "#1b9e77",
    "cast": "#66a61e",
    "d1": "#4eb3d3",
    "d2": "#2b8cbe",
    "d3": "#0868ac",
    "d4": "#084081",
    "ood_d5_veil": "#e66101",
    "ood_marine_snow": "#d95f02",
    "ood_mud_occlude": "#7570b3",
}

IQM_NAMES = (
    "iqm_lap_var",
    "iqm_avg_grad",
    "iqm_rms_contrast",
    "iqm_dcp_trans",
    "iqm_mean_luma",
    "iqm_rgb_spread",
)

FREQ_NAMES = (
    "freq_frac_low",
    "freq_frac_mid",
    "freq_frac_high",
    "freq_frac_ultra",
    "freq_log_mid_to_low",
    "freq_log_ultra_to_mid",
    "freq_log_high_to_low",
    "freq_spec_slope",
    "freq_spec_entropy",
    "freq_ac_to_dc_log",
    "freq_rgb_low_spread",
)


def load_val1531_camera_records() -> List[Dict[str, str]]:
    """Strictly load ONLY Val1531 camera paths via val.txt; never touches test.txt."""
    split_dir = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"
    src_dir = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
    val_ids = set(x.strip() for x in (split_dir / "val.txt").read_text().splitlines() if x.strip())

    rec_regime: Dict[str, str] = {}
    with open(split_dir / "recordings.csv", newline="") as f:
        for row in csv.DictReader(f):
            rec_regime[row["recording"]] = row["sonar_regime"]

    records: List[Dict[str, str]] = []
    with open(src_dir / "pairs.jsonl") as f:
        for line in f:
            r = json.loads(line)
            sid = r["sample"]
            if sid not in val_ids:
                continue
            c_path = src_dir / r["camera"]["file_name"]
            if not c_path.exists():
                raise FileNotFoundError(f"Missing camera image: {c_path}")
            records.append({
                "sample_id": sid,
                "recording": r["recording"],
                "sonar_regime": rec_regime.get(r["recording"], "unknown"),
                "camera_path": str(c_path),
            })

    assert len(records) == 1531, f"Expected 1531 Val records, got {len(records)}"
    assert {r["sample_id"] for r in records} == val_ids
    records.sort(key=lambda x: x["sample_id"])
    return records


class RadialFFTContext:
    """Precomputed isotropic radial frequency grid & Hann window for fast exact 2D-FFT."""

    def __init__(self, h: int, w: int, n_bins: int = 36):
        self.h = h
        self.w = w
        self.n_bins = n_bins

        # 2D Hann window to suppress border leakage
        wy = np.hanning(h).astype(np.float32)
        wx = np.hanning(w).astype(np.float32)
        self.window = np.outer(wy, wx)
        self.win_energy = float(np.sum(self.window ** 2))

        # Isotropic radial frequency in cycles/pixel for rfft2 output [h, w//2 + 1]
        fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
        fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
        self.fr = np.hypot(fy, fx)  # [h, w//2 + 1], range [0, ~0.707]

        # Multiplicity weight for rfft2 (columns 1..w//2-1 appear twice in full fft2)
        self.mult = np.full((h, w // 2 + 1), 2.0, dtype=np.float32)
        self.mult[:, 0] = 1.0
        if w % 2 == 0:
            self.mult[:, -1] = 1.0

        # Log-spaced radial bins in [0.005, 0.50] cycles/pixel
        self.bin_edges = np.geomspace(0.005, 0.50, n_bins + 1).astype(np.float32)
        self.bin_centers = np.sqrt(self.bin_edges[:-1] * self.bin_edges[1:])
        self.log_bin_centers = np.log10(self.bin_centers)

        # Precompute bin index and bin weights for fast bincount
        bin_idx = np.searchsorted(self.bin_edges, self.fr, side="right") - 1
        valid = (bin_idx >= 0) & (bin_idx < n_bins)
        self.valid_flat = np.flatnonzero(valid)
        self.bin_idx_valid = bin_idx.ravel()[self.valid_flat]
        self.mult_valid = self.mult.ravel()[self.valid_flat]
        self.bin_counts = np.bincount(self.bin_idx_valid, weights=self.mult_valid, minlength=n_bins).astype(np.float64)
        self.bin_counts = np.maximum(self.bin_counts, 1.0)

        # Precompute band masks (isotropic cycles/pixel)
        # Low: (0.005, 0.04], Mid: (0.04, 0.16], High: (0.16, 0.32], Ultra: (0.32, 0.50]
        self.m_low = (self.fr > 0.005) & (self.fr <= 0.04)
        self.m_mid = (self.fr > 0.04) & (self.fr <= 0.16)
        self.m_high = (self.fr > 0.16) & (self.fr <= 0.32)
        self.m_ultra = (self.fr > 0.32) & (self.fr <= 0.50)
        self.m_ac = (self.fr > 0.005) & (self.fr <= 0.50)

        self.w_low = self.mult[self.m_low]
        self.w_mid = self.mult[self.m_mid]
        self.w_high = self.mult[self.m_high]
        self.w_ultra = self.mult[self.m_ultra]

        # Slope regression range: f in [0.02, 0.45]
        self.slope_mask = (self.bin_centers >= 0.02) & (self.bin_centers <= 0.45)
        xs = self.log_bin_centers[self.slope_mask]
        self.slope_x_centered = xs - xs.mean()
        self.slope_denom = float(np.sum(self.slope_x_centered ** 2))

        # Mid-frequency band for phase coherence evaluation (object contour scales)
        self.m_phase_mid = (self.fr >= 0.01) & (self.fr <= 0.25)

    def extract(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (freq_feats[11], radial_log_power[n_bins], radial_norm_energy[n_bins], fft_complex)."""
        if img_bgr.shape[0] != self.h or img_bgr.shape[1] != self.w:
            img_bgr = cv2.resize(img_bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        mean_luma = float(gray.mean())
        dc_energy = (mean_luma ** 2) * self.win_energy + 1e-12

        gray_zm = (gray - mean_luma) * self.window
        F = np.fft.rfft2(gray_zm)
        P = (F.real * F.real + F.imag * F.imag) / (self.h * self.w)  # Parseval-scaled power

        e_low = float(np.dot(P[self.m_low], self.w_low))
        e_mid = float(np.dot(P[self.m_mid], self.w_mid))
        e_high = float(np.dot(P[self.m_high], self.w_high))
        e_ultra = float(np.dot(P[self.m_ultra], self.w_ultra))
        e_tot = e_low + e_mid + e_high + e_ultra + 1e-12

        frac_low = e_low / e_tot
        frac_mid = e_mid / e_tot
        frac_high = e_high / e_tot
        frac_ultra = e_ultra / e_tot

        eps = 1e-12
        log_mid_to_low = math.log10((e_mid + eps) / (e_low + eps))
        log_ultra_to_mid = math.log10((e_ultra + eps) / (e_mid + eps))
        log_high_to_low = math.log10((e_high + e_ultra + eps) / (e_low + eps))

        # Radial profile: mean power per frequency bin & normalized energy distribution
        p_valid = P.ravel()[self.valid_flat] * self.mult_valid
        bin_sum = np.bincount(self.bin_idx_valid, weights=p_valid, minlength=self.n_bins).astype(np.float64)
        bin_mean_p = bin_sum / self.bin_counts
        radial_log_p = np.log10(bin_mean_p + 1e-12)

        bin_norm = bin_sum / max(float(bin_sum.sum()), 1e-12)
        spec_entropy = float(-np.sum(bin_norm * np.log(bin_norm + 1e-12)) / math.log(self.n_bins))

        # Power-law roll-off slope alpha in P(f) ~ f^(-alpha) => slope = -d(log10 P)/d(log10 f)
        ys = radial_log_p[self.slope_mask]
        slope_raw = float(np.dot(self.slope_x_centered, ys - ys.mean()) / self.slope_denom)
        spec_slope = -slope_raw  # positive alpha: higher = steeper low-pass blur; lower = flatter noise

        # AC-to-DC log energy ratio
        ac_to_dc_log = math.log10((e_tot + eps) / (dc_energy / (self.h * self.w) * (self.h * self.w) + eps))
        # Simpler normalized variance-to-mean^2 energy ratio:
        ac_var = float(np.var(gray))
        ac_to_dc_log = math.log10((ac_var + 1e-8) / (mean_luma * mean_luma + 1e-4))

        # Channel low-frequency amplitude spread (on small 64x36 for negligible cost)
        small = cv2.resize(img_bgr, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        ch_low_amps = []
        for c in range(3):
            fc = np.fft.rfft2(small[:, :, c])
            # Low-freq corner 6x6 amplitude mean (includes DC + very low freq)
            ch_low_amps.append(float(np.mean(np.abs(fc[:6, :6]))))
        rgb_low_spread = float(np.std(ch_low_amps) / (np.mean(ch_low_amps) + 1e-6))

        feats = np.array([
            frac_low,
            frac_mid,
            frac_high,
            frac_ultra,
            log_mid_to_low,
            log_ultra_to_mid,
            log_high_to_low,
            spec_slope,
            spec_entropy,
            ac_to_dc_log,
            rgb_low_spread,
        ], dtype=np.float32)
        return feats, radial_log_p.astype(np.float32), bin_norm.astype(np.float32), F


def compute_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> Tuple[float, float]:
    """Compute exact Mann-Whitney AUROC (pos > neg) and direction-agnostic max(auc, 1-auc)."""
    x = np.concatenate([pos_scores, neg_scores])
    y = np.concatenate([np.ones(len(pos_scores), dtype=np.int32), np.zeros(len(neg_scores), dtype=np.int32)])
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average ranks
    sorted_x = x[order]
    n = len(sorted_x)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    sum_pos = float(ranks[:n_pos].sum())
    auc = (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc), float(max(auc, 1.0 - auc))


def phase_amp_reconstruct(img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SDDA-Net Fig. 2 style phase-only R(P(x)) and amplitude-only log spectrum visualization."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    F = np.fft.fft2(gray)
    amp = np.abs(F)
    phase = np.angle(F)
    # Phase-only reconstruction (unit amplitude)
    rec_p = np.fft.ifft2(np.exp(1j * phase)).real
    p_lo, p_hi = np.percentile(rec_p, [2, 98])
    rec_p_u8 = np.clip((rec_p - p_lo) / max(p_hi - p_lo, 1e-6), 0.0, 1.0)

    # 2D centered log-amplitude spectrum
    amp_shift = np.log1p(np.fft.fftshift(amp))
    a_lo, a_hi = np.percentile(amp_shift, [1, 99.5])
    amp_vis = np.clip((amp_shift - a_lo) / max(a_hi - a_lo, 1e-6), 0.0, 1.0)
    return rec_p, rec_p_u8, amp_vis


def run_diagnosis() -> None:
    t0 = time.perf_counter()
    records = load_val1531_camera_records()
    n = len(records)
    print(f"[Val1531] Loaded {n} camera records (test_content_read=False).")

    # Inspect native resolution on first image
    first_img = cv2.imread(records[0]["camera_path"], cv2.IMREAD_COLOR)
    assert first_img is not None
    H, W = first_img.shape[:2]
    print(f"[Val1531] Native camera resolution: {W}x{H}")

    ctx_full = RadialFFTContext(H, W, n_bins=36)
    ctx_320 = RadialFFTContext(180, 320, n_bins=36)
    ctx_160 = RadialFFTContext(90, 160, n_bins=36)

    # Storage: [len(CONDITIONS), N, dim]
    n_cond = len(CONDITIONS)
    iqm_all = np.zeros((n_cond, n, len(IQM_NAMES)), dtype=np.float32)
    freq_all = np.zeros((n_cond, n, len(FREQ_NAMES)), dtype=np.float32)
    rad_logp_all = np.zeros((n_cond, n, ctx_full.n_bins), dtype=np.float32)
    rad_norm_all = np.zeros((n_cond, n, ctx_full.n_bins), dtype=np.float32)

    # Resolution sensitivity check on 300 evenly spaced frames
    res_indices = set(np.linspace(0, n - 1, 300, dtype=int).tolist())
    freq_320_sub: Dict[str, List[np.ndarray]] = {c: [] for c in CONDITIONS}
    freq_160_sub: Dict[str, List[np.ndarray]] = {c: [] for c in CONDITIONS}

    # SDDA-Net Fig. 2 quantitative check on all 1,531 frames:
    # phase coherence (amplitude-weighted & unweighted on mid-band) + log-amplitude L1 distance vs d0
    phase_coh_w = np.zeros((n_cond, n), dtype=np.float32)
    phase_coh_mid = np.zeros((n_cond, n), dtype=np.float32)
    amp_log_l1 = np.zeros((n_cond, n), dtype=np.float32)
    amp_log_corr = np.zeros((n_cond, n), dtype=np.float32)
    # Phase-only spatial reconstruction correlation (on 300 subsampled frames to keep runtime brisk)
    rec_p_corr_sub: Dict[str, List[float]] = {c: [] for c in CONDITIONS}

    # Benchmark per-frame extraction time
    t_iqm_sum = 0.0
    t_fft_full_sum = 0.0
    t_fft_320_sum = 0.0
    t_fft_160_sum = 0.0
    n_bench = 0

    for idx, rec in enumerate(records):
        bgr = cv2.imread(rec["camera_path"], cv2.IMREAD_COLOR)
        assert bgr is not None and bgr.shape[:2] == (H, W)
        sid = rec["sample_id"]
        in_sub = idx in res_indices

        F_d0 = None
        amp_d0 = None
        phase_d0 = None
        log_amp_d0 = None
        rec_p_d0 = None

        for ci, lv in enumerate(CONDITIONS):
            deg = bgr if lv == "d0" else degrade_any_bgr(bgr, sample_id=sid, level=lv, seed=0)

            ta = time.perf_counter()
            iqm_v = compute_physical_iqm_vec(deg)
            tb = time.perf_counter()
            freq_v, rad_lp, rad_ne, F = ctx_full.extract(deg)
            tc = time.perf_counter()

            iqm_all[ci, idx] = iqm_v
            freq_all[ci, idx] = freq_v
            rad_logp_all[ci, idx] = rad_lp
            rad_norm_all[ci, idx] = rad_ne

            if in_sub:
                t1 = time.perf_counter()
                f320, _, _, _ = ctx_320.extract(deg)
                t2 = time.perf_counter()
                f160, _, _, _ = ctx_160.extract(deg)
                t3 = time.perf_counter()
                freq_320_sub[lv].append(f320)
                freq_160_sub[lv].append(f160)
                t_iqm_sum += (tb - ta)
                t_fft_full_sum += (tc - tb)
                t_fft_320_sum += (t2 - t1)
                t_fft_160_sum += (t3 - t2)
                n_bench += 1

            amp = np.abs(F)
            phase = np.angle(F)
            log_amp = np.log1p(amp)

            if lv == "d0":
                F_d0 = F
                amp_d0 = amp
                phase_d0 = phase
                log_amp_d0 = log_amp
                phase_coh_w[ci, idx] = 1.0
                phase_coh_mid[ci, idx] = 1.0
                amp_log_l1[ci, idx] = 0.0
                amp_log_corr[ci, idx] = 1.0
                if in_sub:
                    rec_p_d0, _, _ = phase_amp_reconstruct(deg)
                    rec_p_corr_sub[lv].append(1.0)
            else:
                assert amp_d0 is not None and phase_d0 is not None and log_amp_d0 is not None
                cos_dphi = np.cos(phase - phase_d0)
                # Amplitude-weighted circular phase coherence over AC spectrum
                w_ac = amp_d0[ctx_full.m_ac] * ctx_full.mult[ctx_full.m_ac]
                phase_coh_w[ci, idx] = float(np.dot(cos_dphi[ctx_full.m_ac], w_ac) / max(float(w_ac.sum()), 1e-12))
                # Mid-frequency unweighted phase coherence
                w_pm = ctx_full.mult[ctx_full.m_phase_mid]
                phase_coh_mid[ci, idx] = float(np.dot(cos_dphi[ctx_full.m_phase_mid], w_pm) / max(float(w_pm.sum()), 1e-12))
                # Log-amplitude L1 & Pearson corr over AC spectrum
                la_x = log_amp[ctx_full.m_ac]
                la_y = log_amp_d0[ctx_full.m_ac]
                amp_log_l1[ci, idx] = float(np.mean(np.abs(la_x - la_y)))
                la_xc = la_x - la_x.mean()
                la_yc = la_y - la_y.mean()
                denom = math.sqrt(float(np.dot(la_xc, la_xc) * np.dot(la_yc, la_yc))) + 1e-12
                amp_log_corr[ci, idx] = float(np.dot(la_xc, la_yc) / denom)
                if in_sub:
                    rec_p, _, _ = phase_amp_reconstruct(deg)
                    a = rec_p.ravel() - rec_p.mean()
                    b = rec_p_d0.ravel() - rec_p_d0.mean()
                    cval = float(np.dot(a, b) / (math.sqrt(float(np.dot(a, a) * np.dot(b, b))) + 1e-12))
                    rec_p_corr_sub[lv].append(cval)

        if (idx + 1) % 300 == 0 or idx + 1 == n:
            print(f"  processed {idx + 1}/{n} frames ({time.perf_counter() - t0:.1f}s)")

    # Aggregate statistics & separability benchmarks
    c_idx = {c: i for i, c in enumerate(CONDITIONS)}
    usable_idx = [c_idx["d0"], c_idx["cast"]]
    mono_levels = ["d0", "d1", "d2", "d3", "d4", "ood_d5_veil"]
    mono_ranks = np.repeat(np.arange(len(mono_levels), dtype=np.float64), n)

    feature_summary: Dict[str, Any] = {}
    all_feat_specs = (
        [(name, iqm_all[:, :, k]) for k, name in enumerate(IQM_NAMES)]
        + [(name, freq_all[:, :, k]) for k, name in enumerate(FREQ_NAMES)]
    )

    for name, mat in all_feat_specs:
        per_cond = {}
        for ci, lv in enumerate(CONDITIONS):
            vals = mat[ci]
            per_cond[lv] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "p10": float(np.percentile(vals, 10)),
                "p50": float(np.percentile(vals, 50)),
                "p90": float(np.percentile(vals, 90)),
            }

        # Cast shift in d0-std units
        d0_vals = mat[c_idx["d0"]]
        cast_vals = mat[c_idx["cast"]]
        cast_shift_z = float(abs(np.mean(cast_vals) - np.mean(d0_vals)) / max(float(np.std(d0_vals)), 1e-8))

        # Monotonicity along d0 -> d1 -> d2 -> d3 -> d4 -> ood_d5_veil
        mono_vals = np.concatenate([mat[c_idx[lv]] for lv in mono_levels])
        rho, _ = spearmanr(mono_ranks, mono_vals)
        means_mono = [per_cond[lv]["mean"] for lv in mono_levels]
        strictly_mono_inc = all(means_mono[i] < means_mono[i + 1] for i in range(len(means_mono) - 1))
        strictly_mono_dec = all(means_mono[i] > means_mono[i + 1] for i in range(len(means_mono) - 1))

        # AUROC: usable (d0 + cast) vs each OOD level
        usable_vals = np.concatenate([mat[ci] for ci in usable_idx])
        ood_aurocs = {}
        for ood_lv in ("ood_d5_veil", "ood_marine_snow", "ood_mud_occlude"):
            signed_auc, abs_auc = compute_auroc(usable_vals, mat[c_idx[ood_lv]])
            ood_aurocs[ood_lv] = {
                "signed_auc_usable_gt_ood": round(signed_auc, 5),
                "abs_auc": round(abs_auc, 5),
            }
        # Also d0 vs ood_marine_snow directly
        s_d0_snow, a_d0_snow = compute_auroc(d0_vals, mat[c_idx["ood_marine_snow"]])
        ood_aurocs["d0_vs_marine_snow"] = {
            "signed_auc_d0_gt_snow": round(s_d0_snow, 5),
            "abs_auc": round(a_d0_snow, 5),
        }

        feature_summary[name] = {
            "per_condition": per_cond,
            "cast_shift_in_d0_std": round(cast_shift_z, 5),
            "spearman_rho_d0_to_d5": round(float(rho), 5),
            "strictly_monotonic_d0_to_d5": bool(strictly_mono_inc or strictly_mono_dec),
            "ood_auroc": ood_aurocs,
        }

    # Check resolution sensitivity for key frequency features on 300-frame subset
    res_check: Dict[str, Any] = {}
    for res_name, store in (("320x180", freq_320_sub), ("160x90", freq_160_sub)):
        arr_d0 = np.stack(store["d0"], axis=0)
        arr_cast = np.stack(store["cast"], axis=0)
        arr_usable = np.concatenate([arr_d0, arr_cast], axis=0)
        sub_res = {}
        for k in (4, 5, 7, 8):  # log_mid_to_low, log_ultra_to_mid, spec_slope, spec_entropy
            fname = FREQ_NAMES[k]
            sub_res[fname] = {}
            for ood_lv in ("ood_d5_veil", "ood_marine_snow", "ood_mud_occlude"):
                arr_ood = np.stack(store[ood_lv], axis=0)
                s_auc, a_auc = compute_auroc(arr_usable[:, k], arr_ood[:, k])
                sub_res[fname][ood_lv] = {
                    "signed_auc": round(s_auc, 5),
                    "abs_auc": round(a_auc, 5),
                    "ood_mean": round(float(arr_ood[:, k].mean()), 4),
                    "d0_mean": round(float(arr_d0[:, k].mean()), 4),
                }
        res_check[res_name] = sub_res

    # SDDA-Net amplitude/phase quantitative summary
    sdda_phase_amp: Dict[str, Any] = {}
    for ci, lv in enumerate(CONDITIONS):
        sdda_phase_amp[lv] = {
            "phase_coherence_amp_weighted_mean": round(float(phase_coh_w[ci].mean()), 5),
            "phase_coherence_amp_weighted_std": round(float(phase_coh_w[ci].std()), 5),
            "phase_coherence_midband_mean": round(float(phase_coh_mid[ci].mean()), 5),
            "phase_only_recon_corr_mean_sub300": round(float(np.mean(rec_p_corr_sub[lv])), 5),
            "phase_only_recon_corr_std_sub300": round(float(np.std(rec_p_corr_sub[lv])), 5),
            "log_amp_corr_mean": round(float(amp_log_corr[ci].mean()), 5),
            "log_amp_l1_mean": round(float(amp_log_l1[ci].mean()), 5),
        }

    # Zero-parameter 2D Mahalanobis distance to usable (d0 + cast) on spatial vs frequency planes
    # Note: this is purely descriptive geometry on Val1531 (no OOD data used to fit mean/cov!)
    def maha_ood_auroc(mat_pair: np.ndarray) -> Dict[str, float]:
        # mat_pair: [n_cond, n, d]
        u = np.concatenate([mat_pair[c_idx["d0"]], mat_pair[c_idx["cast"]]], axis=0)
        mu = u.mean(axis=0)
        cov = np.cov(u, rowvar=False) + np.eye(u.shape[1]) * 1e-6
        inv_cov = np.linalg.inv(cov)

        def maha(x: np.ndarray) -> np.ndarray:
            d = x - mu
            return np.sqrt(np.sum((d @ inv_cov) * d, axis=1))

        d_u = maha(u)
        out = {}
        for ood_lv in ("ood_d5_veil", "ood_marine_snow", "ood_mud_occlude"):
            d_o = maha(mat_pair[c_idx[ood_lv]])
            # Expect OOD distance > usable distance => compute_auroc(d_o, d_u)
            s_auc, a_auc = compute_auroc(d_o, d_u)
            out[ood_lv] = round(s_auc, 5)
        d_all_ood = np.concatenate([maha(mat_pair[c_idx[lv]]) for lv in ("ood_d5_veil", "ood_marine_snow", "ood_mud_occlude")])
        s_all, _ = compute_auroc(d_all_ood, d_u)
        out["all_3_ood_combined"] = round(s_all, 5)
        return out

    maha_compare = {
        "spatial_2d_lap_sobel": maha_ood_auroc(iqm_all[:, :, [0, 1]]),
        "spatial_6d_current_iqm": maha_ood_auroc(iqm_all),
        "freq_2d_midlow_ultramid": maha_ood_auroc(freq_all[:, :, [4, 5]]),
        "freq_3d_midlow_ultramid_slope": maha_ood_auroc(freq_all[:, :, [4, 5, 7]]),
        "freq_4d_plus_acdc": maha_ood_auroc(freq_all[:, :, [4, 5, 7, 9]]),
        "combined_spatial6_plus_freq3": maha_ood_auroc(
            np.concatenate([iqm_all, freq_all[:, :, [4, 5, 7]]], axis=2)
        ),
    }

    radial_profiles = {
        "bin_centers_cycles_per_px": [round(float(x), 6) for x in ctx_full.bin_centers],
        "conditions": {
            lv: {
                "log10_power_mean": [round(float(x), 5) for x in rad_logp_all[ci].mean(axis=0)],
                "log10_power_p10": [round(float(x), 5) for x in np.percentile(rad_logp_all[ci], 10, axis=0)],
                "log10_power_p90": [round(float(x), 5) for x in np.percentile(rad_logp_all[ci], 90, axis=0)],
                "norm_energy_mean": [round(float(x), 6) for x in rad_norm_all[ci].mean(axis=0)],
            }
            for ci, lv in enumerate(CONDITIONS)
        },
    }

    summary = {
        "meta": {
            "dataset": "UXO Val1531 (19 recordings, 1,531 frames)",
            "test_content_read": False,
            "native_resolution": f"{W}x{H}",
            "conditions": list(CONDITIONS),
            "timing_ms_per_frame_cpu": {
                "current_6d_spatial_iqm": round(1000.0 * t_iqm_sum / max(n_bench, 1), 3),
                "fft_640x360": round(1000.0 * t_fft_full_sum / max(n_bench, 1), 3),
                "fft_320x180": round(1000.0 * t_fft_320_sum / max(n_bench, 1), 3),
                "fft_160x90": round(1000.0 * t_fft_160_sum / max(n_bench, 1), 3),
            },
        },
        "feature_summary": feature_summary,
        "sdda_amplitude_phase_check": sdda_phase_amp,
        "unsupervised_mahalanobis_ood_auroc_from_d0_cast": maha_compare,
        "resolution_sensitivity_sub300": res_check,
        "radial_profiles": radial_profiles,
    }

    out_json = OUT_DIR / "val1531_freq_diag.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[Saved] {out_json}")

    # ------------------------------------------------------------------
    # Figure 1: 4-Panel Comprehensive Frequency-Domain Diagnosis
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 260,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))

    # (a) Radial Log-Power Spectrum across 9 conditions
    ax = axes[0, 0]
    f_c = ctx_full.bin_centers
    # Shaded frequency bands
    ax.axvspan(0.005, 0.04, color="#f0f0f0", alpha=0.55)
    ax.axvspan(0.04, 0.16, color="#e5f5e0", alpha=0.35)
    ax.axvspan(0.16, 0.32, color="#deebf7", alpha=0.35)
    ax.axvspan(0.32, 0.50, color="#fee6ce", alpha=0.45)
    for txt, xmid in [("Low\n(Veil/Illum)", 0.014), ("Mid\n(Object)", 0.08), ("High\n(Texture)", 0.225), ("Ultra\n(Noise)", 0.40)]:
        ax.text(xmid, -5.85, txt, ha="center", va="bottom", fontsize=7.6, color="#444444")

    plot_conds = ["d0", "cast", "d2", "d4", "ood_d5_veil", "ood_marine_snow", "ood_mud_occlude"]
    styles = {
        "d0": ("-", 2.4),
        "cast": ("--", 2.0),
        "d2": ("-", 1.7),
        "d4": ("-", 1.7),
        "ood_d5_veil": ("-.", 2.2),
        "ood_marine_snow": ("-", 2.4),
        "ood_mud_occlude": (":", 2.2),
    }
    for lv in plot_conds:
        ci = c_idx[lv]
        mean_lp = rad_logp_all[ci].mean(axis=0)
        p25 = np.percentile(rad_logp_all[ci], 25, axis=0)
        p75 = np.percentile(rad_logp_all[ci], 75, axis=0)
        ls, lw = styles[lv]
        ax.plot(f_c, mean_lp, linestyle=ls, linewidth=lw, color=COND_COLORS[lv], label=COND_LABELS[lv])
        if lv in ("d0", "ood_marine_snow", "ood_d5_veil"):
            ax.fill_between(f_c, p25, p75, color=COND_COLORS[lv], alpha=0.14)
    ax.set_xscale("log")
    ax.set_xlim(0.005, 0.50)
    ax.set_ylim(-6.0, 2.2)
    ax.set_xlabel("Spatial Frequency f (cycles/pixel, log scale)")
    ax.set_ylabel("Radial Mean Log10 Power")
    ax.set_title("(a) Val1531 Radial Power Spectra (1,531 Frames, Mean & IQR)")
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92)
    ax.grid(True, which="both", linestyle=":", alpha=0.35)

    # (b) Spatial IQM trap (Laplacian vs Sobel) vs Frequency plane (Mid/Low vs Ultra/Mid)
    rng_plot = np.random.default_rng(42)
    sub_plot = rng_plot.choice(n, size=350, replace=False)

    ax = axes[0, 1]
    for lv, mk in [
        ("d0", "o"),
        ("cast", "^"),
        ("d4", "s"),
        ("ood_d5_veil", "D"),
        ("ood_mud_occlude", "v"),
        ("ood_marine_snow", "X"),
    ]:
        ci = c_idx[lv]
        ax.scatter(
            iqm_all[ci, sub_plot, 1],  # Sobel avg grad
            iqm_all[ci, sub_plot, 0],  # Laplacian var
            s=14, alpha=0.50, marker=mk, color=COND_COLORS[lv], label=COND_LABELS[lv], edgecolors="none",
        )
    ax.set_xlabel("Spatial Sobel Avg Gradient (iqm_avg_grad)")
    ax.set_ylabel("Spatial Laplacian Variance (iqm_lap_var)")
    ax.set_title("(b) Current Spatial Sharpness Plane: Marine Snow Exceeds Clear d0!")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, markerscale=1.4)
    ax.grid(True, linestyle=":", alpha=0.35)

    # (c) Zero-Parameter 2D Frequency Plane: log(E_mid/E_low) vs log(E_ultra/E_mid)
    ax = axes[1, 0]
    for lv, mk in [
        ("d0", "o"),
        ("cast", "^"),
        ("d4", "s"),
        ("ood_d5_veil", "D"),
        ("ood_mud_occlude", "v"),
        ("ood_marine_snow", "X"),
    ]:
        ci = c_idx[lv]
        ax.scatter(
            freq_all[ci, sub_plot, 4],  # log_mid_to_low
            freq_all[ci, sub_plot, 5],  # log_ultra_to_mid
            s=14, alpha=0.50, marker=mk, color=COND_COLORS[lv], label=COND_LABELS[lv], edgecolors="none",
        )
    ax.set_xlabel("Blur / Veil Axis: log10(E_mid / E_low)  [lower = heavier blur/veil]")
    ax.set_ylabel("Noise / Snow Axis: log10(E_ultra / E_mid)  [higher = broadband noise]")
    ax.set_title("(c) Zero-Param 2D Frequency Plane: Cleanly Isolates Snow & Veil/Mud")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, markerscale=1.4)
    ax.grid(True, linestyle=":", alpha=0.35)

    # (d) SDDA-Net Fig. 2 Hypothesis Verification on Val1531: Phase Coherence & Log-Amp Corr vs d0
    ax = axes[1, 1]
    x_conds = ["cast", "d1", "d2", "d3", "d4", "ood_d5_veil", "ood_marine_snow", "ood_mud_occlude"]
    x_pos = np.arange(len(x_conds))
    x_short = ["cast", "d1", "d2", "d3", "d4", "OOD\nveil", "OOD\nsnow", "OOD\nmud"]
    y_pw = [sdda_phase_amp[c]["phase_coherence_amp_weighted_mean"] for c in x_conds]
    y_pr = [sdda_phase_amp[c]["phase_only_recon_corr_mean_sub300"] for c in x_conds]
    y_ac = [sdda_phase_amp[c]["log_amp_corr_mean"] for c in x_conds]

    ax.plot(x_pos, y_pw, "o-", linewidth=2.2, color="#1b9e77", label="Amp-Weighted Phase Coherence E[cos(ΔP)]")
    ax.plot(x_pos, y_pr, "s--", linewidth=2.0, color="#7570b3", label="Phase-Only Recon Corr corr(R(P(x)), R(P(d0)))")
    ax.plot(x_pos, y_ac, "^:", linewidth=2.0, color="#d95f02", label="Log-Amplitude Corr corr(log A(x), log A(d0))")
    ax.axhline(0.0, color="#888888", linewidth=0.9, linestyle="-")
    ax.axvline(4.5, color="#b2182b", linewidth=1.2, linestyle="--", alpha=0.7)
    ax.text(2.0, 0.06, "SDDA-Net Mild/Mod Regime\n(Phase Mostly Preserved)", ha="center", fontsize=8.3, color="#222222")
    ax.text(6.0, 0.72, "Extreme OOD Regime\n(Phase Breaks Down!)", ha="center", fontsize=8.3, color="#b2182b", fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_short)
    ax.set_ylim(-0.08, 1.05)
    ax.set_ylabel("Similarity to Clean d0 Reference")
    ax.set_title("(d) Checking SDDA-Net Fig. 2 Claim on Real UXO Val1531")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.9)
    ax.grid(True, linestyle=":", alpha=0.35)

    plt.tight_layout()
    fig1_path = OUT_DIR / "fig_val1531_freq_degradation_diag.png"
    plt.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {fig1_path}")

    # ------------------------------------------------------------------
    # Figure 2: SDDA-Net Fig. 2 Style Visual Strip on One Real Val1531 Frame
    # ------------------------------------------------------------------
    # Pick a clear gray_fog frame (same regime as manuscript Fig. 3)
    pick = next((r for r in records if r["sonar_regime"] == "gray_fog"), records[0])
    bgr0 = cv2.imread(pick["camera_path"], cv2.IMREAD_COLOR)
    sid0 = pick["sample_id"]
    strip_conds = ["d0", "cast", "d3", "ood_d5_veil", "ood_marine_snow", "ood_mud_occlude"]

    fig2, ax2 = plt.subplots(3, len(strip_conds), figsize=(15.0, 6.2))
    row_titles = ["Optical Input x", "Phase-Only R(P(x))", "2D Log-Amplitude log(1+|F(x)|)"]
    for j, lv in enumerate(strip_conds):
        deg = bgr0 if lv == "d0" else degrade_any_bgr(bgr0, sample_id=sid0, level=lv, seed=0)
        rgb = cv2.cvtColor(deg, cv2.COLOR_BGR2RGB)
        _, rec_p_u8, amp_vis = phase_amp_reconstruct(deg)
        f_v, _, _, _ = ctx_full.extract(deg)
        iqm_v = compute_physical_iqm_vec(deg)

        ax2[0, j].imshow(rgb)
        ax2[0, j].set_title(
            f"{COND_LABELS[lv]}\nLap={iqm_v[0]:.2f} | U/M={f_v[5]:.2f}",
            fontsize=8.8, fontweight="bold",
        )
        ax2[1, j].imshow(rec_p_u8, cmap="gray")
        ax2[2, j].imshow(amp_vis, cmap="inferno")

        for r_i in range(3):
            ax2[r_i, j].set_xticks([])
            ax2[r_i, j].set_yticks([])
            if j == 0:
                ax2[r_i, j].set_ylabel(row_titles[r_i], fontsize=9.2, fontweight="bold")

    fig2.suptitle(
        f"Real UXO Val1531 Frame ({sid0}, regime={pick['sonar_regime']}): Optical Input vs Phase-Only Reconstruction vs 2D Log-Amplitude",
        fontsize=11.2, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig2_path = OUT_DIR / "fig_val1531_phase_amp_strip.png"
    plt.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig2)
    print(f"[Saved] {fig2_path}")

    # Print crisp console summary table
    print("\n=== Single-Feature Summary (Val1531, 1,531 frames x 9 conditions) ===")
    print(f"{'Feature':<24} {'CastΔ(σ)':>8} {'ρ(d0→d5)':>9} {'AUC(veil)':>10} {'AUC(snow)':>10} {'AUC(mud)':>10}  {'d0→snow dir'}")
    for name, _ in all_feat_specs:
        fs = feature_summary[name]
        a_v = fs["ood_auroc"]["ood_d5_veil"]["abs_auc"]
        a_s = fs["ood_auroc"]["ood_marine_snow"]["abs_auc"]
        s_s = fs["ood_auroc"]["ood_marine_snow"]["signed_auc_usable_gt_ood"]
        a_m = fs["ood_auroc"]["ood_mud_occlude"]["abs_auc"]
        dir_str = "usable>snow" if s_s >= 0.5 else "snow>usable"
        print(f"{name:<24} {fs['cast_shift_in_d0_std']:8.4f} {fs['spearman_rho_d0_to_d5']:9.4f} {a_v:10.4f} {a_s:10.4f} {a_m:10.4f}  {dir_str} ({s_s:.3f})")

    print("\n=== Unsupervised Mahalanobis Distance OOD AUROC (Fit ONLY on d0+cast, zero OOD labels) ===")
    for k, v in maha_compare.items():
        print(f"  {k:<32}: veil={v['ood_d5_veil']:.4f}, snow={v['ood_marine_snow']:.4f}, mud={v['ood_mud_occlude']:.4f}, all3={v['all_3_ood_combined']:.4f}")

    print("\n=== SDDA-Net Fig. 2 Check on UXO Val1531 (Similarity to d0) ===")
    for lv in CONDITIONS[1:]:
        s = sdda_phase_amp[lv]
        print(f"  {lv:<16}: phase_coh_w={s['phase_coherence_amp_weighted_mean']:.4f}, recon_corr={s['phase_only_recon_corr_mean_sub300']:.4f}, log_amp_corr={s['log_amp_corr_mean']:.4f}")

    print("\n=== Resolution Sensitivity (300 frames, abs AUROC usable vs OOD) ===")
    for rname, rdict in res_check.items():
        print(f"  [{rname}]")
        for fname, fdict in rdict.items():
            print(f"    {fname:<24}: veil={fdict['ood_d5_veil']['abs_auc']:.4f}, snow={fdict['ood_marine_snow']['abs_auc']:.4f}, mud={fdict['ood_mud_occlude']['abs_auc']:.4f}")

    print("\n=== Timing (ms/frame CPU) ===")
    print(" ", summary["meta"]["timing_ms_per_frame_cpu"])


if __name__ == "__main__":
    run_diagnosis()
