"""Wave 9A Phase A: Non-Circular PyTorch GPU g_spatial Full Audit (Zero Retrain, Zero Test).

Pre-registered protocol:
  experiment/plans/wave9a-dablog-v2-gspatial-phaseA-20261228.md

Evaluates frozen zero-parameter LocalSpatialScatteringGate (da_cmold_spatial_gate.py):
  1. UXO Val1531: Full 8 seeds (seed 0..7) on BOTH B0-SonarAug+DA-BLOG and B0+DA-BLOG
     (pooled COCOeval AP50/mAP, paired 95% CI, g_eff, Online TTA >=0.35 triggers).
  2. RGBS50 Val6518: Full 3 seeds (s11/23/37) pooled COCOeval (full/dual/sonar_only).
  3. RGBS2K Train (1,576): Independent 3rd underwater camera false-alarm & unseen-snow recall.
  4. UIEB (890 real open-sea underwater images): Real coral/rocky seabed false-alarm audit,
     visual contact sheet of all triggered frames, and UIEB + unseen snow recall.
  5. Brand-new unseen scattering morphologies (never seen during design):
     snow_clump_d4, snow_clump_d2, snow_streak_d4, density sweep (n=50/150/300/500),
     and non-snow camera defocus (d0_blur1p5, d0_blur2p5, d2_mild_iso).

Strict guarantees:
  - test_content_read = False (UXO Test1449/Test885, RGBS50 Test6382, RGBS2K test.txt NEVER read).
  - Zero weight updates, zero edits to frozen models or manuscript.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
BASE = ROOT / "tools/baselines"
ANALYSIS = ROOT / "tools/analysis"
RUN_ROOT = ROOT / "runs/uxo-sonar-regime-fusion-lite"
W8B_DIR = RUN_ROOT / "wave8b-local-sf-audit"
OUT_DIR = RUN_ROOT / "wave9a-gspatial-phaseA"
UIEB_DIR = ROOT / "DataSet/sources/uieb"

sys.path.insert(0, str(BASE))
sys.path.insert(0, str(ANALYSIS))

import audit_wave8b_local_spatial_freq as w8b  # noqa: E402
import run_rgbs50_wave3_lite as rgbs50_w3  # noqa: E402
import run_uxo_sonar_regime_shift as regime  # noqa: E402
from da_cmold_models import compute_physical_iqm_vec  # noqa: E402
from da_cmold_phase2 import degrade_any_bgr  # noqa: E402
from da_cmold_phase25 import summarize_camera_head  # noqa: E402
from da_cmold_phase27 import DACMOLDLiteModel  # noqa: E402
from da_cmold_spatial_gate import LocalSpatialScatteringGate, selftest_gpu_vs_opencv  # noqa: E402
from run_da_cmold_phase1 import coco_eval, letterbox_bgr, preds_to_coco  # noqa: E402


# ---------------------------------------------------------------------------
# Brand-New Unseen Scattering Morphologies (Deterministic from sample_id CRC32)
# ---------------------------------------------------------------------------

def _motion_blur_kernel(length: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((length, length), dtype=np.float32)
    c = length // 2
    k[c, :] = 1.0
    M = cv2.getRotationMatrix2D((c, c), float(angle_deg), 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    s = float(k.sum())
    return k / max(s, 1e-6)


def make_snow_streak(base_bgr: np.ndarray, sid: str, tag: int = 601, n_particles: int = 220, noise_std: float = 10.0) -> np.ndarray:
    """Water-current / AUV motion-blurred streaked marine snow (directional streaks!)."""
    rng = np.random.default_rng(np.random.SeedSequence([zlib.crc32(sid.encode("utf-8")), tag, 0]))
    h, w = base_bgr.shape[:2]
    out = base_bgr.astype(np.float32)
    tint_bgr = np.array([1.00, 0.95, 0.82], dtype=np.float32)

    alpha_map = np.zeros((h, w), dtype=np.float32)
    val_map = np.zeros((h, w), dtype=np.float32)
    ys = rng.uniform(0.0, float(h), size=n_particles)
    xs = rng.uniform(0.0, float(w), size=n_particles)
    rs = rng.uniform(1.6, 3.6, size=n_particles)
    alphas = rng.uniform(0.55, 0.92, size=n_particles)
    brights = rng.uniform(175.0, 248.0, size=n_particles)
    for x, y, r, al, br in zip(xs, ys, rs, alphas, brights):
        cv2.circle(alpha_map, (int(round(x)), int(round(y))), max(1, int(round(r))), float(al), -1, cv2.LINE_AA)
        cv2.circle(val_map, (int(round(x)), int(round(y))), max(1, int(round(r))), float(br), -1, cv2.LINE_AA)

    length = int(rng.integers(9, 16)) | 1
    angle = float(rng.uniform(0.0, 180.0))
    kern = _motion_blur_kernel(length, angle)
    alpha_s = np.clip(cv2.filter2D(alpha_map, cv2.CV_32F, kern) * 1.4, 0.0, 0.92)
    alpha_s = np.clip(cv2.GaussianBlur(alpha_s, (0, 0), sigmaX=0.9), 0.0, 0.92)
    val_s = cv2.filter2D(val_map, cv2.CV_32F, kern) * 1.4
    val_s = cv2.GaussianBlur(val_s, (0, 0), sigmaX=0.9)
    peak_val = np.where(alpha_s > 1e-3, np.clip(val_s / np.maximum(alpha_s, 0.25), 0.0, 255.0), 0.0)
    out = out * (1.0 - alpha_s[:, :, None]) + (peak_val[:, :, None] * tint_bgr[None, None, :]) * alpha_s[:, :, None]
    if noise_std > 0.0:
        out = out + rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def make_snow_clump(base_bgr: np.ndarray, sid: str, tag: int = 602, n_clumps: int = 140, noise_std: float = 8.0) -> np.ndarray:
    """Irregular non-circular organic/sediment floc clumps (random rotated multi-lobe ellipses)."""
    rng = np.random.default_rng(np.random.SeedSequence([zlib.crc32(sid.encode("utf-8")), tag, 0]))
    h, w = base_bgr.shape[:2]
    out = base_bgr.astype(np.float32)
    tint_bgr = np.array([0.92, 0.96, 0.86], dtype=np.float32)  # slightly greenish-gray organic floc

    alpha_map = np.zeros((h, w), dtype=np.float32)
    val_map = np.zeros((h, w), dtype=np.float32)
    for _ in range(n_clumps):
        cx = int(rng.uniform(0.0, float(w)))
        cy = int(rng.uniform(0.0, float(h)))
        ax1 = int(round(rng.uniform(2.5, 6.0)))
        ax2 = int(round(rng.uniform(1.5, max(2.0, ax1 * 0.85))))
        ang = float(rng.uniform(0.0, 180.0))
        al = float(rng.uniform(0.50, 0.90))
        br = float(rng.uniform(155.0, 235.0))
        cv2.ellipse(alpha_map, (cx, cy), (ax1, ax2), ang, 0, 360, al, -1, cv2.LINE_AA)
        cv2.ellipse(val_map, (cx, cy), (ax1, ax2), ang, 0, 360, br, -1, cv2.LINE_AA)
        # Add 1-2 attached satellite lobes for irregular floc silhouette
        for _ in range(int(rng.integers(1, 3))):
            dx = int(round(rng.uniform(-ax1, ax1)))
            dy = int(round(rng.uniform(-ax1, ax1)))
            sr = max(1, int(round(rng.uniform(1.5, 3.2))))
            cv2.circle(alpha_map, (cx + dx, cy + dy), sr, al * 0.85, -1, cv2.LINE_AA)
            cv2.circle(val_map, (cx + dx, cy + dy), sr, br * 0.92, -1, cv2.LINE_AA)

    alpha_b = np.clip(cv2.GaussianBlur(alpha_map, (0, 0), sigmaX=1.8), 0.0, 0.95)
    val_b = cv2.GaussianBlur(val_map, (0, 0), sigmaX=1.8)
    peak_val = np.where(alpha_b > 1e-3, np.clip(val_b / np.maximum(alpha_b, 0.25), 0.0, 255.0), 0.0)
    out = out * (1.0 - alpha_b[:, :, None]) + (peak_val[:, :, None] * tint_bgr[None, None, :]) * alpha_b[:, :, None]
    if noise_std > 0.0:
        out = out + rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def generate_wave9a_condition(d0_bgr: np.ndarray, sid: str, cname: str) -> np.ndarray:
    """Unified deterministic generator for Wave 8B + Wave 9A unseen conditions."""
    if cname in w8b.ALL_CONDITIONS:
        return w8b._generate_single_condition(d0_bgr, sid, cname)
    if cname == "d0_blur1p5":
        return cv2.GaussianBlur(d0_bgr, (0, 0), sigmaX=1.5)
    if cname == "d0_blur2p5":
        return cv2.GaussianBlur(d0_bgr, (0, 0), sigmaX=2.5)
    if cname == "d2_mild_iso":
        d2 = degrade_any_bgr(d0_bgr, sid, "d2", seed=0)
        rng = np.random.default_rng(np.random.SeedSequence([zlib.crc32(sid.encode("utf-8")), 501, 0]))
        return np.clip(d2.astype(np.float32) + rng.normal(0.0, 10.0, size=d2.shape).astype(np.float32), 0.0, 255.0).astype(np.uint8)
    if cname == "snow_streak_d4":
        return make_snow_streak(degrade_any_bgr(d0_bgr, sid, "d4", seed=0), sid, tag=601, n_particles=220, noise_std=10.0)
    if cname == "snow_clump_d4":
        return make_snow_clump(degrade_any_bgr(d0_bgr, sid, "d4", seed=0), sid, tag=602, n_clumps=140, noise_std=8.0)
    if cname == "snow_clump_d2":
        return make_snow_clump(degrade_any_bgr(d0_bgr, sid, "d2", seed=0), sid, tag=603, n_clumps=160, noise_std=8.0)
    buckets_std = ((1.8, 2.6, 1.3), (2.6, 3.6, 1.9), (3.6, 4.6, 2.5))
    if cname.startswith("snow_bokeh_n"):
        n_p = int(cname[len("snow_bokeh_n"):])
        return w8b._add_bokeh_marine_snow(
            degrade_any_bgr(d0_bgr, sid, "d4", seed=0), sid, tag=700 + n_p, n_particles=n_p, r_buckets=buckets_std, noise_std=10.0
        )
    raise ValueError(f"Unknown Wave 9A condition {cname!r}")


ALL_W9A_CONDS = (
    # Normal + hard normal + non-snow defocus
    "d0", "cast", "d1", "d2", "d3", "d4",
    "hard_sharpen", "hard_clahe_sharp", "hard_jpeg85", "hard_mild_iso",
    "d0_blur1p5", "d0_blur2p5", "d2_mild_iso",
    # Wave 8B snow suite
    "ood_marine_snow", "snow_blur0p8", "snow_blur1p5", "snow_blur2p5",
    "snow_bokeh_d4", "snow_bokeh_d2", "snow_bokeh_pure",
    # Brand-new unseen morphologies & density sweep
    "snow_clump_d4", "snow_clump_d2", "snow_streak_d4",
    "snow_bokeh_n50", "snow_bokeh_n150", "snow_bokeh_n300", "snow_bokeh_n500",
)

COCO_UXO_CONDS = (
    "d0", "cast", "hard_sharpen", "hard_clahe_sharp", "hard_mild_iso", "d0_blur1p5",
    "ood_marine_snow", "snow_blur1p5", "snow_blur2p5",
    "snow_bokeh_d4", "snow_bokeh_d2", "snow_bokeh_pure",
    "snow_clump_d4", "snow_clump_d2", "snow_streak_d4",
    "snow_bokeh_n50", "snow_bokeh_n150", "snow_bokeh_n300", "snow_bokeh_n500",
)

COCO_RGBS50_CONDS = (
    "d0", "cast", "hard_sharpen", "hard_clahe_sharp", "hard_mild_iso", "d0_blur1p5",
    "ood_marine_snow", "snow_blur1p5", "snow_blur2p5",
    "snow_bokeh_d4", "snow_bokeh_d2", "snow_bokeh_pure",
    "snow_clump_d4", "snow_clump_d2", "snow_streak_d4",
)


def summarize_g_spatial(g: np.ndarray, det: Dict[str, np.ndarray]) -> Dict[str, Any]:
    return {
        "n": int(len(g)),
        "g_mean": round(float(g.mean()), 5),
        "g_min": round(float(g.min()), 5),
        "g_p05": round(float(np.percentile(g, 5)), 5),
        "g_med": round(float(np.median(g)), 5),
        "exact_1_rate": round(float(np.mean(g >= 1.0 - 1e-6)), 5),
        "lt_099_count": int(np.sum(g < 0.99)),
        "lt_099_rate": round(float(np.mean(g < 0.99)), 5),
        "lt_050_rate": round(float(np.mean(g < 0.50)), 5),
        "exact_0_rate": round(float(np.mean(g <= 1e-6)), 5),
        "sigma3_p20_med": round(float(np.median(det["sigma3_p20"])), 3),
        "rho32_med": round(float(np.median(det["rho32"])), 3),
        "unif3_med": round(float(np.median(det["unif3"])), 3),
        "coh_mid_p80_med": round(float(np.median(det["coh_mid_p80"])), 3),
    }


@torch.no_grad()
def eval_gspatial_on_bgr_list(
    gate: LocalSpatialScatteringGate,
    imgs_bgr: Sequence[np.ndarray],
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    n = len(imgs_bgr)
    g_out = np.empty(n, dtype=np.float32)
    det_out = {k: np.empty(n, dtype=np.float32) for k in ("sigma3_p20", "rho32", "unif3", "coh_mid_p80")}
    for st in range(0, n, batch_size):
        ed = min(st + batch_size, n)
        batch = np.stack(imgs_bgr[st:ed], axis=0)  # [B, 360, 640, 3]
        tx = torch.from_numpy(batch).permute(0, 3, 1, 2).float().to(device, non_blocking=True)
        g, det = gate(tx, valid_hw=(360, 640), return_details=True)
        g_out[st:ed] = g.cpu().numpy()
        for k in det_out:
            det_out[k][st:ed] = det[k].cpu().numpy()
    return g_out, det_out


def save_unseen_montage(uxo_row: Tuple[str, str], rgb_row: Tuple[str, int], r2k_row: Tuple[str, str], out_png: Path) -> None:
    mmap = np.load(w8b.RGBS50_CACHE / "val_cam_640.npy", mmap_mode="r")
    with zipfile.ZipFile(w8b.RGBS2K_DIR / "RGBS2K.zip", "r") as zf:
        im2k = cv2.imdecode(np.frombuffer(zf.read(r2k_row[1]), np.uint8), cv2.IMREAD_COLOR)
        im2k = cv2.resize(im2k, (640, 360), interpolation=cv2.INTER_LINEAR)
    samples = [
        ("UXO", uxo_row[0], cv2.imread(uxo_row[1], cv2.IMREAD_COLOR)),
        ("RGBS50", rgb_row[0], np.asarray(mmap[rgb_row[1]])),
        ("RGBS2K", r2k_row[0], im2k),
    ]
    show = ("d0", "d0_blur1p5", "snow_bokeh_n50", "snow_bokeh_n150", "snow_bokeh_n300", "snow_bokeh_n500", "snow_clump_d4", "snow_clump_d2", "snow_streak_d4")
    tw, th, pad, hh = 224, 126, 4, 22
    canvas = np.full((len(samples) * (th + hh + pad) + pad, len(show) * (tw + pad) + pad, 3), 245, dtype=np.uint8)
    for ri, (dn, sid, d0) in enumerate(samples):
        y0 = pad + ri * (th + hh + pad)
        for ci, cname in enumerate(show):
            x0 = pad + ci * (tw + pad)
            im = generate_wave9a_condition(d0, sid, cname)
            canvas[y0 + hh : y0 + hh + th, x0 : x0 + tw] = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
            lbl = f"{dn}:{cname}" if ci == 0 else cname
            cv2.putText(canvas, lbl, (x0 + 3, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1, cv2.LINE_AA)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), canvas)


# ---------------------------------------------------------------------------
# 1. UXO Val1531: GPU g_spatial + Camera Cache + Full 8-Seed (Both B0-SonarAug & B0)
# ---------------------------------------------------------------------------

def _gen_deg_and_iqm(args: Tuple[np.ndarray, str, str]) -> Tuple[np.ndarray, np.ndarray]:
    d0, sid, cname = args
    deg = generate_wave9a_condition(d0, sid, cname)
    return deg, compute_physical_iqm_vec(deg)


@torch.no_grad()
def run_uxo_phaseA(gate: LocalSpatialScatteringGate, device: torch.device) -> Dict[str, Any]:
    print("\n[Phase A · UXO Val1531] Extracting g_spatial + new camera caches + 8-seed COCOeval (B0-SonarAug & B0)...", flush=True)
    t0 = time.time()
    val_recs = sorted(regime.load_split_records("val"), key=lambda r: r["sample_id"])
    assert len(val_recs) == 1531
    son_coco = regime.build_gt_coco(val_recs, "sonar")
    sids = [r["sample_id"] for r in val_recs]
    d0_imgs = [cv2.imread(r["camera_path"], cv2.IMREAD_COLOR) for r in val_recs]

    cam_cache_dir = OUT_DIR / "cam_cache"
    cam_cache_dir.mkdir(parents=True, exist_ok=True)
    w8b_cam_dir = W8B_DIR / "gpu_cam_cache"

    # Load shared UXO camera model ONLY if any COCO_UXO_CONDS cache is missing
    missing_cam = [c for c in COCO_UXO_CONDS if not (w8b_cam_dir / f"uxo_{c}.pt").is_file() and not (cam_cache_dir / f"uxo_{c}.pt").is_file()]
    uxo_camera = None
    if missing_cam:
        with redirect_stdout(io.StringIO()):
            m0 = DACMOLDLiteModel(num_classes=3, beta_min=1.0, beta_max=12.0, beta_init=8.0)
        sd0 = torch.load(str(RUN_ROOT / "wave2-sonaraug-lite/b0-sonaraug-seed0/raw_epoch_20.pth"), map_location="cpu", weights_only=False)
        m0.load_state_dict(sd0.get("state_dict", sd0), strict=True)
        uxo_camera = m0.camera.to(device).eval()

    g_spatial_by_cond: Dict[str, np.ndarray] = {}
    g_spatial_stats: Dict[str, Any] = {}
    cam_caches: Dict[str, Dict[str, torch.Tensor]] = {}

    with ThreadPoolExecutor(max_workers=12) as ex:
        for cname in ALL_W9A_CONDS:
            tc = time.time()
            need_cam = cname in COCO_UXO_CONDS
            w8b_p = w8b_cam_dir / f"uxo_{cname}.pt"
            w9a_p = cam_cache_dir / f"uxo_{cname}.pt"
            gs_p = cam_cache_dir / f"uxo_gsp_{cname}.npz"

            if gs_p.is_file() and (not need_cam or w8b_p.is_file() or w9a_p.is_file()):
                z = np.load(gs_p)
                g_arr = np.array(z["g"], dtype=np.float32)
                det = {k: np.array(z[k], dtype=np.float32) for k in ("sigma3_p20", "rho32", "unif3", "coh_mid_p80")}
                if need_cam:
                    cam_caches[cname] = torch.load(str(w8b_p if w8b_p.is_file() else w9a_p), map_location="cpu", weights_only=True)
            else:
                if need_cam and not (w8b_p.is_file() or w9a_p.is_file()):
                    prepped = list(ex.map(_gen_deg_and_iqm, [(d0_imgs[j], sids[j], cname) for j in range(len(sids))]))
                    degs = [p[0] for p in prepped]
                    iqms = [p[1] for p in prepped]
                    g_arr, det = eval_gspatial_on_bgr_list(gate, degs, device, batch_size=32)

                    n = len(sids)
                    stats_all = torch.empty((n, 768), dtype=torch.float32)
                    evid_all = torch.empty((n, 3), dtype=torch.float32)
                    iqm_all = torch.stack([torch.from_numpy(x) for x in iqms])
                    conf_all = torch.empty((n, 4), dtype=torch.float32)
                    max_all = torch.empty((n,), dtype=torch.float32)
                    for st in range(0, n, 32):
                        ed = min(st + 32, n)
                        imgs_t = [rgbs50_w3.pad_canvas_tensor(degs[j], 640, flip=False) for j in range(st, ed)]
                        cx = torch.stack(imgs_t).to(device)
                        cmax = cx.amax(dim=(1, 2, 3))
                        cf = uxo_camera.neck(uxo_camera.backbone(cx))
                        cc_s, _, co_s = uxo_camera.bbox_head(cf)
                        ev, conf = summarize_camera_head(cc_s, co_s, [(360, 640)] * (ed - st))
                        stats_all[st:ed] = rgbs50_w3.pool_neck_stats(cf).cpu()
                        evid_all[st:ed] = ev.cpu()
                        conf_all[st:ed] = conf.cpu()
                        max_all[st:ed] = cmax.cpu()
                    cdict = {"stats": stats_all, "evid": evid_all, "iqm": iqm_all, "conf": conf_all, "img_max": max_all}
                    torch.save(cdict, str(w9a_p))
                    cam_caches[cname] = cdict
                else:
                    degs = list(ex.map(lambda a: generate_wave9a_condition(a[0], a[1], a[2]), [(d0_imgs[j], sids[j], cname) for j in range(len(sids))]))
                    g_arr, det = eval_gspatial_on_bgr_list(gate, degs, device, batch_size=32)
                    if need_cam:
                        cam_caches[cname] = torch.load(str(w8b_p if w8b_p.is_file() else w9a_p), map_location="cpu", weights_only=True)
                np.savez_compressed(gs_p, g=g_arr, **det)

            g_spatial_by_cond[cname] = g_arr
            g_spatial_stats[cname] = summarize_g_spatial(g_arr, det)
            print(
                f"  [UXO g_spatial {cname:16s}] mean={g_spatial_stats[cname]['g_mean']:.4f} "
                f"<0.99={g_spatial_stats[cname]['lt_099_count']:4d} ==0:{g_spatial_stats[cname]['exact_0_rate']*100:5.1f}% "
                f"(s3={g_spatial_stats[cname]['sigma3_p20_med']:.2f}, r32={g_spatial_stats[cname]['rho32_med']:.2f}, "
                f"u3={g_spatial_stats[cname]['unif3_med']:.2f}, coh={g_spatial_stats[cname]['coh_mid_p80_med']:.2f}) [{time.time()-tc:.1f}s]",
                flush=True,
            )

    if uxo_camera is not None:
        del uxo_camera
        torch.cuda.empty_cache()
    del d0_imgs
    import gc
    gc.collect()

    # Preload UXO sonar tensors once
    son_tensors: List[torch.Tensor] = []
    son_metas: List[Dict[str, Any]] = []
    for rec in val_recs:
        img = cv2.imread(rec["sonar_path"], cv2.IMREAD_COLOR)
        oh, ow = img.shape[:2]
        pad, r_scale, nh, nw = letterbox_bgr(img, size=640)
        son_tensors.append(torch.from_numpy(pad).permute(2, 0, 1).float())
        son_metas.append({
            "img_shape": (nh, nw), "ori_shape": (oh, ow), "pad_shape": (640, 640),
            "scale_factor": (r_scale, r_scale), "image_id": int(rec["image_id"]), "sample_id": rec["sample_id"],
        })

    # Evaluate BOTH 8-seed bases: B0-SonarAug (wave2-sonaraug-lite) and B0 (8seed-b8)
    arm_results: Dict[str, Any] = {}
    n = len(val_recs)
    bs = 16

    for arm_name, folder_tpl in (
        ("B0_SonarAug_8seed", "wave2-sonaraug-lite/b0-sonaraug-seed{seed}"),
        ("B0_8seed", "8seed-b8/b0-sonar-seed{seed}"),
    ):
        print(f"\n  --- UXO 8-Seed Exact Pooled COCOeval: {arm_name} ---", flush=True)
        per_seed: Dict[str, Any] = {}
        for seed in range(8):
            seed_cache = OUT_DIR / f"uxo_{arm_name}_s{seed}.json"
            if seed_cache.is_file():
                per_seed[f"seed{seed}"] = json.loads(seed_cache.read_text(encoding="utf-8"))
                print(f"    [{arm_name} seed{seed}] Loaded cache", flush=True)
                continue

            ts = time.time()
            folder = RUN_ROOT / folder_tpl.format(seed=seed)
            hist = json.loads((folder / "status.json").read_text(encoding="utf-8"))
            with redirect_stdout(io.StringIO()):
                model = DACMOLDLiteModel(num_classes=3, beta_min=1.0, beta_max=12.0, beta_init=8.0)
            sd = torch.load(str(folder / "raw_epoch_20.pth"), map_location="cpu", weights_only=False)
            model.load_state_dict(sd.get("state_dict", sd), strict=True)
            model = model.eval().to(device)

            son_cls_all: List[List[torch.Tensor]] = [[], [], []]
            son_bbox_all: List[List[torch.Tensor]] = [[], [], []]
            son_obj_all: List[List[torch.Tensor]] = [[], [], []]
            for st in range(0, n, bs):
                ed = min(st + bs, n)
                sx = torch.stack(son_tensors[st:ed]).to(device)
                sf = model.sonar.neck(model.sonar.backbone(sx))
                sc, sb, so = model.sonar.bbox_head(sf)
                for lvl in range(3):
                    son_cls_all[lvl].append(sc[lvl].cpu())
                    son_bbox_all[lvl].append(sb[lvl].cpu())
                    son_obj_all[lvl].append(so[lvl].cpu())
            son_cls_cat = [torch.cat(x, dim=0) for x in son_cls_all]
            son_bbox_cat = [torch.cat(x, dim=0) for x in son_bbox_all]
            son_obj_cat = [torch.cat(x, dim=0) for x in son_obj_all]

            def eval_gate(c_evid: Optional[torch.Tensor], c_mobj: Optional[torch.Tensor], gvec: torch.Tensor) -> Dict[str, float]:
                preds: List[Dict[str, Any]] = []
                for st in range(0, n, bs):
                    ed = min(st + bs, n)
                    sc_b = [t[st:ed].to(device) for t in son_cls_cat]
                    sb_b = [t[st:ed].to(device) for t in son_bbox_cat]
                    so_b = [t[st:ed].to(device) for t in son_obj_cat]
                    if c_evid is not None and c_mobj is not None:
                        gb = gvec[st:ed].to(device)
                        if float(gb.max()) > 0.0:
                            sc_b = model.cls_gate(sc_b, c_evid[st:ed].to(device), c_mobj[st:ed].to(device), gb)
                    outs = model.sonar.bbox_head.predict_by_feat(sc_b, sb_b, so_b, batch_img_metas=son_metas[st:ed], rescale=True)
                    preds.extend(preds_to_coco(outs, [int(m["image_id"]) for m in son_metas[st:ed]]))
                m = coco_eval(son_coco, preds)
                return {"AP50": round(m["AP50"] * 100.0, 4), "mAP": round(m["mAP"] * 100.0, 4)}

            dinf_m = eval_gate(None, None, torch.zeros(n, dtype=torch.float32))
            hist_dinf = hist["final_val1531"]["levels"]["dinf"]
            dinf_err = max(abs(dinf_m["AP50"] - hist_dinf["AP50"] * 100.0), abs(dinf_m["mAP"] - hist_dinf["mAP"] * 100.0))
            assert dinf_err < 0.15, f"{arm_name} s{seed} dinf err={dinf_err}"

            s_rec: Dict[str, Any] = {"dinf": dinf_m, "dinf_hist_err_pp": round(dinf_err, 6), "conditions": {}}
            for cname in COCO_UXO_CONDS:
                cc = cam_caches[cname]
                ge_raw, _ = rgbs50_w3.dqe_forward_from_stats(
                    model.dqe, cc["stats"].to(device), cc["iqm"].to(device), cc["conf"].to(device), cam_img_max=cc["img_max"].to(device)
                )
                ge_raw_cpu = ge_raw.cpu()
                gsp_t = torch.from_numpy(g_spatial_by_cond[cname])
                ge_v2_cpu = ge_raw_cpu * gsp_t
                c_evid, c_mobj = cc["evid"], cc["conf"][:, 0]

                raw_m = dinf_m if float(ge_raw_cpu.max()) == 0.0 else eval_gate(c_evid, c_mobj, ge_raw_cpu)
                if float(ge_v2_cpu.max()) == 0.0:
                    v2_m = dict(dinf_m)
                elif torch.equal(ge_v2_cpu, ge_raw_cpu):
                    v2_m = dict(raw_m)
                else:
                    v2_m = eval_gate(c_evid, c_mobj, ge_v2_cpu)

                if cname == "d0":
                    hist_d0 = hist["final_val1531"]["levels"]["d0"]
                    d0_err = max(abs(raw_m["AP50"] - hist_d0["AP50"] * 100.0), abs(raw_m["mAP"] - hist_d0["mAP"] * 100.0))
                    assert d0_err < 0.15, f"{arm_name} s{seed} d0 err={d0_err}"
                    s_rec["d0_hist_err_pp"] = round(d0_err, 6)

                s_rec["conditions"][cname] = {
                    "raw": {**raw_m, "gate_mean": round(float(ge_raw_cpu.mean()), 5), "tta_ge035": int((ge_raw_cpu >= 0.35).sum())},
                    "v2": {**v2_m, "gate_mean": round(float(ge_v2_cpu.mean()), 5), "tta_ge035": int((ge_v2_cpu >= 0.35).sum())},
                }

            per_seed[f"seed{seed}"] = s_rec
            seed_cache.write_text(json.dumps(s_rec, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
            print(
                f"    [{arm_name} s{seed}] dinf={dinf_m['AP50']:.2f}% d0={s_rec['conditions']['d0']['raw']['AP50']:.2f}%->{s_rec['conditions']['d0']['v2']['AP50']:.2f}% "
                f"| bokeh_d4 {s_rec['conditions']['snow_bokeh_d4']['raw']['AP50']:.2f}%->{s_rec['conditions']['snow_bokeh_d4']['v2']['AP50']:.2f}% "
                f"| clump_d4 {s_rec['conditions']['snow_clump_d4']['raw']['AP50']:.2f}%->{s_rec['conditions']['snow_clump_d4']['v2']['AP50']:.2f}% "
                f"| streak_d4 {s_rec['conditions']['snow_streak_d4']['raw']['AP50']:.2f}%->{s_rec['conditions']['snow_streak_d4']['v2']['AP50']:.2f}% [{time.time()-ts:.1f}s]",
                flush=True,
            )
            del model, son_cls_cat, son_bbox_cat, son_obj_cat
            import gc
            gc.collect()
            torch.cuda.empty_cache()

        # 8-seed aggregation with df=7 paired t 95% CI (t_{0.975, 7} = 2.364624)
        t_crit = 2.364624251
        dinf_ap = np.array([per_seed[f"seed{s}"]["dinf"]["AP50"] for s in range(8)])
        dinf_map = np.array([per_seed[f"seed{s}"]["dinf"]["mAP"] for s in range(8)])
        agg_conds: Dict[str, Any] = {}
        for cname in COCO_UXO_CONDS:
            raw_ap = np.array([per_seed[f"seed{s}"]["conditions"][cname]["raw"]["AP50"] for s in range(8)])
            v2_ap = np.array([per_seed[f"seed{s}"]["conditions"][cname]["v2"]["AP50"] for s in range(8)])
            raw_m = np.array([per_seed[f"seed{s}"]["conditions"][cname]["raw"]["mAP"] for s in range(8)])
            v2_m = np.array([per_seed[f"seed{s}"]["conditions"][cname]["v2"]["mAP"] for s in range(8)])
            diff = v2_ap - raw_ap
            sd = float(np.std(diff, ddof=1))
            half_ci = t_crit * sd / math.sqrt(8.0)
            agg_conds[cname] = {
                "raw_AP50": round(float(raw_ap.mean()), 3),
                "v2_AP50": round(float(v2_ap.mean()), 3),
                "raw_mAP": round(float(raw_m.mean()), 3),
                "v2_mAP": round(float(v2_m.mean()), 3),
                "raw_vs_dinf_pp": round(float((raw_ap - dinf_ap).mean()), 3),
                "v2_vs_dinf_pp": round(float((v2_ap - dinf_ap).mean()), 3),
                "v2_minus_raw_pp": round(float(diff.mean()), 3),
                "v2_minus_raw_sd": round(sd, 3),
                "v2_minus_raw_ci95": [round(float(diff.mean() - half_ci), 3), round(float(diff.mean() + half_ci), 3)],
                "n_pos_of_8": int(np.sum(diff > 0.0)),
                "n_neg_of_8": int(np.sum(diff < 0.0)),
                "raw_gate_mean": round(float(np.mean([per_seed[f"seed{s}"]["conditions"][cname]["raw"]["gate_mean"] for s in range(8)])), 5),
                "v2_gate_mean": round(float(np.mean([per_seed[f"seed{s}"]["conditions"][cname]["v2"]["gate_mean"] for s in range(8)])), 5),
                "raw_tta_ge035_mean": round(float(np.mean([per_seed[f"seed{s}"]["conditions"][cname]["raw"]["tta_ge035"] for s in range(8)])), 1),
                "v2_tta_ge035_mean": round(float(np.mean([per_seed[f"seed{s}"]["conditions"][cname]["v2"]["tta_ge035"] for s in range(8)])), 1),
            }
        arm_results[arm_name] = {
            "dinf_AP50_mean": round(float(dinf_ap.mean()), 3),
            "dinf_mAP_mean": round(float(dinf_map.mean()), 3),
            "summary_8seed": agg_conds,
            "per_seed": per_seed,
        }
    print(f"[Phase A · UXO Val1531] Completed in {time.time() - t0:.1f}s", flush=True)
    return {"g_spatial_stats": g_spatial_stats, "arms": arm_results}


# ---------------------------------------------------------------------------
# 2. RGBS50 Val6518: GPU g_spatial + 3-Seed Exact Pooled COCOeval
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_rgbs50_phaseA(gate: LocalSpatialScatteringGate, device: torch.device) -> Dict[str, Any]:
    print("\n[Phase A · RGBS50 Val6518] Extracting g_spatial + new camera caches + 3-seed COCOeval...", flush=True)
    t0 = time.time()
    classes = rgbs50_w3.check_freeze()
    rows = rgbs50_w3.load_paired_rows("val")
    pairs, camids = w8b.load_rgbs50_val_dual()
    assert [r["sample_id"] for r in rows if r["cam_valid"]] == [sid for sid, _ in pairs]
    mapping = {sid: i for i, sid in enumerate(camids)}
    dual_cam_idx = [mapping[sid] for sid, _ in pairs]
    sids = [sid for sid, _ in pairs]
    mmap_val = np.load(w8b.RGBS50_CACHE / "val_cam_640.npy", mmap_mode="r")
    base_cc = torch.load(str(w8b.RGBS50_CACHE / "val_cam_summary_10lv.pt"), map_location="cpu", weights_only=True)

    cam_cache_dir = OUT_DIR / "cam_cache"
    cam_cache_dir.mkdir(parents=True, exist_ok=True)
    w8b_cam_dir = W8B_DIR / "gpu_cam_cache"

    missing_cam = [
        c for c in COCO_RGBS50_CONDS
        if c not in base_cc["levels"] and not (w8b_cam_dir / f"rgbs50_{c}.pt").is_file() and not (cam_cache_dir / f"rgbs50_{c}.pt").is_file()
    ]
    rgb_camera = None
    if missing_cam:
        rgb_camera = rgbs50_w3.LitterDetector(classes, "m").to(device)
        rc_sd = torch.load(str(RUN_ROOT / "rgbs50-lite/bcam-deg-rgbs50/raw_epoch_10.pt"), map_location="cpu", weights_only=False)
        rgb_camera.load_state_dict(rc_sd.get("model", rc_sd.get("state_dict", rc_sd)), strict=True)
        rgb_camera.eval()

    g_spatial_by_cond: Dict[str, np.ndarray] = {}
    g_spatial_stats: Dict[str, Any] = {}
    dual_cam_caches: Dict[str, Dict[str, torch.Tensor]] = {}

    # Compute g_spatial & missing camera caches (all COCO_RGBS50_CONDS + d1/d3/d4/hard_jpeg85/d0_blur2p5/d2_mild_iso/snow_blur0p8/n-sweep)
    rgbs50_conds = tuple(dict.fromkeys(list(COCO_RGBS50_CONDS) + ["d1", "d2", "d3", "d4", "hard_jpeg85", "d0_blur2p5", "d2_mild_iso", "snow_blur0p8"]))
    with ThreadPoolExecutor(max_workers=12) as ex:
        for cname in rgbs50_conds:
            tc = time.time()
            need_cam = cname in COCO_RGBS50_CONDS
            w8b_p = w8b_cam_dir / f"rgbs50_{cname}.pt"
            w9a_p = cam_cache_dir / f"rgbs50_{cname}.pt"
            gs_p = cam_cache_dir / f"rgbs50_gsp_{cname}.npz"

            if gs_p.is_file() and (not need_cam or cname in base_cc["levels"] or w8b_p.is_file() or w9a_p.is_file()):
                z = np.load(gs_p)
                g_arr = np.array(z["g"], dtype=np.float32)
                det = {k: np.array(z[k], dtype=np.float32) for k in ("sigma3_p20", "rho32", "unif3", "coh_mid_p80")}
                if need_cam:
                    if cname in base_cc["levels"]:
                        dual_cam_caches[cname] = {k: v[dual_cam_idx] for k, v in base_cc["levels"][cname].items()}
                    else:
                        dual_cam_caches[cname] = torch.load(str(w8b_p if w8b_p.is_file() else w9a_p), map_location="cpu", weights_only=True)
            else:
                # Stream in chunks of 256 to keep RAM low
                n = len(sids)
                g_arr = np.empty(n, dtype=np.float32)
                det = {k: np.empty(n, dtype=np.float32) for k in ("sigma3_p20", "rho32", "unif3", "coh_mid_p80")}
                extract_cam = need_cam and (cname not in base_cc["levels"]) and not (w8b_p.is_file() or w9a_p.is_file())
                if extract_cam:
                    stats_all = torch.empty((n, 1152), dtype=torch.float32)
                    evid_all = torch.empty((n, len(classes)), dtype=torch.float32)
                    iqm_all = torch.empty((n, 6), dtype=torch.float32)
                    conf_all = torch.empty((n, 4), dtype=torch.float32)
                    max_all = torch.empty((n,), dtype=torch.float32)

                chunk = 256
                for st in range(0, n, chunk):
                    ed = min(st + chunk, n)
                    items = [(np.asarray(mmap_val[dual_cam_idx[j]]), sids[j], cname) for j in range(st, ed)]
                    if extract_cam:
                        prepped = list(ex.map(_gen_deg_and_iqm, items))
                        degs = [p[0] for p in prepped]
                        iqms = [p[1] for p in prepped]
                    else:
                        degs = list(ex.map(lambda a: generate_wave9a_condition(a[0], a[1], a[2]), items))
                        iqms = None

                    gc, dc = eval_gspatial_on_bgr_list(gate, degs, device, batch_size=32)
                    g_arr[st:ed] = gc
                    for k in det:
                        det[k][st:ed] = dc[k]

                    if extract_cam:
                        assert rgb_camera is not None and iqms is not None
                        for b0 in range(0, ed - st, 32):
                            b1 = min(b0 + 32, ed - st)
                            imgs_t = [rgbs50_w3.pad_canvas_tensor(degs[j], 640, flip=False) for j in range(b0, b1)]
                            cx = torch.stack(imgs_t).to(device)
                            cmax = cx.amax(dim=(1, 2, 3))
                            cf = rgb_camera.neck(rgb_camera.backbone(cx))
                            cc_s, _, co_s = rgb_camera.head(cf)
                            ev, conf = summarize_camera_head(cc_s, co_s, [(360, 640)] * (b1 - b0))
                            stats_all[st + b0 : st + b1] = rgbs50_w3.pool_neck_stats(cf).cpu()
                            evid_all[st + b0 : st + b1] = ev.cpu()
                            iqm_all[st + b0 : st + b1] = torch.stack([torch.from_numpy(iqms[j]) for j in range(b0, b1)])
                            conf_all[st + b0 : st + b1] = conf.cpu()
                            max_all[st + b0 : st + b1] = cmax.cpu()

                np.savez_compressed(gs_p, g=g_arr, **det)
                if extract_cam:
                    cdict = {"stats": stats_all, "evid": evid_all, "iqm": iqm_all, "conf": conf_all, "img_max": max_all}
                    torch.save(cdict, str(w9a_p))
                    dual_cam_caches[cname] = cdict
                elif need_cam:
                    if cname in base_cc["levels"]:
                        dual_cam_caches[cname] = {k: v[dual_cam_idx] for k, v in base_cc["levels"][cname].items()}
                    else:
                        dual_cam_caches[cname] = torch.load(str(w8b_p if w8b_p.is_file() else w9a_p), map_location="cpu", weights_only=True)

            g_spatial_by_cond[cname] = g_arr
            g_spatial_stats[cname] = summarize_g_spatial(g_arr, det)
            print(
                f"  [RGBS50 g_spatial {cname:16s}] mean={g_spatial_stats[cname]['g_mean']:.4f} "
                f"<0.99={g_spatial_stats[cname]['lt_099_count']:4d} ==0:{g_spatial_stats[cname]['exact_0_rate']*100:5.1f}% [{time.time()-tc:.1f}s]",
                flush=True,
            )

    if rgb_camera is not None:
        del rgb_camera
        torch.cuda.empty_cache()

    # Exact 3-seed RGBS50 COCOeval supporting continuous g_spatial in [0, 1] directly on gate vector!
    def fetch(row: Dict[str, Any]) -> Tuple[str, bytes]:
        rel = row["sonar"]["image"]
        return rel, (w8b.RGBS50_DIR / rel).read_bytes()

    with ThreadPoolExecutor(max_workers=10) as pool:
        byte_map = dict(pool.map(fetch, rows))

    # Build GT COCO dicts once (full 6518, dual 3945, sonar_only 2573)
    c2i = {c: i + 1 for i, c in enumerate(classes)}
    gt_full = {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": c} for i, c in enumerate(classes)]}
    gt_dual = {"images": [], "annotations": [], "categories": list(gt_full["categories"])}
    dual_pos = []
    aid = 1
    for i, r in enumerate(rows):
        iid = i + 1
        entry = {"id": iid, "file_name": r["sample_id"], "width": 640, "height": 640}
        gt_full["images"].append(entry)
        if r["cam_valid"]:
            gt_dual["images"].append(entry)
            dual_pos.append(i)
        for obj in r["sonar"]["objects"]:
            x1, y1, x2, y2 = obj["xyxy"]
            ann = {
                "id": aid, "image_id": iid, "category_id": c2i[obj["category"]],
                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
            }
            gt_full["annotations"].append(ann)
            if r["cam_valid"]:
                gt_dual["annotations"].append(ann)
            aid += 1
    dual_pos_arr = np.array(dual_pos, dtype=np.int64)
    dual_id_set = set(int(i + 1) for i in dual_pos)

    seeds = (11, 23, 37)
    per_seed: Dict[str, Any] = {}
    for seed in seeds:
        seed_cache = OUT_DIR / f"rgbs50_s{seed}.json"
        if seed_cache.is_file():
            per_seed[f"s{seed}"] = json.loads(seed_cache.read_text(encoding="utf-8"))
            print(f"  [RGBS50 s{seed}] Loaded cache", flush=True)
            continue

        ts = time.time()
        folder = RUN_ROOT / f"rgbs50-lite/a0-lite-s{seed}"
        st_hist = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        raw_ckpt = torch.load(str(folder / "raw_epoch_12.pt"), map_location="cpu", weights_only=True)
        sonar_ck = ROOT / f"runs/rgbs50-c2kd/A0-s{seed}/sonar.pt"
        with redirect_stdout(io.StringIO()):
            model = rgbs50_w3.RGBS50LiteModel(classes)
            model.sonar, _ = rgbs50_w3.load_detector(sonar_ck, "cpu")
            model.dqe.load_state_dict(raw_ckpt["dqe"], strict=True)
            model.cls_gate.load_state_dict(raw_ckpt["cls_gate"], strict=True)
        model = model.eval().to(device)
        heads = rgbs50_w3.extract_sonar_heads_to_ram(model.sonar, rows, byte_map, device, batch_size=16)
        # Update GT image dims from actual sonar orig_wh (identical across seeds)
        for idx_im, (ow, oh) in enumerate(heads["orig_wh"]):
            gt_full["images"][idx_im]["width"] = ow
            gt_full["images"][idx_im]["height"] = oh
        for k_du, idx_im in enumerate(dual_pos):
            ow, oh = heads["orig_wh"][idx_im]
            gt_dual["images"][k_du]["width"] = ow
            gt_dual["images"][k_du]["height"] = oh

        cfg = rgbs50_w3.make_eval_cfg(model.sonar.head, device)
        metas_batch = [dict(img_shape=(640, 640), scale_factor=(1.0, 1.0)) for _ in range(16)]

        def eval_rgbs50_gate(evid_dual: Optional[torch.Tensor], mobj_dual: Optional[torch.Tensor], gate_dual: Optional[torch.Tensor]) -> Dict[str, float]:
            # Scatter dual [3945] into full [6518]
            n_full = len(rows)
            evid_full = torch.zeros((n_full, len(classes)), dtype=torch.float32)
            mobj_full = torch.zeros((n_full,), dtype=torch.float32)
            gate_full = torch.zeros((n_full,), dtype=torch.float32)
            if evid_dual is not None and mobj_dual is not None and gate_dual is not None:
                idx_t = torch.from_numpy(dual_pos_arr)
                evid_full[idx_t] = evid_dual
                mobj_full[idx_t] = mobj_dual
                gate_full[idx_t] = gate_dual

            preds_full: List[Dict[str, Any]] = []
            preds_dual: List[Dict[str, Any]] = []
            for st in range(0, n_full, 16):
                ed = min(st + 16, n_full)
                B = ed - st
                sc_b = [t[st:ed].to(device) for t in heads["cls"]]
                sb_b = [t[st:ed].to(device) for t in heads["bbox"]]
                so_b = [t[st:ed].to(device) for t in heads["obj"]]
                gb = gate_full[st:ed].to(device)
                if float(gb.max()) > 0.0:
                    sc_b = model.cls_gate(sc_b, evid_full[st:ed].to(device), mobj_full[st:ed].to(device), gb)
                results = model.sonar.head.predict_by_feat(
                    sc_b, sb_b, so_b, batch_img_metas=metas_batch[:B], cfg=cfg, with_nms=True
                )
                preds_b = [x[x.scores.argsort(descending=True)[:cfg.max_per_img]] for x in results]
                for j, pred in enumerate(preds_b):
                    idx = st + j
                    iid = idx + 1
                    v = rgbs50_w3.View(
                        image=None, boxes=None, labels=None, ids=(),
                        original_wh=heads["orig_wh"][idx],
                        resized_wh=heads["res_wh"][idx],
                    )
                    for box, label, score in zip(
                        rgbs50_w3.original_boxes(pred.bboxes, v),
                        pred.labels.tolist(),
                        pred.scores.tolist(),
                    ):
                        if box[2] > 0 and box[3] > 0:
                            item = {"image_id": iid, "category_id": label + 1, "bbox": box, "score": score}
                            preds_full.append(item)
                            if iid in dual_id_set:
                                preds_dual.append(item)
            ef = rgbs50_w3.coco_eval_preds(gt_full, preds_full, classes)
            ed_m = rgbs50_w3.coco_eval_preds(gt_dual, preds_dual, classes)
            return {
                "full_AP50": round(ef["AP50"] * 100.0, 4),
                "full_mAP": round(ef["mAP"] * 100.0, 4),
                "dual_AP50": round(ed_m["AP50"] * 100.0, 4),
                "dual_mAP": round(ed_m["mAP"] * 100.0, 4),
            }

        dinf_m = eval_rgbs50_gate(None, None, None)
        err_dinf = abs(dinf_m["full_AP50"] - st_hist["levels"]["dinf"]["full"]["AP50"] * 100.0)
        assert err_dinf < 0.15, f"RGBS50 s{seed} dinf err={err_dinf}"
        s_out: Dict[str, Any] = {"dinf": dinf_m, "dinf_err_pp": round(err_dinf, 6), "conditions": {}}

        for cname in COCO_RGBS50_CONDS:
            cc = dual_cam_caches[cname]
            ge_raw, _ = rgbs50_w3.dqe_forward_from_stats(
                model.dqe, cc["stats"].to(device), cc["iqm"].to(device), cc["conf"].to(device), cam_img_max=cc["img_max"].to(device)
            )
            ge_raw_cpu = ge_raw.cpu()
            ge_v2_cpu = ge_raw_cpu * torch.from_numpy(g_spatial_by_cond[cname])
            c_evid, c_mobj = cc["evid"], cc["conf"][:, 0]

            raw_m = dinf_m if float(ge_raw_cpu.max()) == 0.0 else eval_rgbs50_gate(c_evid, c_mobj, ge_raw_cpu)
            if float(ge_v2_cpu.max()) == 0.0:
                v2_m = dict(dinf_m)
            elif torch.equal(ge_v2_cpu, ge_raw_cpu):
                v2_m = dict(raw_m)
            else:
                v2_m = eval_rgbs50_gate(c_evid, c_mobj, ge_v2_cpu)

            if cname == "d0":
                err_d0 = abs(raw_m["full_AP50"] - st_hist["levels"]["d0"]["full"]["AP50"] * 100.0)
                assert err_d0 < 0.15, f"RGBS50 s{seed} d0 err={err_d0}"
                s_out["d0_err_pp"] = round(err_d0, 6)

            s_out["conditions"][cname] = {
                "raw": {**raw_m, "gate_mean_dual": round(float(ge_raw_cpu.mean()), 5), "tta_ge035": int((ge_raw_cpu >= 0.35).sum())},
                "v2": {**v2_m, "gate_mean_dual": round(float(ge_v2_cpu.mean()), 5), "tta_ge035": int((ge_v2_cpu >= 0.35).sum())},
            }

        per_seed[f"s{seed}"] = s_out
        seed_cache.write_text(json.dumps(s_out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        print(
            f"  [RGBS50 s{seed}] dinf={dinf_m['full_AP50']:.2f}% d0={s_out['conditions']['d0']['raw']['full_AP50']:.2f}%->{s_out['conditions']['d0']['v2']['full_AP50']:.2f}% "
            f"| bokeh_d4 {s_out['conditions']['snow_bokeh_d4']['raw']['full_AP50']:.2f}%->{s_out['conditions']['snow_bokeh_d4']['v2']['full_AP50']:.2f}% "
            f"| clump_d4 {s_out['conditions']['snow_clump_d4']['raw']['full_AP50']:.2f}%->{s_out['conditions']['snow_clump_d4']['v2']['full_AP50']:.2f}% [{time.time()-ts:.1f}s]",
            flush=True,
        )
        del heads, model
        torch.cuda.empty_cache()

    dinf_f = float(np.mean([per_seed[f"s{s}"]["dinf"]["full_AP50"] for s in seeds]))
    dinf_d = float(np.mean([per_seed[f"s{s}"]["dinf"]["dual_AP50"] for s in seeds]))
    summary_3seed: Dict[str, Any] = {}
    for cname in COCO_RGBS50_CONDS:
        rf = np.array([per_seed[f"s{s}"]["conditions"][cname]["raw"]["full_AP50"] for s in seeds])
        vf = np.array([per_seed[f"s{s}"]["conditions"][cname]["v2"]["full_AP50"] for s in seeds])
        rd = np.array([per_seed[f"s{s}"]["conditions"][cname]["raw"]["dual_AP50"] for s in seeds])
        vd = np.array([per_seed[f"s{s}"]["conditions"][cname]["v2"]["dual_AP50"] for s in seeds])
        summary_3seed[cname] = {
            "raw_full_AP50": round(float(rf.mean()), 3),
            "v2_full_AP50": round(float(vf.mean()), 3),
            "v2_minus_raw_full_pp": round(float((vf - rf).mean()), 3),
            "raw_dual_AP50": round(float(rd.mean()), 3),
            "v2_dual_AP50": round(float(vd.mean()), 3),
            "v2_minus_raw_dual_pp": round(float((vd - rd).mean()), 3),
            "raw_gate_mean": round(float(np.mean([per_seed[f"s{s}"]["conditions"][cname]["raw"]["gate_mean_dual"] for s in seeds])), 5),
            "v2_gate_mean": round(float(np.mean([per_seed[f"s{s}"]["conditions"][cname]["v2"]["gate_mean_dual"] for s in seeds])), 5),
            "raw_tta_ge035_mean": round(float(np.mean([per_seed[f"s{s}"]["conditions"][cname]["raw"]["tta_ge035"] for s in seeds])), 1),
            "v2_tta_ge035_mean": round(float(np.mean([per_seed[f"s{s}"]["conditions"][cname]["v2"]["tta_ge035"] for s in seeds])), 1),
        }
    print(f"[Phase A · RGBS50 Val6518] Completed in {time.time() - t0:.1f}s", flush=True)
    return {
        "dinf_full_AP50": round(dinf_f, 3),
        "dinf_dual_AP50": round(dinf_d, 3),
        "g_spatial_stats": g_spatial_stats,
        "summary_3seed": summary_3seed,
        "per_seed": per_seed,
    }


# ---------------------------------------------------------------------------
# 3. RGBS2K Train (1,576) Independent Optical Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_rgbs2k_phaseA(gate: LocalSpatialScatteringGate, device: torch.device) -> Dict[str, Any]:
    print("\n[Phase A · RGBS2K Train 1,576] Independent 3rd underwater camera g_spatial audit...", flush=True)
    t0 = time.time()
    rows = w8b.load_rgbs2k_train()
    sids = [r[0] for r in rows]
    d0_imgs: List[np.ndarray] = []
    with zipfile.ZipFile(w8b.RGBS2K_DIR / "RGBS2K.zip", "r") as zf:
        for _, mem in rows:
            im = cv2.imdecode(np.frombuffer(zf.read(mem), np.uint8), cv2.IMREAD_COLOR)
            d0_imgs.append(cv2.resize(im, (640, 360), interpolation=cv2.INTER_LINEAR))

    check_conds = (
        "d0", "cast", "d1", "d4", "hard_sharpen", "hard_clahe_sharp", "hard_jpeg85", "hard_mild_iso",
        "d0_blur1p5", "d0_blur2p5", "ood_marine_snow", "snow_blur1p5", "snow_blur2p5",
        "snow_bokeh_d4", "snow_bokeh_d2", "snow_bokeh_pure", "snow_clump_d4", "snow_clump_d2", "snow_streak_d4",
    )
    out: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for cname in check_conds:
            degs = d0_imgs if cname == "d0" else list(ex.map(lambda a: generate_wave9a_condition(a[0], a[1], a[2]), [(d0_imgs[j], sids[j], cname) for j in range(len(sids))]))
            g_arr, det = eval_gspatial_on_bgr_list(gate, degs, device, batch_size=32)
            out[cname] = summarize_g_spatial(g_arr, det)
            print(
                f"  [RGBS2K {cname:16s}] mean={out[cname]['g_mean']:.4f} <0.99={out[cname]['lt_099_count']:4d} ({out[cname]['lt_099_rate']*100:5.2f}%) ==0:{out[cname]['exact_0_rate']*100:5.1f}%",
                flush=True,
            )
    print(f"[Phase A · RGBS2K] Completed in {time.time() - t0:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# 4. UIEB (890 Real Open-Sea Underwater Images) Audit + Visual Trigger Gallery
# ---------------------------------------------------------------------------

def _center_crop_16_9_resize(im: np.ndarray) -> np.ndarray:
    h, w = im.shape[:2]
    target_ar = 640.0 / 360.0
    cur_ar = w / float(h)
    if cur_ar > target_ar:
        nw = int(round(h * target_ar))
        x0 = (w - nw) // 2
        crop = im[:, x0 : x0 + nw]
    else:
        nh = int(round(w / target_ar))
        y0 = (h - nh) // 2
        crop = im[y0 : y0 + nh, :]
    return cv2.resize(crop, (640, 360), interpolation=cv2.INTER_LINEAR)


@torch.no_grad()
def run_uieb_phaseA(gate: LocalSpatialScatteringGate, device: torch.device) -> Dict[str, Any]:
    print("\n[Phase A · UIEB 890 Real Open-Sea Underwater Images] Complex seabed & real turbidity audit...", flush=True)
    raw_dir = UIEB_DIR / "raw-890"
    img_paths = sorted([p for p in raw_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    assert len(img_paths) >= 890, f"Expected >= 890 UIEB images in {raw_dir}, found {len(img_paths)}"

    names = [p.name for p in img_paths]
    raw_imgs = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in img_paths]
    resized_full = [cv2.resize(im, (640, 360), interpolation=cv2.INTER_LINEAR) for im in raw_imgs]
    cropped_16_9 = [_center_crop_16_9_resize(im) for im in raw_imgs]

    g_raw, det_raw = eval_gspatial_on_bgr_list(gate, resized_full, device, batch_size=32)
    g_crop, det_crop = eval_gspatial_on_bgr_list(gate, cropped_16_9, device, batch_size=32)

    # Also test unseen snow morphologies on UIEB real open-sea frames
    with ThreadPoolExecutor(max_workers=12) as ex:
        uieb_bokeh = list(ex.map(lambda a: generate_wave9a_condition(a[0], a[1], "snow_bokeh_d4"), [(resized_full[j], names[j]) for j in range(len(names))]))
        uieb_clump = list(ex.map(lambda a: generate_wave9a_condition(a[0], a[1], "snow_clump_d4"), [(resized_full[j], names[j]) for j in range(len(names))]))
        uieb_streak = list(ex.map(lambda a: generate_wave9a_condition(a[0], a[1], "snow_streak_d4"), [(resized_full[j], names[j]) for j in range(len(names))]))
        uieb_blur15 = list(ex.map(lambda a: generate_wave9a_condition(a[0], a[1], "snow_blur1p5"), [(resized_full[j], names[j]) for j in range(len(names))]))

    g_bok, det_bok = eval_gspatial_on_bgr_list(gate, uieb_bokeh, device, batch_size=32)
    g_clm, det_clm = eval_gspatial_on_bgr_list(gate, uieb_clump, device, batch_size=32)
    g_stk, det_stk = eval_gspatial_on_bgr_list(gate, uieb_streak, device, batch_size=32)
    g_b15, det_b15 = eval_gspatial_on_bgr_list(gate, uieb_blur15, device, batch_size=32)

    # Build visual inspection gallery of all triggered UIEB frames (g < 0.99) + lowest 16 frames
    order = np.argsort(g_raw)
    trig_idx = [int(i) for i in order if g_raw[i] < 0.99]
    show_idx = trig_idx[:24] if len(trig_idx) >= 16 else [int(i) for i in order[:16]]
    cols = 4
    rows_n = math.ceil(len(show_idx) / cols)
    tw, th, pad, hh = 260, 146, 6, 36
    canvas = np.full((rows_n * (th + hh + pad) + pad, cols * (tw + pad) + pad, 3), 245, dtype=np.uint8)
    triggered_list: List[Dict[str, Any]] = []
    for k, idx in enumerate(show_idx):
        r_i, c_i = divmod(k, cols)
        y0 = pad + r_i * (th + hh + pad)
        x0 = pad + c_i * (tw + pad)
        canvas[y0 + hh : y0 + hh + th, x0 : x0 + tw] = cv2.resize(resized_full[idx], (tw, th), interpolation=cv2.INTER_AREA)
        l1 = f"{names[idx]} | g={g_raw[idx]:.3f}"
        l2 = f"s3={det_raw['sigma3_p20'][idx]:.2f} r32={det_raw['rho32'][idx]:.2f} u3={det_raw['unif3'][idx]:.2f} coh={det_raw['coh_mid_p80'][idx]:.2f}"
        col_txt = (180, 30, 30) if g_raw[idx] < 0.99 else (30, 110, 30)
        cv2.putText(canvas, l1, (x0 + 3, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col_txt, 1, cv2.LINE_AA)
        cv2.putText(canvas, l2, (x0 + 3, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (40, 40, 40), 1, cv2.LINE_AA)

    for idx in trig_idx:
        triggered_list.append({
            "file": names[idx],
            "g_spatial": round(float(g_raw[idx]), 5),
            "g_spatial_crop16_9": round(float(g_crop[idx]), 5),
            "sigma3_p20": round(float(det_raw["sigma3_p20"][idx]), 3),
            "rho32": round(float(det_raw["rho32"][idx]), 3),
            "unif3": round(float(det_raw["unif3"][idx]), 3),
            "coh_mid_p80": round(float(det_raw["coh_mid_p80"][idx]), 3),
        })
    gallery_p = OUT_DIR / "uieb_triggered_gallery.png"
    cv2.imwrite(str(gallery_p), canvas)

    res = {
        "n_images": len(names),
        "raw_resize_640x360": summarize_g_spatial(g_raw, det_raw),
        "raw_crop16_9_640x360": summarize_g_spatial(g_crop, det_crop),
        "uieb_plus_snow_bokeh_d4": summarize_g_spatial(g_bok, det_bok),
        "uieb_plus_snow_clump_d4": summarize_g_spatial(g_clm, det_clm),
        "uieb_plus_snow_streak_d4": summarize_g_spatial(g_stk, det_stk),
        "uieb_plus_snow_blur1p5": summarize_g_spatial(g_b15, det_b15),
        "triggered_frames_lt099": triggered_list,
        "gallery_png": str(gallery_p),
    }
    print(
        f"  [UIEB raw 890 (resize)] mean={res['raw_resize_640x360']['g_mean']:.4f}, <0.99={res['raw_resize_640x360']['lt_099_count']}/{len(names)} "
        f"({res['raw_resize_640x360']['lt_099_rate']*100:.2f}%), ==0:{res['raw_resize_640x360']['exact_0_rate']*100:.2f}%",
        flush=True,
    )
    print(
        f"  [UIEB raw 890 (crop16:9)] mean={res['raw_crop16_9_640x360']['g_mean']:.4f}, <0.99={res['raw_crop16_9_640x360']['lt_099_count']}/{len(names)} "
        f"({res['raw_crop16_9_640x360']['lt_099_rate']*100:.2f}%)",
        flush=True,
    )
    print(
        f"  [UIEB + snow] bokeh_d4 mean={res['uieb_plus_snow_bokeh_d4']['g_mean']:.4f} (==0:{res['uieb_plus_snow_bokeh_d4']['exact_0_rate']*100:.1f}%) | "
        f"clump_d4 mean={res['uieb_plus_snow_clump_d4']['g_mean']:.4f} (==0:{res['uieb_plus_snow_clump_d4']['exact_0_rate']*100:.1f}%) | "
        f"streak_d4 mean={res['uieb_plus_snow_streak_d4']['g_mean']:.4f} | blur1p5 mean={res['uieb_plus_snow_blur1p5']['g_mean']:.4f}",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-uieb", action="store_true")
    parser.add_argument("--uieb-only", action="store_true")
    parser.add_argument("--skip-uxo", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gate = LocalSpatialScatteringGate().to(device).eval()

    t_all = time.time()
    out_json = OUT_DIR / "phaseA_summary.json"
    summary: Dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
    summary["test_content_read"] = False

    if not args.uieb_only:
        if "gate1_selftest" not in summary:
            summary["gate1_selftest"] = selftest_gpu_vs_opencv()
        if not (OUT_DIR / "wave9a_unseen_morphologies_montage.png").is_file():
            uxo_rows = w8b.load_uxo_split("val")
            rgb_rows, _ = w8b.load_rgbs50_val_dual()
            r2k_rows = w8b.load_rgbs2k_train()
            save_unseen_montage(uxo_rows[100], rgb_rows[500], r2k_rows[100], OUT_DIR / "wave9a_unseen_morphologies_montage.png")

        if not (args.skip_uxo and "UXO_Val1531_8seed" in summary):
            summary["UXO_Val1531_8seed"] = run_uxo_phaseA(gate, device)
            out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

        summary["RGBS50_Val6518_3seed"] = run_rgbs50_phaseA(gate, device)
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

        summary["RGBS2K_Train1576"] = run_rgbs2k_phaseA(gate, device)
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    uieb_json = OUT_DIR / "uieb_phaseA.json"
    if not args.skip_uieb:
        summary["UIEB_Real890"] = run_uieb_phaseA(gate, device)
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    elif uieb_json.is_file() and "UIEB_Real890" not in summary:
        summary["UIEB_Real890"] = json.loads(uieb_json.read_text(encoding="utf-8"))
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    summary["elapsed_sec"] = round(time.time() - t_all, 2)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n[DONE Wave 9A Phase A] Saved {out_json} in {time.time() - t_all:.1f}s (test_content_read=False)", flush=True)


if __name__ == "__main__":
    main()
