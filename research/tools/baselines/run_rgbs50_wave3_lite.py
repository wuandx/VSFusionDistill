"""Wave 3 (Step B1): RGBS50 + DA-BLOG (Bcam-deg-rgbs50 YOLOX-M + 3-seed A0 + DQE-v2 + BayesianLogOddsGate).

Strictly adheres to experiment/plans/2026_12_18/step5_stepB_rgbs50_longstream_online_tta.md:
- Original research repo is strictly read-only.
- Uses ONLY RGBS50 v2 frozen train/val manifests:
    train.jsonl (19,021), train-camera.jsonl (12,330), val.jsonl (6,518), val-camera.jsonl (4,082).
  test.jsonl (Test6382) is NEVER read or touched (test_content_read == False).
- Fixes the two critical JSONL mapping issues:
    1) *-camera.jsonl stores optical views under row["sonar"] (row["optical"] is None).
    2) val.jsonl sets row["optical"] = None on all rows and train.jsonl only inlines 10,866/11,107.
       Joining by sample_id yields exact Val6518 counts: cam_valid=True 3,945 / cam_valid=False 2,573
       and Train19021 counts: cam_valid=True 11,107 / cam_valid=False 7,914.
- Resizes optical 1920x1080 -> 640x360 BEFORE degrade_any_bgr / compute_physical_iqm_vec so blur,
  Laplacian, and OOD pixel scales match UXO's 640x360 physical calibration (and runs ~14.5x faster;
  d0 is bit-identical to letterbox_bgr).
- Uses exact UXO DA-BLOG recipe:
    * TRAIN_P25_LEVELS (d0/cast/d1/d2/d3/d4/noise_fail/dinf — OOD levels strictly unseen!)
    * Smooth-L1 supervision on gate_vis (not g_eff), son_cls_drop=0.25 scaling by 1.0 - 0.75 * drop
    * AdamW(lr=3e-4, wd=1e-3), cosine decay, beta in (1.0, 12.0), init 8.0
- Supports warm-start Bcam-deg-rgbs50 fine-tuning from runs/rgbs50-c2kd/teacher-M/optical.pt
  for 10 epochs (cosine lr 2e-4 -> 1e-5, batch 8, per-epoch checkpointing, num_workers=0, pin_memory=False).
- Pre-caches frozen Bcam-deg-rgbs50 pooled summaries & frozen A0 head tensors for exact
  zero-approximation acceleration (verified == 0.0 max diff in --stage selftest).
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from mmengine.structures import InstanceData

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))
sys.path.insert(0, str(ROOT / "tools/analysis"))

from marine_debris_c2kd.data import View  # noqa: E402
from marine_debris_c2kd.model import LitterDetector  # noqa: E402
from marine_debris_c2kd.evaluation import load_detector, original_boxes, write_json  # noqa: E402
from marine_debris_c2kd.train import export_detector, file_sha  # noqa: E402

from da_cmold_models import summarize_camera_head  # noqa: E402
from da_cmold_phase2 import OOD_LEVELS, degrade_any_bgr  # noqa: E402
from da_cmold_phase25 import (  # noqa: E402
    ConfidenceCoupledDQE,
    TRAIN_P25_LEVELS,
    compute_physical_iqm_vec,
    make_generic_noise_fail_bgr,
)
from da_cmold_phase27 import BayesianLogOddsGate  # noqa: E402
from run_da_cmold_phase1 import DQE_TARGETS, LEVELS, cosine_lr, det_float, det_int, sample_weighted, set_seed  # noqa: E402

DATA_DIR = ROOT / "DataSet/sources/rgbs50"
OUT_ROOT = ROOT / "runs/uxo-sonar-regime-fusion-lite/rgbs50-lite"
RGBS50_RUNS = ROOT / "runs/rgbs50-c2kd"
DEFAULT_CAM_INIT = RGBS50_RUNS / "teacher-M/optical.pt"
FREEZE_SHA = "0780044b00f1c018f074630a765b64b40ecfd71b142de0ba15c374bb8192ef19"
BETA = (1.0, 12.0, 8.0)

ALL_10_LEVELS = tuple(LEVELS) + tuple(OOD_LEVELS)
CAM_TRAIN_LEVELS = ("d0", "d1", "d2", "d3", "d4", "cast")
USABLE_CAM_LEVELS = frozenset({"d0", "cast", "d1", "d2", "d3"})
TRAIN_DUAL_NON_DINF_LEVELS = ("d0", "cast", "d1", "d2", "d3", "d4", "noise_fail")


# ---------------------------------------------------------------------------
# Manifest loading & strict RGBS50 v2 validation (NEVER reads test.jsonl!)
# ---------------------------------------------------------------------------

def check_freeze() -> Tuple[str, ...]:
    if file_sha(DATA_DIR / "freeze.json") != FREEZE_SHA:
        raise ValueError("RGBS50 freeze.json SHA mismatch")
    info = json.loads((DATA_DIR / "freeze.json").read_text(encoding="utf-8"))
    for name in ("train", "val", "train-camera", "val-camera"):
        if file_sha(DATA_DIR / f"{name}.jsonl") != info["files"][name]["sha256"]:
            raise ValueError(f"{name}.jsonl SHA mismatch")
    return tuple(info["classes"])


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if "test" in path.name.lower():
        raise PermissionError(f"Refusing to read sealed test manifest: {path}")
    return [json.loads(x) for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def load_camera_rows(split_name: str) -> List[Dict[str, Any]]:
    if split_name not in ("train", "val"):
        raise ValueError(f"Only train/val allowed, got {split_name!r}")
    rows = _read_jsonl(DATA_DIR / f"{split_name}-camera.jsonl")
    seen = set()
    out: List[Dict[str, Any]] = []
    for r in rows:
        sid = r["sample_id"]
        if sid in seen:
            raise ValueError(f"Duplicate sample_id in {split_name}-camera.jsonl: {sid}")
        seen.add(sid)
        # Key fix #1: *-camera.jsonl stores optical view under row["sonar"]
        opt_entry = r["optical"] if r.get("optical") is not None else r["sonar"]
        if opt_entry is None or "image" not in opt_entry:
            raise ValueError(f"Missing optical entry for {sid} in {split_name}-camera.jsonl")
        out.append({
            "sample_id": sid,
            "recording": r["recording"],
            "sequence": sid.split("/")[0],
            "frame_num": int(sid.split("/")[1]),
            "optical": opt_entry,
        })
    return out


def load_paired_rows(split_name: str) -> List[Dict[str, Any]]:
    """Join train.jsonl/val.jsonl with *-camera.jsonl by sample_id; hard-assert exact dual/sonar_only counts."""
    if split_name not in ("train", "val"):
        raise ValueError(f"Only train/val allowed, got {split_name!r}")
    son_rows = _read_jsonl(DATA_DIR / f"{split_name}.jsonl")
    cam_rows = load_camera_rows(split_name)
    cam_map = {r["sample_id"]: r["optical"] for r in cam_rows}

    paired: List[Dict[str, Any]] = []
    seen = set()
    n_dual = 0
    for r in son_rows:
        sid = r["sample_id"]
        if sid in seen:
            raise ValueError(f"Duplicate sample_id in {split_name}.jsonl: {sid}")
        seen.add(sid)
        opt_from_cam = cam_map.get(sid)
        inline_opt = r.get("optical")
        if inline_opt is not None and opt_from_cam is not None:
            if inline_opt["image"] != opt_from_cam["image"]:
                raise ValueError(f"Optical image mismatch for {sid}: {inline_opt['image']} vs {opt_from_cam['image']}")
        opt_entry = opt_from_cam if opt_from_cam is not None else inline_opt
        cam_valid = opt_entry is not None
        if cam_valid:
            n_dual += 1
        paired.append({
            "sample_id": sid,
            "recording": r["recording"],
            "sequence": sid.split("/")[0],
            "frame_num": int(sid.split("/")[1]),
            "sonar": r["sonar"],
            "optical": opt_entry,
            "cam_valid": cam_valid,
        })

    n_son_only = len(paired) - n_dual
    if split_name == "val":
        assert len(paired) == 6518, f"Expected 6518 val rows, got {len(paired)}"
        assert n_dual == 3945, f"Expected 3945 dual-visible val frames, got {n_dual}"
        assert n_son_only == 2573, f"Expected 2573 sonar-only val frames, got {n_son_only}"
    elif split_name == "train":
        assert len(paired) == 19021, f"Expected 19021 train rows, got {len(paired)}"
        assert n_dual == 11107, f"Expected 11107 dual-visible train frames, got {n_dual}"
        assert n_son_only == 7914, f"Expected 7914 sonar-only train frames, got {n_son_only}"
    return paired


# ---------------------------------------------------------------------------
# Image decoding, resolution alignment (640x360), and optional lossless cache
# ---------------------------------------------------------------------------

def decode_bgr(path: Path) -> np.ndarray:
    buf = np.frombuffer(path.read_bytes(), np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode {path}")
    return img


def resize_fit_bgr(img_bgr: np.ndarray, size: int = 640) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
    h, w = img_bgr.shape[:2]
    ratio = size / max(w, h)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    pixels = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return pixels, (w, h), (nw, nh)


def pad_canvas_tensor(pixels_bgr: np.ndarray, size: int = 640, flip: bool = False) -> torch.Tensor:
    nh, nw = pixels_bgr.shape[:2]
    if flip:
        pixels_bgr = pixels_bgr[:, ::-1]
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[:nh, :nw] = pixels_bgr
    return torch.from_numpy(canvas).permute(2, 0, 1).float()


def ensure_optical_640_memmap(
    split_name: str,
    cam_rows: Sequence[Dict[str, Any]],
    cache_dir: Path,
) -> Tuple[np.memmap, Dict[str, int]]:
    """Build or open an exact lossless resized uint8 BGR memmap (N, 360, 640, 3) on fast local disk."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    npy_path = cache_dir / f"{split_name}_cam_640.npy"
    idx_path = cache_dir / f"{split_name}_cam_640_idx.json"
    if npy_path.is_file() and idx_path.is_file():
        meta = json.loads(idx_path.read_text())
        if meta.get("count") == len(cam_rows) and len(meta.get("sid_to_idx", {})) == len(cam_rows):
            arr = np.load(str(npy_path), mmap_mode="r")
            if arr.shape == (len(cam_rows), 360, 640, 3):
                return arr, meta["sid_to_idx"]

    t0 = time.time()
    n = len(cam_rows)
    tmp_path = npy_path.with_suffix(".tmp.npy")
    arr = np.lib.format.open_memmap(str(tmp_path), mode="w+", dtype=np.uint8, shape=(n, 360, 640, 3))
    sid_to_idx: Dict[str, int] = {}
    for i, r in enumerate(cam_rows):
        sid = r["sample_id"]
        img = decode_bgr(DATA_DIR / r["optical"]["image"])
        pix, (w, h), (nw, nh) = resize_fit_bgr(img, 640)
        assert (w, h) == (1920, 1080) and (nw, nh) == (640, 360), (
            f"Unexpected optical size for {sid}: {(w, h)} -> {(nw, nh)}"
        )
        arr[i] = pix
        sid_to_idx[sid] = i
        if (i + 1) % 2000 == 0 or (i + 1) == n:
            print(f"  [Cache {split_name}-cam] {i + 1}/{n} ({time.time() - t0:.1f}s)", flush=True)
    arr.flush()
    del arr
    tmp_path.replace(npy_path)
    idx_path.write_text(json.dumps({"count": n, "sid_to_idx": sid_to_idx}))
    print(f"  [Cache {split_name}-cam] DONE -> {npy_path} in {time.time() - t0:.1f}s", flush=True)
    return np.load(str(npy_path), mmap_mode="r"), sid_to_idx


def preload_sonar_bytes(rows: Sequence[Dict[str, Any]]) -> Dict[str, bytes]:
    t0 = time.time()
    cache: Dict[str, bytes] = {}
    for i, r in enumerate(rows):
        rel = r["sonar"]["image"]
        if rel not in cache:
            cache[rel] = (DATA_DIR / rel).read_bytes()
    print(f"  [Cache sonar bytes] Preloaded {len(cache)} files in {time.time() - t0:.1f}s", flush=True)
    return cache


def decode_sonar_cached(rel: str, byte_cache: Optional[Dict[str, bytes]]) -> np.ndarray:
    raw = byte_cache[rel] if byte_cache is not None else (DATA_DIR / rel).read_bytes()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode sonar {rel}")
    return img


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class RGBS50CamDegDataset(Dataset):
    """Optical-only dataset with 4-effect physical degradation (at 640x360 matching UXO)."""

    def __init__(
        self,
        cam_rows: Sequence[Dict[str, Any]],
        classes: Tuple[str, ...],
        size: int = 640,
        train: bool = True,
        fixed_level: str = "d0",
        cam_mmap: Optional[np.memmap] = None,
        sid_to_idx: Optional[Dict[str, int]] = None,
    ):
        self.rows = list(cam_rows)
        self.classes = classes
        self.c2i = {c: i for i, c in enumerate(classes)}
        self.size = size
        self.train = train
        self.fixed_level = fixed_level
        self.cam_mmap = cam_mmap
        self.sid_to_idx = sid_to_idx
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        sid = row["sample_id"]
        entry = row["optical"]
        if self.cam_mmap is not None and self.sid_to_idx is not None:
            pix_d0 = np.asarray(self.cam_mmap[self.sid_to_idx[sid]])
            w, h, nw, nh = 1920, 1080, 640, 360
        else:
            img = decode_bgr(DATA_DIR / entry["image"])
            pix_d0, (w, h), (nw, nh) = resize_fit_bgr(img, self.size)

        if self.train:
            u = det_float(f"bcam-lvl:{self.epoch}:{sid}")
            level = CAM_TRAIN_LEVELS[min(int(u * len(CAM_TRAIN_LEVELS)), len(CAM_TRAIN_LEVELS) - 1)]
            dseed = det_int(f"bcam-seed:{self.epoch}:{sid}")
            flip = det_float(f"bcam-flip:{self.epoch}:{sid}") < 0.5
        else:
            level = self.fixed_level
            dseed = 0
            flip = False

        if level == "dinf":
            deg = np.zeros_like(pix_d0)
        elif level == "d0":
            deg = pix_d0
        else:
            deg = degrade_any_bgr(pix_d0, sid, level, seed=dseed)
        tensor = pad_canvas_tensor(deg, self.size, flip=flip)

        boxes, labels = [], []
        for obj in entry["objects"]:
            x1, y1, x2, y2 = obj["xyxy"]
            x1, x2 = x1 * nw / w, x2 * nw / w
            y1, y2 = y1 * nh / h, y2 * nh / h
            if flip:
                x1, x2 = nw - x2, nw - x1
            boxes.append([x1, y1, x2, y2])
            labels.append(self.c2i[obj["category"]])
        return {
            "image": tensor,
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.long),
            "original_wh": (w, h),
            "resized_wh": (nw, nh),
            "sample_id": sid,
            "row": row,
        }


def collate_cam(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "images": torch.stack([b["image"] for b in batch]),
        "boxes": [b["boxes"] for b in batch],
        "labels": [b["labels"] for b in batch],
        "original_wh": [b["original_wh"] for b in batch],
        "resized_wh": [b["resized_wh"] for b in batch],
        "rows": [b["row"] for b in batch],
    }


def apply_optical_level_640(
    pix_d0: np.ndarray,
    sample_id: str,
    level: str,
    dseed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (degraded_bgr_640x360, iqm_vec_6) matching UXO 640x360 physical scale."""
    if level == "dinf":
        return np.zeros_like(pix_d0), np.zeros(6, dtype=np.float32)
    if level == "noise_fail":
        deg = make_generic_noise_fail_bgr(pix_d0, seed=dseed)
    elif level == "d0":
        deg = pix_d0
    else:
        deg = degrade_any_bgr(pix_d0, sample_id=sample_id, level=level, seed=dseed)
    iqm = compute_physical_iqm_vec(deg)
    return deg, iqm


# ---------------------------------------------------------------------------
# COCO evaluation helper
# ---------------------------------------------------------------------------

def coco_eval_preds(gt_dict: Dict[str, Any], preds: List[Dict[str, Any]], classes: Tuple[str, ...]) -> Dict[str, Any]:
    with redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = gt_dict
        coco.createIndex()
        if not preds:
            return {
                "mAP": 0.0, "AP50": 0.0, "AP75": 0.0, "AR100": 0.0,
                "per_class_AP50": {c: 0.0 for c in classes},
                "per_class_mAP": {c: 0.0 for c in classes},
            }
        dt = coco.loadRes(preds)
        ev = COCOeval(coco, dt, "bbox")
        ev.params.maxDets = [1, 10, 100]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    s = ev.stats
    prec = ev.eval["precision"]  # [T, R, K, A, M]
    per_cls_ap50 = {}
    per_cls_map = {}
    for k, cname in enumerate(classes):
        p50 = prec[0, :, k, 0, 2]
        pa = prec[:, :, k, 0, 2]
        per_cls_ap50[cname] = float(p50[p50 > -1].mean()) if (p50 > -1).any() else 0.0
        per_cls_map[cname] = float(pa[pa > -1].mean()) if (pa > -1).any() else 0.0
    return {
        "mAP": float(s[0]),
        "AP50": float(s[1]),
        "AP75": float(s[2]),
        "AR100": float(s[8]),
        "per_class_AP50": per_cls_ap50,
        "per_class_mAP": per_cls_map,
    }


# ---------------------------------------------------------------------------
# Model: RGBS50LiteModel (with exact cached-summary forward!)
# ---------------------------------------------------------------------------

def pool_neck_stats(cam_feats: Sequence[torch.Tensor]) -> torch.Tensor:
    pooled = []
    for f in cam_feats:
        pooled.append(torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1))
    return torch.cat(pooled, dim=1)


def dqe_forward_from_stats(
    dqe: ConfidenceCoupledDQE,
    cam_stats: torch.Tensor,
    iqm_vec: torch.Tensor,
    cam_conf: torch.Tensor,
    camera_valid: Optional[torch.Tensor] = None,
    cam_img_max: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact algebraic equivalent of ConfidenceCoupledDQE.forward using pooled GAP+GMP stats."""
    feat_h = dqe.base.feat_proj(cam_stats)
    iqm_h = dqe.base.iqm_proj(torch.cat([iqm_vec, cam_conf], dim=1))
    logit = dqe.base.head(torch.cat([feat_h, iqm_h], dim=1)).squeeze(-1)
    g_vis = torch.sigmoid(logit)

    valid_mask = torch.ones_like(g_vis)
    if camera_valid is not None:
        valid_mask = valid_mask * camera_valid.to(g_vis.dtype)
    if cam_img_max is not None:
        valid_mask = valid_mask * (cam_img_max > 1e-6).to(g_vis.dtype)
    g_vis = g_vis * valid_mask

    cam_max_obj = cam_conf[:, 0]
    g_conf = ((cam_max_obj - dqe.conf_low) / max(dqe.conf_high - dqe.conf_low, 1e-6)).clamp(0.0, 1.0)
    g_eff = g_vis * g_conf
    return g_eff, g_vis


class RGBS50LiteModel(nn.Module):
    """Frozen A0 (YOLOX-S, 7c) + Frozen Bcam-deg-rgbs50 (YOLOX-M, 7c) + DQE-v2 + BayesianLogOddsGate."""

    def __init__(self, classes: Tuple[str, ...], beta_min: float = 1.0, beta_max: float = 12.0, beta_init: float = 8.0):
        super().__init__()
        self.classes = tuple(classes)
        self.num_classes = len(self.classes)
        self.sonar = LitterDetector(self.classes, "s")
        self.camera = LitterDetector(self.classes, "m")
        self.dqe = ConfidenceCoupledDQE(neck_channels=self.camera.channels, num_levels=3, conf_low=0.05, conf_high=0.25)
        self.cls_gate = BayesianLogOddsGate(beta_min=beta_min, beta_max=beta_max, beta_init=beta_init)

    def load_branches(self, sonar_ckpt: Path, camera_ckpt: Path) -> None:
        s_net, _ = load_detector(sonar_ckpt, "cpu")
        c_net, _ = load_detector(camera_ckpt, "cpu")
        self.sonar.load_state_dict(s_net.state_dict(), strict=True)
        self.camera.load_state_dict(c_net.state_dict(), strict=True)

    def configure_trainable(self) -> List[nn.Parameter]:
        for p in self.sonar.parameters():
            p.requires_grad = False
        self.sonar.eval()
        for p in self.camera.parameters():
            p.requires_grad = False
        self.camera.eval()
        params: List[nn.Parameter] = []
        for mod in (self.dqe, self.cls_gate):
            for p in mod.parameters():
                p.requires_grad = True
                params.append(p)
        return params

    def set_train_modes(self) -> None:
        self.train()
        self.sonar.eval()
        self.camera.eval()

    def forward_detailed(
        self,
        sonar_imgs: torch.Tensor,
        cam_imgs: Optional[torch.Tensor],
        cam_iqm: torch.Tensor,
        cam_valid_hw: Sequence[Tuple[int, int]],
        camera_valid: Optional[torch.Tensor] = None,
        sonar_cls_scale: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        B = sonar_imgs.shape[0]
        device = sonar_imgs.device
        with torch.no_grad():
            son_feats = self.sonar.neck(self.sonar.backbone(sonar_imgs))
            son_cls, son_bbox, son_obj = self.sonar.head(son_feats)
        raw_outs = (list(son_cls), list(son_bbox), list(son_obj))
        if cam_imgs is None:
            z = torch.zeros(B, device=device, dtype=sonar_imgs.dtype)
            return {"raw_head_outs": raw_outs, "fused_outs": raw_outs, "gate": z, "gate_vis": z}

        cam_img_max = cam_imgs.amax(dim=(1, 2, 3))
        with torch.no_grad():
            cam_feats = self.camera.neck(self.camera.backbone(cam_imgs))
            cam_cls, _, cam_obj = self.camera.head(cam_feats)
            cam_evid, cam_conf = summarize_camera_head(cam_cls, cam_obj, cam_valid_hw)

        gate, gate_vis = self.dqe(
            cam_feats=cam_feats,
            iqm_vec=cam_iqm,
            cam_conf=cam_conf,
            camera_valid=camera_valid,
            cam_img_max=cam_img_max,
        )
        cls_for_fusion = son_cls if sonar_cls_scale is None else [
            s * sonar_cls_scale[:, None, None, None] for s in son_cls
        ]
        fused_cls = self.cls_gate(cls_for_fusion, cam_evid, cam_conf[:, 0], gate)
        return {
            "raw_head_outs": raw_outs,
            "fused_outs": (fused_cls, list(son_bbox), list(son_obj)),
            "gate": gate,
            "gate_vis": gate_vis,
        }

    def forward_from_cached(
        self,
        son_cls: Sequence[torch.Tensor],
        son_bbox: Sequence[torch.Tensor],
        son_obj: Sequence[torch.Tensor],
        cam_stats: torch.Tensor,
        cam_evid: torch.Tensor,
        cam_conf: torch.Tensor,
        cam_iqm: torch.Tensor,
        cam_valid: torch.Tensor,
        cam_img_max: torch.Tensor,
        sonar_cls_scale: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        gate, gate_vis = dqe_forward_from_stats(
            self.dqe, cam_stats, cam_iqm, cam_conf, camera_valid=cam_valid, cam_img_max=cam_img_max
        )
        cls_for_fusion = list(son_cls) if sonar_cls_scale is None else [
            s * sonar_cls_scale[:, None, None, None] for s in son_cls
        ]
        fused_cls = self.cls_gate(cls_for_fusion, cam_evid, cam_conf[:, 0], gate)
        return {
            "fused_outs": (fused_cls, list(son_bbox), list(son_obj)),
            "gate": gate,
            "gate_vis": gate_vis,
        }


# ---------------------------------------------------------------------------
# Camera feature summary extraction (shared across all 3 seeds!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_camera_summary_cache(
    camera: LitterDetector,
    cam_rows: Sequence[Dict[str, Any]],
    cam_mmap: np.memmap,
    sid_to_idx: Dict[str, int],
    levels: Sequence[str],
    device: torch.device,
    cache_file: Path,
    *,
    random_seed_per_level: bool = False,
    batch_size: int = 32,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Extract compact (stats[1152], evid[7], conf[4], iqm[6], img_max[1]) per level."""
    if cache_file.is_file():
        data = torch.load(str(cache_file), map_location="cpu", weights_only=False)
        if set(levels).issubset(set(data.get("levels", {}).keys())) and data.get("n_rows") == len(cam_rows):
            print(f"  [CamCache] Loaded verified cache {cache_file.name} ({list(levels)})", flush=True)
            return data["levels"]

    camera.eval()
    n = len(cam_rows)
    out: Dict[str, Dict[str, torch.Tensor]] = {}
    t_all = time.time()

    for lv in levels:
        t_lv = time.time()
        stats_buf = torch.zeros(n, camera.channels * 2 * 3, dtype=torch.float32)
        evid_buf = torch.zeros(n, len(camera.classes), dtype=torch.float32)
        conf_buf = torch.zeros(n, 4, dtype=torch.float32)
        iqm_buf = torch.zeros(n, 6, dtype=torch.float32)
        max_buf = torch.zeros(n, dtype=torch.float32)

        for st in range(0, n, batch_size):
            ed = min(st + batch_size, n)
            imgs_t, iqms_t, hw_list = [], [], []
            for j in range(st, ed):
                sid = cam_rows[j]["sample_id"]
                pix = np.asarray(cam_mmap[sid_to_idx[sid]])
                dseed = det_int(f"rgbs50-camcache:{lv}:{sid}") if random_seed_per_level else 0
                deg, iqm = apply_optical_level_640(pix, sid, lv, dseed=dseed)
                imgs_t.append(pad_canvas_tensor(deg, 640, flip=False))
                iqms_t.append(torch.from_numpy(iqm))
                hw_list.append((360, 640))

            cam_x = torch.stack(imgs_t).to(device)
            cam_max = cam_x.amax(dim=(1, 2, 3))
            cam_feats = camera.neck(camera.backbone(cam_x))
            cam_cls, _, cam_obj = camera.head(cam_feats)
            evid, conf = summarize_camera_head(cam_cls, cam_obj, hw_list)
            c_stats = pool_neck_stats(cam_feats)

            stats_buf[st:ed] = c_stats.cpu()
            evid_buf[st:ed] = evid.cpu()
            conf_buf[st:ed] = conf.cpu()
            iqm_buf[st:ed] = torch.stack(iqms_t)
            max_buf[st:ed] = cam_max.cpu()

        out[lv] = {
            "stats": stats_buf,
            "evid": evid_buf,
            "conf": conf_buf,
            "iqm": iqm_buf,
            "img_max": max_buf,
        }
        print(f"  [CamCache] {cache_file.stem} level={lv:15s} ({n} imgs) in {time.time() - t_lv:.1f}s", flush=True)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"n_rows": n, "sids": [r["sample_id"] for r in cam_rows], "levels": out}, str(cache_file))
    print(f"  [CamCache] Saved {cache_file} in {time.time() - t_all:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Stage 1: Bcam-deg-rgbs50 (warm-start 10 epochs from teacher-M/optical.pt)
# ---------------------------------------------------------------------------

@torch.no_grad()
def make_eval_cfg(head: nn.Module, device: torch.device):
    """Build MMDet YOLOXHead test_cfg with CPU host NMS fallback (matches LitterDetector.cpu_nms)."""
    cfg = head.test_cfg.copy()
    if device.type == "cuda":
        from mmcv.ops import nms
        def host_nms(boxes, scores, **kwargs):
            dets, keep = nms(boxes.cpu(), scores.cpu(), **kwargs)
            return dets.to(boxes.device), keep.to(boxes.device)
        cfg.nms = cfg.nms.copy()
        cfg.nms.type = host_nms
    return cfg


def evaluate_camera_levels(
    net: LitterDetector,
    val_cam_rows: Sequence[Dict[str, Any]],
    val_cam_mmap: np.memmap,
    val_sid_to_idx: Dict[str, int],
    classes: Tuple[str, ...],
    device: torch.device,
    levels: Sequence[str],
) -> Dict[str, Any]:
    net.eval()
    net.cpu_nms = True
    c2i = {c: i + 1 for i, c in enumerate(classes)}
    results = {}
    for level in levels:
        t_lv = time.time()
        ds = RGBS50CamDegDataset(
            val_cam_rows, classes, train=False, fixed_level=level,
            cam_mmap=val_cam_mmap, sid_to_idx=val_sid_to_idx,
        )
        loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=False, collate_fn=collate_cam)
        gt = {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": c} for i, c in enumerate(classes)]}
        preds = []
        img_id = 0
        for batch in loader:
            imgs = batch["images"].to(device)
            outputs = net.predict(imgs)
            for row, pred, (w, h), (nw, nh) in zip(batch["rows"], outputs, batch["original_wh"], batch["resized_wh"]):
                img_id += 1
                gt["images"].append({"id": img_id, "width": w, "height": h})
                for obj in row["optical"]["objects"]:
                    x1, y1, x2, y2 = obj["xyxy"]
                    gt["annotations"].append({
                        "id": len(gt["annotations"]) + 1,
                        "image_id": img_id,
                        "category_id": c2i[obj["category"]],
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "area": (x2 - x1) * (y2 - y1),
                        "iscrowd": 0,
                    })
                v = View(image=None, boxes=None, labels=None, ids=(), original_wh=(w, h), resized_wh=(nw, nh))
                for box, label, score in zip(original_boxes(pred.bboxes, v), pred.labels.tolist(), pred.scores.tolist()):
                    if box[2] > 0 and box[3] > 0:
                        preds.append({"image_id": img_id, "category_id": label + 1, "bbox": box, "score": score})
        ev = coco_eval_preds(gt, preds, classes)
        results[level] = ev
        print(
            f"  [Bcam-deg {level:15s}] mAP={ev['mAP']*100:5.2f}% AP50={ev['AP50']*100:5.2f}% "
            f"AP75={ev['AP75']*100:5.2f}% ({time.time() - t_lv:.1f}s)",
            flush=True,
        )
    return results


def cmd_train_cam(args: argparse.Namespace) -> None:
    classes = check_freeze()
    set_seed(0)
    device = torch.device("cuda:0")
    out_dir = OUT_ROOT / "bcam-deg-rgbs50"
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(args.epochs)
    ckpt_path = out_dir / f"raw_epoch_{epochs}.pt"
    last_path = out_dir / "last.pt"
    status_path = out_dir / "status.json"

    if status_path.is_file() and ckpt_path.is_file() and not args.force:
        print(f"[Bcam-deg] Already completed: {status_path}", flush=True)
        return

    cache_dir = Path(args.cache_dir)
    train_cam_rows = load_camera_rows("train")
    val_cam_rows = load_camera_rows("val")
    assert len(train_cam_rows) == 12330 and len(val_cam_rows) == 4082
    train_mmap, train_s2i = ensure_optical_640_memmap("train", train_cam_rows, cache_dir)
    val_mmap, val_s2i = ensure_optical_640_memmap("val", val_cam_rows, cache_dir)

    cam_init_path = Path(args.cam_init)
    init_sha = file_sha(cam_init_path)
    net, init_meta = load_detector(cam_init_path, "cpu")
    assert tuple(net.classes) == classes and net.scale == "m", f"Unexpected cam init: {net.classes}, {net.scale}"
    net = net.to(device)
    net.bf16 = True

    ds = RGBS50CamDegDataset(
        train_cam_rows, classes, train=True, cam_mmap=train_mmap, sid_to_idx=train_s2i
    )
    steps_per_epoch = (len(ds) + 7) // 8
    total_steps = epochs * steps_per_epoch
    opt = torch.optim.SGD(net.parameters(), lr=args.cam_lr_max, momentum=0.9, weight_decay=5e-4, nesterov=True)

    start_ep = 1
    step = 0
    history: List[Dict[str, Any]] = []
    elapsed_prev = 0.0
    if last_path.is_file() and not args.force:
        ck = torch.load(str(last_path), map_location="cpu", weights_only=False)
        if ck.get("init_sha") == init_sha and ck.get("epochs") == epochs:
            net.load_state_dict(ck["model"], strict=True)
            opt.load_state_dict(ck["optimizer"])
            start_ep = int(ck["epoch"]) + 1
            step = int(ck["step"])
            history = list(ck.get("history", []))
            elapsed_prev = float(ck.get("elapsed_seconds", 0.0))
            print(f"[Bcam-deg] Resumed from epoch {ck['epoch']} / step {step}/{total_steps}", flush=True)

    t0 = time.time()
    for ep in range(start_ep, epochs + 1):
        ep_t0 = time.time()
        ds.epoch = ep - 1
        gen = torch.Generator()
        gen.manual_seed(1000 + ep)
        loader = DataLoader(
            ds, batch_size=8, shuffle=True, num_workers=0, pin_memory=False, collate_fn=collate_cam, generator=gen
        )
        net.train()
        loss_sum = 0.0
        for batch in loader:
            lr_now = cosine_lr(step, total_steps, args.cam_lr_max, args.cam_lr_min)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            imgs = batch["images"].to(device)
            gts = [InstanceData(bboxes=b.to(device), labels=l.to(device)) for b, l in zip(batch["boxes"], batch["labels"])]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs = net(imgs)
            outs_f = tuple([t.float() for t in lvl] for lvl in outs)
            metas = [dict(img_shape=imgs.shape[-2:]) for _ in gts]
            losses = net.head.loss_by_feat(*outs_f, gts, metas)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Bcam-deg loss at ep {ep} step {step}: {loss}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            loss_sum += float(loss.item())
            step += 1
            if step == 1 or step % 250 == 0 or step == total_steps:
                write_json(out_dir / "progress.json", {
                    "arm": "bcam-deg-rgbs50",
                    "state": "training",
                    "epoch": ep,
                    "epochs": epochs,
                    "step": step,
                    "total_steps": total_steps,
                    "lr": lr_now,
                    "loss": loss_sum / max((step - (ep - 1) * steps_per_epoch), 1),
                    "updated_at": time.time(),
                })

        ep_loss = loss_sum / len(loader)
        elapsed_now = elapsed_prev + (time.time() - t0)
        history.append({"epoch": ep, "step": step, "loss": ep_loss, "lr": lr_now, "seconds": round(time.time() - ep_t0, 2)})
        write_json(out_dir / "history.json", history)
        torch.save({
            "model": net.state_dict(),
            "optimizer": opt.state_dict(),
            "epoch": ep,
            "step": step,
            "epochs": epochs,
            "init_sha": init_sha,
            "history": history,
            "elapsed_seconds": elapsed_now,
        }, str(last_path))
        print(
            f"[Bcam-deg-rgbs50] ep {ep:02d}/{epochs} | loss={ep_loss:.4f} | lr={lr_now:.6f} "
            f"| ep_s={time.time() - ep_t0:.1f}s | total_s={elapsed_now:.1f}s",
            flush=True,
        )

    net.eval()
    if ckpt_path.is_file() and start_ep > epochs and not args.force:
        print(f"[Bcam-deg] Reusing already-exported {ckpt_path}", flush=True)
        net, _ = load_detector(ckpt_path, device)
        net.eval()
    else:
        export_detector(net, ckpt_path, {
            "role": "optical", "scale": "m", "deg_aug": True, "deg_res": "640x360",
            "epochs": epochs, "warm_start": str(cam_init_path), "warm_start_sha256": init_sha,
            "lr_max": args.cam_lr_max, "lr_min": args.cam_lr_min,
            "updates": step, "train_frames": len(ds),
        })
    eval_levels = ("d0", "d2", "d4", "cast", "ood_d5_veil", "ood_marine_snow")
    levels = evaluate_camera_levels(net, val_cam_rows, val_mmap, val_s2i, classes, device, eval_levels)
    total_elapsed = elapsed_prev + (time.time() - t0)
    status = {
        "arm": "bcam-deg-rgbs50",
        "status": "completed",
        "epochs": epochs,
        "updates": step,
        "total_steps": total_steps,
        "train_frames": len(ds),
        "val_frames": len(val_cam_rows),
        "warm_start": str(cam_init_path),
        "warm_start_sha256": init_sha,
        "raw_ckpt": str(ckpt_path),
        "raw_sha256": file_sha(ckpt_path),
        "elapsed_seconds": round(total_elapsed, 2),
        "levels": levels,
        "val_history": {str(epochs): {"levels": levels}},
        "test_content_read": False,
        "new_test_read": False,
    }
    write_json(status_path, status)
    write_json(out_dir / "progress.json", {
        "arm": "bcam-deg-rgbs50", "state": "completed", "epoch": epochs, "epochs": epochs,
        "step": step, "total_steps": total_steps, "updated_at": time.time(),
    })
    print("Bcam-deg-rgbs50 DONE!", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: 5-point mathematical selftest (+ cached-forward equivalence == 0.0)
# ---------------------------------------------------------------------------

def cmd_selftest(args: argparse.Namespace) -> None:
    classes = check_freeze()
    device = torch.device("cuda:0")
    cam_ckpt = Path(args.cam_ckpt) if args.cam_ckpt else (OUT_ROOT / "bcam-deg-rgbs50" / f"raw_epoch_{args.cam_epochs}.pt")
    son_ckpt = RGBS50_RUNS / "A0-s11/sonar.pt"
    assert cam_ckpt.is_file(), f"Missing {cam_ckpt}"
    assert son_ckpt.is_file(), f"Missing {son_ckpt}"

    son_sha_before = file_sha(son_ckpt)
    cam_sha_before = file_sha(cam_ckpt)

    model = RGBS50LiteModel(classes, *BETA).to(device)
    model.load_branches(son_ckpt, cam_ckpt)
    params = model.configure_trainable()
    model.set_train_modes()

    val_rows = load_paired_rows("val")
    dual_row = next(r for r in val_rows if r["cam_valid"])
    son_only_row = next(r for r in val_rows if not r["cam_valid"])

    son_pix, (sw, sh), (snw, snh) = resize_fit_bgr(decode_bgr(DATA_DIR / dual_row["sonar"]["image"]), 640)
    son_x = pad_canvas_tensor(son_pix, 640).unsqueeze(0).to(device)
    cam_pix, _, (cnw, cnh) = resize_fit_bgr(decode_bgr(DATA_DIR / dual_row["optical"]["image"]), 640)
    cam_deg, iqm_np = apply_optical_level_640(cam_pix, dual_row["sample_id"], "d0", dseed=0)
    cam_x = pad_canvas_tensor(cam_deg, 640).unsqueeze(0).to(device)
    iqm_x = torch.from_numpy(iqm_np).unsqueeze(0).to(device)
    hw = [(cnh, cnw)]

    # Real sonar-only sample check
    son2_pix, _, _ = resize_fit_bgr(decode_bgr(DATA_DIR / son_only_row["sonar"]["image"]), 640)
    son2_x = pad_canvas_tensor(son2_pix, 640).unsqueeze(0).to(device)

    with torch.no_grad():
        raw_out = model.forward_detailed(son_x, None, iqm_x, hw)["raw_head_outs"]
        dinf_res = model.forward_detailed(
            son_x, cam_x * 0.0, torch.zeros_like(iqm_x), hw, camera_valid=torch.tensor([True], device=device)
        )
        vcam0_res = model.forward_detailed(
            son_x, cam_x, iqm_x, hw, camera_valid=torch.tensor([False], device=device)
        )
        son2_raw = model.forward_detailed(son2_x, None, torch.zeros_like(iqm_x), [(360, 640)])["raw_head_outs"]
        son2_res = model.forward_detailed(
            son2_x, cam_x, iqm_x, hw, camera_valid=torch.tensor([False], device=device)
        )

        dinf_diff = max((a - b).abs().max().item() for l1, l2 in zip(raw_out, dinf_res["fused_outs"]) for a, b in zip(l1, l2))
        vcam0_diff = max((a - b).abs().max().item() for l1, l2 in zip(raw_out, vcam0_res["fused_outs"]) for a, b in zip(l1, l2))
        son_only_diff = max((a - b).abs().max().item() for l1, l2 in zip(son2_raw, son2_res["fused_outs"]) for a, b in zip(l1, l2))
        dinf_gate = float(dinf_res["gate"].abs().max().item())
        vcam0_gate = float(vcam0_res["gate"].abs().max().item())
        son_only_gate = float(son2_res["gate"].abs().max().item())

        # Random noise rejection check (at 640x360)
        rng = np.random.default_rng(0)
        noise_bgr = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
        noise_t = pad_canvas_tensor(noise_bgr, 640).unsqueeze(0).to(device)
        noise_iqm = torch.from_numpy(compute_physical_iqm_vec(noise_bgr)).float().unsqueeze(0).to(device)
        noise_res = model.forward_detailed(son_x, noise_t, noise_iqm, [(360, 640)], camera_valid=torch.tensor([True], device=device))
        noise_gate = float(noise_res["gate"].max().item())
        noise_diff = max((a - b).abs().max().item() for l1, l2 in zip(raw_out, noise_res["fused_outs"]) for a, b in zip(l1, l2))

        # Active fusion check: Delta Box == 0, Delta Obj == 0, Delta Cls > 0
        act_res = model.forward_detailed(son_x, cam_x, iqm_x, hw, camera_valid=torch.tensor([True], device=device))
        act_out = act_res["fused_outs"]
        cls_diff = max((a - b).abs().max().item() for a, b in zip(raw_out[0], act_out[0]))
        box_diff = max((a - b).abs().max().item() for a, b in zip(raw_out[1], act_out[1]))
        obj_diff = max((a - b).abs().max().item() for a, b in zip(raw_out[2], act_out[2]))

        # Exact cached-forward equivalence check (max_diff == 0.0)
        cam_feats = model.camera.neck(model.camera.backbone(cam_x))
        cam_cls, _, cam_obj = model.camera.head(cam_feats)
        cam_evid, cam_conf = summarize_camera_head(cam_cls, cam_obj, hw)
        cam_stats = pool_neck_stats(cam_feats)
        cam_max = cam_x.amax(dim=(1, 2, 3))
        cached_res = model.forward_from_cached(
            raw_out[0], raw_out[1], raw_out[2],
            cam_stats, cam_evid, cam_conf, iqm_x,
            torch.tensor([True], device=device), cam_max,
        )
        cached_cls_diff = max((a - b).abs().max().item() for a, b in zip(act_out[0], cached_res["fused_outs"][0]))
        cached_gate_diff = float((act_res["gate"] - cached_res["gate"]).abs().max().item())
        cached_gvis_diff = float((act_res["gate_vis"] - cached_res["gate_vis"]).abs().max().item())

    # Gradient check (non-zero finite grads on dqe & cls_gate; zero/None grads on frozen sonar & camera)
    c2i = {c: i for i, c in enumerate(classes)}
    boxes, labels = [], []
    for obj in dual_row["sonar"]["objects"]:
        x1, y1, x2, y2 = obj["xyxy"]
        boxes.append([x1 * snw / sw, y1 * snh / sh, x2 * snw / sw, y2 * snh / sh])
        labels.append(c2i[obj["category"]])
    gts = [InstanceData(bboxes=torch.tensor(boxes, dtype=torch.float32, device=device), labels=torch.tensor(labels, dtype=torch.long, device=device))]
    metas = [dict(img_shape=son_x.shape[-2:])]
    out = model.forward_detailed(son_x, cam_x, iqm_x, hw, camera_valid=torch.tensor([True], device=device))
    losses = model.sonar.head.loss_by_feat(*out["fused_outs"], gts, metas)
    loss = losses["loss_cls"] + 0.5 * F.smooth_l1_loss(out["gate_vis"], torch.tensor([1.0], device=device))
    loss.backward()
    dqe_gnorm = float(sum(p.grad.norm().item() ** 2 for p in model.dqe.parameters() if p.grad is not None) ** 0.5)
    gate_gnorm = float(sum(p.grad.norm().item() ** 2 for p in model.cls_gate.parameters() if p.grad is not None) ** 0.5)
    son_has_grad = any(p.grad is not None for p in model.sonar.parameters())
    cam_has_grad = any(p.grad is not None for p in model.camera.parameters())

    passed = (
        dinf_diff == 0.0 and vcam0_diff == 0.0 and son_only_diff == 0.0
        and dinf_gate == 0.0 and vcam0_gate == 0.0 and son_only_gate == 0.0
        and noise_gate < 0.02 and noise_diff == 0.0
        and box_diff == 0.0 and obj_diff == 0.0 and cls_diff > 0.0
        and cached_cls_diff == 0.0 and cached_gate_diff == 0.0 and cached_gvis_diff == 0.0
        and dqe_gnorm > 0.0 and gate_gnorm > 0.0
        and (not son_has_grad) and (not cam_has_grad)
        and file_sha(son_ckpt) == son_sha_before and file_sha(cam_ckpt) == cam_sha_before
    )
    report = {
        "trainable_params": sum(p.numel() for p in params),
        "val6518_dual_verified": 3945,
        "val6518_sonar_only_verified": 2573,
        "cam_ckpt": str(cam_ckpt),
        "cam_sha256": cam_sha_before,
        "son_ckpt": str(son_ckpt),
        "son_sha256": son_sha_before,
        "dinf_max_diff": dinf_diff,
        "dinf_max_gate": dinf_gate,
        "vcam0_max_diff": vcam0_diff,
        "vcam0_max_gate": vcam0_gate,
        "real_sonar_only_max_diff": son_only_diff,
        "real_sonar_only_max_gate": son_only_gate,
        "noise_gate_eff": noise_gate,
        "noise_diff": noise_diff,
        "active_cls_diff": cls_diff,
        "active_bbox_diff": box_diff,
        "active_obj_diff": obj_diff,
        "cached_cls_max_diff": cached_cls_diff,
        "cached_gate_max_diff": cached_gate_diff,
        "cached_gate_vis_max_diff": cached_gvis_diff,
        "dqe_grad_norm": dqe_gnorm,
        "gate_grad_norm": gate_gnorm,
        "sonar_has_grad": son_has_grad,
        "camera_has_grad": cam_has_grad,
        "test_content_read": False,
        "passed": passed,
    }
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(OUT_ROOT / "selftest.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise RuntimeError("RGBS50 Lite selftest FAILED")


# ---------------------------------------------------------------------------
# Stage 3: Fast exact sonar-head pre-extraction & 3-seed DA-BLOG training
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_sonar_heads_to_ram(
    sonar: LitterDetector,
    rows: Sequence[Dict[str, Any]],
    son_bytes: Dict[str, bytes],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Extract frozen sonar (cls, bbox, obj) per FPN level into CPU float32 RAM."""
    sonar.eval()
    n = len(rows)
    t0 = time.time()
    cls_buf = [
        torch.empty(n, len(sonar.classes), s, s, dtype=torch.float32) for s in (80, 40, 20)
    ]
    box_buf = [
        torch.empty(n, 4, s, s, dtype=torch.float32) for s in (80, 40, 20)
    ]
    obj_buf = [
        torch.empty(n, 1, s, s, dtype=torch.float32) for s in (80, 40, 20)
    ]
    orig_wh: List[Tuple[int, int]] = []
    res_wh: List[Tuple[int, int]] = []

    for st in range(0, n, batch_size):
        ed = min(st + batch_size, n)
        imgs_t = []
        for j in range(st, ed):
            pix, owh, rwh = resize_fit_bgr(decode_sonar_cached(rows[j]["sonar"]["image"], son_bytes), 640)
            imgs_t.append(pad_canvas_tensor(pix, 640))
            orig_wh.append(owh)
            res_wh.append(rwh)
        x = torch.stack(imgs_t).to(device)
        feats = sonar.neck(sonar.backbone(x))
        cs, bx, ob = sonar.head(feats)
        for l in range(3):
            cls_buf[l][st:ed] = cs[l].cpu()
            box_buf[l][st:ed] = bx[l].cpu()
            obj_buf[l][st:ed] = ob[l].cpu()

    print(f"  [SonCache] Extracted {n} frozen sonar head triples in {time.time() - t0:.1f}s", flush=True)
    return {"cls": cls_buf, "bbox": box_buf, "obj": obj_buf, "orig_wh": orig_wh, "res_wh": res_wh}


@torch.no_grad()
def evaluate_lite_val6518_cached(
    model: RGBS50LiteModel,
    val_rows: Sequence[Dict[str, Any]],
    val_son_heads: Dict[str, Any],
    val_cam_cache: Dict[str, Dict[str, torch.Tensor]],
    val_cam_s2i: Dict[str, int],
    classes: Tuple[str, ...],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Evaluate all 10 levels on Val6518 (full 6518 / dual 3945 / sonar_only 2573) using exact caches."""
    model.eval()
    c2i = {c: i + 1 for i, c in enumerate(classes)}
    n = len(val_rows)
    dual_idx_list = [val_cam_s2i[r["sample_id"]] if r["cam_valid"] else -1 for r in val_rows]
    cam_valid_all = torch.tensor([r["cam_valid"] for r in val_rows], dtype=torch.bool)
    cfg = make_eval_cfg(model.sonar.head, device)
    metas_batch = [dict(img_shape=(640, 640), scale_factor=(1.0, 1.0)) for _ in range(batch_size)]

    # Prebuild static GT dicts once
    gt_all = {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": c} for i, c in enumerate(classes)]}
    gt_dual = {"images": [], "annotations": [], "categories": gt_all["categories"]}
    gt_son = {"images": [], "annotations": [], "categories": gt_all["categories"]}
    ann_id = 0
    for idx in range(n):
        img_id = idx + 1
        w, h = val_son_heads["orig_wh"][idx]
        is_dual = val_rows[idx]["cam_valid"]
        im_e = {"id": img_id, "width": w, "height": h}
        gt_all["images"].append(im_e)
        (gt_dual if is_dual else gt_son)["images"].append(im_e)
        for obj in val_rows[idx]["sonar"]["objects"]:
            ann_id += 1
            x1, y1, x2, y2 = obj["xyxy"]
            ann = {
                "id": ann_id, "image_id": img_id, "category_id": c2i[obj["category"]],
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
            }
            gt_all["annotations"].append(ann)
            (gt_dual if is_dual else gt_son)["annotations"].append(ann)

    levels_out: Dict[str, Any] = {}
    for level in ALL_10_LEVELS:
        t_lv = time.time()
        cc = val_cam_cache[level]
        preds_all, preds_dual, preds_son = [], [], []
        gates_dual, gates_son = [], []

        for st in range(0, n, batch_size):
            ed = min(st + batch_size, n)
            B = ed - st
            sc = [val_son_heads["cls"][l][st:ed].to(device) for l in range(3)]
            sb = [val_son_heads["bbox"][l][st:ed].to(device) for l in range(3)]
            so = [val_son_heads["obj"][l][st:ed].to(device) for l in range(3)]
            cval = cam_valid_all[st:ed].to(device)

            c_stats = torch.zeros(B, model.camera.channels * 2 * 3, device=device)
            c_evid = torch.zeros(B, len(classes), device=device)
            c_conf = torch.zeros(B, 4, device=device)
            c_iqm = torch.zeros(B, 6, device=device)
            c_max = torch.zeros(B, device=device)
            valid_pos = [k for k in range(B) if dual_idx_list[st + k] >= 0]
            if valid_pos:
                src_i = [dual_idx_list[st + k] for k in valid_pos]
                vp_t = torch.tensor(valid_pos, dtype=torch.long, device=device)
                c_stats[vp_t] = cc["stats"][src_i].to(device)
                c_evid[vp_t] = cc["evid"][src_i].to(device)
                c_conf[vp_t] = cc["conf"][src_i].to(device)
                c_iqm[vp_t] = cc["iqm"][src_i].to(device)
                c_max[vp_t] = cc["img_max"][src_i].to(device)

            out = model.forward_from_cached(sc, sb, so, c_stats, c_evid, c_conf, c_iqm, cval, c_max)
            g_list = out["gate"].tolist()
            results = model.sonar.head.predict_by_feat(
                *out["fused_outs"], batch_img_metas=metas_batch[:B], cfg=cfg, with_nms=True
            )
            preds_b = [x[x.scores.argsort(descending=True)[:cfg.max_per_img]] for x in results]

            for k, (pred, g) in enumerate(zip(preds_b, g_list)):
                idx = st + k
                img_id = idx + 1
                is_dual = val_rows[idx]["cam_valid"]
                (gates_dual if is_dual else gates_son).append(g)
                v = View(
                    image=None, boxes=None, labels=None, ids=(),
                    original_wh=val_son_heads["orig_wh"][idx],
                    resized_wh=val_son_heads["res_wh"][idx],
                )
                for box, label, score in zip(original_boxes(pred.bboxes, v), pred.labels.tolist(), pred.scores.tolist()):
                    if box[2] > 0 and box[3] > 0:
                        p = {"image_id": img_id, "category_id": label + 1, "bbox": box, "score": score}
                        preds_all.append(p)
                        (preds_dual if is_dual else preds_son).append(p)

        ev_all = coco_eval_preds(gt_all, preds_all, classes)
        ev_dual = coco_eval_preds(gt_dual, preds_dual, classes)
        ev_son = coco_eval_preds(gt_son, preds_son, classes)
        max_g_son = float(np.max(gates_son)) if gates_son else 0.0
        assert max_g_son == 0.0, f"Non-zero gate on sonar-only frames at {level}: {max_g_son}"

        levels_out[level] = {
            "full": ev_all,
            "dual": ev_dual,
            "sonar_only": ev_son,
            "mean_gate_dual": float(np.mean(gates_dual)) if gates_dual else 0.0,
            "max_gate_dual": float(np.max(gates_dual)) if gates_dual else 0.0,
            "max_gate_sonar_only": max_g_son,
        }
        print(
            f"  [Val6518 {level:15s}] full={ev_all['AP50']*100:5.2f}%/{ev_all['mAP']*100:5.2f}% | "
            f"dual={ev_dual['AP50']*100:5.2f}%/{ev_dual['mAP']*100:5.2f}% (g={levels_out[level]['mean_gate_dual']:.4f}) | "
            f"son_only={ev_son['AP50']*100:5.2f}% (max_g={max_g_son:.1f}) [{time.time()-t_lv:.1f}s]",
            flush=True,
        )
    return levels_out


def cmd_train_lite(args: argparse.Namespace) -> None:
    classes = check_freeze()
    selftest_path = OUT_ROOT / "selftest.json"
    assert selftest_path.is_file(), f"Missing {selftest_path}"
    selftest = json.loads(selftest_path.read_text())
    if not selftest.get("passed"):
        raise RuntimeError("Missing passed RGBS50 selftest")

    device = torch.device("cuda:0")
    cam_ckpt = Path(args.cam_ckpt) if args.cam_ckpt else (OUT_ROOT / "bcam-deg-rgbs50" / f"raw_epoch_{args.cam_epochs}.pt")
    cam_sha = file_sha(cam_ckpt)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    epochs = int(args.epochs)
    cache_dir = Path(args.cache_dir)

    # Load manifests & build shared frozen camera summary caches ONCE across all 3 seeds
    train_rows = load_paired_rows("train")
    train_dual_rows = [r for r in train_rows if r["cam_valid"]]
    assert len(train_dual_rows) == 11107
    val_rows = load_paired_rows("val")
    train_cam_rows = load_camera_rows("train")
    val_cam_rows = load_camera_rows("val")

    train_cam_mmap, train_cam_s2i = ensure_optical_640_memmap("train", train_cam_rows, cache_dir)
    val_cam_mmap, val_cam_s2i = ensure_optical_640_memmap("val", val_cam_rows, cache_dir)

    cam_net, _ = load_detector(cam_ckpt, "cpu")
    cam_net = cam_net.to(device).eval()
    train_cam_cache = extract_camera_summary_cache(
        cam_net, train_cam_rows, train_cam_mmap, train_cam_s2i,
        TRAIN_DUAL_NON_DINF_LEVELS, device, cache_dir / "train_cam_summary.pt",
        random_seed_per_level=True, batch_size=32,
    )
    val_cam_cache = extract_camera_summary_cache(
        cam_net, val_cam_rows, val_cam_mmap, val_cam_s2i,
        ALL_10_LEVELS, device, cache_dir / "val_cam_summary_10lv.pt",
        random_seed_per_level=False, batch_size=32,
    )
    del cam_net
    torch.cuda.empty_cache()

    # Preload sonar JPEG bytes once (1.25 GB train + ~0.4 GB val)
    train_dual_son_bytes = preload_sonar_bytes(train_dual_rows)
    val_son_bytes = preload_sonar_bytes(val_rows)

    c2i = {c: i for i, c in enumerate(classes)}
    train_dual_cam_idx = [train_cam_s2i[r["sample_id"]] for r in train_dual_rows]
    # Note: we train DA-BLOG on the 11,107 dual-visible frames using exact UXO TRAIN_P25_LEVELS
    # (which includes 8% dinf & 8% noise_fail). Sonar-only frames have exact zero gradient in both loss_cls and loss_dqe.
    per_seed_statuses: Dict[str, Any] = {}

    for seed in seeds:
        out_dir = OUT_ROOT / f"a0-lite-s{seed}"
        status_path = out_dir / "status.json"
        if status_path.is_file() and not args.force:
            print(f"[RGBS50-Lite s{seed}] Already completed: {status_path}", flush=True)
            per_seed_statuses[str(seed)] = json.loads(status_path.read_text())
            continue

        set_seed(seed)
        out_dir.mkdir(parents=True, exist_ok=True)
        son_ckpt = RGBS50_RUNS / f"A0-s{seed}/sonar.pt"
        son_sha = file_sha(son_ckpt)
        print(f"\n=== [RGBS50-Lite s{seed}] Initializing from A0-s{seed} ===", flush=True)

        model = RGBS50LiteModel(classes, *BETA).to(device)
        model.load_branches(son_ckpt, cam_ckpt)
        params = model.configure_trainable()
        assert sum(p.numel() for p in params) > 50000

        # Extract frozen A0-s{seed} train sonar heads into RAM (exact float32, freed before val!)
        tr_son = extract_sonar_heads_to_ram(model.sonar, train_dual_rows, train_dual_son_bytes, device, batch_size=32)

        # Precompute letterboxed sonar GT targets for the 11,107 dual frames
        tr_gts: List[InstanceData] = []
        for idx, r in enumerate(train_dual_rows):
            sw, sh = tr_son["orig_wh"][idx]
            snw, snh = tr_son["res_wh"][idx]
            boxes, labels = [], []
            for obj in r["sonar"]["objects"]:
                x1, y1, x2, y2 = obj["xyxy"]
                boxes.append([x1 * snw / sw, y1 * snh / sh, x2 * snw / sw, y2 * snh / sh])
                labels.append(c2i[obj["category"]])
            tr_gts.append(InstanceData(
                bboxes=torch.tensor(boxes, dtype=torch.float32, device=device),
                labels=torch.tensor(labels, dtype=torch.long, device=device),
            ))

        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-3)
        batch_size = 8
        n_tr = len(train_dual_rows)
        steps_per_ep = math.ceil(n_tr / batch_size)
        total_steps = epochs * steps_per_ep
        step = 0
        t0 = time.time()
        history: List[Dict[str, Any]] = []
        last_path = out_dir / "last.pt"
        start_ep = 1
        if last_path.is_file() and not args.force:
            ck = torch.load(str(last_path), map_location="cpu", weights_only=False)
            if ck.get("sonar_sha") == son_sha and ck.get("camera_sha") == cam_sha and ck.get("epochs") == epochs:
                model.dqe.load_state_dict(ck["dqe"])
                model.cls_gate.load_state_dict(ck["cls_gate"])
                opt.load_state_dict(ck["optimizer"])
                start_ep = int(ck["epoch"]) + 1
                step = int(ck["step"])
                history = list(ck.get("history", []))
                print(f"[RGBS50-Lite s{seed}] Resumed from epoch {ck['epoch']}", flush=True)

        metas_all = [dict(img_shape=(640, 640)) for _ in range(batch_size)]
        for ep in range(start_ep, epochs + 1):
            ep_t0 = time.time()
            model.set_train_modes()
            rng = random.Random(seed * 1000 + ep)
            order = list(range(n_tr))
            rng.shuffle(order)

            cls_sum = dqe_sum = 0.0
            n_b = 0
            for b_st in range(0, n_tr, batch_size):
                idxs = order[b_st : b_st + batch_size]
                B = len(idxs)
                lr_now = cosine_lr(step, total_steps, args.lr, args.lr * 0.05)
                opt.param_groups[0]["lr"] = lr_now

                sc = [tr_son["cls"][l][idxs].to(device) for l in range(3)]
                sb = [tr_son["bbox"][l][idxs].to(device) for l in range(3)]
                so = [tr_son["obj"][l][idxs].to(device) for l in range(3)]

                c_stats = torch.zeros(B, model.camera.channels * 2 * 3, device=device)
                c_evid = torch.zeros(B, len(classes), device=device)
                c_conf = torch.zeros(B, 4, device=device)
                c_iqm = torch.zeros(B, 6, device=device)
                c_max = torch.zeros(B, device=device)
                c_valid = torch.zeros(B, device=device)
                dqe_tgt = torch.zeros(B, device=device)
                son_drop = torch.zeros(B, device=device)

                for k, j in enumerate(idxs):
                    sid = train_dual_rows[j]["sample_id"]
                    lv = sample_weighted(det_float(f"p25-lvl:{seed}:{ep - 1}:{sid}"), TRAIN_P25_LEVELS)
                    if lv != "dinf":
                        cidx = train_dual_cam_idx[j]
                        cc = train_cam_cache[lv]
                        c_stats[k] = cc["stats"][cidx].to(device)
                        c_evid[k] = cc["evid"][cidx].to(device)
                        c_conf[k] = cc["conf"][cidx].to(device)
                        c_iqm[k] = cc["iqm"][cidx].to(device)
                        c_max[k] = cc["img_max"][cidx].to(device)
                        c_valid[k] = 1.0
                        dqe_tgt[k] = float(DQE_TARGETS.get(lv, 0.0))  # noise_fail -> 0.0
                        if lv in USABLE_CAM_LEVELS and det_float(f"p25-son-drop:{seed}:{ep - 1}:{sid}") < 0.25:
                            son_drop[k] = 1.0

                scale = 1.0 - 0.75 * son_drop
                out = model.forward_from_cached(
                    sc, sb, so, c_stats, c_evid, c_conf, c_iqm, c_valid, c_max, sonar_cls_scale=scale
                )
                gts_b = [tr_gts[j] for j in idxs]
                losses = model.sonar.head.loss_by_feat(*out["fused_outs"], gts_b, metas_all[:B])
                loss_cls = losses["loss_cls"]

                v_mask = c_valid > 0.5
                loss_dqe = F.smooth_l1_loss(out["gate_vis"][v_mask], dqe_tgt[v_mask]) if v_mask.any() else loss_cls.new_zeros(())
                loss = loss_cls + 0.5 * loss_dqe
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite DA-BLOG loss s{seed} ep{ep}: {loss}")

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
                opt.step()

                cls_sum += float(loss_cls.item())
                dqe_sum += float(loss_dqe.item())
                n_b += 1
                step += 1

            beta_v = float(model.cls_gate.current_beta().item())
            history.append({
                "epoch": ep, "step": step, "loss_cls": cls_sum / n_b, "loss_dqe": dqe_sum / n_b,
                "beta": beta_v, "lr": lr_now, "seconds": round(time.time() - ep_t0, 2),
            })
            torch.save({
                "dqe": model.dqe.state_dict(),
                "cls_gate": model.cls_gate.state_dict(),
                "optimizer": opt.state_dict(),
                "epoch": ep, "step": step, "epochs": epochs,
                "sonar_sha": son_sha, "camera_sha": cam_sha,
                "history": history,
            }, str(last_path))
            write_json(out_dir / "history.json", history)
            write_json(out_dir / "progress.json", {
                "arm": f"rgbs50-a0-lite-s{seed}", "state": "training",
                "epoch": ep, "epochs": epochs, "step": step, "total_steps": total_steps,
                "beta": beta_v, "updated_at": time.time(),
            })
            print(
                f"[RGBS50-Lite s{seed}] ep {ep:02d}/{epochs} | cls={cls_sum/n_b:.4f} "
                f"dqe={dqe_sum/n_b:.4f} beta={beta_v:.3f} | ep_s={time.time()-ep_t0:.1f}s",
                flush=True,
            )

        raw_ckpt = out_dir / f"raw_epoch_{epochs}.pt"
        torch.save({
            "dqe": model.dqe.state_dict(),
            "cls_gate": model.cls_gate.state_dict(),
            "beta": float(model.cls_gate.current_beta().item()),
            "beta_cfg": list(BETA),
            "classes": list(classes),
            "epochs": epochs,
            "updates": step,
            "seed": seed,
            "sonar_sha256": son_sha,
            "camera_sha256": cam_sha,
        }, str(raw_ckpt))

        # Free train sonar cache before extracting Val6518 heads to keep peak RAM < 6 GiB
        del tr_son, tr_gts
        torch.cuda.empty_cache()
        va_son = extract_sonar_heads_to_ram(model.sonar, val_rows, val_son_bytes, device, batch_size=32)
        levels = evaluate_lite_val6518_cached(model, val_rows, va_son, val_cam_cache, val_cam_s2i, classes, device)

        # Verify sonar-only exact 0.00 pp across all 10 levels vs dinf
        son_dinf_ap50 = levels["dinf"]["sonar_only"]["AP50"]
        son_dinf_map = levels["dinf"]["sonar_only"]["mAP"]
        for lv in ALL_10_LEVELS:
            assert levels[lv]["max_gate_sonar_only"] == 0.0
            assert abs(levels[lv]["sonar_only"]["AP50"] - son_dinf_ap50) == 0.0, (lv, "sonar_only AP50 drift!")
            assert abs(levels[lv]["sonar_only"]["mAP"] - son_dinf_map) == 0.0, (lv, "sonar_only mAP drift!")

        status = {
            "arm": f"rgbs50-a0-lite-s{seed}",
            "status": "completed",
            "seed": seed,
            "epochs": epochs,
            "updates": step,
            "total_steps": total_steps,
            "trainable_params": sum(p.numel() for p in params),
            "learned_beta": float(model.cls_gate.current_beta().item()),
            "sonar_ckpt": str(son_ckpt),
            "sonar_sha256": son_sha,
            "camera_ckpt": str(cam_ckpt),
            "camera_sha256": cam_sha,
            "raw_ckpt": str(raw_ckpt),
            "raw_sha256": file_sha(raw_ckpt),
            "elapsed_seconds": round(time.time() - t0, 2),
            "levels": levels,
            "val_history": {str(epochs): {"levels": {lv: levels[lv]["full"] for lv in ALL_10_LEVELS}}},
            "test_content_read": False,
            "new_test_read": False,
        }
        write_json(status_path, status)
        write_json(out_dir / "progress.json", {
            "arm": f"rgbs50-a0-lite-s{seed}", "state": "completed",
            "epoch": epochs, "epochs": epochs, "step": step, "total_steps": total_steps,
            "updated_at": time.time(),
        })
        per_seed_statuses[str(seed)] = status

        d0_dual = levels["d0"]["dual"]["AP50"] * 100
        di_dual = levels["dinf"]["dual"]["AP50"] * 100
        print(
            f"[RGBS50-Lite s{seed} DONE] dual d0={d0_dual:.2f}% vs dinf={di_dual:.2f}% ({d0_dual-di_dual:+.2f}pp) "
            f"| beta={status['learned_beta']:.3f} | elapsed={status['elapsed_seconds']:.1f}s",
            flush=True,
        )
        del va_son, model
        torch.cuda.empty_cache()

    # Write 3-seed summary & verify Stage B1 gate
    if len(per_seed_statuses) == 3:
        agg_levels: Dict[str, Any] = {}
        for lv in ALL_10_LEVELS:
            agg_levels[lv] = {}
            for scope in ("full", "dual", "sonar_only"):
                ap50s = [per_seed_statuses[str(s)]["levels"][lv][scope]["AP50"] * 100.0 for s in seeds]
                maps = [per_seed_statuses[str(s)]["levels"][lv][scope]["mAP"] * 100.0 for s in seeds]
                agg_levels[lv][scope] = {
                    "AP50_mean": round(float(np.mean(ap50s)), 4),
                    "AP50_sd": round(float(np.std(ap50s, ddof=1)), 4),
                    "mAP_mean": round(float(np.mean(maps)), 4),
                    "mAP_sd": round(float(np.std(maps, ddof=1)), 4),
                }
            agg_levels[lv]["mean_gate_dual"] = round(float(np.mean([per_seed_statuses[str(s)]["levels"][lv]["mean_gate_dual"] for s in seeds])), 6)
            agg_levels[lv]["max_gate_sonar_only"] = float(max(per_seed_statuses[str(s)]["levels"][lv]["max_gate_sonar_only"] for s in seeds))

        dual_deltas = [
            (per_seed_statuses[str(s)]["levels"]["d0"]["dual"]["AP50"] - per_seed_statuses[str(s)]["levels"]["dinf"]["dual"]["AP50"]) * 100.0
            for s in seeds
        ]
        full_deltas = [
            (per_seed_statuses[str(s)]["levels"]["d0"]["full"]["AP50"] - per_seed_statuses[str(s)]["levels"]["dinf"]["full"]["AP50"]) * 100.0
            for s in seeds
        ]
        ood_gates = {lv: agg_levels[lv]["mean_gate_dual"] for lv in OOD_LEVELS}
        ood_deltas = {
            lv: round(agg_levels[lv]["full"]["AP50_mean"] - agg_levels["dinf"]["full"]["AP50_mean"], 4)
            for lv in OOD_LEVELS
        }
        b1_passed = (
            float(np.mean(dual_deltas)) >= 4.0
            and sum(1 for x in dual_deltas if x > 0) == 3
            and all(agg_levels[lv]["max_gate_sonar_only"] == 0.0 for lv in ALL_10_LEVELS)
            and all(g < 0.02 for g in ood_gates.values())
            and all(d >= -0.05 for d in ood_deltas.values())
        )
        summary = {
            "protocol": "RGBS50-Wave3-DABLOG-3seed",
            "seeds": seeds,
            "val6518_counts": {"full": 6518, "dual": 3945, "sonar_only": 2573},
            "test_content_read": False,
            "dual_d0_minus_dinf_AP50_pp": {
                "mean": round(float(np.mean(dual_deltas)), 4),
                "sd": round(float(np.std(dual_deltas, ddof=1)), 4),
                "per_seed": [round(x, 4) for x in dual_deltas],
                "pos_count": sum(1 for x in dual_deltas if x > 0),
            },
            "full_d0_minus_dinf_AP50_pp": {
                "mean": round(float(np.mean(full_deltas)), 4),
                "sd": round(float(np.std(full_deltas, ddof=1)), 4),
                "per_seed": [round(x, 4) for x in full_deltas],
                "pos_count": sum(1 for x in full_deltas if x > 0),
            },
            "ood_mean_gate_dual": ood_gates,
            "ood_full_AP50_delta_vs_dinf_pp": ood_deltas,
            "levels": agg_levels,
            "b1_gate_passed": b1_passed,
        }
        write_json(OUT_ROOT / "val6518_3seed_summary.json", summary)
        print("\n=== Stage B1 Summary ===", flush=True)
        print(json.dumps({k: summary[k] for k in ("dual_d0_minus_dinf_AP50_pp", "full_d0_minus_dinf_AP50_pp", "ood_mean_gate_dual", "ood_full_AP50_delta_vs_dinf_pp", "b1_gate_passed")}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("train-cam", "selftest", "train-lite"), required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--cam-epochs", type=int, default=10)
    parser.add_argument("--cam-init", type=str, default=str(DEFAULT_CAM_INIT))
    parser.add_argument("--cam-ckpt", type=str, default=None)
    parser.add_argument("--cam-lr-max", type=float, default=2e-4)
    parser.add_argument("--cam-lr-min", type=float, default=1e-5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seeds", type=str, default="11,23,37")
    parser.add_argument("--cache-dir", type=str, default="/home/ty/.gemini/antigravity/brain/4d829df9-3bf9-4cb2-99c5-fb85fb87d2ca/scratch/rgbs50_640")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.stage == "train-cam":
        cmd_train_cam(args)
    elif args.stage == "selftest":
        cmd_selftest(args)
    elif args.stage == "train-lite":
        cmd_train_lite(args)


if __name__ == "__main__":
    main()
