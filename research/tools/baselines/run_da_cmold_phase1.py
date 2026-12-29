"""DA-CMOLD Phase 1: B0, Bcam-deg, F-Rule, F-Learn-L2, and F-Learn-Full on 6:2:2.

Strictly adheres to experiment/plans/da-cmold-phase1.md:
- Platform: frozen 6:2:2 paired release (Train2655 / Val885). Test885 is NEVER read.
- Single local GPU (RTX 5060 Ti), seed 0, fresh COCO-S backbone/neck init.
- Read-only physics degradation from VSFusionDistill/aodet/datasets/transforms/camera_degradation.py.

Subcommands:
  selftest        Unit test dinf/camera_valid=False bypass (<1e-6) + 1-batch gradient check.
  train-b0        Train 6:2:2 pure sonar YOLOX-S (+SonarMirror, 50 ep, 16,600 steps).
  train-bcam-deg  Train 6:2:2 degradation-augmented camera YOLOX-S (50 ep) + 7-level eval + logit audit.
  eval-frule      Zero-training non-DL rule baselines (Fixed/Hard/IQM/DCP) + Oracle on B0 + Bcam-deg.
  train-flearn    Train F-Learn-L2 (--mode l2) or F-Learn-Full (--mode full) + 7-level eval + gates.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import blake2b, sha256
from io import StringIO
import json
import math
import os
from pathlib import Path
import random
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
from pycocotools.cocoeval import COCOeval

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
ORIG_REPO = Path("/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill")
DATA_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
COCO_S_CKPT = ROOT / "runs/recording-repartition-5890/assets/yolox_s_coco.pth"
OUT_ROOT = ROOT / "runs/da-cmold-phase1"

sys.path.insert(0, str(ORIG_REPO))
sys.path.insert(0, str(ROOT / "tools/baselines"))
sys.path.insert(0, str(ROOT / "tools/analysis"))

from aodet.datasets.transforms.camera_degradation import degrade_camera  # noqa: E402
from da_cmold_models import (  # noqa: E402
    DACMOLDPhase1Model,
    SingleStreamYOLOX,
    compute_physical_iqm_vec,
    register_mmdet,
)

LEVELS = ("d0", "d1", "d2", "d3", "d4", "dinf", "cast")
TRAIN_CAM_LEVELS = (
    ("d0", 0.20),
    ("d1", 0.15),
    ("d2", 0.20),
    ("d3", 0.20),
    ("d4", 0.10),
    ("cast", 0.15),
)
TRAIN_FUSION_LEVELS = (
    ("d0", 0.20),
    ("cast", 0.15),
    ("d1", 0.15),
    ("d2", 0.15),
    ("d3", 0.15),
    ("d4", 0.10),
    ("dinf", 0.10),
)
DQE_TARGETS = {
    "d0": 1.00,
    "cast": 1.00,
    "d1": 0.85,
    "d2": 0.65,
    "d3": 0.30,
    "d4": 0.05,
    "dinf": 0.00,
}
FIELDS = (
    "mAP", "AP50", "AP75", "APsmall", "APmedium", "APlarge",
    "AR1", "AR10", "AR100", "ARsmall", "ARmedium", "ARlarge",
)
CLASS_NAMES = ["100lbs_aircraft_bomb", "mortar_shell", "incindiary_grenade"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def enable_determinism() -> bool:
    """Turn on deterministic kernels when UXO_DETERMINISTIC=1.

    Off by default so the stage-0/1 code path is unchanged. `warn_only=True` keeps a
    run alive when an op has no deterministic implementation; the gate compares the
    resulting weights instead of assuming the switch worked.
    """
    if os.environ.get("UXO_DETERMINISTIC") != "1":
        return False
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return True


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def det_float(tag: str) -> float:
    h = blake2b(tag.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big") / float(1 << 64)


def det_int(tag: str) -> int:
    h = blake2b(tag.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(h, "big") & 0x7FFFFFFF


def sample_weighted(u: float, spec: Sequence[Tuple[str, float]]) -> str:
    acc = 0.0
    for name, p in spec:
        acc += p
        if u < acc:
            return name
    return spec[-1][0]


def letterbox_bgr(img_bgr: np.ndarray, size: int = 640) -> Tuple[np.ndarray, float, int, int]:
    h, w = img_bgr.shape[:2]
    r = min(size / float(h), size / float(w))
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad = np.full((size, size, 3), 114, dtype=np.uint8)
    pad[:nh, :nw] = resized
    return pad, r, nh, nw


def degrade_bgr(img_bgr: np.ndarray, sample_id: str, level: str, seed: int) -> np.ndarray:
    if level == "d0":
        return img_bgr
    if level == "dinf":
        return np.zeros_like(img_bgr)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    deg_rgb = degrade_camera(rgb, sample_id=sample_id, level=level, seed=seed)
    return cv2.cvtColor(deg_rgb, cv2.COLOR_RGB2BGR)


def load_paired_records(role: str) -> List[Dict[str, Any]]:
    """Load strictly train or val 6:2:2 paired records (never test)."""
    assert role in ("train", "val"), f"forbidden split {role!r}; test is strictly untouched!"
    cam_coco = read_json(DATA_DIR / f"camera_{role}_coco.json")
    son_coco = read_json(DATA_DIR / f"sonar_{role}_coco.json")
    cam_ann = {a["image_id"]: a for a in cam_coco["annotations"]}
    son_ann = {a["image_id"]: a for a in son_coco["annotations"]}
    cam_by_id = {im["id"]: im for im in cam_coco["images"]}
    son_by_id = {im["id"]: im for im in son_coco["images"]}

    records: List[Dict[str, Any]] = []
    for im in son_coco["images"]:
        iid = im["id"]
        cim = cam_by_id[iid]
        assert cim["sample"] == im["sample"], f"sample mismatch on id={iid}"
        sa = son_ann[iid]
        ca = cam_ann[iid]
        assert sa["category_id"] == ca["category_id"]
        records.append({
            "image_id": iid,
            "sample_id": im["sample"],
            "recording": im["recording"],
            "scene": im.get("scene", ""),
            "category_id": int(sa["category_id"]),
            "label": int(sa["category_id"]) - 1,
            "sonar_path": str(DATA_DIR / im["file_name"]),
            "camera_path": str(DATA_DIR / cim["file_name"]),
            "sonar_hw": (int(im["height"]), int(im["width"])),
            "camera_hw": (int(cim["height"]), int(cim["width"])),
            "sonar_bbox_xywh": [float(v) for v in sa["bbox"]],
            "camera_bbox_xywh": [float(v) for v in ca["bbox"]],
        })
    return records


def xywh_to_xyxy(box: Sequence[float]) -> np.ndarray:
    x, y, w, h = box
    return np.array([[x, y, x + w, y + h]], dtype=np.float32)


def make_gt_instance(xyxy: np.ndarray, label: int, device: torch.device):
    from mmengine.structures import InstanceData
    inst = InstanceData()
    inst.bboxes = torch.from_numpy(xyxy).to(device=device, dtype=torch.float32)
    inst.labels = torch.tensor([label], device=device, dtype=torch.long)
    return inst


def coco_eval(gt_coco: COCO, preds: List[Dict[str, Any]], cat_ids=None) -> Dict[str, float]:
    with redirect_stdout(StringIO()):
        if preds:
            dt = gt_coco.loadRes(deepcopy(preds))
        else:
            dt = COCO()
            dt.dataset = {
                "images": gt_coco.dataset["images"],
                "categories": gt_coco.dataset["categories"],
                "annotations": [],
            }
            dt.createIndex()
        ev = COCOeval(gt_coco, dt, "bbox")
        if cat_ids is not None:
            ev.params.catIds = cat_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return dict(zip(FIELDS, [float(x) for x in ev.stats.tolist()], strict=True))


def preds_to_coco(results: Sequence[Any], image_ids: Sequence[int]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for inst, iid in zip(results, image_ids):
        bboxes = inst.bboxes.detach().cpu().numpy()
        scores = inst.scores.detach().cpu().numpy()
        labels = inst.labels.detach().cpu().numpy()
        for box, sc, lb in zip(bboxes, scores, labels):
            x1, y1, x2, y2 = [float(v) for v in box]
            out.append({
                "image_id": int(iid),
                "category_id": int(lb) + 1,
                "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                "score": float(sc),
            })
    return out


def read_bgr_cached(path: str, cache: Optional[Dict[str, bytes]]) -> np.ndarray:
    if cache is not None and path in cache:
        arr = np.frombuffer(cache[path], dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return cv2.imread(path, cv2.IMREAD_COLOR)


def preload_image_bytes(records: List[Dict[str, Any]], keys: Sequence[str]) -> Dict[str, bytes]:
    cache: Dict[str, bytes] = {}
    for rec in records:
        for k in keys:
            p = rec[k]
            if p not in cache:
                cache[p] = Path(p).read_bytes()
    return cache


class SingleModalityDataset(Dataset):
    """Dataset for B0 (sonar) or Bcam-deg (camera with physical turbidity augmentation)."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        modality: str,
        train: bool,
        seed: int = 0,
        fixed_level: str = "d0",
        use_deg_aug: bool = False,
        use_flip: bool = True,
        img_cache: Optional[Dict[str, bytes]] = None,
    ):
        self.records = records
        self.modality = modality
        self.train = train
        self.seed = seed
        self.fixed_level = fixed_level
        self.use_deg_aug = use_deg_aug
        self.use_flip = use_flip
        self.img_cache = img_cache
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        sid = rec["sample_id"]
        if self.modality == "sonar":
            bgr = read_bgr_cached(rec["sonar_path"], self.img_cache)
            xyxy = xywh_to_xyxy(rec["sonar_bbox_xywh"])
            orig_h, orig_w = bgr.shape[:2]
            level = "d0"
        else:
            bgr = read_bgr_cached(rec["camera_path"], self.img_cache)
            xyxy = xywh_to_xyxy(rec["camera_bbox_xywh"])
            orig_h, orig_w = bgr.shape[:2]
            if self.train and self.use_deg_aug:
                u = det_float(f"cam-deg-lvl:{self.seed}:{self.epoch}:{sid}")
                level = sample_weighted(u, TRAIN_CAM_LEVELS)
                dseed = det_int(f"cam-deg-seed:{self.seed}:{self.epoch}:{sid}")
            else:
                level = self.fixed_level
                dseed = 0
            bgr = degrade_bgr(bgr, sample_id=sid, level=level, seed=dseed)

        pad, r, nh, nw = letterbox_bgr(bgr, 640)
        xyxy = xyxy * r

        if self.train and self.use_flip:
            tag = f"{self.modality}-horizontal:{self.seed}:{self.epoch}:{sid}"
            flip = blake2b(tag.encode("utf-8"), digest_size=8).digest()[0] < 128
            if flip:
                pad[:nh, :nw] = pad[:nh, :nw, :][:, ::-1, :].copy()
                x1, x2 = xyxy[0, 0], xyxy[0, 2]
                xyxy[0, 0] = nw - x2
                xyxy[0, 2] = nw - x1

        tensor = torch.from_numpy(pad).permute(2, 0, 1).float()
        meta = {
            "img_shape": (nh, nw),
            "ori_shape": (orig_h, orig_w),
            "pad_shape": (640, 640),
            "scale_factor": (r, r),
            "image_id": rec["image_id"],
            "sample_id": sid,
            "level": level,
        }
        return {
            "img": tensor,
            "xyxy": xyxy,
            "label": rec["label"],
            "meta": meta,
        }


class PairedFusionDataset(Dataset):
    """Paired dataset for F-Learn training & 7-level Val885 evaluation."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        train: bool,
        seed: int = 0,
        fixed_level: str = "d0",
        add_sonar_speckle: bool = False,
        img_cache: Optional[Dict[str, bytes]] = None,
    ):
        self.records = records
        self.train = train
        self.seed = seed
        self.fixed_level = fixed_level
        self.add_sonar_speckle = add_sonar_speckle
        self.img_cache = img_cache
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        sid = rec["sample_id"]

        son_bgr = read_bgr_cached(rec["sonar_path"], self.img_cache)
        cam_bgr = read_bgr_cached(rec["camera_path"], self.img_cache)
        son_oh, son_ow = son_bgr.shape[:2]
        cam_oh, cam_ow = cam_bgr.shape[:2]
        son_xyxy = xywh_to_xyxy(rec["sonar_bbox_xywh"])

        if self.train:
            u = det_float(f"fusion-lvl:{self.seed}:{self.epoch}:{sid}")
            level = sample_weighted(u, TRAIN_FUSION_LEVELS)
            # Additional 10% camera_valid=False drop -> total 20% zero-camera rate
            cam_valid = not (level == "dinf" or det_float(f"fusion-drop:{self.seed}:{self.epoch}:{sid}") < 0.111)
            if not cam_valid:
                level = "dinf"
            dseed = det_int(f"fusion-dseed:{self.seed}:{self.epoch}:{sid}")
        else:
            level = self.fixed_level
            cam_valid = (level != "dinf")
            dseed = 0

        cam_deg = degrade_bgr(cam_bgr, sample_id=sid, level=level, seed=dseed)
        iqm_vec = compute_physical_iqm_vec(cam_deg) if cam_valid else np.zeros(6, dtype=np.float32)

        # Symmetric sonar perturbation ONLY when camera is reliable (d0/cast/d1/d2/d3)
        son_cls_drop = 0.0
        if self.train and cam_valid and level in ("d0", "cast", "d1", "d2", "d3"):
            if det_float(f"son-drop:{self.seed}:{self.epoch}:{sid}") < 0.35:
                son_cls_drop = 1.0
                if self.add_sonar_speckle:
                    rng = np.random.default_rng(det_int(f"son-spk:{self.seed}:{self.epoch}:{sid}"))
                    noise = rng.normal(0.0, 12.0, size=son_bgr.shape).astype(np.float32)
                    son_bgr = np.clip(son_bgr.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

        son_pad, sr, snh, snw = letterbox_bgr(son_bgr, 640)
        cam_pad, cr, cnh, cnw = letterbox_bgr(cam_deg, 640)
        son_xyxy = son_xyxy * sr

        if self.train:
            # Independent horizontal flips (Global-FiLM + TADF are horizontally invariant)
            if blake2b(f"sonar-horizontal:{self.seed}:{self.epoch}:{sid}".encode(), digest_size=8).digest()[0] < 128:
                son_pad[:snh, :snw] = son_pad[:snh, :snw, :][:, ::-1, :].copy()
                x1, x2 = son_xyxy[0, 0], son_xyxy[0, 2]
                son_xyxy[0, 0] = snw - x2
                son_xyxy[0, 2] = snw - x1
            if cam_valid and blake2b(f"cam-horizontal:{self.seed}:{self.epoch}:{sid}".encode(), digest_size=8).digest()[0] < 128:
                cam_pad[:cnh, :cnw] = cam_pad[:cnh, :cnw, :][:, ::-1, :].copy()

        son_meta = {
            "img_shape": (snh, snw),
            "ori_shape": (son_oh, son_ow),
            "pad_shape": (640, 640),
            "scale_factor": (sr, sr),
            "image_id": rec["image_id"],
            "sample_id": sid,
            "level": level,
        }
        return {
            "son_img": torch.from_numpy(son_pad).permute(2, 0, 1).float(),
            "cam_img": torch.from_numpy(cam_pad).permute(2, 0, 1).float(),
            "iqm_vec": torch.from_numpy(iqm_vec).float(),
            "cam_valid_hw": (cnh, cnw),
            "cam_valid": float(cam_valid),
            "dqe_target": float(DQE_TARGETS[level]),
            "son_cls_drop": float(son_cls_drop),
            "xyxy": son_xyxy,
            "label": rec["label"],
            "son_meta": son_meta,
            "level": level,
        }


def collate_single(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "imgs": torch.stack([b["img"] for b in batch], dim=0),
        "xyxys": [b["xyxy"] for b in batch],
        "labels": [b["label"] for b in batch],
        "metas": [b["meta"] for b in batch],
    }


def collate_paired(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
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
        "levels": [b["level"] for b in batch],
    }


def build_sgd_yolox(model: nn.Module, base_lr: float = 0.00125, wd: float = 5e-4) -> torch.optim.SGD:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "bn" in name or "norm" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.SGD(
        [
            {"params": decay, "weight_decay": wd},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=base_lr,
        momentum=0.9,
        nesterov=True,
    )


def cosine_lr(step: int, total_steps: int, base_lr: float, min_lr: float) -> float:
    if total_steps <= 1:
        return base_lr
    t = min(max(step, 0), total_steps - 1) / float(total_steps - 1)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * t))


@torch.no_grad()
def evaluate_single_stream(
    model: SingleStreamYOLOX,
    records: List[Dict[str, Any]],
    gt_coco: COCO,
    modality: str,
    level: str = "d0",
    batch_size: int = 16,
    device: torch.device = torch.device("cuda"),
    *,
    workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    model.eval()
    ds = SingleModalityDataset(records, modality=modality, train=False, fixed_level=level, use_deg_aug=False, use_flip=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin_memory, collate_fn=collate_single)
    preds: List[Dict[str, Any]] = []
    for batch in dl:
        imgs = batch["imgs"].to(device, non_blocking=True)
        outs = model.predict(imgs, batch["metas"], rescale=True)
        preds.extend(preds_to_coco(outs, [m["image_id"] for m in batch["metas"]]))
    metrics = coco_eval(gt_coco, preds)
    return metrics, preds


@torch.no_grad()
def probe_camera_logits(
    model: SingleStreamYOLOX,
    records: List[Dict[str, Any]],
    level: str = "d0",
    max_imgs: int = 500,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    model.eval()
    sub = records[:max_imgs] if max_imgs else records
    ds = SingleModalityDataset(sub, modality="camera", train=False, fixed_level=level, use_deg_aug=False, use_flip=False)
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_single)
    margins12, gaps23 = [], []
    probs = {t: [] for t in (1.0, 2.0, 4.0, 6.0, 8.0)}
    ents = {t: [] for t in (1.0, 2.0, 4.0, 6.0, 8.0)}
    for batch in dl:
        imgs = batch["imgs"].to(device, non_blocking=True)
        cls_scores, _, obj_scores = model.forward_head(imgs)
        for b, m in enumerate(batch["metas"]):
            nh, nw = m["img_shape"]
            cands = []
            for cl, ob, s in zip(cls_scores, obj_scores, (8, 16, 32)):
                H, W = ob.shape[2], ob.shape[3]
                ys = (torch.arange(H, device=device) + 0.5) * s
                xs = (torch.arange(W, device=device) + 0.5) * s
                gy, gx = torch.meshgrid(ys, xs, indexing="ij")
                mask = (gy < nh) & (gx < nw)
                o = torch.sigmoid(ob[b, 0][mask])
                c = cl[b, :, mask].transpose(0, 1)
                keep = o >= 0.10
                if keep.any():
                    cands.append(c[keep])
            if not cands:
                continue
            C = torch.cat(cands, dim=0)
            sc, _ = torch.sort(C, dim=1, descending=True)
            margins12.append((sc[:, 0] - sc[:, 1]).cpu())
            gaps23.append((sc[:, 1] - sc[:, 2]).cpu())
            for t in probs:
                p = F.softmax(C / t, dim=1)
                probs[t].append(p.max(dim=1).values.cpu())
                e = -(p * torch.log(p.clamp_min(1e-12))).sum(dim=1) / math.log(3.0)
                ents[t].append(e.cpu())
    m12 = torch.cat(margins12) if margins12 else torch.zeros(1)
    g23 = torch.cat(gaps23) if gaps23 else torch.zeros(1)
    res: Dict[str, Any] = {
        "n_imgs": len(sub),
        "n_cands": int(len(m12)) if margins12 else 0,
        "top1_top2_margin_mean": float(m12.mean()),
        "top1_top2_margin_p10": float(m12.quantile(0.1)),
        "top1_top2_margin_p50": float(m12.median()),
        "top2_top3_gap_mean": float(g23.mean()),
        "taus": {},
    }
    for t in (1.0, 2.0, 4.0, 6.0, 8.0):
        pr = torch.cat(probs[t]) if probs[t] else torch.zeros(1)
        en = torch.cat(ents[t]) if ents[t] else torch.zeros(1)
        res["taus"][f"tau_{t:.1f}"] = {
            "max_p_mean": float(pr.mean()),
            "frac_ge_099": float((pr >= 0.99).float().mean()),
            "norm_ent_mean": float(en.mean()),
        }
    return res


def cmd_selftest(args) -> None:
    """Mandatory engineering pre-flight gate:
    1. Exact dinf / camera_valid=False bypass (<1e-6) for BOTH F-Learn-L2 and F-Learn-Full.
    2. 1-batch real 6:2:2 forward + backward verifying finite loss & non-zero grads on DQE, FiLM, TADF.
    """
    set_seed(0)
    device = torch.device("cuda")
    records = load_paired_records("train")[:8]
    ds = PairedFusionDataset(records, train=True, seed=0, add_sonar_speckle=True)
    dl = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_paired)
    batch = next(iter(dl))

    son_imgs = batch["son_imgs"].to(device)
    cam_imgs = batch["cam_imgs"].to(device)
    iqm_vecs = batch["iqm_vecs"].to(device)
    cam_valid_hw = batch["cam_valid_hw"]
    gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

    report: Dict[str, Any] = {}
    for mode in ("l2", "full"):
        model = DACMOLDPhase1Model(mode=mode, num_classes=3).to(device)
        # Random non-zero weights on film/tadf out layers to test true mathematical gating!
        for m in [model.tadf.out_conv] + (list(model.film.film_heads) if model.film else []):
            nn.init.normal_(m.weight, std=0.1)
            nn.init.normal_(m.bias, std=0.1)
        model.eval()
        with torch.no_grad():
            son_feats = model.sonar.extract_feat(son_imgs)
            ref_cls, ref_box, ref_obj = model.sonar.bbox_head(son_feats)

            # Test A: all-zero dinf image
            zero_cam = torch.zeros_like(cam_imgs)
            zero_iqm = torch.zeros_like(iqm_vecs)
            outs_z, g_z = model.forward_fused_outputs(son_imgs, zero_cam, zero_iqm, cam_valid_hw, camera_valid=None)
            diff_z = max(
                max((a - b).abs().max().item() for a, b in zip(outs_z[0], ref_cls)),
                max((a - b).abs().max().item() for a, b in zip(outs_z[1], ref_box)),
                max((a - b).abs().max().item() for a, b in zip(outs_z[2], ref_obj)),
            )

            # Test B: camera_valid = False with NON-ZERO camera image
            valid_false = torch.zeros(son_imgs.shape[0], device=device)
            outs_f, g_f = model.forward_fused_outputs(son_imgs, cam_imgs, iqm_vecs, cam_valid_hw, camera_valid=valid_false)
            diff_f = max(
                max((a - b).abs().max().item() for a, b in zip(outs_f[0], ref_cls)),
                max((a - b).abs().max().item() for a, b in zip(outs_f[1], ref_box)),
                max((a - b).abs().max().item() for a, b in zip(outs_f[2], ref_obj)),
            )

            assert diff_z < 1e-6 and float(g_z.abs().max()) == 0.0, f"{mode} dinf diff={diff_z}"
            assert diff_f < 1e-6 and float(g_f.abs().max()) == 0.0, f"{mode} valid=False diff={diff_f}"
            # Also verify predict_by_feat / NMS decode path end-to-end
            pred_outs, _ = model.predict(son_imgs, cam_imgs, iqm_vecs, cam_valid_hw, batch["son_metas"], rescale=True)
            assert len(pred_outs) == son_imgs.shape[0]

        # Test C: real-data forward + backward gradient flow
        model = DACMOLDPhase1Model(mode=mode, num_classes=3).to(device)
        model.sonar.init_coco_s(COCO_S_CKPT)
        model.camera.init_coco_s(COCO_S_CKPT)
        fusion_params, son_params = model.configure_trainable()
        model.train()
        model.camera.eval()
        if mode == "l2":
            model.sonar.eval()
        else:
            model.sonar.backbone.eval()

        # Force all samples valid=True for gradient smoke check
        valid_true = torch.ones(son_imgs.shape[0], device=device)
        outs, gate = model.forward_fused_outputs(
            son_imgs, cam_imgs, iqm_vecs, cam_valid_hw,
            camera_valid=valid_true,
            sonar_cls_drop_mask=torch.ones(son_imgs.shape[0], device=device),
        )
        det_losses = model.sonar.bbox_head.loss_by_feat(*outs, gts, batch["son_metas"])
        dqe_loss = F.smooth_l1_loss(gate, batch["dqe_target"].to(device))
        loss = det_losses["loss_cls"] + det_losses["loss_obj"] + (det_losses["loss_bbox"] if mode == "full" else 0.0) + 0.5 * dqe_loss
        assert torch.isfinite(loss), f"{mode} non-finite loss {loss}"
        loss.backward()

        def grad_norm(mod: nn.Module) -> float:
            sq = sum(float(p.grad.pow(2).sum().item()) for p in mod.parameters() if p.grad is not None)
            return math.sqrt(sq)

        gn_dqe = grad_norm(model.dqe)
        gn_tadf = grad_norm(model.tadf)
        gn_film = grad_norm(model.film) if model.film is not None else None
        assert gn_dqe > 0.0 and gn_tadf > 0.0, f"{mode} zero grad dqe={gn_dqe} tadf={gn_tadf}"
        if mode == "full":
            assert gn_film is not None and gn_film > 0.0, f"{mode} zero film grad"

        report[mode] = {
            "dinf_zero_max_diff": diff_z,
            "camera_valid_false_max_diff": diff_f,
            "smoke_loss": float(loss.item()),
            "grad_norm_dqe": gn_dqe,
            "grad_norm_tadf": gn_tadf,
            "grad_norm_film": gn_film,
            "trainable_fusion_params": sum(p.numel() for p in fusion_params),
            "trainable_sonar_params": sum(p.numel() for p in son_params),
            "passed": True,
        }
        print(f"[SELFTEST {mode.upper()}] PASS | dinf_diff={diff_z:.2e} valid_false_diff={diff_f:.2e} "
              f"loss={loss.item():.4f} gn_dqe={gn_dqe:.4f} gn_tadf={gn_tadf:.4f} gn_film={gn_film}")

    write_json(OUT_ROOT / "selftest.json", report)


def train_single_stream(
    modality: str,
    out_dir: Path,
    epochs: int = 50,
    batch_size: int = 8,
    seed: int = 0,
    use_deg_aug: bool = False,
    use_flip: bool = True,
) -> Path:
    set_seed(seed)
    device = torch.device("cuda")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs = load_paired_records("train")
    val_recs = load_paired_records("val")
    val_coco_path = DATA_DIR / f"{modality}_val_coco.json"
    val_coco = COCO(str(val_coco_path))

    model = SingleStreamYOLOX(num_classes=3).to(device)
    init_info = model.init_coco_s(COCO_S_CKPT)

    base_lr = 0.00125
    min_lr = 0.0000625
    opt = build_sgd_yolox(model, base_lr=base_lr, wd=5e-4)

    img_key = f"{modality}_path"
    img_cache = preload_image_bytes(train_recs, [img_key])
    ds = SingleModalityDataset(
        train_recs, modality=modality, train=True, seed=seed,
        use_deg_aug=use_deg_aug, use_flip=use_flip, img_cache=img_cache,
    )
    steps_per_epoch = math.ceil(len(ds) / batch_size)
    total_steps = epochs * steps_per_epoch

    # Resume if an earlier checkpoint exists
    start_epoch = 0
    global_step = 0
    ckpt_last = out_dir / "last_full.pth"
    val_history: Dict[str, Any] = {}
    if ckpt_last.exists():
        st = torch.load(str(ckpt_last), map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=True)
        opt.load_state_dict(st["optimizer"])
        start_epoch = int(st["epoch"])
        global_step = int(st["global_step"])
        val_history = st.get("val_history", {})
        print(f"[{modality}] Resumed from epoch {start_epoch} (step {global_step}/{total_steps})")

    t0 = time.time()
    for ep in range(start_epoch, epochs):
        ds.epoch = ep
        gen = torch.Generator()
        gen.manual_seed(seed * 1000 + ep)
        dl = DataLoader(
            ds, batch_size=batch_size, shuffle=True, num_workers=4,
            pin_memory=True, collate_fn=collate_single, generator=gen,
        )
        model.train()
        ep_loss = 0.0
        n_b = 0
        ep_t0 = time.time()
        for batch in dl:
            lr = cosine_lr(global_step, total_steps, base_lr, min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            imgs = batch["imgs"].to(device, non_blocking=True)
            gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]
            losses = model.loss(imgs, gts, batch["metas"])
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {ep+1} step {global_step}: {losses}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=35.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
            global_step += 1

        ep_sec = time.time() - ep_t0
        msg = f"[{modality}] ep {ep+1:02d}/{epochs} | loss={ep_loss/max(n_b,1):.4f} | lr={lr:.6f} | {ep_sec:.1f}s"
        if (ep + 1) % 10 == 0 or (ep + 1) == epochs:
            m_d0, preds_d0 = evaluate_single_stream(model, val_recs, val_coco, modality=modality, level="d0", device=device)
            val_history[str(ep + 1)] = {"d0": m_d0}
            msg += f" | Val885 d0 mAP={m_d0['mAP']*100:.2f}% AP50={m_d0['AP50']*100:.2f}% AP75={m_d0['AP75']*100:.2f}%"
            if modality == "camera" and use_deg_aug:
                m_d3, _ = evaluate_single_stream(model, val_recs, val_coco, modality="camera", level="d3", device=device)
                val_history[str(ep + 1)]["d3"] = m_d3
                msg += f" | d3 mAP={m_d3['mAP']*100:.2f}%"
            torch.save(
                {"epoch": ep + 1, "global_step": global_step, "model": model.state_dict(), "optimizer": opt.state_dict(), "val_history": val_history},
                str(ckpt_last),
            )
            if (ep + 1) == epochs:
                write_json(out_dir / "val885_d0_predictions.json", preds_d0)
        print(msg, flush=True)

    raw_path = out_dir / f"raw_epoch_{epochs}.pth"
    torch.save({"state_dict": model.state_dict(), "epoch": epochs, "updates": global_step}, str(raw_path))

    status: Dict[str, Any] = {
        "modality": modality,
        "epochs": epochs,
        "updates": global_step,
        "batch_size": batch_size,
        "seed": seed,
        "use_deg_aug": use_deg_aug,
        "use_flip": use_flip,
        "coco_init_ckpt": str(COCO_S_CKPT),
        "coco_init_sha256": file_sha256(COCO_S_CKPT),
        "init_info": init_info,
        "raw_ckpt": str(raw_path),
        "raw_sha256": file_sha256(raw_path),
        "elapsed_seconds": time.time() - t0,
        "gpu": torch.cuda.get_device_name(0),
        "val_history": val_history,
        "test_content_read": False,
    }

    # For Bcam-deg: full 7-level Val885 sweep + P0-1 logit softness audit
    if modality == "camera":
        sweep: Dict[str, Any] = {}
        gt_by_id = {a["image_id"]: a["category_id"] for a in val_coco.dataset["annotations"]}
        for lv in LEVELS:
            m_lv, preds_lv = evaluate_single_stream(model, val_recs, val_coco, modality="camera", level=lv, device=device)
            # Count top-1 wrong-class confident frames (>=0.25)
            top1 = {}
            for p in preds_lv:
                iid = p["image_id"]
                if iid not in top1 or p["score"] > top1[iid]["score"]:
                    top1[iid] = p
            conf_n = sum(1 for p in top1.values() if p["score"] >= 0.25)
            wrong_n = sum(1 for iid, p in top1.items() if p["score"] >= 0.25 and p["category_id"] != gt_by_id[iid])
            sweep[lv] = {
                **m_lv,
                "top1_conf_ge_025": conf_n,
                "top1_wrong_class_ge_025": wrong_n,
            }
            write_json(out_dir / f"val885_{lv}_predictions.json", preds_lv)
            print(f"[Bcam-deg Val885 {lv:4s}] mAP={m_lv['mAP']*100:5.2f}% AP50={m_lv['AP50']*100:6.2f}% "
                  f"AP75={m_lv['AP75']*100:5.2f}% | conf>=.25={conf_n:3d} wrong_cls={wrong_n:3d}", flush=True)
        status["val885_7level"] = sweep
        status["logit_softness_audit"] = {
            "train2655_d0_first500": probe_camera_logits(model, train_recs, level="d0", max_imgs=500, device=device),
            "train2655_d2_first500": probe_camera_logits(model, train_recs, level="d2", max_imgs=500, device=device),
            "val885_d0_all": probe_camera_logits(model, val_recs, level="d0", max_imgs=0, device=device),
        }
        print("[Bcam-deg Logit Audit]", json.dumps(status["logit_softness_audit"], indent=2), flush=True)

    write_json(out_dir / "status.json", status)
    return raw_path


def cmd_train_b0(args) -> None:
    train_single_stream(
        modality="sonar",
        out_dir=OUT_ROOT / "b0-sonar",
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        use_deg_aug=False,
        use_flip=True,
    )


def cmd_train_bcam_deg(args) -> None:
    train_single_stream(
        modality="camera",
        out_dir=OUT_ROOT / "bcam-deg",
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        use_deg_aug=True,
        use_flip=True,
    )


def apply_rule_rescoring(
    sonar_preds: List[Dict[str, Any]],
    cam_top1: Dict[int, Dict[str, Any]],
    weights: Dict[int, float],
    alpha: float = 0.25,
) -> List[Dict[str, Any]]:
    """Exact Phase 0 score-rescoring formula with per-frame weight w in [0, 1]."""
    out: List[Dict[str, Any]] = []
    for p in sonar_preds:
        iid = p["image_id"]
        w = weights.get(iid, 0.0)
        cp = cam_top1.get(iid)
        if cp is None or w <= 0.0:
            out.append(dict(p))
            continue
        eff_alpha = alpha * w
        c_sc = cp["score"]
        c_cat = cp["category_id"]
        if p["category_id"] == c_cat:
            new_sc = p["score"] * (1.0 + eff_alpha * c_sc)
        else:
            new_sc = p["score"] * max(0.05, 1.0 - eff_alpha * c_sc)
        q = dict(p)
        q["score"] = float(new_sc)
        out.append(q)
    return out


def cmd_eval_frule(args) -> None:
    """Zero-training fair F-Rule baseline on same-GPU B0 + Bcam-deg across 7 Val885 levels."""
    val_recs = load_paired_records("val")
    son_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))
    b0_preds = read_json(OUT_ROOT / "b0-sonar/val885_d0_predictions.json")
    b0_m = coco_eval(son_coco, b0_preds)
    print(f"[F-Rule] Same-GPU B0 Val885: mAP={b0_m['mAP']*100:.2f}% AP50={b0_m['AP50']*100:.2f}% AP75={b0_m['AP75']*100:.2f}%")

    # Compute exact Phase 0 classical IQM stats on deterministic 7-level Val885 images
    from run_da_cmold_phase0 import compute_iqm  # reuse exact Phase 0 IQM formula
    iqm_by_lv: Dict[str, Dict[int, Dict[str, float]]] = {lv: {} for lv in LEVELS}
    for rec in val_recs:
        bgr = cv2.imread(rec["camera_path"], cv2.IMREAD_COLOR)
        iid = rec["image_id"]
        sid = rec["sample_id"]
        for lv in LEVELS:
            deg = degrade_bgr(bgr, sample_id=sid, level=lv, seed=0)
            iqm_by_lv[lv][iid] = compute_iqm(deg) if lv != "dinf" else {"lap_var": 0.0, "avg_grad": 0.0, "rms_contrast": 0.0, "dcp_trans": 0.0}

    # Calibrate medians on Val d0 (identical to P0-3 protocol)
    ref_lap = float(np.median([v["lap_var"] for v in iqm_by_lv["d0"].values()]))
    ref_grad = float(np.median([v["avg_grad"] for v in iqm_by_lv["d0"].values()]))
    ref_rms = float(np.median([v["rms_contrast"] for v in iqm_by_lv["d0"].values()]))

    gt_by_id = {a["image_id"]: a["category_id"] for a in son_coco.dataset["annotations"]}

    rules = ("Rule-Fixed", "Rule-Hard", "Rule-IQM", "Rule-DCP", "Oracle-Cls")
    results: Dict[str, Any] = {"b0": b0_m, "rules": {r: {} for r in rules}}
    for lv in LEVELS:
        cam_preds = read_json(OUT_ROOT / f"bcam-deg/val885_{lv}_predictions.json")
        cam_top1: Dict[int, Dict[str, Any]] = {}
        for p in cam_preds:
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

        for rname, wmap in (("Rule-Fixed", w_fixed), ("Rule-Hard", w_hard), ("Rule-IQM", w_iqm), ("Rule-DCP", w_dcp)):
            fused = apply_rule_rescoring(b0_preds, cam_top1, wmap, alpha=0.25)
            m = coco_eval(son_coco, fused)
            results["rules"][rname][lv] = {**m, "mean_w": float(np.mean(list(wmap.values())))}

        # Oracle class-only rescoring upper bound on B0 boxes
        oracle_cam = {iid: {"category_id": cat, "score": 1.0} for iid, cat in gt_by_id.items()}
        oracle_fused = apply_rule_rescoring(b0_preds, oracle_cam, {iid: 1.0 for iid in gt_by_id}, alpha=0.60)
        results["rules"]["Oracle-Cls"][lv] = coco_eval(son_coco, oracle_fused)

    # Summarize means
    summary = {}
    for rname in rules:
        m_all = float(np.mean([results["rules"][rname][lv]["mAP"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")]))
        m_mid = float(np.mean([results["rules"][rname][lv]["mAP"] for lv in ("d1", "d2", "d3")]))
        summary[rname] = {"mean_d0_dinf": m_all, "mean_d1_d3": m_mid}
        print(f"[F-Rule {rname:10s}] d0={results['rules'][rname]['d0']['mAP']*100:5.2f}% "
              f"d1={results['rules'][rname]['d1']['mAP']*100:5.2f}% d2={results['rules'][rname]['d2']['mAP']*100:5.2f}% "
              f"d3={results['rules'][rname]['d3']['mAP']*100:5.2f}% d4={results['rules'][rname]['d4']['mAP']*100:5.2f}% "
              f"dinf={results['rules'][rname]['dinf']['mAP']*100:5.2f}% cast={results['rules'][rname]['cast']['mAP']*100:5.2f}% | "
              f"avg(d0:dinf)={m_all*100:5.2f}% avg(d1:d3)={m_mid*100:5.2f}%")
    results["summary"] = summary
    write_json(OUT_ROOT / "f-rule/summary.json", results)


@torch.no_grad()
def evaluate_flearn_7levels(
    model: DACMOLDPhase1Model,
    val_recs: List[Dict[str, Any]],
    son_coco: COCO,
    device: torch.device,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    model.eval()
    sweep: Dict[str, Any] = {}
    for lv in LEVELS:
        ds = PairedFusionDataset(val_recs, train=False, fixed_level=lv, add_sonar_speckle=False)
        dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_paired)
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
        print(f"  [Val885 {lv:4s}] mAP={m['mAP']*100:5.2f}% AP50={m['AP50']*100:6.2f}% AP75={m['AP75']*100:5.2f}% "
              f"| g_cam={sweep[lv]['gate_mean']:.4f} ± {sweep[lv]['gate_std']:.4f}", flush=True)

    # Gate checks & summary
    g_seq = [sweep[lv]["gate_mean"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")]
    strict_mono = all(g_seq[i] > g_seq[i + 1] for i in range(len(g_seq) - 1))
    cast_diff = abs(sweep["cast"]["gate_mean"] - sweep["d0"]["gate_mean"])
    mean_all = float(np.mean([sweep[lv]["mAP"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")]))
    mean_mid = float(np.mean([sweep[lv]["mAP"] for lv in ("d1", "d2", "d3")]))
    return {
        "levels": sweep,
        "summary": {
            "mean_d0_dinf": mean_all,
            "mean_d1_d3": mean_mid,
            "activity_d0_minus_dinf": sweep["d0"]["mAP"] - sweep["dinf"]["mAP"],
            "gate_strict_monotonic": strict_mono,
            "gate_cast_abs_diff": cast_diff,
            "gate_dinf_mean": sweep["dinf"]["gate_mean"],
        },
    }


@torch.no_grad()
def benchmark_latency(model: DACMOLDPhase1Model, device: torch.device, n_runs: int = 100) -> Dict[str, float]:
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


def cmd_train_flearn(args) -> None:
    mode = args.mode
    set_seed(args.seed)
    device = torch.device("cuda")
    out_dir = OUT_ROOT / f"f-learn-{mode}"
    out_dir.mkdir(parents=True, exist_ok=True)

    b0_ckpt = OUT_ROOT / "b0-sonar/raw_epoch_50.pth"
    bcam_ckpt = OUT_ROOT / "bcam-deg/raw_epoch_50.pth"
    assert b0_ckpt.exists() and bcam_ckpt.exists(), "Train B0 and Bcam-deg first!"

    train_recs = load_paired_records("train")
    val_recs = load_paired_records("val")
    son_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))

    model = DACMOLDPhase1Model(mode=mode, num_classes=3).to(device)
    model.load_branches(b0_ckpt, bcam_ckpt)
    fusion_params, son_lowlr_params = model.configure_trainable()

    param_groups = [{"params": fusion_params, "lr": args.lr, "weight_decay": 1e-4}]
    if son_lowlr_params:
        param_groups.append({"params": son_lowlr_params, "lr": args.lr * 0.1, "weight_decay": 1e-4})
    opt = torch.optim.AdamW(param_groups)

    img_cache = preload_image_bytes(train_recs, ["sonar_path", "camera_path"])
    ds = PairedFusionDataset(
        train_recs, train=True, seed=args.seed,
        add_sonar_speckle=(mode == "full"), img_cache=img_cache,
    )
    epochs = args.epochs
    steps_per_epoch = math.ceil(len(ds) / args.batch_size)
    total_steps = epochs * steps_per_epoch

    t0 = time.time()
    global_step = 0
    val_hist: Dict[str, Any] = {}
    for ep in range(epochs):
        ds.epoch = ep
        gen = torch.Generator()
        gen.manual_seed(args.seed * 1000 + ep)
        dl = DataLoader(
            ds, batch_size=args.batch_size, shuffle=True, num_workers=4,
            pin_memory=True, collate_fn=collate_paired, generator=gen,
        )
        model.train()
        model.camera.eval()
        if mode == "l2":
            model.sonar.eval()
        else:
            model.sonar.backbone.eval()

        ep_det = ep_dqe = 0.0
        n_b = 0
        ep_t0 = time.time()
        for batch in dl:
            lr_now = cosine_lr(global_step, total_steps, args.lr, args.lr * 0.05)
            opt.param_groups[0]["lr"] = lr_now
            if len(opt.param_groups) > 1:
                opt.param_groups[1]["lr"] = lr_now * 0.1

            son_imgs = batch["son_imgs"].to(device, non_blocking=True)
            cam_imgs = batch["cam_imgs"].to(device, non_blocking=True)
            iqm_vecs = batch["iqm_vecs"].to(device, non_blocking=True)
            cam_valid = batch["cam_valid"].to(device, non_blocking=True)
            dqe_tgt = batch["dqe_target"].to(device, non_blocking=True)
            son_drop = batch["son_cls_drop"].to(device, non_blocking=True)
            gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

            outs, gate = model.forward_fused_outputs(
                son_imgs, cam_imgs, iqm_vecs, batch["cam_valid_hw"],
                camera_valid=cam_valid, sonar_cls_drop_mask=son_drop,
            )
            det_losses = model.sonar.bbox_head.loss_by_feat(*outs, gts, batch["son_metas"])
            loss_det = det_losses["loss_cls"] + det_losses["loss_obj"]
            if mode == "full":
                loss_det = loss_det + det_losses["loss_bbox"]

            # Auxiliary DQE visibility & cast-invariance loss on valid (non-dinf) frames
            v_mask = cam_valid > 0.5
            if v_mask.any():
                loss_dqe = F.smooth_l1_loss(gate[v_mask], dqe_tgt[v_mask])
            else:
                loss_dqe = torch.zeros((), device=device)

            loss = loss_det + 0.5 * loss_dqe
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in F-Learn-{mode} ep {ep+1}: det={loss_det} dqe={loss_dqe}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]], max_norm=10.0
            )
            opt.step()
            ep_det += float(loss_det.item())
            ep_dqe += float(loss_dqe.item())
            n_b += 1
            global_step += 1

        print(f"[F-Learn-{mode}] ep {ep+1:02d}/{epochs} | det={ep_det/n_b:.4f} dqe={ep_dqe/n_b:.4f} "
              f"| lr={lr_now:.6f} | {time.time()-ep_t0:.1f}s", flush=True)
        if (ep + 1) in (10, epochs):
            eval_out = evaluate_flearn_7levels(model, val_recs, son_coco, device, out_dir=out_dir if (ep + 1) == epochs else None)
            val_hist[str(ep + 1)] = eval_out

    raw_path = out_dir / f"raw_epoch_{epochs}.pth"
    torch.save({"state_dict": model.state_dict(), "mode": mode, "epochs": epochs, "updates": global_step}, str(raw_path))
    lat = benchmark_latency(model, device)
    total_params = sum(p.numel() for p in model.parameters())
    fusion_only_params = sum(p.numel() for p in fusion_params)

    status = {
        "mode": mode,
        "epochs": epochs,
        "updates": global_step,
        "seed": args.seed,
        "b0_ckpt": str(b0_ckpt),
        "b0_sha256": file_sha256(b0_ckpt),
        "bcam_deg_ckpt": str(bcam_ckpt),
        "bcam_deg_sha256": file_sha256(bcam_ckpt),
        "raw_ckpt": str(raw_path),
        "raw_sha256": file_sha256(raw_path),
        "total_params": total_params,
        "fusion_module_params": fusion_only_params,
        "latency_rtx5060ti": lat,
        "elapsed_seconds": time.time() - t0,
        "val_history": val_hist,
        "final_val885": val_hist[str(epochs)],
        "test_content_read": False,
    }
    write_json(out_dir / "status.json", status)
    print(f"[F-Learn-{mode} DONE] mean(d0:dinf)={status['final_val885']['summary']['mean_d0_dinf']*100:.2f}% "
          f"mean(d1:d3)={status['final_val885']['summary']['mean_d1_d3']*100:.2f}% "
          f"FPS={lat['fps']:.1f} ({lat['ms_per_frame']:.2f} ms/frame)")


def main() -> None:
    register_mmdet()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest")

    p_b0 = sub.add_parser("train-b0")
    p_b0.add_argument("--epochs", type=int, default=50)
    p_b0.add_argument("--batch-size", type=int, default=8)
    p_b0.add_argument("--seed", type=int, default=0)

    p_bc = sub.add_parser("train-bcam-deg")
    p_bc.add_argument("--epochs", type=int, default=50)
    p_bc.add_argument("--batch-size", type=int, default=8)
    p_bc.add_argument("--seed", type=int, default=0)

    sub.add_parser("eval-frule")

    p_fl = sub.add_parser("train-flearn")
    p_fl.add_argument("--mode", choices=["l2", "full"], required=True)
    p_fl.add_argument("--epochs", type=int, default=20)
    p_fl.add_argument("--batch-size", type=int, default=8)
    p_fl.add_argument("--lr", type=float, default=1e-3)
    p_fl.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()
    if args.cmd == "selftest":
        cmd_selftest(args)
    elif args.cmd == "train-b0":
        cmd_train_b0(args)
    elif args.cmd == "train-bcam-deg":
        cmd_train_bcam_deg(args)
    elif args.cmd == "eval-frule":
        cmd_eval_frule(args)
    elif args.cmd == "train-flearn":
        cmd_train_flearn(args)


if __name__ == "__main__":
    main()
