"""Wave 5 (UXO-Wave5-Spatial-DABLOG-KD): Same-coordinate spatial consistency KD.

Strictly follows experiment/plans/2026_12_18/step1_wave5_spatial_dablog_kd.md:
  - Train1445 / Val1531 only; Test1449 is NEVER read (new_test_read == False).
  - Deterministic training: UXO_DETERMINISTIC=1, num_workers=0, pin_memory=False.
  - Same student init (yolox_s_coco.pth), SonarAug (p=0.5), 9,050 steps (50 ep, bs=8),
    SGD + cosine LR (0.00125 -> 0.0000625), and Val1531 pure-sonar eval protocol as Wave 2.
  - Two arms (3 seeds 0..2):
      1) self-kd   (W5-SelfKD-Spatial):  frozen B0-SonarAug on sonar_clean
      2) dablog-kd (W5-DABLOG-Spatial):  frozen B0-SonarAug + DA-BLOG on (sonar_clean, cam_d0)
  - SpatialPairDataset guarantees teacher (sonar_clean + cam_d0) and student (sonar_aug)
    share the exact same horizontal flip flag and letterbox grid.
  - Loss:
      L_Wave5 = L_det + 0.25 * L_cls-spatial + 1.0 * L_feat-spatial
    over valid non-padded cells with teacher sigmoid(obj) >= 0.10.
"""
from __future__ import annotations

import os

os.environ.setdefault("UXO_DETERMINISTIC", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from argparse import ArgumentParser
import csv
from hashlib import blake2b, sha256
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
ORIG_REPO = Path("/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill")
for _p in (str(ORIG_REPO), str(ROOT / "tools/baselines"), str(ROOT / "tools/analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import da_cmold_phase27 as lite  # noqa: E402
import run_da_cmold_phase1 as P  # noqa: E402
import run_uxo_sonar_regime_shift as regime  # noqa: E402
from da_cmold_models import compute_physical_iqm_vec, register_mmdet  # noqa: E402
from run_uxo_wave2_sonaraug import apply_sonar_appearance_aug  # noqa: E402

LAMBDA_CLS = 0.25
LAMBDA_FEAT = 1.0
TAU_Z = 2.0
MIN_OBJ = 0.10
LITE_BETA = (1.0, 12.0, 8.0)
EXPECTED_INIT_SHA = "4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760"
KEEP_TRAIN_REGIME = {
    "100lbs_aircraft_bomb": "clean_arc",
    "mortar_shell": "bright_large",
    "incindiary_grenade": "clean_bright",
}


def sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def configure_paths() -> Tuple[Path, Path]:
    inputs = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.ROOT = ROOT
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    regime.COCO_S_CKPT = ROOT / "runs/recording-repartition-5890/assets/yolox_s_coco.pth"
    run_root = ROOT / "runs/uxo-sonar-regime-fusion-lite"
    out_root = run_root / "wave5-spatial-kd"
    out_root.mkdir(parents=True, exist_ok=True)
    return run_root, out_root


class SpatialPairDataset(Dataset):
    """Dataset returning spatially aligned (sonar_aug, sonar_clean, cam_d0, targets).

    Both sonar_aug and (sonar_clean, cam_d0) share the exact same horizontal flip flag
    and letterbox scale/valid-region geometry so every FPN grid cell (l, i, j) aligns.
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        train: bool = True,
        seed: int = 0,
        use_flip: bool = True,
        disable_sonar_aug: bool = False,
        force_flip: Optional[bool] = None,
        img_cache: Optional[Dict[str, bytes]] = None,
    ):
        self.records = records
        self.train = train
        self.seed = seed
        self.use_flip = use_flip
        self.disable_sonar_aug = disable_sonar_aug
        self.force_flip = force_flip
        self.img_cache = img_cache
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        sid = rec["sample_id"]

        raw_son_bgr = P.read_bgr_cached(rec["sonar_path"], self.img_cache)
        raw_cam_bgr = P.read_bgr_cached(rec["camera_path"], self.img_cache)
        son_oh, son_ow = raw_son_bgr.shape[:2]

        if self.train and not self.disable_sonar_aug:
            aug_seed = P.det_int(f"sonar-aug:{self.seed}:{self.epoch}:{sid}")
            aug_son_bgr = apply_sonar_appearance_aug(raw_son_bgr, aug_seed)
        else:
            aug_son_bgr = raw_son_bgr

        son_xyxy = P.xywh_to_xyxy(rec["sonar_bbox_xywh"])
        son_aug_pad, sr, snh, snw = P.letterbox_bgr(aug_son_bgr, 640)
        son_clean_pad, sr_c, snh_c, snw_c = P.letterbox_bgr(raw_son_bgr, 640)
        assert (sr, snh, snw) == (sr_c, snh_c, snw_c), "sonar_aug/sonar_clean letterbox grid mismatch"

        cam_d0_pad, _, cnh, cnw = P.letterbox_bgr(raw_cam_bgr, 640)
        cam_iqm = compute_physical_iqm_vec(raw_cam_bgr)
        son_xyxy = son_xyxy * sr

        if self.force_flip is not None:
            flip = bool(self.force_flip)
        elif self.train and self.use_flip:
            tag = f"sonar-horizontal:{self.seed}:{self.epoch}:{sid}"
            flip = blake2b(tag.encode("utf-8"), digest_size=8).digest()[0] < 128
        else:
            flip = False

        if flip:
            son_aug_pad[:snh, :snw, :] = son_aug_pad[:snh, :snw, :][:, ::-1, :].copy()
            son_clean_pad[:snh, :snw, :] = son_clean_pad[:snh, :snw, :][:, ::-1, :].copy()
            cam_d0_pad[:cnh, :cnw, :] = cam_d0_pad[:cnh, :cnw, :][:, ::-1, :].copy()
            x1, x2 = son_xyxy[0, 0], son_xyxy[0, 2]
            son_xyxy[0, 0] = snw - x2
            son_xyxy[0, 2] = snw - x1

        meta = {
            "img_shape": (snh, snw),
            "ori_shape": (son_oh, son_ow),
            "pad_shape": (640, 640),
            "scale_factor": (sr, sr),
            "image_id": rec["image_id"],
            "sample_id": sid,
            "level": "d0",
            "flip": flip,
        }
        return {
            "son_aug": torch.from_numpy(son_aug_pad).permute(2, 0, 1).float(),
            "son_clean": torch.from_numpy(son_clean_pad).permute(2, 0, 1).float(),
            "cam_d0": torch.from_numpy(cam_d0_pad).permute(2, 0, 1).float(),
            "cam_iqm": torch.from_numpy(cam_iqm).float(),
            "cam_valid_hw": (cnh, cnw),
            "xyxy": son_xyxy,
            "label": rec["label"],
            "meta": meta,
            "flip": flip,
        }


def collate_spatial(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "son_aug": torch.stack([b["son_aug"] for b in batch], dim=0),
        "son_clean": torch.stack([b["son_clean"] for b in batch], dim=0),
        "cam_d0": torch.stack([b["cam_d0"] for b in batch], dim=0),
        "cam_iqm": torch.stack([b["cam_iqm"] for b in batch], dim=0),
        "cam_valid_hw": [b["cam_valid_hw"] for b in batch],
        "xyxys": [b["xyxy"] for b in batch],
        "labels": [b["label"] for b in batch],
        "metas": [b["meta"] for b in batch],
        "flips": [b["flip"] for b in batch],
    }


def standardize_logits_chw(z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-cell Z-score logit standardization across class dim=1 for [B, C, H, W]."""
    mean = z.mean(dim=1, keepdim=True)
    std = z.std(dim=1, unbiased=False, keepdim=True).clamp_min(eps)
    return (z - mean) / std


def compute_wave5_spatial_kd_loss(
    stu_feats: Sequence[torch.Tensor],
    stu_cls: Sequence[torch.Tensor],
    tea_feats: Sequence[torch.Tensor],
    tea_cls: Sequence[torch.Tensor],
    tea_obj: Sequence[torch.Tensor],
    son_valid_hw: Sequence[Tuple[int, int]],
    min_obj: float = MIN_OBJ,
    tau_z: float = TAU_Z,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Compute foreground-masked spatial Z-score KL + L2-normalized FPN feature MSE."""
    device = stu_feats[0].device
    dtype = stu_feats[0].dtype
    B = stu_feats[0].shape[0]
    hw_t = torch.tensor(son_valid_hw, device=device, dtype=dtype)
    strides = (8, 16, 32)

    m_sum_b = torch.zeros((B,), device=device, dtype=dtype)
    fg_cnt_b = torch.zeros((B,), device=device, dtype=dtype)
    valid_cnt_b = torch.zeros((B,), device=device, dtype=dtype)
    pad_leak_cnt = torch.zeros((), device=device, dtype=torch.long)
    cls_num_b = torch.zeros((B,), device=device, dtype=dtype)
    feat_num_b = torch.zeros((B,), device=device, dtype=dtype)

    for fs, cs, ft, ct, ot, stride in zip(
        stu_feats, stu_cls, tea_feats, tea_cls, tea_obj, strides
    ):
        ft = ft.detach()
        ct = ct.detach()
        ot = ot.detach()
        H, W = fs.shape[2], fs.shape[3]
        ys = (torch.arange(H, device=device, dtype=dtype) + 0.5) * stride
        xs = (torch.arange(W, device=device, dtype=dtype) + 0.5) * stride
        valid_y = ys[None, :, None] < hw_t[:, 0:1, None]
        valid_x = xs[None, None, :] < hw_t[:, 1:2, None]
        valid = valid_y & valid_x  # [B, H, W]

        p_obj = torch.sigmoid(ot[:, 0])  # [B, H, W]
        fg = valid & (p_obj >= min_obj)
        m_weight = p_obj * fg.to(dtype)

        pad_leak_cnt = pad_leak_cnt + ((~valid) & (m_weight > 0)).sum()

        zt = standardize_logits_chw(ct) / tau_z
        zs = standardize_logits_chw(cs) / tau_z
        kl_map = (tau_z ** 2) * F.kl_div(
            F.log_softmax(zs, dim=1),
            F.softmax(zt, dim=1),
            reduction="none",
        ).sum(dim=1)  # [B, H, W]

        fs_hat = F.normalize(fs, p=2, dim=1, eps=1e-6)
        ft_hat = F.normalize(ft, p=2, dim=1, eps=1e-6)
        feat_map = (fs_hat - ft_hat).pow(2).sum(dim=1)  # [B, H, W]

        m_sum_b = m_sum_b + m_weight.sum(dim=(1, 2))
        fg_cnt_b = fg_cnt_b + fg.sum(dim=(1, 2)).to(dtype)
        valid_cnt_b = valid_cnt_b + valid.sum(dim=(1, 2)).to(dtype)
        cls_num_b = cls_num_b + (m_weight * kl_map).sum(dim=(1, 2))
        feat_num_b = feat_num_b + (m_weight * feat_map).sum(dim=(1, 2))

    has_fg = fg_cnt_b > 0.0
    denom = m_sum_b + eps
    cls_per_img = torch.where(has_fg, cls_num_b / denom, torch.zeros_like(cls_num_b))
    feat_per_img = torch.where(has_fg, feat_num_b / denom, torch.zeros_like(feat_num_b))

    return {
        "loss_cls_spatial": cls_per_img.mean(),
        "loss_feat_spatial": feat_per_img.mean(),
        "mean_fg_cells": fg_cnt_b.mean(),
        "active_frac": has_fg.to(dtype).mean(),
        "fg_valid_frac": (fg_cnt_b / valid_cnt_b.clamp_min(1.0)).mean(),
        "pad_leak_cells": pad_leak_cnt,
    }


def resolve_teacher_ckpt(run_root: Path, arm: str, seed: int) -> Path:
    if arm == "self-kd":
        ckpt = run_root / f"wave2/b0-sonaraug/seed{seed}/raw_epoch_9050steps.pth"
    elif arm == "dablog-kd":
        ckpt = run_root / f"wave2-sonaraug-lite/b0-sonaraug-seed{seed}/raw_epoch_20.pth"
    else:
        raise ValueError(f"Unknown arm {arm!r}")
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing frozen teacher checkpoint: {ckpt}")
    return ckpt


def load_frozen_teacher(arm: str, ckpt_path: Path, device: torch.device) -> nn.Module:
    if arm == "self-kd":
        teacher: nn.Module = regime.StreamYOLOX(arch="s", num_classes=3)
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        teacher.load_state_dict(sd["state_dict"], strict=True)
    elif arm == "dablog-kd":
        teacher = lite.DACMOLDLiteModel(
            num_classes=3,
            beta_min=LITE_BETA[0],
            beta_max=LITE_BETA[1],
            beta_init=LITE_BETA[2],
        )
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        teacher.load_state_dict(sd["state_dict"], strict=True)
    else:
        raise ValueError(f"Unknown arm {arm!r}")
    teacher.to(device)
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()
    return teacher


@torch.no_grad()
def forward_frozen_teacher(
    arm: str,
    teacher: nn.Module,
    son_clean: torch.Tensor,
    cam_d0: torch.Tensor,
    cam_iqm: torch.Tensor,
    cam_valid_hw: Sequence[Tuple[int, int]],
) -> Tuple[Tuple[torch.Tensor, ...], Sequence[torch.Tensor], Sequence[torch.Tensor], torch.Tensor]:
    B = son_clean.shape[0]
    device = son_clean.device
    if arm == "self-kd":
        tea_feats = teacher.extract_feat(son_clean)
        tea_cls, _, tea_obj = teacher.bbox_head(tea_feats)
        tea_gate = torch.zeros((B,), device=device, dtype=son_clean.dtype)
        return tea_feats, tea_cls, tea_obj, tea_gate

    tea_feats = teacher.sonar.extract_feat(son_clean)
    son_cls, _, son_obj = teacher.sonar.bbox_head(tea_feats)
    cam_feats = teacher.camera.extract_feat(cam_d0)
    cam_cls, _, cam_obj = teacher.camera.bbox_head(cam_feats)
    cam_evid, cam_conf = lite.summarize_camera_head(cam_cls, cam_obj, cam_valid_hw)
    cam_valid = torch.ones((B,), device=device, dtype=son_clean.dtype)
    gate, _ = teacher.dqe(
        cam_feats=cam_feats,
        iqm_vec=cam_iqm,
        cam_conf=cam_conf,
        camera_valid=cam_valid,
        cam_img_max=cam_d0.amax(dim=(1, 2, 3)),
    )
    fused_cls = teacher.cls_gate(son_cls, cam_evid, cam_conf[:, 0], gate)
    return tea_feats, fused_cls, son_obj, gate


def _regime_of_recording() -> Dict[str, str]:
    out: Dict[str, str] = {}
    with (regime.SPLIT_DIR / "recordings.csv").open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            out[row["recording"]] = row["sonar_regime"]
    return out


def compute_val1531_regime_breakdown(
    val_recs: List[Dict[str, Any]],
    preds: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute Val1531 pooled, unseen-regime, and per-regime (incl. gray_fog) metrics."""
    regime_of = _regime_of_recording()
    by_reg_recs: Dict[str, List[Dict[str, Any]]] = {}
    unseen_recs: List[Dict[str, Any]] = []
    for r in val_recs:
        reg = regime_of[r["recording"]]
        by_reg_recs.setdefault(reg, []).append(r)
        cls_name = regime.CLASS_NAMES[r["category_id"] - 1]
        if KEEP_TRAIN_REGIME[cls_name] != reg:
            unseen_recs.append(r)

    preds_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for p in preds:
        preds_by_img.setdefault(int(p["image_id"]), []).append(p)

    def eval_subset(sub_recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        sub_ids = {r["image_id"] for r in sub_recs}
        sub_preds = [p for iid in sub_ids for p in preds_by_img.get(iid, ())]
        sub_coco = regime.build_gt_coco(sub_recs, "sonar")
        m = P.coco_eval(sub_coco, sub_preds)
        return {"frames": len(sub_recs), **m}

    per_regime = {reg: eval_subset(sub) for reg, sub in sorted(by_reg_recs.items())}
    unseen = eval_subset(unseen_recs)
    return {
        "unseen_regime": unseen,
        "gray_fog": per_regime.get("gray_fog", {}),
        "per_regime": per_regime,
    }


def _grad_norm(tensors: Sequence[Optional[torch.Tensor]]) -> float:
    return math.sqrt(sum(float(g.pow(2).sum().item()) for g in tensors if g is not None))


def run_selftest(run_root: Path, out_root: Path) -> None:
    P.set_seed(0)
    deterministic = P.enable_determinism()
    device = torch.device("cuda")

    init_sha = sha256_file(regime.COCO_S_CKPT)
    assert init_sha == EXPECTED_INIT_SHA, f"init_sha mismatch: {init_sha}"
    train_recs = regime.load_split_records("train")
    val_recs = regime.load_split_records("val")
    assert len(train_recs) == 1445 and len(val_recs) == 1531
    assert not ({r["recording"] for r in train_recs} & {r["recording"] for r in val_recs})

    # Verify raw_epoch_20.pth matches wave2-sonaraug-lite forward_detailed bit-exact
    self_ckpt = resolve_teacher_ckpt(run_root, "self-kd", 0)
    dab_ckpt = resolve_teacher_ckpt(run_root, "dablog-kd", 0)
    self_sha_pre = sha256_file(self_ckpt)
    dab_sha_pre = sha256_file(dab_ckpt)

    t_self = load_frozen_teacher("self-kd", self_ckpt, device)
    t_dab = load_frozen_teacher("dablog-kd", dab_ckpt, device)

    # Gate 2: Flip grid alignment assertion
    # Pick 8 records and verify:
    #   1) SpatialPairDataset with disable_sonar_aug=True yields exact bitwise equality between son_aug and son_clean for both flip=False and flip=True.
    #   2) Under flip=True vs flip=False, son_clean pixels in [:nh, :nw], GT box center, and teacher peak fg grid cell mirror symmetrically along x.
    #   3) Under real training SpatialPairDataset(train=True, use_flip=True), both flip=True and flip=False appear and son_aug/son_clean share identical flip_flag & img_shape.
    ds_noaug_unflip = SpatialPairDataset(train_recs[:8], train=True, seed=0, disable_sonar_aug=True, force_flip=False)
    ds_noaug_flip = SpatialPairDataset(train_recs[:8], train=True, seed=0, disable_sonar_aug=True, force_flip=True)
    b_unflip = collate_spatial([ds_noaug_unflip[i] for i in range(4)])
    b_flip = collate_spatial([ds_noaug_flip[i] for i in range(4)])
    noaug_unflip_diff = float((b_unflip["son_aug"] - b_unflip["son_clean"]).abs().max().item())
    noaug_flip_diff = float((b_flip["son_aug"] - b_flip["son_clean"]).abs().max().item())
    assert noaug_unflip_diff == 0.0 and noaug_flip_diff == 0.0

    # Check exact pixel mirror & GT box mirror & teacher foreground grid mirror
    max_pixel_mirror_err = 0.0
    max_gt_mirror_err = 0.0
    centroid_y_errs, centroid_x_sum_errs = [], []
    peaks_inside_gt = True
    with torch.no_grad():
        sc_u = b_unflip["son_clean"].to(device)
        sc_f = b_flip["son_clean"].to(device)
        _, _, obj_u, _ = forward_frozen_teacher("self-kd", t_self, sc_u, b_unflip["cam_d0"].to(device), b_unflip["cam_iqm"].to(device), b_unflip["cam_valid_hw"])
        _, _, obj_f, _ = forward_frozen_teacher("self-kd", t_self, sc_f, b_flip["cam_d0"].to(device), b_flip["cam_iqm"].to(device), b_flip["cam_valid_hw"])

        for i in range(4):
            nh, nw = b_unflip["metas"][i]["img_shape"]
            assert b_flip["metas"][i]["img_shape"] == (nh, nw)
            # Pixel mirror check inside valid [0:nh, 0:nw]
            pix_u = b_unflip["son_clean"][i, :, :nh, :nw]
            pix_f = torch.flip(b_flip["son_clean"][i, :, :nh, :nw], dims=[-1])
            max_pixel_mirror_err = max(max_pixel_mirror_err, float((pix_u - pix_f).abs().max().item()))
            # Padding outside [0:nh, 0:nw] stays 114 identically
            if nh < 640:
                assert float((b_flip["son_clean"][i, :, nh:, :] - 114.0).abs().max().item()) == 0.0
            if nw < 640:
                assert float((b_flip["son_clean"][i, :, :, nw:] - 114.0).abs().max().item()) == 0.0
            # Camera d0 shares the same flip_flag & valid-region padding
            cnh, cnw = b_unflip["cam_valid_hw"][i]
            assert b_flip["cam_valid_hw"][i] == (cnh, cnw)
            cam_u = b_unflip["cam_d0"][i, :, :cnh, :cnw]
            cam_f = torch.flip(b_flip["cam_d0"][i, :, :cnh, :cnw], dims=[-1])
            assert float((cam_u - cam_f).abs().max().item()) == 0.0
            if cnh < 640:
                assert float((b_flip["cam_d0"][i, :, cnh:, :] - 114.0).abs().max().item()) == 0.0
            if cnw < 640:
                assert float((b_flip["cam_d0"][i, :, :, cnw:] - 114.0).abs().max().item()) == 0.0
            # GT box mirror check
            gt_u = b_unflip["xyxys"][i][0]
            gt_f = b_flip["xyxys"][i][0]
            cx_u = 0.5 * float(gt_u[0] + gt_u[2])
            cx_f = 0.5 * float(gt_f[0] + gt_f[2])
            max_gt_mirror_err = max(max_gt_mirror_err, abs((cx_u + cx_f) - nw))

            # Teacher foreground peak cell inside GT & foreground mass centroid symmetry across P3/P4/P5
            def fg_stats(obj_list):
                best = (-1.0, 0.0, 0.0)
                w_sum = 0.0
                wy_sum = 0.0
                wx_sum = 0.0
                for ob, s in zip(obj_list, (8, 16, 32)):
                    H, W = ob.shape[2], ob.shape[3]
                    ys = (torch.arange(H, device=device) + 0.5) * s
                    xs = (torch.arange(W, device=device) + 0.5) * s
                    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
                    vm = (gy < nh) & (gx < nw)
                    p = torch.sigmoid(ob[i, 0])
                    fg_m = p * (vm & (p >= MIN_OBJ)).to(p.dtype)
                    w_lvl = float(fg_m.sum().item())
                    if w_lvl > 0:
                        w_sum += w_lvl
                        wy_sum += float((fg_m * gy).sum().item())
                        wx_sum += float((fg_m * gx).sum().item())
                    p_vm = p.masked_fill(~vm, -1.0)
                    idx = int(p_vm.argmax().item())
                    val = float(p_vm.view(-1)[idx].item())
                    if val > best[0]:
                        best = (val, float((idx // W + 0.5) * s), float((idx % W + 0.5) * s))
                return best, (wy_sum / max(w_sum, 1e-6), wx_sum / max(w_sum, 1e-6))

            peak_u, cent_u = fg_stats(obj_u)
            peak_f, cent_f = fg_stats(obj_f)
            peaks_inside_gt &= (float(gt_u[0]) - 8.0 <= peak_u[2] <= float(gt_u[2]) + 8.0) and (float(gt_u[1]) - 8.0 <= peak_u[1] <= float(gt_u[3]) + 8.0)
            peaks_inside_gt &= (float(gt_f[0]) - 8.0 <= peak_f[2] <= float(gt_f[2]) + 8.0) and (float(gt_f[1]) - 8.0 <= peak_f[1] <= float(gt_f[3]) + 8.0)
            centroid_y_errs.append(abs(cent_u[0] - cent_f[0]))
            centroid_x_sum_errs.append(abs((cent_u[1] + cent_f[1]) - nw))

    assert max_pixel_mirror_err == 0.0 and max_gt_mirror_err < 1e-4 and peaks_inside_gt
    assert max(centroid_y_errs) <= 8.0 and max(centroid_x_sum_errs) <= 12.0

    # Check real training dataset returns both flip=True and flip=False, and forward_detailed equivalence
    ds_train = SpatialPairDataset(train_recs, train=True, seed=0, use_flip=True)
    strided_idx = list(range(0, len(train_recs), max(1, len(train_recs) // 32)))[:32]
    b_strided = collate_spatial([ds_train[i] for i in strided_idx])
    assert any(b_strided["flips"]) and not all(b_strided["flips"]), "Expected mix of flipped and unflipped samples"

    with torch.no_grad():
        sc_s = b_strided["son_clean"].to(device)
        cd_s = b_strided["cam_d0"].to(device)
        iq_s = b_strided["cam_iqm"].to(device)
        chw_s = b_strided["cam_valid_hw"]
        _, tc_fast, to_fast, tg_fast = forward_frozen_teacher("dablog-kd", t_dab, sc_s, cd_s, iq_s, chw_s)
        ref_out = t_dab.forward_detailed(sc_s, cd_s, iq_s, chw_s, camera_valid=torch.ones(len(strided_idx), device=device))
        dab_fast_cls_diff = max((a - b).abs().max().item() for a, b in zip(tc_fast, ref_out["fused_outs"][0]))
        dab_fast_obj_diff = max((a - b).abs().max().item() for a, b in zip(to_fast, ref_out["fused_outs"][2]))
        assert dab_fast_cls_diff == 0.0 and dab_fast_obj_diff == 0.0

        _, tc_self_s, _, _ = forward_frozen_teacher("self-kd", t_self, sc_s, cd_s, iq_s, chw_s)
        dab_vs_self_cls_diff = max((a - b).abs().max().item() for a, b in zip(tc_fast, tc_self_s))
        assert dab_vs_self_cls_diff > 0.1, "DA-BLOG teacher logits should differ from SelfKD teacher logits"

    # Gate 3: Foreground mask coverage on 32 strided Train1445 frames
    # Use dummy student tensors just to evaluate mask coverage cleanly via the exact loss fn
    with torch.no_grad():
        dummy_feats, dummy_cls, _, _ = forward_frozen_teacher("self-kd", t_self, sc_s, cd_s, iq_s, chw_s)
        cov_self = compute_wave5_spatial_kd_loss(
            dummy_feats, dummy_cls, dummy_feats, tc_self_s, to_fast,
            [m["img_shape"] for m in b_strided["metas"]],
        )
        cov_dab = compute_wave5_spatial_kd_loss(
            dummy_feats, dummy_cls, dummy_feats, tc_fast, to_fast,
            [m["img_shape"] for m in b_strided["metas"]],
        )
    assert float(cov_self["active_frac"].item()) >= 0.85
    assert 0.0005 <= float(cov_self["fg_valid_frac"].item()) <= 0.25
    assert int(cov_self["pad_leak_cells"].item()) == 0
    assert int(cov_dab["pad_leak_cells"].item()) == 0

    # Gate 4 & Gate 1: Step-0 finite loss, non-zero KD grads, and teacher immutability for BOTH arms
    batch_8 = collate_spatial([ds_train[i] for i in range(8)])
    sa_8 = batch_8["son_aug"].to(device)
    sc_8 = batch_8["son_clean"].to(device)
    cd_8 = batch_8["cam_d0"].to(device)
    iq_8 = batch_8["cam_iqm"].to(device)
    chw_8 = batch_8["cam_valid_hw"]
    svhw_8 = [m["img_shape"] for m in batch_8["metas"]]
    gts_8 = [P.make_gt_instance(xy, lb, device) for xy, lb in zip(batch_8["xyxys"], batch_8["labels"])]

    arm_reports: Dict[str, Any] = {}
    for arm, teacher, ckpt_path in (("self-kd", t_self, self_ckpt), ("dablog-kd", t_dab, dab_ckpt)):
        P.set_seed(0)
        snap_teacher = [p.detach().clone() for p in teacher.parameters()]
        student = regime.StreamYOLOX(arch="s", num_classes=3).to(device)
        student.init_coco(regime.COCO_S_CKPT)
        opt = P.build_sgd_yolox(student, base_lr=0.00125, wd=5e-4)
        student.train()

        stu_feats = student.extract_feat(sa_8)
        stu_cls, stu_bbox, stu_obj = student.bbox_head(stu_feats)
        det_losses = student.bbox_head.loss_by_feat(stu_cls, stu_bbox, stu_obj, gts_8, batch_8["metas"])
        loss_det = sum(det_losses.values())

        tea_feats, tea_cls, tea_obj, tea_gate = forward_frozen_teacher(arm, teacher, sc_8, cd_8, iq_8, chw_8)
        kd_out = compute_wave5_spatial_kd_loss(
            stu_feats=stu_feats,
            stu_cls=stu_cls,
            tea_feats=tea_feats,
            tea_cls=tea_cls,
            tea_obj=tea_obj,
            son_valid_hw=svhw_8,
        )
        loss_cls_kd = LAMBDA_CLS * kd_out["loss_cls_spatial"]
        loss_feat_kd = LAMBDA_FEAT * kd_out["loss_feat_spatial"]
        loss_kd = loss_cls_kd + loss_feat_kd
        loss_total = loss_det + loss_kd

        assert all(
            bool(torch.isfinite(x).item())
            for x in (loss_det, kd_out["loss_cls_spatial"], kd_out["loss_feat_spatial"], loss_total)
        )

        stu_params = [p for p in student.parameters() if p.requires_grad]
        g_cls = _grad_norm(torch.autograd.grad(loss_cls_kd, stu_params, retain_graph=True, allow_unused=True))
        g_feat = _grad_norm(torch.autograd.grad(loss_feat_kd, stu_params, retain_graph=True, allow_unused=True))
        g_kd = _grad_norm(torch.autograd.grad(loss_kd, stu_params, retain_graph=True, allow_unused=True))
        assert g_cls > 0.0 and g_feat > 0.0 and g_kd > 0.0
        assert all(math.isfinite(g) for g in (g_cls, g_feat, g_kd))

        opt.zero_grad(set_to_none=True)
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=35.0)
        opt.step()

        teacher_param_delta = max(
            (p.detach() - p0).abs().max().item() for p, p0 in zip(teacher.parameters(), snap_teacher)
        )
        assert teacher_param_delta == 0.0
        assert not any(p.grad is not None for p in teacher.parameters())
        assert sha256_file(ckpt_path) == (self_sha_pre if arm == "self-kd" else dab_sha_pre)

        arm_reports[arm] = {
            "loss_det": float(loss_det.item()),
            "loss_cls_spatial_raw": float(kd_out["loss_cls_spatial"].item()),
            "loss_feat_spatial_raw": float(kd_out["loss_feat_spatial"].item()),
            "loss_total": float(loss_total.item()),
            "grad_norm_cls_kd": g_cls,
            "grad_norm_feat_kd": g_feat,
            "grad_norm_total_kd": g_kd,
            "batch_active_frac": float(kd_out["active_frac"].item()),
            "batch_mean_fg_cells": float(kd_out["mean_fg_cells"].item()),
            "teacher_gate_mean": float(tea_gate.mean().item()),
            "teacher_param_max_delta": teacher_param_delta,
            "teacher_grad_none": True,
        }
        del student, opt
        torch.cuda.empty_cache()

    self_sha_post = sha256_file(self_ckpt)
    dab_sha_post = sha256_file(dab_ckpt)
    assert self_sha_pre == self_sha_post and dab_sha_pre == dab_sha_post

    report = {
        "protocol": "UXO-Wave5-Spatial-DABLOG-KD-selftest",
        "deterministic": deterministic,
        "gpu": torch.cuda.get_device_name(0),
        "init_sha256": init_sha,
        "gate1_teacher_sha_zero_change": {
            "self_kd_ckpt": str(self_ckpt),
            "self_kd_sha256": self_sha_post,
            "dablog_kd_ckpt": str(dab_ckpt),
            "dablog_kd_sha256": dab_sha_post,
            "sha_unchanged": True,
            "self_kd_param_max_delta": arm_reports["self-kd"]["teacher_param_max_delta"],
            "dablog_kd_param_max_delta": arm_reports["dablog-kd"]["teacher_param_max_delta"],
        },
        "gate2_flip_grid_alignment": {
            "noaug_unflip_max_diff": noaug_unflip_diff,
            "noaug_flip_max_diff": noaug_flip_diff,
            "max_pixel_mirror_err": max_pixel_mirror_err,
            "max_gt_center_mirror_err": max_gt_mirror_err,
            "peaks_inside_gt": peaks_inside_gt,
            "fg_centroid_y_max_diff_px": max(centroid_y_errs),
            "fg_centroid_x_sum_max_err_px": max(centroid_x_sum_errs),
            "train_strided_flip_count": sum(1 for f in b_strided["flips"] if f),
            "train_strided_total": len(b_strided["flips"]),
            "dablog_fast_cls_max_diff": dab_fast_cls_diff,
            "dablog_fast_obj_max_diff": dab_fast_obj_diff,
        },
        "gate3_foreground_mask_coverage_32frames": {
            "active_frame_frac": float(cov_self["active_frac"].item()),
            "mean_fg_cells_per_frame": float(cov_self["mean_fg_cells"].item()),
            "mean_fg_valid_frac": float(cov_self["fg_valid_frac"].item()),
            "pad_leak_cells": int(cov_self["pad_leak_cells"].item()),
            "dablog_gate_mean_d0": float(tg_fast.mean().item()),
            "dablog_vs_self_cls_max_diff": dab_vs_self_cls_diff,
        },
        "gate4_step0_loss_and_kd_grads": arm_reports,
        "new_test_read": False,
        "test_content_read": False,
        "passed": True,
    }
    P.write_json(out_root / "selftest.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print("\n[WAVE 5 SELFTEST] ALL 4 MANDATORY GATES PASSED!", flush=True)


def train_arm_spatial_kd(
    run_root: Path,
    out_root: Path,
    arm: str,
    seed: int,
    total_steps: int = 9050,
    batch_size: int = 8,
    eval_every_epochs: int = 10,
) -> Path:
    P.set_seed(seed)
    deterministic = P.enable_determinism()
    device = torch.device("cuda")

    out_dir = out_root / arm / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs = regime.load_split_records("train")
    val_recs = regime.load_split_records("val")
    val_coco = regime.build_gt_coco(val_recs, "sonar")
    gt_map = regime.gt_xyxy_map(val_recs, "sonar")

    init_sha = sha256_file(regime.COCO_S_CKPT)
    assert init_sha == EXPECTED_INIT_SHA, f"init_sha mismatch: {init_sha}"

    teacher_ckpt = resolve_teacher_ckpt(run_root, arm, seed)
    teacher_sha_start = sha256_file(teacher_ckpt)
    teacher = load_frozen_teacher(arm, teacher_ckpt, device)

    student = regime.StreamYOLOX(arch="s", num_classes=3).to(device)
    init_info = student.init_coco(regime.COCO_S_CKPT)

    base_lr, min_lr = 0.00125, 0.0000625
    opt = P.build_sgd_yolox(student, base_lr=base_lr, wd=5e-4)

    img_cache = P.preload_image_bytes(train_recs, ["sonar_path", "camera_path"])
    ds = SpatialPairDataset(
        train_recs,
        train=True,
        seed=seed,
        use_flip=True,
        img_cache=img_cache,
    )
    steps_per_epoch = math.ceil(len(ds) / batch_size)

    start_epoch, global_step = 0, 0
    val_history: Dict[str, Any] = {}
    kd_history: Dict[str, Any] = {}
    ckpt_last = out_dir / "last_full.pth"
    if ckpt_last.exists():
        st = torch.load(str(ckpt_last), map_location="cpu", weights_only=True)
        student.load_state_dict(st["model"], strict=True)
        opt.load_state_dict(st["optimizer"])
        start_epoch = int(st["epoch"])
        global_step = int(st["global_step"])
        val_history = st.get("val_history", {})
        kd_history = st.get("kd_history", {})
        print(f"[{arm}/s{seed}] resumed at epoch {start_epoch}, step {global_step}/{total_steps}", flush=True)

    t0 = time.time()
    ep = start_epoch
    final_preds: Optional[List[Dict[str, Any]]] = None
    while global_step < total_steps:
        ds.epoch = ep
        gen = torch.Generator()
        gen.manual_seed(seed * 1000 + ep)
        dl = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=False,
            collate_fn=collate_spatial,
            generator=gen,
        )
        student.train()
        teacher.eval()

        ep_loss = ep_det = ep_cls = ep_feat = ep_fg = ep_act = ep_gate = 0.0
        n_b = 0
        lr = base_lr
        ep_t0 = time.time()

        for batch in dl:
            if global_step >= total_steps:
                break
            lr = P.cosine_lr(global_step, total_steps, base_lr, min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr

            son_aug = batch["son_aug"].to(device)
            son_clean = batch["son_clean"].to(device)
            cam_d0 = batch["cam_d0"].to(device)
            cam_iqm = batch["cam_iqm"].to(device)
            gts = [P.make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]
            son_valid_hw = [m["img_shape"] for m in batch["metas"]]

            stu_feats = student.extract_feat(son_aug)
            stu_cls, stu_bbox, stu_obj = student.bbox_head(stu_feats)
            det_losses = student.bbox_head.loss_by_feat(stu_cls, stu_bbox, stu_obj, gts, batch["metas"])
            loss_det = sum(det_losses.values())

            tea_feats, tea_cls, tea_obj, tea_gate = forward_frozen_teacher(
                arm, teacher, son_clean, cam_d0, cam_iqm, batch["cam_valid_hw"]
            )
            kd_out = compute_wave5_spatial_kd_loss(
                stu_feats=stu_feats,
                stu_cls=stu_cls,
                tea_feats=tea_feats,
                tea_cls=tea_cls,
                tea_obj=tea_obj,
                son_valid_hw=son_valid_hw,
            )
            loss_cls_raw = kd_out["loss_cls_spatial"]
            loss_feat_raw = kd_out["loss_feat_spatial"]
            loss = loss_det + LAMBDA_CLS * loss_cls_raw + LAMBDA_FEAT * loss_feat_raw
            if not torch.isfinite(loss):
                raise RuntimeError(f"[{arm}/s{seed}] non-finite loss at epoch {ep + 1} step {global_step}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=35.0)
            opt.step()

            ep_loss += float(loss.item())
            ep_det += float(loss_det.item())
            ep_cls += float(loss_cls_raw.item())
            ep_feat += float(loss_feat_raw.item())
            ep_fg += float(kd_out["mean_fg_cells"].item())
            ep_act += float(kd_out["active_frac"].item())
            ep_gate += float(tea_gate.mean().item())
            n_b += 1
            global_step += 1
            if global_step == 1:
                print(
                    f"[{arm}/s{seed}] ep {ep + 1:03d} | step {global_step}/{total_steps} | "
                    f"loss={float(loss.item()):.4f} | det={float(loss_det.item()):.4f} "
                    f"kd_cls={float(loss_cls_raw.item()):.4f} kd_feat={float(loss_feat_raw.item()):.4f} "
                    f"lr={lr:.6f}",
                    flush=True,
                )

        ep += 1
        kd_history[str(global_step)] = {
            "loss_total": ep_loss / max(n_b, 1),
            "loss_det": ep_det / max(n_b, 1),
            "loss_cls_spatial": ep_cls / max(n_b, 1),
            "loss_feat_spatial": ep_feat / max(n_b, 1),
            "mean_fg_cells": ep_fg / max(n_b, 1),
            "active_frac": ep_act / max(n_b, 1),
            "teacher_gate_mean": ep_gate / max(n_b, 1),
        }
        msg = (
            f"[{arm}/s{seed}] ep {ep:03d} | step {global_step}/{total_steps} | "
            f"loss={ep_loss / max(n_b, 1):.4f} | det={ep_det / max(n_b, 1):.4f} "
            f"kd_cls={ep_cls / max(n_b, 1):.4f} kd_feat={ep_feat / max(n_b, 1):.4f} "
            f"fg={ep_fg / max(n_b, 1):.1f} act={ep_act / max(n_b, 1):.3f} "
            f"lr={lr:.6f} | {time.time() - ep_t0:.1f}s"
        )
        last = global_step >= total_steps
        if last or ep % eval_every_epochs == 0:
            m, preds = P.evaluate_single_stream(
                student,
                val_recs,
                val_coco,
                modality="sonar",
                level="d0",
                batch_size=16,
                device=device,
                workers=0,
                pin_memory=False,
            )
            val_history[str(global_step)] = {"d0": m}
            msg += (
                f" | Val1531 mAP={m['mAP'] * 100:.2f}% AP50={m['AP50'] * 100:.2f}% "
                f"AP75={m['AP75'] * 100:.2f}%"
            )
            tmp_ckpt = out_dir / "last_full.tmp.pth"
            torch.save(
                {
                    "epoch": ep,
                    "global_step": global_step,
                    "model": student.state_dict(),
                    "optimizer": opt.state_dict(),
                    "val_history": val_history,
                    "kd_history": kd_history,
                },
                str(tmp_ckpt),
            )
            tmp_ckpt.replace(ckpt_last)
            if last:
                final_preds = preds
        print(msg, flush=True)

    teacher_sha_end = sha256_file(teacher_ckpt)
    if teacher_sha_end != teacher_sha_start:
        raise RuntimeError(f"Teacher checkpoint SHA changed during training: {teacher_sha_start} != {teacher_sha_end}")

    raw_path = out_dir / f"raw_epoch_{total_steps}steps.pth"
    torch.save({"state_dict": student.state_dict(), "updates": global_step}, str(raw_path))

    if final_preds is None:
        _, final_preds = P.evaluate_single_stream(
            student,
            val_recs,
            val_coco,
            modality="sonar",
            level="d0",
            batch_size=16,
            device=device,
            workers=0,
            pin_memory=False,
        )
    P.write_json(out_dir / "val1531_d0_predictions.json", final_preds)

    final_pooled = P.coco_eval(val_coco, final_preds)
    per_class_ap = {
        regime.CLASS_NAMES[c - 1]: P.coco_eval(val_coco, final_preds, cat_ids=[c])
        for c in (1, 2, 3)
    }
    regime_breakdown = compute_val1531_regime_breakdown(val_recs, final_preds)

    status: Dict[str, Any] = {
        "arm": arm,
        "method_name": "W5-SelfKD-Spatial" if arm == "self-kd" else "W5-DABLOG-Spatial",
        "modality": "sonar",
        "arch": "s",
        "deterministic": deterministic,
        "total_steps": total_steps,
        "updates": global_step,
        "steps_per_epoch": steps_per_epoch,
        "epochs_completed": ep,
        "batch_size": batch_size,
        "seed": seed,
        "use_flip": True,
        "sonar_aug": True,
        "lambda_cls": LAMBDA_CLS,
        "lambda_feat": LAMBDA_FEAT,
        "tau_z": TAU_Z,
        "min_obj": MIN_OBJ,
        "train_pairs": len(train_recs),
        "val_pairs": len(val_recs),
        "split_dir": str(regime.SPLIT_DIR),
        "init_ckpt": str(regime.COCO_S_CKPT),
        "init_sha256": init_sha,
        "init_info": init_info,
        "teacher_ckpt": str(teacher_ckpt),
        "teacher_sha256_start": teacher_sha_start,
        "teacher_sha256_end": teacher_sha_end,
        "teacher_unchanged": teacher_sha_start == teacher_sha_end,
        "raw_ckpt": str(raw_path),
        "raw_sha256": sha256_file(raw_path),
        "elapsed_seconds": time.time() - t0,
        "gpu": torch.cuda.get_device_name(0),
        "val_history": val_history,
        "kd_history": kd_history,
        "final_pooled": final_pooled,
        "final_per_class": per_class_ap,
        "final_fixed_op": regime.fixed_op_metrics(gt_map, final_preds),
        "final_unseen_regime": regime_breakdown["unseen_regime"],
        "final_gray_fog": regime_breakdown["gray_fog"],
        "final_per_regime": regime_breakdown["per_regime"],
        "new_test_read": False,
        "source_test_read": False,
        "test_content_read": False,
    }
    P.write_json(out_dir / "status.json", status)
    print(
        json.dumps(
            {
                "arm": arm,
                "seed": seed,
                "final_pooled": final_pooled,
                "unseen_AP50": regime_breakdown["unseen_regime"]["AP50"],
                "gray_fog_AP50": regime_breakdown["gray_fog"].get("AP50"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    return raw_path


def main() -> None:
    register_mmdet()
    parser = ArgumentParser()
    parser.add_argument("--selftest-only", action="store_true")
    parser.add_argument("--jobs", type=str, default="", help="Comma-separated arm:seed pairs (e.g. self-kd:0,self-kd:1)")
    parser.add_argument("--total-steps", type=int, default=9050)
    parser.add_argument("--eval-every-epochs", type=int, default=10)
    args = parser.parse_args()

    os.environ["UXO_DETERMINISTIC"] = "1"
    run_root, out_root = configure_paths()

    if args.selftest_only:
        print("PHASE preflight", flush=True)
        run_selftest(run_root, out_root)
        print("PHASE preflight-passed", flush=True)
        return

    selftest_path = out_root / "selftest.json"
    if not selftest_path.is_file() or not P.read_json(selftest_path).get("passed"):
        raise RuntimeError(f"Missing passed selftest at {selftest_path}; run --selftest-only first")

    if not args.jobs.strip():
        raise ValueError("Provide --jobs or --selftest-only")

    for job in args.jobs.split(","):
        job = job.strip()
        if not job:
            continue
        arm, seed_s = job.split(":")
        seed = int(seed_s)
        if arm not in ("self-kd", "dablog-kd"):
            raise ValueError(f"Unknown arm {arm!r}")
        out_dir = out_root / arm / f"seed{seed}"
        if (out_dir / "status.json").is_file():
            print(f"PHASE completed {arm}-seed{seed}", flush=True)
            continue
        print(f"PHASE training {arm}-seed{seed}", flush=True)
        train_arm_spatial_kd(
            run_root=run_root,
            out_root=out_root,
            arm=arm,
            seed=seed,
            total_steps=args.total_steps,
            batch_size=8,
            eval_every_epochs=args.eval_every_epochs,
        )
        print(f"PHASE completed {arm}-seed{seed}", flush=True)


if __name__ == "__main__":
    main()
