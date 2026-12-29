"""Wave 8A (UXO-Wave8-SF-DQE-Pilot): 3-seed controlled pilot for Spatial-Frequency DQE (SF-DQE).

Pre-registration: experiment/plans/wave8-sf-dqe-frequency-pilot-20261227.md
Unique change vs existing DQE-v2 (52,898 params):
  - Replace 6-dim spatial-only `u_iqm` with 9-dim Spatial-Frequency `u_sf_iqm`
    (original 6 spatial dims + 3 zero-parameter 320x180 2D-FFT physical dims:
     log_ultra_to_mid, spectral roll-off slope alpha, AC/DC log energy ratio).
  - Trainable parameters: 52,898 -> 52,994 (+96 params in iqm_proj[0]).
  - Frozen sonar backbones (B0 / B0-SonarAug), frozen Bcam-deg-regime, training turbidity
    spectrum (TRAIN_P25_LEVELS incl. generic 8% noise_fail, zero OOD marine snow/mud/d5),
    BayesianLogOddsGate beta=(1.0, 12.0, 8.0), son_cls_drop=0.25, epochs=20 (3,620 steps)
    are 100% unchanged.

Arms (Stage 8A, seed 0..2):
  - w8-b0-sfdqe-nogconf : Frozen B0 + SF-DQE (g_eff = g_vis, without g_conf)  [vs wave1/w1-1-nogconf]
  - w8-sonaraug-sfdqe   : Frozen B0-SonarAug + full SF-DQE                    [vs wave2-sonaraug-lite]
  - w8-b0-sfdqe         : Frozen B0 + full SF-DQE                             [vs 8seed-b8 / pilot B0+DA-BLOG]

Hard red lines:
  - Strictly read-only on Train1445 / Val1531; NEVER reads Test1449 (test_content_read = False).
  - Never overwrites historical wave1 / wave2 / 8seed-b8 directories.
  - Outputs to runs/uxo-sonar-regime-fusion-lite/wave8-sf-dqe-pilot/<arm>/seed<seed>/.
"""
from __future__ import annotations

import json
import math
import sys
import time
from argparse import ArgumentParser
from hashlib import blake2b
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pycocotools.coco import COCO
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))

import da_cmold_phase27 as lite  # noqa: E402
import run_uxo_sonar_regime_shift as regime  # noqa: E402
from da_cmold_models import compute_spatial_freq_iqm_vec  # noqa: E402
from da_cmold_phase2 import OOD_LEVELS, degrade_any_bgr  # noqa: E402
from da_cmold_phase25 import (  # noqa: E402
    TRAIN_P25_LEVELS,
    ConfidenceCoupledDQE,
    collate_p25,
    make_generic_noise_fail_bgr,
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

BETA = (1.0, 12.0, 8.0)
IQM_DIM = 9
ALL_10_LEVELS = tuple(LEVELS) + tuple(OOD_LEVELS)


class PairedSFPhase25Dataset(Dataset):
    """Exact bit-for-bit counterpart of PairedPhase25Dataset using 9-dim SF-IQM."""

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

        iqm_deg = compute_spatial_freq_iqm_vec(cam_deg) if cam_valid else np.zeros(IQM_DIM, dtype=np.float32)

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
            iqm_d0 = compute_spatial_freq_iqm_vec(cam_bgr_d0)
            item["cam_img_d0"] = torch.from_numpy(cam_d0_pad).permute(2, 0, 1).float()
            item["iqm_vec_d0"] = torch.from_numpy(iqm_d0).float()
        return item


class SFDACMOLDLiteModel(lite.DACMOLDLiteModel):
    """DA-BLOG upgraded with 9-dim Spatial-Frequency DQE (52,994 trainable params)."""

    def __init__(
        self,
        num_classes: int = 3,
        beta_min: float = BETA[0],
        beta_max: float = BETA[1],
        beta_init: float = BETA[2],
        nogconf: bool = False,
    ):
        super().__init__(num_classes=num_classes, beta_min=beta_min, beta_max=beta_max, beta_init=beta_init)
        self.dqe = ConfidenceCoupledDQE(
            neck_channels=128,
            num_levels=3,
            iqm_dim=IQM_DIM,
            conf_dim=4,
            conf_low=0.05,
            conf_high=0.25,
        )
        self.nogconf = bool(nogconf)
        if self.nogconf:
            orig_fwd = self.dqe.forward

            def _fwd_nogconf(cam_feats, iqm_vec, cam_conf, camera_valid=None, cam_img_max=None):
                _, g_vis = orig_fwd(
                    cam_feats, iqm_vec, cam_conf, camera_valid=camera_valid, cam_img_max=cam_img_max
                )
                return g_vis, g_vis

            self.dqe.forward = _fwd_nogconf


def _gate_stats(vals: List[float], prefix: str) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        f"{prefix}_mean": float(np.mean(arr)),
        f"{prefix}_std": float(np.std(arr)),
        f"{prefix}_p95": float(np.percentile(arr, 95)),
        f"{prefix}_max": float(np.max(arr)),
        f"{prefix}_gt005_frac": float(np.mean(arr > 0.05)),
        f"{prefix}_gt010_frac": float(np.mean(arr > 0.10)),
    }


@torch.no_grad()
def evaluate_sf_lite_levels(
    model: SFDACMOLDLiteModel,
    val_recs: List[Dict[str, Any]],
    son_coco: COCO,
    device: torch.device,
    levels: Sequence[str] = ALL_10_LEVELS,
    out_dir: Optional[Path] = None,
    split_label: str = "val1531",
) -> Dict[str, Any]:
    model.eval()
    sweep: Dict[str, Any] = {}
    for lv in levels:
        ds = PairedSFPhase25Dataset(val_recs, train=False, fixed_level=lv, return_d0_pair=False)
        dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=False, collate_fn=collate_p25)
        preds: List[Dict[str, Any]] = []
        g_eff_list: List[float] = []
        g_vis_list: List[float] = []
        for batch in dl:
            out = model.forward_detailed(
                batch["son_imgs"].to(device, non_blocking=False),
                batch["cam_imgs"].to(device, non_blocking=False),
                batch["iqm_vecs"].to(device, non_blocking=False),
                batch["cam_valid_hw"],
                camera_valid=batch["cam_valid"].to(device, non_blocking=False),
            )
            outs = model.sonar.bbox_head.predict_by_feat(
                *out["fused_outs"], batch_img_metas=batch["son_metas"], rescale=True
            )
            preds.extend(preds_to_coco(outs, [m["image_id"] for m in batch["son_metas"]]))
            g_eff_list.extend(out["gate"].detach().cpu().tolist())
            g_vis_list.extend(out["gate_vis"].detach().cpu().tolist())

        m = coco_eval(son_coco, preds)
        ge = _gate_stats(g_eff_list, "gate")
        gv = _gate_stats(g_vis_list, "gvis")
        sweep[lv] = {**m, **ge, **gv}
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            write_json(out_dir / f"{split_label}_{lv}_predictions.json", preds)
        print(
            f"  [{split_label} {lv:15s}] mAP={m['mAP']*100:5.2f}% AP50={m['AP50']*100:6.2f}% "
            f"AP75={m['AP75']*100:5.2f}% | g_eff={ge['gate_mean']:.4f} (p95={ge['gate_p95']:.4f}, max={ge['gate_max']:.4f}) "
            f"| g_vis={gv['gvis_mean']:.4f} (max={gv['gvis_max']:.4f})",
            flush=True,
        )

    summary: Dict[str, Any] = {}
    if all(lv in sweep for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")):
        g_seq = [sweep[lv]["gate_mean"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")]
        ap50_seq = [sweep[lv]["AP50"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")]
        summary["mean_d0_dinf"] = float(np.mean([sweep[lv]["mAP"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")]))
        summary["mean_d1_d3"] = float(np.mean([sweep[lv]["mAP"] for lv in ("d1", "d2", "d3")]))
        summary["activity_d0_minus_dinf"] = sweep["d0"]["mAP"] - sweep["dinf"]["mAP"]
        summary["ap50_d0_minus_dinf"] = sweep["d0"]["AP50"] - sweep["dinf"]["AP50"]
        summary["ap75_d0_minus_dinf"] = sweep["d0"]["AP75"] - sweep["dinf"]["AP75"]
        summary["gate_strict_monotonic"] = all(g_seq[i] > g_seq[i + 1] for i in range(len(g_seq) - 1))
        summary["ap50_strict_monotonic"] = all(ap50_seq[i] > ap50_seq[i + 1] for i in range(len(ap50_seq) - 1))
        summary["gate_dinf_mean"] = sweep["dinf"]["gate_mean"]
    if "cast" in sweep and "d0" in sweep:
        summary["gate_cast_abs_diff"] = abs(sweep["cast"]["gate_mean"] - sweep["d0"]["gate_mean"])
    return {"levels": sweep, "summary": summary}


@torch.no_grad()
def benchmark_latency_sf_lite(
    model: SFDACMOLDLiteModel,
    device: torch.device,
    sample_bgr: Optional[np.ndarray] = None,
    n_runs: int = 100,
) -> Dict[str, float]:
    model.eval()
    son = torch.randn(1, 3, 640, 640, device=device)
    cam = torch.randn(1, 3, 640, 640, device=device).abs() + 1.0
    iqm = torch.ones(1, IQM_DIM, device=device)
    meta = [{"img_shape": (640, 186), "ori_shape": (441, 128), "pad_shape": (640, 640), "scale_factor": (1.45, 1.45)}]
    for _ in range(15):
        model.predict(son, cam, iqm, [(360, 640)], meta, camera_valid=torch.ones(1, device=device))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model.predict(son, cam, iqm, [(360, 640)], meta, camera_valid=torch.ones(1, device=device))
    torch.cuda.synchronize()
    gpu_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    res = {"ms_per_frame": gpu_ms, "fps": 1000.0 / gpu_ms}
    if sample_bgr is not None:
        for _ in range(5):
            compute_spatial_freq_iqm_vec(sample_bgr)
        t1 = time.perf_counter()
        for _ in range(n_runs):
            compute_spatial_freq_iqm_vec(sample_bgr)
        iqm_ms = (time.perf_counter() - t1) * 1000.0 / n_runs
        res["sf_iqm_cpu_ms"] = iqm_ms
        res["total_ms_with_sf_iqm"] = gpu_ms + iqm_ms
        res["total_fps_with_sf_iqm"] = 1000.0 / (gpu_ms + iqm_ms)
    return res


def resolve_arm_backbone(arm: str, seed: int, run_root: Path) -> Tuple[Path, bool]:
    if arm == "w8-b0-sfdqe-nogconf":
        return run_root / "inputs" / f"b0-sonar-seed{seed}.pth", True
    if arm == "w8-b0-sfdqe":
        return run_root / "inputs" / f"b0-sonar-seed{seed}.pth", False
    if arm == "w8-sonaraug-sfdqe":
        return run_root / "wave2/b0-sonaraug" / f"seed{seed}" / "raw_epoch_9050steps.pth", False
    raise ValueError(f"Unknown Wave 8 arm: {arm!r}")


def run_selftest(run_root: Path, out_root: Path) -> None:
    print("PHASE preflight", flush=True)
    set_seed(0)
    device = torch.device("cuda")
    out_root.mkdir(parents=True, exist_ok=True)

    train_recs = regime.load_split_records("train")
    val_recs = regime.load_split_records("val")
    assert len(train_recs) == 1445 and len(val_recs) == 1531
    train_ids = {r["sample_id"] for r in train_recs}
    val_ids = {r["sample_id"] for r in val_recs}
    train_recs_set = {r["recording"] for r in train_recs}
    val_recs_set = {r["recording"] for r in val_recs}
    assert len(train_ids & val_ids) == 0
    assert len(train_recs_set & val_recs_set) == 0

    b0_ckpt = run_root / "inputs/b0-sonar-seed0.pth"
    sa_ckpt = run_root / "wave2/b0-sonaraug/seed0/raw_epoch_9050steps.pth"
    cam_ckpt = run_root / "bcam-deg-regime/raw_epoch_9050steps.pth"
    for p in (b0_ckpt, sa_ckpt, cam_ckpt):
        if not p.is_file():
            raise FileNotFoundError(p)

    # Gate 4 (physical boundary checks on real Val1531 frame)
    sample_rec = val_recs[0]
    bgr_d0 = cv2.imread(sample_rec["camera_path"], cv2.IMREAD_COLOR)
    assert bgr_d0 is not None
    sid0 = sample_rec["sample_id"]
    bgr_cast = degrade_any_bgr(bgr_d0, sample_id=sid0, level="cast", seed=0)
    bgr_snow = degrade_any_bgr(bgr_d0, sample_id=sid0, level="ood_marine_snow", seed=0)
    bgr_zero = np.zeros_like(bgr_d0)

    v_zero = compute_spatial_freq_iqm_vec(bgr_zero)
    v_d0 = compute_spatial_freq_iqm_vec(bgr_d0)
    v_cast = compute_spatial_freq_iqm_vec(bgr_cast)
    v_snow = compute_spatial_freq_iqm_vec(bgr_snow)

    zero_max = float(np.max(np.abs(v_zero)))
    cast_freq_diff = float(np.max(np.abs(v_cast[6:9] - v_d0[6:9])))
    assert v_zero.shape == (9,) and zero_max == 0.0, f"Black frame SF-IQM non-zero: {v_zero}"
    assert cast_freq_diff < 0.01, f"Cast freq3 drift too large: {cast_freq_diff}"
    assert float(v_snow[6]) > float(v_d0[6]), f"Expected marine snow u6 > d0 u6: {v_snow[6]} vs {v_d0[6]}"
    assert float(v_snow[7]) < float(v_d0[7]), f"Expected marine snow u7 (slope) < d0 u7: {v_snow[7]} vs {v_d0[7]}"

    # Prepare 4-sample batch
    ds = PairedSFPhase25Dataset(train_recs[:8], train=True, seed=0, always_clear=False, return_d0_pair=True)
    batch = collate_p25([ds[i] for i in range(4)])
    son_imgs = batch["son_imgs"].to(device)
    cam_imgs_d0 = batch["cam_imgs_d0"].to(device)
    iqm_vecs_d0 = batch["iqm_vecs_d0"].to(device)
    cam_valid_hw = batch["cam_valid_hw"]
    gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]
    assert iqm_vecs_d0.shape == (4, 9)

    model = SFDACMOLDLiteModel(num_classes=3, beta_min=BETA[0], beta_max=BETA[1], beta_init=BETA[2], nogconf=False).to(device)
    model.load_branches(sa_ckpt, cam_ckpt)
    model.eval()

    with torch.no_grad():
        ref_cls, ref_box, ref_obj = model.sonar.forward_head(son_imgs)

        # Gate 3: dinf & camera_valid=False exact zero bypass
        out_z = model.forward_detailed(
            son_imgs, torch.zeros_like(cam_imgs_d0), torch.zeros_like(iqm_vecs_d0),
            cam_valid_hw, camera_valid=torch.zeros(4, device=device),
        )
        out_f = model.forward_detailed(
            son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw, camera_valid=torch.zeros(4, device=device),
        )
        diff_dinf = max(
            max((a - b).abs().max().item() for a, b in zip(out_z["fused_outs"][0], ref_cls)),
            max((a - b).abs().max().item() for a, b in zip(out_z["fused_outs"][1], ref_box)),
            max((a - b).abs().max().item() for a, b in zip(out_z["fused_outs"][2], ref_obj)),
        )
        diff_vfalse = max(
            max((a - b).abs().max().item() for a, b in zip(out_f["fused_outs"][0], ref_cls)),
            max((a - b).abs().max().item() for a, b in zip(out_f["fused_outs"][1], ref_box)),
            max((a - b).abs().max().item() for a, b in zip(out_f["fused_outs"][2], ref_obj)),
        )
        assert float(out_z["gate_vis"].abs().max().item()) == 0.0
        assert float(out_z["gate"].abs().max().item()) == 0.0
        assert float(out_f["gate_vis"].abs().max().item()) == 0.0
        assert float(out_f["gate"].abs().max().item()) == 0.0
        assert diff_dinf == 0.0 and diff_vfalse == 0.0

        # Gate 2: Zero bbox & zero objectness perturbation when active
        out_act = model.forward_detailed(
            son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw, camera_valid=torch.ones(4, device=device),
        )
        act_cls_diff = max((a - b).abs().max().item() for a, b in zip(out_act["fused_outs"][0], ref_cls))
        act_box_diff = max((a - b).abs().max().item() for a, b in zip(out_act["fused_outs"][1], ref_box))
        act_obj_diff = max((a - b).abs().max().item() for a, b in zip(out_act["fused_outs"][2], ref_obj))
        assert act_cls_diff > 1e-4 and act_box_diff == 0.0 and act_obj_diff == 0.0

        # Gate 6: forward_detailed + predict_by_feat equivalence with model.predict
        preds_a = model.sonar.bbox_head.predict_by_feat(*out_act["fused_outs"], batch_img_metas=batch["son_metas"], rescale=True)
        preds_b, g_b = model.predict(son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw, batch["son_metas"], camera_valid=torch.ones(4, device=device))
        eq_gate_diff = float((out_act["gate"] - g_b).abs().max().item())
        eq_pred_diff = max(
            float((pa.scores - pb.scores).abs().max().item()) if len(pa.scores) > 0 else 0.0
            for pa, pb in zip(preds_a, preds_b)
        )
        assert eq_gate_diff == 0.0 and eq_pred_diff == 0.0

    # Gate 1 & 5: Param count == 52,994, non-zero grad on freq cols 6:9, frozen branches immutable
    params = model.configure_trainable()
    n_trainable = sum(p.numel() for p in params)
    assert n_trainable == 52994, f"Expected 52994 trainable params, got {n_trainable}"
    model.set_train_modes()
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-3)
    snap_son = [p.detach().clone() for p in model.sonar.parameters()]
    snap_cam = [p.detach().clone() for p in model.camera.parameters()]

    s_out = model.forward_detailed(son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw, camera_valid=torch.ones(4, device=device))
    det_losses = model.sonar.bbox_head.loss_by_feat(*s_out["fused_outs"], gts, batch["son_metas"])
    loss = det_losses["loss_cls"] + 0.5 * F.smooth_l1_loss(s_out["gate_vis"], torch.full((4,), 0.85, device=device))
    assert torch.isfinite(loss)
    opt.zero_grad(set_to_none=True)
    loss.backward()

    iqm_w_grad = model.dqe.base.iqm_proj[0].weight.grad
    assert iqm_w_grad is not None and iqm_w_grad.shape == (32, 13)
    grad_spatial6 = float(iqm_w_grad[:, 0:6].norm().item())
    grad_freq3 = float(iqm_w_grad[:, 6:9].norm().item())
    grad_conf4 = float(iqm_w_grad[:, 9:13].norm().item())
    assert math.isfinite(grad_freq3) and grad_freq3 > 0.0, f"Zero/invalid grad on freq cols 6:9: {grad_freq3}"
    opt.step()

    son_delta = max((p.detach() - p0).abs().max().item() for p, p0 in zip(model.sonar.parameters(), snap_son))
    cam_delta = max((p.detach() - p0).abs().max().item() for p, p0 in zip(model.camera.parameters(), snap_cam))
    assert son_delta == 0.0 and cam_delta == 0.0
    assert not any(p.grad is not None for p in model.sonar.parameters())
    assert not any(p.grad is not None for p in model.camera.parameters())

    lat = benchmark_latency_sf_lite(model, device, sample_bgr=bgr_d0, n_runs=50)

    report = {
        "experiment": "UXO-Wave8-SF-DQE-Pilot",
        "b0_s0_sha256": file_sha256(b0_ckpt),
        "b0_sonaraug_s0_sha256": file_sha256(sa_ckpt),
        "bcam_deg_sha256": file_sha256(cam_ckpt),
        "trainable_params": n_trainable,
        "total_params": sum(p.numel() for p in model.parameters()),
        "split_isolation": {
            "train_count": len(train_recs),
            "val_count": len(val_recs),
            "sample_overlap": 0,
            "recording_overlap": 0,
            "test_content_read": False,
        },
        "freq_feature_physical_checks": {
            "sample_id": sid0,
            "black_frame_max_abs": zero_max,
            "cast_vs_d0_freq3_max_diff": cast_freq_diff,
            "d0_freq3": [round(float(x), 5) for x in v_d0[6:9]],
            "cast_freq3": [round(float(x), 5) for x in v_cast[6:9]],
            "marine_snow_freq3": [round(float(x), 5) for x in v_snow[6:9]],
        },
        "zero_poison_gate": {"dinf_max_diff": diff_dinf, "camera_valid_false_max_diff": diff_vfalse},
        "zero_box_obj_perturbation_gate": {
            "active_cls_diff": act_cls_diff,
            "active_bbox_diff": act_box_diff,
            "active_obj_diff": act_obj_diff,
        },
        "eval_equivalence_gate": {"gate_diff": eq_gate_diff, "pred_score_diff": eq_pred_diff},
        "grad_flow_step0": {
            "iqm_proj_spatial6_grad_norm": grad_spatial6,
            "iqm_proj_freq3_grad_norm": grad_freq3,
            "iqm_proj_conf4_grad_norm": grad_conf4,
            "cls_gate_beta_grad": float(model.cls_gate.beta_logit.grad.abs().item()),
        },
        "frozen_immutability": {"sonar_max_delta": son_delta, "camera_max_delta": cam_delta},
        "latency_probe": lat,
        "test_content_read": False,
        "passed": True,
    }
    write_json(out_root / "selftest.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print("PHASE preflight-passed", flush=True)


def train_sf_dqe_arm(arm: str, seed: int, run_root: Path, out_root: Path) -> None:
    job_tag = f"{arm}-seed{seed}"
    out_dir = out_root / arm / f"seed{seed}"
    if (out_dir / "status.json").is_file():
        print(f"PHASE completed {job_tag}", flush=True)
        return

    selftest_path = out_root / "selftest.json"
    if not selftest_path.is_file() or not read_json(selftest_path).get("passed"):
        raise RuntimeError(f"Missing passed Wave 8 selftest at {selftest_path}")

    set_seed(seed)
    device = torch.device("cuda")
    sonar_ckpt, nogconf = resolve_arm_backbone(arm, seed, run_root)
    cam_ckpt = run_root / "bcam-deg-regime/raw_epoch_9050steps.pth"
    if not sonar_ckpt.is_file():
        raise FileNotFoundError(sonar_ckpt)
    if not cam_ckpt.is_file():
        raise FileNotFoundError(cam_ckpt)

    sonar_sha = file_sha256(sonar_ckpt)
    cam_sha = file_sha256(cam_ckpt)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_recs = regime.load_split_records("train")
    val_recs = regime.load_split_records("val")
    assert len(train_recs) == 1445 and len(val_recs) == 1531
    son_coco = regime.build_gt_coco(val_recs, "sonar")

    model = SFDACMOLDLiteModel(
        num_classes=3, beta_min=BETA[0], beta_max=BETA[1], beta_init=BETA[2], nogconf=nogconf
    ).to(device)
    model.load_branches(sonar_ckpt, cam_ckpt)
    params = model.configure_trainable()
    assert sum(p.numel() for p in params) == 52994
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-3)

    img_cache = preload_image_bytes(train_recs, ["sonar_path", "camera_path"])
    ds = PairedSFPhase25Dataset(
        train_recs, train=True, seed=seed, always_clear=False,
        return_d0_pair=False, son_cls_drop_prob=0.25, img_cache=img_cache,
    )
    epochs = 20
    batch_size = 8
    steps_per_epoch = math.ceil(len(ds) / batch_size)
    total_steps = epochs * steps_per_epoch

    print(f"PHASE training {job_tag}", flush=True)
    t0 = time.time()
    global_step = 0
    val_hist: Dict[str, Any] = {}
    for ep in range(epochs):
        ds.epoch = ep
        gen = torch.Generator()
        gen.manual_seed(seed * 1000 + ep)
        dl = DataLoader(
            ds, batch_size=batch_size, shuffle=True, num_workers=0,
            pin_memory=False, collate_fn=collate_p25, generator=gen,
        )
        model.set_train_modes()
        ep_cls = ep_dqe = 0.0
        n_b = 0
        ep_t0 = time.time()
        lr_now = 3e-4
        for batch in dl:
            lr_now = cosine_lr(global_step, total_steps, 3e-4, 3e-4 * 0.05)
            opt.param_groups[0]["lr"] = lr_now

            son_imgs = batch["son_imgs"].to(device, non_blocking=False)
            cam_imgs = batch["cam_imgs"].to(device, non_blocking=False)
            iqm_vecs = batch["iqm_vecs"].to(device, non_blocking=False)
            cam_valid = batch["cam_valid"].to(device, non_blocking=False)
            dqe_tgt = batch["dqe_target"].to(device, non_blocking=False)
            gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]
            scale = 1.0 - 0.75 * batch["son_cls_drop"].to(device, non_blocking=False)

            out = model.forward_detailed(
                son_imgs, cam_imgs, iqm_vecs, batch["cam_valid_hw"],
                camera_valid=cam_valid, sonar_cls_scale=scale,
            )
            det_losses = model.sonar.bbox_head.loss_by_feat(*out["fused_outs"], gts, batch["son_metas"])
            loss_cls = det_losses["loss_cls"]

            v_mask = cam_valid > 0.5
            loss_dqe = (
                F.smooth_l1_loss(out["gate_vis"][v_mask], dqe_tgt[v_mask])
                if v_mask.any()
                else son_imgs.new_zeros(())
            )
            loss = loss_cls + 0.5 * loss_dqe
            if not torch.isfinite(loss):
                raise RuntimeError(f"[{job_tag}] Non-finite loss at ep {ep+1}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            opt.step()

            ep_cls += float(loss_cls.item())
            ep_dqe += float(loss_dqe.item())
            n_b += 1
            global_step += 1
            if global_step == 1:
                print(f"FIRST UPDATE loss={float(loss):.6f}", flush=True)

        beta_v = float(model.cls_gate.current_beta().item())
        print(
            f"[SF-DQE-Lite s{seed}] ep {ep+1:02d}/{epochs} | step {global_step}/{total_steps} | "
            f"cls={ep_cls/n_b:.4f} dqe={ep_dqe/n_b:.4f} beta={beta_v:.3f} | lr={lr_now:.6f} | {time.time()-ep_t0:.1f}s",
            flush=True,
        )
        if (ep + 1) == epochs:
            val_hist[str(ep + 1)] = evaluate_sf_lite_levels(
                model, val_recs, son_coco, device,
                levels=ALL_10_LEVELS, out_dir=out_dir, split_label="val1531",
            )

    raw_path = out_dir / f"raw_epoch_{epochs}.pth"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arm": arm,
            "iqm_dim": IQM_DIM,
            "nogconf": nogconf,
            "epochs": epochs,
            "updates": global_step,
        },
        str(raw_path),
    )
    sample_bgr = cv2.imread(val_recs[0]["camera_path"], cv2.IMREAD_COLOR)
    lat = benchmark_latency_sf_lite(model, device, sample_bgr=sample_bgr, n_runs=100)
    status = {
        "experiment": "UXO-Wave8-SF-DQE-Pilot",
        "arm": arm,
        "seed": seed,
        "iqm_dim": IQM_DIM,
        "nogconf": nogconf,
        "b0_ckpt": str(sonar_ckpt),
        "b0_sha256": sonar_sha,
        "bcam_deg_sha256": cam_sha,
        "epochs": epochs,
        "updates": global_step,
        "total_steps": total_steps,
        "learned_beta": float(model.cls_gate.current_beta().item()),
        "trainable_params": sum(p.numel() for p in params),
        "total_params": sum(p.numel() for p in model.parameters()),
        "latency_rtx5090": lat,
        "raw_ckpt": str(raw_path),
        "raw_sha256": file_sha256(raw_path),
        "elapsed_seconds": time.time() - t0,
        "val_history": val_hist,
        "final_val1531": val_hist[str(epochs)],
        "test_content_read": False,
    }
    write_json(out_dir / "status.json", status)
    print(f"PHASE completed {job_tag}", flush=True)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--selftest-only", action="store_true")
    parser.add_argument("--jobs", type=str, default="", help="Comma-separated arm:seed pairs")
    args = parser.parse_args()

    inputs = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    run_root = ROOT / "runs/uxo-sonar-regime-fusion-lite"
    out_root = run_root / "wave8-sf-dqe-pilot"
    out_root.mkdir(parents=True, exist_ok=True)

    if args.selftest_only:
        run_selftest(run_root, out_root)
        return

    if not args.jobs.strip():
        raise ValueError("Provide --selftest-only or --jobs arm:seed,...")

    for job in args.jobs.split(","):
        job = job.strip()
        if not job:
            continue
        arm, seed_s = job.split(":")
        train_sf_dqe_arm(arm.strip(), int(seed_s), run_root, out_root)
    print("PHASE lane-completed", flush=True)


if __name__ == "__main__":
    main()
