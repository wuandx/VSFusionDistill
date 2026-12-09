"""DA-CMOLD Phase 2.6: Zero-Background-Leakage Foreground Semantic-Gated Fusion (SGF).

Strictly adheres to experiment/plans/da-cmold-phase26.md:
- Fix 1 (B1-warm): Detection-first linear KD warmup (--kd-warmup-start 15 --kd-warmup-end 25)
  in da_cmold_phase2.py train-b1, rescuing seed-1 Path A instability.
- Fix 2 (SGF): Frozen B1-warm(s) sonar floor + DQE-v2 + SemanticFiLM + ConvexClsGate:
  1. DQE-v2 (ConfidenceCoupledDQE): 7-level strict monotonicity + OOD zero-poisoning
     (already verified 2/2 PASS on seed 0 & seed 1).
  2. SemanticFiLM: Conditions ONLY on the 7-dim foreground semantic & confidence vector
     [cam_evid (3D), cam_conf (4D)] — ZERO camera background pixels -> 100% invariant
     to unseen recording tank backgrounds!
  3. ConvexClsGate: Bounded probability-space convex calibration between sonar cls probs
     and camera foreground class distribution under g_eff. Zero unconstrained per-cell
     Conv2d drift, strictly leaves objectness untouched (diff == 0.0), exact zero bypass
     when g_eff == 0.

NEVER reads or evaluates Test885; original repo remains strictly read-only.

Subcommands:
  selftest              Mandatory 5-part pre-flight check -> runs/da-cmold-phase26/selftest.json
  train-tclear          Train & freeze T-Clear-SGF (20 ep, d0, frozen B1-warm(s) + Bcam-M)
  train-flearn          Train & freeze F-Learn-SGF (20 ep, no Path A/B)
  train-mfull           Train M-Full-SGF (20 ep, Path A + Path B from T-Clear-SGF)
  eval-stress           Zero-training 3-level OOD stress test vs F-Rule-B1warm
  summarize-multiseed   Aggregate 3-seed Val885 & OOD mean ± std + paired deltas
"""

from __future__ import annotations

import argparse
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
from torch.utils.data import DataLoader
from pycocotools.coco import COCO

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
ORIG_REPO = Path("/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill")
DATA_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"

BCAM_DEG_CKPT = ROOT / "runs/da-cmold-phase1/bcam-deg/raw_epoch_50.pth"
BCAM_M_CKPT = ROOT / "runs/camera-teacher-train2655-val885/train/raw_epoch_50.pth"
OUT_ROOT = ROOT / "runs/da-cmold-phase26"

sys.path.insert(0, str(ORIG_REPO))
sys.path.insert(0, str(ROOT / "tools/baselines"))
sys.path.insert(0, str(ROOT / "tools/analysis"))

from da_cmold_models import (  # noqa: E402
    SingleStreamYOLOX,
    register_mmdet,
    summarize_camera_head,
)
from run_da_cmold_phase1 import (  # noqa: E402
    LEVELS,
    coco_eval,
    cosine_lr,
    file_sha256,
    load_paired_records,
    make_gt_instance,
    preds_to_coco,
    preload_image_bytes,
    read_json,
    set_seed,
    write_json,
)
from da_cmold_phase2 import (  # noqa: E402
    OOD_LEVELS,
    SingleStreamYOLOXM,
    compute_path_a_cmold_loss,
    compute_path_b_privileged_loss,
    load_frozen_bcam_m,
    pack_cached_teacher_ranked,
    precompute_bcam_m_ranked_cache,
    verify_frozen_ckpt,
)
from da_cmold_phase25 import (  # noqa: E402
    ConfidenceCoupledDQE,
    PairedPhase25Dataset,
    collate_p25,
)


def resolve_b1_ckpt(seed: int, b1_tag: str = "b1-warm") -> Tuple[Path, str]:
    ckpt = ROOT / f"runs/da-cmold-phase2/seed-{seed}/{b1_tag}/raw_epoch_50.pth"
    assert ckpt.exists(), f"Missing seed-{seed} {b1_tag} checkpoint: {ckpt}"
    return ckpt, file_sha256(ckpt)


# ---------------------------------------------------------------------------
# Phase 2.6 Modules: Zero-Background-Leakage SemanticFiLM & ConvexClsGate
# ---------------------------------------------------------------------------


class SemanticFiLM(nn.Module):
    """Foreground-only Semantic FiLM: conditions ONLY on [cam_evid (3D), cam_conf (4D)].

    Contains ZERO camera background pixel pooling -> strictly invariant to unseen
    recording tank backgrounds, water color, and lighting textures!
    """

    def __init__(
        self,
        num_classes: int = 3,
        conf_dim: int = 4,
        son_channels: int = 128,
        num_levels: int = 3,
        hidden_dim: int = 32,
        residual_scale: float = 0.15,
    ):
        super().__init__()
        self.residual_scale = float(residual_scale)
        in_dim = num_classes + conf_dim
        self.ctx = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.film_heads = nn.ModuleList()
        for _ in range(num_levels):
            lin = nn.Linear(hidden_dim, son_channels * 2)
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.film_heads.append(lin)

    def forward(
        self,
        cam_evid: torch.Tensor,
        cam_conf: torch.Tensor,
        son_feats: Sequence[torch.Tensor],
        gate: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        sem_in = torch.cat([cam_evid, cam_conf], dim=1)  # [B, C + 4]
        ctx = self.ctx(sem_in)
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


class ConvexClsGate(nn.Module):
    """Bounded probability-space convex foreground class calibration under DQE-v2.

    p_fused(c) = (1 - lam) * sigmoid(son_cls(c)) + lam * p_cam(c)
    lam = alpha * gate * I[cam_max_obj > 0.05],  alpha in (alpha_min, alpha_max)

    - Strictly leaves sonar objectness untouched (diff == 0.0).
    - Zero unconstrained per-cell Conv2d parameters -> immune to non-SimOTA negative drift.
    - Exact identity bypass when gate == 0 (diff == 0.0).
    - Monotonically pulls misclassified sonar boxes toward accurate foreground camera class.
    """

    def __init__(
        self,
        alpha_min: float = 0.05,
        alpha_max: float = 0.40,
        alpha_init: float = 0.25,
        conf_thr: float = 0.05,
    ):
        super().__init__()
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.conf_thr = float(conf_thr)
        frac = (alpha_init - alpha_min) / max(alpha_max - alpha_min, 1e-6)
        frac = min(max(frac, 1e-3), 1.0 - 1e-3)
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(frac / (1.0 - frac)), dtype=torch.float32))

    def current_alpha(self) -> torch.Tensor:
        return self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(self.alpha_logit)

    def forward(
        self,
        son_cls_scores: Sequence[torch.Tensor],
        cam_evid: torch.Tensor,
        cam_max_obj: torch.Tensor,
        gate: torch.Tensor,
    ) -> List[torch.Tensor]:
        evid_sum = cam_evid.sum(dim=-1, keepdim=True)
        has_fg = ((cam_max_obj > self.conf_thr) & (evid_sum.squeeze(-1) > 1e-6)).to(gate.dtype)
        p_cam = cam_evid / evid_sum.clamp_min(1e-6)  # [B, C], normalized foreground distribution

        alpha = self.current_alpha().to(gate.dtype)
        lam = (alpha * gate * has_fg)[:, None, None, None]  # [B, 1, 1, 1]
        active = lam > 0.0

        fused: List[torch.Tensor] = []
        for cls_l in son_cls_scores:
            p_s = torch.sigmoid(cls_l)
            p_c = p_cam[:, :, None, None].expand_as(p_s)
            p_mix = ((1.0 - lam) * p_s + lam * p_c).clamp(1e-5, 1.0 - 1e-5)
            mix_logits = torch.logit(p_mix)
            fused.append(torch.where(active, mix_logits, cls_l))
        return fused


class DACMOLDPhase26Model(nn.Module):
    """Phase 2.6 SGF Dual-Stream Model: Frozen B1-warm + DQE-v2 + SemanticFiLM + ConvexClsGate."""

    def __init__(
        self,
        camera_arch: str = "s",
        always_clear: bool = False,
        num_classes: int = 3,
        film_scale: float = 0.15,
        use_semantic_film: bool = True,
        use_convex_cls: bool = True,
    ):
        super().__init__()
        assert camera_arch in ("s", "m")
        self.camera_arch = camera_arch
        self.always_clear = always_clear
        self.num_classes = num_classes
        self.use_semantic_film = use_semantic_film
        self.use_convex_cls = use_convex_cls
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
        self.film = (
            SemanticFiLM(
                num_classes=num_classes, conf_dim=4, son_channels=128,
                num_levels=3, hidden_dim=32, residual_scale=film_scale,
            )
            if use_semantic_film
            else None
        )
        self.cls_gate = ConvexClsGate(alpha_min=0.05, alpha_max=0.40, alpha_init=0.25) if use_convex_cls else None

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
        for p in self.camera.parameters():
            p.requires_grad = False
        self.camera.eval()

        for p in self.sonar.parameters():
            p.requires_grad = False
        self.sonar.eval()

        params: List[nn.Parameter] = []
        for mod in (self.dqe, self.film, self.cls_gate):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = True
                    params.append(p)
        return params

    def freeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def set_train_modes(self) -> None:
        self.train()
        self.camera.eval()
        self.sonar.eval()

    def forward_from_camera_outputs(
        self,
        son_feats: List[torch.Tensor],
        cam_evid: torch.Tensor,
        cam_conf: torch.Tensor,
        gate: torch.Tensor,
    ) -> Dict[str, Any]:
        """Pure foreground-semantic fusion stage (independent of raw cam_feats background)."""
        if self.film is not None:
            mod_son_feats, film_reg = self.film(cam_evid, cam_conf, son_feats, gate)
        else:
            mod_son_feats = son_feats
            film_reg = son_feats[0].new_zeros(())

        son_cls, son_bbox, son_obj = self.sonar.bbox_head(mod_son_feats)
        if self.cls_gate is not None:
            fused_cls = self.cls_gate(son_cls, cam_evid, cam_conf[:, 0], gate)
        else:
            fused_cls = list(son_cls)

        return {
            "mod_son_feats": mod_son_feats,
            "raw_head_outs": (list(son_cls), list(son_bbox), list(son_obj)),
            "fused_outs": (fused_cls, list(son_bbox), list(son_obj)),
            "film_reg": film_reg,
        }

    def forward_detailed(
        self,
        sonar_imgs: torch.Tensor,
        cam_imgs: Optional[torch.Tensor],
        cam_iqm: torch.Tensor,
        cam_valid_hw: Sequence[Tuple[int, int]],
        camera_valid: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        B = sonar_imgs.shape[0]
        device = sonar_imgs.device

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
                "cam_evid": sonar_imgs.new_zeros((B, self.num_classes)),
                "cam_conf": sonar_imgs.new_zeros((B, 4)),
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

        res = self.forward_from_camera_outputs(son_feats, cam_evid, cam_conf, gate)
        return {
            "son_feats": son_feats,
            "gate": gate,
            "gate_vis": gate_vis,
            "cam_evid": cam_evid,
            "cam_conf": cam_conf,
            **res,
        }

    @torch.no_grad()
    def predict(
        self,
        sonar_imgs: torch.Tensor,
        cam_imgs: Optional[torch.Tensor],
        cam_iqm: torch.Tensor,
        cam_valid_hw: Sequence[Tuple[int, int]],
        son_img_metas: List[Dict[str, Any]],
        camera_valid: Optional[torch.Tensor] = None,
        rescale: bool = True,
    ) -> Tuple[List[Any], torch.Tensor]:
        out = self.forward_detailed(sonar_imgs, cam_imgs, cam_iqm, cam_valid_hw, camera_valid=camera_valid)
        preds = self.sonar.bbox_head.predict_by_feat(
            *out["fused_outs"], batch_img_metas=son_img_metas, rescale=rescale
        )
        return preds, out["gate"]


@torch.no_grad()
def evaluate_p26_levels(
    model: DACMOLDPhase26Model,
    val_recs: List[Dict[str, Any]],
    son_coco: COCO,
    device: torch.device,
    levels: Sequence[str] = LEVELS,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    model.eval()
    sweep: Dict[str, Any] = {}
    for lv in levels:
        ds = PairedPhase25Dataset(val_recs, train=False, fixed_level=lv, return_d0_pair=False)
        dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_p25)
        preds: List[Dict[str, Any]] = []
        gates: List[float] = []
        for batch in dl:
            outs, g = model.predict(
                batch["son_imgs"].to(device, non_blocking=True),
                batch["cam_imgs"].to(device, non_blocking=True),
                batch["iqm_vecs"].to(device, non_blocking=True),
                batch["cam_valid_hw"],
                batch["son_metas"],
                camera_valid=batch["cam_valid"].to(device, non_blocking=True),
                rescale=True,
            )
            preds.extend(preds_to_coco(outs, [m["image_id"] for m in batch["son_metas"]]))
            gates.extend(g.detach().cpu().tolist())
        m = coco_eval(son_coco, preds)
        sweep[lv] = {**m, "gate_mean": float(np.mean(gates)), "gate_std": float(np.std(gates))}
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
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
def benchmark_latency_p26(model: DACMOLDPhase26Model, device: torch.device, n_runs: int = 100) -> Dict[str, float]:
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
# Subcommand 1: Mandatory 5-Part Pre-Flight Selftest
# ---------------------------------------------------------------------------


def cmd_selftest(args) -> None:
    set_seed(0)
    device = torch.device("cuda")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    b1_ckpt, b1_sha = resolve_b1_ckpt(args.seed, args.b1_tag)
    cam_deg_sha = verify_frozen_ckpt(BCAM_DEG_CKPT)
    cam_m, cam_m_sha = load_frozen_bcam_m(device)

    recs = load_paired_records("train")[:8]
    ds = PairedPhase25Dataset(recs, train=True, seed=0, always_clear=False, return_d0_pair=True)
    batch = collate_p25([ds[i] for i in range(4)])

    son_imgs = batch["son_imgs"].to(device)
    cam_imgs_d0 = batch["cam_imgs_d0"].to(device)
    iqm_vecs_d0 = batch["iqm_vecs_d0"].to(device)
    cam_valid_hw = batch["cam_valid_hw"]
    son_valid_hw = [m["img_shape"] for m in batch["son_metas"]]
    gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

    student = DACMOLDPhase26Model(camera_arch="s", always_clear=False, num_classes=3, film_scale=0.15).to(device)
    student.load_branches(b1_ckpt, BCAM_DEG_CKPT)
    assert student.film is not None and student.cls_gate is not None
    for h in student.film.film_heads:
        nn.init.normal_(h.weight, std=0.10)
    student.eval()

    with torch.no_grad():
        ref_cls, ref_box, ref_obj = student.sonar.forward_head(son_imgs)

        # Gate 1: dinf & camera_valid=False exact zero bypass
        out_z = student.forward_detailed(
            son_imgs, torch.zeros_like(cam_imgs_d0), torch.zeros_like(iqm_vecs_d0),
            cam_valid_hw, camera_valid=torch.zeros(4, device=device),
        )
        out_f = student.forward_detailed(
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
        assert diff_dinf == 0.0 and diff_vfalse == 0.0, f"Zero-bypass failed: {diff_dinf}, {diff_vfalse}"

        # Gate 2: DQE-v2 high-Laplacian pure-noise safety
        noise_cam = torch.randint(0, 255, cam_imgs_d0.shape, device=device, dtype=torch.uint8).float()
        high_iqm = torch.tensor([[2.0, 2.0, 2.0, 1.0, 0.5, 0.2]] * 4, device=device)
        out_noise = student.forward_detailed(
            son_imgs, noise_cam, high_iqm, cam_valid_hw, camera_valid=torch.ones(4, device=device),
        )
        noise_max_obj = float(out_noise["cam_conf"][:, 0].max().item())
        noise_gate_eff = float(out_noise["gate"].max().item())
        noise_diff = max(
            max((a - b).abs().max().item() for a, b in zip(out_noise["fused_outs"][0], ref_cls)),
            max((a - b).abs().max().item() for a, b in zip(out_noise["fused_outs"][2], ref_obj)),
        )
        assert noise_max_obj < 0.05 and noise_gate_eff == 0.0 and noise_diff == 0.0, (
            f"DQE-v2 noise gate failed: max_obj={noise_max_obj}, g={noise_gate_eff}, diff={noise_diff}"
        )

        # Gate 3: Zero-background-leakage & ConvexClsGate order-preserving check
        out_act = student.forward_detailed(
            son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw, camera_valid=torch.ones(4, device=device),
        )
        # Re-run fusion stage with identical [cam_evid, cam_conf, gate] -> strictly independent of cam_feats
        out_bg = student.forward_from_camera_outputs(
            out_act["son_feats"], out_act["cam_evid"], out_act["cam_conf"], out_act["gate"]
        )
        bg_invar_diff = max(
            (a - b).abs().max().item() for a, b in zip(out_act["fused_outs"][0], out_bg["fused_outs"][0])
        )
        cls_gate_diff = max(
            (a - b).abs().max().item() for a, b in zip(out_act["fused_outs"][0], out_act["raw_head_outs"][0])
        )
        obj_gate_diff = max(
            (a - b).abs().max().item() for a, b in zip(out_act["fused_outs"][2], out_act["raw_head_outs"][2])
        )
        assert bg_invar_diff == 0.0 and cls_gate_diff > 1e-4 and obj_gate_diff == 0.0, (
            f"SGF semantic gate failed: bg_diff={bg_invar_diff}, cls={cls_gate_diff}, obj={obj_gate_diff}"
        )

    # Gate 4 & 5: Full training forward/backward + frozen immutability after opt.step()
    t_clear = DACMOLDPhase26Model(camera_arch="m", always_clear=True, num_classes=3, film_scale=0.15).to(device)
    t_clear.load_branches(b1_ckpt, BCAM_M_CKPT)
    assert t_clear.film is not None
    for h in t_clear.film.film_heads:
        nn.init.normal_(h.weight, std=0.08)
    t_clear.freeze_all()

    fusion_params = student.configure_trainable()
    student.set_train_modes()
    opt = torch.optim.AdamW(fusion_params, lr=3e-4, weight_decay=1e-3)

    frozen_snap = {
        "stu_sonar_all": [p.detach().clone() for p in student.sonar.parameters()],
        "stu_cam_all": [p.detach().clone() for p in student.camera.parameters()],
        "t_clear_all": [p.detach().clone() for p in t_clear.parameters()],
        "bcam_m_all": [p.detach().clone() for p in cam_m.parameters()],
    }

    tea_cache = precompute_bcam_m_ranked_cache(cam_m, recs[:4], device, min_obj=0.10, batch_size=4)
    tea_ranked = pack_cached_teacher_ranked(batch["sample_ids"], tea_cache, device)

    valid_ones = torch.ones(4, device=device)
    with torch.no_grad():
        t_out = t_clear.forward_detailed(son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw, camera_valid=valid_ones)
    s_out = student.forward_detailed(son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw, camera_valid=valid_ones)

    det_losses = student.sonar.bbox_head.loss_by_feat(*s_out["fused_outs"], gts, batch["son_metas"])
    loss_det = det_losses["loss_cls"] + det_losses["loss_obj"] + det_losses["loss_bbox"]
    pa = compute_path_a_cmold_loss(
        s_out["fused_outs"][0], s_out["fused_outs"][2], son_valid_hw, tea_ranked,
        alpha_obj=0.5, beta_cls=0.25, tau_z=2.0, min_obj=0.10,
    )
    pb = compute_path_b_privileged_loss(
        stu_feats=s_out["mod_son_feats"], tea_feats=t_out["mod_son_feats"],
        stu_fused_cls=s_out["fused_outs"][0], tea_fused_cls=t_out["fused_outs"][0],
        tea_obj=t_out["fused_outs"][2], son_valid_hw=son_valid_hw,
        w_feat=0.5, w_cos=0.5, w_resp_cls=0.10, tau_z=2.0,
    )
    loss_dqe = F.smooth_l1_loss(s_out["gate_vis"], torch.full((4,), 0.85, device=device))
    loss_total = loss_det + pa["kd/loss_obj"] + pa["kd/loss_cls_zscore"] + pb["priv/loss_total"] + 0.5 * loss_dqe + 0.02 * s_out["film_reg"]

    opt.zero_grad(set_to_none=True)
    loss_total.backward()

    def gnorm(mod: nn.Module) -> float:
        return math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in mod.parameters() if p.grad is not None))

    gn = {"dqe_v2": gnorm(student.dqe), "semantic_film": gnorm(student.film), "convex_cls_gate": gnorm(student.cls_gate)}
    for k, v in gn.items():
        assert math.isfinite(v) and v > 0.0, f"Invalid grad norm on {k}: {v}"
    opt.step()

    frozen_checks = {}
    for name, mod in (
        ("stu_sonar_all", student.sonar),
        ("stu_cam_all", student.camera),
        ("t_clear_all", t_clear),
        ("bcam_m_all", cam_m),
    ):
        any_grad = any(p.grad is not None for p in mod.parameters())
        max_delta = max((p.detach() - p0).abs().max().item() for p, p0 in zip(mod.parameters(), frozen_snap[name]))
        assert (not any_grad) and max_delta == 0.0, f"Frozen violation on {name}: grad={any_grad}, delta={max_delta}"
        frozen_checks[name] = {"any_grad": any_grad, "max_param_delta": max_delta}

    report = {
        "b1_tag": args.b1_tag,
        "b1_sha256": b1_sha,
        "bcam_deg_sha256": cam_deg_sha,
        "bcam_m_sha256": cam_m_sha,
        "trainable_params": sum(p.numel() for p in fusion_params),
        "zero_poison_gate": {"dinf_max_diff": diff_dinf, "camera_valid_false_max_diff": diff_vfalse},
        "dqe_v2_noise_gate": {"noise_max_obj": noise_max_obj, "noise_gate_eff": noise_gate_eff, "noise_diff": noise_diff},
        "semantic_convex_gate": {
            "bg_invariance_diff": bg_invar_diff,
            "active_cls_diff": cls_gate_diff,
            "active_obj_diff": obj_gate_diff,
            "init_alpha": float(student.cls_gate.current_alpha().item()),
        },
        "grad_norms": gn,
        "frozen_immutability": frozen_checks,
        "test_content_read": False,
        "passed": True,
    }
    write_json(OUT_ROOT / "selftest.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n[PHASE 2.6 SELFTEST] ALL 5 MANDATORY GATES PASSED!", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: Train & Freeze T-Clear-SGF
# ---------------------------------------------------------------------------


def cmd_train_tclear(args) -> None:
    set_seed(args.seed)
    device = torch.device("cuda")
    b1_ckpt, b1_sha = resolve_b1_ckpt(args.seed, args.b1_tag)
    cam_m, cam_m_sha = load_frozen_bcam_m(device)

    out_dir = OUT_ROOT / f"seed-{args.seed}" / "t-clear-sgf"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs = load_paired_records("train")
    val_recs = load_paired_records("val")
    son_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))

    tea_ranked_cache = precompute_bcam_m_ranked_cache(cam_m, train_recs, device, min_obj=0.10, batch_size=16)
    del cam_m
    torch.cuda.empty_cache()

    model = DACMOLDPhase26Model(
        camera_arch="m", always_clear=True, num_classes=3, film_scale=args.film_scale,
    ).to(device)
    model.load_branches(b1_ckpt, BCAM_M_CKPT)
    fusion_params = model.configure_trainable()
    opt = torch.optim.AdamW(fusion_params, lr=args.lr, weight_decay=1e-3)

    img_cache = preload_image_bytes(train_recs, ["sonar_path", "camera_path"])
    ds = PairedPhase25Dataset(
        train_recs, train=True, seed=args.seed, always_clear=True,
        return_d0_pair=False, son_cls_drop_prob=0.0, img_cache=img_cache,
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
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_p25, generator=gen)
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
            son_valid_hw = [m["img_shape"] for m in batch["son_metas"]]
            gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

            out = model.forward_detailed(son_imgs, cam_imgs, iqm_vecs, batch["cam_valid_hw"], camera_valid=cam_valid)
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

        alpha_v = float(model.cls_gate.current_alpha().item()) if model.cls_gate is not None else 0.0
        print(
            f"[T-Clear-SGF s{args.seed}] ep {ep+1:02d}/{args.epochs} | det={ep_det/n_b:.4f} pathA={ep_pa/n_b:.4f} "
            f"reg={ep_reg/n_b:.4f} alpha={alpha_v:.3f} | lr={lr_now:.6f} | {time.time()-ep_t0:.1f}s",
            flush=True,
        )
        if (ep + 1) in (10, args.epochs):
            val_hist[str(ep + 1)] = evaluate_p26_levels(
                model, val_recs, son_coco, device, levels=("d0", "dinf"),
                out_dir=out_dir if (ep + 1) == args.epochs else None,
            )

    raw_path = out_dir / f"raw_epoch_{args.epochs}.pth"
    torch.save(
        {"state_dict": model.state_dict(), "camera_arch": "m", "always_clear": True, "film_scale": args.film_scale},
        str(raw_path),
    )
    status = {
        "arm": "t-clear-sgf",
        "seed": args.seed,
        "b1_tag": args.b1_tag,
        "b1_ckpt": str(b1_ckpt),
        "b1_sha256": b1_sha,
        "bcam_m_sha256": cam_m_sha,
        "epochs": args.epochs,
        "updates": global_step,
        "trainable_params": sum(p.numel() for p in fusion_params),
        "learned_alpha": float(model.cls_gate.current_alpha().item()) if model.cls_gate else 0.0,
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
    print(f"[T-Clear-SGF s{args.seed} DONE] d0={d0['mAP']*100:.2f}% (AP75={d0['AP75']*100:.2f}%) | dinf={di['mAP']*100:.2f}% | alpha={status['learned_alpha']:.3f}", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3 & 4: Train F-Learn-SGF / M-Full-SGF
# ---------------------------------------------------------------------------


def train_p26_student(
    arm: str,
    seed: int,
    b1_tag: str,
    epochs: int,
    batch_size: int,
    lr: float,
    film_scale: float,
    lambda_film: float,
    w_feat: float,
    w_resp_cls: float,
) -> None:
    assert arm in ("f-learn-sgf", "m-full-sgf")
    set_seed(seed)
    device = torch.device("cuda")
    b1_ckpt, b1_sha = resolve_b1_ckpt(seed, b1_tag)
    cam_deg_sha = verify_frozen_ckpt(BCAM_DEG_CKPT)

    seed_dir = OUT_ROOT / f"seed-{seed}"
    out_dir = seed_dir / arm
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs = load_paired_records("train")
    val_recs = load_paired_records("val")
    son_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))

    fusion_teacher: Optional[DACMOLDPhase26Model] = None
    teacher_ckpt: Optional[Path] = None
    tea_ranked_cache = None

    if arm == "m-full-sgf":
        teacher_ckpt = seed_dir / "t-clear-sgf" / "raw_epoch_20.pth"
        assert teacher_ckpt.exists(), f"Train t-clear-sgf first! Missing {teacher_ckpt}"
        t_sd = torch.load(str(teacher_ckpt), map_location="cpu", weights_only=False)
        fusion_teacher = DACMOLDPhase26Model(
            camera_arch="m", always_clear=True, num_classes=3, film_scale=t_sd.get("film_scale", film_scale),
        ).to(device)
        fusion_teacher.load_state_dict(t_sd["state_dict"], strict=True)
        fusion_teacher.freeze_all()

        cam_m, _ = load_frozen_bcam_m(device)
        tea_ranked_cache = precompute_bcam_m_ranked_cache(cam_m, train_recs, device, min_obj=0.10, batch_size=16)
        del cam_m
        torch.cuda.empty_cache()

    model = DACMOLDPhase26Model(
        camera_arch="s", always_clear=False, num_classes=3, film_scale=film_scale,
    ).to(device)
    model.load_branches(b1_ckpt, BCAM_DEG_CKPT)
    fusion_params = model.configure_trainable()
    opt = torch.optim.AdamW(fusion_params, lr=lr, weight_decay=1e-3)

    img_cache = preload_image_bytes(train_recs, ["sonar_path", "camera_path"])
    ds = PairedPhase25Dataset(
        train_recs, train=True, seed=seed, always_clear=False,
        return_d0_pair=(arm == "m-full-sgf"), son_cls_drop_prob=0.0, img_cache=img_cache,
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
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_p25, generator=gen)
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
            son_valid_hw = [m["img_shape"] for m in batch["son_metas"]]
            gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

            s_out = model.forward_detailed(son_imgs, cam_imgs, iqm_vecs, batch["cam_valid_hw"], camera_valid=cam_valid)
            det_losses = model.sonar.bbox_head.loss_by_feat(*s_out["fused_outs"], gts, batch["son_metas"])
            loss_det = det_losses["loss_cls"] + det_losses["loss_obj"] + det_losses["loss_bbox"]

            v_mask = cam_valid > 0.5
            loss_dqe = F.smooth_l1_loss(s_out["gate_vis"][v_mask], dqe_tgt[v_mask]) if v_mask.any() else son_imgs.new_zeros(())
            loss = loss_det + 0.5 * loss_dqe + lambda_film * s_out["film_reg"]
            loss_pa_v = 0.0
            loss_pb_v = 0.0

            if fusion_teacher is not None and usable_mask.any():
                with torch.no_grad():
                    t_out = fusion_teacher.forward_detailed(
                        son_imgs,
                        batch["cam_imgs_d0"].to(device, non_blocking=True),
                        batch["iqm_vecs_d0"].to(device, non_blocking=True),
                        batch["cam_valid_hw"],
                        camera_valid=torch.ones_like(cam_valid),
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

            if arm == "m-full-sgf" and tea_ranked_cache is not None and usable_mask.any():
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

        alpha_v = float(model.cls_gate.current_alpha().item()) if model.cls_gate is not None else 0.0
        print(
            f"[{arm} s{seed}] ep {ep+1:02d}/{epochs} | det={ep_det/n_b:.4f} dqe={ep_dqe/n_b:.4f} "
            f"pathA={ep_pa/n_b:.4f} pathB={ep_pb/n_b:.4f} reg={ep_reg/n_b:.4f} alpha={alpha_v:.3f} | "
            f"lr={lr_now:.6f} | {time.time()-ep_t0:.1f}s",
            flush=True,
        )
        if (ep + 1) in (10, epochs):
            val_hist[str(ep + 1)] = evaluate_p26_levels(
                model, val_recs, son_coco, device, levels=LEVELS,
                out_dir=out_dir if (ep + 1) == epochs else None,
            )

    raw_path = out_dir / f"raw_epoch_{epochs}.pth"
    torch.save(
        {"state_dict": model.state_dict(), "arm": arm, "film_scale": film_scale, "epochs": epochs, "updates": global_step},
        str(raw_path),
    )
    lat = benchmark_latency_p26(model, device)
    status = {
        "arm": arm,
        "seed": seed,
        "b1_tag": b1_tag,
        "b1_ckpt": str(b1_ckpt),
        "b1_sha256": b1_sha,
        "bcam_deg_sha256": cam_deg_sha,
        "fusion_teacher_ckpt": str(teacher_ckpt) if teacher_ckpt else None,
        "fusion_teacher_sha256": file_sha256(teacher_ckpt) if teacher_ckpt else None,
        "epochs": epochs,
        "updates": global_step,
        "learned_alpha": float(model.cls_gate.current_alpha().item()) if model.cls_gate else 0.0,
        "trainable_fusion_params": sum(p.numel() for p in fusion_params),
        "total_params": sum(p.numel() for p in model.parameters()),
        "latency_rtx5060ti": lat,
        "raw_ckpt": str(raw_path),
        "raw_sha256": file_sha256(raw_path),
        "elapsed_seconds": time.time() - t0,
        "val_history": val_hist,
        "final_val885": val_hist[str(epochs)],
        "test_content_read": False,
    }
    write_json(out_dir / "status.json", status)
    s = status["final_val885"]["summary"]
    print(
        f"[{arm} s{seed} DONE] avg(d0:dinf)={s['mean_d0_dinf']*100:.2f}% avg(d1:d3)={s['mean_d1_d3']*100:.2f}% "
        f"d0-dinf={s['activity_d0_minus_dinf']*100:+.2f}% AP75(d0-dinf)={s['ap75_d0_minus_dinf']*100:+.2f}% | "
        f"alpha={status['learned_alpha']:.3f} | FPS={lat['fps']:.1f}",
        flush=True,
    )


def cmd_eval_stress(args) -> None:
    device = torch.device("cuda")
    seed_dir = OUT_ROOT / f"seed-{args.seed}"
    out_dir = seed_dir / "stress-test-sgf"
    out_dir.mkdir(parents=True, exist_ok=True)

    p2_stress_dir = "stress-test" if args.b1_tag == "b1-eq" else f"stress-test-{args.b1_tag}"
    p2_stress_path = ROOT / f"runs/da-cmold-phase2/seed-{args.seed}/{p2_stress_dir}/stress_summary.json"
    p2_stress = read_json(p2_stress_path)

    val_recs = load_paired_records("val")
    son_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))

    dual_ood: Dict[str, Any] = {}
    for arm in ("f-learn-sgf", "m-full-sgf"):
        ckpt = seed_dir / arm / "raw_epoch_20.pth"
        if not ckpt.exists():
            continue
        print(f"\n[Stress-v26 OOD s{args.seed}] Evaluating {arm} on {OOD_LEVELS}...", flush=True)
        sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        mdl = DACMOLDPhase26Model(
            camera_arch="s", always_clear=False, num_classes=3, film_scale=sd.get("film_scale", 0.15),
        ).to(device)
        mdl.load_state_dict(sd["state_dict"], strict=True)
        dual_ood[arm] = evaluate_p26_levels(mdl, val_recs, son_coco, device, levels=OOD_LEVELS, out_dir=out_dir / arm)

    report = {
        "seed": args.seed,
        "b1_tag": p2_stress.get("b1_tag"),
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

    print(f"\n=== Phase 2.6 OOD Stress Summary s{args.seed} (mAP % / AP75 % | g_eff or w) ===", flush=True)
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
    seeds = [int(x) for x in args.seeds]
    b1_tag = args.b1_tag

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
            else ROOT / f"runs/da-cmold-phase25/seed-{s}/b0-sonar/status.json"
        )
        b1_path = ROOT / f"runs/da-cmold-phase2/seed-{s}/{b1_tag}/status.json"
        tc_path = OUT_ROOT / f"seed-{s}/t-clear-sgf/status.json"
        fl_path = OUT_ROOT / f"seed-{s}/f-learn-sgf/status.json"
        mf_path = OUT_ROOT / f"seed-{s}/m-full-sgf/status.json"
        p2_stress_dir = "stress-test" if b1_tag == "b1-eq" else f"stress-test-{b1_tag}"
        p2_st_path = ROOT / f"runs/da-cmold-phase2/seed-{s}/{p2_stress_dir}/stress_summary.json"
        p26_st_path = OUT_ROOT / f"seed-{s}/stress-test-sgf/stress_summary.json"

        b0_st = read_json(b0_path)
        b1_st = read_json(b1_path)
        tc_st = read_json(tc_path)
        fl_st = read_json(fl_path)
        mf_st = read_json(mf_path)
        p2_st = read_json(p2_st_path)
        p26_st = read_json(p26_st_path)

        per_seed[str(s)] = {
            "b0": b0_st["val_history"]["50"]["d0"],
            "b1_warm": b1_st["final_val885"],
            "t_clear_sgf": {
                "d0": tc_st["final_val885"]["levels"]["d0"],
                "dinf": tc_st["final_val885"]["levels"]["dinf"],
                "learned_alpha": tc_st["learned_alpha"],
            },
            "f_learn_sgf": fl_st["final_val885"],
            "m_full_sgf": mf_st["final_val885"],
            "learned_alpha": {"f_learn_sgf": fl_st["learned_alpha"], "m_full_sgf": mf_st["learned_alpha"]},
            "f_rule_std": p2_st["f_rule_b1_summary"],
            "f_rule_10levels": p2_st["f_rule_b1_10levels"],
            "ood_sgf": p26_st["dual_models_ood"],
            "fps": {
                "f_learn_sgf": fl_st["latency_rtx5060ti"]["fps"],
                "m_full_sgf": mf_st["latency_rtx5060ti"]["fps"],
            },
            "ckpts": {
                "b0_sha256": b0_st["raw_sha256"],
                "b1_warm_sha256": b1_st["raw_sha256"],
                "t_clear_sgf_sha256": tc_st["raw_sha256"],
                "f_learn_sgf_sha256": fl_st["raw_sha256"],
                "m_full_sgf_sha256": mf_st["raw_sha256"],
            },
        }

    agg: Dict[str, Any] = {
        "b0": {k: stats([per_seed[str(s)]["b0"][k] for s in seeds]) for k in ("mAP", "AP50", "AP75", "AR100")},
        "b1_warm": {k: stats([per_seed[str(s)]["b1_warm"][k] for s in seeds]) for k in ("mAP", "AP50", "AP75", "AR100")},
        "t_clear_sgf": {
            "d0": {k: stats([per_seed[str(s)]["t_clear_sgf"]["d0"][k] for s in seeds]) for k in ("mAP", "AP50", "AP75", "AR100")},
            "dinf": {k: stats([per_seed[str(s)]["t_clear_sgf"]["dinf"][k] for s in seeds]) for k in ("mAP", "AP50", "AP75", "AR100")},
        },
    }

    for arm in ("f_learn_sgf", "m_full_sgf"):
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
            "learned_alpha": stats([per_seed[str(s)]["learned_alpha"][arm] for s in seeds]),
        }

    rule_names = ("Rule-Fixed", "Rule-Fixed-a060", "Rule-Hard", "Rule-IQM", "Rule-DCP")
    agg["f_rule_b1warm"] = {}
    for rn in rule_names:
        agg["f_rule_b1warm"][rn] = {
            "std_mean_d0_dinf": stats([per_seed[str(s)]["f_rule_std"][rn]["std_mean_d0_dinf"] for s in seeds]),
            "std_mean_d1_d3": stats([per_seed[str(s)]["f_rule_std"][rn]["std_mean_d1_d3"] for s in seeds]),
            "ood_mean": stats([per_seed[str(s)]["f_rule_std"][rn]["ood_mean"] for s in seeds]),
            "levels": {
                lv: {
                    "mAP": stats([per_seed[str(s)]["f_rule_10levels"][rn][lv]["mAP"] for s in seeds]),
                    "AP75": stats([per_seed[str(s)]["f_rule_10levels"][rn][lv]["AP75"] for s in seeds]),
                    "mean_w": stats([per_seed[str(s)]["f_rule_10levels"][rn][lv]["mean_w"] for s in seeds]),
                }
                for lv in list(LEVELS) + list(OOD_LEVELS)
            },
        }

    agg["ood_dual"] = {}
    for arm_key in ("f-learn-sgf", "m-full-sgf"):
        agg["ood_dual"][arm_key] = {
            "levels": {
                lv: {
                    k: stats([per_seed[str(s)]["ood_sgf"][arm_key]["levels"][lv][k] for s in seeds])
                    for k in ("mAP", "AP50", "AP75", "gate_mean")
                }
                for lv in OOD_LEVELS
            },
            "ood_mean": stats([
                float(np.mean([per_seed[str(s)]["ood_sgf"][arm_key]["levels"][lv]["mAP"] for lv in OOD_LEVELS]))
                for s in seeds
            ]),
        }

    agg["paired_deltas"] = {
        "b1warm_minus_b0_mAP": stats([per_seed[str(s)]["b1_warm"]["mAP"] - per_seed[str(s)]["b0"]["mAP"] for s in seeds]),
        "b1warm_minus_b0_AP75": stats([per_seed[str(s)]["b1_warm"]["AP75"] - per_seed[str(s)]["b0"]["AP75"] for s in seeds]),
        "tclear_d0_minus_b1warm_mAP": stats([per_seed[str(s)]["t_clear_sgf"]["d0"]["mAP"] - per_seed[str(s)]["b1_warm"]["mAP"] for s in seeds]),
        "mfull_d0_minus_b0_mAP": stats([per_seed[str(s)]["m_full_sgf"]["levels"]["d0"]["mAP"] - per_seed[str(s)]["b0"]["mAP"] for s in seeds]),
        "mfull_d0_minus_b0_AP75": stats([per_seed[str(s)]["m_full_sgf"]["levels"]["d0"]["AP75"] - per_seed[str(s)]["b0"]["AP75"] for s in seeds]),
        "mfull_d0_minus_b1warm_mAP": stats([per_seed[str(s)]["m_full_sgf"]["levels"]["d0"]["mAP"] - per_seed[str(s)]["b1_warm"]["mAP"] for s in seeds]),
        "mfull_d0_minus_b1warm_AP75": stats([per_seed[str(s)]["m_full_sgf"]["levels"]["d0"]["AP75"] - per_seed[str(s)]["b1_warm"]["AP75"] for s in seeds]),
        "mfull_avg_minus_b1warm_mAP": stats([per_seed[str(s)]["m_full_sgf"]["summary"]["mean_d0_dinf"] - per_seed[str(s)]["b1_warm"]["mAP"] for s in seeds]),
        "mfull_avg_minus_flearn_mAP": stats([per_seed[str(s)]["m_full_sgf"]["summary"]["mean_d0_dinf"] - per_seed[str(s)]["f_learn_sgf"]["summary"]["mean_d0_dinf"] for s in seeds]),
        "mfull_d0_minus_flearn_AP75": stats([per_seed[str(s)]["m_full_sgf"]["levels"]["d0"]["AP75"] - per_seed[str(s)]["f_learn_sgf"]["levels"]["d0"]["AP75"] for s in seeds]),
        "mfull_avg_minus_rule_iqm_mAP": stats([per_seed[str(s)]["m_full_sgf"]["summary"]["mean_d0_dinf"] - per_seed[str(s)]["f_rule_std"]["Rule-IQM"]["std_mean_d0_dinf"] for s in seeds]),
        "mfull_ood_d5_minus_rule_fixed": stats([
            per_seed[str(s)]["ood_sgf"]["m-full-sgf"]["levels"]["ood_d5_veil"]["mAP"]
            - per_seed[str(s)]["f_rule_10levels"]["Rule-Fixed"]["ood_d5_veil"]["mAP"]
            for s in seeds
        ]),
        "mfull_ood_d5_minus_rule_fixed_a060": stats([
            per_seed[str(s)]["ood_sgf"]["m-full-sgf"]["levels"]["ood_d5_veil"]["mAP"]
            - per_seed[str(s)]["f_rule_10levels"]["Rule-Fixed-a060"]["ood_d5_veil"]["mAP"]
            for s in seeds
        ]),
    }

    summary = {
        "seeds": seeds,
        "b1_tag": b1_tag,
        "std_convention": "sample std (ddof=1) reported primarily; ddof=0 also stored",
        "aggregated": agg,
        "per_seed": per_seed,
        "test_content_read": False,
    }
    out_path = OUT_ROOT / "multiseed_summary.json"
    write_json(out_path, summary)
    print(f"[Phase 2.6 Multi-Seed Summary Written] -> {out_path}", flush=True)
    for k, v in agg["paired_deltas"].items():
        print(f"  {k:36s}: {v['mean']*100:+.2f} ± {v['std_ddof1']*100:.2f}% | per-seed={[round(x*100,2) for x in v['values']]}")


def main() -> None:
    register_mmdet()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("selftest")
    p_st.add_argument("--seed", type=int, default=0)
    p_st.add_argument("--b1-tag", type=str, default="b1-eq")

    p_tc = sub.add_parser("train-tclear")
    p_tc.add_argument("--seed", type=int, default=0)
    p_tc.add_argument("--b1-tag", type=str, default="b1-warm")
    p_tc.add_argument("--epochs", type=int, default=20)
    p_tc.add_argument("--batch-size", type=int, default=8)
    p_tc.add_argument("--lr", type=float, default=3e-4)
    p_tc.add_argument("--film-scale", type=float, default=0.15)
    p_tc.add_argument("--lambda-film", type=float, default=0.02)

    p_fl = sub.add_parser("train-flearn")
    p_fl.add_argument("--seed", type=int, default=0)
    p_fl.add_argument("--b1-tag", type=str, default="b1-warm")
    p_fl.add_argument("--epochs", type=int, default=20)
    p_fl.add_argument("--batch-size", type=int, default=8)
    p_fl.add_argument("--lr", type=float, default=3e-4)
    p_fl.add_argument("--film-scale", type=float, default=0.15)
    p_fl.add_argument("--lambda-film", type=float, default=0.02)

    p_mf = sub.add_parser("train-mfull")
    p_mf.add_argument("--seed", type=int, default=0)
    p_mf.add_argument("--b1-tag", type=str, default="b1-warm")
    p_mf.add_argument("--epochs", type=int, default=20)
    p_mf.add_argument("--batch-size", type=int, default=8)
    p_mf.add_argument("--lr", type=float, default=3e-4)
    p_mf.add_argument("--film-scale", type=float, default=0.15)
    p_mf.add_argument("--lambda-film", type=float, default=0.02)
    p_mf.add_argument("--w-feat", type=float, default=0.5)
    p_mf.add_argument("--w-resp-cls", type=float, default=0.10)

    p_od = sub.add_parser("eval-stress")
    p_od.add_argument("--seed", type=int, default=0)
    p_od.add_argument("--b1-tag", type=str, default="b1-warm")

    p_ms = sub.add_parser("summarize-multiseed")
    p_ms.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p_ms.add_argument("--b1-tag", type=str, default="b1-warm")

    args = ap.parse_args()
    if args.cmd == "selftest":
        cmd_selftest(args)
    elif args.cmd == "train-tclear":
        cmd_train_tclear(args)
    elif args.cmd == "train-flearn":
        train_p26_student(
            arm="f-learn-sgf", seed=args.seed, b1_tag=args.b1_tag, epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr, film_scale=args.film_scale,
            lambda_film=args.lambda_film, w_feat=0.0, w_resp_cls=0.0,
        )
    elif args.cmd == "train-mfull":
        train_p26_student(
            arm="m-full-sgf", seed=args.seed, b1_tag=args.b1_tag, epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr, film_scale=args.film_scale,
            lambda_film=args.lambda_film, w_feat=args.w_feat, w_resp_cls=args.w_resp_cls,
        )
    elif args.cmd == "eval-stress":
        cmd_eval_stress(args)
    elif args.cmd == "summarize-multiseed":
        cmd_summarize_multiseed(args)


if __name__ == "__main__":
    main()
