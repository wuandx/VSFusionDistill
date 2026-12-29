"""DA-CMOLD Phase 2.7: DA-CMOLD-Lite (Frozen B0 + DQE-v2 + BayesianLogOddsGate, 52,898 params).

Strictly adheres to experiment/plans/da-cmold-phase27.md:
- Reuses 3-seed frozen pure-sonar B0 (Val885 64.02 ± 0.44% mAP, tightest & highest floor).
- Prunes SemanticFiLM (eliminating seed-2 AP75 bbox perturbation) & redundant Path B.
- Retains ONLY the two 3/3-seed-verified modules:
  1. ConfidenceCoupledDQE (DQE-v2): 7-level strict monotonicity, cast invariance, OOD zero-poisoning.
  2. BayesianLogOddsGate: log-odds foreground class agreement under g_eff, no saturation,
     no mass injected into background or unpredicted classes.
- Zero bbox modification (diff == 0.0), zero objectness modification (diff == 0.0),
  zero dinf / camera_valid=False / OOD noise drift (diff == 0.0).

This module NEVER reads or evaluates Test885; the one-shot scoring of the completed
models lives in score_da_cmold_phase27_test885.py. Original repo remains strictly read-only.

Subcommands:
  selftest              Mandatory 5-part pre-flight check -> runs/da-cmold-phase27/selftest.json
  eval-frule            Zero-training 10-level F-Rule-B0 baselines on B0(s)
  train-lite            Train DA-CMOLD-Lite (20 ep, 52,898 params) on frozen B0(s) + Bcam-deg
  eval-stress           Zero-training 3-level OOD stress test vs F-Rule-B0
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

import cv2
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
OUT_ROOT = ROOT / "runs/da-cmold-phase27"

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
    apply_rule_rescoring,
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
    degrade_any_bgr,
    verify_frozen_ckpt,
)
from da_cmold_phase25 import (  # noqa: E402
    ConfidenceCoupledDQE,
    PairedPhase25Dataset,
    collate_p25,
)


class BayesianLogOddsGate(nn.Module):
    """Bayesian Log-Odds foreground class agreement gate under DQE-v2.

    c_fused(c) = c_sonar(c) + beta * g_eff * I[cam_max_obj > 0.05] * (2 * p_cam(c) - 1)
    where beta in (beta_min, beta_max).

    Properties:
      - Zero probability clamping / saturation -> preserves full high-score ranking!
      - Zero mass injection into background/unpredicted classes -> zero FP spawning!
      - Strictly leaves sonar bbox and objectness untouched (diff == 0.0).
      - Exact identity bypass when g_eff == 0 (diff == 0.0).
    """

    def __init__(
        self,
        beta_min: float = 0.20,
        beta_max: float = 1.50,
        beta_init: float = 0.85,
        conf_thr: float = 0.05,
    ):
        super().__init__()
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)
        self.conf_thr = float(conf_thr)
        frac = (beta_init - beta_min) / max(beta_max - beta_min, 1e-6)
        frac = min(max(frac, 1e-3), 1.0 - 1e-3)
        self.beta_logit = nn.Parameter(torch.tensor(math.log(frac / (1.0 - frac)), dtype=torch.float32))

    def current_beta(self) -> torch.Tensor:
        return self.beta_min + (self.beta_max - self.beta_min) * torch.sigmoid(self.beta_logit)

    def forward(
        self,
        son_cls_scores: Sequence[torch.Tensor],
        cam_evid: torch.Tensor,
        cam_max_obj: torch.Tensor,
        gate: torch.Tensor,
    ) -> List[torch.Tensor]:
        evid_sum = cam_evid.sum(dim=-1, keepdim=True)
        has_fg = ((cam_max_obj > self.conf_thr) & (evid_sum.squeeze(-1) > 1e-6)).to(gate.dtype)
        p_cam = cam_evid / evid_sum.clamp_min(1e-6)  # [B, C]
        beta = self.current_beta().to(gate.dtype)
        w = (beta * gate * has_fg)[:, None, None, None]  # [B, 1, 1, 1]
        active = w > 0.0
        delta = w * (2.0 * p_cam[:, :, None, None] - 1.0)  # [B, C, 1, 1]
        return [torch.where(active, cl + delta, cl) for cl in son_cls_scores]


def resolve_b0_paths(seed: int) -> Tuple[Path, Path, Path, str]:
    """Return (ckpt_path, status_path, val_pred_path, sha256) for seed's frozen B0."""
    b0_dir = (
        ROOT / "runs/da-cmold-phase1/b0-sonar"
        if seed == 0
        else ROOT / f"runs/da-cmold-phase25/seed-{seed}/b0-sonar"
    )
    ckpt = b0_dir / "raw_epoch_50.pth"
    status = b0_dir / "status.json"
    preds = b0_dir / "val885_d0_predictions.json"
    assert ckpt.exists() and status.exists() and preds.exists(), f"Missing B0 artifacts in {b0_dir}"
    return ckpt, status, preds, file_sha256(ckpt)


# ---------------------------------------------------------------------------
# DA-CMOLD-Lite Model (Frozen B0 + Frozen Bcam-deg + DQE-v2 + BayesianLogOddsGate)
# ---------------------------------------------------------------------------


class DACMOLDLiteModel(nn.Module):
    """Minimal, zero-bbox-perturbation turbidity-aware detector (52,898 trainable params)."""

    def __init__(
        self,
        num_classes: int = 3,
        beta_min: float = 0.20,
        beta_max: float = 1.50,
        beta_init: float = 0.85,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.sonar = SingleStreamYOLOX(num_classes=num_classes)
        self.camera = SingleStreamYOLOX(num_classes=num_classes)
        self.dqe = ConfidenceCoupledDQE(neck_channels=128, num_levels=3, conf_low=0.05, conf_high=0.25)
        self.cls_gate = BayesianLogOddsGate(beta_min=beta_min, beta_max=beta_max, beta_init=beta_init)

    def load_branches(self, sonar_ckpt: Path, camera_ckpt: Path) -> None:
        s_sd = torch.load(str(sonar_ckpt), map_location="cpu", weights_only=False)
        self.sonar.load_state_dict(s_sd.get("state_dict", s_sd), strict=True)
        c_sd = torch.load(str(camera_ckpt), map_location="cpu", weights_only=False)
        self.camera.load_state_dict(c_sd.get("state_dict", c_sd), strict=True)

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

        # Entire frozen B0 runs under torch.no_grad() -> zero bbox/obj drift & 2x faster!
        with torch.no_grad():
            son_feats = self.sonar.extract_feat(sonar_imgs)
            son_cls, son_bbox, son_obj = self.sonar.bbox_head(son_feats)

        raw_outs = (list(son_cls), list(son_bbox), list(son_obj))
        if cam_imgs is None:
            gate = torch.zeros(B, device=device, dtype=sonar_imgs.dtype)
            return {
                "raw_head_outs": raw_outs,
                "fused_outs": raw_outs,
                "gate": gate,
                "gate_vis": gate,
                "cam_evid": sonar_imgs.new_zeros((B, self.num_classes)),
                "cam_conf": sonar_imgs.new_zeros((B, 4)),
            }

        cam_img_max = cam_imgs.amax(dim=(1, 2, 3))
        with torch.no_grad():
            cam_feats = self.camera.extract_feat(cam_imgs)
            cam_cls, _, cam_obj = self.camera.bbox_head(cam_feats)
            cam_evid, cam_conf = summarize_camera_head(cam_cls, cam_obj, cam_valid_hw)

        gate, gate_vis = self.dqe(
            cam_feats=cam_feats,
            iqm_vec=cam_iqm,
            cam_conf=cam_conf,
            camera_valid=camera_valid,
            cam_img_max=cam_img_max,
        )
        cls_for_fusion = son_cls if sonar_cls_scale is None else [
            score * sonar_cls_scale[:, None, None, None] for score in son_cls
        ]
        fused_cls = self.cls_gate(cls_for_fusion, cam_evid, cam_conf[:, 0], gate)

        return {
            "raw_head_outs": raw_outs,
            "fused_outs": (fused_cls, list(son_bbox), list(son_obj)),
            "gate": gate,
            "gate_vis": gate_vis,
            "cam_evid": cam_evid,
            "cam_conf": cam_conf,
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
def evaluate_lite_levels(
    model: DACMOLDLiteModel,
    val_recs: List[Dict[str, Any]],
    son_coco: COCO,
    device: torch.device,
    levels: Sequence[str] = LEVELS,
    out_dir: Optional[Path] = None,
    split_label: str = "val885",
    workers: int = 4,
    pin_memory: bool = True,
) -> Dict[str, Any]:
    model.eval()
    sweep: Dict[str, Any] = {}
    for lv in levels:
        ds = PairedPhase25Dataset(val_recs, train=False, fixed_level=lv, return_d0_pair=False)
        dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=workers, pin_memory=pin_memory, collate_fn=collate_p25)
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
            write_json(out_dir / f"{split_label}_{lv}_predictions.json", preds)
        print(
            f"  [{split_label} {lv:15s}] mAP={m['mAP']*100:5.2f}% AP50={m['AP50']*100:6.2f}% "
            f"AP75={m['AP75']*100:5.2f}% | g_eff={sweep[lv]['gate_mean']:.4f} ± {sweep[lv]['gate_std']:.4f}",
            flush=True,
        )

    summary: Dict[str, Any] = {}
    if all(lv in sweep for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")):
        g_seq = [sweep[lv]["gate_mean"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")]
        summary["mean_d0_dinf"] = float(np.mean([sweep[lv]["mAP"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")]))
        summary["mean_d1_d3"] = float(np.mean([sweep[lv]["mAP"] for lv in ("d1", "d2", "d3")]))
        summary["activity_d0_minus_dinf"] = sweep["d0"]["mAP"] - sweep["dinf"]["mAP"]
        summary["ap50_d0_minus_dinf"] = sweep["d0"]["AP50"] - sweep["dinf"]["AP50"]
        summary["ap75_d0_minus_dinf"] = sweep["d0"]["AP75"] - sweep["dinf"]["AP75"]
        summary["gate_strict_monotonic"] = all(g_seq[i] > g_seq[i + 1] for i in range(len(g_seq) - 1))
        summary["gate_dinf_mean"] = sweep["dinf"]["gate_mean"]
    if "cast" in sweep and "d0" in sweep:
        summary["gate_cast_abs_diff"] = abs(sweep["cast"]["gate_mean"] - sweep["d0"]["gate_mean"])
    return {"levels": sweep, "summary": summary}


@torch.no_grad()
def benchmark_latency_lite(model: DACMOLDLiteModel, device: torch.device, n_runs: int = 100) -> Dict[str, float]:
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


def cmd_selftest(args, *, beta=(0.20, 1.50, 0.85)) -> None:
    set_seed(0)
    device = torch.device("cuda")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    b0_ckpt, _, _, b0_sha = resolve_b0_paths(0)
    cam_deg_sha = verify_frozen_ckpt(BCAM_DEG_CKPT)

    recs = load_paired_records("train")[:8]
    ds = PairedPhase25Dataset(recs, train=True, seed=0, always_clear=False, return_d0_pair=True)
    batch = collate_p25([ds[i] for i in range(4)])

    son_imgs = batch["son_imgs"].to(device)
    cam_imgs_d0 = batch["cam_imgs_d0"].to(device)
    iqm_vecs_d0 = batch["iqm_vecs_d0"].to(device)
    cam_valid_hw = batch["cam_valid_hw"]
    gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

    model = DACMOLDLiteModel(num_classes=3, beta_min=beta[0], beta_max=beta[1], beta_init=beta[2]).to(device)
    model.load_branches(b0_ckpt, BCAM_DEG_CKPT)
    model.eval()

    with torch.no_grad():
        ref_cls, ref_box, ref_obj = model.sonar.forward_head(son_imgs)

        # Gate 1: dinf & camera_valid=False exact zero bypass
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
        assert diff_dinf == 0.0 and diff_vfalse == 0.0

        # Gate 2: DQE-v2 high-Laplacian pure-noise safety
        noise_cam = torch.randint(0, 255, cam_imgs_d0.shape, device=device, dtype=torch.uint8).float()
        high_iqm = torch.tensor([[2.0, 2.0, 2.0, 1.0, 0.5, 0.2]] * 4, device=device)
        out_noise = model.forward_detailed(
            son_imgs, noise_cam, high_iqm, cam_valid_hw, camera_valid=torch.ones(4, device=device),
        )
        noise_max_obj = float(out_noise["cam_conf"][:, 0].max().item())
        noise_gate_eff = float(out_noise["gate"].max().item())
        noise_diff = max((a - b).abs().max().item() for a, b in zip(out_noise["fused_outs"][0], ref_cls))
        assert noise_max_obj < 0.05 and noise_gate_eff == 0.0 and noise_diff == 0.0

        # Gate 3: Zero bbox & zero objectness perturbation when active
        out_act = model.forward_detailed(
            son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw, camera_valid=torch.ones(4, device=device),
        )
        act_cls_diff = max((a - b).abs().max().item() for a, b in zip(out_act["fused_outs"][0], ref_cls))
        act_box_diff = max((a - b).abs().max().item() for a, b in zip(out_act["fused_outs"][1], ref_box))
        act_obj_diff = max((a - b).abs().max().item() for a, b in zip(out_act["fused_outs"][2], ref_obj))
        assert act_cls_diff > 1e-4 and act_box_diff == 0.0 and act_obj_diff == 0.0

    # Gate 4 & 5: Real batch gradients & frozen immutability
    params = model.configure_trainable()
    model.set_train_modes()
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-3)
    snap_son = [p.detach().clone() for p in model.sonar.parameters()]
    snap_cam = [p.detach().clone() for p in model.camera.parameters()]

    s_out = model.forward_detailed(son_imgs, cam_imgs_d0, iqm_vecs_d0, cam_valid_hw, camera_valid=torch.ones(4, device=device))
    det_losses = model.sonar.bbox_head.loss_by_feat(*s_out["fused_outs"], gts, batch["son_metas"])
    loss_cls = det_losses["loss_cls"]
    loss_dqe = F.smooth_l1_loss(s_out["gate_vis"], torch.full((4,), 0.85, device=device))
    loss = loss_cls + 0.5 * loss_dqe
    assert torch.isfinite(loss)
    opt.zero_grad(set_to_none=True)
    loss.backward()

    def gnorm(mod: nn.Module) -> float:
        return math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in mod.parameters() if p.grad is not None))

    gn = {"dqe_v2": gnorm(model.dqe), "bayesian_logodds_gate": gnorm(model.cls_gate)}
    for k, v in gn.items():
        assert math.isfinite(v) and v > 0.0, f"Invalid grad norm on {k}: {v}"
    opt.step()

    son_delta = max((p.detach() - p0).abs().max().item() for p, p0 in zip(model.sonar.parameters(), snap_son))
    cam_delta = max((p.detach() - p0).abs().max().item() for p, p0 in zip(model.camera.parameters(), snap_cam))
    assert son_delta == 0.0 and cam_delta == 0.0
    assert not any(p.grad is not None for p in model.sonar.parameters())
    assert not any(p.grad is not None for p in model.camera.parameters())

    report = {
        "b0_s0_sha256": b0_sha,
        "bcam_deg_sha256": cam_deg_sha,
        "trainable_params": sum(p.numel() for p in params),
        "zero_poison_gate": {"dinf_max_diff": diff_dinf, "camera_valid_false_max_diff": diff_vfalse},
        "dqe_v2_noise_gate": {"noise_max_obj": noise_max_obj, "noise_gate_eff": noise_gate_eff, "noise_diff": noise_diff},
        "zero_box_obj_perturbation_gate": {
            "active_cls_diff": act_cls_diff,
            "active_bbox_diff": act_box_diff,
            "active_obj_diff": act_obj_diff,
            "init_beta": float(model.cls_gate.current_beta().item()),
        },
        "grad_norms": gn,
        "frozen_immutability": {"b0_sonar_max_delta": son_delta, "bcam_deg_max_delta": cam_delta},
        "test_content_read": False,
        "passed": True,
    }
    write_json(OUT_ROOT / "selftest.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n[PHASE 2.7 SELFTEST] ALL 5 MANDATORY GATES PASSED!", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: Zero-Training F-Rule-B0 (7 std + 3 OOD) on Each Seed's B0
# ---------------------------------------------------------------------------


def cmd_eval_frule(args) -> None:
    _, _, b0_pred_path, b0_sha = resolve_b0_paths(args.seed)
    out_dir = OUT_ROOT / f"seed-{args.seed}" / "f-rule-b0"
    out_dir.mkdir(parents=True, exist_ok=True)

    val_recs = load_paired_records("val")
    son_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))
    b0_preds = read_json(b0_pred_path)
    b0_m = coco_eval(son_coco, b0_preds)
    print(f"[F-Rule-B0 s{args.seed}] B0 Val885: mAP={b0_m['mAP']*100:.2f}% AP50={b0_m['AP50']*100:.2f}% AP75={b0_m['AP75']*100:.2f}%", flush=True)

    all_levels = list(LEVELS) + list(OOD_LEVELS)

    # Reuse deterministic IQM vectors (cached once in OUT_ROOT/val885_iqm_10levels.json)
    iqm_cache_path = OUT_ROOT / "val885_iqm_10levels.json"
    if iqm_cache_path.exists():
        raw_iqm = read_json(iqm_cache_path)
        iqm_by_lv = {lv: {int(k): v for k, v in d.items()} for lv, d in raw_iqm.items()}
    else:
        from run_da_cmold_phase0 import compute_iqm
        iqm_by_lv = {lv: {} for lv in all_levels}
        for rec in val_recs:
            bgr = cv2.imread(rec["camera_path"], cv2.IMREAD_COLOR)
            iid, sid = rec["image_id"], rec["sample_id"]
            for lv in all_levels:
                if lv == "dinf":
                    iqm_by_lv[lv][iid] = {"lap_var": 0.0, "avg_grad": 0.0, "rms_contrast": 0.0, "dcp_trans": 0.0}
                else:
                    deg = degrade_any_bgr(bgr, sample_id=sid, level=lv, seed=0)
                    iqm_by_lv[lv][iid] = compute_iqm(deg)
        write_json(iqm_cache_path, {lv: {str(k): v for k, v in d.items()} for lv, d in iqm_by_lv.items()})

    ref_lap = float(np.median([v["lap_var"] for v in iqm_by_lv["d0"].values()]))
    ref_grad = float(np.median([v["avg_grad"] for v in iqm_by_lv["d0"].values()]))
    ref_rms = float(np.median([v["rms_contrast"] for v in iqm_by_lv["d0"].values()]))

    cam_top1_by_lv: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for lv in all_levels:
        p_path = (
            ROOT / f"runs/da-cmold-phase1/bcam-deg/val885_{lv}_predictions.json"
            if lv in LEVELS
            else ROOT / f"runs/da-cmold-phase2/seed-0/stress-test/bcam_deg_{lv}_predictions.json"
        )
        t1: Dict[int, Dict[str, Any]] = {}
        for p in read_json(p_path):
            iid = p["image_id"]
            if iid not in t1 or p["score"] > t1[iid]["score"]:
                t1[iid] = p
        cam_top1_by_lv[lv] = t1

    rule_names = ("Rule-Fixed", "Rule-Fixed-a060", "Rule-Hard", "Rule-IQM", "Rule-DCP")
    rule_results: Dict[str, Dict[str, Any]] = {r: {} for r in rule_names}
    for lv in all_levels:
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

        for rname, wmap, alpha in (
            ("Rule-Fixed", w_fixed, 0.25),
            ("Rule-Fixed-a060", w_fixed, 0.60),
            ("Rule-Hard", w_hard, 0.25),
            ("Rule-IQM", w_iqm, 0.25),
            ("Rule-DCP", w_dcp, 0.25),
        ):
            fused = apply_rule_rescoring(b0_preds, cam_top1_by_lv[lv], wmap, alpha=alpha)
            m = coco_eval(son_coco, fused)
            rule_results[rname][lv] = {**m, "mean_w": float(np.mean(list(wmap.values())))}

    rule_summary = {}
    for rname in rule_names:
        rule_summary[rname] = {
            "std_mean_d0_dinf": float(np.mean([rule_results[rname][lv]["mAP"] for lv in ("d0", "d1", "d2", "d3", "d4", "dinf")])),
            "std_mean_d1_d3": float(np.mean([rule_results[rname][lv]["mAP"] for lv in ("d1", "d2", "d3")])),
            "ood_mean": float(np.mean([rule_results[rname][lv]["mAP"] for lv in OOD_LEVELS])),
        }
        print(
            f"  [{rname:15s}] d0={rule_results[rname]['d0']['mAP']*100:.2f}% "
            f"std_avg={rule_summary[rname]['std_mean_d0_dinf']*100:.2f}% "
            f"d5_ood={rule_results[rname]['ood_d5_veil']['mAP']*100:.2f}% "
            f"ood_avg={rule_summary[rname]['ood_mean']*100:.2f}%",
            flush=True,
        )

    write_json(
        out_dir / "summary.json",
        {
            "seed": args.seed,
            "b0_sha256": b0_sha,
            "b0_val885": b0_m,
            "f_rule_b0_10levels": rule_results,
            "f_rule_b0_summary": rule_summary,
            "test_content_read": False,
        },
    )


# ---------------------------------------------------------------------------
# Subcommand 3: Train DA-CMOLD-Lite (Frozen B0 + DQE-v2 + BayesianLogOddsGate)
# ---------------------------------------------------------------------------


def cmd_train_lite(args, *, experiment=None) -> None:
    set_seed(args.seed)
    device = torch.device("cuda")
    if experiment:
        b0_ckpt = experiment["sonar"]
        b0_sha = file_sha256(b0_ckpt)
        camera = experiment["camera"]
        cam_deg_sha = file_sha256(camera)
    else:
        b0_ckpt, _, _, b0_sha = resolve_b0_paths(args.seed)
        camera = BCAM_DEG_CKPT
        cam_deg_sha = verify_frozen_ckpt(camera)

    out_dir = experiment["out"] if experiment else OUT_ROOT / f"seed-{args.seed}" / "b0-gatecls"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs = load_paired_records("train")
    val_recs = load_paired_records("val")
    son_coco = experiment["gt"](val_recs, "sonar") if experiment else COCO(str(DATA_DIR / "sonar_val_coco.json"))

    beta = experiment["beta"] if experiment else (0.20, 1.50, 0.85)
    model = DACMOLDLiteModel(num_classes=3, beta_min=beta[0], beta_max=beta[1], beta_init=beta[2]).to(device)
    model.load_branches(b0_ckpt, camera)
    params = model.configure_trainable()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-3)

    img_cache = preload_image_bytes(train_recs, ["sonar_path", "camera_path"])
    ds = PairedPhase25Dataset(
        train_recs, train=True, seed=args.seed, always_clear=False,
        return_d0_pair=False, son_cls_drop_prob=experiment["drop"] if experiment else 0.0, img_cache=img_cache,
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
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0 if experiment else 4,
                        pin_memory=not experiment, collate_fn=collate_p25, generator=gen)
        model.set_train_modes()
        ep_cls = ep_dqe = 0.0
        n_b = 0
        ep_t0 = time.time()
        for batch in dl:
            lr_now = cosine_lr(global_step, total_steps, args.lr, args.lr * 0.05)
            opt.param_groups[0]["lr"] = lr_now

            son_imgs = batch["son_imgs"].to(device, non_blocking=True)
            cam_imgs = batch["cam_imgs"].to(device, non_blocking=True)
            iqm_vecs = batch["iqm_vecs"].to(device, non_blocking=True)
            cam_valid = batch["cam_valid"].to(device, non_blocking=True)
            dqe_tgt = batch["dqe_target"].to(device, non_blocking=True)
            gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]

            scale = 1 - 0.75 * batch["son_cls_drop"].to(device) if experiment else None
            out = model.forward_detailed(son_imgs, cam_imgs, iqm_vecs, batch["cam_valid_hw"], camera_valid=cam_valid,
                                         sonar_cls_scale=scale)
            det_losses = model.sonar.bbox_head.loss_by_feat(*out["fused_outs"], gts, batch["son_metas"])
            loss_cls = det_losses["loss_cls"]

            v_mask = cam_valid > 0.5
            loss_dqe = F.smooth_l1_loss(out["gate_vis"][v_mask], dqe_tgt[v_mask]) if v_mask.any() else son_imgs.new_zeros(())
            loss = loss_cls + 0.5 * loss_dqe
            if not torch.isfinite(loss):
                raise RuntimeError(f"[DA-CMOLD-Lite s{args.seed}] Non-finite loss at ep {ep+1}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            opt.step()

            ep_cls += float(loss_cls.item())
            ep_dqe += float(loss_dqe.item())
            n_b += 1
            global_step += 1
            if experiment and global_step == 1:
                print(f"FIRST UPDATE loss={float(loss):.6f}", flush=True)

        beta_v = float(model.cls_gate.current_beta().item())
        print(
            f"[DA-CMOLD-Lite s{args.seed}] ep {ep+1:02d}/{args.epochs} | cls={ep_cls/n_b:.4f} dqe={ep_dqe/n_b:.4f} "
            f"beta={beta_v:.3f} | lr={lr_now:.6f} | {time.time()-ep_t0:.1f}s",
            flush=True,
        )
        if (ep + 1) in ((args.epochs,) if experiment else (10, args.epochs)):
            val_hist[str(ep + 1)] = evaluate_lite_levels(
                model, val_recs, son_coco, device, levels=(*LEVELS, *OOD_LEVELS) if experiment else LEVELS,
                out_dir=out_dir if (ep + 1) == args.epochs else None,
                **({"split_label": "val1531", "workers": 0, "pin_memory": False} if experiment else {}),
            )

    raw_path = out_dir / f"raw_epoch_{args.epochs}.pth"
    torch.save({"state_dict": model.state_dict(), "arm": "b0-gatecls", "epochs": args.epochs, "updates": global_step}, str(raw_path))
    lat = benchmark_latency_lite(model, device)
    status = {
        "arm": "b0-gatecls",
        "seed": args.seed,
        "b0_ckpt": str(b0_ckpt),
        "b0_sha256": b0_sha,
        "bcam_deg_sha256": cam_deg_sha,
        "epochs": args.epochs,
        "updates": global_step,
        "learned_beta": float(model.cls_gate.current_beta().item()),
        "trainable_params": sum(p.numel() for p in params),
        "total_params": sum(p.numel() for p in model.parameters()),
        ("latency_rtx5090" if experiment else "latency_rtx5060ti"): lat,
        "raw_ckpt": str(raw_path),
        "raw_sha256": file_sha256(raw_path),
        "elapsed_seconds": time.time() - t0,
        "val_history": val_hist,
        ("final_val1531" if experiment else "final_val885"): val_hist[str(args.epochs)],
        "test_content_read": False,
    }
    write_json(out_dir / "status.json", status)
    s = val_hist[str(args.epochs)]["summary"]
    print(
        f"[DA-CMOLD-Lite s{args.seed} DONE] avg(d0:dinf)={s['mean_d0_dinf']*100:.2f}% avg(d1:d3)={s['mean_d1_d3']*100:.2f}% "
        f"d0-dinf={s['activity_d0_minus_dinf']*100:+.2f}% AP50(d0-dinf)={s['ap50_d0_minus_dinf']*100:+.2f}% "
        f"AP75(d0-dinf)={s['ap75_d0_minus_dinf']*100:+.2f}% | beta={status['learned_beta']:.3f} | FPS={lat['fps']:.1f}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommand 4: Zero-Training 3-Level OOD Stress Test vs F-Rule-B0
# ---------------------------------------------------------------------------


def cmd_eval_stress(args) -> None:
    device = torch.device("cuda")
    seed_dir = OUT_ROOT / f"seed-{args.seed}"
    out_dir = seed_dir / "stress-test"
    out_dir.mkdir(parents=True, exist_ok=True)

    frule = read_json(seed_dir / "f-rule-b0/summary.json")
    val_recs = load_paired_records("val")
    son_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))

    ckpt = seed_dir / "b0-gatecls/raw_epoch_20.pth"
    sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    mdl = DACMOLDLiteModel(num_classes=3).to(device)
    mdl.load_state_dict(sd["state_dict"], strict=True)
    ood_res = evaluate_lite_levels(mdl, val_recs, son_coco, device, levels=OOD_LEVELS, out_dir=out_dir / "b0-gatecls")

    report = {
        "seed": args.seed,
        "b0_val885": frule["b0_val885"],
        "f_rule_b0_ood": {
            rname: {lv: frule["f_rule_b0_10levels"][rname][lv] for lv in OOD_LEVELS}
            for rname in frule["f_rule_b0_10levels"]
        },
        "b0_gatecls_ood": ood_res,
        "test_content_read": False,
    }
    write_json(out_dir / "stress_summary.json", report)
    print(f"\n=== Phase 2.7 OOD Stress s{args.seed} ===", flush=True)
    for rname, rdict in report["f_rule_b0_ood"].items():
        parts = " | ".join(f"{lv}={rdict[lv]['mAP']*100:.2f}/{rdict[lv]['AP75']*100:.2f} (w={rdict[lv]['mean_w']:.3f})" for lv in OOD_LEVELS)
        print(f"  {rname:16s}: {parts}")
    parts = " | ".join(f"{lv}={ood_res['levels'][lv]['mAP']*100:.2f}/{ood_res['levels'][lv]['AP75']*100:.2f} (g={ood_res['levels'][lv]['gate_mean']:.4f})" for lv in OOD_LEVELS)
    print(f"  {'DA-CMOLD-Lite':16s}: {parts}")


# ---------------------------------------------------------------------------
# Subcommand 5: 3-Seed Multi-Seed Summary
# ---------------------------------------------------------------------------


def cmd_summarize_multiseed(args) -> None:
    seeds = [int(x) for x in args.seeds]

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
        _, b0_st_path, _, _ = resolve_b0_paths(s)
        b0_st = read_json(b0_st_path)
        lite_st = read_json(OUT_ROOT / f"seed-{s}/b0-gatecls/status.json")
        fr_st = read_json(OUT_ROOT / f"seed-{s}/f-rule-b0/summary.json")
        od_st = read_json(OUT_ROOT / f"seed-{s}/stress-test/stress_summary.json")

        per_seed[str(s)] = {
            "b0": b0_st["val_history"]["50"]["d0"],
            "b0_gatecls": lite_st["final_val885"],
            "learned_beta": lite_st["learned_beta"],
            "fps": lite_st["latency_rtx5060ti"]["fps"],
            "f_rule_b0_std": fr_st["f_rule_b0_summary"],
            "f_rule_b0_10levels": fr_st["f_rule_b0_10levels"],
            "ood_lite": od_st["b0_gatecls_ood"],
            "ckpts": {
                "b0_sha256": b0_st["raw_sha256"],
                "b0_gatecls_sha256": lite_st["raw_sha256"],
            },
        }

    agg: Dict[str, Any] = {
        "b0": {k: stats([per_seed[str(s)]["b0"][k] for s in seeds]) for k in ("mAP", "AP50", "AP75", "AR100")},
        "b0_gatecls": {
            "levels": {
                lv: {
                    k: stats([per_seed[str(s)]["b0_gatecls"]["levels"][lv][k] for s in seeds])
                    for k in ("mAP", "AP50", "AP75", "AR100", "gate_mean")
                }
                for lv in LEVELS
            },
            "summary": {
                k: stats([per_seed[str(s)]["b0_gatecls"]["summary"][k] for s in seeds])
                for k in ("mean_d0_dinf", "mean_d1_d3", "activity_d0_minus_dinf", "ap50_d0_minus_dinf", "ap75_d0_minus_dinf", "gate_cast_abs_diff")
            },
            "all_strict_monotonic": all(per_seed[str(s)]["b0_gatecls"]["summary"]["gate_strict_monotonic"] for s in seeds),
            "fps": stats([per_seed[str(s)]["fps"] for s in seeds]),
            "learned_beta": stats([per_seed[str(s)]["learned_beta"] for s in seeds]),
        },
        "ood_lite": {
            "levels": {
                lv: {
                    k: stats([per_seed[str(s)]["ood_lite"]["levels"][lv][k] for s in seeds])
                    for k in ("mAP", "AP50", "AP75", "gate_mean")
                }
                for lv in OOD_LEVELS
            },
            "ood_mean": stats([
                float(np.mean([per_seed[str(s)]["ood_lite"]["levels"][lv]["mAP"] for lv in OOD_LEVELS]))
                for s in seeds
            ]),
        },
        "f_rule_b0": {},
    }

    rule_names = ("Rule-Fixed", "Rule-Fixed-a060", "Rule-Hard", "Rule-IQM", "Rule-DCP")
    for rn in rule_names:
        agg["f_rule_b0"][rn] = {
            "std_mean_d0_dinf": stats([per_seed[str(s)]["f_rule_b0_std"][rn]["std_mean_d0_dinf"] for s in seeds]),
            "std_mean_d1_d3": stats([per_seed[str(s)]["f_rule_b0_std"][rn]["std_mean_d1_d3"] for s in seeds]),
            "ood_mean": stats([per_seed[str(s)]["f_rule_b0_std"][rn]["ood_mean"] for s in seeds]),
            "levels": {
                lv: {
                    "mAP": stats([per_seed[str(s)]["f_rule_b0_10levels"][rn][lv]["mAP"] for s in seeds]),
                    "AP50": stats([per_seed[str(s)]["f_rule_b0_10levels"][rn][lv]["AP50"] for s in seeds]),
                    "AP75": stats([per_seed[str(s)]["f_rule_b0_10levels"][rn][lv]["AP75"] for s in seeds]),
                    "mean_w": stats([per_seed[str(s)]["f_rule_b0_10levels"][rn][lv]["mean_w"] for s in seeds]),
                }
                for lv in list(LEVELS) + list(OOD_LEVELS)
            },
        }

    agg["paired_deltas"] = {
        "lite_d0_minus_b0_mAP": stats([per_seed[str(s)]["b0_gatecls"]["levels"]["d0"]["mAP"] - per_seed[str(s)]["b0"]["mAP"] for s in seeds]),
        "lite_d0_minus_b0_AP50": stats([per_seed[str(s)]["b0_gatecls"]["levels"]["d0"]["AP50"] - per_seed[str(s)]["b0"]["AP50"] for s in seeds]),
        "lite_d0_minus_b0_AP75": stats([per_seed[str(s)]["b0_gatecls"]["levels"]["d0"]["AP75"] - per_seed[str(s)]["b0"]["AP75"] for s in seeds]),
        "lite_avg_minus_b0_mAP": stats([per_seed[str(s)]["b0_gatecls"]["summary"]["mean_d0_dinf"] - per_seed[str(s)]["b0"]["mAP"] for s in seeds]),
        "lite_d13_minus_b0_mAP": stats([per_seed[str(s)]["b0_gatecls"]["summary"]["mean_d1_d3"] - per_seed[str(s)]["b0"]["mAP"] for s in seeds]),
        "lite_avg_minus_rule_iqm_mAP": stats([per_seed[str(s)]["b0_gatecls"]["summary"]["mean_d0_dinf"] - per_seed[str(s)]["f_rule_b0_std"]["Rule-IQM"]["std_mean_d0_dinf"] for s in seeds]),
        "lite_avg_minus_rule_fixed_mAP": stats([per_seed[str(s)]["b0_gatecls"]["summary"]["mean_d0_dinf"] - per_seed[str(s)]["f_rule_b0_std"]["Rule-Fixed"]["std_mean_d0_dinf"] for s in seeds]),
        "lite_ood_d5_minus_rule_fixed": stats([
            per_seed[str(s)]["ood_lite"]["levels"]["ood_d5_veil"]["mAP"]
            - per_seed[str(s)]["f_rule_b0_10levels"]["Rule-Fixed"]["ood_d5_veil"]["mAP"]
            for s in seeds
        ]),
        "lite_ood_d5_minus_rule_fixed_a060": stats([
            per_seed[str(s)]["ood_lite"]["levels"]["ood_d5_veil"]["mAP"]
            - per_seed[str(s)]["f_rule_b0_10levels"]["Rule-Fixed-a060"]["ood_d5_veil"]["mAP"]
            for s in seeds
        ]),
        "lite_ood_d5_minus_rule_dcp": stats([
            per_seed[str(s)]["ood_lite"]["levels"]["ood_d5_veil"]["mAP"]
            - per_seed[str(s)]["f_rule_b0_10levels"]["Rule-DCP"]["ood_d5_veil"]["mAP"]
            for s in seeds
        ]),
    }

    out_path = OUT_ROOT / "multiseed_summary.json"
    write_json(
        out_path,
        {
            "seeds": seeds,
            "std_convention": "sample std (ddof=1) reported primarily; ddof=0 also stored",
            "aggregated": agg,
            "per_seed": per_seed,
            "test_content_read": False,
        },
    )
    print(f"[Phase 2.7 Multi-Seed Summary Written] -> {out_path}", flush=True)
    for k, v in agg["paired_deltas"].items():
        print(f"  {k:34s}: {v['mean']*100:+.2f} ± {v['std_ddof1']*100:.2f}% | per-seed={[round(x*100,2) for x in v['values']]}")


def main() -> None:
    register_mmdet()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest")

    p_fr = sub.add_parser("eval-frule")
    p_fr.add_argument("--seed", type=int, required=True)

    p_tr = sub.add_parser("train-lite")
    p_tr.add_argument("--seed", type=int, required=True)
    p_tr.add_argument("--epochs", type=int, default=20)
    p_tr.add_argument("--batch-size", type=int, default=8)
    p_tr.add_argument("--lr", type=float, default=3e-4)

    p_od = sub.add_parser("eval-stress")
    p_od.add_argument("--seed", type=int, required=True)

    p_ms = sub.add_parser("summarize-multiseed")
    p_ms.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])

    args = ap.parse_args()
    if args.cmd == "selftest":
        cmd_selftest(args)
    elif args.cmd == "eval-frule":
        cmd_eval_frule(args)
    elif args.cmd == "train-lite":
        cmd_train_lite(args)
    elif args.cmd == "eval-stress":
        cmd_eval_stress(args)
    elif args.cmd == "summarize-multiseed":
        cmd_summarize_multiseed(args)


if __name__ == "__main__":
    main()
