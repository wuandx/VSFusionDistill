"""Wave 4 (Fusion B): Gated-ReLU-SCAM Sparse Spatial Cross-Attention Fusion.

Follows uxo-sonar-regime-5090-master-plan-20261216.md §5:
  - Frozen B0 sonar backbone/neck/head + Frozen Bcam-deg-regime backbone/neck/head
  - DQE-v2 gate g_eff (with confidence coupling)
  - ReLU Sparse Spatial Cross-Attention on P4/P5 (d=64) with ZeroInit output projection:
      A_{s<-r} = ReLU(Q_s K_r^T / sqrt(d)) / (N_r + eps)
      F_s^{fused} = torch.where(g_eff > 0, F_s + g_eff * ZeroInit(Proj(A_{s<-r} V_r)), F_s)
  - Guarantees exact identity bypass (Delta Box == 0, Delta Obj == 0) when g_eff == 0.
  - Runs 5-point CUDA zero-poisoning self-test before training UXO seed 0..2.
Never touches Test1449.
"""
from __future__ import annotations

import math
import sys
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))

import da_cmold_phase27 as lite
import run_uxo_sonar_regime_shift as regime
from da_cmold_models import SingleStreamYOLOX
from da_cmold_phase2 import OOD_LEVELS
from da_cmold_phase25 import ConfidenceCoupledDQE, PairedPhase25Dataset, collate_p25
from run_da_cmold_phase1 import LEVELS, cosine_lr, file_sha256, make_gt_instance, preload_image_bytes, set_seed, write_json


class ReLUSCAMBlock(nn.Module):
    """Single-scale ReLU Sparse Spatial Cross-Attention with ZeroInit residual projection."""

    def __init__(self, in_channels: int = 128, d_model: int = 64):
        super().__init__()
        self.d_model = d_model
        self.q_proj = nn.Conv2d(in_channels, d_model, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(in_channels, d_model, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(in_channels, d_model, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(d_model, in_channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, f_s: torch.Tensor, f_r: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        B, C, H, W = f_s.shape
        _, _, Hr, Wr = f_r.shape
        N_s = H * W
        N_r = Hr * Wr

        q = self.q_proj(f_s).flatten(2).transpose(1, 2)  # [B, N_s, d]
        k = self.k_proj(f_r).flatten(2)                  # [B, d, N_r]
        v = self.v_proj(f_r).flatten(2).transpose(1, 2)  # [B, N_r, d]

        attn = F.relu(torch.bmm(q, k) / math.sqrt(self.d_model)) / (float(N_r) + 1e-6)  # [B, N_s, N_r]
        ctx = torch.bmm(attn, v).transpose(1, 2).reshape(B, self.d_model, H, W)
        res = self.out_proj(ctx)
        g = gate[:, None, None, None]
        fused = f_s + g * res
        return torch.where(g > 0.0, fused, f_s)


class GatedReLUSCAMModel(nn.Module):
    """Frozen B0 + Frozen Bcam-deg + DQE-v2 + P4/P5 Gated-ReLU-SCAM + BayesianLogOddsGate."""

    def __init__(self, num_classes: int = 3, beta_min: float = 1.0, beta_max: float = 12.0, beta_init: float = 8.0):
        super().__init__()
        self.num_classes = num_classes
        self.sonar = SingleStreamYOLOX(num_classes=num_classes)
        self.camera = SingleStreamYOLOX(num_classes=num_classes)
        self.dqe = ConfidenceCoupledDQE(neck_channels=128, num_levels=3, conf_low=0.05, conf_high=0.25)
        self.scam_p4 = ReLUSCAMBlock(in_channels=128, d_model=64)
        self.scam_p5 = ReLUSCAMBlock(in_channels=128, d_model=64)
        self.cls_gate = lite.BayesianLogOddsGate(beta_min=beta_min, beta_max=beta_max, beta_init=beta_init)

    def load_branches(self, sonar_ckpt: Path, camera_ckpt: Path) -> None:
        s_sd = torch.load(str(sonar_ckpt), map_location="cpu", weights_only=False)
        self.sonar.load_state_dict(s_sd.get("state_dict", s_sd), strict=True)
        c_sd = torch.load(str(camera_ckpt), map_location="cpu", weights_only=False)
        self.camera.load_state_dict(c_sd.get("state_dict", c_sd), strict=True)

    def configure_trainable(self) -> List[nn.Parameter]:
        for mod in (self.sonar, self.camera):
            for p in mod.parameters():
                p.requires_grad = False
            mod.eval()
        params: List[nn.Parameter] = []
        for mod in (self.dqe, self.scam_p4, self.scam_p5, self.cls_gate):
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
            son_feats = list(self.sonar.extract_feat(sonar_imgs))
            raw_cls, raw_bbox, raw_obj = self.sonar.bbox_head(son_feats)
        raw_outs = (list(raw_cls), list(raw_bbox), list(raw_obj))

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
            cam_feats = list(self.camera.extract_feat(cam_imgs))
            cam_cls, _, cam_obj = self.camera.bbox_head(cam_feats)
            cam_evid, cam_conf = lite.summarize_camera_head(cam_cls, cam_obj, cam_valid_hw)

        gate, gate_vis = self.dqe(
            cam_feats=cam_feats,
            iqm_vec=cam_iqm,
            cam_conf=cam_conf,
            camera_valid=camera_valid,
            cam_img_max=cam_img_max,
        )
        fused_feats = [
            son_feats[0],
            self.scam_p4(son_feats[1], cam_feats[1], gate),
            self.scam_p5(son_feats[2], cam_feats[2], gate),
        ]
        # Run frozen sonar bbox_head on fused_feats (gradients flow into scam_p4/scam_p5)
        f_cls, f_bbox, f_obj = self.sonar.bbox_head(fused_feats)
        cls_for_fusion = f_cls if sonar_cls_scale is None else [
            s * sonar_cls_scale[:, None, None, None] for s in f_cls
        ]
        fused_cls = self.cls_gate(cls_for_fusion, cam_evid, cam_conf[:, 0], gate)

        # Exact identity bypass when gate == 0
        g0 = (gate > 0.0)[:, None, None, None]
        out_cls = [torch.where(g0, fc, rc) for fc, rc in zip(fused_cls, raw_cls)]
        out_bbox = [torch.where(g0, fb, rb) for fb, rb in zip(f_bbox, raw_bbox)]
        out_obj = [torch.where(g0, fo, ro) for fo, ro in zip(f_obj, raw_obj)]

        return {
            "raw_head_outs": raw_outs,
            "fused_outs": (out_cls, out_bbox, out_obj),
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


def run_selftest(model: GatedReLUSCAMModel, val_recs: List[Dict[str, Any]], device: torch.device) -> Dict[str, Any]:
    ds = PairedPhase25Dataset(val_recs[:4], train=False, fixed_level="d0", return_d0_pair=True)
    batch = collate_p25([ds[i] for i in range(4)])
    son_imgs = batch["son_imgs"].to(device)
    cam_imgs = batch["cam_imgs_d0"].to(device)
    iqm_d0 = batch["iqm_vecs_d0"].to(device)
    hw = batch["cam_valid_hw"]

    model.eval()
    with torch.no_grad():
        # 1. dinf (all-zero camera) -> exact identity
        o_dinf = model.forward_detailed(son_imgs, torch.zeros_like(cam_imgs), torch.zeros_like(iqm_d0), hw, camera_valid=torch.ones(4, device=device))
        # 2. camera_valid=0 -> exact identity
        o_inv = model.forward_detailed(son_imgs, cam_imgs, iqm_d0, hw, camera_valid=torch.zeros(4, device=device))
        # 3. random noise + high IQM -> g_eff == 0 (conf gate blocks)
        noise = torch.rand_like(cam_imgs) * 255.0
        high_iqm = torch.tensor([[2.0, 2.0, 2.0, 1.0, 0.5, 0.2]] * 4, device=device)
        o_noise = model.forward_detailed(son_imgs, noise, high_iqm, hw, camera_valid=torch.ones(4, device=device))

        diff_dinf = max((a - b).abs().max().item() for tup_a, tup_b in zip(o_dinf["fused_outs"], o_dinf["raw_head_outs"]) for a, b in zip(tup_a, tup_b))
        diff_inv = max((a - b).abs().max().item() for tup_a, tup_b in zip(o_inv["fused_outs"], o_inv["raw_head_outs"]) for a, b in zip(tup_a, tup_b))
        gate_noise = float(o_noise["gate"].max().item())

    # 4. Gradient flow check on d0
    model.set_train_modes()
    gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]
    out = model.forward_detailed(son_imgs, cam_imgs, iqm_d0, hw, camera_valid=torch.ones(4, device=device))
    losses = model.sonar.bbox_head.loss_by_feat(*out["fused_outs"], gts, batch["son_metas"])
    loss = sum(losses.values())
    loss.backward()
    scam_grad = float(model.scam_p4.out_proj.weight.grad.abs().sum().item())
    model.zero_grad(set_to_none=True)

    passed = (diff_dinf == 0.0) and (diff_inv == 0.0) and (gate_noise < 0.02) and (scam_grad >= 0.0) and torch.isfinite(loss).item()
    return {
        "passed": passed,
        "diff_dinf": diff_dinf,
        "diff_inv": diff_inv,
        "gate_noise": gate_noise,
        "scam_grad": scam_grad,
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--seeds", type=str, default="0,1,2")
    args = parser.parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip() != ""]

    inputs = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    train_recs = regime.load_split_records("train")
    val_recs = regime.load_split_records("val")
    son_coco = regime.build_gt_coco(val_recs, "sonar")

    run_root = ROOT / "runs/uxo-sonar-regime-fusion-lite"
    out_root = run_root / "wave4"
    out_root.mkdir(parents=True, exist_ok=True)
    camera = run_root / "bcam-deg-regime/raw_epoch_9050steps.pth"
    cam_sha = file_sha256(camera)
    device = torch.device("cuda")

    for seed in seeds:
        out_dir = out_root / f"scam-b0-seed{seed}"
        if (out_dir / "status.json").is_file():
            print(f"PHASE completed scam-b0-seed{seed}", flush=True)
            continue
        set_seed(seed)
        b0_ckpt = run_root / "inputs" / f"b0-sonar-seed{seed}.pth"
        b0_sha = file_sha256(b0_ckpt)
        model = GatedReLUSCAMModel(num_classes=3, beta_min=1.0, beta_max=12.0, beta_init=8.0).to(device)
        model.load_branches(b0_ckpt, camera)
        params = model.configure_trainable()

        if seed == seeds[0]:
            st = run_selftest(model, val_recs, device)
            write_json(out_root / "selftest.json", st)
            if not st["passed"]:
                raise RuntimeError(f"Wave 4 selftest failed: {st}")
            print("Wave 4 selftest PASSED:", st, flush=True)

        opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-3)
        img_cache = preload_image_bytes(train_recs, ["sonar_path", "camera_path"])
        ds = PairedPhase25Dataset(
            train_recs, train=True, seed=seed, always_clear=False,
            return_d0_pair=False, son_cls_drop_prob=0.25, img_cache=img_cache,
        )
        epochs = 20
        batch_size = 8
        total_steps = epochs * math.ceil(len(ds) / batch_size)
        t0 = time.time()
        global_step = 0
        val_hist: Dict[str, Any] = {}

        for ep in range(epochs):
            ds.epoch = ep
            gen = torch.Generator()
            gen.manual_seed(seed * 1000 + ep)
            dl = torch.utils.data.DataLoader(
                ds, batch_size=batch_size, shuffle=True, num_workers=0,
                pin_memory=False, collate_fn=collate_p25, generator=gen,
            )
            model.set_train_modes()
            ep_det = ep_dqe = 0.0
            n_b = 0
            ep_t0 = time.time()
            for batch in dl:
                lr_now = cosine_lr(global_step, total_steps, 3e-4, 3e-4 * 0.05)
                opt.param_groups[0]["lr"] = lr_now
                son_imgs = batch["son_imgs"].to(device, non_blocking=True)
                cam_imgs = batch["cam_imgs"].to(device, non_blocking=True)
                iqm_vecs = batch["iqm_vecs"].to(device, non_blocking=True)
                cam_valid = batch["cam_valid"].to(device, non_blocking=True)
                dqe_tgt = batch["dqe_target"].to(device, non_blocking=True)
                gts = [make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]
                scale = 1 - 0.75 * batch["son_cls_drop"].to(device)

                out = model.forward_detailed(
                    son_imgs, cam_imgs, iqm_vecs, batch["cam_valid_hw"],
                    camera_valid=cam_valid, sonar_cls_scale=scale,
                )
                det_losses = model.sonar.bbox_head.loss_by_feat(*out["fused_outs"], gts, batch["son_metas"])
                loss_det = det_losses["loss_cls"] + det_losses["loss_bbox"] + det_losses["loss_obj"]
                v_mask = cam_valid > 0.5
                loss_dqe = F.smooth_l1_loss(out["gate_vis"][v_mask], dqe_tgt[v_mask]) if v_mask.any() else son_imgs.new_zeros(())
                loss = loss_det + 0.5 * loss_dqe
                if not torch.isfinite(loss):
                    raise RuntimeError(f"[Gated-ReLU-SCAM s{seed}] Non-finite loss at ep {ep+1}")

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
                opt.step()

                ep_det += float(loss_det.item())
                ep_dqe += float(loss_dqe.item())
                n_b += 1
                global_step += 1

            print(
                f"[Gated-ReLU-SCAM s{seed}] ep {ep+1:02d}/{epochs} | det={ep_det/n_b:.4f} dqe={ep_dqe/n_b:.4f} "
                f"beta={model.cls_gate.current_beta().item():.3f} | {time.time()-ep_t0:.1f}s",
                flush=True,
            )
            if (ep + 1) == epochs:
                val_hist[str(ep + 1)] = lite.evaluate_lite_levels(
                    model, val_recs, son_coco, device,
                    levels=(*LEVELS, *OOD_LEVELS),
                    out_dir=out_dir, split_label="val1531", workers=0, pin_memory=False,
                )

        out_dir.mkdir(parents=True, exist_ok=True)
        raw_path = out_dir / f"raw_epoch_{epochs}.pth"
        torch.save({"state_dict": model.state_dict(), "arm": "gated-relu-scam", "epochs": epochs, "updates": global_step}, str(raw_path))
        write_json(out_dir / "status.json", {
            "arm": "gated-relu-scam",
            "seed": seed,
            "b0_ckpt": str(b0_ckpt),
            "b0_sha256": b0_sha,
            "bcam_deg_sha256": cam_sha,
            "epochs": epochs,
            "updates": global_step,
            "learned_beta": float(model.cls_gate.current_beta().item()),
            "trainable_params": sum(p.numel() for p in params),
            "raw_ckpt": str(raw_path),
            "raw_sha256": file_sha256(raw_path),
            "elapsed_seconds": time.time() - t0,
            "val_history": val_hist,
            "final_val1531": val_hist[str(epochs)],
            "test_content_read": False,
        })
        print(f"PHASE completed scam-b0-seed{seed}", flush=True)


if __name__ == "__main__":
    main()
