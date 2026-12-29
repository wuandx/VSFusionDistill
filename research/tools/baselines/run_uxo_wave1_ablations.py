"""Wave 1 (UXO-Abl) training ablations on 5090:
  - w1-1-nogconf:       DQE-v2 without g_conf (g_eff = g_vis)
  - w1-2-noiqm:         DQE-v2 without 6-dim physical IQM (iqm_vec = 0)
  - w1-3-noneck:        DQE-v2 without 768-dim neck stats (cam_feats = 0)
  - w1-5-noclsdrop:     DA-CMOLD-Lite with son_cls_drop = 0.0
  - w1-6-unfrozenhead:  DA-CMOLD-Lite with unfrozen sonar bbox_head
  - w1-7-c1-orig-w1:    Stage-2 deterministic C1-orig with cls weight 1.0 (vs 2.0)

Outputs to runs/uxo-sonar-regime-fusion-lite/wave1/<arm>/seed<seed>/status.json.
Never touches Test1449.
"""
from __future__ import annotations

import math
import os
import sys
import time
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))

import da_cmold_phase27 as lite
import run_da_cmold_phase1 as P
import run_uxo_sonar_regime_kd as rkd
import run_uxo_sonar_regime_shift as regime
from da_cmold_phase2 import OOD_LEVELS
from da_cmold_phase25 import PairedPhase25Dataset, collate_p25
from run_da_cmold_phase1 import LEVELS, cosine_lr, file_sha256, make_gt_instance, preload_image_bytes, set_seed, write_json

BETA = (1.0, 12.0, 8.0)


def train_lite_ablation(
    arm: str,
    seed: int,
    run_root: Path,
    out_dir: Path,
) -> None:
    if (out_dir / "status.json").is_file():
        print(f"PHASE completed {arm}-seed{seed}", flush=True)
        return

    set_seed(seed)
    device = torch.device("cuda")
    b0_ckpt = run_root / "inputs" / f"b0-sonar-seed{seed}.pth"
    camera = run_root / "bcam-deg-regime/raw_epoch_9050steps.pth"
    if not b0_ckpt.is_file():
        raise FileNotFoundError(b0_ckpt)
    if not camera.is_file():
        raise FileNotFoundError(camera)
    b0_sha = file_sha256(b0_ckpt)
    cam_sha = file_sha256(camera)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_recs = regime.load_split_records("train")
    val_recs = regime.load_split_records("val")
    son_coco = regime.build_gt_coco(val_recs, "sonar")

    model = lite.DACMOLDLiteModel(num_classes=3, beta_min=BETA[0], beta_max=BETA[1], beta_init=BETA[2]).to(device)
    model.load_branches(b0_ckpt, camera)

    # Apply DQE component ablations cleanly on the instance
    if arm == "w1-1-nogconf":
        orig_dqe_fwd = model.dqe.forward
        def _fwd_nogconf(cam_feats, iqm_vec, cam_conf, camera_valid=None, cam_img_max=None):
            _, g_vis = orig_dqe_fwd(cam_feats, iqm_vec, cam_conf, camera_valid=camera_valid, cam_img_max=cam_img_max)
            return g_vis, g_vis
        model.dqe.forward = _fwd_nogconf
    elif arm == "w1-2-noiqm":
        orig_dqe_fwd = model.dqe.forward
        def _fwd_noiqm(cam_feats, iqm_vec, cam_conf, camera_valid=None, cam_img_max=None):
            return orig_dqe_fwd(cam_feats, torch.zeros_like(iqm_vec), cam_conf, camera_valid=camera_valid, cam_img_max=cam_img_max)
        model.dqe.forward = _fwd_noiqm
    elif arm == "w1-3-noneck":
        orig_dqe_fwd = model.dqe.forward
        def _fwd_noneck(cam_feats, iqm_vec, cam_conf, camera_valid=None, cam_img_max=None):
            zero_feats = [torch.zeros_like(f) for f in cam_feats]
            return orig_dqe_fwd(zero_feats, iqm_vec, cam_conf, camera_valid=camera_valid, cam_img_max=cam_img_max)
        model.dqe.forward = _fwd_noneck

    unfrozen_head = (arm == "w1-6-unfrozenhead")
    params = model.configure_trainable()
    if unfrozen_head:
        for p in model.sonar.bbox_head.parameters():
            p.requires_grad = True
            params.append(p)

    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-3)
    img_cache = preload_image_bytes(train_recs, ["sonar_path", "camera_path"])
    drop_prob = 0.0 if arm == "w1-5-noclsdrop" else 0.25
    ds = PairedPhase25Dataset(
        train_recs, train=True, seed=seed, always_clear=False,
        return_d0_pair=False, son_cls_drop_prob=drop_prob, img_cache=img_cache,
    )
    epochs = 20
    batch_size = 8
    steps_per_epoch = math.ceil(len(ds) / batch_size)
    total_steps = epochs * steps_per_epoch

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
        if unfrozen_head:
            model.sonar.bbox_head.train()
        ep_cls = ep_dqe = 0.0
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

            if unfrozen_head:
                with torch.no_grad():
                    son_feats = model.sonar.extract_feat(son_imgs)
                son_cls, son_bbox, son_obj = model.sonar.bbox_head(son_feats)
                cam_img_max = cam_imgs.amax(dim=(1, 2, 3))
                with torch.no_grad():
                    cam_feats = model.camera.extract_feat(cam_imgs)
                    cam_cls, _, cam_obj = model.camera.bbox_head(cam_feats)
                    cam_evid, cam_conf = lite.summarize_camera_head(cam_cls, cam_obj, batch["cam_valid_hw"])
                gate, gate_vis = model.dqe(
                    cam_feats=cam_feats, iqm_vec=iqm_vecs, cam_conf=cam_conf,
                    camera_valid=cam_valid, cam_img_max=cam_img_max,
                )
                cls_for_fusion = [s * scale[:, None, None, None] for s in son_cls]
                fused_cls = model.cls_gate(cls_for_fusion, cam_evid, cam_conf[:, 0], gate)
                fused_outs = (fused_cls, list(son_bbox), list(son_obj))
                det_losses = model.sonar.bbox_head.loss_by_feat(*fused_outs, gts, batch["son_metas"])
                loss_cls = det_losses["loss_cls"] + det_losses["loss_bbox"] + det_losses["loss_obj"]
            else:
                out = model.forward_detailed(
                    son_imgs, cam_imgs, iqm_vecs, batch["cam_valid_hw"],
                    camera_valid=cam_valid, sonar_cls_scale=scale,
                )
                det_losses = model.sonar.bbox_head.loss_by_feat(*out["fused_outs"], gts, batch["son_metas"])
                loss_cls = det_losses["loss_cls"]
                gate_vis = out["gate_vis"]

            v_mask = cam_valid > 0.5
            loss_dqe = F.smooth_l1_loss(gate_vis[v_mask], dqe_tgt[v_mask]) if v_mask.any() else son_imgs.new_zeros(())
            loss = loss_cls + 0.5 * loss_dqe
            if not torch.isfinite(loss):
                raise RuntimeError(f"[{arm} s{seed}] Non-finite loss at ep {ep+1}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            opt.step()

            ep_cls += float(loss_cls.item())
            ep_dqe += float(loss_dqe.item())
            n_b += 1
            global_step += 1
            if global_step == 1:
                print(f"FIRST UPDATE {arm} s{seed} loss={float(loss):.6f}", flush=True)

        beta_v = float(model.cls_gate.current_beta().item())
        print(
            f"[{arm} s{seed}] ep {ep+1:02d}/{epochs} | cls={ep_cls/n_b:.4f} dqe={ep_dqe/n_b:.4f} "
            f"beta={beta_v:.3f} | {time.time()-ep_t0:.1f}s",
            flush=True,
        )
        if (ep + 1) == epochs:
            val_hist[str(ep + 1)] = lite.evaluate_lite_levels(
                model, val_recs, son_coco, device,
                levels=(*LEVELS, *OOD_LEVELS),
                out_dir=out_dir,
                split_label="val1531", workers=0, pin_memory=False,
            )

    raw_path = out_dir / f"raw_epoch_{epochs}.pth"
    torch.save({"state_dict": model.state_dict(), "arm": arm, "epochs": epochs, "updates": global_step}, str(raw_path))
    status = {
        "arm": arm,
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
    }
    write_json(out_dir / "status.json", status)
    print(f"PHASE completed {arm}-seed{seed}", flush=True)


def train_c1_orig_w1(seed: int, run_root: Path, out_dir: Path) -> None:
    if (out_dir / "status.json").is_file():
        print(f"PHASE completed w1-7-c1-orig-w1-seed{seed}", flush=True)
        return
    os.environ["UXO_DETERMINISTIC"] = "1"
    rkd.ROOT = ROOT
    rkd.R0 = regime
    rkd.TCAM_CKPT = run_root / "inputs/tcam.pth"
    rkd.OUT_ROOT = run_root / "wave1/w1-7-c1-orig-w1"
    rkd.CACHE_PATH = rkd.OUT_ROOT / "teacher-cache/tcam-ranked-train1445.pt"
    rkd.CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not rkd.CACHE_PATH.is_file():
        rkd.cmd_teacher_cache(Namespace())
    _orig_dl = torch.utils.data.DataLoader
    def _safe_dl(*args, **kwargs):
        kwargs["num_workers"] = 0
        kwargs["pin_memory"] = False
        return _orig_dl(*args, **kwargs)
    rkd.DataLoader = _safe_dl
    regime.DataLoader = _safe_dl
    P.DataLoader = _safe_dl
    orig_cmold_responses = rkd.cmold_responses
    def _cmold_w1(student, teacher):
        res = orig_cmold_responses(student, teacher)
        res["kd/loss_cls"] = 0.5 * res["kd/loss_cls"]
        return res
    rkd.cmold_responses = _cmold_w1
    print(f"PHASE training w1-7-c1-orig-w1-seed{seed}", flush=True)
    rkd.train_arm_kd(
        kd_form="orig",
        out_dir=out_dir,
        seed=seed,
        total_steps=9050,
        batch_size=8,
        use_flip=True,
        eval_every_epochs=10,
    )
    print(f"PHASE completed w1-7-c1-orig-w1-seed{seed}", flush=True)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--jobs", type=str, required=True, help="Comma-separated arm:seed pairs")
    args = parser.parse_args()

    inputs = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    regime.COCO_S_CKPT = ROOT / "runs/recording-repartition-5890/assets/yolox_s_coco.pth"
    run_root = ROOT / "runs/uxo-sonar-regime-fusion-lite"
    lite.OUT_ROOT = run_root / "wave1"
    lite.BCAM_DEG_CKPT = run_root / "bcam-deg-regime/raw_epoch_9050steps.pth"

    for job in args.jobs.split(","):
        job = job.strip()
        if not job:
            continue
        arm, seed_s = job.split(":")
        seed = int(seed_s)
        out_dir = run_root / "wave1" / arm / f"seed{seed}"
        if arm == "w1-7-c1-orig-w1":
            train_c1_orig_w1(seed, run_root, out_dir)
        else:
            train_lite_ablation(arm, seed, run_root, out_dir)


if __name__ == "__main__":
    main()
