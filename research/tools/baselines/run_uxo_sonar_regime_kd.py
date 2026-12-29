"""UXO sonar-regime split, stage 1: cross-modal privileged KD on Train1445 / Val1531.

Follows experiment/plans/uxo-sonar-regime-kd.md. Two response-KD implementations run
side by side, each with its own published weights, against the same frozen Tcam
teacher cache and the same per-seed B0 control.

Subcommands:
  preflight       Disjointness, teacher provenance, bit-exact selection check, KD smoke.
  teacher-cache   Precompute and persist the frozen Tcam ranked responses on Train1445.
  train-b0        Stage-0 B0 recipe at a given seed (control arm).
  train-kd        B0 recipe plus one of the two KD forms.
  summarize       Per-seed deltas and the pre-registered stopping rule.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
ORIG_REPO = Path("/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill")
OUT_ROOT = ROOT / "runs/uxo-sonar-regime-kd"
STAGE0_ROOT = ROOT / "runs/uxo-sonar-regime-shift"
TCAM_CKPT = STAGE0_ROOT / "tcam/raw_epoch_9050steps.pth"
CACHE_PATH = OUT_ROOT / "teacher-cache/tcam-ranked-train1445.pt"

MIN_OBJ = 0.10
KD_FORMS = {
    # name: (module-level loss fn, description)
    "orig": "rank_kd_runtime.cmold_responses, T=2 raw KL, both terms 0.5",
    "zs": "da_cmold_phase2.compute_path_a_cmold_loss, alpha_obj=0.5 beta_cls=0.25 tau_z=2.0",
}
ZS_ALPHA_OBJ = 0.5
ZS_BETA_CLS = 0.25
ZS_TAU = 2.0

sys.path.insert(0, str(ORIG_REPO))
sys.path.insert(0, str(ROOT / "tools/baselines"))

from da_cmold_models import register_mmdet  # noqa: E402
from da_cmold_phase2 import compute_path_a_cmold_loss, select_confident_ranked  # noqa: E402
from rank_kd_runtime import cmold_responses, select_confident  # noqa: E402
import run_da_cmold_phase1 as P  # noqa: E402
import run_uxo_sonar_regime_shift as R0  # noqa: E402


class _ShapeOnly:
    """Minimal stand-in for an mmengine DataSample; select_confident only reads img_shape."""

    def __init__(self, hw: Tuple[int, int]):
        self.img_shape = hw


# --------------------------------------------------------------------------- teacher cache


def load_tcam(device: torch.device) -> torch.nn.Module:
    model = R0.StreamYOLOX(arch="m", num_classes=3).to(device)
    raw = torch.load(str(TCAM_CKPT), map_location="cpu", weights_only=True)
    model.load_state_dict(raw["state_dict"], strict=True)
    model.eval()
    return model


@torch.no_grad()
def precompute_tcam_ranked(
    model: torch.nn.Module,
    records: Sequence[Dict[str, Any]],
    device: torch.device,
    min_obj: float = MIN_OBJ,
    batch_size: int = 16,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, int]]:
    """Ranked (objectness, class, count) per train sample on unflipped d0 camera frames."""
    model.eval()
    cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, int]] = {}
    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        imgs, hws = [], []
        for rec in chunk:
            bgr = cv2.imread(rec["camera_path"], cv2.IMREAD_COLOR)
            pad, _, nh, nw = P.letterbox_bgr(bgr, 640)
            imgs.append(torch.from_numpy(pad).permute(2, 0, 1).float())
            hws.append((nh, nw))
        x = torch.stack(imgs, dim=0).to(device, non_blocking=True)
        cls_scores, _, obj_scores = model.forward_head(x)
        ro, rc, cnt = select_confident_ranked(cls_scores, obj_scores, hws, min_obj=min_obj)
        for i, rec in enumerate(chunk):
            c = int(cnt[i].item())
            k = max(1, c)
            cache[rec["sample_id"]] = (
                ro[i, :k].detach().cpu().clone(),
                rc[i, :k].detach().cpu().clone(),
                c,
            )
    return cache


def pack_teacher(
    sample_ids: Sequence[str],
    cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    items = [cache[sid] for sid in sample_ids]
    max_k = max(max(1, c) for _, _, c in items)
    C = items[0][1].shape[-1]
    to = torch.zeros((len(sample_ids), max_k), dtype=torch.float32)
    tc = torch.zeros((len(sample_ids), max_k, C), dtype=torch.float32)
    tn = torch.zeros((len(sample_ids),), dtype=torch.long)
    for i, (o_i, c_i, n_i) in enumerate(items):
        k = o_i.shape[0]
        to[i, :k] = o_i
        tc[i, :k] = c_i
        tn[i] = n_i
    return to.to(device, non_blocking=True), tc.to(device, non_blocking=True), tn.to(device, non_blocking=True)


def cmd_teacher_cache(args) -> None:
    device = torch.device("cuda")
    recs = R0.load_split_records("train")
    model = load_tcam(device)
    t0 = time.time()
    cache = precompute_tcam_ranked(model, recs, device)
    assert len(cache) == len(recs), f"cache {len(cache)} != train {len(recs)}"
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, str(CACHE_PATH))
    zero = sum(1 for _, _, c in cache.values() if c == 0)
    print(json.dumps({
        "samples": len(cache),
        "teacher_candidates_min": min(c for _, _, c in cache.values()),
        "teacher_candidates_max": max(c for _, _, c in cache.values()),
        "teacher_candidates_mean": sum(c for _, _, c in cache.values()) / len(cache),
        "samples_with_zero_candidates": zero,
        "elapsed_seconds": time.time() - t0,
        "cache_path": str(CACHE_PATH),
        "cache_sha256": P.file_sha256(CACHE_PATH),
    }, indent=2), flush=True)


# --------------------------------------------------------------------------- KD training


def train_arm_kd(
    kd_form: str,
    out_dir: Path,
    seed: int,
    total_steps: int = 9050,
    batch_size: int = 8,
    use_flip: bool = True,
    eval_every_epochs: int = 10,
    stop_after: int | None = None,
    kd_scale: float = 1.0,
) -> Path:
    assert kd_form in KD_FORMS, f"unknown KD form {kd_form!r}"
    P.set_seed(seed)
    deterministic = P.enable_determinism()
    device = torch.device("cuda")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_steps = stop_after or total_steps

    train_recs = R0.load_split_records("train")
    val_recs = R0.load_split_records("val")
    val_coco = R0.build_gt_coco(val_recs, "sonar")
    gt_map = R0.gt_xyxy_map(val_recs, "sonar")

    assert CACHE_PATH.exists(), f"run teacher-cache first: {CACHE_PATH}"
    tea_cache = torch.load(str(CACHE_PATH), map_location="cpu", weights_only=True)
    assert len(tea_cache) == len(train_recs), "teacher cache does not cover the train split"
    teacher_sha_start = P.file_sha256(TCAM_CKPT)

    model = R0.StreamYOLOX(arch="s", num_classes=3).to(device)
    init_info = model.init_coco(R0.COCO_S_CKPT)

    base_lr, min_lr = 0.00125, 0.0000625
    opt = P.build_sgd_yolox(model, base_lr=base_lr, wd=5e-4)

    img_cache = P.preload_image_bytes(train_recs, ["sonar_path"])
    ds = P.SingleModalityDataset(
        train_recs, modality="sonar", train=True, seed=seed,
        use_deg_aug=False, use_flip=use_flip, img_cache=img_cache,
    )
    steps_per_epoch = math.ceil(len(ds) / batch_size)

    start_epoch, global_step = 0, 0
    val_history: Dict[str, Any] = {}
    kd_history: Dict[str, Any] = {}
    pair_sum: Dict[str, float] = {}
    pair_n: Dict[str, int] = {}
    ckpt_last = out_dir / "last_full.pth"
    if ckpt_last.exists():
        st = torch.load(str(ckpt_last), map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"], strict=True)
        opt.load_state_dict(st["optimizer"])
        start_epoch = int(st["epoch"])
        global_step = int(st["global_step"])
        val_history = st.get("val_history", {})
        kd_history = st.get("kd_history", {})
        pair_sum = st.get("pair_sum", {})
        pair_n = st.get("pair_n", {})
        print(f"[{kd_form}/s] resumed at epoch {start_epoch}, step {global_step}/{run_steps}", flush=True)

    t0 = time.time()
    ep = start_epoch
    final_preds: List[Dict[str, Any]] = []
    while global_step < run_steps:
        ds.epoch = ep
        gen = torch.Generator()
        gen.manual_seed(seed * 1000 + ep)
        dl = DataLoader(
            ds, batch_size=batch_size, shuffle=True, num_workers=4,
            pin_memory=True, collate_fn=P.collate_single, generator=gen,
        )
        model.train()
        ep_loss, n_b, lr = 0.0, 0, base_lr
        ep_obj, ep_cls, ep_pairs, ep_act = 0.0, 0.0, 0.0, 0.0
        ep_t0 = time.time()
        for batch in dl:
            if global_step >= run_steps:
                break
            lr = P.cosine_lr(global_step, total_steps, base_lr, min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            imgs = batch["imgs"].to(device, non_blocking=True)
            gts = [P.make_gt_instance(xy, lb, device)
                   for xy, lb in zip(batch["xyxys"], batch["labels"])]
            stu_outs = model.forward_head(imgs)
            det_losses = model.bbox_head.loss_by_feat(*stu_outs, gts, batch["metas"])
            loss_det = sum(det_losses.values())

            son_valid_hw = [m["img_shape"] for m in batch["metas"]]
            so, sc, sn = select_confident_ranked(
                stu_outs[0], stu_outs[2], son_valid_hw, min_obj=MIN_OBJ)
            to, tc, tn = pack_teacher([m["sample_id"] for m in batch["metas"]], tea_cache, device)

            if kd_form == "orig":
                kd = cmold_responses((so, sc, sn), (to, tc, tn))
                loss_kd = kd["kd/loss_obj"] + kd["kd/loss_cls"]
                kd_cls = float(kd["kd/loss_cls"].item())
            else:
                kd = compute_path_a_cmold_loss(
                    stu_outs[0], stu_outs[2], son_valid_hw, (to, tc, tn),
                    alpha_obj=ZS_ALPHA_OBJ, beta_cls=ZS_BETA_CLS, tau_z=ZS_TAU, min_obj=MIN_OBJ)
                loss_kd = kd["kd/loss_obj"] + kd["kd/loss_cls_zscore"]
                kd_cls = float(kd["kd/loss_cls_zscore"].item())

            loss = loss_det + kd_scale * loss_kd
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {ep + 1} step {global_step}")

            pairs = torch.minimum(sn, tn)
            for sid, c in zip([m["sample_id"] for m in batch["metas"]], pairs.tolist()):
                pair_sum[sid] = pair_sum.get(sid, 0.0) + float(c)
                pair_n[sid] = pair_n.get(sid, 0) + 1

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=35.0)
            opt.step()
            ep_loss += float(loss.item())
            ep_obj += float(kd["kd/loss_obj"].item())
            ep_cls += kd_cls
            ep_pairs += float(pairs.float().mean().item())
            ep_act += float((pairs > 0).float().mean().item())
            n_b += 1
            global_step += 1

        ep += 1
        kd_history[str(global_step)] = {
            "loss_obj": ep_obj / max(n_b, 1),
            "loss_cls": ep_cls / max(n_b, 1),
            "mean_pairs": ep_pairs / max(n_b, 1),
            "active_frac": ep_act / max(n_b, 1),
        }
        msg = (f"[{kd_form}/s] ep {ep:03d} | step {global_step}/{run_steps} | "
               f"loss={ep_loss / max(n_b, 1):.4f} | kd_obj={ep_obj / max(n_b, 1):.4f} "
               f"kd_cls={ep_cls / max(n_b, 1):.4f} | pairs={ep_pairs / max(n_b, 1):.1f} "
               f"act={ep_act / max(n_b, 1):.3f} | {time.time() - ep_t0:.1f}s")
        last = global_step >= run_steps
        if last or ep % eval_every_epochs == 0:
            m, preds = P.evaluate_single_stream(
                model, val_recs, val_coco, modality="sonar", level="d0", device=device)
            val_history[str(global_step)] = {"d0": m}
            msg += (f" | Val1531 mAP={m['mAP'] * 100:.2f}% AP50={m['AP50'] * 100:.2f}% "
                    f"AP75={m['AP75'] * 100:.2f}%")
            torch.save(
                {"epoch": ep, "global_step": global_step, "model": model.state_dict(),
                 "optimizer": opt.state_dict(), "val_history": val_history,
                 "kd_history": kd_history, "pair_sum": pair_sum, "pair_n": pair_n},
                str(ckpt_last),
            )
            if last:
                final_preds = preds
        print(msg, flush=True)

    teacher_sha_end = P.file_sha256(TCAM_CKPT)
    if teacher_sha_end != teacher_sha_start:
        raise RuntimeError("teacher checkpoint changed during training")

    raw_path = out_dir / f"raw_epoch_{run_steps}steps.pth"
    torch.save({"state_dict": model.state_dict(), "updates": global_step}, str(raw_path))

    if not final_preds:
        _, final_preds = P.evaluate_single_stream(
            model, val_recs, val_coco, modality="sonar", level="d0", device=device)
    P.write_json(out_dir / "val1531_d0_predictions.json", final_preds)

    regime_of = _regime_of_recording()
    by_regime: Dict[str, Dict[str, float]] = {}
    for sid, tot in pair_sum.items():
        reg = regime_of[sid.rsplit("_", 1)[0]]
        d = by_regime.setdefault(reg, {"sum": 0.0, "n": 0, "active": 0})
        d["sum"] += tot / max(pair_n[sid], 1)
        d["n"] += 1
        d["active"] += 1 if tot > 0 else 0
    kd_by_regime = {
        k: {"samples": v["n"], "mean_pairs": v["sum"] / max(v["n"], 1),
            "active_frac": v["active"] / max(v["n"], 1)}
        for k, v in sorted(by_regime.items())
    }

    status: Dict[str, Any] = {
        "modality": "sonar",
        "arch": "s",
        "kd_form": kd_form,
        "kd_description": KD_FORMS[kd_form],
        "kd_scale": kd_scale,
        "deterministic": deterministic,
        "total_steps": total_steps,
        "run_steps": run_steps,
        "updates": global_step,
        "steps_per_epoch": steps_per_epoch,
        "epochs_completed": ep,
        "batch_size": batch_size,
        "seed": seed,
        "use_flip": use_flip,
        "use_deg_aug": False,
        "train_pairs": len(train_recs),
        "val_pairs": len(val_recs),
        "split_dir": str(R0.SPLIT_DIR),
        "init_ckpt": str(R0.COCO_S_CKPT),
        "init_sha256": P.file_sha256(R0.COCO_S_CKPT),
        "init_info": init_info,
        "teacher_ckpt": str(TCAM_CKPT),
        "teacher_sha256": P.file_sha256(TCAM_CKPT),
        "teacher_sha256_start": teacher_sha_start,
        "teacher_sha256_end": teacher_sha_end,
        "teacher_unchanged": teacher_sha_start == teacher_sha_end,
        "teacher_cache": str(CACHE_PATH),
        "teacher_cache_sha256": P.file_sha256(CACHE_PATH),
        "teacher_in_training_loop": False,
        "min_obj": MIN_OBJ,
        "raw_ckpt": str(raw_path),
        "raw_sha256": P.file_sha256(raw_path),
        "elapsed_seconds": time.time() - t0,
        "gpu": torch.cuda.get_device_name(0),
        "val_history": val_history,
        "kd_history": kd_history,
        "kd_by_regime": kd_by_regime,
        "final_pooled": P.coco_eval(val_coco, final_preds),
        "final_per_class": {
            R0.CLASS_NAMES[c - 1]: P.coco_eval(val_coco, final_preds, cat_ids=[c]) for c in (1, 2, 3)
        },
        "final_fixed_op": R0.fixed_op_metrics(gt_map, final_preds),
        "new_test_read": False,
        "source_test_read": False,
    }
    P.write_json(out_dir / "status.json", status)
    print(json.dumps({k: status[k] for k in ("final_pooled", "final_fixed_op", "kd_by_regime")},
                     indent=2, ensure_ascii=False), flush=True)
    return raw_path


def _regime_of_recording() -> Dict[str, str]:
    import csv
    out: Dict[str, str] = {}
    with (R0.SPLIT_DIR / "recordings.csv").open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            out[row["recording"]] = row["sonar_regime"]
    return out


# --------------------------------------------------------------------------- preflight


def cmd_preflight(args) -> None:
    import csv

    report: Dict[str, Any] = {}

    # 1. Disjointness, same convention as stage 0.
    train_s, val_s = set(R0.read_split("train")), set(R0.read_split("val"))
    train_recs = R0.load_split_records("train")
    val_recs = R0.load_split_records("val")
    tr_r = {r["recording"] for r in train_recs}
    va_r = {r["recording"] for r in val_recs}
    role_recs: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    with (R0.SPLIT_DIR / "recordings.csv").open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if int(row["selected_pairs"]) > 0:
                role_recs[row["role"]].add(row["recording"])
    report["disjoint"] = {
        "train_val_sample_overlap": len(train_s & val_s),
        "train_recordings": len(tr_r),
        "val_recordings": len(va_r),
        "test_recordings": len(role_recs["test"]),
        "train_val_recording_overlap": sorted(tr_r & va_r),
        "train_test_recording_overlap": sorted(tr_r & role_recs["test"]),
        "val_test_recording_overlap": sorted(va_r & role_recs["test"]),
        "recordings_csv_matches_lists": (tr_r == role_recs["train"] and va_r == role_recs["val"]),
    }

    # 2. Teacher provenance against stage 0.
    s0 = P.read_json(STAGE0_ROOT / "tcam/status.json")
    report["teacher"] = {
        "ckpt": str(TCAM_CKPT),
        "sha256": P.file_sha256(TCAM_CKPT),
        "stage0_recorded_sha256": s0["raw_sha256"],
        "matches_stage0": P.file_sha256(TCAM_CKPT) == s0["raw_sha256"],
        "stage0_updates": s0["updates"],
        "stage0_arch": s0["arch"],
    }

    # 3. Bit-exact check of the two candidate-selection implementations.
    device = torch.device("cuda")
    tcam = load_tcam(device)
    chunk = train_recs[:R0.SMOKE_BATCH]
    strided = train_recs[::max(1, len(train_recs) // 64)][:64]
    eq = {"batches": []}
    for name, sub in (("first8", chunk), ("strided64", strided)):
        imgs, hws = [], []
        for rec in sub:
            bgr = cv2.imread(rec["camera_path"], cv2.IMREAD_COLOR)
            pad, _, nh, nw = P.letterbox_bgr(bgr, 640)
            imgs.append(torch.from_numpy(pad).permute(2, 0, 1).float())
            hws.append((nh, nw))
        x = torch.stack(imgs, dim=0).to(device)
        with torch.no_grad():
            outs = tcam.forward_head(x)
        ro_a, rc_a, cnt_a = select_confident_ranked(outs[0], outs[2], hws, min_obj=MIN_OBJ)
        ro_b, rc_b, cnt_b = select_confident(
            tcam.bbox_head, outs, [_ShapeOnly(hw) for hw in hws], minimum_objectness=MIN_OBJ)
        eq["batches"].append({
            "name": name,
            "batch": len(sub),
            "recordings": len({r["recording"] for r in sub}),
            "counts_equal": bool(torch.equal(cnt_a.cpu(), cnt_b.cpu())),
            "counts_min": int(cnt_a.min().item()),
            "counts_max": int(cnt_a.max().item()),
            "objectness_max_abs_diff": float((ro_a - ro_b).abs().max().item()),
            "class_max_abs_diff": float((rc_a - rc_b).abs().max().item()),
            "objectness_bitwise_equal": bool(torch.equal(ro_a, ro_b)),
            "class_bitwise_equal": bool(torch.equal(rc_a, rc_b)),
        })
    report["selection_equivalence"] = eq

    # 4. Teacher cache coverage over the full train split.
    cache = precompute_tcam_ranked(tcam, train_recs, device)
    del tcam
    torch.cuda.empty_cache()
    report["teacher_cache"] = {
        "samples": len(cache),
        "train_pairs": len(train_recs),
        "covers_all_train": len(cache) == len(train_recs),
        "samples_with_zero_candidates": sum(1 for _, _, c in cache.values() if c == 0),
    }

    # 5. Step-0 smoke. A fresh YOLOXHead carries objectness bias
    # bias_init_with_prob(0.01) = -4.595, so sigmoid(obj) ~= 0.01 and no cell clears
    # the 0.10 threshold; both KD terms are structurally zero here. KD-only gradient
    # is therefore reported, and gate 5 is actually decided by kd-activity-probe.
    model = R0.StreamYOLOX(arch="s", num_classes=3).to(device)
    model.init_coco(R0.COCO_S_CKPT)
    ds = P.SingleModalityDataset(chunk, modality="sonar", train=True, seed=0,
                                 use_deg_aug=False, use_flip=True)
    dl = DataLoader(ds, batch_size=len(chunk), shuffle=False, num_workers=0, collate_fn=P.collate_single)
    batch = next(iter(dl))
    son_imgs = batch["imgs"].to(device)
    gts = [P.make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]
    smoke: Dict[str, Any] = {}
    for form in KD_FORMS:
        model.zero_grad(set_to_none=True)
        stu_outs = model.forward_head(son_imgs)
        det = sum(model.bbox_head.loss_by_feat(*stu_outs, gts, batch["metas"]).values())
        vhw = [m["img_shape"] for m in batch["metas"]]
        so, sc, sn = select_confident_ranked(stu_outs[0], stu_outs[2], vhw, min_obj=MIN_OBJ)
        to, tc, tn = pack_teacher([m["sample_id"] for m in batch["metas"]], cache, device)
        if form == "orig":
            kd = cmold_responses((so, sc, sn), (to, tc, tn))
            l_obj, l_cls = kd["kd/loss_obj"], kd["kd/loss_cls"]
        else:
            kd = compute_path_a_cmold_loss(
                stu_outs[0], stu_outs[2], vhw, (to, tc, tn),
                alpha_obj=ZS_ALPHA_OBJ, beta_cls=ZS_BETA_CLS, tau_z=ZS_TAU, min_obj=MIN_OBJ)
            l_obj, l_cls = kd["kd/loss_obj"], kd["kd/loss_cls_zscore"]
        kd_grad = 0.0
        if float(l_obj.item()) + float(l_cls.item()) > 0:
            gs = torch.autograd.grad(l_obj + l_cls, list(model.parameters()),
                                     retain_graph=True, allow_unused=True)
            kd_grad = math.sqrt(sum(float(g.pow(2).sum().item()) for g in gs if g is not None))
        (det + l_obj + l_cls).backward()
        smoke[form] = {
            "loss_det": float(det.item()),
            "loss_obj": float(l_obj.item()),
            "loss_cls": float(l_cls.item()),
            "all_finite": bool(torch.isfinite(det) and torch.isfinite(l_obj) and torch.isfinite(l_cls)),
            "student_cands_mean": float(sn.float().mean().item()),
            "teacher_cands_mean": float(tn.float().mean().item()),
            "mean_pairs": float(torch.minimum(sn, tn).float().mean().item()),
            "active_frac": float((torch.minimum(sn, tn) > 0).float().mean().item()),
            "kd_only_grad_norm": kd_grad,
        }
    report["kd_smoke_step0"] = smoke
    report["kd_smoke_step0_note"] = (
        "Objectness bias init is -4.595 (sigmoid 0.01), so no student cell clears "
        "the 0.10 threshold at step 0 and both KD terms are exactly 0. KD activity "
        "and non-zero KD gradient are established by kd-activity-probe."
    )

    # 6. Every arm starts from COCO-S; no 6:2:2 weight is touched.
    report["initialisation"] = {
        "student_init_ckpt": str(R0.COCO_S_CKPT),
        "student_init_sha256": P.file_sha256(R0.COCO_S_CKPT),
        "loads_622_weights": False,
        "resumes_from_b0_final": False,
    }

    sel_ok = all(b["counts_equal"] and b["objectness_bitwise_equal"] and b["class_bitwise_equal"]
                 for b in eq["batches"])
    ok = (
        report["disjoint"]["train_val_sample_overlap"] == 0
        and report["disjoint"]["recordings_csv_matches_lists"]
        and not report["disjoint"]["train_val_recording_overlap"]
        and not report["disjoint"]["train_test_recording_overlap"]
        and not report["disjoint"]["val_test_recording_overlap"]
        and report["teacher"]["matches_stage0"]
        and sel_ok
        and report["teacher_cache"]["covers_all_train"]
        and report["teacher_cache"]["samples_with_zero_candidates"] == 0
        and all(v["all_finite"] for v in smoke.values())
    )
    report["passed"] = bool(ok)
    report_path = Path(args.report) if getattr(args, "report", None) else OUT_ROOT / "preflight.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    P.write_json(report_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if not ok:
        raise SystemExit("preflight failed")


# --------------------------------------------------------------------------- KD activity probe


def cmd_kd_probe(args) -> None:
    """Gate-5 diagnosis.

    A fresh student has zero candidates at the 0.10 threshold because YOLOXHead
    initialises the objectness bias to bias_init_with_prob(0.01) = -4.595, i.e.
    sigmoid(obj) ~= 0.01. A step-0 smoke therefore cannot show KD gradients.
    This runs real training steps of each KD form and records when the KD path
    first becomes active, plus the KD-only gradient norm once it is.
    """
    device = torch.device("cuda")
    train_recs = R0.load_split_records("train")
    tea_cache = torch.load(str(CACHE_PATH), map_location="cpu", weights_only=True)

    out: Dict[str, Any] = {}
    for form in ("orig", "zs"):
        P.set_seed(0)
        model = R0.StreamYOLOX(arch="s", num_classes=3).to(device)
        model.init_coco(R0.COCO_S_CKPT)
        base_lr, min_lr = 0.00125, 0.0000625
        opt = P.build_sgd_yolox(model, base_lr=base_lr, wd=5e-4)
        img_cache = P.preload_image_bytes(train_recs, ["sonar_path"])
        ds = P.SingleModalityDataset(train_recs, modality="sonar", train=True, seed=0,
                                     use_deg_aug=False, use_flip=True, img_cache=img_cache)
        total_steps = 9050
        rows: List[Dict[str, Any]] = []
        step, ep, first_active = 0, 0, None
        while step < args.steps:
            ds.epoch = ep
            gen = torch.Generator()
            gen.manual_seed(0 * 1000 + ep)
            dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4,
                            pin_memory=True, collate_fn=P.collate_single, generator=gen)
            model.train()
            for batch in dl:
                if step >= args.steps:
                    break
                lr = P.cosine_lr(step, total_steps, base_lr, min_lr)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                imgs = batch["imgs"].to(device, non_blocking=True)
                gts = [P.make_gt_instance(xy, lb, device)
                       for xy, lb in zip(batch["xyxys"], batch["labels"])]
                stu_outs = model.forward_head(imgs)
                det = sum(model.bbox_head.loss_by_feat(*stu_outs, gts, batch["metas"]).values())
                vhw = [m["img_shape"] for m in batch["metas"]]
                so, sc, sn = select_confident_ranked(stu_outs[0], stu_outs[2], vhw, min_obj=MIN_OBJ)
                to, tc, tn = pack_teacher([m["sample_id"] for m in batch["metas"]], tea_cache, device)
                if form == "orig":
                    kd = cmold_responses((so, sc, sn), (to, tc, tn))
                    l_obj, l_cls = kd["kd/loss_obj"], kd["kd/loss_cls"]
                else:
                    kd = compute_path_a_cmold_loss(
                        stu_outs[0], stu_outs[2], vhw, (to, tc, tn),
                        alpha_obj=ZS_ALPHA_OBJ, beta_cls=ZS_BETA_CLS, tau_z=ZS_TAU, min_obj=MIN_OBJ)
                    l_obj, l_cls = kd["kd/loss_obj"], kd["kd/loss_cls_zscore"]
                pairs = torch.minimum(sn, tn)
                active = float((pairs > 0).float().mean().item())

                if step % args.every == 0 or (active > 0 and first_active is None):
                    kd_grad = 0.0
                    if float(l_obj.item()) + float(l_cls.item()) > 0:
                        gs = torch.autograd.grad(l_obj + l_cls, list(model.parameters()),
                                                 retain_graph=True, allow_unused=True)
                        kd_grad = math.sqrt(sum(
                            float(g.pow(2).sum().item()) for g in gs if g is not None))
                    rows.append({
                        "step": step,
                        "student_cands_mean": float(sn.float().mean().item()),
                        "teacher_cands_mean": float(tn.float().mean().item()),
                        "pairs_mean": float(pairs.float().mean().item()),
                        "active_frac": active,
                        "loss_obj": float(l_obj.item()),
                        "loss_cls": float(l_cls.item()),
                        "kd_only_grad_norm": kd_grad,
                    })
                    if active > 0 and first_active is None:
                        first_active = step

                loss = det + l_obj + l_cls
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=35.0)
                opt.step()
                step += 1
            ep += 1

        out[form] = {
            "probe_steps": args.steps,
            "first_step_with_active_kd": first_active,
            "final_row": rows[-1] if rows else None,
            "trace": rows,
        }
        print(f"[{form}] first active KD step = {first_active} | "
              f"final pairs={rows[-1]['pairs_mean']:.1f} act={rows[-1]['active_frac']:.3f} "
              f"kd_grad={rows[-1]['kd_only_grad_norm']:.4f}", flush=True)
        del model, opt
        torch.cuda.empty_cache()

    probe_path = Path(args.report) if getattr(args, "report", None) else OUT_ROOT / "kd-activity-probe.json"
    probe_path.parent.mkdir(parents=True, exist_ok=True)
    P.write_json(probe_path, out)
    print(json.dumps({k: {"first_step_with_active_kd": v["first_step_with_active_kd"],
                          "final_row": v["final_row"]} for k, v in out.items()},
                     indent=2, ensure_ascii=False), flush=True)


# --------------------------------------------------------------------------- val KD activity


@torch.no_grad()
def cmd_val_activity(args) -> None:
    """Per-regime count of student candidates at sigmoid(obj) >= 0.10 on Val1531.

    The pre-registration requires separating "KD contributed nothing on the unseen
    regimes" from "KD was inert overall". Training-set stratification can only cover
    the three train regimes, so the unseen-regime side has to be measured here.
    """
    device = torch.device("cuda")
    val_recs = R0.load_split_records("val")
    regime_of = _regime_of_recording()
    ds = P.SingleModalityDataset(val_recs, modality="sonar", train=False, fixed_level="d0",
                                 use_deg_aug=False, use_flip=False)
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4,
                    pin_memory=True, collate_fn=P.collate_single)

    report: Dict[str, Any] = {}
    for ckpt in args.ckpts:
        path = Path(ckpt)
        model = R0.StreamYOLOX(arch="s", num_classes=3).to(device)
        raw = torch.load(str(path), map_location="cpu", weights_only=True)
        model.load_state_dict(raw["state_dict"], strict=True)
        model.eval()
        per_rec: List[int] = []
        for batch in dl:
            outs = model.forward_head(batch["imgs"].to(device, non_blocking=True))
            vhw = [m["img_shape"] for m in batch["metas"]]
            _, _, cnt = select_confident_ranked(outs[0], outs[2], vhw, min_obj=MIN_OBJ)
            per_rec.extend(cnt.cpu().tolist())
        assert len(per_rec) == len(val_recs)

        by_reg: Dict[str, Dict[str, float]] = {}
        for rec, c in zip(val_recs, per_rec):
            d = by_reg.setdefault(regime_of[rec["recording"]], {"frames": 0, "sum": 0, "zero": 0})
            d["frames"] += 1
            d["sum"] += c
            d["zero"] += 1 if c == 0 else 0
        report[path.parent.name] = {
            "ckpt": str(path),
            "frames": len(per_rec),
            "overall_mean_cands": sum(per_rec) / len(per_rec),
            "overall_zero_frac": sum(1 for c in per_rec if c == 0) / len(per_rec),
            "by_regime": {
                k: {"frames": v["frames"], "mean_cands": v["sum"] / v["frames"],
                    "zero_frac": v["zero"] / v["frames"]}
                for k, v in sorted(by_reg.items())
            },
        }
        print(f"[{path.parent.name}] mean={report[path.parent.name]['overall_mean_cands']:.2f} "
              f"zero={report[path.parent.name]['overall_zero_frac']:.3f}", flush=True)
        del model
        torch.cuda.empty_cache()

    P.write_json(OUT_ROOT / "val-kd-activity.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


# --------------------------------------------------------------------------- summarize


def cmd_summarize(args) -> None:
    arms: Dict[str, Any] = {}
    for d in sorted(p for p in OUT_ROOT.iterdir() if p.is_dir() and (p / "status.json").exists()):
        s = P.read_json(d / "status.json")
        arms[d.name] = {
            "seed": s["seed"],
            "kd_form": s.get("kd_form", "none"),
            "updates": s["updates"],
            "AP50": s["final_pooled"]["AP50"],
            "mAP": s["final_pooled"]["mAP"],
            "wrong_top1": s["final_fixed_op"]["overall"]["wrong_top1"],
            "miss": s["final_fixed_op"]["overall"]["miss"],
        }
    P.write_json(OUT_ROOT / "stage1-arms.json", arms)
    print(json.dumps(arms, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    register_mmdet()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--report", type=str, default=None,
                       help="Where to write the report. Defaults to the stage-1 preflight.json; "
                            "stage 2 passes its own path so stage-1 evidence is not overwritten.")
    sub.add_parser("teacher-cache")

    p_probe = sub.add_parser("kd-activity-probe")
    p_probe.add_argument("--steps", type=int, default=400)
    p_probe.add_argument("--every", type=int, default=20)
    p_probe.add_argument("--batch-size", type=int, default=8)
    p_probe.add_argument("--report", type=str, default=None,
                         help="Where to write the probe. Defaults to the stage-1 path.")

    p_b0 = sub.add_parser("train-b0")
    p_b0.add_argument("--seed", type=int, required=True)
    p_b0.add_argument("--batch-size", type=int, default=8)
    p_b0.add_argument("--out-dir", type=str, default=None)

    p_kd = sub.add_parser("train-kd")
    p_kd.add_argument("--form", choices=sorted(KD_FORMS), required=True)
    p_kd.add_argument("--seed", type=int, required=True)
    p_kd.add_argument("--batch-size", type=int, default=8)
    p_kd.add_argument("--stop-after", type=int, default=None,
                      help="Stop early for an end-to-end dry run; the cosine schedule "
                           "still spans the full 9,050 steps.")
    p_kd.add_argument("--out-dir", type=str, default=None)
    p_kd.add_argument("--kd-scale", type=float, default=1.0,
                      help="Scale on the KD terms. 0 runs the KD code path with the KD "
                           "gradient removed, to check it reproduces the B0 recipe.")

    sub.add_parser("summarize")

    p_va = sub.add_parser("val-activity")
    p_va.add_argument("--ckpts", nargs="+", required=True)

    args = ap.parse_args()
    if args.cmd == "preflight":
        cmd_preflight(args)
    elif args.cmd == "teacher-cache":
        cmd_teacher_cache(args)
    elif args.cmd == "kd-activity-probe":
        cmd_kd_probe(args)
    elif args.cmd == "train-b0":
        b0_dir = Path(args.out_dir) if args.out_dir else OUT_ROOT / f"b0-sonar-seed{args.seed}"
        R0.train_arm("sonar", "s", b0_dir, total_steps=9050,
                     batch_size=args.batch_size, seed=args.seed, use_flip=True)
    elif args.cmd == "train-kd":
        out_dir = Path(args.out_dir) if args.out_dir else OUT_ROOT / f"c1-{args.form}-seed{args.seed}"
        train_arm_kd(args.form, out_dir, seed=args.seed, batch_size=args.batch_size,
                     stop_after=args.stop_after, kd_scale=args.kd_scale)
    elif args.cmd == "summarize":
        cmd_summarize(args)
    elif args.cmd == "val-activity":
        cmd_val_activity(args)


if __name__ == "__main__":
    main()
