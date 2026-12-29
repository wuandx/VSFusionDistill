"""Wave 9 (UXO SonarAug A-E KD Controls on RTX 5090 D v2):
  Reuses existing Wave 2D endpoints:
    - A: b0-sonaraug        (8/8 completed, Val1531 mAP 44.41%, AP50 76.22%)
    - D: c1-orig-sonaraug   (8/8 completed, Val1531 mAP 44.76%, AP50 78.87%)
  Trains 24 new controlled runs (3 arms x seed 0..7, 50 ep / 9,050 steps each):
    - B (b-obj-only):  YOLOX hard supervision + real camera objectness KD only (no cls KD loss)
    - C (c-cls-mean):  YOLOX hard supervision + real camera objectness KD + OOR same-class same-rank mean cls soft target
    - E (e-cls-shuf):  YOLOX hard supervision + real camera objectness KD + OOR same-class same-rank 1-to-1 shuffled cls target

Design guarantees (per experiment/plans/uxo-wave9-kd-controls-20261228.md):
  - Never modifies run_uxo_wave2_sonaraug.py, run_uxo_sonar_regime_kd.py, or rank_kd_runtime.py.
  - Strict UXO_DETERMINISTIC=1, batch=8, 9,050 updates, num_workers=0, pin_memory=False.
  - Hard SHA-256 verification of yolox_s_coco.pth, tcam.pth, tcam-ranked-train1445.pt, and class-targets.npz.
  - Zero-trajectory-interference mechanistic probes:
      * Per-epoch @torch.no_grad() matched-cell GT-IoU mismatch (<0.50 / <0.10 / rank-0 <0.50) & SimOTA positive overlap.
      * Fixed 64-sample clean Train1445 gradient norm & cosine probe at epochs 1/10/20/30/40/50 (eval mode, isolated RNG, no opt.step).
      * Standalone --probe-only mode to run the identical epoch-50 probe across all 40 A-E weights (+ C1-zs extension).
  - Pre-launch --selftest-only includes static gradient/target gates PLUS a live 1-epoch (181 steps)
    D seed 0 parity check against historical Wave 2D status.json (< 1e-6 max abs diff).
  - NEVER reads Test1449 or source test COCO (new_test_read=False, source_test_read=False).
"""
from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import random
import sys
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
ORIG_REPO = Path("/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill")
if ORIG_REPO.is_dir():
    sys.path.insert(0, str(ORIG_REPO))
sys.path.insert(0, str(ROOT / "tools/baselines"))

from da_cmold_models import register_mmdet  # noqa: E402
from da_cmold_phase2 import select_confident_ranked  # noqa: E402
from rank_kd_runtime import TEMPERATURE, cmold_responses  # noqa: E402
import run_da_cmold_phase1 as P  # noqa: E402
import run_uxo_sonar_regime_kd as rkd  # noqa: E402
import run_uxo_sonar_regime_shift as regime  # noqa: E402
from run_uxo_wave2_sonaraug import SonarAugDataset  # noqa: E402

EXPECTED_COCO_S_SHA256 = "4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760"
EXPECTED_TCAM_SHA256 = "fb29b3916d13bae2e75cce416cd112769678170d81bd923ef705c590037d58e5"
EXPECTED_CACHE_SHA256 = "eda7b7a304c58d3bc98812427850bc2debc01b305eecebcde92dc9175f1286b8"
EXPECTED_TARGETS_SHA256 = "50f66c1e2f0e5b0066f0b1be423202e9d8321e422eb96d708424a1730bdba2dd"

# Historical Dec 17 Wave 2D c1-orig-sonaraug seed 0 epoch-1 (step 181) ground truth
HIST_D_SEED0_EP1 = {
    "loss_obj": 0.1644664752137595,
    "loss_cls": 0.6465449873255102,
    "mean_pairs": 8.054696135758036,
    "active_frac": 0.9592541436464088,
}

MIN_OBJ = 0.10
PROBE_EPOCHS = {1, 10, 20, 30, 40, 50}
VALID_ARMS = ("b-obj-only", "c-cls-mean", "e-cls-shuf")
ARM_DESCRIPTIONS = {
    "b-obj-only": "Arm B: YOLOX hard det + real camera objectness KD only (cls KD loss disabled, zero cls-KD grad)",
    "c-cls-mean": "Arm C: YOLOX hard det + real camera objectness KD + OOR same-class same-rank mean cls soft target (T=2)",
    "e-cls-shuf": "Arm E: YOLOX hard det + real camera objectness KD + OOR same-class same-rank 1-to-1 shuffled cls target (T=2)",
    "d-orig-parity": "Arm D (parity check only): exact Wave 2D c1-orig-sonaraug (real obj + real cls KD, T=2)",
}


# ---------------------------------------------------------------------------
# Paths & RNG isolation
# ---------------------------------------------------------------------------


def configure_paths() -> Dict[str, Path]:
    inputs = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    regime.COCO_S_CKPT = ROOT / "runs/recording-repartition-5890/assets/yolox_s_coco.pth"

    run_root = ROOT / "runs/uxo-sonar-regime-fusion-lite"
    wave2_root = run_root / "wave2"
    wave9_root = run_root / "wave9-kd-controls"
    wave9_root.mkdir(parents=True, exist_ok=True)

    tcam_ckpt = run_root / "inputs/tcam.pth"
    cache_path = wave2_root / "teacher-cache/tcam-ranked-train1445.pt"

    # Prefer staged copy inside wave9-kd-controls/inputs, fall back to local archive path
    targets_candidates = [
        wave9_root / "inputs/class-targets.npz",
        ROOT / "experiment/archive/uxo-kd-transfer-audit/controls/class-targets.npz",
    ]
    targets_path = next((p for p in targets_candidates if p.is_file()), targets_candidates[0])

    rkd.ROOT = ROOT
    rkd.R0 = regime
    rkd.TCAM_CKPT = tcam_ckpt
    rkd.OUT_ROOT = wave9_root
    rkd.CACHE_PATH = cache_path

    return {
        "run_root": run_root,
        "wave2_root": wave2_root,
        "wave9_root": wave9_root,
        "tcam_ckpt": tcam_ckpt,
        "cache_path": cache_path,
        "targets_path": targets_path,
        "coco_s_ckpt": regime.COCO_S_CKPT,
    }


@contextlib.contextmanager
def preserve_rng_state():
    """Save and restore Python, NumPy, Torch CPU & CUDA RNG states so probes never affect training."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def verify_asset_hashes(paths: Dict[str, Path]) -> Dict[str, str]:
    checks = [
        ("coco_s_sha256", paths["coco_s_ckpt"], EXPECTED_COCO_S_SHA256),
        ("tcam_sha256", paths["tcam_ckpt"], EXPECTED_TCAM_SHA256),
        ("cache_sha256", paths["cache_path"], EXPECTED_CACHE_SHA256),
        ("targets_npz_sha256", paths["targets_path"], EXPECTED_TARGETS_SHA256),
    ]
    out: Dict[str, str] = {}
    for key, p, expected in checks:
        assert p.is_file(), f"Missing required frozen asset: {p}"
        actual = P.file_sha256(p)
        assert actual == expected, f"SHA-256 mismatch for {p}: actual={actual}, expected={expected}"
        out[key] = actual
    return out


# ---------------------------------------------------------------------------
# Controlled teacher cache builder (B / C / E / D-parity)
# ---------------------------------------------------------------------------


def load_base_cache_and_targets(
    paths: Dict[str, Path],
    train_recs: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor, int]], Dict[str, np.ndarray]]:
    base_cache = torch.load(str(paths["cache_path"]), map_location="cpu", weights_only=True)
    assert len(base_cache) == len(train_recs) == 1445, (
        f"Expected 1445 cached train samples, got cache={len(base_cache)}, train={len(train_recs)}"
    )
    train_sids = [r["sample_id"] for r in train_recs]

    with np.load(str(paths["targets_path"]), allow_pickle=False) as z:
        pack = {k: z[k].copy() for k in z.files}

    assert str(pack["source_cache_sha256"].item()) == EXPECTED_CACHE_SHA256
    npz_sids = [str(s) for s in pack["sample_id"].tolist()]
    assert npz_sids == train_sids, "class-targets.npz sample_id ordering does not match train.txt"
    for i, rec in enumerate(train_recs):
        sid = rec["sample_id"]
        assert int(pack["gt_class"][i]) == int(rec["label"]), f"gt_class mismatch on {sid}"
        assert int(pack["teacher_count"][i]) == int(base_cache[sid][2]), f"teacher_count mismatch on {sid}"
    return base_cache, pack


def build_arm_teacher_cache(
    arm: str,
    seed: int,
    base_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, int]],
    pack: Dict[str, np.ndarray],
) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor, int]], Dict[str, Any]]:
    """Construct per-sample (obj_logits, cls_logits, count) keyed by sample_id.

    CRITICAL: Always preserves original frame's objectness logits and candidate count verbatim.
    Only modifies classification logits for C (class-mean) and E (same-class OOR 1-to-1 shuffle).
    """
    sids = [str(s) for s in pack["sample_id"].tolist()]
    counts = pack["teacher_count"]
    fixed_mask = pack["fixed_mask"]
    c_logits = pack["C_logits"]
    e_donor = pack["E_donor_index"]
    e_perm_seeds = pack["E_permutation_seed"]

    if arm in ("d-orig-parity", "b-obj-only"):
        cache = {
            sid: (base_cache[sid][0].clone(), base_cache[sid][1].clone(), int(base_cache[sid][2]))
            for sid in sids
        }
        meta = {
            "arm": arm,
            "cls_kd_enabled": (arm == "d-orig-parity"),
            "replaced_candidates": 0,
            "total_candidates": int(counts.sum()),
            "fixed_candidates": 0,
            "permutation_seed": None,
        }
        return cache, meta

    if arm == "c-cls-mean":
        cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, int]] = {}
        replaced = 0
        fixed_n = 0
        for i, sid in enumerate(sids):
            o_i, orig_c_i, n_i = base_cache[sid]
            assert int(n_i) == int(counts[i])
            assert orig_c_i.shape[0] == max(1, int(n_i))
            new_c = torch.from_numpy(c_logits[i, :orig_c_i.shape[0]].astype(np.float32, copy=True))
            # Verify fixed slots preserve exact original logits
            for r in range(int(n_i)):
                if bool(fixed_mask[i, r]):
                    assert torch.equal(new_c[r], orig_c_i[r]), f"C fixed_mask mismatch at {sid} r={r}"
                    fixed_n += 1
                else:
                    replaced += 1
            cache[sid] = (o_i.clone(), new_c, int(n_i))
        assert replaced == 13010 and fixed_n == 2, f"Unexpected C counts: replaced={replaced}, fixed={fixed_n}"
        meta = {
            "arm": arm,
            "cls_kd_enabled": True,
            "replaced_candidates": replaced,
            "total_candidates": int(counts.sum()),
            "fixed_candidates": fixed_n,
            "permutation_seed": None,
        }
        return cache, meta

    if arm == "e-cls-shuf":
        assert 0 <= seed < e_donor.shape[0], f"seed {seed} out of range for E_donor_index"
        donor_mat = e_donor[seed]  # [1445, 10]
        rec_ids = [sid.rsplit("_", 1)[0] for sid in sids]
        gt_cls = pack["gt_class"]
        cache = {}
        replaced = 0
        fixed_n = 0
        for i, sid in enumerate(sids):
            o_i, orig_c_i, n_i = base_cache[sid]
            k = orig_c_i.shape[0]
            assert int(n_i) == int(counts[i]) and k == max(1, int(n_i))
            # Check sentinel -1 outside valid ranks
            if int(n_i) < donor_mat.shape[1]:
                assert bool((donor_mat[i, int(n_i):] == -1).all()), f"Non -1 padding in E at {sid}"
            rows = []
            for r in range(int(n_i)):
                j = int(donor_mat[i, r])
                assert 0 <= j < len(sids), f"Invalid donor index {j} at {sid} r={r}"
                assert int(gt_cls[j]) == int(gt_cls[i]), f"Class mismatch donor {j} -> {i}"
                assert int(counts[j]) > r, f"Donor {j} lacks rank {r}"
                if bool(fixed_mask[i, r]):
                    assert j == i, f"Fixed slot must map to self at {sid} r={r}"
                    fixed_n += 1
                else:
                    assert rec_ids[j] != rec_ids[i], f"Same-recording donor at {sid} r={r}"
                    replaced += 1
                rows.append(base_cache[sids[j]][1][r].clone())
            new_c = torch.stack(rows, dim=0) if rows else orig_c_i.clone()
            cache[sid] = (o_i.clone(), new_c, int(n_i))
        assert replaced == 13010 and fixed_n == 2, f"Unexpected E counts: replaced={replaced}, fixed={fixed_n}"
        meta = {
            "arm": arm,
            "cls_kd_enabled": True,
            "replaced_candidates": replaced,
            "total_candidates": int(counts.sum()),
            "fixed_candidates": fixed_n,
            "permutation_seed": int(e_perm_seeds[seed]),
        }
        return cache, meta

    raise ValueError(f"Unsupported arm {arm!r}")


# ---------------------------------------------------------------------------
# Selection with flat indices + zero-interference mechanistic probes
# ---------------------------------------------------------------------------


def select_confident_ranked_with_idx(
    cls_scores: Sequence[torch.Tensor],
    obj_scores: Sequence[torch.Tensor],
    valid_hw: Sequence[Tuple[int, int]],
    min_obj: float = MIN_OBJ,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Identical to da_cmold_phase2.select_confident_ranked, additionally returning flat indices."""
    C = cls_scores[0].shape[1]
    device = obj_scores[0].device
    strides = (8, 16, 32)

    flat_obj = torch.cat([o.flatten(1) for o in obj_scores], dim=1)
    flat_cls = torch.cat([c.flatten(2) for c in cls_scores], dim=2).transpose(1, 2)

    centers_list = []
    for o, s in zip(obj_scores, strides):
        H, W = o.shape[2], o.shape[3]
        ys = (torch.arange(H, device=device, dtype=flat_obj.dtype) + 0.5) * s
        xs = (torch.arange(W, device=device, dtype=flat_obj.dtype) + 0.5) * s
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        centers_list.append(torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1))
    centers = torch.cat(centers_list, dim=0)
    hw = flat_obj.new_tensor(valid_hw)
    valid = (centers[None, :, :] < hw[:, None, :]).all(dim=-1)

    probs = flat_obj.detach().sigmoid()
    keep = valid & (probs >= min_obj)
    counts = keep.sum(dim=1)
    width = max(1, int(counts.max().item()))
    idx = probs.masked_fill(~keep, -float("inf")).argsort(dim=1, descending=True, stable=True)[:, :width]
    ranked_obj = flat_obj.gather(1, idx)
    ranked_cls = flat_cls.gather(1, idx[..., None].expand(-1, -1, C))
    return ranked_obj, ranked_cls, counts, idx


@torch.no_grad()
def compute_batch_mismatch_stats(
    head: torch.nn.Module,
    stu_outs: Tuple[Sequence[torch.Tensor], Sequence[torch.Tensor], Sequence[torch.Tensor]],
    sidx: torch.Tensor,
    pairs: torch.Tensor,
    gts: Sequence[Any],
    metas: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Zero-interference @torch.no_grad() matched-cell GT-IoU & SimOTA overlap diagnostic."""
    cls_scores, bbox_preds, obj_scores = stu_outs
    B = obj_scores[0].shape[0]
    featmap_sizes = [o.shape[2:] for o in obj_scores]
    priors = torch.cat(
        head.prior_generator.grid_priors(
            featmap_sizes,
            dtype=obj_scores[0].dtype,
            device=obj_scores[0].device,
            with_stride=True,
        ),
        dim=0,
    )  # [N, 4]
    flat_cls = torch.cat(
        [c.detach().permute(0, 2, 3, 1).reshape(B, -1, head.num_classes) for c in cls_scores],
        dim=1,
    )
    flat_box = torch.cat(
        [b.detach().permute(0, 2, 3, 1).reshape(B, -1, 4) for b in bbox_preds],
        dim=1,
    )
    flat_obj = torch.cat(
        [o.detach().permute(0, 2, 3, 1).reshape(B, -1) for o in obj_scores],
        dim=1,
    )

    total_matched = 0
    iou_lt_50 = 0
    iou_lt_10 = 0
    iou_sum = 0.0
    simota_pos_hits = 0
    rank0_active = 0
    rank0_iou_lt_50 = 0
    rank0_simota_pos = 0

    pairs_list = pairs.tolist()
    for i in range(B):
        k = int(pairs_list[i])
        if k <= 0:
            continue
        decoded_i = head._bbox_decode(priors, flat_box[i])  # [N, 4]
        sel = sidx[i, :k]  # [k]
        gt_b = gts[i].bboxes  # [1, 4]
        sel_boxes = decoded_i[sel]  # [k, 4]
        # Vectorized IoU against single GT box
        ix1 = torch.maximum(sel_boxes[:, 0], gt_b[0, 0])
        iy1 = torch.maximum(sel_boxes[:, 1], gt_b[0, 1])
        ix2 = torch.minimum(sel_boxes[:, 2], gt_b[0, 2])
        iy2 = torch.minimum(sel_boxes[:, 3], gt_b[0, 3])
        inter = (ix2 - ix1).clamp_min(0.0) * (iy2 - iy1).clamp_min(0.0)
        area_s = (sel_boxes[:, 2] - sel_boxes[:, 0]).clamp_min(0.0) * (sel_boxes[:, 3] - sel_boxes[:, 1]).clamp_min(0.0)
        area_g = (gt_b[0, 2] - gt_b[0, 0]).clamp_min(0.0) * (gt_b[0, 3] - gt_b[0, 1]).clamp_min(0.0)
        ious = inter / (area_s + area_g - inter).clamp_min(1e-6)

        fg_mask, *_ = head._get_targets_single(
            priors, flat_cls[i], decoded_i, flat_obj[i], gts[i], metas[i]
        )
        is_pos = fg_mask[sel]

        total_matched += k
        iou_lt_50 += int((ious < 0.50).sum().item())
        iou_lt_10 += int((ious < 0.10).sum().item())
        iou_sum += float(ious.sum().item())
        simota_pos_hits += int(is_pos.sum().item())
        rank0_active += 1
        if float(ious[0].item()) < 0.50:
            rank0_iou_lt_50 += 1
        if bool(is_pos[0].item()):
            rank0_simota_pos += 1

    return {
        "total_matched": total_matched,
        "iou_lt_50": iou_lt_50,
        "iou_lt_10": iou_lt_10,
        "iou_sum": iou_sum,
        "simota_pos_hits": simota_pos_hits,
        "rank0_active": rank0_active,
        "rank0_iou_lt_50": rank0_iou_lt_50,
        "rank0_simota_pos": rank0_simota_pos,
    }


def _finalize_mismatch_accum(acc: Dict[str, float]) -> Dict[str, float]:
    n = max(int(acc["total_matched"]), 1)
    r0 = max(int(acc["rank0_active"]), 1)
    return {
        "matched_cells_total": int(acc["total_matched"]),
        "bg_mismatch_iou50_frac": float(acc["iou_lt_50"]) / n,
        "bg_mismatch_iou10_frac": float(acc["iou_lt_10"]) / n,
        "matched_mean_gt_iou": float(acc["iou_sum"]) / n,
        "simota_pos_overlap_frac": float(acc["simota_pos_hits"]) / n,
        "simota_neg_overlap_frac": 1.0 - float(acc["simota_pos_hits"]) / n,
        "rank0_active_frames": int(acc["rank0_active"]),
        "rank0_bg_mismatch_iou50_frac": float(acc["rank0_iou_lt_50"]) / r0,
        "rank0_simota_pos_frac": float(acc["rank0_simota_pos"]) / r0,
    }


def select_probe_records(train_recs: Sequence[Dict[str, Any]], count: int = 64) -> List[Dict[str, Any]]:
    """Fixed deterministic 64-sample Train1445 probe subset covering all 17 train recordings."""
    stride = max(1, len(train_recs) // count)
    sub = list(train_recs[::stride][:count])
    assert len(sub) == count
    return sub


def run_gradient_probe(
    model: torch.nn.Module,
    probe_recs: Sequence[Dict[str, Any]],
    arm_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, int]],
    d_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, int]],
    c_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, int]],
    e_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, int]],
    arm: str,
    device: torch.device,
    img_cache: Optional[Dict[str, bytes]] = None,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Fixed-64-sample gradient norm/cosine & counterfactual target probe.

    Runs in model.eval() with isolated RNG and torch.autograd.grad so BN running
    statistics, model parameters, optimizer state, and training RNG are NEVER modified.
    """
    was_training = model.training
    with preserve_rng_state():
        model.eval()
        named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        params = [p for _, p in named_params]
        param_names = [n for n, _ in named_params]

        groups = {
            "conv_cls": [i for i, n in enumerate(param_names) if "bbox_head.multi_level_conv_cls" in n],
            "conv_obj": [i for i, n in enumerate(param_names) if "bbox_head.multi_level_conv_obj" in n],
            "head": [i for i, n in enumerate(param_names) if n.startswith("bbox_head.")],
            "all": list(range(len(params))),
        }

        grad_keys = ("det", "obj", "cls_arm", "cls_D", "cls_C", "cls_E")
        acc_grads: Dict[str, List[torch.Tensor]] = {
            k: [torch.zeros(p.shape, dtype=torch.float32, device="cpu") for p in params] for k in grad_keys
        }

        ds = P.SingleModalityDataset(
            list(probe_recs), modality="sonar", train=False, fixed_level="d0",
            use_deg_aug=False, use_flip=False, img_cache=img_cache,
        )
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0,
                        pin_memory=False, collate_fn=P.collate_single)

        n_batches = 0
        loss_sums = {k: 0.0 for k in grad_keys}
        pairs_sum = 0.0
        act_sum = 0.0
        tv_c_vs_d_sum, tv_e_vs_d_sum, tv_cells = 0.0, 0.0, 0
        mm_acc = {
            "total_matched": 0, "iou_lt_50": 0, "iou_lt_10": 0, "iou_sum": 0.0,
            "simota_pos_hits": 0, "rank0_active": 0, "rank0_iou_lt_50": 0, "rank0_simota_pos": 0,
        }

        for batch in dl:
            n_batches += 1
            imgs = batch["imgs"].to(device, non_blocking=False)
            gts = [P.make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]
            sids = [m["sample_id"] for m in batch["metas"]]
            vhw = [m["img_shape"] for m in batch["metas"]]

            stu_outs = model.forward_head(imgs)
            det_losses = model.bbox_head.loss_by_feat(*stu_outs, gts, batch["metas"])
            loss_det = sum(det_losses.values())

            so, sc, sn, sidx = select_confident_ranked_with_idx(
                stu_outs[0], stu_outs[2], vhw, min_obj=MIN_OBJ
            )
            to_a, tc_a, tn_a = rkd.pack_teacher(sids, arm_cache, device)
            to_d, tc_d, tn_d = rkd.pack_teacher(sids, d_cache, device)
            to_c, tc_c, tn_c = rkd.pack_teacher(sids, c_cache, device)
            to_e, tc_e, tn_e = rkd.pack_teacher(sids, e_cache, device)

            kd_a = cmold_responses((so, sc, sn), (to_a, tc_a, tn_a))
            kd_d = cmold_responses((so, sc, sn), (to_d, tc_d, tn_d))
            kd_c = cmold_responses((so, sc, sn), (to_c, tc_c, tn_c))
            kd_e = cmold_responses((so, sc, sn), (to_e, tc_e, tn_e))

            pairs = torch.minimum(sn, tn_d)
            pairs_sum += float(pairs.float().mean().item())
            act_sum += float((pairs > 0).float().mean().item())

            with torch.no_grad():
                b_mm = compute_batch_mismatch_stats(model.bbox_head, stu_outs, sidx, pairs, gts, batch["metas"])
                for mk in mm_acc:
                    mm_acc[mk] += b_mm[mk]
                w = min(so.shape[1], to_d.shape[1])
                matched = torch.arange(w, device=device)[None, :] < pairs[:, None]
                if bool(matched.any().item()):
                    p_d = F.softmax(tc_d[:, :w] / TEMPERATURE, dim=-1)
                    p_c = F.softmax(tc_c[:, :w] / TEMPERATURE, dim=-1)
                    p_e = F.softmax(tc_e[:, :w] / TEMPERATURE, dim=-1)
                    tv_cd = 0.5 * (p_c - p_d).abs().sum(dim=-1)
                    tv_ed = 0.5 * (p_e - p_d).abs().sum(dim=-1)
                    tv_c_vs_d_sum += float(tv_cd[matched].sum().item())
                    tv_e_vs_d_sum += float(tv_ed[matched].sum().item())
                    tv_cells += int(matched.sum().item())

            losses_map = {
                "det": loss_det,
                "obj": kd_d["kd/loss_obj"],
                "cls_arm": so.new_zeros(()) if arm in ("b-obj-only", "a-b0") else kd_a["kd/loss_cls"],
                "cls_D": kd_d["kd/loss_cls"],
                "cls_C": kd_c["kd/loss_cls"],
                "cls_E": kd_e["kd/loss_cls"],
            }
            active_keys = [gk for gk, lv in losses_map.items() if lv.requires_grad and float(lv.item()) != 0.0]
            for gk, loss_val in losses_map.items():
                loss_sums[gk] += float(loss_val.item())
            for idx_k, gk in enumerate(active_keys):
                loss_val = losses_map[gk]
                gs = torch.autograd.grad(
                    loss_val, params, retain_graph=(idx_k + 1 < len(active_keys)), allow_unused=True
                )
                for pi, g in enumerate(gs):
                    if g is not None:
                        acc_grads[gk][pi].add_(g.detach().float().cpu())
            del stu_outs, det_losses, loss_det, kd_a, kd_d, kd_c, kd_e, losses_map, imgs, gts

        inv_b = 1.0 / max(n_batches, 1)
        for gk in grad_keys:
            for t in acc_grads[gk]:
                t.mul_(inv_b)

        def _norm(gk: str, idxs: Sequence[int]) -> float:
            s = sum(float(acc_grads[gk][i].pow(2).sum().item()) for i in idxs)
            return math.sqrt(s)

        def _cos(g1: str, g2: str, idxs: Sequence[int]) -> Optional[float]:
            n1, n2 = _norm(g1, idxs), _norm(g2, idxs)
            if n1 <= 1e-12 or n2 <= 1e-12:
                return None
            dot = sum(float((acc_grads[g1][i] * acc_grads[g2][i]).sum().item()) for i in idxs)
            return float(dot / (n1 * n2))

        def _diff_norm(g1: str, g2: str, idxs: Sequence[int]) -> float:
            s = sum(float((acc_grads[g1][i] - acc_grads[g2][i]).pow(2).sum().item()) for i in idxs)
            return math.sqrt(s)

        grad_metrics: Dict[str, Any] = {}
        for gname, idxs in groups.items():
            n_d = _norm("cls_D", idxs)
            grad_metrics[gname] = {
                "norm_det": _norm("det", idxs),
                "norm_obj": _norm("obj", idxs),
                "norm_cls_arm": _norm("cls_arm", idxs),
                "norm_cls_D": n_d,
                "norm_cls_C": _norm("cls_C", idxs),
                "norm_cls_E": _norm("cls_E", idxs),
                "cos_det_cls_arm": _cos("det", "cls_arm", idxs),
                "cos_det_obj": _cos("det", "obj", idxs),
                "cos_obj_cls_arm": _cos("obj", "cls_arm", idxs),
                "cos_det_cls_D": _cos("det", "cls_D", idxs),
                "cos_det_cls_C": _cos("det", "cls_C", idxs),
                "cos_det_cls_E": _cos("det", "cls_E", idxs),
                "cos_cls_C_vs_D": _cos("cls_C", "cls_D", idxs),
                "cos_cls_E_vs_D": _cos("cls_E", "cls_D", idxs),
                "diff_cls_C_vs_D": _diff_norm("cls_C", "cls_D", idxs),
                "diff_cls_E_vs_D": _diff_norm("cls_E", "cls_D", idxs),
                "rel_diff_cls_C_vs_D": (_diff_norm("cls_C", "cls_D", idxs) / n_d) if n_d > 1e-12 else None,
                "rel_diff_cls_E_vs_D": (_diff_norm("cls_E", "cls_D", idxs) / n_d) if n_d > 1e-12 else None,
            }

        model.train(was_training)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "probe_samples": len(probe_recs),
        "probe_recordings": len({r["recording"] for r in probe_recs}),
        "mean_pairs": pairs_sum * inv_b,
        "active_frac": act_sum * inv_b,
        "losses": {k: v * inv_b for k, v in loss_sums.items()},
        "matched_tv_C_vs_D": (tv_c_vs_d_sum / tv_cells) if tv_cells > 0 else None,
        "matched_tv_E_vs_D": (tv_e_vs_d_sum / tv_cells) if tv_cells > 0 else None,
        "mismatch": _finalize_mismatch_accum(mm_acc),
        "grads": grad_metrics,
    }


def _regime_of_recording() -> Dict[str, str]:
    out: Dict[str, str] = {}
    with (regime.SPLIT_DIR / "recordings.csv").open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            out[row["recording"]] = row["sonar_regime"]
    return out


# ---------------------------------------------------------------------------
# Controlled training loop (exact Wave 2D recipe + zero-interference probes)
# ---------------------------------------------------------------------------


def train_wave9_arm(
    arm: str,
    seed: int,
    out_dir: Path,
    paths: Dict[str, Path],
    base_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, int]],
    pack: Dict[str, np.ndarray],
    hashes: Dict[str, str],
    total_steps: int = 9050,
    batch_size: int = 8,
    use_flip: bool = True,
    eval_every_epochs: int = 10,
    stop_after: Optional[int] = None,
    save_final_artifacts: bool = True,
) -> Dict[str, Any]:
    assert arm in (*VALID_ARMS, "d-orig-parity"), f"Unknown Wave 9 arm {arm!r}"
    P.set_seed(seed)
    deterministic = P.enable_determinism()
    device = torch.device("cuda")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_steps = stop_after or total_steps

    train_recs = regime.load_split_records("train")
    val_recs = regime.load_split_records("val")
    val_coco = regime.build_gt_coco(val_recs, "sonar")
    gt_map = regime.gt_xyxy_map(val_recs, "sonar")
    probe_recs = select_probe_records(train_recs, count=64)

    arm_cache, cache_meta = build_arm_teacher_cache(arm, seed, base_cache, pack)
    d_cache, _ = build_arm_teacher_cache("d-orig-parity", seed, base_cache, pack)
    c_cache, _ = build_arm_teacher_cache("c-cls-mean", seed, base_cache, pack)
    e_cache, _ = build_arm_teacher_cache("e-cls-shuf", seed, base_cache, pack)

    teacher_sha_start = P.file_sha256(paths["tcam_ckpt"])
    assert teacher_sha_start == hashes["tcam_sha256"]

    model = regime.StreamYOLOX(arch="s", num_classes=3).to(device)
    init_info = model.init_coco(paths["coco_s_ckpt"])

    base_lr, min_lr = 0.00125, 0.0000625
    opt = P.build_sgd_yolox(model, base_lr=base_lr, wd=5e-4)

    img_cache = P.preload_image_bytes(train_recs, ["sonar_path"])
    ds = SonarAugDataset(
        train_recs, modality="sonar", train=True, seed=seed,
        use_deg_aug=False, use_flip=use_flip, img_cache=img_cache,
    )
    steps_per_epoch = math.ceil(len(ds) / batch_size)

    start_epoch, global_step = 0, 0
    val_history: Dict[str, Any] = {}
    kd_history: Dict[str, Any] = {}
    mismatch_history: Dict[str, Any] = {}
    grad_probes: Dict[str, Any] = {}
    pair_sum: Dict[str, float] = {}
    pair_n: Dict[str, int] = {}
    ckpt_last = out_dir / "last_full.pth"
    if save_final_artifacts and ckpt_last.exists():
        st = torch.load(str(ckpt_last), map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"], strict=True)
        opt.load_state_dict(st["optimizer"])
        start_epoch = int(st["epoch"])
        global_step = int(st["global_step"])
        val_history = st.get("val_history", {})
        kd_history = st.get("kd_history", {})
        mismatch_history = st.get("mismatch_history", {})
        grad_probes = st.get("grad_probes", {})
        pair_sum = st.get("pair_sum", {})
        pair_n = st.get("pair_n", {})
        print(f"[{arm}/s{seed}] resumed at epoch {start_epoch}, step {global_step}/{run_steps}", flush=True)

    t0 = time.time()
    ep = start_epoch
    final_preds: List[Dict[str, Any]] = []
    cls_kd_enabled = bool(cache_meta["cls_kd_enabled"])

    while global_step < run_steps:
        ds.epoch = ep
        gen = torch.Generator()
        gen.manual_seed(seed * 1000 + ep)
        dl = DataLoader(
            ds, batch_size=batch_size, shuffle=True, num_workers=0,
            pin_memory=False, collate_fn=P.collate_single, generator=gen,
        )
        model.train()
        ep_loss, ep_det, n_b, lr = 0.0, 0.0, 0, base_lr
        ep_obj, ep_cls, ep_cls_diag, ep_pairs, ep_act = 0.0, 0.0, 0.0, 0.0, 0.0
        mm_acc = {
            "total_matched": 0, "iou_lt_50": 0, "iou_lt_10": 0, "iou_sum": 0.0,
            "simota_pos_hits": 0, "rank0_active": 0, "rank0_iou_lt_50": 0, "rank0_simota_pos": 0,
        }
        ep_t0 = time.time()

        for batch in dl:
            if global_step >= run_steps:
                break
            lr = P.cosine_lr(global_step, total_steps, base_lr, min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            imgs = batch["imgs"].to(device, non_blocking=False)
            gts = [P.make_gt_instance(xy, lb, device)
                   for xy, lb in zip(batch["xyxys"], batch["labels"])]
            stu_outs = model.forward_head(imgs)
            det_losses = model.bbox_head.loss_by_feat(*stu_outs, gts, batch["metas"])
            loss_det = sum(det_losses.values())

            son_valid_hw = [m["img_shape"] for m in batch["metas"]]
            so, sc, sn, sidx = select_confident_ranked_with_idx(
                stu_outs[0], stu_outs[2], son_valid_hw, min_obj=MIN_OBJ
            )
            to, tc, tn = rkd.pack_teacher([m["sample_id"] for m in batch["metas"]], arm_cache, device)

            kd = cmold_responses((so, sc, sn), (to, tc, tn))
            if cls_kd_enabled:
                loss_kd = kd["kd/loss_obj"] + kd["kd/loss_cls"]
                kd_cls_applied = float(kd["kd/loss_cls"].item())
            else:
                # Arm B: ONLY objectness KD enters loss & backward; cls KD has strictly ZERO gradient.
                loss_kd = kd["kd/loss_obj"]
                kd_cls_applied = 0.0
            kd_cls_diag = float(kd["kd/loss_cls"].item())

            loss = loss_det + loss_kd
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {ep + 1} step {global_step}")

            pairs = torch.minimum(sn, tn)
            for sid, c in zip([m["sample_id"] for m in batch["metas"]], pairs.tolist()):
                pair_sum[sid] = pair_sum.get(sid, 0.0) + float(c)
                pair_n[sid] = pair_n.get(sid, 0) + 1

            # Zero-interference @torch.no_grad() mismatch & SimOTA overlap probe
            with preserve_rng_state():
                b_mm = compute_batch_mismatch_stats(
                    model.bbox_head, stu_outs, sidx, pairs, gts, batch["metas"]
                )
            for mk in mm_acc:
                mm_acc[mk] += b_mm[mk]

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=35.0)
            opt.step()

            ep_loss += float(loss.item())
            ep_det += float(loss_det.item())
            ep_obj += float(kd["kd/loss_obj"].item())
            ep_cls += kd_cls_applied
            ep_cls_diag += kd_cls_diag
            ep_pairs += float(pairs.float().mean().item())
            ep_act += float((pairs > 0).float().mean().item())
            n_b += 1
            global_step += 1

        ep += 1
        mm_ep = _finalize_mismatch_accum(mm_acc)
        kd_history[str(global_step)] = {
            "loss_det": ep_det / max(n_b, 1),
            "loss_obj": ep_obj / max(n_b, 1),
            "loss_cls": ep_cls / max(n_b, 1),
            "loss_cls_diag": ep_cls_diag / max(n_b, 1),
            "mean_pairs": ep_pairs / max(n_b, 1),
            "active_frac": ep_act / max(n_b, 1),
        }
        mismatch_history[str(global_step)] = mm_ep

        if ep in PROBE_EPOCHS:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            grad_probes[str(ep)] = run_gradient_probe(
                model=model,
                probe_recs=probe_recs,
                arm_cache=arm_cache,
                d_cache=d_cache,
                c_cache=c_cache,
                e_cache=e_cache,
                arm=arm,
                device=device,
                img_cache=img_cache,
                batch_size=4,
            )

        msg = (
            f"[{arm}/s{seed}] ep {ep:03d}/{math.ceil(run_steps / steps_per_epoch)} | "
            f"step {global_step}/{run_steps} | "
            f"loss={ep_loss / max(n_b, 1):.4f} | det={ep_det / max(n_b, 1):.4f} | "
            f"kd_obj={ep_obj / max(n_b, 1):.4f} | kd_cls={ep_cls / max(n_b, 1):.4f} | "
            f"pairs={ep_pairs / max(n_b, 1):.1f} | act={ep_act / max(n_b, 1):.3f} | "
            f"bg50={mm_ep['bg_mismatch_iou50_frac']:.3f} | simpos={mm_ep['simota_pos_overlap_frac']:.3f} | "
            f"lr={lr:.6f} | {time.time() - ep_t0:.1f}s"
        )
        last = global_step >= run_steps
        if save_final_artifacts and (last or ep % eval_every_epochs == 0):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            with preserve_rng_state():
                m, preds = P.evaluate_single_stream(
                    model, val_recs, val_coco, modality="sonar", level="d0", device=device
                )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            val_history[str(global_step)] = {"d0": m}
            msg += (
                f" | Val1531 mAP={m['mAP'] * 100:.2f}% "
                f"AP50={m['AP50'] * 100:.2f}% AP75={m['AP75'] * 100:.2f}%"
            )
            torch.save(
                {
                    "epoch": ep,
                    "global_step": global_step,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "val_history": val_history,
                    "kd_history": kd_history,
                    "mismatch_history": mismatch_history,
                    "grad_probes": grad_probes,
                    "pair_sum": pair_sum,
                    "pair_n": pair_n,
                },
                str(ckpt_last),
            )
            if last:
                final_preds = preds
        print(msg, flush=True)

    teacher_sha_end = P.file_sha256(paths["tcam_ckpt"])
    if teacher_sha_end != teacher_sha_start:
        raise RuntimeError("teacher checkpoint changed during training")

    if not save_final_artifacts:
        return {
            "arm": arm,
            "seed": seed,
            "updates": global_step,
            "kd_history": kd_history,
            "mismatch_history": mismatch_history,
            "grad_probes": grad_probes,
            "elapsed_seconds": time.time() - t0,
        }

    raw_path = out_dir / f"raw_epoch_{run_steps}steps.pth"
    torch.save({"state_dict": model.state_dict(), "updates": global_step}, str(raw_path))

    if not final_preds:
        _, final_preds = P.evaluate_single_stream(
            model, val_recs, val_coco, modality="sonar", level="d0", device=device
        )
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
        k: {
            "samples": v["n"],
            "mean_pairs": v["sum"] / max(v["n"], 1),
            "active_frac": v["active"] / max(v["n"], 1),
        }
        for k, v in sorted(by_regime.items())
    }

    status: Dict[str, Any] = {
        "wave": "wave9-kd-controls",
        "arm": arm,
        "modality": "sonar",
        "arch": "s",
        "kd_form": arm,
        "kd_description": ARM_DESCRIPTIONS[arm],
        "cls_kd_enabled": cls_kd_enabled,
        "target_construction": cache_meta,
        "augmentation": "SonarAug (p=0.5) + horizontal flip",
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
        "split_dir": str(regime.SPLIT_DIR),
        "init_ckpt": str(paths["coco_s_ckpt"]),
        "init_sha256": hashes["coco_s_sha256"],
        "init_info": init_info,
        "teacher_ckpt": str(paths["tcam_ckpt"]),
        "teacher_sha256": hashes["tcam_sha256"],
        "teacher_sha256_start": teacher_sha_start,
        "teacher_sha256_end": teacher_sha_end,
        "teacher_unchanged": teacher_sha_start == teacher_sha_end,
        "teacher_cache": str(paths["cache_path"]),
        "teacher_cache_sha256": hashes["cache_sha256"],
        "targets_npz": str(paths["targets_path"]),
        "targets_npz_sha256": hashes["targets_npz_sha256"],
        "teacher_in_training_loop": False,
        "min_obj": MIN_OBJ,
        "temperature": TEMPERATURE,
        "raw_ckpt": str(raw_path),
        "raw_sha256": P.file_sha256(raw_path),
        "elapsed_seconds": time.time() - t0,
        "gpu": torch.cuda.get_device_name(0),
        "val_history": val_history,
        "kd_history": kd_history,
        "mismatch_history": mismatch_history,
        "grad_probes": grad_probes,
        "kd_by_regime": kd_by_regime,
        "final_pooled": P.coco_eval(val_coco, final_preds),
        "final_per_class": {
            regime.CLASS_NAMES[c - 1]: P.coco_eval(val_coco, final_preds, cat_ids=[c])
            for c in (1, 2, 3)
        },
        "final_fixed_op": regime.fixed_op_metrics(gt_map, final_preds),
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
                "final_pooled": status["final_pooled"],
                "final_fixed_op": status["final_fixed_op"]["overall"],
                "final_mismatch": mismatch_history.get(str(global_step)),
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    return status


# ---------------------------------------------------------------------------
# Pre-launch selftest + live 1-epoch (181 steps) D seed 0 parity gate
# ---------------------------------------------------------------------------


def cmd_selftest(paths: Dict[str, Path]) -> None:
    os.environ["UXO_DETERMINISTIC"] = "1"
    hashes = verify_asset_hashes(paths)
    train_recs = regime.load_split_records("train")
    val_recs = regime.load_split_records("val")
    tr_sids = {r["sample_id"] for r in train_recs}
    va_sids = {r["sample_id"] for r in val_recs}
    tr_r = {r["recording"] for r in train_recs}
    va_r = {r["recording"] for r in val_recs}
    assert len(tr_sids & va_sids) == 0 and len(tr_r & va_r) == 0

    base_cache, pack = load_base_cache_and_targets(paths, train_recs)
    device = torch.device("cuda")

    # 1. Verify B/C/E cache construction across all 8 seeds (obj & count bitwise identical to D)
    d_cache, _ = build_arm_teacher_cache("d-orig-parity", 0, base_cache, pack)
    b_cache, b_meta = build_arm_teacher_cache("b-obj-only", 0, base_cache, pack)
    c_cache, c_meta = build_arm_teacher_cache("c-cls-mean", 0, base_cache, pack)
    e_metas = []
    for s in range(8):
        ec, em = build_arm_teacher_cache("e-cls-shuf", s, base_cache, pack)
        for sid in tr_sids:
            assert torch.equal(ec[sid][0], d_cache[sid][0]) and ec[sid][2] == d_cache[sid][2]
        e_metas.append(em)
    for sid in tr_sids:
        assert torch.equal(b_cache[sid][0], d_cache[sid][0]) and b_cache[sid][2] == d_cache[sid][2]
        assert torch.equal(c_cache[sid][0], d_cache[sid][0]) and c_cache[sid][2] == d_cache[sid][2]

    # 2. Verify selection equivalence and exact B/C/D/E loss & gradient invariants on active outputs
    P.set_seed(0)
    P.enable_determinism()
    probe_recs = select_probe_records(train_recs, count=64)
    model = regime.StreamYOLOX(arch="s", num_classes=3).to(device)
    model.init_coco(paths["coco_s_ckpt"])
    # Temporarily raise objectness bias so step-0 cells clear MIN_OBJ=0.10 for active gradient check
    with torch.no_grad():
        for conv in model.bbox_head.multi_level_conv_obj:
            conv.bias.fill_(0.0)
    chunk = probe_recs[:8]
    ds = P.SingleModalityDataset(chunk, modality="sonar", train=False, fixed_level="d0",
                                 use_deg_aug=False, use_flip=False)
    batch = next(iter(DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=P.collate_single)))
    imgs = batch["imgs"].to(device)
    gts = [P.make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]
    vhw = [m["img_shape"] for m in batch["metas"]]
    sids = [m["sample_id"] for m in batch["metas"]]

    stu_outs = model.forward_head(imgs)
    so_ref, sc_ref, sn_ref = select_confident_ranked(stu_outs[0], stu_outs[2], vhw, min_obj=MIN_OBJ)
    so, sc, sn, sidx = select_confident_ranked_with_idx(stu_outs[0], stu_outs[2], vhw, min_obj=MIN_OBJ)
    assert torch.equal(so, so_ref) and torch.equal(sc, sc_ref) and torch.equal(sn, sn_ref)

    e0_cache, _ = build_arm_teacher_cache("e-cls-shuf", 0, base_cache, pack)
    to_d, tc_d, tn_d = rkd.pack_teacher(sids, d_cache, device)
    to_b, tc_b, tn_b = rkd.pack_teacher(sids, b_cache, device)
    to_c, tc_c, tn_c = rkd.pack_teacher(sids, c_cache, device)
    to_e, tc_e, tn_e = rkd.pack_teacher(sids, e0_cache, device)

    kd_d = cmold_responses((so, sc, sn), (to_d, tc_d, tn_d))
    kd_b = cmold_responses((so, sc, sn), (to_b, tc_b, tn_b))
    kd_c = cmold_responses((so, sc, sn), (to_c, tc_c, tn_c))
    kd_e = cmold_responses((so, sc, sn), (to_e, tc_e, tn_e))

    # Obj loss bitwise identical across B, C, D, E
    assert torch.equal(kd_b["kd/loss_obj"], kd_d["kd/loss_obj"])
    assert torch.equal(kd_c["kd/loss_obj"], kd_d["kd/loss_obj"])
    assert torch.equal(kd_e["kd/loss_obj"], kd_d["kd/loss_obj"])

    # Verify B has ZERO cls-KD gradient on multi_level_conv_cls
    cls_params = [p for n, p in model.named_parameters() if "multi_level_conv_cls" in n]
    obj_only_cls_grads = torch.autograd.grad(
        kd_b["kd/loss_obj"], cls_params, retain_graph=True, allow_unused=True
    )
    b_cls_kd_grad_norm = math.sqrt(
        sum(float(g.pow(2).sum().item()) for g in obj_only_cls_grads if g is not None)
    )
    d_cls_kd_grads = torch.autograd.grad(
        kd_d["kd/loss_cls"], cls_params, retain_graph=True, allow_unused=True
    )
    d_cls_kd_grad_norm = math.sqrt(
        sum(float(g.pow(2).sum().item()) for g in d_cls_kd_grads if g is not None)
    )
    assert b_cls_kd_grad_norm == 0.0, f"Arm B leaked cls gradient: {b_cls_kd_grad_norm}"
    assert d_cls_kd_grad_norm > 0.0, "Arm D cls-KD gradient was unexpectedly zero"

    # Verify C/E obj gradients match D obj gradients bitwise
    all_params = list(model.parameters())
    g_obj_d = torch.autograd.grad(kd_d["kd/loss_obj"], all_params, retain_graph=True, allow_unused=True)
    g_obj_c = torch.autograd.grad(kd_c["kd/loss_obj"], all_params, retain_graph=True, allow_unused=True)
    g_obj_e = torch.autograd.grad(kd_e["kd/loss_obj"], all_params, retain_graph=False, allow_unused=True)
    max_obj_grad_diff_c = max(
        float((a - b).abs().max().item()) for a, b in zip(g_obj_d, g_obj_c) if a is not None and b is not None
    )
    max_obj_grad_diff_e = max(
        float((a - b).abs().max().item()) for a, b in zip(g_obj_d, g_obj_e) if a is not None and b is not None
    )
    assert max_obj_grad_diff_c == 0.0 and max_obj_grad_diff_e == 0.0
    del model
    torch.cuda.empty_cache()

    # 3. Live 1-epoch (181 steps) D seed 0 parity check WITH zero-interference probes enabled!
    parity_dir = paths["wave9_root"] / "_parity_d_seed0_ep1"
    print("Running live 1-epoch (181 steps) D seed 0 parity gate with probes active...", flush=True)
    parity_res = train_wave9_arm(
        arm="d-orig-parity",
        seed=0,
        out_dir=parity_dir,
        paths=paths,
        base_cache=base_cache,
        pack=pack,
        hashes=hashes,
        total_steps=9050,
        batch_size=8,
        use_flip=True,
        eval_every_epochs=10,
        stop_after=181,
        save_final_artifacts=False,
    )
    ep1_actual = parity_res["kd_history"]["181"]
    parity_diffs = {
        k: abs(float(ep1_actual[k]) - float(HIST_D_SEED0_EP1[k]))
        for k in HIST_D_SEED0_EP1
    }
    max_parity_diff = max(parity_diffs.values())
    parity_passed = max_parity_diff < 1e-6

    report = {
        "date": "2026-12-28",
        "wave": "wave9-kd-controls",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "hashes": hashes,
        "disjoint": {
            "train_pairs": len(train_recs),
            "val_pairs": len(val_recs),
            "train_recordings": len(tr_r),
            "val_recordings": len(va_r),
            "sample_overlap": 0,
            "recording_overlap": 0,
            "probe_samples": len(probe_recs),
            "probe_recordings": len({r["recording"] for r in probe_recs}),
        },
        "cache_verification": {
            "b_meta": b_meta,
            "c_meta": c_meta,
            "e_seeds_verified": len(e_metas),
            "e_permutation_seeds": [m["permutation_seed"] for m in e_metas],
            "obj_and_count_bitwise_identical_all_arms": True,
        },
        "static_gradient_checks": {
            "selection_bitwise_equal": True,
            "obj_loss_bitwise_identical_B_C_D_E": True,
            "b_cls_kd_grad_norm_on_conv_cls": b_cls_kd_grad_norm,
            "d_cls_kd_grad_norm_on_conv_cls": d_cls_kd_grad_norm,
            "max_obj_grad_diff_C_vs_D": max_obj_grad_diff_c,
            "max_obj_grad_diff_E_vs_D": max_obj_grad_diff_e,
        },
        "live_d_seed0_ep1_parity": {
            "historical_wave2d_ep1": HIST_D_SEED0_EP1,
            "wave9_script_ep1": {k: ep1_actual[k] for k in HIST_D_SEED0_EP1},
            "abs_diffs": parity_diffs,
            "max_abs_diff": max_parity_diff,
            "threshold": 1e-6,
            "passed": parity_passed,
            "ep1_mismatch_probe": parity_res["mismatch_history"]["181"],
            "ep1_grad_probe_summary": {
                "mean_pairs": parity_res["grad_probes"]["1"]["mean_pairs"],
                "active_frac": parity_res["grad_probes"]["1"]["active_frac"],
                "conv_cls": parity_res["grad_probes"]["1"]["grads"]["conv_cls"],
                "head": parity_res["grad_probes"]["1"]["grads"]["head"],
            },
            "elapsed_seconds": parity_res["elapsed_seconds"],
        },
        "new_test_read": False,
        "source_test_read": False,
        "test_content_read": False,
        "passed": bool(parity_passed),
    }
    P.write_json(paths["wave9_root"] / "selftest.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if not parity_passed:
        raise SystemExit(f"LIVE D SEED 0 EPOCH-1 PARITY FAILED: max_abs_diff={max_parity_diff:.3e} >= 1e-6")


# ---------------------------------------------------------------------------
# Post-hoc epoch-50 identical mechanistic probe across all A-E (+ C1-zs) weights
# ---------------------------------------------------------------------------


def cmd_probe_only(paths: Dict[str, Path], include_zs: bool = True) -> None:
    os.environ["UXO_DETERMINISTIC"] = "1"
    P.enable_determinism()
    hashes = verify_asset_hashes(paths)
    train_recs = regime.load_split_records("train")
    probe_recs = select_probe_records(train_recs, count=64)
    img_cache = P.preload_image_bytes(probe_recs, ["sonar_path"])
    base_cache, pack = load_base_cache_and_targets(paths, train_recs)
    device = torch.device("cuda")

    d_cache, _ = build_arm_teacher_cache("d-orig-parity", 0, base_cache, pack)
    c_cache, _ = build_arm_teacher_cache("c-cls-mean", 0, base_cache, pack)

    arm_specs = [
        ("A", "a-b0", paths["wave2_root"] / "b0-sonaraug"),
        ("B", "b-obj-only", paths["wave9_root"] / "b-obj-only"),
        ("C", "c-cls-mean", paths["wave9_root"] / "c-cls-mean"),
        ("D", "d-orig-parity", paths["wave2_root"] / "c1-orig-sonaraug"),
        ("E", "e-cls-shuf", paths["wave9_root"] / "e-cls-shuf"),
    ]
    if include_zs:
        arm_specs.append(("C1-zs", "d-orig-parity", paths["wave2_root"] / "c1-zs-sonaraug"))

    results: Dict[str, Any] = {
        "date": "2026-12-28",
        "hashes": hashes,
        "probe_samples": len(probe_recs),
        "probe_recordings": len({r["recording"] for r in probe_recs}),
        "arms": {},
        "test_content_read": False,
    }
    model = regime.StreamYOLOX(arch="s", num_classes=3).to(device)
    for label, mode, root_dir in arm_specs:
        arm_out: Dict[str, Any] = {}
        for seed in range(8):
            ckpt = root_dir / f"seed{seed}/raw_epoch_9050steps.pth"
            if not ckpt.is_file():
                continue
            raw = torch.load(str(ckpt), map_location="cpu", weights_only=True)
            model.load_state_dict(raw["state_dict"], strict=True)
            e_cache_s, _ = build_arm_teacher_cache("e-cls-shuf", seed, base_cache, pack)
            arm_cache = (
                e_cache_s if mode == "e-cls-shuf"
                else c_cache if mode == "c-cls-mean"
                else d_cache
            )
            arm_out[f"seed{seed}"] = {
                "ckpt": str(ckpt),
                "ckpt_sha256": P.file_sha256(ckpt),
                "probe": run_gradient_probe(
                    model=model,
                    probe_recs=probe_recs,
                    arm_cache=arm_cache,
                    d_cache=d_cache,
                    c_cache=c_cache,
                    e_cache=e_cache_s,
                    arm=mode,
                    device=device,
                    img_cache=img_cache,
                    batch_size=4,
                ),
            }
            print(f"[probe-only] {label} seed{seed} done", flush=True)
        results["arms"][label] = arm_out

    out_path = paths["wave9_root"] / "epoch50_ae_grad_probes.json"
    P.write_json(out_path, results)
    print(f"Saved epoch-50 A-E probe summary to {out_path}", flush=True)


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------


def main() -> None:
    register_mmdet()
    parser = ArgumentParser()
    parser.add_argument("--selftest-only", action="store_true", help="Run static gates + live D seed0 ep1 parity check")
    parser.add_argument("--probe-only", action="store_true", help="Run identical epoch-50 gradient/mismatch probe on A-E weights")
    parser.add_argument("--jobs", type=str, default="", help="Comma-separated arm:seed pairs (e.g. b-obj-only:0,b-obj-only:1)")
    args = parser.parse_args()

    os.environ["UXO_DETERMINISTIC"] = "1"
    paths = configure_paths()

    # Override DataLoader safely in rkd/regime/P to enforce num_workers=0, pin_memory=False
    import torch.utils.data
    _orig_dl = torch.utils.data.DataLoader

    def _safe_dl(*dl_args, **dl_kwargs):
        dl_kwargs["num_workers"] = 0
        dl_kwargs["pin_memory"] = False
        return _orig_dl(*dl_args, **dl_kwargs)

    rkd.DataLoader = _safe_dl
    regime.DataLoader = _safe_dl
    P.DataLoader = _safe_dl

    if args.selftest_only:
        cmd_selftest(paths)
        return

    if args.probe_only:
        cmd_probe_only(paths)
        return

    if not args.jobs.strip():
        raise SystemExit("Provide --selftest-only, --probe-only, or --jobs")

    selftest_path = paths["wave9_root"] / "selftest.json"
    assert selftest_path.is_file(), f"Run --selftest-only first: missing {selftest_path}"
    st_rep = P.read_json(selftest_path)
    assert st_rep.get("passed") is True, f"Refusing to train: selftest.json passed={st_rep.get('passed')}"

    hashes = verify_asset_hashes(paths)
    train_recs = regime.load_split_records("train")
    base_cache, pack = load_base_cache_and_targets(paths, train_recs)

    for job in args.jobs.split(","):
        job = job.strip()
        if not job:
            continue
        arm, seed_s = job.split(":")
        seed = int(seed_s)
        assert arm in VALID_ARMS, f"Invalid Wave 9 training arm {arm!r}"
        out_dir = paths["wave9_root"] / arm / f"seed{seed}"
        status_file = out_dir / "status.json"
        if status_file.is_file():
            prev = P.read_json(status_file)
            if prev.get("updates") == 9050 and (out_dir / "raw_epoch_9050steps.pth").is_file():
                print(f"PHASE completed {arm}-seed{seed}", flush=True)
                continue
        print(f"PHASE training {arm}-seed{seed}", flush=True)
        train_wave9_arm(
            arm=arm,
            seed=seed,
            out_dir=out_dir,
            paths=paths,
            base_cache=base_cache,
            pack=pack,
            hashes=hashes,
            total_steps=9050,
            batch_size=8,
            use_flip=True,
            eval_every_epochs=10,
            stop_after=None,
            save_final_artifacts=True,
        )
        print(f"PHASE completed {arm}-seed{seed}", flush=True)


if __name__ == "__main__":
    main()
