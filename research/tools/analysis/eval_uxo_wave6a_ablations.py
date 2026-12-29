"""Wave 6A (Pre-registered Step A): 8-Seed Statistical Hardening & Reviewer Ablations.

Strictly adheres to experiment/plans/2026_12_18/step3_wave6a_8seed_and_ablations.md & AGENTS.md:
  - Original research repo (/mnt/d/agent_workspace/水下/声呐目标检测) is strictly read-only.
  - Evaluates ONLY on Val1531 (19 recordings) with locked Wave 6 hyperparameters
    (lr=1e-3, anchor_lambda=0.1, gate_thr=0.35, fg_obj_thr=0.25, tau_z=2.0).
  - NEVER reads Test1449 (test_content_read == False, new_test_read == False).
  - Enforces all 4 Wave 6 runtime assertions (zero GT input, exact 0.0 frozen delta
    including Delta Box == 0 and Delta Obj == 0, Conv2d/BN forward equivalence == 0.0,
    and full update/skip/sub-segment logging).
  - Preserves runs/uxo-sonar-regime-fusion-lite/wave6-online-tta/ untouched and stores
    all new artifacts under runs/uxo-sonar-regime-fusion-lite/wave6a-ablations/.

Subcommands (--task):
  preflight     Verify all 16 weights + BN/head equivalence == 0.0 + smoke tests
  expand8       A1: Reuse seed 0-2, run seed 3-7, merge 8-seed summary (df=7 95% CI)
  unimodal-tta  A2: Tent-ClsHead, Tent-ClsBN, Self-PL-TTA (seed 0-7, Ep + Con d0->dinf)
  interleaved   A3: clear_veil_clear & snow_clear_veil interleaved streams (seed 0-7)
  budget-sweep  A4: Clear frame budget K in {1, 3, 5, 10, 15, all} (last_k 0-7, first_k 0-2)
  all           Run preflight -> expand8 -> unimodal-tta -> interleaved -> budget-sweep
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("UXO_DETERMINISTIC", "1")

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from pycocotools.coco import COCO

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
sys.path.insert(0, str(ROOT / "tools/analysis"))
sys.path.insert(0, str(ROOT / "tools/baselines"))

import da_cmold_phase27 as lite  # noqa: E402
import eval_uxo_wave6_online_tta as w6  # noqa: E402
from da_cmold_phase2 import standardize_logits  # noqa: E402
from run_da_cmold_phase1 import (  # noqa: E402
    enable_determinism,
    preds_to_coco,
    preload_image_bytes,
    read_json,
    set_seed,
    write_json,
)

BASE_TYPES = ("sonaraug", "b0")
ALL_SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)
REUSE_SEEDS = (0, 1, 2)
NEW_SEEDS = (3, 4, 5, 6, 7)
BUDGET_KS = (1, 3, 5, 10, 15, "all")

LOCKED_LR = 1e-3
LOCKED_ANCHOR_LAMBDA = 0.1
LOCKED_GATE_THR = 0.35
LOCKED_FG_OBJ_THR = 0.25
LOCKED_TAU_Z = 2.0
LOCKED_SELF_PL_THR = 0.5

WAVE6_DIR = w6.FUSION_ROOT / "wave6-online-tta"
DEFAULT_OUT_DIR = w6.FUSION_ROOT / "wave6a-ablations"


def t_crit_95(n: int) -> float:
    return float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0


def agg_seed_stats_ci(values: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64) * 100.0
    n = len(arr)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    half_ci = (t_crit_95(n) * sd / math.sqrt(n)) if n > 1 else 0.0
    return {
        "mean_pct": round(mean, 4),
        "sd_pct": round(sd, 4),
        "ci95_low_pct": round(mean - half_ci, 4),
        "ci95_high_pct": round(mean + half_ci, 4),
        "n": int(n),
        "per_seed_pct": [round(float(x), 4) for x in arr],
    }


def agg_paired_delta_ci(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, Any]:
    diffs = (np.asarray(xs, dtype=np.float64) - np.asarray(ys, dtype=np.float64)) * 100.0
    n = len(diffs)
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1)) if n > 1 else 0.0
    half_ci = (t_crit_95(n) * sd / math.sqrt(n)) if n > 1 else 0.0
    return {
        "mean_pp": round(mean, 4),
        "sd_pp": round(sd, 4),
        "ci95_low_pp": round(mean - half_ci, 4),
        "ci95_high_pp": round(mean + half_ci, 4),
        "pos_count": int(np.sum(diffs > 0.0)),
        "n": int(n),
        "per_seed_pp": [round(float(x), 4) for x in diffs],
    }


def summarize_subgroups_with_ref(
    target_per_seed: Sequence[Dict[str, Dict[str, float]]],
    ref_per_seed: Sequence[Dict[str, Dict[str, float]]],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for sg in w6.SUBGROUP_NAMES:
        t_ap = [m[sg]["AP50"] for m in target_per_seed]
        t_mp = [m[sg]["mAP"] for m in target_per_seed]
        r_ap = [m[sg]["AP50"] for m in ref_per_seed]
        r_mp = [m[sg]["mAP"] for m in ref_per_seed]
        out[sg] = {
            "AP50": agg_seed_stats_ci(t_ap),
            "mAP": agg_seed_stats_ci(t_mp),
            "delta_vs_frozen_AP50": agg_paired_delta_ci(t_ap, r_ap),
            "delta_vs_frozen_mAP": agg_paired_delta_ci(t_mp, r_mp),
        }
    return out


def summarize_pair_diff(
    a_per_seed: Sequence[Dict[str, Dict[str, float]]],
    b_per_seed: Sequence[Dict[str, Dict[str, float]]],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for sg in w6.SUBGROUP_NAMES:
        a_ap = [m[sg]["AP50"] for m in a_per_seed]
        b_ap = [m[sg]["AP50"] for m in b_per_seed]
        a_mp = [m[sg]["mAP"] for m in a_per_seed]
        b_mp = [m[sg]["mAP"] for m in b_per_seed]
        out[sg] = {
            "delta_AP50_pp": agg_paired_delta_ci(a_ap, b_ap),
            "delta_mAP_pp": agg_paired_delta_ci(a_mp, b_mp),
        }
    return out


def build_shared_context(device: torch.device, levels: Sequence[str] = ("d0", "ood_marine_snow", "ood_d5_veil")) -> Dict[str, Any]:
    splits = w6.load_val1531_splits()
    val_recs = splits["val_recs"]
    adapt_recs = splits["adapt_recs"]
    eval_recs = splits["eval_recs"]

    t0 = time.time()
    img_cache = preload_image_bytes(val_recs, ["sonar_path", "camera_path"])
    son_inputs = w6.build_sonar_inputs(val_recs, img_cache, for_adapt=True)
    cam_adapt_by_lv = {
        lv: w6.build_camera_inputs(adapt_recs, lv, img_cache, for_adapt=True) for lv in levels
    }
    cam_eval_dinf = w6.build_camera_inputs(eval_recs, "dinf", img_cache, for_adapt=False)
    cam_eval_d0 = w6.build_camera_inputs(eval_recs, "d0", img_cache, for_adapt=False)
    del img_cache
    print(f"[Wave6A] Built sanitized Val1531 inputs for {tuple(levels)} in {time.time() - t0:.1f}s", flush=True)
    return {
        "splits": splits,
        "son_inputs": son_inputs,
        "cam_adapt_by_lv": cam_adapt_by_lv,
        "cam_eval_dinf": cam_eval_dinf,
        "cam_eval_d0": cam_eval_d0,
        "device": device,
    }


def compute_frozen_preds_by_rec(
    student: lite.DACMOLDLiteModel,
    init_cls_sd: Dict[str, Any],
    eval_by_rec: Dict[str, Any],
    rec_names: Sequence[str],
    device: torch.device,
) -> Dict[str, List[Dict[str, Any]]]:
    student.sonar.bbox_head.multi_level_conv_cls.load_state_dict(init_cls_sd)
    return {rec: w6.eval_recording_cached(student, eval_by_rec[rec], device) for rec in rec_names}


def run_convcls_stream_optimized(
    student: lite.DACMOLDLiteModel,
    init_cls_sd: Dict[str, Any],
    verifier: w6.SnapshotVerifier,
    rec_splits: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]],
    rec_order: Sequence[str],
    son_inputs: Dict[str, Dict[str, Any]],
    cam_inputs: Dict[str, Dict[str, Any]],
    adapt_son_cache: Dict[str, Dict[str, Any]],
    tea_cache: Dict[str, Dict[str, Any]],
    eval_by_rec: Dict[str, Any],
    frozen_preds_by_rec: Dict[str, List[Dict[str, Any]]],
    frozen_metrics: Dict[str, Dict[str, float]],
    subset_iids: Dict[str, frozenset[int]],
    subset_cocos: Dict[str, COCO],
    device: torch.device,
    *,
    reset_per_recording: bool,
    ungated: bool,
    gate_thr: float = LOCKED_GATE_THR,
    anchor_lambda: float = LOCKED_ANCHOR_LAMBDA,
    lr: float = LOCKED_LR,
    tau_z: float = LOCKED_TAU_Z,
) -> Dict[str, Any]:
    """Bit-identical to w6._run_online_tta_stream, avoiding redundant COCOeval when weights have zero updates."""
    if not reset_per_recording:
        student.sonar.bbox_head.multi_level_conv_cls.load_state_dict(init_cls_sd)
        opt = torch.optim.Adam(student.sonar.bbox_head.multi_level_conv_cls.parameters(), lr=lr)

    preds_all: List[Dict[str, Any]] = []
    per_rec_stats: Dict[str, Dict[str, Any]] = {}
    max_frozen_delta = 0.0
    ever_updated = False

    for rec in rec_order:
        if reset_per_recording:
            student.sonar.bbox_head.multi_level_conv_cls.load_state_dict(init_cls_sd)
            opt = torch.optim.Adam(student.sonar.bbox_head.multi_level_conv_cls.parameters(), lr=lr)
            ever_updated = False

        d_pre = verifier.verify_all_zero()
        max_frozen_delta = max(max_frozen_delta, max(d_pre.values()))

        ad_rs, _ = rec_splits[rec]
        rec_stat = w6.adapt_recording_frames(
            student,
            opt,
            verifier,
            ad_rs,
            son_inputs,
            cam_inputs,
            adapt_son_cache,
            tea_cache,
            ungated=ungated,
            gate_thr=gate_thr,
            anchor_lambda=anchor_lambda,
            tau_z=tau_z,
        )
        d_post = verifier.verify_all_zero()
        max_frozen_delta = max(max_frozen_delta, max(d_post.values()))
        per_rec_stats[rec] = rec_stat

        if rec_stat["n_updated"] > 0:
            ever_updated = True
        if (not ever_updated) and rec_stat["l2_drift"] == 0.0:
            preds_all.extend(frozen_preds_by_rec[rec])
        else:
            preds_all.extend(w6.eval_recording_cached(student, eval_by_rec[rec], device))

    adapt_stats = w6.aggregate_global_adapt_stats(per_rec_stats, verifier)
    if adapt_stats["n_updated"] == 0 and adapt_stats["final_cls_drift"]["l2_drift"] == 0.0:
        metrics = copy.deepcopy(frozen_metrics)
    else:
        metrics = w6.eval_subgroups(preds_all, subset_iids, subset_cocos)

    return {
        "metrics": metrics,
        "adapt_stats": adapt_stats,
        "per_recording_adapt": per_rec_stats,
        "max_frozen_delta": max_frozen_delta,
    }


# ---------------------------------------------------------------------------
# Generalized step-loss runners for A2 (Tent-ClsHead, Tent-ClsBN, Self-PL-TTA)
# ---------------------------------------------------------------------------

class ClsBNSnapshotVerifier:
    """Assertion #2 for Tent-ClsBN: verifies exact 0.0 drift on conv_cls, cls_convs.conv, and all other modules."""

    def __init__(self, student: lite.DACMOLDLiteModel, teacher: lite.DACMOLDLiteModel):
        self.student = student
        self.teacher = teacher
        self.frozen_param_groups: Dict[str, List[Tuple[str, torch.Tensor]]] = {
            "sonar_backbone": [(n, p.detach().clone()) for n, p in student.sonar.backbone.named_parameters()],
            "sonar_neck": [(n, p.detach().clone()) for n, p in student.sonar.neck.named_parameters()],
            "sonar_cls_convs_conv": [
                (n, p.detach().clone())
                for n, p in student.sonar.bbox_head.multi_level_cls_convs.named_parameters()
                if ".bn." not in n
            ],
            "sonar_conv_cls": [(n, p.detach().clone()) for n, p in student.sonar.bbox_head.multi_level_conv_cls.named_parameters()],
            "sonar_reg_convs": [(n, p.detach().clone()) for n, p in student.sonar.bbox_head.multi_level_reg_convs.named_parameters()],
            "sonar_conv_reg": [(n, p.detach().clone()) for n, p in student.sonar.bbox_head.multi_level_conv_reg.named_parameters()],
            "sonar_conv_obj": [(n, p.detach().clone()) for n, p in student.sonar.bbox_head.multi_level_conv_obj.named_parameters()],
            "camera_branch": [(n, p.detach().clone()) for n, p in student.camera.named_parameters()],
            "dqe_v2": [(n, p.detach().clone()) for n, p in student.dqe.named_parameters()],
            "cls_gate": [(n, p.detach().clone()) for n, p in student.cls_gate.named_parameters()],
            "teacher_snapshot": [(n, p.detach().clone()) for n, p in teacher.named_parameters()],
        }
        self.live_param_iters: Dict[str, Callable[[], Sequence[Tuple[str, torch.Tensor]]]] = {
            "sonar_backbone": lambda: list(student.sonar.backbone.named_parameters()),
            "sonar_neck": lambda: list(student.sonar.neck.named_parameters()),
            "sonar_cls_convs_conv": lambda: [
                (n, p)
                for n, p in student.sonar.bbox_head.multi_level_cls_convs.named_parameters()
                if ".bn." not in n
            ],
            "sonar_conv_cls": lambda: list(student.sonar.bbox_head.multi_level_conv_cls.named_parameters()),
            "sonar_reg_convs": lambda: list(student.sonar.bbox_head.multi_level_reg_convs.named_parameters()),
            "sonar_conv_reg": lambda: list(student.sonar.bbox_head.multi_level_conv_reg.named_parameters()),
            "sonar_conv_obj": lambda: list(student.sonar.bbox_head.multi_level_conv_obj.named_parameters()),
            "camera_branch": lambda: list(student.camera.named_parameters()),
            "dqe_v2": lambda: list(student.dqe.named_parameters()),
            "cls_gate": lambda: list(student.cls_gate.named_parameters()),
            "teacher_snapshot": lambda: list(teacher.named_parameters()),
        }
        self.bn_modules: List[nn.BatchNorm2d] = [
            m for m in student.sonar.bbox_head.multi_level_cls_convs.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        self.bn_params: List[nn.Parameter] = [p for m in self.bn_modules for p in (m.weight, m.bias)]
        assert sum(p.numel() for p in self.bn_params) == 1536, "Expected 6 BN layers * 256 = 1536 params"
        self.theta_bn_0 = [p.detach().clone() for p in self.bn_params]

    def verify_all_zero(self) -> Dict[str, float]:
        diffs: Dict[str, float] = {}
        for gname, ref_list in self.frozen_param_groups.items():
            cur_list = self.live_param_iters[gname]()
            assert len(cur_list) == len(ref_list)
            max_d = 0.0
            for (n_c, p_c), (n_r, p_r) in zip(cur_list, ref_list):
                assert n_c == n_r
                assert not p_c.requires_grad, f"Frozen param unexpectedly trainable in Tent-ClsBN: {gname}.{n_c}"
                d = float((p_c.detach() - p_r).abs().max().item())
                if d > max_d:
                    max_d = d
            assert max_d == 0.0, f"Frozen weight drift in Tent-ClsBN {gname}: {max_d}"
            diffs[gname] = max_d
        return diffs

    def bn_drift_stats(self) -> Dict[str, float]:
        sq_sum = 0.0
        max_d = 0.0
        for p, p0 in zip(self.bn_params, self.theta_bn_0):
            diff = (p.detach() - p0).abs()
            sq_sum += float(diff.square().sum().item())
            max_d = max(max_d, float(diff.max().item()))
        return {"l2_drift": math.sqrt(sq_sum), "max_abs_drift": max_d}


def configure_clshead_mode(student: lite.DACMOLDLiteModel) -> None:
    student.eval()
    for p in student.parameters():
        p.requires_grad = False
    for p in student.sonar.bbox_head.multi_level_conv_cls.parameters():
        p.requires_grad = True


def configure_clsbn_mode(student: lite.DACMOLDLiteModel) -> List[nn.Parameter]:
    student.eval()
    for p in student.parameters():
        p.requires_grad = False
    bn_params: List[nn.Parameter] = []
    for m in student.sonar.bbox_head.multi_level_cls_convs.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.weight.requires_grad = True
            m.bias.requires_grad = True
            bn_params.extend([m.weight, m.bias])
    return bn_params


@torch.no_grad()
def verify_clsbn_equivalence(
    student: lite.DACMOLDLiteModel,
    rec_name: str,
    ev_recs: Sequence[Dict[str, Any]],
    son_inputs: Dict[str, Dict[str, Any]],
    eval_rec_cache: Dict[str, Any],
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, float]:
    """Verify exact 0.0 equivalence between full student.sonar and frozen-neck+live-cls_convs eval."""
    student.eval()
    n_chk = min(batch_size, len(ev_recs))
    sids = [r["sample_id"] for r in ev_recs[:n_chk]]
    son_imgs = torch.stack([son_inputs[s]["son_u8"] for s in sids]).to(device).float()
    metas = [son_inputs[s]["son_meta"] for s in sids]

    full_cls, full_box, full_obj = student.sonar.forward_head(son_imgs)
    son_feats = student.sonar.extract_feat(son_imgs)
    cf = [cc(f) for cc, f in zip(student.sonar.bbox_head.multi_level_cls_convs, son_feats)]
    cached_cls = [conv(f) for conv, f in zip(student.sonar.bbox_head.multi_level_conv_cls, cf)]
    cached_box = [eval_rec_cache["bbox"][l][:n_chk].to(device) for l in range(3)]
    cached_obj = [eval_rec_cache["obj"][l][:n_chk].to(device) for l in range(3)]

    cls_diff = max((a - b).abs().max().item() for a, b in zip(full_cls, cached_cls))
    box_diff = max((a - b).abs().max().item() for a, b in zip(full_box, cached_box))
    obj_diff = max((a - b).abs().max().item() for a, b in zip(full_obj, cached_obj))
    assert cls_diff == 0.0 and box_diff == 0.0 and obj_diff == 0.0, (
        f"Tent-ClsBN equivalence failed on {rec_name}: cls={cls_diff}, box={box_diff}, obj={obj_diff}"
    )

    p_full = preds_to_coco(student.sonar.predict(son_imgs, metas, rescale=True), [m["image_id"] for m in metas])
    p_cached = preds_to_coco(
        student.sonar.bbox_head.predict_by_feat(cached_cls, cached_box, cached_obj, batch_img_metas=metas, rescale=True),
        [m["image_id"] for m in metas],
    )
    assert len(p_full) == len(p_cached)
    pred_diff = 0.0
    for a, b in zip(p_full, p_cached):
        assert a["image_id"] == b["image_id"] and a["category_id"] == b["category_id"]
        pred_diff = max(pred_diff, abs(a["score"] - b["score"]), max(abs(x - y) for x, y in zip(a["bbox"], b["bbox"])))
    assert pred_diff == 0.0, f"Tent-ClsBN COCO equivalence failed: pred_diff={pred_diff}"
    return {"cls_diff": cls_diff, "box_diff": box_diff, "obj_diff": obj_diff, "pred_diff": pred_diff}


@torch.no_grad()
def eval_clsbn_recording(
    student: lite.DACMOLDLiteModel,
    rec_recs: Sequence[Dict[str, Any]],
    son_inputs: Dict[str, Dict[str, Any]],
    rec_eval_cache: Dict[str, Any],
    device: torch.device,
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    """Evaluate Tent-ClsBN with frozen backbone/neck/reg/obj/conv_cls and live cls_convs (in eval mode)."""
    student.eval()
    metas = rec_eval_cache["metas"]
    n = len(metas)
    assert n == len(rec_recs)
    preds: List[Dict[str, Any]] = []
    for st in range(0, n, batch_size):
        ed = min(st + batch_size, n)
        sids = [r["sample_id"] for r in rec_recs[st:ed]]
        son_imgs = torch.stack([son_inputs[s]["son_u8"] for s in sids]).to(device).float()
        son_feats = student.sonar.extract_feat(son_imgs)
        cf = [cc(f) for cc, f in zip(student.sonar.bbox_head.multi_level_cls_convs, son_feats)]
        c_s = [conv(f) for conv, f in zip(student.sonar.bbox_head.multi_level_conv_cls, cf)]
        bx = [x[st:ed].to(device) for x in rec_eval_cache["bbox"]]
        ob = [x[st:ed].to(device) for x in rec_eval_cache["obj"]]
        outs = student.sonar.bbox_head.predict_by_feat(c_s, bx, ob, batch_img_metas=metas[st:ed], rescale=True)
        preds.extend(preds_to_coco(outs, [m["image_id"] for m in metas[st:ed]]))
    return preds


def adapt_unimodal_clshead_recording(
    student: lite.DACMOLDLiteModel,
    opt: torch.optim.Optimizer,
    verifier: w6.SnapshotVerifier,
    ad_rs: Sequence[Dict[str, Any]],
    son_inputs: Dict[str, Dict[str, Any]],
    adapt_son_cache: Dict[str, Dict[str, Any]],
    *,
    mode: str,
    anchor_lambda: float = LOCKED_ANCHOR_LAMBDA,
    self_pl_thr: float = LOCKED_SELF_PL_THR,
) -> Dict[str, Any]:
    """Run unimodal Tent-ClsHead or Self-PL-TTA over one recording's 40% adaptation segment (zero camera, zero GT)."""
    conv_cls = student.sonar.bbox_head.multi_level_conv_cls
    theta_0 = verifier.theta_cls_0
    n_adapt = len(ad_rs)
    n_updated = 0
    n_skipped_no_fg = 0
    n_skipped_no_conf = 0
    loss_main_vals: List[float] = []
    loss_anc_vals: List[float] = []
    fg_counts: List[int] = []

    for r in ad_rs:
        sid = r["sample_id"]
        w6.assert_no_gt_in_adapt_payload(son_inputs[sid], w6.ALLOWED_SON_KEYS)
        son_item = adapt_son_cache[sid]

        cs_list, c0_list, w_list = [], [], []
        for l_idx in range(3):
            fg_mask = son_item["fg_masks"][l_idx]
            if fg_mask is None:
                continue
            conv = conv_cls[l_idx]
            cs_map = conv(son_item["cls_feats"][l_idx])
            cs_list.append(cs_map[0, :, fg_mask].transpose(0, 1))
            c0_list.append(son_item["raw_cls"][l_idx][0, :, fg_mask].transpose(0, 1))
            w_list.append(son_item["fg_weights"][l_idx])

        if not cs_list:
            n_skipped_no_fg += 1
            continue

        cs_cat = torch.cat(cs_list, dim=0)
        c0_cat = torch.cat(c0_list, dim=0)
        w_cat = torch.cat(w_list, dim=0)

        if mode == "Tent-ClsHead":
            log_p = F.log_softmax(cs_cat, dim=-1)
            p_s = log_p.exp()
            ent = -(p_s * log_p).sum(dim=-1)
            loss_main = (w_cat * ent).sum() / w_cat.sum().clamp_min(1e-6)
        elif mode == "Self-PL-TTA":
            conf_mask = torch.sigmoid(c0_cat).max(dim=-1).values >= self_pl_thr
            if not bool(conf_mask.any()):
                n_skipped_no_conf += 1
                continue
            y_pl = c0_cat[conf_mask].argmax(dim=-1)
            w_pl = w_cat[conf_mask]
            ce = F.cross_entropy(cs_cat[conf_mask], y_pl, reduction="none")
            loss_main = (w_pl * ce).sum() / w_pl.sum().clamp_min(1e-6)
        else:
            raise ValueError(f"Unknown unimodal mode {mode!r}")

        loss_anc = (
            sum((p - p0).square().sum() for p, p0 in zip(conv_cls.parameters(), theta_0))
            if anchor_lambda > 0.0
            else loss_main.new_zeros(())
        )
        loss = loss_main + anchor_lambda * loss_anc
        assert torch.isfinite(loss), f"Non-finite unimodal loss on {sid}: {loss}"

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        n_updated += 1
        fg_counts.append(int(w_cat.shape[0]))
        loss_main_vals.append(float(loss_main.item()))
        loss_anc_vals.append(float(loss_anc.item()))

    drift = verifier.cls_drift_stats()
    return {
        "n_adapt": n_adapt,
        "n_updated": n_updated,
        "n_skipped": n_adapt - n_updated,
        "n_skipped_no_fg": n_skipped_no_fg,
        "n_skipped_no_conf": n_skipped_no_conf,
        "mean_fg_cells": float(np.mean(fg_counts)) if fg_counts else 0.0,
        "mean_loss_main": float(np.mean(loss_main_vals)) if loss_main_vals else 0.0,
        "mean_loss_anchor": float(np.mean(loss_anc_vals)) if loss_anc_vals else 0.0,
        **drift,
    }


def adapt_tent_clsbn_recording(
    student: lite.DACMOLDLiteModel,
    opt: torch.optim.Optimizer,
    verifier: ClsBNSnapshotVerifier,
    ad_rs: Sequence[Dict[str, Any]],
    son_inputs: Dict[str, Dict[str, Any]],
    adapt_son_cache: Dict[str, Dict[str, Any]],
    *,
    device: torch.device,
    anchor_lambda: float = LOCKED_ANCHOR_LAMBDA,
) -> Dict[str, Any]:
    """Run Tent-ClsBN over one recording's 40% adaptation segment (only cls_convs BN affine + running stats)."""
    cls_convs = student.sonar.bbox_head.multi_level_cls_convs
    conv_cls = student.sonar.bbox_head.multi_level_conv_cls
    bn_params = verifier.bn_params
    theta_0 = verifier.theta_bn_0

    n_adapt = len(ad_rs)
    n_updated = 0
    n_skipped_no_fg = 0
    loss_main_vals: List[float] = []
    loss_anc_vals: List[float] = []
    fg_counts: List[int] = []

    for r in ad_rs:
        sid = r["sample_id"]
        w6.assert_no_gt_in_adapt_payload(son_inputs[sid], w6.ALLOWED_SON_KEYS)
        son_item = adapt_son_cache[sid]
        if son_item["n_fg_cells"] <= 0:
            n_skipped_no_fg += 1
            continue

        son_img = son_inputs[sid]["son_u8"].unsqueeze(0).to(device).float()
        with torch.no_grad():
            son_feats = student.sonar.extract_feat(son_img)

        # Put ONLY cls_convs BN layers in train mode for standard Tent stat+affine adaptation
        student.eval()
        for m in verifier.bn_modules:
            m.train()

        cs_list, w_list = [], []
        for l_idx in range(3):
            fg_mask = son_item["fg_masks"][l_idx]
            if fg_mask is None:
                continue
            cf_l = cls_convs[l_idx](son_feats[l_idx])
            cs_map = conv_cls[l_idx](cf_l)
            cs_list.append(cs_map[0, :, fg_mask].transpose(0, 1))
            w_list.append(son_item["fg_weights"][l_idx])

        cs_cat = torch.cat(cs_list, dim=0)
        w_cat = torch.cat(w_list, dim=0)
        log_p = F.log_softmax(cs_cat, dim=-1)
        p_s = log_p.exp()
        ent = -(p_s * log_p).sum(dim=-1)
        loss_main = (w_cat * ent).sum() / w_cat.sum().clamp_min(1e-6)
        loss_anc = (
            sum((p - p0).square().sum() for p, p0 in zip(bn_params, theta_0))
            if anchor_lambda > 0.0
            else loss_main.new_zeros(())
        )
        loss = loss_main + anchor_lambda * loss_anc
        assert torch.isfinite(loss), f"Non-finite Tent-ClsBN loss on {sid}: {loss}"

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        n_updated += 1
        fg_counts.append(int(w_cat.shape[0]))
        loss_main_vals.append(float(loss_main.item()))
        loss_anc_vals.append(float(loss_anc.item()))

    student.eval()
    drift = verifier.bn_drift_stats()
    return {
        "n_adapt": n_adapt,
        "n_updated": n_updated,
        "n_skipped": n_adapt - n_updated,
        "n_skipped_no_fg": n_skipped_no_fg,
        "n_skipped_no_conf": 0,
        "mean_fg_cells": float(np.mean(fg_counts)) if fg_counts else 0.0,
        "mean_loss_main": float(np.mean(loss_main_vals)) if loss_main_vals else 0.0,
        "mean_loss_anchor": float(np.mean(loss_anc_vals)) if loss_anc_vals else 0.0,
        **drift,
    }


def run_unimodal_stream(
    student: lite.DACMOLDLiteModel,
    init_cls_sd: Dict[str, Any],
    init_cls_convs_sd: Dict[str, Any],
    clshead_verifier: w6.SnapshotVerifier,
    clsbn_verifier: ClsBNSnapshotVerifier,
    rec_splits: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]],
    rec_order: Sequence[str],
    son_inputs: Dict[str, Dict[str, Any]],
    adapt_son_cache: Dict[str, Dict[str, Any]],
    eval_by_rec: Dict[str, Any],
    subset_iids: Dict[str, frozenset[int]],
    subset_cocos: Dict[str, COCO],
    device: torch.device,
    *,
    mode: str,
    reset_per_recording: bool,
) -> Dict[str, Any]:
    """Run Episodic or Continual stream for Tent-ClsHead, Tent-ClsBN, or Self-PL-TTA."""
    preds_all: List[Dict[str, Any]] = []
    per_rec_stats: Dict[str, Dict[str, Any]] = {}
    max_frozen_delta = 0.0

    def reset_arm() -> torch.optim.Optimizer:
        student.sonar.bbox_head.multi_level_conv_cls.load_state_dict(init_cls_sd)
        student.sonar.bbox_head.multi_level_cls_convs.load_state_dict(init_cls_convs_sd)
        if mode in ("Tent-ClsHead", "Self-PL-TTA"):
            configure_clshead_mode(student)
            return torch.optim.Adam(student.sonar.bbox_head.multi_level_conv_cls.parameters(), lr=LOCKED_LR)
        elif mode == "Tent-ClsBN":
            bn_params = configure_clsbn_mode(student)
            return torch.optim.Adam(bn_params, lr=LOCKED_LR)
        raise ValueError(mode)

    if not reset_per_recording:
        opt = reset_arm()

    active_verifier = clsbn_verifier if mode == "Tent-ClsBN" else clshead_verifier

    for rec in rec_order:
        if reset_per_recording:
            opt = reset_arm()

        d_pre = active_verifier.verify_all_zero()
        max_frozen_delta = max(max_frozen_delta, max(d_pre.values()))
        ad_rs, ev_rs = rec_splits[rec]

        if mode in ("Tent-ClsHead", "Self-PL-TTA"):
            rec_stat = adapt_unimodal_clshead_recording(
                student, opt, clshead_verifier, ad_rs, son_inputs, adapt_son_cache,
                mode=mode, anchor_lambda=LOCKED_ANCHOR_LAMBDA, self_pl_thr=LOCKED_SELF_PL_THR,
            )
            preds_all.extend(w6.eval_recording_cached(student, eval_by_rec[rec], device))
        else:
            rec_stat = adapt_tent_clsbn_recording(
                student, opt, clsbn_verifier, ad_rs, son_inputs, adapt_son_cache,
                device=device, anchor_lambda=LOCKED_ANCHOR_LAMBDA,
            )
            preds_all.extend(eval_clsbn_recording(student, ev_rs, son_inputs, eval_by_rec[rec], device))

        d_post = active_verifier.verify_all_zero()
        max_frozen_delta = max(max_frozen_delta, max(d_post.values()))
        per_rec_stats[rec] = rec_stat

    # Restore initial state cleanly before leaving
    reset_arm()
    configure_clshead_mode(student)

    n_adapt = sum(v["n_adapt"] for v in per_rec_stats.values())
    n_upd = sum(v["n_updated"] for v in per_rec_stats.values())
    last_stat = per_rec_stats[rec_order[-1]]
    return {
        "metrics": w6.eval_subgroups(preds_all, subset_iids, subset_cocos),
        "adapt_stats": {
            "n_adapt_frames": n_adapt,
            "n_updated": n_upd,
            "n_skipped": n_adapt - n_upd,
            "n_skipped_no_fg": sum(v["n_skipped_no_fg"] for v in per_rec_stats.values()),
            "n_skipped_no_conf": sum(v["n_skipped_no_conf"] for v in per_rec_stats.values()),
            "update_frac": n_upd / max(n_adapt, 1),
            "final_l2_drift": last_stat["l2_drift"],
            "final_max_abs_drift": last_stat["max_abs_drift"],
        },
        "max_frozen_delta": max_frozen_delta,
    }


# ---------------------------------------------------------------------------
# Interleaved Stream Builder & Runner for A3
# ---------------------------------------------------------------------------

INTERLEAVED_SPECS = {
    "clear_veil_clear": ("d0", "ood_d5_veil", "d0"),
    "snow_clear_veil": ("ood_marine_snow", "d0", "ood_d5_veil"),
}


def build_interleaved_plan(
    rec_splits: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]],
    stream_name: str,
) -> Dict[str, List[Tuple[str, str, Dict[str, Any]]]]:
    """Partition each recording's 40% adapt frames into 25% / 50% / 25% chronological sub-segments."""
    lv_q0, lv_mid, lv_q3 = INTERLEAVED_SPECS[stream_name]
    plan: Dict[str, List[Tuple[str, str, Dict[str, Any]]]] = {}
    for rec, (ad_rs, _) in rec_splits.items():
        n = len(ad_rs)
        b1 = round(0.25 * n)
        b3 = round(0.75 * n)
        assert 0 < b1 < b3 < n, f"Invalid quarter split for {rec}: n={n}, b1={b1}, b3={b3}"
        entries: List[Tuple[str, str, Dict[str, Any]]] = []
        for idx, r in enumerate(ad_rs):
            if idx < b1:
                seg_name, src_lv = "seg0_q1", lv_q0
            elif idx < b3:
                seg_name, src_lv = "seg1_mid50", lv_mid
            else:
                seg_name, src_lv = "seg2_q4", lv_q3
            entries.append((seg_name, src_lv, r))
        plan[rec] = entries
    return plan


def run_interleaved_stream(
    student: lite.DACMOLDLiteModel,
    init_cls_sd: Dict[str, Any],
    verifier: w6.SnapshotVerifier,
    rec_splits: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]],
    rec_order: Sequence[str],
    interleaved_plan: Dict[str, List[Tuple[str, str, Dict[str, Any]]]],
    son_inputs: Dict[str, Dict[str, Any]],
    cam_adapt_by_lv: Dict[str, Dict[str, Dict[str, Any]]],
    adapt_son_cache: Dict[str, Dict[str, Any]],
    tea_caches: Dict[str, Dict[str, Dict[str, Any]]],
    eval_by_rec: Dict[str, Any],
    subset_iids: Dict[str, frozenset[int]],
    subset_cocos: Dict[str, COCO],
    device: torch.device,
    *,
    ungated: bool,
    reset_per_recording: bool,
) -> Dict[str, Any]:
    """Run Episodic or Continual interleaved-stream adaptation tracking clear vs poison sub-segment updates."""
    configure_clshead_mode(student)
    conv_cls = student.sonar.bbox_head.multi_level_conv_cls
    theta_0 = verifier.theta_cls_0
    if not reset_per_recording:
        conv_cls.load_state_dict(init_cls_sd)
        opt = torch.optim.Adam(conv_cls.parameters(), lr=LOCKED_LR)

    preds_all: List[Dict[str, Any]] = []
    max_frozen_delta = 0.0
    subseg_counts: Dict[str, Dict[str, Any]] = {}

    def bump(bucket: str, updated: bool, sk_gate: bool, sk_fg: bool, g_raw: float) -> None:
        d = subseg_counts.setdefault(
            bucket, {"n_frames": 0, "n_updated": 0, "n_skipped_gate": 0, "n_skipped_no_fg": 0, "gates": []}
        )
        d["n_frames"] += 1
        d["n_updated"] += int(updated)
        d["n_skipped_gate"] += int(sk_gate)
        d["n_skipped_no_fg"] += int(sk_fg)
        d["gates"].append(g_raw)

    for rec in rec_order:
        if reset_per_recording:
            conv_cls.load_state_dict(init_cls_sd)
            opt = torch.optim.Adam(conv_cls.parameters(), lr=LOCKED_LR)

        max_frozen_delta = max(max_frozen_delta, max(verifier.verify_all_zero().values()))

        for seg_name, src_lv, r in interleaved_plan[rec]:
            sid = r["sample_id"]
            w6.assert_no_gt_in_adapt_payload(son_inputs[sid], w6.ALLOWED_SON_KEYS)
            w6.assert_no_gt_in_adapt_payload(cam_adapt_by_lv[src_lv][sid], w6.ALLOWED_CAM_KEYS)
            son_item = adapt_son_cache[sid]
            item = tea_caches[src_lv][sid]
            g_raw = item["gate"]
            g_eff = 1.0 if ungated else g_raw
            is_clear = src_lv == "d0"

            if (not ungated) and g_eff < LOCKED_GATE_THR:
                bump(f"level:{src_lv}", False, True, False, g_raw)
                bump(f"seg:{seg_name}:{src_lv}", False, True, False, g_raw)
                bump("role:clear" if is_clear else "role:poison", False, True, False, g_raw)
                continue

            cs_list, ct_list, w_list = [], [], []
            for l_idx in range(3):
                fg_mask = son_item["fg_masks"][l_idx]
                if fg_mask is None:
                    continue
                cs_map = conv_cls[l_idx](son_item["cls_feats"][l_idx])
                cs_list.append(cs_map[0, :, fg_mask].transpose(0, 1))
                ct_list.append(item["fg_tu" if ungated else "fg_tg"][l_idx])
                w_list.append(son_item["fg_weights"][l_idx])

            if not cs_list:
                bump(f"level:{src_lv}", False, False, True, g_raw)
                bump(f"seg:{seg_name}:{src_lv}", False, False, True, g_raw)
                bump("role:clear" if is_clear else "role:poison", False, False, True, g_raw)
                continue

            cs_cat = torch.cat(cs_list, dim=0)
            ct_cat = torch.cat(ct_list, dim=0)
            w_cat = torch.cat(w_list, dim=0)

            zs = standardize_logits(cs_cat) / LOCKED_TAU_Z
            zt = standardize_logits(ct_cat) / LOCKED_TAU_Z
            kl = F.kl_div(F.log_softmax(zs, dim=-1), F.softmax(zt, dim=-1), reduction="none").sum(dim=-1)
            loss_z = (LOCKED_TAU_Z ** 2) * (w_cat * kl).sum() / w_cat.sum().clamp_min(1e-6)
            loss_anc = sum((p - p0).square().sum() for p, p0 in zip(conv_cls.parameters(), theta_0))
            loss = g_eff * loss_z + LOCKED_ANCHOR_LAMBDA * loss_anc
            assert torch.isfinite(loss), f"Non-finite interleaved loss on {sid}: {loss}"

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            bump(f"level:{src_lv}", True, False, False, g_raw)
            bump(f"seg:{seg_name}:{src_lv}", True, False, False, g_raw)
            bump("role:clear" if is_clear else "role:poison", True, False, False, g_raw)

        max_frozen_delta = max(max_frozen_delta, max(verifier.verify_all_zero().values()))
        preds_all.extend(w6.eval_recording_cached(student, eval_by_rec[rec], device))

    summarized_subsegs: Dict[str, Any] = {}
    for bname, d in sorted(subseg_counts.items()):
        gs = d["gates"]
        summarized_subsegs[bname] = {
            "n_frames": d["n_frames"],
            "n_updated": d["n_updated"],
            "n_skipped_gate": d["n_skipped_gate"],
            "n_skipped_no_fg": d["n_skipped_no_fg"],
            "update_rate": round(d["n_updated"] / max(d["n_frames"], 1), 6),
            "g_eff_mean": round(float(np.mean(gs)), 6) if gs else 0.0,
            "g_eff_max": round(float(np.max(gs)), 6) if gs else 0.0,
        }

    return {
        "metrics": w6.eval_subgroups(preds_all, subset_iids, subset_cocos),
        "subsegment_stats": summarized_subsegs,
        "final_cls_drift": verifier.cls_drift_stats(),
        "max_frozen_delta": max_frozen_delta,
    }


# ---------------------------------------------------------------------------
# Subcommand Implementations: Preflight, A1, A2, A3, A4
# ---------------------------------------------------------------------------

def run_preflight(args: argparse.Namespace) -> None:
    set_seed(0)
    deterministic = enable_determinism()
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify ALL 16 checkpoints against status.json raw_sha256 & test_content_read == False
    ckpt_records: Dict[str, Any] = {}
    for bt in BASE_TYPES:
        for s in ALL_SEEDS:
            ck, st_p, sha = w6.resolve_ckpt_path(bt, s)
            ckpt_records[f"{bt}-seed{s}"] = {"ckpt": str(ck), "status": str(st_p), "sha256": sha}
    assert len(ckpt_records) == 16

    # 2. Negative GT guard test + interleaved split + BN deterministic equivalence check
    gt_guard_rejected = False
    try:
        w6.assert_no_gt_in_adapt_payload({"sample_id": "x", "xyxy": [0, 0, 1, 1]})
    except AssertionError:
        gt_guard_rejected = True
    assert gt_guard_rejected

    splits = w6.load_val1531_splits()
    plan_cvc = build_interleaved_plan(splits["rec_splits"], "clear_veil_clear")
    plan_scv = build_interleaved_plan(splits["rec_splits"], "snow_clear_veil")
    assert sum(len(v) for v in plan_cvc.values()) == 610
    assert sum(len(v) for v in plan_scv.values()) == 610

    first_rec = sorted(splits["rec_splits"].keys())[0]
    ad_r, ev_r = splits["rec_splits"][first_rec]
    sub_recs = ad_r[:4] + ev_r[:4]
    img_cache = preload_image_bytes(sub_recs, ["sonar_path", "camera_path"])
    son_in = w6.build_sonar_inputs(sub_recs, img_cache, for_adapt=True)
    cam_ev_dinf = w6.build_camera_inputs(ev_r[:4], "dinf", img_cache, for_adapt=False)
    cam_ev_d0 = w6.build_camera_inputs(ev_r[:4], "d0", img_cache, for_adapt=False)

    ckpt0 = Path(ckpt_records["sonaraug-seed0"]["ckpt"])
    student, teacher, init_cls_sd = w6.load_student_and_teacher(ckpt0, device)
    init_cls_convs_sd = copy.deepcopy(student.sonar.bbox_head.multi_level_cls_convs.state_dict())

    eval_info = w6.extract_eval_cache(teacher, ev_r[:4], son_in, cam_ev_dinf, cam_ev_d0, device, batch_size=16)
    adapt_son_cache = w6.extract_adapt_sonar_cache(teacher, ad_r[:4], son_in, LOCKED_FG_OBJ_THR, device)

    # Tent-ClsBN equivalence pre and post adapt + exact 0.0 frozen check
    bn_params = configure_clsbn_mode(student)
    bn_verifier = ClsBNSnapshotVerifier(student, teacher)
    pre_bn_frozen = bn_verifier.verify_all_zero()
    eq_bn_pre = verify_clsbn_equivalence(
        student, first_rec, ev_r[:4], son_in, eval_info["eval_by_rec"][first_rec], device, batch_size=16
    )
    opt_bn = torch.optim.Adam(bn_params, lr=LOCKED_LR)
    bn_smoke = adapt_tent_clsbn_recording(
        student, opt_bn, bn_verifier, ad_r[:4], son_in, adapt_son_cache,
        device=device, anchor_lambda=LOCKED_ANCHOR_LAMBDA,
    )
    post_bn_frozen = bn_verifier.verify_all_zero()
    eq_bn_post = verify_clsbn_equivalence(
        student, first_rec, ev_r[:4], son_in, eval_info["eval_by_rec"][first_rec], device, batch_size=16
    )

    # Restore and smoke-check Tent-ClsHead + Self-PL-TTA
    student.sonar.bbox_head.multi_level_cls_convs.load_state_dict(init_cls_convs_sd)
    student.sonar.bbox_head.multi_level_conv_cls.load_state_dict(init_cls_sd)
    configure_clshead_mode(student)
    head_verifier = w6.SnapshotVerifier(student, teacher)
    opt_h = torch.optim.Adam(student.sonar.bbox_head.multi_level_conv_cls.parameters(), lr=LOCKED_LR)
    tent_h_smoke = adapt_unimodal_clshead_recording(
        student, opt_h, head_verifier, ad_r[:4], son_in, adapt_son_cache, mode="Tent-ClsHead"
    )
    tent_h_frozen = head_verifier.verify_all_zero()

    student.sonar.bbox_head.multi_level_conv_cls.load_state_dict(init_cls_sd)
    opt_pl = torch.optim.Adam(student.sonar.bbox_head.multi_level_conv_cls.parameters(), lr=LOCKED_LR)
    self_pl_smoke = adapt_unimodal_clshead_recording(
        student, opt_pl, head_verifier, ad_r[:4], son_in, adapt_son_cache, mode="Self-PL-TTA"
    )
    self_pl_frozen = head_verifier.verify_all_zero()

    report = {
        "deterministic": deterministic,
        "test_content_read": False,
        "new_test_read": False,
        "checkpoints_16_verified": ckpt_records,
        "gt_guard_rejected_forbidden_keys": gt_guard_rejected,
        "interleaved_frame_counts": {
            "clear_veil_clear": {
                "d0": sum(sum(1 for _, lv, _ in v if lv == "d0") for v in plan_cvc.values()),
                "ood_d5_veil": sum(sum(1 for _, lv, _ in v if lv == "ood_d5_veil") for v in plan_cvc.values()),
            },
            "snow_clear_veil": {
                "ood_marine_snow": sum(sum(1 for _, lv, _ in v if lv == "ood_marine_snow") for v in plan_scv.values()),
                "d0": sum(sum(1 for _, lv, _ in v if lv == "d0") for v in plan_scv.values()),
                "ood_d5_veil": sum(sum(1 for _, lv, _ in v if lv == "ood_d5_veil") for v in plan_scv.values()),
            },
        },
        "clsbn_pre_frozen": pre_bn_frozen,
        "clsbn_post_frozen": post_bn_frozen,
        "clsbn_eq_pre": eq_bn_pre,
        "clsbn_eq_post": eq_bn_post,
        "clsbn_smoke": bn_smoke,
        "tent_head_frozen": tent_h_frozen,
        "tent_head_smoke": tent_h_smoke,
        "self_pl_frozen": self_pl_frozen,
        "self_pl_smoke": self_pl_smoke,
        "passed": True,
    }
    write_json(out_dir / "preflight.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def run_task_expand8(args: argparse.Namespace, ctx: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """A1: Reuse wave6-online-tta seed 0-2, compute seed 3-7 into wave6a-ablations/expand8/, merge 8-seed CI."""
    t0 = time.time()
    splits = ctx["splits"]
    rec_splits = splits["rec_splits"]
    adapt_recs = splits["adapt_recs"]
    eval_recs = splits["eval_recs"]
    subset_iids = splits["subset_iids"]
    subset_cocos = ctx["subset_cocos"] if "subset_cocos" in ctx else splits["subset_cocos"]
    orders = splits["continual_orders"]
    son_inputs = ctx["son_inputs"]
    cam_adapt_by_lv = ctx["cam_adapt_by_lv"]
    cam_eval_dinf = ctx["cam_eval_dinf"]
    cam_eval_d0 = ctx["cam_eval_d0"]
    device = ctx["device"]

    exp_dir = out_dir / "expand8"
    exp_dir.mkdir(parents=True, exist_ok=True)
    adapt_levels = ("d0", "ood_marine_snow", "ood_d5_veil")

    all_per_seed: Dict[str, Dict[str, Any]] = {}
    max_frozen_delta_global = 0.0

    for bt in BASE_TYPES:
        per_seed_runs: Dict[str, Any] = {}
        for s in ALL_SEEDS:
            ckpt, _, ckpt_sha = w6.resolve_ckpt_path(bt, s)
            if s in REUSE_SEEDS and not args.force:
                reuse_path = WAVE6_DIR / f"{bt}_seed{s}.json"
                assert reuse_path.is_file(), f"Missing reusable Wave 6 artifact: {reuse_path}"
                seed_data = read_json(reuse_path)
                assert seed_data["ckpt_sha256"] == ckpt_sha, f"SHA mismatch on {reuse_path}"
                per_seed_runs[str(s)] = seed_data
                print(f"[A1] Reused {bt}-seed{s} from {reuse_path}", flush=True)
                continue

            out_seed = exp_dir / f"{bt}_seed{s}.json"
            if out_seed.is_file() and not args.force:
                seed_data = read_json(out_seed)
                if seed_data.get("ckpt_sha256") == ckpt_sha:
                    per_seed_runs[str(s)] = seed_data
                    print(f"[A1] Resumed {bt}-seed{s} from {out_seed}", flush=True)
                    continue

            t_seed = time.time()
            student, teacher, init_cls_sd = w6.load_student_and_teacher(ckpt, device)
            configure_clshead_mode(student)
            verifier = w6.SnapshotVerifier(student, teacher)
            max_frozen_delta_global = max(max_frozen_delta_global, max(verifier.verify_all_zero().values()))

            eval_info = w6.extract_eval_cache(teacher, eval_recs, son_inputs, cam_eval_dinf, cam_eval_d0, device)
            eval_by_rec = eval_info["eval_by_rec"]
            adapt_son_cache = w6.extract_adapt_sonar_cache(teacher, adapt_recs, son_inputs, LOCKED_FG_OBJ_THR, device)

            first_rec = sorted(rec_splits.keys())[0]
            w6.verify_equivalence_full_vs_cached(student, first_rec, rec_splits[first_rec][1], son_inputs, eval_by_rec[first_rec], device)

            frozen_preds_by_rec = compute_frozen_preds_by_rec(student, init_cls_sd, eval_by_rec, sorted(rec_splits.keys()), device)
            frozen_all_preds = [p for rname in sorted(rec_splits.keys()) for p in frozen_preds_by_rec[rname]]
            frozen_metrics = w6.eval_subgroups(frozen_all_preds, subset_iids, subset_cocos)
            oracle_metrics = w6.eval_subgroups(eval_info["oracle_preds"], subset_iids, subset_cocos)

            seed_out: Dict[str, Any] = {
                "base_type": bt,
                "seed": s,
                "ckpt": str(ckpt),
                "ckpt_sha256": ckpt_sha,
                "learned_beta": float(teacher.cls_gate.current_beta().item()),
                "frozen": frozen_metrics,
                "oracle": oracle_metrics,
                "oracle_gate_mean": eval_info["oracle_gate_mean"],
                "episodic": {},
                "continual": {},
            }

            print(
                f"\n[A1 {bt} seed={s}] Frozen AP50={frozen_metrics['all']['AP50']*100:.2f}% "
                f"| Oracle AP50={oracle_metrics['all']['AP50']*100:.2f}%",
                flush=True,
            )

            for lv in adapt_levels:
                tea_cache = w6.extract_adapt_teacher_cache(teacher, adapt_recs, cam_adapt_by_lv[lv], adapt_son_cache, device)
                seed_out["episodic"][lv] = {}
                for arm_name, ungated, anc in (
                    ("Ungated-TTA", True, LOCKED_ANCHOR_LAMBDA),
                    ("NoAnchor-TTA", False, 0.0),
                    ("DQE-Online-TTA-KD", False, LOCKED_ANCHOR_LAMBDA),
                ):
                    res_ep = run_convcls_stream_optimized(
                        student, init_cls_sd, verifier, rec_splits, orders["forward"],
                        son_inputs, cam_adapt_by_lv[lv], adapt_son_cache, tea_cache,
                        eval_by_rec, frozen_preds_by_rec, frozen_metrics, subset_iids, subset_cocos, device,
                        reset_per_recording=True, ungated=ungated,
                        gate_thr=LOCKED_GATE_THR, anchor_lambda=anc, lr=LOCKED_LR, tau_z=LOCKED_TAU_Z,
                    )
                    max_frozen_delta_global = max(max_frozen_delta_global, res_ep["max_frozen_delta"])
                    seed_out["episodic"][lv][arm_name] = res_ep
                    if arm_name == "DQE-Online-TTA-KD" or lv == "d0":
                        d_all = (res_ep["metrics"]["all"]["AP50"] - frozen_metrics["all"]["AP50"]) * 100.0
                        print(
                            f"  [Ep {lv:15s} | {arm_name:18s}] all={res_ep['metrics']['all']['AP50']*100:5.2f}% ({d_all:+6.2f}pp) "
                            f"upd={res_ep['adapt_stats']['n_updated']}/{res_ep['adapt_stats']['n_adapt_frames']}",
                            flush=True,
                        )

                seed_out["continual"][lv] = {}
                for oname, r_order in orders.items():
                    seed_out["continual"][lv][oname] = {}
                    for arm_name, ungated, anc in (
                        ("Ungated-TTA", True, LOCKED_ANCHOR_LAMBDA),
                        ("NoAnchor-TTA", False, 0.0),
                        ("DQE-Online-TTA-KD", False, LOCKED_ANCHOR_LAMBDA),
                    ):
                        res_ct = run_convcls_stream_optimized(
                            student, init_cls_sd, verifier, rec_splits, r_order,
                            son_inputs, cam_adapt_by_lv[lv], adapt_son_cache, tea_cache,
                            eval_by_rec, frozen_preds_by_rec, frozen_metrics, subset_iids, subset_cocos, device,
                            reset_per_recording=False, ungated=ungated,
                            gate_thr=LOCKED_GATE_THR, anchor_lambda=anc, lr=LOCKED_LR, tau_z=LOCKED_TAU_Z,
                        )
                        max_frozen_delta_global = max(max_frozen_delta_global, res_ct["max_frozen_delta"])
                        seed_out["continual"][lv][oname][arm_name] = res_ct

            del eval_by_rec, eval_info, adapt_son_cache, tea_cache, student, teacher, verifier
            torch.cuda.empty_cache()

            per_seed_runs[str(s)] = seed_out
            write_json(out_seed, seed_out)
            print(f"  -> [A1] Saved {out_seed.name} in {time.time() - t_seed:.1f}s", flush=True)

        all_per_seed[bt] = per_seed_runs

    # Merge 8-seed summary with df=7 95% CI
    summaries: Dict[str, Any] = {}
    order_names = list(orders.keys())
    perm_names = [o for o in order_names if o != "forward"]
    for bt in BASE_TYPES:
        runs_bt = all_per_seed[bt]
        frozen_list = [runs_bt[str(s)]["frozen"] for s in ALL_SEEDS]
        oracle_list = [runs_bt[str(s)]["oracle"] for s in ALL_SEEDS]
        bt_sum: Dict[str, Any] = {
            "base_type": bt,
            "seeds": list(ALL_SEEDS),
            "episodic": {},
            "continual": {},
        }
        for lv in adapt_levels:
            bt_sum["episodic"][lv] = {}
            arms_here = ("Frozen-Base", "Ungated-TTA", "NoAnchor-TTA", "DQE-Online-TTA-KD", "Oracle-Clear-DABLOG") if lv == "d0" else ("Frozen-Base", "Ungated-TTA", "NoAnchor-TTA", "DQE-Online-TTA-KD")
            for arm in arms_here:
                if arm == "Frozen-Base":
                    m_list = frozen_list
                elif arm == "Oracle-Clear-DABLOG":
                    m_list = oracle_list
                else:
                    m_list = [runs_bt[str(s)]["episodic"][lv][arm]["metrics"] for s in ALL_SEEDS]
                entry: Dict[str, Any] = {"subgroups": summarize_subgroups_with_ref(m_list, frozen_list)}
                if arm not in ("Frozen-Base", "Oracle-Clear-DABLOG"):
                    st_list = [runs_bt[str(s)]["episodic"][lv][arm]["adapt_stats"] for s in ALL_SEEDS]
                    entry["adapt_stats"] = {
                        "n_adapt_frames": int(st_list[0]["n_adapt_frames"]),
                        "n_updated_mean": round(float(np.mean([x["n_updated"] for x in st_list])), 2),
                        "n_skipped_mean": round(float(np.mean([x["n_skipped"] for x in st_list])), 2),
                        "g_eff_mean": round(float(np.mean([x["g_eff_mean"] for x in st_list])), 6),
                        "g_eff_max": round(float(max(x["g_eff_max"] for x in st_list)), 6),
                    }
                bt_sum["episodic"][lv][arm] = entry

            bt_sum["continual"][lv] = {"per_order": {}, "mean_over_4_orders": {}, "mean_over_3_perms": {}}
            for oname in order_names:
                bt_sum["continual"][lv]["per_order"][oname] = {}
                for arm in ("Ungated-TTA", "NoAnchor-TTA", "DQE-Online-TTA-KD"):
                    m_list = [runs_bt[str(s)]["continual"][lv][oname][arm]["metrics"] for s in ALL_SEEDS]
                    st_list = [runs_bt[str(s)]["continual"][lv][oname][arm]["adapt_stats"] for s in ALL_SEEDS]
                    bt_sum["continual"][lv]["per_order"][oname][arm] = {
                        "subgroups": summarize_subgroups_with_ref(m_list, frozen_list),
                        "adapt_stats": {
                            "n_updated_mean": round(float(np.mean([x["n_updated"] for x in st_list])), 2),
                            "g_eff_mean": round(float(np.mean([x["g_eff_mean"] for x in st_list])), 6),
                        },
                    }
            for label, olist in (("mean_over_4_orders", order_names), ("mean_over_3_perms", perm_names)):
                for arm in ("Ungated-TTA", "NoAnchor-TTA", "DQE-Online-TTA-KD"):
                    avg_list: List[Dict[str, Dict[str, float]]] = []
                    for s in ALL_SEEDS:
                        agg_s: Dict[str, Dict[str, float]] = {}
                        for sg in w6.SUBGROUP_NAMES:
                            agg_s[sg] = {
                                "AP50": float(np.mean([runs_bt[str(s)]["continual"][lv][o][arm]["metrics"][sg]["AP50"] for o in olist])),
                                "mAP": float(np.mean([runs_bt[str(s)]["continual"][lv][o][arm]["metrics"][sg]["mAP"] for o in olist])),
                            }
                        avg_list.append(agg_s)
                    bt_sum["continual"][lv][label][arm] = summarize_subgroups_with_ref(avg_list, frozen_list)

        summaries[bt] = bt_sum

    # Criterion A1 check
    a1_checks: Dict[str, Any] = {}
    for bt in BASE_TYPES:
        bs = summaries[bt]
        ep_d0 = bs["episodic"]["d0"]["DQE-Online-TTA-KD"]["subgroups"]["all"]["delta_vs_frozen_AP50"]
        ct4_d0 = bs["continual"]["d0"]["mean_over_4_orders"]["DQE-Online-TTA-KD"]["all"]["delta_vs_frozen_AP50"]
        ct4_seen = bs["continual"]["d0"]["mean_over_4_orders"]["DQE-Online-TTA-KD"]["seen"]["delta_vs_frozen_AP50"]
        snow = bs["episodic"]["ood_marine_snow"]["DQE-Online-TTA-KD"]
        veil = bs["episodic"]["ood_d5_veil"]["DQE-Online-TTA-KD"]
        a1_checks[bt] = {
            "episodic_d0_delta_pp": ep_d0["mean_pp"],
            "episodic_d0_ci95": [ep_d0["ci95_low_pp"], ep_d0["ci95_high_pp"]],
            "episodic_d0_pos": f"{ep_d0['pos_count']}/8",
            "continual_4ord_delta_pp": ct4_d0["mean_pp"],
            "continual_4ord_ci95": [ct4_d0["ci95_low_pp"], ct4_d0["ci95_high_pp"]],
            "continual_4ord_pos": f"{ct4_d0['pos_count']}/8",
            "continual_seen_delta_pp": ct4_seen["mean_pp"],
            "ood_snow_delta_pp": snow["subgroups"]["all"]["delta_vs_frozen_AP50"]["mean_pp"],
            "ood_snow_updated": snow["adapt_stats"]["n_updated_mean"],
            "ood_veil_delta_pp": veil["subgroups"]["all"]["delta_vs_frozen_AP50"]["mean_pp"],
            "ood_veil_updated": veil["adapt_stats"]["n_updated_mean"],
            "passed": (
                ep_d0["ci95_low_pp"] > 0.0
                and ep_d0["pos_count"] >= 7
                and ct4_d0["ci95_low_pp"] > 0.0
                and ct4_d0["pos_count"] >= 7
                and snow["adapt_stats"]["n_updated_mean"] == 0.0
                and veil["adapt_stats"]["n_updated_mean"] == 0.0
                and snow["subgroups"]["all"]["delta_vs_frozen_AP50"]["mean_pp"] == 0.0
                and veil["subgroups"]["all"]["delta_vs_frozen_AP50"]["mean_pp"] == 0.0
            ),
        }

    out = {
        "task": "A1_expand8",
        "protocol": "UXO-Wave6A-8Seed-And-Ablations",
        "deterministic": True,
        "test_content_read": False,
        "new_test_read": False,
        "max_frozen_delta": max_frozen_delta_global,
        "summaries": summaries,
        "criterion_A1": {**a1_checks, "passed": all(v["passed"] for v in a1_checks.values())},
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    write_json(out_dir / "wave6a_8seed_summary.json", out)
    print(f"\n[A1 DONE] Elapsed {time.time() - t0:.1f}s | A1 passed={out['criterion_A1']['passed']}", flush=True)
    return out


def run_task_unimodal(
    args: argparse.Namespace,
    ctx: Dict[str, Any],
    out_dir: Path,
    expand8_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """A2: Unimodal TTA baselines (Tent-ClsHead, Tent-ClsBN, Self-PL-TTA) across all 8 seeds (Ep + Con)."""
    t0 = time.time()
    splits = ctx["splits"]
    rec_splits = splits["rec_splits"]
    adapt_recs = splits["adapt_recs"]
    eval_recs = splits["eval_recs"]
    subset_iids = splits["subset_iids"]
    subset_cocos = splits["subset_cocos"]
    orders = splits["continual_orders"]
    son_inputs = ctx["son_inputs"]
    cam_eval_dinf = ctx["cam_eval_dinf"]
    cam_eval_d0 = ctx["cam_eval_d0"]
    device = ctx["device"]

    uni_dir = out_dir / "unimodal"
    uni_dir.mkdir(parents=True, exist_ok=True)
    modes = ("Tent-ClsHead", "Tent-ClsBN", "Self-PL-TTA")

    all_runs: Dict[str, Dict[str, Any]] = {}
    max_frozen_delta_global = 0.0

    for bt in BASE_TYPES:
        all_runs[bt] = {}
        for s in ALL_SEEDS:
            ckpt, _, ckpt_sha = w6.resolve_ckpt_path(bt, s)
            out_seed = uni_dir / f"{bt}_seed{s}.json"
            if out_seed.is_file() and not args.force:
                sd = read_json(out_seed)
                if sd.get("ckpt_sha256") == ckpt_sha:
                    all_runs[bt][str(s)] = sd
                    print(f"[A2] Resumed {bt}-seed{s} from {out_seed}", flush=True)
                    continue

            t_seed = time.time()
            student, teacher, init_cls_sd = w6.load_student_and_teacher(ckpt, device)
            init_cls_convs_sd = copy.deepcopy(student.sonar.bbox_head.multi_level_cls_convs.state_dict())

            eval_info = w6.extract_eval_cache(teacher, eval_recs, son_inputs, cam_eval_dinf, cam_eval_d0, device)
            eval_by_rec = eval_info["eval_by_rec"]
            adapt_son_cache = w6.extract_adapt_sonar_cache(teacher, adapt_recs, son_inputs, LOCKED_FG_OBJ_THR, device)

            # Frozen metrics
            configure_clshead_mode(student)
            frozen_preds = [p for rec in sorted(rec_splits.keys()) for p in w6.eval_recording_cached(student, eval_by_rec[rec], device)]
            frozen_metrics = w6.eval_subgroups(frozen_preds, subset_iids, subset_cocos)

            clshead_verifier = w6.SnapshotVerifier(student, teacher)
            configure_clsbn_mode(student)
            clsbn_verifier = ClsBNSnapshotVerifier(student, teacher)
            configure_clshead_mode(student)

            # Verify Tent-ClsBN equivalence once on seed 0
            if bt == "sonaraug" and s == 0:
                configure_clsbn_mode(student)
                first_rec = sorted(rec_splits.keys())[0]
                verify_clsbn_equivalence(student, first_rec, rec_splits[first_rec][1], son_inputs, eval_by_rec[first_rec], device)
                configure_clshead_mode(student)

            seed_out: Dict[str, Any] = {
                "base_type": bt,
                "seed": s,
                "ckpt_sha256": ckpt_sha,
                "frozen": frozen_metrics,
                "episodic": {},
                "continual": {},
            }

            print(f"\n[A2 {bt} seed={s}] Frozen AP50={frozen_metrics['all']['AP50']*100:.2f}%", flush=True)
            for mode in modes:
                res_ep = run_unimodal_stream(
                    student, init_cls_sd, init_cls_convs_sd, clshead_verifier, clsbn_verifier,
                    rec_splits, orders["forward"], son_inputs, adapt_son_cache, eval_by_rec,
                    subset_iids, subset_cocos, device, mode=mode, reset_per_recording=True,
                )
                max_frozen_delta_global = max(max_frozen_delta_global, res_ep["max_frozen_delta"])
                seed_out["episodic"][mode] = res_ep

                seed_out["continual"][mode] = {}
                for oname, r_order in orders.items():
                    res_ct = run_unimodal_stream(
                        student, init_cls_sd, init_cls_convs_sd, clshead_verifier, clsbn_verifier,
                        rec_splits, r_order, son_inputs, adapt_son_cache, eval_by_rec,
                        subset_iids, subset_cocos, device, mode=mode, reset_per_recording=False,
                    )
                    max_frozen_delta_global = max(max_frozen_delta_global, res_ct["max_frozen_delta"])
                    seed_out["continual"][mode][oname] = res_ct

                d_ep = (res_ep["metrics"]["all"]["AP50"] - frozen_metrics["all"]["AP50"]) * 100.0
                c4 = np.mean([seed_out["continual"][mode][o]["metrics"]["all"]["AP50"] for o in orders])
                d_c4 = (c4 - frozen_metrics["all"]["AP50"]) * 100.0
                print(
                    f"  [A2 {mode:12s}] Ep={res_ep['metrics']['all']['AP50']*100:5.2f}% ({d_ep:+6.2f}pp) "
                    f"| Con4={c4*100:5.2f}% ({d_c4:+6.2f}pp) | upd_ep={res_ep['adapt_stats']['n_updated']}/610",
                    flush=True,
                )

            del eval_by_rec, eval_info, adapt_son_cache, student, teacher
            torch.cuda.empty_cache()

            all_runs[bt][str(s)] = seed_out
            write_json(out_seed, seed_out)
            print(f"  -> [A2] Saved {out_seed.name} in {time.time() - t_seed:.1f}s", flush=True)

    # Load A1 per-seed runs for paired comparison vs DQE-Online-TTA-KD
    a1_dqe_ep: Dict[str, List[Dict[str, Dict[str, float]]]] = {}
    a1_dqe_ct4: Dict[str, List[Dict[str, Dict[str, float]]]] = {}
    for bt in BASE_TYPES:
        a1_dqe_ep[bt] = []
        a1_dqe_ct4[bt] = []
        for s in ALL_SEEDS:
            p = (WAVE6_DIR / f"{bt}_seed{s}.json") if s in REUSE_SEEDS else (out_dir / "expand8" / f"{bt}_seed{s}.json")
            sd = read_json(p)
            a1_dqe_ep[bt].append(sd["episodic"]["d0"]["DQE-Online-TTA-KD"]["metrics"])
            agg_s: Dict[str, Dict[str, float]] = {}
            for sg in w6.SUBGROUP_NAMES:
                agg_s[sg] = {
                    "AP50": float(np.mean([sd["continual"]["d0"][o]["DQE-Online-TTA-KD"]["metrics"][sg]["AP50"] for o in orders])),
                    "mAP": float(np.mean([sd["continual"]["d0"][o]["DQE-Online-TTA-KD"]["metrics"][sg]["mAP"] for o in orders])),
                }
            a1_dqe_ct4[bt].append(agg_s)

    order_names = list(orders.keys())
    perm_names = [o for o in order_names if o != "forward"]
    summaries: Dict[str, Any] = {}
    a2_checks: Dict[str, Any] = {}

    for bt in BASE_TYPES:
        runs_bt = all_runs[bt]
        frozen_list = [runs_bt[str(s)]["frozen"] for s in ALL_SEEDS]
        bt_sum: Dict[str, Any] = {"episodic": {}, "continual": {}, "vs_dqe_online_tta_kd": {"episodic": {}, "continual_4ord": {}}}

        for mode in modes:
            ep_list = [runs_bt[str(s)]["episodic"][mode]["metrics"] for s in ALL_SEEDS]
            st_ep = [runs_bt[str(s)]["episodic"][mode]["adapt_stats"] for s in ALL_SEEDS]
            bt_sum["episodic"][mode] = {
                "subgroups": summarize_subgroups_with_ref(ep_list, frozen_list),
                "adapt_stats": {
                    "n_updated_mean": round(float(np.mean([x["n_updated"] for x in st_ep])), 2),
                    "n_skipped_no_fg_mean": round(float(np.mean([x["n_skipped_no_fg"] for x in st_ep])), 2),
                    "n_skipped_no_conf_mean": round(float(np.mean([x["n_skipped_no_conf"] for x in st_ep])), 2),
                },
            }
            bt_sum["vs_dqe_online_tta_kd"]["episodic"][mode] = summarize_pair_diff(a1_dqe_ep[bt], ep_list)

            bt_sum["continual"][mode] = {"per_order": {}, "mean_over_4_orders": {}, "mean_over_3_perms": {}}
            for oname in order_names:
                m_o = [runs_bt[str(s)]["continual"][mode][oname]["metrics"] for s in ALL_SEEDS]
                bt_sum["continual"][mode]["per_order"][oname] = {"subgroups": summarize_subgroups_with_ref(m_o, frozen_list)}
            for label, olist in (("mean_over_4_orders", order_names), ("mean_over_3_perms", perm_names)):
                avg_list = []
                for s in ALL_SEEDS:
                    agg_s = {}
                    for sg in w6.SUBGROUP_NAMES:
                        agg_s[sg] = {
                            "AP50": float(np.mean([runs_bt[str(s)]["continual"][mode][o]["metrics"][sg]["AP50"] for o in olist])),
                            "mAP": float(np.mean([runs_bt[str(s)]["continual"][mode][o]["metrics"][sg]["mAP"] for o in olist])),
                        }
                    avg_list.append(agg_s)
                bt_sum["continual"][mode][label] = summarize_subgroups_with_ref(avg_list, frozen_list)
                if label == "mean_over_4_orders":
                    bt_sum["vs_dqe_online_tta_kd"]["continual_4ord"][mode] = summarize_pair_diff(a1_dqe_ct4[bt], avg_list)

        bt_pass = True
        bt_adv: Dict[str, Any] = {}
        for reg_k in ("episodic", "continual_4ord"):
            for mode in modes:
                adv = bt_sum["vs_dqe_online_tta_kd"][reg_k][mode]["all"]["delta_AP50_pp"]
                ok = adv["ci95_low_pp"] > 0.0
                bt_pass = bt_pass and ok
                bt_adv[f"{reg_k}_vs_{mode}"] = {
                    "mean_pp": adv["mean_pp"],
                    "ci95": [adv["ci95_low_pp"], adv["ci95_high_pp"]],
                    "pos": f"{adv['pos_count']}/8",
                    "passed": ok,
                }
        a2_checks[bt] = {"comparisons": bt_adv, "passed": bt_pass}
        summaries[bt] = bt_sum

    out = {
        "task": "A2_unimodal_tta",
        "protocol": "UXO-Wave6A-Unimodal-TTA",
        "deterministic": True,
        "test_content_read": False,
        "new_test_read": False,
        "max_frozen_delta": max_frozen_delta_global,
        "summaries": summaries,
        "criterion_A2": {**a2_checks, "passed": all(v["passed"] for v in a2_checks.values())},
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    write_json(out_dir / "wave6a_unimodal_tta.json", out)
    print(f"\n[A2 DONE] Elapsed {time.time() - t0:.1f}s | A2 passed={out['criterion_A2']['passed']}", flush=True)
    return out


def run_task_interleaved(args: argparse.Namespace, ctx: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """A3: Interleaved clear/poison stream stress test (clear_veil_clear & snow_clear_veil) across all 8 seeds."""
    t0 = time.time()
    splits = ctx["splits"]
    rec_splits = splits["rec_splits"]
    adapt_recs = splits["adapt_recs"]
    eval_recs = splits["eval_recs"]
    subset_iids = splits["subset_iids"]
    subset_cocos = splits["subset_cocos"]
    orders = splits["continual_orders"]
    son_inputs = ctx["son_inputs"]
    cam_adapt_by_lv = ctx["cam_adapt_by_lv"]
    cam_eval_dinf = ctx["cam_eval_dinf"]
    cam_eval_d0 = ctx["cam_eval_d0"]
    device = ctx["device"]

    plans = {sname: build_interleaved_plan(rec_splits, sname) for sname in INTERLEAVED_SPECS}
    inter_dir = out_dir / "interleaved"
    inter_dir.mkdir(parents=True, exist_ok=True)

    all_runs: Dict[str, Dict[str, Any]] = {}
    max_frozen_delta_global = 0.0

    for bt in BASE_TYPES:
        all_runs[bt] = {}
        for s in ALL_SEEDS:
            ckpt, _, ckpt_sha = w6.resolve_ckpt_path(bt, s)
            out_seed = inter_dir / f"{bt}_seed{s}.json"
            if out_seed.is_file() and not args.force:
                sd = read_json(out_seed)
                if sd.get("ckpt_sha256") == ckpt_sha:
                    all_runs[bt][str(s)] = sd
                    print(f"[A3] Resumed {bt}-seed{s} from {out_seed}", flush=True)
                    continue

            t_seed = time.time()
            student, teacher, init_cls_sd = w6.load_student_and_teacher(ckpt, device)
            configure_clshead_mode(student)
            verifier = w6.SnapshotVerifier(student, teacher)

            eval_info = w6.extract_eval_cache(teacher, eval_recs, son_inputs, cam_eval_dinf, cam_eval_d0, device)
            eval_by_rec = eval_info["eval_by_rec"]
            adapt_son_cache = w6.extract_adapt_sonar_cache(teacher, adapt_recs, son_inputs, LOCKED_FG_OBJ_THR, device)
            tea_caches = {
                lv: w6.extract_adapt_teacher_cache(teacher, adapt_recs, cam_adapt_by_lv[lv], adapt_son_cache, device)
                for lv in ("d0", "ood_marine_snow", "ood_d5_veil")
            }

            frozen_preds = [p for rec in sorted(rec_splits.keys()) for p in w6.eval_recording_cached(student, eval_by_rec[rec], device)]
            frozen_metrics = w6.eval_subgroups(frozen_preds, subset_iids, subset_cocos)

            seed_out: Dict[str, Any] = {
                "base_type": bt,
                "seed": s,
                "ckpt_sha256": ckpt_sha,
                "frozen": frozen_metrics,
                "streams": {},
            }
            print(f"\n[A3 {bt} seed={s}] Frozen AP50={frozen_metrics['all']['AP50']*100:.2f}%", flush=True)

            for sname, plan in plans.items():
                ep_res: Dict[str, Any] = {}
                con_res: Dict[str, Any] = {}
                for arm_name, ungated in (("Ungated-TTA", True), ("DQE-Online-TTA-KD", False)):
                    res_ep = run_interleaved_stream(
                        student, init_cls_sd, verifier, rec_splits, orders["forward"], plan,
                        son_inputs, cam_adapt_by_lv, adapt_son_cache, tea_caches, eval_by_rec,
                        subset_iids, subset_cocos, device, ungated=ungated, reset_per_recording=True,
                    )
                    max_frozen_delta_global = max(max_frozen_delta_global, res_ep["max_frozen_delta"])
                    ep_res[arm_name] = res_ep

                    con_res[arm_name] = {}
                    for oname, r_order in orders.items():
                        res_ct = run_interleaved_stream(
                            student, init_cls_sd, verifier, rec_splits, r_order, plan,
                            son_inputs, cam_adapt_by_lv, adapt_son_cache, tea_caches, eval_by_rec,
                            subset_iids, subset_cocos, device, ungated=ungated, reset_per_recording=False,
                        )
                        max_frozen_delta_global = max(max_frozen_delta_global, res_ct["max_frozen_delta"])
                        con_res[arm_name][oname] = res_ct

                    d_ep = (res_ep["metrics"]["all"]["AP50"] - frozen_metrics["all"]["AP50"]) * 100.0
                    c4 = np.mean([con_res[arm_name][o]["metrics"]["all"]["AP50"] for o in orders])
                    d_c4 = (c4 - frozen_metrics["all"]["AP50"]) * 100.0
                    st_c = res_ep["subsegment_stats"]["role:clear"]
                    st_p = res_ep["subsegment_stats"]["role:poison"]
                    print(
                        f"  [A3 {sname:16s} | {arm_name:18s}] Ep={res_ep['metrics']['all']['AP50']*100:5.2f}% ({d_ep:+6.2f}pp) "
                        f"| Con4={c4*100:5.2f}% ({d_c4:+6.2f}pp) | clear_upd={st_c['n_updated']}/{st_c['n_frames']} "
                        f"poison_upd={st_p['n_updated']}/{st_p['n_frames']}",
                        flush=True,
                    )
                seed_out["streams"][sname] = {"episodic": ep_res, "continual": con_res}

            del eval_by_rec, eval_info, adapt_son_cache, tea_caches, student, teacher, verifier
            torch.cuda.empty_cache()

            all_runs[bt][str(s)] = seed_out
            write_json(out_seed, seed_out)
            print(f"  -> [A3] Saved {out_seed.name} in {time.time() - t_seed:.1f}s", flush=True)

    order_names = list(orders.keys())
    perm_names = [o for o in order_names if o != "forward"]
    summaries: Dict[str, Any] = {}
    a3_checks: Dict[str, Any] = {}

    for bt in BASE_TYPES:
        runs_bt = all_runs[bt]
        frozen_list = [runs_bt[str(s)]["frozen"] for s in ALL_SEEDS]
        bt_sum: Dict[str, Any] = {}
        for sname in INTERLEAVED_SPECS:
            ep_sum: Dict[str, Any] = {"Frozen-Base": {"subgroups": summarize_subgroups_with_ref(frozen_list, frozen_list)}}
            con_sum: Dict[str, Any] = {"per_order": {}, "mean_over_4_orders": {}, "mean_over_3_perms": {}}

            for arm_name in ("Ungated-TTA", "DQE-Online-TTA-KD"):
                ep_m = [runs_bt[str(s)]["streams"][sname]["episodic"][arm_name]["metrics"] for s in ALL_SEEDS]
                ep_sub = [runs_bt[str(s)]["streams"][sname]["episodic"][arm_name]["subsegment_stats"] for s in ALL_SEEDS]
                agg_sub: Dict[str, Any] = {}
                for bkey in ep_sub[0]:
                    agg_sub[bkey] = {
                        "n_frames": int(ep_sub[0][bkey]["n_frames"]),
                        "n_updated_mean": round(float(np.mean([x[bkey]["n_updated"] for x in ep_sub])), 2),
                        "update_rate_mean": round(float(np.mean([x[bkey]["update_rate"] for x in ep_sub])), 6),
                        "g_eff_mean": round(float(np.mean([x[bkey]["g_eff_mean"] for x in ep_sub])), 6),
                        "g_eff_max": round(float(max(x[bkey]["g_eff_max"] for x in ep_sub)), 6),
                    }
                ep_sum[arm_name] = {
                    "subgroups": summarize_subgroups_with_ref(ep_m, frozen_list),
                    "subsegment_stats": agg_sub,
                }

                con_sum["per_order"][arm_name] = {}
                for oname in order_names:
                    m_o = [runs_bt[str(s)]["streams"][sname]["continual"][arm_name][oname]["metrics"] for s in ALL_SEEDS]
                    con_sum["per_order"][arm_name][oname] = {"subgroups": summarize_subgroups_with_ref(m_o, frozen_list)}
                for label, olist in (("mean_over_4_orders", order_names), ("mean_over_3_perms", perm_names)):
                    avg_list = []
                    for s in ALL_SEEDS:
                        agg_s = {}
                        for sg in w6.SUBGROUP_NAMES:
                            agg_s[sg] = {
                                "AP50": float(np.mean([runs_bt[str(s)]["streams"][sname]["continual"][arm_name][o]["metrics"][sg]["AP50"] for o in olist])),
                                "mAP": float(np.mean([runs_bt[str(s)]["streams"][sname]["continual"][arm_name][o]["metrics"][sg]["mAP"] for o in olist])),
                            }
                        avg_list.append(agg_s)
                    con_sum[label][arm_name] = summarize_subgroups_with_ref(avg_list, frozen_list)

            # Paired diff DQE vs Ungated on episodic & continual_4ord
            dqe_ep = [runs_bt[str(s)]["streams"][sname]["episodic"]["DQE-Online-TTA-KD"]["metrics"] for s in ALL_SEEDS]
            ung_ep = [runs_bt[str(s)]["streams"][sname]["episodic"]["Ungated-TTA"]["metrics"] for s in ALL_SEEDS]
            dqe_c4 = [
                {sg: {
                    "AP50": float(np.mean([runs_bt[str(s)]["streams"][sname]["continual"]["DQE-Online-TTA-KD"][o]["metrics"][sg]["AP50"] for o in order_names])),
                    "mAP": float(np.mean([runs_bt[str(s)]["streams"][sname]["continual"]["DQE-Online-TTA-KD"][o]["metrics"][sg]["mAP"] for o in order_names])),
                } for sg in w6.SUBGROUP_NAMES}
                for s in ALL_SEEDS
            ]
            ung_c4 = [
                {sg: {
                    "AP50": float(np.mean([runs_bt[str(s)]["streams"][sname]["continual"]["Ungated-TTA"][o]["metrics"][sg]["AP50"] for o in order_names])),
                    "mAP": float(np.mean([runs_bt[str(s)]["streams"][sname]["continual"]["Ungated-TTA"][o]["metrics"][sg]["mAP"] for o in order_names])),
                } for sg in w6.SUBGROUP_NAMES}
                for s in ALL_SEEDS
            ]
            bt_sum[sname] = {
                "episodic": ep_sum,
                "continual": con_sum,
                "dqe_minus_ungated": {
                    "episodic": summarize_pair_diff(dqe_ep, ung_ep),
                    "continual_4ord": summarize_pair_diff(dqe_c4, ung_c4),
                },
            }

        scv = bt_sum["snow_clear_veil"]
        scv_dqe_ep = scv["episodic"]["DQE-Online-TTA-KD"]
        scv_dqe_c4 = scv["continual"]["mean_over_4_orders"]["DQE-Online-TTA-KD"]["all"]["delta_vs_frozen_AP50"]
        scv_adv_ep = scv["dqe_minus_ungated"]["episodic"]["all"]["delta_AP50_pp"]
        scv_adv_c4 = scv["dqe_minus_ungated"]["continual_4ord"]["all"]["delta_AP50_pp"]
        poison_upd = scv_dqe_ep["subsegment_stats"]["role:poison"]["n_updated_mean"]
        a3_checks[bt] = {
            "snow_clear_veil_poison_updated_mean": poison_upd,
            "snow_clear_veil_ep_delta_pp": scv_dqe_ep["subgroups"]["all"]["delta_vs_frozen_AP50"]["mean_pp"],
            "snow_clear_veil_ep_ci95": [
                scv_dqe_ep["subgroups"]["all"]["delta_vs_frozen_AP50"]["ci95_low_pp"],
                scv_dqe_ep["subgroups"]["all"]["delta_vs_frozen_AP50"]["ci95_high_pp"],
            ],
            "snow_clear_veil_con4_delta_pp": scv_dqe_c4["mean_pp"],
            "snow_clear_veil_con4_ci95": [scv_dqe_c4["ci95_low_pp"], scv_dqe_c4["ci95_high_pp"]],
            "dqe_minus_ungated_ep_pp": scv_adv_ep["mean_pp"],
            "dqe_minus_ungated_ep_ci95": [scv_adv_ep["ci95_low_pp"], scv_adv_ep["ci95_high_pp"]],
            "dqe_minus_ungated_con4_pp": scv_adv_c4["mean_pp"],
            "dqe_minus_ungated_con4_ci95": [scv_adv_c4["ci95_low_pp"], scv_adv_c4["ci95_high_pp"]],
            "passed": (
                poison_upd == 0.0
                and scv_dqe_ep["subgroups"]["all"]["delta_vs_frozen_AP50"]["ci95_low_pp"] > 0.0
                and scv_dqe_c4["ci95_low_pp"] > 0.0
                and scv_adv_ep["ci95_low_pp"] > 0.0
                and scv_adv_c4["ci95_low_pp"] > 0.0
            ),
        }
        summaries[bt] = bt_sum

    out = {
        "task": "A3_interleaved",
        "protocol": "UXO-Wave6A-Interleaved-Streams",
        "deterministic": True,
        "test_content_read": False,
        "new_test_read": False,
        "max_frozen_delta": max_frozen_delta_global,
        "summaries": summaries,
        "criterion_A3": {**a3_checks, "passed": all(v["passed"] for v in a3_checks.values())},
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    write_json(out_dir / "wave6a_interleaved.json", out)
    print(f"\n[A3 DONE] Elapsed {time.time() - t0:.1f}s | A3 passed={out['criterion_A3']['passed']}", flush=True)
    return out


def run_task_budget_sweep(args: argparse.Namespace, ctx: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """A4: Clear frame budget sensitivity K in {1, 3, 5, 10, 15, all} (last_k 8 seeds, first_k seed 0-2)."""
    t0 = time.time()
    splits = ctx["splits"]
    rec_splits = splits["rec_splits"]
    adapt_recs = splits["adapt_recs"]
    eval_recs = splits["eval_recs"]
    subset_iids = splits["subset_iids"]
    subset_cocos = splits["subset_cocos"]
    orders = splits["continual_orders"]
    son_inputs = ctx["son_inputs"]
    cam_d0 = ctx["cam_adapt_by_lv"]["d0"]
    cam_eval_dinf = ctx["cam_eval_dinf"]
    cam_eval_d0 = ctx["cam_eval_d0"]
    device = ctx["device"]

    bud_dir = out_dir / "budget"
    bud_dir.mkdir(parents=True, exist_ok=True)
    all_runs: Dict[str, Dict[str, Any]] = {}
    max_frozen_delta_global = 0.0

    for bt in BASE_TYPES:
        all_runs[bt] = {}
        for s in ALL_SEEDS:
            ckpt, _, ckpt_sha = w6.resolve_ckpt_path(bt, s)
            out_seed = bud_dir / f"{bt}_seed{s}.json"
            if out_seed.is_file() and not args.force:
                sd = read_json(out_seed)
                if sd.get("ckpt_sha256") == ckpt_sha:
                    all_runs[bt][str(s)] = sd
                    print(f"[A4] Resumed {bt}-seed{s} from {out_seed}", flush=True)
                    continue

            t_seed = time.time()
            student, teacher, init_cls_sd = w6.load_student_and_teacher(ckpt, device)
            configure_clshead_mode(student)
            verifier = w6.SnapshotVerifier(student, teacher)

            eval_info = w6.extract_eval_cache(teacher, eval_recs, son_inputs, cam_eval_dinf, cam_eval_d0, device)
            eval_by_rec = eval_info["eval_by_rec"]
            adapt_son_cache = w6.extract_adapt_sonar_cache(teacher, adapt_recs, son_inputs, LOCKED_FG_OBJ_THR, device)
            tea_cache = w6.extract_adapt_teacher_cache(teacher, adapt_recs, cam_d0, adapt_son_cache, device)

            frozen_preds_by_rec = compute_frozen_preds_by_rec(student, init_cls_sd, eval_by_rec, sorted(rec_splits.keys()), device)
            frozen_all_preds = [p for rec in sorted(rec_splits.keys()) for p in frozen_preds_by_rec[rec]]
            frozen_metrics = w6.eval_subgroups(frozen_all_preds, subset_iids, subset_cocos)

            modes_to_run = ["last_k", "first_k"] if s in REUSE_SEEDS else ["last_k"]
            seed_out: Dict[str, Any] = {
                "base_type": bt,
                "seed": s,
                "ckpt_sha256": ckpt_sha,
                "frozen": frozen_metrics,
                "modes": {},
            }

            print(f"\n[A4 {bt} seed={s}] Frozen AP50={frozen_metrics['all']['AP50']*100:.2f}%", flush=True)
            for slice_mode in modes_to_run:
                seed_out["modes"][slice_mode] = {}
                for k_val in BUDGET_KS:
                    sliced_splits: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
                    for rec, (ad_r, ev_r) in rec_splits.items():
                        if k_val == "all":
                            sub_ad = ad_r
                        elif slice_mode == "last_k":
                            sub_ad = ad_r[-int(k_val):]
                        else:
                            sub_ad = ad_r[: int(k_val)]
                        sliced_splits[rec] = (sub_ad, ev_r)

                    res_k = run_convcls_stream_optimized(
                        student, init_cls_sd, verifier, sliced_splits, orders["forward"],
                        son_inputs, cam_d0, adapt_son_cache, tea_cache,
                        eval_by_rec, frozen_preds_by_rec, frozen_metrics, subset_iids, subset_cocos, device,
                        reset_per_recording=True, ungated=False,
                        gate_thr=LOCKED_GATE_THR, anchor_lambda=LOCKED_ANCHOR_LAMBDA, lr=LOCKED_LR, tau_z=LOCKED_TAU_Z,
                    )
                    max_frozen_delta_global = max(max_frozen_delta_global, res_k["max_frozen_delta"])
                    seed_out["modes"][slice_mode][str(k_val)] = res_k
                    if slice_mode == "last_k":
                        d_all = (res_k["metrics"]["all"]["AP50"] - frozen_metrics["all"]["AP50"]) * 100.0
                        print(
                            f"  [A4 last_k K={str(k_val):>3s}] all={res_k['metrics']['all']['AP50']*100:5.2f}% ({d_all:+6.2f}pp) "
                            f"upd={res_k['adapt_stats']['n_updated']}/{res_k['adapt_stats']['n_adapt_frames']}",
                            flush=True,
                        )

            del eval_by_rec, eval_info, adapt_son_cache, tea_cache, student, teacher, verifier
            torch.cuda.empty_cache()

            all_runs[bt][str(s)] = seed_out
            write_json(out_seed, seed_out)
            print(f"  -> [A4] Saved {out_seed.name} in {time.time() - t_seed:.1f}s", flush=True)

    summaries: Dict[str, Any] = {}
    a4_checks: Dict[str, Any] = {}
    for bt in BASE_TYPES:
        runs_bt = all_runs[bt]
        bt_sum: Dict[str, Any] = {}
        for slice_mode, seed_list in (("last_k", ALL_SEEDS), ("first_k", REUSE_SEEDS)):
            frozen_list = [runs_bt[str(s)]["frozen"] for s in seed_list]
            all_k_list = [runs_bt[str(s)]["modes"][slice_mode]["all"]["metrics"] for s in seed_list]
            full_gain_pp = float(np.mean([(a["all"]["AP50"] - f["all"]["AP50"]) * 100.0 for a, f in zip(all_k_list, frozen_list)]))
            mode_sum: Dict[str, Any] = {"0": {"subgroups": summarize_subgroups_with_ref(frozen_list, frozen_list), "recovery_pct_of_all": 0.0}}
            for k_val in BUDGET_KS:
                ks = str(k_val)
                k_list = [runs_bt[str(s)]["modes"][slice_mode][ks]["metrics"] for s in seed_list]
                st_list = [runs_bt[str(s)]["modes"][slice_mode][ks]["adapt_stats"] for s in seed_list]
                sg_sum = summarize_subgroups_with_ref(k_list, frozen_list)
                d_mean = sg_sum["all"]["delta_vs_frozen_AP50"]["mean_pp"]
                rec_pct = (d_mean / full_gain_pp * 100.0) if abs(full_gain_pp) > 1e-9 else 0.0
                mode_sum[ks] = {
                    "subgroups": sg_sum,
                    "recovery_pct_of_all": round(rec_pct, 2),
                    "adapt_stats": {
                        "n_adapt_frames_total": int(st_list[0]["n_adapt_frames"]),
                        "n_updated_mean": round(float(np.mean([x["n_updated"] for x in st_list])), 2),
                        "g_eff_mean": round(float(np.mean([x["g_eff_mean"] for x in st_list])), 6),
                    },
                }
            bt_sum[slice_mode] = mode_sum

        lk = bt_sum["last_k"]
        rec_by_k = {str(k): lk[str(k)]["recovery_pct_of_all"] for k in (1, 3, 5, 10, 15)}
        min_k_ge60 = min((int(k) for k in (1, 3, 5, 10, 15) if rec_by_k[str(k)] >= 60.0), default=None)
        a4_checks[bt] = {
            "last_k_recovery_pct": rec_by_k,
            "k10_recovery_pct": rec_by_k["10"],
            "min_k_ge_60pct": min_k_ge60,
            "passed": min_k_ge60 is not None and min_k_ge60 <= 10,
        }
        summaries[bt] = bt_sum

    out = {
        "task": "A4_budget_sweep",
        "protocol": "UXO-Wave6A-Budget-Sweep",
        "deterministic": True,
        "test_content_read": False,
        "new_test_read": False,
        "max_frozen_delta": max_frozen_delta_global,
        "summaries": summaries,
        "criterion_A4": {**a4_checks, "passed": all(v["passed"] for v in a4_checks.values())},
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    write_json(out_dir / "wave6a_budget_sweep.json", out)
    print(f"\n[A4 DONE] Elapsed {time.time() - t0:.1f}s | A4 passed={out['criterion_A4']['passed']}", flush=True)
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Wave 6A: 8-Seed Statistical Hardening & Ablations on Val1531")
    ap.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["preflight", "expand8", "unimodal-tta", "interleaved", "budget-sweep", "verdict", "all"],
    )
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def build_gate_verdict(out_dir: Path, elapsed_seconds: Optional[float] = None) -> Dict[str, Any]:
    exp = read_json(out_dir / "wave6a_8seed_summary.json")
    uni = read_json(out_dir / "wave6a_unimodal_tta.json")
    itv = read_json(out_dir / "wave6a_interleaved.json")
    bud = read_json(out_dir / "wave6a_budget_sweep.json")
    criteria = {
        "A1_expand8": exp["criterion_A1"],
        "A2_unimodal_tta": uni["criterion_A2"],
        "A3_interleaved": itv["criterion_A3"],
        "A4_budget_sweep": bud["criterion_A4"],
    }
    all_ok = all(v["passed"] for v in criteria.values())
    max_frozen_delta = max(
        float(exp.get("max_frozen_delta", 0.0)),
        float(uni.get("max_frozen_delta", 0.0)),
        float(itv.get("max_frozen_delta", 0.0)),
        float(bud.get("max_frozen_delta", 0.0)),
    )
    verdict = {
        "protocol": "UXO-Wave6A-8Seed-And-Ablations",
        "plan_doc": "experiment/plans/2026_12_18/step3_wave6a_8seed_and_ablations.md",
        "deterministic": True,
        "test_content_read": False,
        "new_test_read": False,
        "max_frozen_delta_global": max_frozen_delta,
        "locked_hyperparams": {
            "lr": LOCKED_LR,
            "anchor_lambda": LOCKED_ANCHOR_LAMBDA,
            "gate_thr": LOCKED_GATE_THR,
            "fg_obj_thr": LOCKED_FG_OBJ_THR,
            "tau_z": LOCKED_TAU_Z,
            "self_pl_thr": LOCKED_SELF_PL_THR,
        },
        "criteria": criteria,
        "all_passed": all_ok,
        "verdict": "PASS_READY_FOR_STEP_B_AND_C" if all_ok else "STOP_DIAGNOSTIC_REQUIRED",
        "elapsed_seconds": elapsed_seconds,
    }
    write_json(out_dir / "wave6a_gate_verdict.json", verdict)
    return verdict


def main() -> None:
    os.environ["UXO_DETERMINISTIC"] = "1"
    set_seed(0)
    deterministic = enable_determinism()
    assert deterministic
    device = torch.device("cuda")

    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "preflight":
        run_preflight(args)
        return
    if args.task == "verdict":
        verdict = build_gate_verdict(out_dir)
        print("\n=== Wave 6A Section 5 Gate Verdict ===", flush=True)
        print(json.dumps(verdict, indent=2, ensure_ascii=False), flush=True)
        return

    t_all = time.time()
    if args.task == "all":
        run_preflight(args)

    need_levels = ("d0",) if args.task in ("unimodal-tta", "budget-sweep") else ("d0", "ood_marine_snow", "ood_d5_veil")
    ctx = build_shared_context(device, levels=need_levels)

    if args.task in ("expand8", "all"):
        run_task_expand8(args, ctx, out_dir)
    if args.task in ("unimodal-tta", "all"):
        run_task_unimodal(args, ctx, out_dir)
    if args.task in ("interleaved", "all"):
        run_task_interleaved(args, ctx, out_dir)
    if args.task in ("budget-sweep", "all"):
        run_task_budget_sweep(args, ctx, out_dir)

    if args.task == "all":
        verdict = build_gate_verdict(out_dir, elapsed_seconds=round(time.time() - t_all, 2))
        print("\n=== Wave 6A Section 5 Gate Verdict ===", flush=True)
        print(json.dumps(verdict, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
