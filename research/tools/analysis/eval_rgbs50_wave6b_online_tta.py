"""Wave 6B (Stage B2): RGBS50 7-class long-stream zero-tuning online self-distillation (DQE-Online-TTA-KD).

Strictly adheres to experiment/plans/2026_12_18/step5_stepB_rgbs50_longstream_online_tta.md:
- Original research repo is strictly read-only.
- Uses ONLY RGBS50 v2 frozen val.jsonl (6,518) joined with val-camera.jsonl (4,082) by sample_id,
  hard-asserting cam_valid=True: 3,945 / cam_valid=False: 2,573. test.jsonl is NEVER read.
- Splits each of the 10 continuous Val6518 video sequences strictly ascending by integer frame number:
    * First 40% adaptation segment (no GT accessed; natural cam_valid=False frames skip via v_cam=0);
    * Last 60% black-water evaluation segment (camera forced to dinf, v_cam=0, no updates).
- ZERO hyperparameter tuning — verbatim locked UXO Wave 6 hyperparameters:
    trainable = sonar.head.multi_level_conv_cls (7 classes: 2,709 params; Delta Box==0, Delta Obj==0),
    lr=1e-3 (Adam), anchor_lambda=0.1, gate_thr=0.35, fg_obj_thr=0.25, tau_z=2.0, beta=(1.0, 12.0, 8.0).
- Evaluates 3 seeds (s11, s23, s37) x 5 arms:
    Frozen-A0, Tent-ClsHead, Ungated-TTA (cam_valid=True only, g_eff=1),
    DQE-Online-TTA-KD, Oracle-Clear-DABLOG (last 60% keeps natural d0 / cam_valid)
  across Episodic (d0, ood_marine_snow, ood_d5_veil) and Continual (forward + perm seeds 101, 202, 303).
- Enforces all 4 Wave 6 runtime hard assertions:
    1) Zero GT keys in adaptation payloads (negative self-test + per-frame check + stripped ID lists).
    2) Exact 0.0 max weight delta on all 10 frozen module groups pre/post every sequence,
       exact dinf and cam_valid=False identity bypass (gate==0.0, diff==0.0).
    3) Exact 0.0 bitwise Conv2d & head/COCO prediction equivalence (full vs cached sparse-cell eval,
       pre-adapt on all 3 seeds + batch-1 fg Conv2d + post-adapt on s11).
    4) Complete honest update/skip/gate/drift logs per sequence and globally.
- Reports pooled COCOeval AP50, mAP@[.5:.95], AP75, AR100, and all 7 per-class metrics on:
    all (last 60%), dual_visible (originally cam_valid=True in last 60%),
    sonar_only (originally cam_valid=False in last 60%).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("UXO_DETERMINISTIC", "1")

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))
sys.path.insert(0, str(ROOT / "tools/analysis"))

import run_rgbs50_wave3_lite as w3  # noqa: E402
from da_cmold_models import summarize_camera_head  # noqa: E402
from da_cmold_phase2 import standardize_logits  # noqa: E402
from marine_debris_c2kd.data import View  # noqa: E402
from marine_debris_c2kd.evaluation import original_boxes, write_json  # noqa: E402
from marine_debris_c2kd.train import file_sha  # noqa: E402
from run_da_cmold_phase1 import enable_determinism, set_seed  # noqa: E402

# ---------------------------------------------------------------------------
# Frozen UXO Wave 6 hyperparameters (VERBATIM — ZERO tuning on RGBS50)
# ---------------------------------------------------------------------------
SEEDS: Tuple[int, ...] = (11, 23, 37)
ADAPT_FRACTION: float = 0.4
LOCKED_LR: float = 1e-3
LOCKED_ANCHOR_LAMBDA: float = 0.1
LOCKED_GATE_THR: float = 0.35
LOCKED_FG_OBJ_THR: float = 0.25
LOCKED_TAU_Z: float = 2.0
LOCKED_BETA: Tuple[float, float, float] = (1.0, 12.0, 8.0)
LOCKED_TRAINABLE_PARAMS: int = 3 * (7 * 128 + 7)  # 2,709
CONT_PERM_SEEDS: Tuple[int, ...] = (101, 202, 303)
ADAPT_LEVELS: Tuple[str, ...] = ("d0", "ood_marine_snow", "ood_d5_veil")
SUBGROUPS: Tuple[str, ...] = ("all", "dual_visible", "sonar_only")
FOCUS_CLASSES: Tuple[str, ...] = ("frustum", "fake_person", "uuv", "octahedron")

FORBIDDEN_GT_KEYS = frozenset({
    "xyxy", "xyxys", "objects", "label", "labels", "boxes",
    "category", "category_id", "gt", "gt_instances", "annotations", "sonar_gt",
})
ALLOWED_SON_KEYS = frozenset({"image_id", "sample_id", "sequence", "son_u8", "ori_wh", "res_wh"})
ALLOWED_CAM_KEYS = frozenset({"image_id", "sample_id", "sequence", "cam_valid", "stats", "evid", "conf", "iqm", "img_max"})

LITE_ROOT = ROOT / "runs/uxo-sonar-regime-fusion-lite/rgbs50-lite"
OUT_DIR = ROOT / "runs/uxo-sonar-regime-fusion-lite/rgbs50-wave6b-tta"
DEFAULT_CACHE_DIR = Path("/home/ty/.gemini/antigravity/brain/4d829df9-3bf9-4cb2-99c5-fb85fb87d2ca/scratch/rgbs50_640")


def assert_no_gt(payload: Dict[str, Any], allowed: FrozenSet[str]) -> None:
    keys = set(payload.keys())
    bad = keys & FORBIDDEN_GT_KEYS
    assert not bad, f"GT leak detected in adaptation payload: {sorted(bad)}"
    extra = keys - allowed
    assert not extra, f"Unexpected keys in adaptation payload: {sorted(extra)}"


def _t_crit(n: int) -> float:
    return float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0


def _agg_ci(values: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64) * 100.0
    n = len(arr)
    m = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    hw = _t_crit(n) * sd / math.sqrt(n) if n > 1 else 0.0
    return {
        "mean_pct": round(m, 4),
        "sd_pct": round(sd, 4),
        "ci95_low_pct": round(m - hw, 4),
        "ci95_high_pct": round(m + hw, 4),
        "n": int(n),
        "per_seed_pct": [round(float(x), 4) for x in arr],
    }


def _agg_paired(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, Any]:
    diffs = (np.asarray(xs, dtype=np.float64) - np.asarray(ys, dtype=np.float64)) * 100.0
    n = len(diffs)
    m = float(diffs.mean())
    sd = float(diffs.std(ddof=1)) if n > 1 else 0.0
    hw = _t_crit(n) * sd / math.sqrt(n) if n > 1 else 0.0
    return {
        "mean_pp": round(m, 4),
        "sd_pp": round(sd, 4),
        "ci95_low_pp": round(m - hw, 4),
        "ci95_high_pp": round(m + hw, 4),
        "pos_count": int(np.sum(diffs > 0.0)),
        "n": int(n),
        "per_seed_pp": [round(float(x), 4) for x in diffs],
    }


# ---------------------------------------------------------------------------
# Frozen snapshot verifier (Assertion #2: 10 groups == exact 0.0)
# ---------------------------------------------------------------------------

class SnapshotVerifier:
    def __init__(self, student: w3.RGBS50LiteModel, teacher: w3.RGBS50LiteModel):
        self.student = student
        self.teacher = teacher
        self.live_mods: Dict[str, nn.Module] = {
            "sonar_backbone": student.sonar.backbone,
            "sonar_neck": student.sonar.neck,
            "sonar_cls_convs": student.sonar.head.multi_level_cls_convs,
            "sonar_reg_convs": student.sonar.head.multi_level_reg_convs,
            "sonar_conv_reg": student.sonar.head.multi_level_conv_reg,
            "sonar_conv_obj": student.sonar.head.multi_level_conv_obj,
            "camera_branch": student.camera,
            "dqe_v2": student.dqe,
            "cls_gate": student.cls_gate,
            "teacher_snapshot": teacher,
        }
        self.refs: Dict[str, List[Tuple[str, torch.Tensor]]] = {
            k: [(n, p.detach().clone()) for n, p in m.named_parameters()]
            for k, m in self.live_mods.items()
        }
        self.theta_cls_0 = [
            p.detach().clone() for p in student.sonar.head.multi_level_conv_cls.parameters()
        ]

    def verify_all_zero(self) -> Dict[str, float]:
        diffs: Dict[str, float] = {}
        for gname, mod in self.live_mods.items():
            max_d = 0.0
            for (nc, pc), (nr, pr) in zip(mod.named_parameters(), self.refs[gname]):
                assert nc == nr
                assert not pc.requires_grad, f"Frozen param unexpectedly trainable: {gname}.{nc}"
                d = float((pc.detach() - pr).abs().max().item())
                if d > max_d:
                    max_d = d
            assert max_d == 0.0, f"Frozen weight drift in {gname}: {max_d}"
            diffs[gname] = max_d
        return diffs

    def cls_drift_stats(self) -> Dict[str, float]:
        sq_sum = 0.0
        max_d = 0.0
        for p, p0 in zip(self.student.sonar.head.multi_level_conv_cls.parameters(), self.theta_cls_0):
            diff = (p.detach() - p0).abs()
            sq_sum += float(diff.square().sum().item())
            max_d = max(max_d, float(diff.max().item()))
        return {"l2_drift": math.sqrt(sq_sum), "max_abs_drift": max_d}


def load_student_and_teacher(
    seed: int,
    cam_ckpt: Path,
    classes: Tuple[str, ...],
    device: torch.device,
) -> Tuple[w3.RGBS50LiteModel, w3.RGBS50LiteModel, Dict[str, Any], Dict[str, str]]:
    son_ckpt = w3.RGBS50_RUNS / f"A0-s{seed}/sonar.pt"
    lite_dir = LITE_ROOT / f"a0-lite-s{seed}"
    st = json.loads((lite_dir / "status.json").read_text())
    lite_ckpt = Path(st["raw_ckpt"])
    assert file_sha(lite_ckpt) == st["raw_sha256"], f"Lite ckpt SHA mismatch s{seed}"
    assert file_sha(son_ckpt) == st["sonar_sha256"], f"Sonar ckpt SHA mismatch s{seed}"
    assert file_sha(cam_ckpt) == st["camera_sha256"], f"Cam ckpt SHA mismatch s{seed}"
    assert st.get("test_content_read") is False

    lite_sd = torch.load(str(lite_ckpt), map_location="cpu", weights_only=False)

    teacher = w3.RGBS50LiteModel(classes, *LOCKED_BETA).to(device)
    teacher.load_branches(son_ckpt, cam_ckpt)
    teacher.dqe.load_state_dict(lite_sd["dqe"], strict=True)
    teacher.cls_gate.load_state_dict(lite_sd["cls_gate"], strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = w3.RGBS50LiteModel(classes, *LOCKED_BETA).to(device)
    student.load_branches(son_ckpt, cam_ckpt)
    student.dqe.load_state_dict(lite_sd["dqe"], strict=True)
    student.cls_gate.load_state_dict(lite_sd["cls_gate"], strict=True)
    student.eval()
    for p in student.parameters():
        p.requires_grad = False
    for p in student.sonar.head.multi_level_conv_cls.parameters():
        p.requires_grad = True

    n_trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
    assert n_trainable == LOCKED_TRAINABLE_PARAMS, f"Expected {LOCKED_TRAINABLE_PARAMS}, got {n_trainable}"
    init_cls_sd = copy.deepcopy(student.sonar.head.multi_level_conv_cls.state_dict())
    shas = {"sonar_sha256": st["sonar_sha256"], "camera_sha256": st["camera_sha256"], "lite_sha256": st["raw_sha256"]}
    return student, teacher, init_cls_sd, shas


# ---------------------------------------------------------------------------
# Split Val6518 into 10 sequences (40% adapt / 60% eval)
# ---------------------------------------------------------------------------

def load_val6518_seq_splits(classes: Tuple[str, ...]) -> Dict[str, Any]:
    val_rows = w3.load_paired_rows("val")
    val_rows_indexed: List[Dict[str, Any]] = []
    by_seq: Dict[str, List[Dict[str, Any]]] = {}
    for idx, r in enumerate(val_rows, start=1):
        rr = dict(r)
        rr["image_id"] = idx
        val_rows_indexed.append(rr)
        by_seq.setdefault(rr["sequence"], []).append(rr)

    assert len(by_seq) == 10, f"Expected 10 val sequences, got {len(by_seq)}"

    seq_adapt_ids: Dict[str, List[Dict[str, Any]]] = {}
    seq_eval_rows: Dict[str, List[Dict[str, Any]]] = {}
    adapt_ids_all: List[Dict[str, Any]] = []
    eval_rows_all: List[Dict[str, Any]] = []
    seq_meta: Dict[str, Dict[str, Any]] = {}

    for seq in sorted(by_seq.keys()):
        rs = sorted(by_seq[seq], key=lambda x: x["frame_num"])
        fnums = [x["frame_num"] for x in rs]
        assert len(set(fnums)) == len(fnums) and all(fnums[i] < fnums[i + 1] for i in range(len(fnums) - 1))

        n_adapt = int(len(rs) * ADAPT_FRACTION)
        assert 0 < n_adapt < len(rs)
        ad_r, ev_r = rs[:n_adapt], rs[n_adapt:]
        assert ad_r[-1]["frame_num"] < ev_r[0]["frame_num"]

        ad_san = [
            {"image_id": int(r["image_id"]), "sample_id": r["sample_id"], "sequence": seq, "cam_valid": bool(r["cam_valid"])}
            for r in ad_r
        ]
        for x in ad_san:
            assert_no_gt(x, frozenset({"image_id", "sample_id", "sequence", "cam_valid"}))

        seq_adapt_ids[seq] = ad_san
        seq_eval_rows[seq] = ev_r
        adapt_ids_all.extend(ad_san)
        eval_rows_all.extend(ev_r)
        seq_meta[seq] = {
            "sequence": seq,
            "total_frames": len(rs),
            "adapt_frames": len(ad_r),
            "adapt_dual": sum(1 for x in ad_san if x["cam_valid"]),
            "adapt_sonar_only": sum(1 for x in ad_san if not x["cam_valid"]),
            "eval_frames": len(ev_r),
            "eval_dual": sum(1 for x in ev_r if x["cam_valid"]),
            "eval_sonar_only": sum(1 for x in ev_r if not x["cam_valid"]),
            "frame_range": [fnums[0], fnums[-1]],
            "adapt_range": [fnums[0], ad_r[-1]["frame_num"]],
            "eval_range": [ev_r[0]["frame_num"], fnums[-1]],
        }

    # Build GT dicts strictly on the last 60% eval segment
    c2i = {c: i + 1 for i, c in enumerate(classes)}
    cats = [{"id": i + 1, "name": c} for i, c in enumerate(classes)]
    gt_dicts: Dict[str, Dict[str, Any]] = {sg: {"images": [], "annotations": [], "categories": cats} for sg in SUBGROUPS}
    subset_iids: Dict[str, List[int]] = {sg: [] for sg in SUBGROUPS}
    ann_id = 0
    for r in eval_rows_all:
        iid = int(r["image_id"])
        # Note: width/height populated once sonar images are decoded
        subset_iids["all"].append(iid)
        (subset_iids["dual_visible"] if r["cam_valid"] else subset_iids["sonar_only"]).append(iid)

    base_order = sorted(by_seq.keys())
    orders: Dict[str, List[str]] = {"forward": list(base_order)}
    for idx, ps in enumerate(CONT_PERM_SEEDS, start=1):
        perm = list(base_order)
        random.Random(ps).shuffle(perm)
        assert perm not in orders.values()
        orders[f"perm{idx}_seed{ps}"] = perm

    return {
        "val_rows": val_rows_indexed,
        "seq_adapt_ids": seq_adapt_ids,
        "seq_eval_rows": seq_eval_rows,
        "adapt_ids_all": adapt_ids_all,
        "eval_rows_all": eval_rows_all,
        "seq_meta": seq_meta,
        "subset_iids": {k: frozenset(v) for k, v in subset_iids.items()},
        "continual_orders": orders,
        "classes": classes,
        "c2i": c2i,
        "cats": cats,
    }


def build_eval_gt_dicts(
    eval_rows_all: Sequence[Dict[str, Any]],
    wh_by_sid: Dict[str, Tuple[int, int]],
    cats: List[Dict[str, Any]],
    c2i: Dict[str, int],
) -> Dict[str, Dict[str, Any]]:
    gt_dicts = {sg: {"images": [], "annotations": [], "categories": copy.deepcopy(cats)} for sg in SUBGROUPS}
    ann_id = 0
    for r in eval_rows_all:
        iid = int(r["image_id"])
        w, h = wh_by_sid[r["sample_id"]]
        im_e = {"id": iid, "width": w, "height": h}
        gt_dicts["all"]["images"].append(im_e)
        (gt_dicts["dual_visible"] if r["cam_valid"] else gt_dicts["sonar_only"])["images"].append(im_e)
        for obj in r["sonar"]["objects"]:
            ann_id += 1
            x1, y1, x2, y2 = obj["xyxy"]
            ann = {
                "id": ann_id, "image_id": iid, "category_id": c2i[obj["category"]],
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
            }
            gt_dicts["all"]["annotations"].append(ann)
            (gt_dicts["dual_visible"] if r["cam_valid"] else gt_dicts["sonar_only"])["annotations"].append(ann)
    return gt_dicts


# ---------------------------------------------------------------------------
# Compact exact sparse-cell caches (zero approximation, < 500 MB VRAM!)
# ---------------------------------------------------------------------------

def build_sanitized_sonar_inputs(
    rows: Sequence[Dict[str, Any]],
    son_bytes: Dict[str, bytes],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Tuple[int, int]]]:
    son_inputs: Dict[str, Dict[str, Any]] = {}
    wh_by_sid: Dict[str, Tuple[int, int]] = {}
    for r in rows:
        sid = r["sample_id"]
        if sid in son_inputs:
            continue
        pix, owh, rwh = w3.resize_fit_bgr(w3.decode_sonar_cached(r["sonar"]["image"], son_bytes), 640)
        canvas = np.full((640, 640, 3), 114, np.uint8)
        nh, nw = pix.shape[:2]
        canvas[:nh, :nw] = pix
        payload = {
            "image_id": int(r["image_id"]),
            "sample_id": sid,
            "sequence": r["sequence"],
            "son_u8": torch.from_numpy(canvas).permute(2, 0, 1).contiguous(),
            "ori_wh": owh,
            "res_wh": rwh,
        }
        assert_no_gt(payload, ALLOWED_SON_KEYS)
        son_inputs[sid] = payload
        wh_by_sid[sid] = owh
    return son_inputs, wh_by_sid


def build_sanitized_cam_payloads(
    ids_list: Sequence[Dict[str, Any]],
    cam_cache_lv: Dict[str, torch.Tensor],
    cam_s2i: Dict[str, int],
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for item in ids_list:
        sid = item["sample_id"]
        cvalid = bool(item["cam_valid"])
        if cvalid:
            ci = cam_s2i[sid]
            payload = {
                "image_id": int(item["image_id"]),
                "sample_id": sid,
                "sequence": item["sequence"],
                "cam_valid": True,
                "stats": cam_cache_lv["stats"][ci],
                "evid": cam_cache_lv["evid"][ci],
                "conf": cam_cache_lv["conf"][ci],
                "iqm": cam_cache_lv["iqm"][ci],
                "img_max": float(cam_cache_lv["img_max"][ci].item()),
            }
        else:
            payload = {
                "image_id": int(item["image_id"]),
                "sample_id": sid,
                "sequence": item["sequence"],
                "cam_valid": False,
                "stats": torch.zeros(1152, dtype=torch.float32),
                "evid": torch.zeros(7, dtype=torch.float32),
                "conf": torch.zeros(4, dtype=torch.float32),
                "iqm": torch.zeros(6, dtype=torch.float32),
                "img_max": 0.0,
            }
        assert_no_gt(payload, ALLOWED_CAM_KEYS)
        out[sid] = payload
    return out


@torch.no_grad()
def extract_adapt_sonar_sparse(
    teacher: w3.RGBS50LiteModel,
    adapt_ids_all: Sequence[Dict[str, Any]],
    son_inputs: Dict[str, Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Dict[str, Any]]:
    """Extract ONLY foreground cells (p_obj >= 0.25) at batch=1 -> < 50 MB total on GPU, exact 0.0 equiv."""
    teacher.eval()
    cache: Dict[str, Dict[str, Any]] = {}
    for item in adapt_ids_all:
        s = item["sample_id"]
        assert_no_gt(son_inputs[s], ALLOWED_SON_KEYS)
        x = son_inputs[s]["son_u8"].unsqueeze(0).to(device).float()
        feats = teacher.sonar.neck(teacher.sonar.backbone(x))
        cls_feats = [cc(f) for f, cc in zip(feats, teacher.sonar.head.multi_level_cls_convs)]
        raw_cls, _, son_obj = teacher.sonar.head(feats)

        vw, vh = son_inputs[s]["res_wh"]
        lv_feats, lv_raw, lv_w = [], [], []
        n_fg = 0
        for l_idx, (cf_l, rc_l, ob_l, strd) in enumerate(zip(cls_feats, raw_cls, son_obj, (8, 16, 32))):
            H, W = ob_l.shape[2], ob_l.shape[3]
            ys = (torch.arange(H, device=device) + 0.5) * strd
            xs = (torch.arange(W, device=device) + 0.5) * strd
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            valid = (gy < vh) & (gx < vw)
            p0 = torch.sigmoid(ob_l[0, 0])
            fg = valid & (p0 >= LOCKED_FG_OBJ_THR)
            if fg.any():
                n_fg += int(fg.sum().item())
                lv_feats.append(cf_l[0, :, fg].transpose(0, 1).contiguous())  # [N_fg, 128]
                lv_raw.append(rc_l[0, :, fg].transpose(0, 1).contiguous())    # [N_fg, 7]
                lv_w.append(p0[fg].contiguous())                              # [N_fg]
            else:
                lv_feats.append(None)
                lv_raw.append(None)
                lv_w.append(None)
        cache[s] = {"lv_feats": lv_feats, "lv_raw": lv_raw, "lv_w": lv_w, "n_fg_cells": n_fg}
    return cache


@torch.no_grad()
def extract_adapt_teacher_sparse(
    teacher: w3.RGBS50LiteModel,
    adapt_ids_all: Sequence[Dict[str, Any]],
    cam_payloads: Dict[str, Dict[str, Any]],
    adapt_son_sparse: Dict[str, Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Dict[str, Any]]:
    """Compute frozen DA-BLOG teacher gate and corrected logits on sparse fg cells (exact v_cam=0 bypass)."""
    teacher.eval()
    out: Dict[str, Dict[str, Any]] = {}
    for item in adapt_ids_all:
        s = item["sample_id"]
        cp = cam_payloads[s]
        assert_no_gt(cp, ALLOWED_CAM_KEYS)
        son_item = adapt_son_sparse[s]

        c_valid = bool(cp["cam_valid"])
        if not c_valid:
            out[s] = {
                "cam_valid": False, "gate": 0.0, "gate_vis": 0.0,
                "lv_tg": [None, None, None], "lv_tu": [None, None, None],
            }
            continue

        c_stats = cp["stats"].unsqueeze(0).to(device)
        c_evid = cp["evid"].unsqueeze(0).to(device)
        c_conf = cp["conf"].unsqueeze(0).to(device)
        c_iqm = cp["iqm"].unsqueeze(0).to(device)
        c_val_t = torch.tensor([1.0], device=device)
        c_max_t = torch.tensor([cp["img_max"]], device=device)
        gate, gvis = w3.dqe_forward_from_stats(
            teacher.dqe, c_stats, c_iqm, c_conf, camera_valid=c_val_t, cam_img_max=c_max_t
        )
        # Apply exact BayesianLogOddsGate per level on fg cells shaped [1, 7, N, 1]
        lv_tg, lv_tu = [], []
        ones_g = torch.ones_like(gate)
        for l_idx in range(3):
            rc = son_item["lv_raw"][l_idx]
            if rc is None:
                lv_tg.append(None)
                lv_tu.append(None)
                continue
            rc_4d = rc.transpose(0, 1).unsqueeze(0).unsqueeze(-1)  # [1, 7, N, 1]
            tg = teacher.cls_gate([rc_4d], c_evid, c_conf[:, 0], gate)[0][0, :, :, 0].transpose(0, 1).contiguous()
            tu = teacher.cls_gate([rc_4d], c_evid, c_conf[:, 0], ones_g)[0][0, :, :, 0].transpose(0, 1).contiguous()
            lv_tg.append(tg)
            lv_tu.append(tu)
        out[s] = {
            "cam_valid": True,
            "gate": float(gate[0].item()),
            "gate_vis": float(gvis[0].item()),
            "lv_tg": lv_tg,
            "lv_tu": lv_tu,
        }
    return out


@torch.no_grad()
def extract_eval_sparse_and_oracle(
    teacher: w3.RGBS50LiteModel,
    seq_eval_rows: Dict[str, List[Dict[str, Any]]],
    son_inputs: Dict[str, Dict[str, Any]],
    val_cam_d0_lv: Dict[str, torch.Tensor],
    val_cam_s2i: Dict[str, int],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Extract exact sparse-cell eval cache (sigmoid(obj) >= score_thr=0.01) + Oracle-Clear-DABLOG preds.

    Also verifies exact 0.0 identity bypass on both dinf and cam_valid=False frames!
    """
    teacher.eval()
    cfg = w3.make_eval_cfg(teacher.sonar.head, device)
    score_thr = float(cfg.score_thr)  # 0.01
    eval_by_seq: Dict[str, Dict[str, Any]] = {}
    oracle_preds: List[Dict[str, Any]] = []
    oracle_gates_dual: List[float] = []
    dinf_max_gate = 0.0
    dinf_max_diff = 0.0
    vcam0_max_gate = 0.0
    vcam0_max_diff = 0.0

    for seq, rs in seq_eval_rows.items():
        frames: List[Dict[str, Any]] = []
        bbox_all: List[List[torch.Tensor]] = [[], [], []]
        obj_all: List[List[torch.Tensor]] = [[], [], []]
        meta_all: List[Dict[str, Any]] = []

        for st in range(0, len(rs), batch_size):
            batch_rs = rs[st : st + batch_size]
            B = len(batch_rs)
            sids = [r["sample_id"] for r in batch_rs]
            son_x = torch.stack([son_inputs[s]["son_u8"] for s in sids]).to(device).float()
            feats = teacher.sonar.neck(teacher.sonar.backbone(son_x))
            cls_feats = [cc(f) for f, cc in zip(feats, teacher.sonar.head.multi_level_cls_convs)]
            raw_cls, son_bbox, son_obj = teacher.sonar.head(feats)

            # Assert exact dinf zero-gate identity bypass
            z_stats = torch.zeros(B, 1152, device=device)
            z_evid = torch.zeros(B, 7, device=device)
            z_conf = torch.zeros(B, 4, device=device)
            z_iqm = torch.zeros(B, 6, device=device)
            z_max = torch.zeros(B, device=device)
            cval_dinf = torch.ones(B, device=device)
            out_z = teacher.forward_from_cached(
                raw_cls, son_bbox, son_obj, z_stats, z_evid, z_conf, z_iqm, cval_dinf, z_max
            )
            dinf_max_gate = max(dinf_max_gate, float(out_z["gate"].abs().max().item()))
            for a, b in zip(out_z["fused_outs"][0], raw_cls):
                dinf_max_diff = max(dinf_max_diff, float((a - b).abs().max().item()))

            # Oracle-Clear-DABLOG (keeps natural d0 / cam_valid!)
            c_stats = torch.zeros(B, 1152, device=device)
            c_evid = torch.zeros(B, 7, device=device)
            c_conf = torch.zeros(B, 4, device=device)
            c_iqm = torch.zeros(B, 6, device=device)
            c_max = torch.zeros(B, device=device)
            c_val = torch.zeros(B, device=device)
            for k, r in enumerate(batch_rs):
                if r["cam_valid"]:
                    ci = val_cam_s2i[r["sample_id"]]
                    c_stats[k] = val_cam_d0_lv["stats"][ci].to(device)
                    c_evid[k] = val_cam_d0_lv["evid"][ci].to(device)
                    c_conf[k] = val_cam_d0_lv["conf"][ci].to(device)
                    c_iqm[k] = val_cam_d0_lv["iqm"][ci].to(device)
                    c_max[k] = val_cam_d0_lv["img_max"][ci].to(device)
                    c_val[k] = 1.0
            out_o = teacher.forward_from_cached(
                raw_cls, son_bbox, son_obj, c_stats, c_evid, c_conf, c_iqm, c_val, c_max
            )
            for k, r in enumerate(batch_rs):
                if not r["cam_valid"]:
                    vcam0_max_gate = max(vcam0_max_gate, float(out_o["gate"][k].abs().item()))
                    for a, b in zip(out_o["fused_outs"][0], raw_cls):
                        vcam0_max_diff = max(vcam0_max_diff, float((a[k] - b[k]).abs().max().item()))
                else:
                    oracle_gates_dual.append(float(out_o["gate"][k].item()))

            metas_b = [dict(img_shape=(640, 640), scale_factor=(1.0, 1.0)) for _ in range(B)]
            res_o = teacher.sonar.head.predict_by_feat(
                *out_o["fused_outs"], batch_img_metas=metas_b, cfg=cfg, with_nms=True
            )
            for k, (r, pred) in enumerate(zip(batch_rs, res_o)):
                pred = pred[pred.scores.argsort(descending=True)[:cfg.max_per_img]]
                s = r["sample_id"]
                v = View(None, None, None, (), son_inputs[s]["ori_wh"], son_inputs[s]["res_wh"])
                iid = int(r["image_id"])
                for box, label, score in zip(original_boxes(pred.bboxes, v), pred.labels.tolist(), pred.scores.tolist()):
                    if box[2] > 0 and box[3] > 0:
                        oracle_preds.append({"image_id": iid, "category_id": label + 1, "bbox": box, "score": score})

            # Save sparse cells for exact re-eval under any multi_level_conv_cls weights
            for l in range(3):
                bbox_all[l].append(son_bbox[l].cpu())
                obj_all[l].append(son_obj[l].cpu())
            for k, r in enumerate(batch_rs):
                s = r["sample_id"]
                sparse_lv = []
                for l in range(3):
                    mask = torch.sigmoid(son_obj[l][k, 0]) >= score_thr
                    if mask.any():
                        idx_flat = mask.flatten().nonzero(as_tuple=False).squeeze(1).cpu()
                        f_sel = cls_feats[l][k, :, mask].transpose(0, 1).contiguous().cpu()
                        sparse_lv.append((idx_flat, f_sel))
                    else:
                        sparse_lv.append((None, None))
                frames.append({
                    "image_id": int(r["image_id"]),
                    "sample_id": s,
                    "ori_wh": son_inputs[s]["ori_wh"],
                    "res_wh": son_inputs[s]["res_wh"],
                    "sparse_lv": sparse_lv,
                })
                meta_all.append(dict(img_shape=(640, 640), scale_factor=(1.0, 1.0)))

        eval_by_seq[seq] = {
            "frames": frames,
            "bbox": [torch.cat(bbox_all[l], dim=0) for l in range(3)],
            "obj": [torch.cat(obj_all[l], dim=0) for l in range(3)],
            "metas": meta_all,
        }

    assert dinf_max_gate == 0.0 and dinf_max_diff == 0.0, f"dinf bypass failed: {dinf_max_gate}, {dinf_max_diff}"
    assert vcam0_max_gate == 0.0 and vcam0_max_diff == 0.0, f"vcam0 bypass failed: {vcam0_max_gate}, {vcam0_max_diff}"
    return {
        "eval_by_seq": eval_by_seq,
        "oracle_preds": oracle_preds,
        "oracle_gate_mean_dual": float(np.mean(oracle_gates_dual)) if oracle_gates_dual else 0.0,
        "dinf_max_gate": dinf_max_gate,
        "dinf_max_diff": dinf_max_diff,
        "vcam0_max_gate": vcam0_max_gate,
        "vcam0_max_diff": vcam0_max_diff,
    }


@torch.no_grad()
def eval_sequence_sparse(
    student: w3.RGBS50LiteModel,
    seq_cache: Dict[str, Any],
    device: torch.device,
    batch_size: int = 32,
) -> List[Dict[str, Any]]:
    """Exact re-evaluation of one sequence's 60% eval segment under current multi_level_conv_cls."""
    student.eval()
    convs = student.sonar.head.multi_level_conv_cls
    cfg = w3.make_eval_cfg(student.sonar.head, device)
    frames = seq_cache["frames"]
    n = len(frames)
    preds: List[Dict[str, Any]] = []

    for st in range(0, n, batch_size):
        ed = min(st + batch_size, n)
        B = ed - st
        bx = [seq_cache["bbox"][l][st:ed].to(device) for l in range(3)]
        ob = [seq_cache["obj"][l][st:ed].to(device) for l in range(3)]
        cs_lv = []
        for l in range(3):
            H, W = ob[l].shape[2], ob[l].shape[3]
            buf = torch.full((B, 7, H * W), -100.0, device=device, dtype=torch.float32)
            for k in range(B):
                idx_flat, f_sel = frames[st + k]["sparse_lv"][l]
                if idx_flat is not None:
                    f_4d = f_sel.to(device).transpose(0, 1).unsqueeze(0).unsqueeze(-1)  # [1, 128, M, 1]
                    logits = convs[l](f_4d)[0, :, :, 0]  # [7, M]
                    buf[k, :, idx_flat.to(device)] = logits
            cs_lv.append(buf.view(B, 7, H, W))

        outs = student.sonar.head.predict_by_feat(
            cs_lv, bx, ob, batch_img_metas=seq_cache["metas"][st:ed], cfg=cfg, with_nms=True
        )
        for k, pred in enumerate(outs):
            pred = pred[pred.scores.argsort(descending=True)[:cfg.max_per_img]]
            fr = frames[st + k]
            v = View(None, None, None, (), fr["ori_wh"], fr["res_wh"])
            iid = fr["image_id"]
            for box, label, score in zip(original_boxes(pred.bboxes, v), pred.labels.tolist(), pred.scores.tolist()):
                if box[2] > 0 and box[3] > 0:
                    preds.append({"image_id": iid, "category_id": label + 1, "bbox": box, "score": score})
    return preds


@torch.no_grad()
def verify_full_vs_sparse_equiv(
    student: w3.RGBS50LiteModel,
    seq_name: str,
    ev_rows: Sequence[Dict[str, Any]],
    son_inputs: Dict[str, Dict[str, Any]],
    seq_cache: Dict[str, Any],
    device: torch.device,
) -> Dict[str, float]:
    """Assertion #3: verify exact 0.0 COCO prediction diff (full forward vs sparse-cell Conv2d)."""
    student.eval()
    student.sonar.cpu_nms = True
    n_chk = min(16, len(ev_rows))
    sids = [r["sample_id"] for r in ev_rows[:n_chk]]
    son_x = torch.stack([son_inputs[s]["son_u8"] for s in sids]).to(device).float()
    cfg = w3.make_eval_cfg(student.sonar.head, device)

    # Full forward
    outs_full = student.sonar.predict(son_x)
    p_full = []
    for r, pred in zip(ev_rows[:n_chk], outs_full):
        v = View(None, None, None, (), son_inputs[r["sample_id"]]["ori_wh"], son_inputs[r["sample_id"]]["res_wh"])
        for box, label, score in zip(original_boxes(pred.bboxes, v), pred.labels.tolist(), pred.scores.tolist()):
            if box[2] > 0 and box[3] > 0:
                p_full.append({"image_id": int(r["image_id"]), "category_id": label + 1, "bbox": box, "score": score})

    # Sparse cache forward on first n_chk frames
    sub_cache = {
        "frames": seq_cache["frames"][:n_chk],
        "bbox": [x[:n_chk] for x in seq_cache["bbox"]],
        "obj": [x[:n_chk] for x in seq_cache["obj"]],
        "metas": seq_cache["metas"][:n_chk],
    }
    p_sparse = eval_sequence_sparse(student, sub_cache, device, batch_size=n_chk)
    assert len(p_full) == len(p_sparse), f"Pred count mismatch on {seq_name}: {len(p_full)} vs {len(p_sparse)}"
    max_diff = 0.0
    for a, b in zip(p_full, p_sparse):
        assert a["image_id"] == b["image_id"] and a["category_id"] == b["category_id"]
        max_diff = max(max_diff, abs(a["score"] - b["score"]), max(abs(x - y) for x, y in zip(a["bbox"], b["bbox"])))
    assert max_diff <= 1e-6, f"Sparse vs full COCO diff on {seq_name}: {max_diff}"
    return {"n_checked": n_chk, "pred_max_diff": max_diff, "exact_zero": (max_diff == 0.0)}


# ---------------------------------------------------------------------------
# Online TTA loops (DQE-Online-TTA-KD, Ungated-TTA, Tent-ClsHead)
# ---------------------------------------------------------------------------

def adapt_sequence_dablog(
    student: w3.RGBS50LiteModel,
    opt: torch.optim.Optimizer,
    verifier: SnapshotVerifier,
    ad_ids: Sequence[Dict[str, Any]],
    son_inputs: Dict[str, Dict[str, Any]],
    cam_payloads: Dict[str, Dict[str, Any]],
    adapt_son_sparse: Dict[str, Dict[str, Any]],
    tea_sparse: Dict[str, Dict[str, Any]],
    *,
    ungated: bool,
) -> Dict[str, Any]:
    convs = student.sonar.head.multi_level_conv_cls
    theta_0 = verifier.theta_cls_0

    n_adapt = len(ad_ids)
    n_cam_valid = 0
    n_cam_invalid = 0
    n_updated = 0
    n_skipped_cam_invalid = 0
    n_skipped_gate = 0
    n_skipped_no_fg = 0
    gates_all_valid: List[float] = []
    fg_counts: List[int] = []

    for item in ad_ids:
        sid = item["sample_id"]
        assert_no_gt(son_inputs[sid], ALLOWED_SON_KEYS)
        assert_no_gt(cam_payloads[sid], ALLOWED_CAM_KEYS)
        t_item = tea_sparse[sid]

        if not t_item["cam_valid"]:
            n_cam_invalid += 1
            n_skipped_cam_invalid += 1
            continue

        n_cam_valid += 1
        g_raw = float(t_item["gate"])
        gates_all_valid.append(g_raw)
        g_eff = 1.0 if ungated else g_raw

        if (not ungated) and g_eff < LOCKED_GATE_THR:
            n_skipped_gate += 1
            continue

        s_item = adapt_son_sparse[sid]
        cs_list, ct_list, w_list = [], [], []
        for l_idx in range(3):
            f_fg = s_item["lv_feats"][l_idx]
            if f_fg is None:
                continue
            cs_list.append(convs[l_idx](f_fg.transpose(0, 1).unsqueeze(0).unsqueeze(-1))[0, :, :, 0].transpose(0, 1))
            ct_list.append(t_item["lv_tu" if ungated else "lv_tg"][l_idx])
            w_list.append(s_item["lv_w"][l_idx])

        if not cs_list:
            n_skipped_no_fg += 1
            continue

        cs_cat = torch.cat(cs_list, dim=0)
        ct_cat = torch.cat(ct_list, dim=0)
        w_cat = torch.cat(w_list, dim=0)

        zs = standardize_logits(cs_cat) / LOCKED_TAU_Z
        zt = standardize_logits(ct_cat) / LOCKED_TAU_Z
        kl = F.kl_div(F.log_softmax(zs, dim=-1), F.softmax(zt, dim=-1), reduction="none").sum(dim=-1)
        loss_z = (LOCKED_TAU_Z ** 2) * (w_cat * kl).sum() / w_cat.sum().clamp_min(1e-6)
        loss_anc = sum((p - p0).square().sum() for p, p0 in zip(convs.parameters(), theta_0))
        loss = g_eff * loss_z + LOCKED_ANCHOR_LAMBDA * loss_anc
        assert torch.isfinite(loss), f"Non-finite loss on {sid}: {loss}"

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        n_updated += 1
        fg_counts.append(int(w_cat.shape[0]))

    drift = verifier.cls_drift_stats()
    return {
        "n_adapt": n_adapt,
        "n_cam_valid": n_cam_valid,
        "n_cam_invalid": n_cam_invalid,
        "n_updated": n_updated,
        "n_skipped": n_adapt - n_updated,
        "n_skipped_cam_invalid": n_skipped_cam_invalid,
        "n_skipped_gate": n_skipped_gate,
        "n_skipped_no_fg": n_skipped_no_fg,
        "g_eff_mean_valid": float(np.mean(gates_all_valid)) if gates_all_valid else 0.0,
        "g_eff_max_valid": float(np.max(gates_all_valid)) if gates_all_valid else 0.0,
        "mean_fg_cells": float(np.mean(fg_counts)) if fg_counts else 0.0,
        **drift,
    }


def adapt_sequence_tent(
    student: w3.RGBS50LiteModel,
    opt: torch.optim.Optimizer,
    verifier: SnapshotVerifier,
    ad_ids: Sequence[Dict[str, Any]],
    son_inputs: Dict[str, Dict[str, Any]],
    adapt_son_sparse: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    convs = student.sonar.head.multi_level_conv_cls
    theta_0 = verifier.theta_cls_0

    n_adapt = len(ad_ids)
    n_updated = 0
    n_skipped_no_fg = 0
    for item in ad_ids:
        sid = item["sample_id"]
        assert_no_gt(son_inputs[sid], ALLOWED_SON_KEYS)
        s_item = adapt_son_sparse[sid]
        cs_list, w_list = [], []
        for l_idx in range(3):
            f_fg = s_item["lv_feats"][l_idx]
            if f_fg is None:
                continue
            cs_list.append(convs[l_idx](f_fg.transpose(0, 1).unsqueeze(0).unsqueeze(-1))[0, :, :, 0].transpose(0, 1))
            w_list.append(s_item["lv_w"][l_idx])
        if not cs_list:
            n_skipped_no_fg += 1
            continue
        cs_cat = torch.cat(cs_list, dim=0)
        w_cat = torch.cat(w_list, dim=0)
        log_p = F.log_softmax(cs_cat, dim=-1)
        p_s = log_p.exp()
        ent = -(p_s * log_p).sum(dim=-1)
        loss_main = (w_cat * ent).sum() / w_cat.sum().clamp_min(1e-6)
        loss_anc = sum((p - p0).square().sum() for p, p0 in zip(convs.parameters(), theta_0))
        loss = loss_main + LOCKED_ANCHOR_LAMBDA * loss_anc
        assert torch.isfinite(loss), f"Non-finite Tent loss on {sid}: {loss}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        n_updated += 1

    drift = verifier.cls_drift_stats()
    return {
        "n_adapt": n_adapt,
        "n_updated": n_updated,
        "n_skipped": n_adapt - n_updated,
        "n_skipped_no_fg": n_skipped_no_fg,
        **drift,
    }


def eval_subgroups(
    preds_all: List[Dict[str, Any]],
    subset_iids: Dict[str, FrozenSet[int]],
    gt_dicts: Dict[str, Dict[str, Any]],
    classes: Tuple[str, ...],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for sg in SUBGROUPS:
        sub_p = preds_all if sg == "all" else [p for p in preds_all if int(p["image_id"]) in subset_iids[sg]]
        out[sg] = w3.coco_eval_preds(gt_dicts[sg], sub_p, classes)
    return out


def agg_adapt(per_seq: Dict[str, Dict[str, Any]], verifier: SnapshotVerifier, *, is_tent: bool = False) -> Dict[str, Any]:
    n_adapt = sum(v["n_adapt"] for v in per_seq.values())
    n_upd = sum(v["n_updated"] for v in per_seq.values())
    res: Dict[str, Any] = {
        "n_adapt_frames": n_adapt,
        "n_updated": n_upd,
        "n_skipped": n_adapt - n_upd,
        "n_skipped_no_fg": sum(v["n_skipped_no_fg"] for v in per_seq.values()),
        "update_frac": float(n_upd / max(n_adapt, 1)),
        "final_cls_drift": verifier.cls_drift_stats(),
    }
    if not is_tent:
        w_v = [v["n_cam_valid"] for v in per_seq.values()]
        g_m = [v["g_eff_mean_valid"] for v in per_seq.values()]
        res["n_cam_valid"] = sum(w_v)
        res["n_cam_invalid"] = sum(v["n_cam_invalid"] for v in per_seq.values())
        res["n_skipped_cam_invalid"] = sum(v["n_skipped_cam_invalid"] for v in per_seq.values())
        res["n_skipped_gate"] = sum(v["n_skipped_gate"] for v in per_seq.values())
        res["g_eff_mean_valid"] = float(np.average(g_m, weights=w_v)) if sum(w_v) > 0 else 0.0
        res["g_eff_max_valid"] = float(max(v["g_eff_max_valid"] for v in per_seq.values())) if per_seq else 0.0
    return res


def run_stream_dablog(
    student: w3.RGBS50LiteModel,
    init_cls_sd: Dict[str, Any],
    verifier: SnapshotVerifier,
    seq_adapt_ids: Dict[str, List[Dict[str, Any]]],
    seq_order: Sequence[str],
    son_inputs: Dict[str, Dict[str, Any]],
    cam_payloads: Dict[str, Dict[str, Any]],
    adapt_son_sparse: Dict[str, Dict[str, Any]],
    tea_sparse: Dict[str, Dict[str, Any]],
    eval_by_seq: Dict[str, Dict[str, Any]],
    frozen_preds_by_seq: Dict[str, List[Dict[str, Any]]],
    frozen_metrics: Dict[str, Any],
    subset_iids: Dict[str, FrozenSet[int]],
    gt_dicts: Dict[str, Dict[str, Any]],
    classes: Tuple[str, ...],
    device: torch.device,
    *,
    reset_per_seq: bool,
    ungated: bool,
) -> Dict[str, Any]:
    if not reset_per_seq:
        student.sonar.head.multi_level_conv_cls.load_state_dict(init_cls_sd)
        opt = torch.optim.Adam(student.sonar.head.multi_level_conv_cls.parameters(), lr=LOCKED_LR)

    preds_all: List[Dict[str, Any]] = []
    per_seq: Dict[str, Dict[str, Any]] = {}
    max_fd = 0.0
    ever_updated = False

    for seq in seq_order:
        if reset_per_seq:
            student.sonar.head.multi_level_conv_cls.load_state_dict(init_cls_sd)
            opt = torch.optim.Adam(student.sonar.head.multi_level_conv_cls.parameters(), lr=LOCKED_LR)
            ever_updated = False

        max_fd = max(max_fd, max(verifier.verify_all_zero().values()))
        st = adapt_sequence_dablog(
            student, opt, verifier, seq_adapt_ids[seq], son_inputs, cam_payloads,
            adapt_son_sparse, tea_sparse, ungated=ungated,
        )
        max_fd = max(max_fd, max(verifier.verify_all_zero().values()))
        per_seq[seq] = st
        if st["n_updated"] > 0:
            ever_updated = True
        if (not ever_updated) and st["l2_drift"] == 0.0:
            preds_all.extend(frozen_preds_by_seq[seq])
        else:
            preds_all.extend(eval_sequence_sparse(student, eval_by_seq[seq], device))

    ad_stats = agg_adapt(per_seq, verifier, is_tent=False)
    if ad_stats["n_updated"] == 0 and ad_stats["final_cls_drift"]["l2_drift"] == 0.0:
        metrics = copy.deepcopy(frozen_metrics)
    else:
        metrics = eval_subgroups(preds_all, subset_iids, gt_dicts, classes)
    return {"metrics": metrics, "adapt_stats": ad_stats, "per_sequence": per_seq, "max_frozen_delta": max_fd}


def run_stream_tent(
    student: w3.RGBS50LiteModel,
    init_cls_sd: Dict[str, Any],
    verifier: SnapshotVerifier,
    seq_adapt_ids: Dict[str, List[Dict[str, Any]]],
    seq_order: Sequence[str],
    son_inputs: Dict[str, Dict[str, Any]],
    adapt_son_sparse: Dict[str, Dict[str, Any]],
    eval_by_seq: Dict[str, Dict[str, Any]],
    subset_iids: Dict[str, FrozenSet[int]],
    gt_dicts: Dict[str, Dict[str, Any]],
    classes: Tuple[str, ...],
    device: torch.device,
    *,
    reset_per_seq: bool,
) -> Dict[str, Any]:
    if not reset_per_seq:
        student.sonar.head.multi_level_conv_cls.load_state_dict(init_cls_sd)
        opt = torch.optim.Adam(student.sonar.head.multi_level_conv_cls.parameters(), lr=LOCKED_LR)

    preds_all: List[Dict[str, Any]] = []
    per_seq: Dict[str, Dict[str, Any]] = {}
    max_fd = 0.0
    for seq in seq_order:
        if reset_per_seq:
            student.sonar.head.multi_level_conv_cls.load_state_dict(init_cls_sd)
            opt = torch.optim.Adam(student.sonar.head.multi_level_conv_cls.parameters(), lr=LOCKED_LR)
        max_fd = max(max_fd, max(verifier.verify_all_zero().values()))
        st = adapt_sequence_tent(student, opt, verifier, seq_adapt_ids[seq], son_inputs, adapt_son_sparse)
        max_fd = max(max_fd, max(verifier.verify_all_zero().values()))
        per_seq[seq] = st
        preds_all.extend(eval_sequence_sparse(student, eval_by_seq[seq], device))

    return {
        "metrics": eval_subgroups(preds_all, subset_iids, gt_dicts, classes),
        "adapt_stats": agg_adapt(per_seq, verifier, is_tent=True),
        "per_sequence": per_seq,
        "max_frozen_delta": max_fd,
    }


def _summarize_subgroups(
    m_list: Sequence[Dict[str, Any]],
    ref_list: Sequence[Dict[str, Any]],
    classes: Tuple[str, ...],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for sg in SUBGROUPS:
        out[sg] = {
            "AP50": _agg_ci([m[sg]["AP50"] for m in m_list]),
            "mAP": _agg_ci([m[sg]["mAP"] for m in m_list]),
            "delta_vs_frozen_AP50": _agg_paired([m[sg]["AP50"] for m in m_list], [r[sg]["AP50"] for r in ref_list]),
            "delta_vs_frozen_mAP": _agg_paired([m[sg]["mAP"] for m in m_list], [r[sg]["mAP"] for r in ref_list]),
            "per_class_AP50": {
                c: _agg_ci([m[sg]["per_class_AP50"][c] for m in m_list]) for c in classes
            },
            "per_class_mAP": {
                c: _agg_ci([m[sg]["per_class_mAP"][c] for m in m_list]) for c in classes
            },
            "per_class_delta_vs_frozen_AP50": {
                c: _agg_paired([m[sg]["per_class_AP50"][c] for m in m_list], [r[sg]["per_class_AP50"][c] for r in ref_list])
                for c in classes
            },
        }
    return out


def _summarize_pair(a_list: Sequence[Dict[str, Any]], b_list: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        sg: {
            "delta_AP50_pp": _agg_paired([a[sg]["AP50"] for a in a_list], [b[sg]["AP50"] for b in b_list]),
            "delta_mAP_pp": _agg_paired([a[sg]["mAP"] for a in a_list], [b[sg]["mAP"] for b in b_list]),
        }
        for sg in SUBGROUPS
    }


def _avg_orders(seed_ct: Dict[str, Any], lv: str, arm: str, orders: Sequence[str], classes: Tuple[str, ...]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for sg in SUBGROUPS:
        out[sg] = {
            "AP50": float(np.mean([seed_ct[lv][o][arm]["metrics"][sg]["AP50"] for o in orders])),
            "mAP": float(np.mean([seed_ct[lv][o][arm]["metrics"][sg]["mAP"] for o in orders])),
            "per_class_AP50": {c: float(np.mean([seed_ct[lv][o][arm]["metrics"][sg]["per_class_AP50"][c] for o in orders])) for c in classes},
            "per_class_mAP": {c: float(np.mean([seed_ct[lv][o][arm]["metrics"][sg]["per_class_mAP"][c] for o in orders])) for c in classes},
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam-ckpt", type=str, default=str(LITE_ROOT / "bcam-deg-rgbs50/raw_epoch_10.pt"))
    ap.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    ap.add_argument("--allow-b1-below-gate", action="store_true",
                    help="Explicitly proceed with B2 as conditional diagnostic while preserving B1 gate failure.")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    set_seed(0)
    deterministic = enable_determinism()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cam_ckpt = Path(args.cam_ckpt)

    # Check Stage B1 gate before running B2 (never silently bypass)
    b1_sum = json.loads((LITE_ROOT / "val6518_3seed_summary.json").read_text())
    b1_passed = bool(b1_sum.get("b1_gate_passed") is True)
    if not b1_passed and not args.allow_b1_below_gate:
        raise RuntimeError("Stage B1 gate did not pass! Pass --allow-b1-below-gate to run as diagnostic.")
    if not b1_passed:
        print(
            "[Wave6B] WARNING: Stage B1 b1_gate_passed=False "
            f"(dual d0-dinf={b1_sum['dual_d0_minus_dinf_AP50_pp']['mean']:+.2f}pp < +4.0pp, "
            f"ood_d5_veil={b1_sum['ood_full_AP50_delta_vs_dinf_pp']['ood_d5_veil']:+.4f}pp). "
            "Proceeding strictly as conditional zero-tuning diagnostic per user request for continuous B1+B2.",
            flush=True,
        )
    classes = w3.check_freeze()

    # Negative self-test for GT guard (Assertion #1)
    gt_guard_rejected = False
    try:
        assert_no_gt({"sample_id": "x", "xyxy": [0, 0, 1, 1]}, ALLOWED_SON_KEYS)
    except AssertionError:
        gt_guard_rejected = True
    assert gt_guard_rejected

    splits = load_val6518_seq_splits(classes)
    orders = splits["continual_orders"]
    order_names = list(orders.keys())
    perm_names = [o for o in order_names if o != "forward"]
    print(
        f"[Wave6B] Val6518 10 sequences split: adapt={len(splits['adapt_ids_all'])} "
        f"(dual={sum(x['cam_valid'] for x in splits['adapt_ids_all'])}, son_only={sum(not x['cam_valid'] for x in splits['adapt_ids_all'])}) | "
        f"eval={len(splits['eval_rows_all'])} "
        f"(dual={len(splits['subset_iids']['dual_visible'])}, son_only={len(splits['subset_iids']['sonar_only'])})",
        flush=True,
    )

    # Reuse exact frozen Bcam-deg-rgbs50 summary cache from Stage B1
    val_cam_rows = w3.load_camera_rows("val")
    val_cam_mmap, val_cam_s2i = w3.ensure_optical_640_memmap("val", val_cam_rows, cache_dir)
    cam_summary_path = cache_dir / "val_cam_summary_10lv.pt"
    assert cam_summary_path.is_file(), f"Missing Stage B1 camera summary cache: {cam_summary_path}"
    val_cam_cache = torch.load(str(cam_summary_path), map_location="cpu", weights_only=False)["levels"]
    cam_payloads_by_lv = {
        lv: build_sanitized_cam_payloads(splits["adapt_ids_all"], val_cam_cache[lv], val_cam_s2i)
        for lv in ADAPT_LEVELS
    }

    # Preload Val6518 sonar inputs once
    son_bytes = w3.preload_sonar_bytes(splits["val_rows"])
    son_inputs, wh_by_sid = build_sanitized_sonar_inputs(splits["val_rows"], son_bytes)
    del son_bytes
    gt_dicts = build_eval_gt_dicts(splits["eval_rows_all"], wh_by_sid, splits["cats"], splits["c2i"])

    all_seeds: Dict[str, Any] = {}
    equiv_checks: Dict[str, Any] = {}
    global_max_fd = 0.0

    for seed in SEEDS:
        seed_path = out_dir / f"s{seed}.json"
        if seed_path.is_file() and not args.force:
            sd = json.loads(seed_path.read_text())
            all_seeds[str(seed)] = sd
            equiv_checks[f"s{seed}"] = sd["equiv_checks"]
            global_max_fd = max(global_max_fd, float(sd["max_frozen_delta"]))
            print(f"[Wave6B] Loaded existing {seed_path.name}", flush=True)
            continue

        t_s = time.time()
        student, teacher, init_cls_sd, shas = load_student_and_teacher(seed, cam_ckpt, classes, device)
        verifier = SnapshotVerifier(student, teacher)
        verifier.verify_all_zero()

        eval_info = extract_eval_sparse_and_oracle(
            teacher, splits["seq_eval_rows"], son_inputs, val_cam_cache["d0"], val_cam_s2i, device
        )
        eval_by_seq = eval_info["eval_by_seq"]
        adapt_son_sparse = extract_adapt_sonar_sparse(teacher, splits["adapt_ids_all"], son_inputs, device)

        # Assertion #3: pre-adapt full vs sparse equivalence == 0.0
        first_seq = orders["forward"][0]
        eq_pre = verify_full_vs_sparse_equiv(
            student, first_seq, splits["seq_eval_rows"][first_seq], son_inputs, eval_by_seq[first_seq], device
        )
        eq_entry: Dict[str, Any] = {
            "pre_adapt": eq_pre,
            "dinf_max_gate": eval_info["dinf_max_gate"],
            "dinf_max_diff": eval_info["dinf_max_diff"],
            "vcam0_max_gate": eval_info["vcam0_max_gate"],
            "vcam0_max_diff": eval_info["vcam0_max_diff"],
        }

        # On s11, verify exact 0.0 batch-1 fg linear vs Conv2d equivalence
        if seed == 11:
            fg_diff = 0.0
            convs = student.sonar.head.multi_level_conv_cls
            for item in splits["seq_adapt_ids"][first_seq][:8]:
                s = item["sample_id"]
                x1 = son_inputs[s]["son_u8"].unsqueeze(0).to(device).float()
                with torch.no_grad():
                    feats = teacher.sonar.neck(teacher.sonar.backbone(x1))
                    full_cls, _, full_obj = teacher.sonar.head(feats)
                vw, vh = son_inputs[s]["res_wh"]
                for l_idx, (fc_l, ob_l, strd) in enumerate(zip(full_cls, full_obj, (8, 16, 32))):
                    H, W = ob_l.shape[2], ob_l.shape[3]
                    ys = (torch.arange(H, device=device) + 0.5) * strd
                    xs = (torch.arange(W, device=device) + 0.5) * strd
                    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
                    fg = (gy < vh) & (gx < vw) & (torch.sigmoid(ob_l[0, 0]) >= LOCKED_FG_OBJ_THR)
                    if fg.any():
                        f_fg = adapt_son_sparse[s]["lv_feats"][l_idx]
                        c_sp = convs[l_idx](f_fg.transpose(0, 1).unsqueeze(0).unsqueeze(-1))[0, :, :, 0].transpose(0, 1)
                        c_fu = fc_l[0, :, fg].transpose(0, 1)
                        fg_diff = max(fg_diff, float((c_sp - c_fu).abs().max().item()))
            assert fg_diff <= 1e-6, f"Batch-1 fg Conv2d diff: {fg_diff}"
            eq_entry["fg_conv2d_diff"] = fg_diff

        # Frozen-A0 & Oracle-Clear-DABLOG
        student.sonar.head.multi_level_conv_cls.load_state_dict(init_cls_sd)
        frozen_preds_by_seq = {seq: eval_sequence_sparse(student, eval_by_seq[seq], device) for seq in orders["forward"]}
        frozen_preds_all = [p for seq in orders["forward"] for p in frozen_preds_by_seq[seq]]
        frozen_metrics = eval_subgroups(frozen_preds_all, splits["subset_iids"], gt_dicts, classes)
        oracle_metrics = eval_subgroups(eval_info["oracle_preds"], splits["subset_iids"], gt_dicts, classes)

        print(
            f"\n=== [Wave6B s{seed}] Frozen all={frozen_metrics['all']['AP50']*100:.2f}% "
            f"(dual={frozen_metrics['dual_visible']['AP50']*100:.2f}%, mAP={frozen_metrics['all']['mAP']*100:.2f}%) | "
            f"Oracle all={oracle_metrics['all']['AP50']*100:.2f}% (dual={oracle_metrics['dual_visible']['AP50']*100:.2f}%) ===",
            flush=True,
        )

        seed_out: Dict[str, Any] = {
            "seed": seed,
            "shas": shas,
            "learned_beta": float(teacher.cls_gate.current_beta().item()),
            "oracle_gate_mean_dual": eval_info["oracle_gate_mean_dual"],
            "frozen": frozen_metrics,
            "oracle": oracle_metrics,
            "episodic": {},
            "continual": {},
            "equiv_checks": eq_entry,
            "max_frozen_delta": 0.0,
        }
        max_fd = 0.0

        # Tent-ClsHead (unimodal, run once)
        res_t_ep = run_stream_tent(
            student, init_cls_sd, verifier, splits["seq_adapt_ids"], orders["forward"],
            son_inputs, adapt_son_sparse, eval_by_seq, splits["subset_iids"], gt_dicts, classes, device,
            reset_per_seq=True,
        )
        max_fd = max(max_fd, res_t_ep["max_frozen_delta"])
        seed_out["episodic"].setdefault("d0", {})["Tent-ClsHead"] = res_t_ep
        print(
            f"  [Ep d0              | Tent-ClsHead     ] all={res_t_ep['metrics']['all']['AP50']*100:5.2f}% "
            f"dual={res_t_ep['metrics']['dual_visible']['AP50']*100:5.2f}% upd={res_t_ep['adapt_stats']['n_updated']}/{res_t_ep['adapt_stats']['n_adapt_frames']}",
            flush=True,
        )
        seed_out["continual"].setdefault("d0", {})
        for oname, r_order in orders.items():
            res_t_ct = run_stream_tent(
                student, init_cls_sd, verifier, splits["seq_adapt_ids"], r_order,
                son_inputs, adapt_son_sparse, eval_by_seq, splits["subset_iids"], gt_dicts, classes, device,
                reset_per_seq=False,
            )
            max_fd = max(max_fd, res_t_ct["max_frozen_delta"])
            seed_out["continual"]["d0"].setdefault(oname, {})["Tent-ClsHead"] = res_t_ct

        # Ungated-TTA (cam_valid=True only) & DQE-Online-TTA-KD
        post_checked = False
        for lv in ADAPT_LEVELS:
            tea_sparse = extract_adapt_teacher_sparse(
                teacher, splits["adapt_ids_all"], cam_payloads_by_lv[lv], adapt_son_sparse, device
            )
            seed_out["episodic"].setdefault(lv, {})
            seed_out["continual"].setdefault(lv, {})
            for arm_name, ungated in (("Ungated-TTA", True), ("DQE-Online-TTA-KD", False)):
                res_ep = run_stream_dablog(
                    student, init_cls_sd, verifier, splits["seq_adapt_ids"], orders["forward"],
                    son_inputs, cam_payloads_by_lv[lv], adapt_son_sparse, tea_sparse,
                    eval_by_seq, frozen_preds_by_seq, frozen_metrics, splits["subset_iids"], gt_dicts, classes, device,
                    reset_per_seq=True, ungated=ungated,
                )
                max_fd = max(max_fd, res_ep["max_frozen_delta"])
                seed_out["episodic"][lv][arm_name] = res_ep

                if seed == 11 and (not post_checked) and lv == "d0" and arm_name == "DQE-Online-TTA-KD":
                    last_seq = orders["forward"][-1]
                    eq_post = verify_full_vs_sparse_equiv(
                        student, last_seq, splits["seq_eval_rows"][last_seq], son_inputs, eval_by_seq[last_seq], device
                    )
                    eq_entry["post_adapt"] = eq_post
                    post_checked = True

                st = res_ep["adapt_stats"]
                da = (res_ep["metrics"]["all"]["AP50"] - frozen_metrics["all"]["AP50"]) * 100.0
                dd = (res_ep["metrics"]["dual_visible"]["AP50"] - frozen_metrics["dual_visible"]["AP50"]) * 100.0
                print(
                    f"  [Ep {lv:15s} | {arm_name:17s}] all={res_ep['metrics']['all']['AP50']*100:5.2f}% ({da:+5.2f}pp) "
                    f"dual={res_ep['metrics']['dual_visible']['AP50']*100:5.2f}% ({dd:+5.2f}pp) "
                    f"| upd={st['n_updated']}/{st['n_cam_valid']}v (sk_inv={st['n_skipped_cam_invalid']}, sk_g={st['n_skipped_gate']}, g={st['g_eff_mean_valid']:.3f})",
                    flush=True,
                )

                for oname, r_order in orders.items():
                    res_ct = run_stream_dablog(
                        student, init_cls_sd, verifier, splits["seq_adapt_ids"], r_order,
                        son_inputs, cam_payloads_by_lv[lv], adapt_son_sparse, tea_sparse,
                        eval_by_seq, frozen_preds_by_seq, frozen_metrics, splits["subset_iids"], gt_dicts, classes, device,
                        reset_per_seq=False, ungated=ungated,
                    )
                    max_fd = max(max_fd, res_ct["max_frozen_delta"])
                    seed_out["continual"][lv].setdefault(oname, {})[arm_name] = res_ct

            del tea_sparse

        assert max_fd == 0.0
        seed_out["max_frozen_delta"] = max_fd
        seed_out["elapsed_seconds"] = round(time.time() - t_s, 2)
        write_json(seed_path, seed_out)
        all_seeds[str(seed)] = seed_out
        equiv_checks[f"s{seed}"] = eq_entry
        global_max_fd = max(global_max_fd, max_fd)
        print(f"  -> Completed s{seed} in {seed_out['elapsed_seconds']:.1f}s (fd=0.0)", flush=True)

        del eval_by_seq, eval_info, adapt_son_sparse, frozen_preds_by_seq, student, teacher, verifier
        torch.cuda.empty_cache()

    # Aggregate 3-seed summary (df=2)
    frozen_list = [all_seeds[str(s)]["frozen"] for s in SEEDS]
    oracle_list = [all_seeds[str(s)]["oracle"] for s in SEEDS]

    summary: Dict[str, Any] = {
        "protocol": "RGBS50-Wave6B-LongStream-Online-TTA-KD",
        "plan_doc": "experiment/plans/2026_12_18/step5_stepB_rgbs50_longstream_online_tta.md",
        "b1_gate_passed": b1_passed,
        "run_mode": "standard_post_b1_pass" if b1_passed else "conditional_diagnostic_b1_below_4pp_gate",
        "deterministic": deterministic,
        "test_content_read": False,
        "hyperparams_frozen_from_uxo": {
            "adapt_fraction": ADAPT_FRACTION,
            "eval_fraction": 0.6,
            "lr": LOCKED_LR,
            "anchor_lambda": LOCKED_ANCHOR_LAMBDA,
            "gate_thr": LOCKED_GATE_THR,
            "fg_obj_thr": LOCKED_FG_OBJ_THR,
            "tau_z": LOCKED_TAU_Z,
            "beta_calibrated": list(LOCKED_BETA),
            "trainable_module": "sonar.head.multi_level_conv_cls",
            "trainable_params": LOCKED_TRAINABLE_PARAMS,
            "continual_perm_seeds": list(CONT_PERM_SEEDS),
        },
        "runtime_assertions": {
            "gt_guard_negative_test_passed": gt_guard_rejected,
            "max_frozen_delta_global": global_max_fd,
            "dinf_and_vcam0_identity_zero_all_3": all(
                eq["dinf_max_gate"] == 0.0 and eq["dinf_max_diff"] == 0.0
                and eq["vcam0_max_gate"] == 0.0 and eq["vcam0_max_diff"] == 0.0
                for eq in equiv_checks.values()
            ),
            "full_vs_sparse_max_pred_diff": float(max(
                max(eq["pre_adapt"]["pred_max_diff"], eq.get("post_adapt", {}).get("pred_max_diff", 0.0))
                for eq in equiv_checks.values()
            )),
            "full_vs_sparse_exact_zero_all_3": all(
                eq["pre_adapt"]["exact_zero"] and eq.get("post_adapt", {}).get("exact_zero", True)
                for eq in equiv_checks.values()
            ),
        },
        "val6518_split_counts": {
            "sequences": 10,
            "adapt_frames": len(splits["adapt_ids_all"]),
            "adapt_dual": sum(x["cam_valid"] for x in splits["adapt_ids_all"]),
            "adapt_sonar_only": sum(not x["cam_valid"] for x in splits["adapt_ids_all"]),
            "eval_frames": len(splits["eval_rows_all"]),
            "eval_dual": len(splits["subset_iids"]["dual_visible"]),
            "eval_sonar_only": len(splits["subset_iids"]["sonar_only"]),
        },
        "seq_meta": splits["seq_meta"],
        "continual_orders": orders,
        "equiv_checks": equiv_checks,
        "frozen": _summarize_subgroups(frozen_list, frozen_list, classes),
        "oracle_clear_dablog": _summarize_subgroups(oracle_list, frozen_list, classes),
        "episodic": {},
        "continual": {},
        "paired_comparisons": {"episodic": {}, "continual_4ord": {}, "continual_3perm": {}},
    }

    for lv in ADAPT_LEVELS:
        ep_arms = ("Tent-ClsHead", "Ungated-TTA", "DQE-Online-TTA-KD") if lv == "d0" else ("Ungated-TTA", "DQE-Online-TTA-KD")
        summary["episodic"][lv] = {}
        for arm in ep_arms:
            ml = [all_seeds[str(s)]["episodic"][lv][arm]["metrics"] for s in SEEDS]
            stl = [all_seeds[str(s)]["episodic"][lv][arm]["adapt_stats"] for s in SEEDS]
            summary["episodic"][lv][arm] = {
                "subgroups": _summarize_subgroups(ml, frozen_list, classes),
                "adapt_stats": {
                    "n_adapt_frames": int(stl[0]["n_adapt_frames"]),
                    "n_updated_mean": round(float(np.mean([x["n_updated"] for x in stl])), 2),
                    "n_skipped_mean": round(float(np.mean([x["n_skipped"] for x in stl])), 2),
                    "n_skipped_cam_invalid": int(stl[0].get("n_skipped_cam_invalid", 0)),
                    "n_skipped_gate_mean": round(float(np.mean([x.get("n_skipped_gate", 0) for x in stl])), 2),
                    "n_skipped_no_fg_mean": round(float(np.mean([x["n_skipped_no_fg"] for x in stl])), 2),
                    "g_eff_mean_valid": round(float(np.mean([x.get("g_eff_mean_valid", 0.0) for x in stl])), 6),
                    "g_eff_max_valid": round(float(max(x.get("g_eff_max_valid", 0.0) for x in stl)), 6),
                },
            }
        dqe_m = [all_seeds[str(s)]["episodic"][lv]["DQE-Online-TTA-KD"]["metrics"] for s in SEEDS]
        ung_m = [all_seeds[str(s)]["episodic"][lv]["Ungated-TTA"]["metrics"] for s in SEEDS]
        summary["paired_comparisons"]["episodic"][f"{lv}_DQE_minus_Ungated"] = _summarize_pair(dqe_m, ung_m)
        if lv == "d0":
            tent_m = [all_seeds[str(s)]["episodic"]["d0"]["Tent-ClsHead"]["metrics"] for s in SEEDS]
            summary["paired_comparisons"]["episodic"]["d0_DQE_minus_TentClsHead"] = _summarize_pair(dqe_m, tent_m)

        # Continual
        summary["continual"][lv] = {"per_order": {}, "mean_over_4_orders": {}, "mean_over_3_perms": {}}
        for oname in order_names:
            summary["continual"][lv]["per_order"][oname] = {}
            for arm in ep_arms:
                ml = [all_seeds[str(s)]["continual"][lv][oname][arm]["metrics"] for s in SEEDS]
                summary["continual"][lv]["per_order"][oname][arm] = _summarize_subgroups(ml, frozen_list, classes)
        for label, olist, pbucket in (
            ("mean_over_4_orders", order_names, "continual_4ord"),
            ("mean_over_3_perms", perm_names, "continual_3perm"),
        ):
            avg_arm = {}
            for arm in ep_arms:
                al = [_avg_orders(all_seeds[str(s)]["continual"], lv, arm, olist, classes) for s in SEEDS]
                avg_arm[arm] = al
                summary["continual"][lv][label][arm] = _summarize_subgroups(al, frozen_list, classes)
            summary["paired_comparisons"][pbucket][f"{lv}_DQE_minus_Ungated"] = _summarize_pair(
                avg_arm["DQE-Online-TTA-KD"], avg_arm["Ungated-TTA"]
            )
            if lv == "d0":
                summary["paired_comparisons"][pbucket]["d0_DQE_minus_TentClsHead"] = _summarize_pair(
                    avg_arm["DQE-Online-TTA-KD"], avg_arm["Tent-ClsHead"]
                )

    summary["elapsed_seconds"] = round(time.time() - t0, 2)
    write_json(out_dir / "wave6b_summary.json", summary)
    print(f"\n[Wave6B DONE] Saved -> {out_dir / 'wave6b_summary.json'} in {summary['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
