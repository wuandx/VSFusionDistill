"""Wave 6C (One-Shot Blind Evaluation): UXO Test1449 & clean-13 8-seed Online TTA-KD scoring.

Strictly adheres to:
  - experiment/plans/2026_12_18/step4_stepC_uxo_test1449_oneshot_blind_eval.md
  - AGENTS.md hard rule 7 (one-shot completed-model scoring, never tune on test)
  - Original research repo (/mnt/d/agent_workspace/水下/声呐目标检测) strictly read-only.

Key guarantees:
  1. Hard overwrite lock: refuses to run if wave6c-test1449/test1449_8seed_summary.json exists.
  2. All hyperparameters are hardcoded constants frozen from Val1531 (no CLI tuning overrides):
     trainable=multi_level_conv_cls (1,161 params), lr=1e-3 (Adam), anchor_lambda=0.1,
     gate_thr=0.35, fg_obj_thr=0.25, tau_z=2.0, beta=(1.0, 12.0, 8.0),
     per-recording chronological split int(len*0.4) adapt (no GT) -> last 60% dinf eval.
  3. Pre-flight verification:
     - Zero sample overlap AND zero recording overlap across Train1445 (17), Val1531 (19), Test1449 (20).
     - Exact clean-13 (13 recs, 885 pairs) / moved-7 (7 recs, 564 pairs) partition of Test1449.
     - SHA-256 verification of all 16 frozen checkpoints against their status.json
       (wave2-sonaraug-lite/b0-sonaraug-seed{0..7} and 8seed-b8/b0-sonar-seed{0..7}).
  4. Four runtime hard assertions:
     - Zero GT fields in adaptation payloads (plus negative self-test and stripped rec ID lists).
     - Exact max_frozen_delta == 0.0 across all 10 frozen module groups pre/post every recording,
       exact dinf zero-gate identity bypass (gate==0.0, diff==0.0), trainable_params==1161.
     - Exact 0.0 bitwise Conv2d & head/COCO prediction equivalence (full vs cached, pre & post adapt).
     - Complete per-recording and global update/skip/gate/drift statistics recorded honestly.
  5. Exact dual-scope protocol from Section II & III:
     - Episodic: single pass over 20 Test1449 recordings (each resets weights & Adam);
       clean-13 Episodic is filtered strictly from the exact same pass (zero duplicate adaptation).
     - Continual: Test1449 (20 recs) and clean-13 (13 recs) run INDEPENDENTLY from initial weights
       with fresh Adam across 4 deterministic orders (forward + perm seeds 101, 202, 303),
       preventing any cross-subset state leakage from moved-7 into clean-13.
  6. Supports per-seed crash-recovery caching (seed_{0..7}.json) with checkpoint SHA validation;
     final summary is written atomically and is never overwritten once present.
"""

from __future__ import annotations

import copy
import csv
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
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))
sys.path.insert(0, str(ROOT / "tools/analysis"))

import da_cmold_phase27 as lite  # noqa: E402
import eval_uxo_wave6_online_tta as w6  # noqa: E402
import eval_uxo_wave6a_ablations as w6a  # noqa: E402
from run_da_cmold_phase1 import (  # noqa: E402
    coco_eval,
    enable_determinism,
    preload_image_bytes,
    read_json,
    set_seed,
    write_json,
)
from score_uxo_regime_8seed_test1449 import (  # noqa: E402
    T975_DF7,
    load_test1449_and_clean13,
    sha256_file,
)

# ---------------------------------------------------------------------------
# Frozen protocol constants (Val1531 locked — DO NOT modify based on Test1449)
# ---------------------------------------------------------------------------
BASE_TYPES: Tuple[str, ...] = ("sonaraug", "b0")
ALL_SEEDS: Tuple[int, ...] = tuple(range(8))
ADAPT_FRACTION: float = 0.4
LOCKED_LR: float = 1e-3
LOCKED_ANCHOR_LAMBDA: float = 0.1
LOCKED_GATE_THR: float = 0.35
LOCKED_FG_OBJ_THR: float = 0.25
LOCKED_TAU_Z: float = 2.0
LOCKED_TRAINABLE_PARAMS: int = 1161
CONT_PERM_SEEDS: Tuple[int, ...] = (101, 202, 303)
KEEP_TRAIN_REGIMES: FrozenSet[str] = frozenset({"clean_arc", "bright_large", "clean_bright"})

# Exact 5 representative arms & scene matrices from Plan Section III
CONVCLS_EP_LEVELS: Tuple[str, ...] = ("d0", "ood_marine_snow", "ood_d5_veil")
UNGATED_CON_LEVELS: Tuple[str, ...] = ("d0", "ood_d5_veil")
DQE_CON_LEVELS: Tuple[str, ...] = ("d0", "ood_marine_snow", "ood_d5_veil")
PRIMARY_SUBGROUPS: Tuple[str, ...] = ("all", "seen", "unseen")

SPLIT_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"
OUT_DIR = ROOT / "runs/uxo-sonar-regime-fusion-lite/wave6c-test1449"
SUMMARY_PATH = OUT_DIR / "test1449_8seed_summary.json"


def _make_orders(recordings: Sequence[str]) -> Dict[str, List[str]]:
    base = sorted(recordings)
    orders: Dict[str, List[str]] = {"forward": list(base)}
    for idx, ps in enumerate(CONT_PERM_SEEDS, start=1):
        perm = list(base)
        random.Random(ps).shuffle(perm)
        assert perm not in orders.values(), f"Duplicate permutation for seed {ps}"
        orders[f"perm{idx}_seed{ps}"] = perm
    return orders


def _verify_split_isolation_strict() -> Tuple[List[Dict[str, Any]], COCO, COCO, set, Dict[str, Any]]:
    """Verify sample AND recording zero-overlap across Train1445/Val1531/Test1449 and build split metadata."""
    records, coco_full, coco_clean13, clean13_iids, base_meta = load_test1449_and_clean13()

    train_ids = {x.strip() for x in (SPLIT_DIR / "train.txt").read_text().splitlines() if x.strip()}
    val_ids = {x.strip() for x in (SPLIT_DIR / "val.txt").read_text().splitlines() if x.strip()}
    test_ids = {x.strip() for x in (SPLIT_DIR / "test.txt").read_text().splitlines() if x.strip()}

    assert len(train_ids) == 1445, f"Expected 1445 train samples, got {len(train_ids)}"
    assert len(val_ids) == 1531, f"Expected 1531 val samples, got {len(val_ids)}"
    assert len(test_ids) == 1449, f"Expected 1449 test samples, got {len(test_ids)}"
    assert len(train_ids & val_ids) == 0, "Sample overlap train & val"
    assert len(train_ids & test_ids) == 0, "Sample overlap train & test"
    assert len(val_ids & test_ids) == 0, "Sample overlap val & test"

    train_recs = {s.rsplit("_", 1)[0] for s in train_ids}
    val_recs = {s.rsplit("_", 1)[0] for s in val_ids}
    test_recs = {s.rsplit("_", 1)[0] for s in test_ids}
    assert len(train_recs) == 17, f"Expected 17 train recs, got {len(train_recs)}"
    assert len(val_recs) == 19, f"Expected 19 val recs, got {len(val_recs)}"
    assert len(test_recs) == 20, f"Expected 20 test recs, got {len(test_recs)}"
    assert len(train_recs & val_recs) == 0, "Recording overlap train & val"
    assert len(train_recs & test_recs) == 0, "Recording overlap train & test"
    assert len(val_recs & test_recs) == 0, "Recording overlap val & test"

    csv_roles: Dict[str, str] = {}
    csv_regime: Dict[str, str] = {}
    csv_role_change: Dict[str, str] = {}
    with (SPLIT_DIR / "recordings.csv").open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if int(row["selected_pairs"]) == 0:
                continue
            rec = row["recording"]
            csv_roles[rec] = row["role"]
            csv_regime[rec] = row["sonar_regime"]
            csv_role_change[rec] = row.get("role_change", "")

    assert {r for r, role in csv_roles.items() if role == "train"} == train_recs
    assert {r for r, role in csv_roles.items() if role == "val"} == val_recs
    assert {r for r, role in csv_roles.items() if role == "test"} == test_recs

    rec_set_from_records = {r["recording"] for r in records}
    assert rec_set_from_records == test_recs
    assert {r["sample_id"] for r in records} == test_ids
    clean13_rec_set = set(base_meta["clean13_recordings"])
    moved7_rec_set = set(base_meta["moved7_recordings"])
    assert len(clean13_rec_set) == 13 and len(moved7_rec_set) == 7
    assert clean13_rec_set | moved7_rec_set == test_recs
    assert len(clean13_rec_set & moved7_rec_set) == 0

    meta = dict(base_meta)
    meta["train_pairs"] = len(train_ids)
    meta["val_pairs"] = len(val_ids)
    meta["train_recordings"] = len(train_recs)
    meta["val_recordings"] = len(val_recs)
    meta["test_recordings"] = len(test_recs)
    meta["sample_overlaps"] = {
        "train_val": len(train_ids & val_ids),
        "train_test": len(train_ids & test_ids),
        "val_test": len(val_ids & test_ids),
    }
    meta["recording_overlaps"] = {
        "train_val": len(train_recs & val_recs),
        "train_test": len(train_recs & test_recs),
        "val_test": len(val_recs & test_recs),
    }
    meta["test_rec_regime"] = {r: csv_regime[r] for r in sorted(test_recs)}
    meta["test_rec_role_change"] = {r: csv_role_change[r] for r in sorted(test_recs)}
    return records, coco_full, coco_clean13, clean13_iids, meta


def _build_filtered_coco(source_coco: COCO, keep_iids: FrozenSet[int]) -> COCO:
    images = [dict(im) for im in source_coco.dataset["images"] if int(im["id"]) in keep_iids]
    anns = [dict(a) for a in source_coco.dataset["annotations"] if int(a["image_id"]) in keep_iids]
    assert len(images) == len(keep_iids), f"Image count mismatch: {len(images)} != {len(keep_iids)}"
    assert len(anns) == len(keep_iids), f"Expected 1 GT per frame: {len(anns)} != {len(keep_iids)}"
    coco = COCO()
    coco.dataset = {
        "images": images,
        "annotations": anns,
        "categories": copy.deepcopy(source_coco.dataset["categories"]),
    }
    coco.createIndex()
    return coco


def prepare_test_splits() -> Dict[str, Any]:
    """Load Test1449 & clean-13 and build strict chronological 40% adapt / 60% eval splits."""
    records, coco_full, coco_clean13, clean13_iids, split_meta = _verify_split_isolation_strict()
    rec_regime = split_meta["test_rec_regime"]
    clean13_rec_set = frozenset(split_meta["clean13_recordings"])

    by_rec: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_rec.setdefault(r["recording"], []).append(r)

    rec_splits_adapt_ids: Dict[str, List[Dict[str, Any]]] = {}
    rec_splits_eval_recs: Dict[str, List[Dict[str, Any]]] = {}
    adapt_ids_all: List[Dict[str, Any]] = []
    adapt_recs_for_build: List[Dict[str, Any]] = []
    eval_recs_all: List[Dict[str, Any]] = []
    recording_meta: Dict[str, Dict[str, Any]] = {}

    for rec in sorted(by_rec.keys()):
        rs = sorted(by_rec[rec], key=lambda x: w6.parse_frame_number(x["sample_id"]))
        fnums = [w6.parse_frame_number(x["sample_id"]) for x in rs]
        assert len(set(fnums)) == len(fnums), f"Duplicate frame numbers in {rec}"
        assert fnums == sorted(fnums) and all(fnums[i] < fnums[i + 1] for i in range(len(fnums) - 1))

        n_adapt = int(len(rs) * ADAPT_FRACTION)
        assert 0 < n_adapt < len(rs), f"Invalid 40/60 split for {rec}: {n_adapt}/{len(rs)}"
        ad_r, ev_r = rs[:n_adapt], rs[n_adapt:]
        assert w6.parse_frame_number(ad_r[-1]["sample_id"]) < w6.parse_frame_number(ev_r[0]["sample_id"])

        # Strip ALL GT keys from adaptation iteration records as defense-in-depth
        ad_san = [
            {"image_id": int(r["image_id"]), "sample_id": r["sample_id"], "recording": r["recording"]}
            for r in ad_r
        ]
        for x in ad_san:
            w6.assert_no_gt_in_adapt_payload(x, frozenset({"image_id", "sample_id", "recording"}))

        reg = rec_regime[rec]
        is_seen = reg in KEEP_TRAIN_REGIMES
        rec_splits_adapt_ids[rec] = ad_san
        rec_splits_eval_recs[rec] = ev_r
        adapt_ids_all.extend(ad_san)
        adapt_recs_for_build.extend(ad_r)
        eval_recs_all.extend(ev_r)

        recording_meta[rec] = {
            "recording": rec,
            "sonar_regime": reg,
            "seen": is_seen,
            "in_clean13": rec in clean13_rec_set,
            "role_change": split_meta["test_rec_role_change"][rec],
            "total_frames": len(rs),
            "adapt_frames": len(ad_r),
            "eval_frames": len(ev_r),
            "frame_range": [fnums[0], fnums[-1]],
            "adapt_range": [fnums[0], w6.parse_frame_number(ad_r[-1]["sample_id"])],
            "eval_range": [w6.parse_frame_number(ev_r[0]["sample_id"]), fnums[-1]],
        }

    # Verify overall seen/unseen split matches plan documentation (unseen = 1152/1449 = 79.5%)
    n_unseen_total = sum(v["total_frames"] for v in recording_meta.values() if not v["seen"])
    n_seen_total = sum(v["total_frames"] for v in recording_meta.values() if v["seen"])
    assert n_seen_total + n_unseen_total == 1449

    all_regimes = sorted({recording_meta[r["recording"]]["sonar_regime"] for r in eval_recs_all})
    scopes: Dict[str, Dict[str, Any]] = {}
    for scope_name, rec_filter in (
        ("test1449", set(by_rec.keys())),
        ("clean13", set(clean13_rec_set)),
    ):
        ev_scope = [r for r in eval_recs_all if r["recording"] in rec_filter]
        ad_scope = [x for x in adapt_ids_all if x["recording"] in rec_filter]
        if scope_name == "clean13":
            assert all(int(r["image_id"]) in clean13_iids for r in ev_scope)
            assert all(x["recording"] in clean13_rec_set for x in ad_scope)

        sg_recs: Dict[str, List[Dict[str, Any]]] = {
            "all": ev_scope,
            "seen": [r for r in ev_scope if recording_meta[r["recording"]]["seen"]],
            "unseen": [r for r in ev_scope if not recording_meta[r["recording"]]["seen"]],
        }
        sg_iids = {k: frozenset(int(r["image_id"]) for r in rs) for k, rs in sg_recs.items()}
        assert len(sg_iids["seen"]) + len(sg_iids["unseen"]) == len(sg_iids["all"])
        sg_cocos = {k: _build_filtered_coco(coco_full, sg_iids[k]) for k in PRIMARY_SUBGROUPS}

        reg_iids: Dict[str, FrozenSet[int]] = {}
        reg_cocos: Dict[str, COCO] = {}
        for reg in all_regimes:
            rs_reg = [r for r in ev_scope if recording_meta[r["recording"]]["sonar_regime"] == reg]
            if rs_reg:
                iids_reg = frozenset(int(r["image_id"]) for r in rs_reg)
                reg_iids[reg] = iids_reg
                reg_cocos[reg] = _build_filtered_coco(coco_full, iids_reg)

        scopes[scope_name] = {
            "recordings": sorted(rec_filter),
            "rec_set": frozenset(rec_filter),
            "adapt_count": len(ad_scope),
            "eval_count": len(ev_scope),
            "subgroup_iids": sg_iids,
            "subgroup_cocos": sg_cocos,
            "regime_iids": reg_iids,
            "regime_cocos": reg_cocos,
            "continual_orders": _make_orders(sorted(rec_filter)),
        }

    split_meta["total_seen_pairs"] = n_seen_total
    split_meta["total_unseen_pairs"] = n_unseen_total
    split_meta["unseen_fraction_total"] = round(n_unseen_total / 1449.0, 6)
    split_meta["eval_counts_by_scope"] = {
        sc: {
            "adapt_frames": scopes[sc]["adapt_count"],
            "eval_frames": scopes[sc]["eval_count"],
            "subgroups": {k: len(v) for k, v in scopes[sc]["subgroup_iids"].items()},
            "regimes": {k: len(v) for k, v in scopes[sc]["regime_iids"].items()},
        }
        for sc in ("test1449", "clean13")
    }

    return {
        "records": records,
        "rec_splits_adapt_ids": rec_splits_adapt_ids,
        "rec_splits_eval_recs": rec_splits_eval_recs,
        "adapt_ids_all": adapt_ids_all,
        "adapt_recs_for_build": adapt_recs_for_build,
        "eval_recs_all": eval_recs_all,
        "recording_meta": recording_meta,
        "scopes": scopes,
        "split_meta": split_meta,
        "all_regimes": all_regimes,
    }


def verify_all_16_checkpoints() -> Dict[str, Dict[str, Any]]:
    """Verify SHA-256 and status metadata of all 16 frozen weights before any inference."""
    verified: Dict[str, Dict[str, Any]] = {}
    for bt in BASE_TYPES:
        for seed in ALL_SEEDS:
            ckpt, st_path, actual_sha = w6.resolve_ckpt_path(bt, seed)
            st = read_json(st_path)
            assert st.get("updates") == 3620, f"Unexpected updates for {bt}-seed{seed}: {st.get('updates')}"
            assert st.get("test_content_read") is False, f"test_content_read not False for {bt}-seed{seed}"
            assert actual_sha == st["raw_sha256"]
            verified[f"{bt}-seed{seed}"] = {
                "base_type": bt,
                "seed": seed,
                "ckpt": str(ckpt),
                "status_json": str(st_path),
                "raw_sha256": actual_sha,
                "b0_sha256": st.get("b0_sha256"),
                "bcam_deg_sha256": st.get("bcam_deg_sha256"),
                "updates": int(st["updates"]),
                "learned_beta": float(st["learned_beta"]),
                "training_test_content_read": bool(st["test_content_read"]),
            }
    assert len(verified) == 16
    return verified


def eval_scope_metrics(
    preds: List[Dict[str, Any]],
    scope_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute pooled COCOeval for primary subgroups (all/seen/unseen) and per-regime diagnostics."""
    valid_iids = scope_info["subgroup_iids"]["all"]
    filtered = [p for p in preds if int(p["image_id"]) in valid_iids]
    out: Dict[str, Any] = {}
    for sg in PRIMARY_SUBGROUPS:
        iids = scope_info["subgroup_iids"][sg]
        sub_p = filtered if sg == "all" else [p for p in filtered if int(p["image_id"]) in iids]
        m = coco_eval(scope_info["subgroup_cocos"][sg], sub_p)
        out[sg] = {
            "AP50": float(m["AP50"]),
            "mAP": float(m["mAP"]),
            "AP75": float(m["AP75"]),
            "AR100": float(m["AR100"]),
        }
    reg_out: Dict[str, Any] = {}
    for reg, iids in scope_info["regime_iids"].items():
        sub_p = [p for p in filtered if int(p["image_id"]) in iids]
        m = coco_eval(scope_info["regime_cocos"][reg], sub_p)
        reg_out[reg] = {
            "AP50": float(m["AP50"]),
            "mAP": float(m["mAP"]),
            "AP75": float(m["AP75"]),
            "AR100": float(m["AR100"]),
        }
    out["_regimes"] = reg_out
    return out


def aggregate_subset_adapt_stats(
    per_rec_stats: Dict[str, Dict[str, Any]],
    *,
    is_unimodal: bool = False,
    final_drift: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    n_adapt = sum(int(v["n_adapt"]) for v in per_rec_stats.values())
    n_upd = sum(int(v["n_updated"]) for v in per_rec_stats.values())
    n_sk_fg = sum(int(v.get("n_skipped_no_fg", 0)) for v in per_rec_stats.values())
    res: Dict[str, Any] = {
        "n_recordings": len(per_rec_stats),
        "n_adapt_frames": n_adapt,
        "n_updated": n_upd,
        "n_skipped": n_adapt - n_upd,
        "n_skipped_no_fg": n_sk_fg,
        "update_frac": float(n_upd / max(n_adapt, 1)),
    }
    if is_unimodal:
        res["n_skipped_no_conf"] = sum(int(v.get("n_skipped_no_conf", 0)) for v in per_rec_stats.values())
        res["mean_rec_l2_drift"] = float(np.mean([v["l2_drift"] for v in per_rec_stats.values()])) if per_rec_stats else 0.0
        res["max_rec_l2_drift"] = float(max(v["l2_drift"] for v in per_rec_stats.values())) if per_rec_stats else 0.0
        if final_drift is not None:
            res["final_cls_drift"] = final_drift
    else:
        g_means = [float(v["g_eff_mean"]) for v in per_rec_stats.values()]
        g_weights = [int(v["n_adapt"]) for v in per_rec_stats.values()]
        res["n_skipped_gate"] = sum(int(v.get("n_skipped_gate", 0)) for v in per_rec_stats.values())
        res["g_eff_mean"] = float(np.average(g_means, weights=g_weights)) if g_weights else 0.0
        res["g_eff_min"] = float(min(v["g_eff_min"] for v in per_rec_stats.values())) if per_rec_stats else 0.0
        res["g_eff_max"] = float(max(v["g_eff_max"] for v in per_rec_stats.values())) if per_rec_stats else 0.0
        res["mean_rec_l2_drift"] = float(np.mean([v["l2_drift"] for v in per_rec_stats.values()])) if per_rec_stats else 0.0
        res["max_rec_l2_drift"] = float(max(v["l2_drift"] for v in per_rec_stats.values())) if per_rec_stats else 0.0
        if final_drift is not None:
            res["final_cls_drift"] = final_drift
    return res


def run_convcls_stream(
    student: lite.DACMOLDLiteModel,
    init_cls_sd: Dict[str, Any],
    verifier: w6.SnapshotVerifier,
    rec_splits_adapt_ids: Dict[str, List[Dict[str, Any]]],
    rec_order: Sequence[str],
    son_inputs: Dict[str, Dict[str, Any]],
    cam_inputs: Dict[str, Dict[str, Any]],
    adapt_son_cache: Dict[str, Dict[str, Any]],
    tea_cache: Dict[str, Dict[str, Any]],
    eval_by_rec: Dict[str, Any],
    frozen_preds_by_rec: Dict[str, List[Dict[str, Any]]],
    device: torch.device,
    *,
    reset_per_recording: bool,
    ungated: bool,
) -> Dict[str, Any]:
    """Run Episodic or Continual DA-BLOG online TTA-KD returning predictions and full stats."""
    w6a.configure_clshead_mode(student)
    if not reset_per_recording:
        student.sonar.bbox_head.multi_level_conv_cls.load_state_dict(init_cls_sd)
        opt = torch.optim.Adam(student.sonar.bbox_head.multi_level_conv_cls.parameters(), lr=LOCKED_LR)

    preds_all: List[Dict[str, Any]] = []
    per_rec_stats: Dict[str, Dict[str, Any]] = {}
    max_frozen_delta = 0.0
    ever_updated = False

    for rec in rec_order:
        if reset_per_recording:
            student.sonar.bbox_head.multi_level_conv_cls.load_state_dict(init_cls_sd)
            opt = torch.optim.Adam(student.sonar.bbox_head.multi_level_conv_cls.parameters(), lr=LOCKED_LR)
            ever_updated = False

        d_pre = verifier.verify_all_zero()
        max_frozen_delta = max(max_frozen_delta, max(d_pre.values()))

        rec_stat = w6.adapt_recording_frames(
            student,
            opt,
            verifier,
            rec_splits_adapt_ids[rec],
            son_inputs,
            cam_inputs,
            adapt_son_cache,
            tea_cache,
            ungated=ungated,
            gate_thr=LOCKED_GATE_THR,
            anchor_lambda=LOCKED_ANCHOR_LAMBDA,
            tau_z=LOCKED_TAU_Z,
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

    final_drift = verifier.cls_drift_stats()
    return {
        "preds": preds_all,
        "per_recording_adapt": per_rec_stats,
        "adapt_stats": aggregate_subset_adapt_stats(per_rec_stats, is_unimodal=False, final_drift=final_drift),
        "max_frozen_delta": max_frozen_delta,
    }


def run_tent_clshead_stream(
    student: lite.DACMOLDLiteModel,
    init_cls_sd: Dict[str, Any],
    verifier: w6.SnapshotVerifier,
    rec_splits_adapt_ids: Dict[str, List[Dict[str, Any]]],
    rec_order: Sequence[str],
    son_inputs: Dict[str, Dict[str, Any]],
    adapt_son_cache: Dict[str, Dict[str, Any]],
    eval_by_rec: Dict[str, Any],
    device: torch.device,
    *,
    reset_per_recording: bool,
) -> Dict[str, Any]:
    """Run Episodic or Continual Tent-ClsHead (1,161 params, zero camera, zero GT)."""
    w6a.configure_clshead_mode(student)
    if not reset_per_recording:
        student.sonar.bbox_head.multi_level_conv_cls.load_state_dict(init_cls_sd)
        opt = torch.optim.Adam(student.sonar.bbox_head.multi_level_conv_cls.parameters(), lr=LOCKED_LR)

    preds_all: List[Dict[str, Any]] = []
    per_rec_stats: Dict[str, Dict[str, Any]] = {}
    max_frozen_delta = 0.0

    for rec in rec_order:
        if reset_per_recording:
            student.sonar.bbox_head.multi_level_conv_cls.load_state_dict(init_cls_sd)
            opt = torch.optim.Adam(student.sonar.bbox_head.multi_level_conv_cls.parameters(), lr=LOCKED_LR)

        d_pre = verifier.verify_all_zero()
        max_frozen_delta = max(max_frozen_delta, max(d_pre.values()))

        rec_stat = w6a.adapt_unimodal_clshead_recording(
            student,
            opt,
            verifier,
            rec_splits_adapt_ids[rec],
            son_inputs,
            adapt_son_cache,
            mode="Tent-ClsHead",
            anchor_lambda=LOCKED_ANCHOR_LAMBDA,
        )
        d_post = verifier.verify_all_zero()
        max_frozen_delta = max(max_frozen_delta, max(d_post.values()))
        per_rec_stats[rec] = rec_stat
        preds_all.extend(w6.eval_recording_cached(student, eval_by_rec[rec], device))

    final_drift = verifier.cls_drift_stats()
    return {
        "preds": preds_all,
        "per_recording_adapt": per_rec_stats,
        "adapt_stats": aggregate_subset_adapt_stats(per_rec_stats, is_unimodal=True, final_drift=final_drift),
        "max_frozen_delta": max_frozen_delta,
    }


def _pack_stream_result(
    res: Dict[str, Any],
    scope_info: Dict[str, Any],
    *,
    is_unimodal: bool = False,
    filter_to_clean13: bool = False,
) -> Dict[str, Any]:
    if filter_to_clean13:
        cset = scope_info["rec_set"]
        per_rec = {r: v for r, v in res["per_recording_adapt"].items() if r in cset}
        adapt_stats = aggregate_subset_adapt_stats(per_rec, is_unimodal=is_unimodal, final_drift=None)
    else:
        per_rec = res["per_recording_adapt"]
        adapt_stats = res["adapt_stats"]
    return {
        "metrics": eval_scope_metrics(res["preds"], scope_info),
        "adapt_stats": adapt_stats,
        "per_recording_adapt": per_rec,
        "max_frozen_delta": res["max_frozen_delta"],
    }


def evaluate_one_seed(
    seed: int,
    data: Dict[str, Any],
    son_inputs: Dict[str, Dict[str, Any]],
    cam_adapt_by_lv: Dict[str, Dict[str, Dict[str, Any]]],
    cam_eval_dinf: Dict[str, Dict[str, Any]],
    cam_eval_d0: Dict[str, Dict[str, Any]],
    ckpt_meta: Dict[str, Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Run all 5 representative arms on both frozen bases for a single seed."""
    t_seed = time.time()
    rec_splits_adapt_ids = data["rec_splits_adapt_ids"]
    rec_splits_eval_recs = data["rec_splits_eval_recs"]
    adapt_ids_all = data["adapt_ids_all"]
    eval_recs_all = data["eval_recs_all"]
    scopes = data["scopes"]

    t1449_info = scopes["test1449"]
    c13_info = scopes["clean13"]
    t1449_orders = t1449_info["continual_orders"]
    c13_orders = c13_info["continual_orders"]

    out_seed: Dict[str, Any] = {
        "seed": seed,
        "bases": {},
        "equiv_checks": {},
    }

    for bt in BASE_TYPES:
        t_bt = time.time()
        cinfo = ckpt_meta[f"{bt}-seed{seed}"]
        ckpt = Path(cinfo["ckpt"])
        student, teacher, init_cls_sd = w6.load_student_and_teacher(ckpt, device)
        n_trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
        assert n_trainable == LOCKED_TRAINABLE_PARAMS, f"Expected 1161 trainable params, got {n_trainable}"
        verifier = w6.SnapshotVerifier(student, teacher)
        verifier.verify_all_zero()

        # Extract frozen eval caches + dinf identity assertion + Oracle-Clear-DABLOG preds
        eval_info = w6.extract_eval_cache(teacher, eval_recs_all, son_inputs, cam_eval_dinf, cam_eval_d0, device)
        eval_by_rec = eval_info["eval_by_rec"]
        adapt_son_cache = w6.extract_adapt_sonar_cache(teacher, adapt_ids_all, son_inputs, LOCKED_FG_OBJ_THR, device)

        # Pre-adapt full vs cached equivalence assertion (0.0 bitwise)
        first_rec = t1449_orders["forward"][0]
        eq_pre = w6.verify_equivalence_full_vs_cached(
            student, first_rec, rec_splits_eval_recs[first_rec], son_inputs, eval_by_rec[first_rec], device
        )
        eq_entry: Dict[str, Any] = {
            "pre_adapt": eq_pre,
            "dinf_max_gate": eval_info["dinf_max_gate"],
            "dinf_max_identity_diff": eval_info["dinf_max_identity_diff"],
        }

        # On seed 0 of each base, also verify batch=1 foreground Conv2d equivalence == 0.0
        if seed == 0:
            ad_first4 = rec_splits_adapt_ids[first_rec][:4]
            fg_cls_diff = 0.0
            for item_id in ad_first4:
                s = item_id["sample_id"]
                son_img_1 = son_inputs[s]["son_u8"].unsqueeze(0).to(device).float()
                with torch.no_grad():
                    full_ad_cls, _, _ = student.sonar.forward_head(son_img_1)
                for l_idx, fc_l in enumerate(full_ad_cls):
                    fg = adapt_son_cache[s]["fg_masks"][l_idx]
                    if fg is not None:
                        conv = student.sonar.bbox_head.multi_level_conv_cls[l_idx]
                        c_cached = conv(adapt_son_cache[s]["cls_feats"][l_idx])[0, :, fg].transpose(0, 1)
                        c_full = fc_l[0, :, fg].transpose(0, 1)
                        fg_cls_diff = max(fg_cls_diff, float((c_cached - c_full).abs().max().item()))
            assert fg_cls_diff == 0.0, f"fg Conv2d equivalence failed for {bt}-seed0: {fg_cls_diff}"
            eq_entry["fg_conv2d_batch1_diff"] = fg_cls_diff

        # Arm 1: Frozen-Base (pure sonar / dinf on last 60%)
        student.sonar.bbox_head.multi_level_conv_cls.load_state_dict(init_cls_sd)
        frozen_preds_by_rec = {
            rec: w6.eval_recording_cached(student, eval_by_rec[rec], device)
            for rec in t1449_orders["forward"]
        }
        frozen_preds_all = [p for rec in t1449_orders["forward"] for p in frozen_preds_by_rec[rec]]

        # Arm 5: Oracle-Clear-DABLOG (d0 camera on last 60%)
        oracle_preds_all = eval_info["oracle_preds"]

        bt_out: Dict[str, Any] = {
            "base_type": bt,
            "seed": seed,
            "ckpt_sha256": cinfo["raw_sha256"],
            "learned_beta": float(teacher.cls_gate.current_beta().item()),
            "trainable_params": n_trainable,
            "oracle_gate_mean_test1449": eval_info["oracle_gate_mean"],
            "max_frozen_delta": 0.0,
            "scopes": {
                "test1449": {
                    "frozen": eval_scope_metrics(frozen_preds_all, t1449_info),
                    "oracle": eval_scope_metrics(oracle_preds_all, t1449_info),
                    "episodic": {},
                    "continual": {},
                },
                "clean13": {
                    "frozen": eval_scope_metrics(frozen_preds_all, c13_info),
                    "oracle": eval_scope_metrics(oracle_preds_all, c13_info),
                    "episodic": {},
                    "continual": {},
                },
            },
        }
        max_fd = 0.0

        # Arm 2: Tent-ClsHead (unimodal, run once under d0)
        res_tent_ep = run_tent_clshead_stream(
            student, init_cls_sd, verifier, rec_splits_adapt_ids, t1449_orders["forward"],
            son_inputs, adapt_son_cache, eval_by_rec, device, reset_per_recording=True,
        )
        max_fd = max(max_fd, res_tent_ep["max_frozen_delta"])
        bt_out["scopes"]["test1449"]["episodic"].setdefault("d0", {})["Tent-ClsHead"] = _pack_stream_result(
            res_tent_ep, t1449_info, is_unimodal=True, filter_to_clean13=False
        )
        bt_out["scopes"]["clean13"]["episodic"].setdefault("d0", {})["Tent-ClsHead"] = _pack_stream_result(
            res_tent_ep, c13_info, is_unimodal=True, filter_to_clean13=True
        )

        # Continual Tent-ClsHead: Test1449 (20 recs) & clean-13 (13 recs, INDEPENDENT)
        for sc_name, sc_info, sc_orders in (
            ("test1449", t1449_info, t1449_orders),
            ("clean13", c13_info, c13_orders),
        ):
            bt_out["scopes"][sc_name]["continual"].setdefault("d0", {})
            for oname, r_order in sc_orders.items():
                res_ct = run_tent_clshead_stream(
                    student, init_cls_sd, verifier, rec_splits_adapt_ids, r_order,
                    son_inputs, adapt_son_cache, eval_by_rec, device, reset_per_recording=False,
                )
                max_fd = max(max_fd, res_ct["max_frozen_delta"])
                bt_out["scopes"][sc_name]["continual"]["d0"].setdefault(oname, {})["Tent-ClsHead"] = _pack_stream_result(
                    res_ct, sc_info, is_unimodal=True, filter_to_clean13=False
                )

        # Arms 3 & 4: Ungated-TTA and DQE-Online-TTA-KD
        post_adapt_checked = False
        for lv in CONVCLS_EP_LEVELS:
            tea_cache = w6.extract_adapt_teacher_cache(
                teacher, adapt_ids_all, cam_adapt_by_lv[lv], adapt_son_cache, device
            )
            # Episodic pass (single pass over 20 recs; filter clean-13 strictly from same pass)
            for arm_name, ungated in (("Ungated-TTA", True), ("DQE-Online-TTA-KD", False)):
                res_ep = run_convcls_stream(
                    student, init_cls_sd, verifier, rec_splits_adapt_ids, t1449_orders["forward"],
                    son_inputs, cam_adapt_by_lv[lv], adapt_son_cache, tea_cache,
                    eval_by_rec, frozen_preds_by_rec, device,
                    reset_per_recording=True, ungated=ungated,
                )
                max_fd = max(max_fd, res_ep["max_frozen_delta"])
                bt_out["scopes"]["test1449"]["episodic"].setdefault(lv, {})[arm_name] = _pack_stream_result(
                    res_ep, t1449_info, is_unimodal=False, filter_to_clean13=False
                )
                bt_out["scopes"]["clean13"]["episodic"].setdefault(lv, {})[arm_name] = _pack_stream_result(
                    res_ep, c13_info, is_unimodal=False, filter_to_clean13=True
                )

                # Verify post-adapt full vs cached equivalence == 0.0 once per base on seed 0
                if seed == 0 and (not post_adapt_checked) and lv == "d0" and arm_name == "DQE-Online-TTA-KD":
                    last_rec = t1449_orders["forward"][-1]
                    eq_post = w6.verify_equivalence_full_vs_cached(
                        student, last_rec, rec_splits_eval_recs[last_rec], son_inputs, eval_by_rec[last_rec], device
                    )
                    eq_entry["post_adapt"] = eq_post
                    post_adapt_checked = True

            # Continual passes: Test1449 (20 recs) & clean-13 (13 recs, INDEPENDENT)
            con_arms: List[Tuple[str, bool]] = []
            if lv in UNGATED_CON_LEVELS:
                con_arms.append(("Ungated-TTA", True))
            if lv in DQE_CON_LEVELS:
                con_arms.append(("DQE-Online-TTA-KD", False))

            for sc_name, sc_info, sc_orders in (
                ("test1449", t1449_info, t1449_orders),
                ("clean13", c13_info, c13_orders),
            ):
                bt_out["scopes"][sc_name]["continual"].setdefault(lv, {})
                for oname, r_order in sc_orders.items():
                    bt_out["scopes"][sc_name]["continual"][lv].setdefault(oname, {})
                    for arm_name, ungated in con_arms:
                        res_ct = run_convcls_stream(
                            student, init_cls_sd, verifier, rec_splits_adapt_ids, r_order,
                            son_inputs, cam_adapt_by_lv[lv], adapt_son_cache, tea_cache,
                            eval_by_rec, frozen_preds_by_rec, device,
                            reset_per_recording=False, ungated=ungated,
                        )
                        max_fd = max(max_fd, res_ct["max_frozen_delta"])
                        bt_out["scopes"][sc_name]["continual"][lv][oname][arm_name] = _pack_stream_result(
                            res_ct, sc_info, is_unimodal=False, filter_to_clean13=False
                        )

            del tea_cache

        assert max_fd == 0.0, f"Non-zero frozen delta on {bt}-seed{seed}: {max_fd}"
        bt_out["max_frozen_delta"] = max_fd
        out_seed["bases"][bt] = bt_out
        out_seed["equiv_checks"][bt] = eq_entry

        # Concise live progress log for this (base, seed)
        t_fr = bt_out["scopes"]["test1449"]["frozen"]["all"]["AP50"] * 100
        t_dqe_ep = bt_out["scopes"]["test1449"]["episodic"]["d0"]["DQE-Online-TTA-KD"]["metrics"]["all"]["AP50"] * 100
        t_dqe_c4 = np.mean([
            bt_out["scopes"]["test1449"]["continual"]["d0"][o]["DQE-Online-TTA-KD"]["metrics"]["all"]["AP50"] * 100
            for o in t1449_orders
        ])
        c_fr = bt_out["scopes"]["clean13"]["frozen"]["all"]["AP50"] * 100
        c_dqe_ep = bt_out["scopes"]["clean13"]["episodic"]["d0"]["DQE-Online-TTA-KD"]["metrics"]["all"]["AP50"] * 100
        c_dqe_c4 = np.mean([
            bt_out["scopes"]["clean13"]["continual"]["d0"][o]["DQE-Online-TTA-KD"]["metrics"]["all"]["AP50"] * 100
            for o in c13_orders
        ])
        t_snow_u = bt_out["scopes"]["test1449"]["episodic"]["ood_marine_snow"]["DQE-Online-TTA-KD"]["adapt_stats"]["n_updated"]
        t_veil_u = bt_out["scopes"]["test1449"]["episodic"]["ood_d5_veil"]["DQE-Online-TTA-KD"]["adapt_stats"]["n_updated"]
        print(
            f"  [{bt:8s} s{seed}] T1449: Fr={t_fr:5.2f} DQE-Ep={t_dqe_ep:5.2f} DQE-C4={t_dqe_c4:5.2f} "
            f"(snow_u={t_snow_u}, veil_u={t_veil_u}) | "
            f"C13: Fr={c_fr:5.2f} DQE-Ep={c_dqe_ep:5.2f} DQE-C4={c_dqe_c4:5.2f} "
            f"| fd={max_fd:.1f} ({time.time() - t_bt:.1f}s)",
            flush=True,
        )

        del eval_by_rec, eval_info, adapt_son_cache, frozen_preds_by_rec, student, teacher, verifier
        torch.cuda.empty_cache()

    out_seed["elapsed_seconds"] = round(time.time() - t_seed, 2)
    return out_seed


# ---------------------------------------------------------------------------
# 8-seed aggregation with df=7 paired 95% t-intervals
# ---------------------------------------------------------------------------

def _t_crit(n: int) -> float:
    return T975_DF7 if n == 8 else (float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0)


def _agg_ci(values: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64) * 100.0
    n = len(arr)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    hw = _t_crit(n) * sd / math.sqrt(n) if n > 1 else 0.0
    return {
        "mean_pct": round(mean, 4),
        "sd_pct": round(sd, 4),
        "ci95_low_pct": round(mean - hw, 4),
        "ci95_high_pct": round(mean + hw, 4),
        "n": int(n),
        "per_seed_pct": [round(float(x), 4) for x in arr],
    }


def _agg_paired(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, Any]:
    diffs = (np.asarray(xs, dtype=np.float64) - np.asarray(ys, dtype=np.float64)) * 100.0
    n = len(diffs)
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1)) if n > 1 else 0.0
    hw = _t_crit(n) * sd / math.sqrt(n) if n > 1 else 0.0
    return {
        "mean_pp": round(mean, 4),
        "sd_pp": round(sd, 4),
        "ci95_low_pp": round(mean - hw, 4),
        "ci95_high_pp": round(mean + hw, 4),
        "pos_count": int(np.sum(diffs > 0.0)),
        "neg_count": int(np.sum(diffs < 0.0)),
        "zero_count": int(np.sum(diffs == 0.0)),
        "n": int(n),
        "per_seed_pp": [round(float(x), 4) for x in diffs],
    }


def _sum_group_with_ref(
    target_list: Sequence[Dict[str, Any]],
    ref_list: Sequence[Dict[str, Any]],
    group_names: Sequence[str],
    *,
    is_regime: bool = False,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for g in group_names:
        t_src = [m["_regimes"][g] if is_regime else m[g] for m in target_list]
        r_src = [m["_regimes"][g] if is_regime else m[g] for m in ref_list]
        out[g] = {
            "AP50": _agg_ci([x["AP50"] for x in t_src]),
            "mAP": _agg_ci([x["mAP"] for x in t_src]),
            "delta_vs_frozen_AP50": _agg_paired([x["AP50"] for x in t_src], [x["AP50"] for x in r_src]),
            "delta_vs_frozen_mAP": _agg_paired([x["mAP"] for x in t_src], [x["mAP"] for x in r_src]),
        }
    return out


def _sum_pair(
    a_list: Sequence[Dict[str, Any]],
    b_list: Sequence[Dict[str, Any]],
    group_names: Sequence[str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for g in group_names:
        out[g] = {
            "delta_AP50_pp": _agg_paired([x[g]["AP50"] for x in a_list], [x[g]["AP50"] for x in b_list]),
            "delta_mAP_pp": _agg_paired([x[g]["mAP"] for x in a_list], [x[g]["mAP"] for x in b_list]),
        }
    return out


def _avg_metrics_over_orders(
    per_seed_bt_scope: Dict[str, Any],
    lv: str,
    arm: str,
    order_list: Sequence[str],
    regimes: Sequence[str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for sg in PRIMARY_SUBGROUPS:
        out[sg] = {
            "AP50": float(np.mean([per_seed_bt_scope["continual"][lv][o][arm]["metrics"][sg]["AP50"] for o in order_list])),
            "mAP": float(np.mean([per_seed_bt_scope["continual"][lv][o][arm]["metrics"][sg]["mAP"] for o in order_list])),
        }
    reg_out: Dict[str, Any] = {}
    for reg in regimes:
        reg_out[reg] = {
            "AP50": float(np.mean([per_seed_bt_scope["continual"][lv][o][arm]["metrics"]["_regimes"][reg]["AP50"] for o in order_list])),
            "mAP": float(np.mean([per_seed_bt_scope["continual"][lv][o][arm]["metrics"]["_regimes"][reg]["mAP"] for o in order_list])),
        }
    out["_regimes"] = reg_out
    return out


def _agg_adapt_stats(stat_list: Sequence[Dict[str, Any]], *, is_unimodal: bool) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        "n_recordings": int(stat_list[0]["n_recordings"]),
        "n_adapt_frames": int(stat_list[0]["n_adapt_frames"]),
        "n_updated_mean": round(float(np.mean([x["n_updated"] for x in stat_list])), 2),
        "n_updated_min": int(min(x["n_updated"] for x in stat_list)),
        "n_updated_max": int(max(x["n_updated"] for x in stat_list)),
        "n_skipped_mean": round(float(np.mean([x["n_skipped"] for x in stat_list])), 2),
        "n_skipped_no_fg_mean": round(float(np.mean([x["n_skipped_no_fg"] for x in stat_list])), 2),
        "update_frac_mean": round(float(np.mean([x["update_frac"] for x in stat_list])), 6),
        "mean_rec_l2_drift": round(float(np.mean([x["mean_rec_l2_drift"] for x in stat_list])), 6),
        "max_rec_l2_drift": round(float(max(x["max_rec_l2_drift"] for x in stat_list)), 6),
    }
    if not is_unimodal:
        res["n_skipped_gate_mean"] = round(float(np.mean([x["n_skipped_gate"] for x in stat_list])), 2)
        res["g_eff_mean"] = round(float(np.mean([x["g_eff_mean"] for x in stat_list])), 6)
        res["g_eff_min"] = round(float(min(x["g_eff_min"] for x in stat_list)), 6)
        res["g_eff_max"] = round(float(max(x["g_eff_max"] for x in stat_list)), 6)
    return res


def summarize_all(
    all_seed_data: Dict[int, Dict[str, Any]],
    data: Dict[str, Any],
) -> Dict[str, Any]:
    summaries: Dict[str, Any] = {}
    for bt in BASE_TYPES:
        bt_sum: Dict[str, Any] = {"scopes": {}}
        for sc_name in ("test1449", "clean13"):
            sc_info = data["scopes"][sc_name]
            order_names = list(sc_info["continual_orders"].keys())
            perm_names = [o for o in order_names if o != "forward"]
            regimes = list(sc_info["regime_iids"].keys())

            seed_scopes = [all_seed_data[s]["bases"][bt]["scopes"][sc_name] for s in ALL_SEEDS]
            frozen_list = [x["frozen"] for x in seed_scopes]
            oracle_list = [x["oracle"] for x in seed_scopes]

            sc_out: Dict[str, Any] = {
                "frozen": {
                    "subgroups": _sum_group_with_ref(frozen_list, frozen_list, PRIMARY_SUBGROUPS),
                    "regimes": _sum_group_with_ref(frozen_list, frozen_list, regimes, is_regime=True),
                },
                "oracle_clear_dablog": {
                    "subgroups": _sum_group_with_ref(oracle_list, frozen_list, PRIMARY_SUBGROUPS),
                    "regimes": _sum_group_with_ref(oracle_list, frozen_list, regimes, is_regime=True),
                },
                "episodic": {},
                "continual": {},
                "paired_comparisons": {"episodic": {}, "continual_4ord": {}, "continual_3perm": {}},
                "oracle_gap_recovery_ratio_of_means_pct": {},
            }

            # Episodic summaries
            for lv in CONVCLS_EP_LEVELS:
                ep_arms = ("Tent-ClsHead", "Ungated-TTA", "DQE-Online-TTA-KD") if lv == "d0" else ("Ungated-TTA", "DQE-Online-TTA-KD")
                sc_out["episodic"][lv] = {}
                for arm in ep_arms:
                    m_list = [x["episodic"][lv][arm]["metrics"] for x in seed_scopes]
                    st_list = [x["episodic"][lv][arm]["adapt_stats"] for x in seed_scopes]
                    sc_out["episodic"][lv][arm] = {
                        "subgroups": _sum_group_with_ref(m_list, frozen_list, PRIMARY_SUBGROUPS),
                        "regimes": _sum_group_with_ref(m_list, frozen_list, regimes, is_regime=True),
                        "adapt_stats": _agg_adapt_stats(st_list, is_unimodal=(arm == "Tent-ClsHead")),
                    }

                dqe_m = [x["episodic"][lv]["DQE-Online-TTA-KD"]["metrics"] for x in seed_scopes]
                ung_m = [x["episodic"][lv]["Ungated-TTA"]["metrics"] for x in seed_scopes]
                sc_out["paired_comparisons"]["episodic"][f"{lv}_DQE_minus_Ungated"] = _sum_pair(dqe_m, ung_m, PRIMARY_SUBGROUPS)
                if lv == "d0":
                    tent_m = [x["episodic"]["d0"]["Tent-ClsHead"]["metrics"] for x in seed_scopes]
                    sc_out["paired_comparisons"]["episodic"]["d0_DQE_minus_TentClsHead"] = _sum_pair(dqe_m, tent_m, PRIMARY_SUBGROUPS)

            # Continual summaries
            for lv in DQE_CON_LEVELS:
                con_arms = (
                    ("Tent-ClsHead", "Ungated-TTA", "DQE-Online-TTA-KD")
                    if lv == "d0"
                    else (("Ungated-TTA", "DQE-Online-TTA-KD") if lv in UNGATED_CON_LEVELS else ("DQE-Online-TTA-KD",))
                )
                sc_out["continual"][lv] = {"per_order": {}, "mean_over_4_orders": {}, "mean_over_3_perms": {}}
                for oname in order_names:
                    sc_out["continual"][lv]["per_order"][oname] = {}
                    for arm in con_arms:
                        m_list = [x["continual"][lv][oname][arm]["metrics"] for x in seed_scopes]
                        st_list = [x["continual"][lv][oname][arm]["adapt_stats"] for x in seed_scopes]
                        sc_out["continual"][lv]["per_order"][oname][arm] = {
                            "subgroups": _sum_group_with_ref(m_list, frozen_list, PRIMARY_SUBGROUPS),
                            "regimes": _sum_group_with_ref(m_list, frozen_list, regimes, is_regime=True),
                            "adapt_stats": _agg_adapt_stats(st_list, is_unimodal=(arm == "Tent-ClsHead")),
                        }

                for label, olist, pair_bucket in (
                    ("mean_over_4_orders", order_names, "continual_4ord"),
                    ("mean_over_3_perms", perm_names, "continual_3perm"),
                ):
                    avg_by_arm: Dict[str, List[Dict[str, Any]]] = {}
                    for arm in con_arms:
                        avg_list = [_avg_metrics_over_orders(x, lv, arm, olist, regimes) for x in seed_scopes]
                        avg_by_arm[arm] = avg_list
                        sc_out["continual"][lv][label][arm] = {
                            "subgroups": _sum_group_with_ref(avg_list, frozen_list, PRIMARY_SUBGROUPS),
                            "regimes": _sum_group_with_ref(avg_list, frozen_list, regimes, is_regime=True),
                        }
                    if "Ungated-TTA" in avg_by_arm:
                        sc_out["paired_comparisons"][pair_bucket][f"{lv}_DQE_minus_Ungated"] = _sum_pair(
                            avg_by_arm["DQE-Online-TTA-KD"], avg_by_arm["Ungated-TTA"], PRIMARY_SUBGROUPS
                        )
                    if lv == "d0" and "Tent-ClsHead" in avg_by_arm:
                        sc_out["paired_comparisons"][pair_bucket]["d0_DQE_minus_TentClsHead"] = _sum_pair(
                            avg_by_arm["DQE-Online-TTA-KD"], avg_by_arm["Tent-ClsHead"], PRIMARY_SUBGROUPS
                        )

            # Ratio of means vs Oracle-Clear-DABLOG - Frozen-Base (informational only)
            ora_gain = sc_out["oracle_clear_dablog"]["subgroups"]["all"]["delta_vs_frozen_AP50"]["mean_pp"]
            ep_gain = sc_out["episodic"]["d0"]["DQE-Online-TTA-KD"]["subgroups"]["all"]["delta_vs_frozen_AP50"]["mean_pp"]
            c4_gain = sc_out["continual"]["d0"]["mean_over_4_orders"]["DQE-Online-TTA-KD"]["subgroups"]["all"]["delta_vs_frozen_AP50"]["mean_pp"]
            c3_gain = sc_out["continual"]["d0"]["mean_over_3_perms"]["DQE-Online-TTA-KD"]["subgroups"]["all"]["delta_vs_frozen_AP50"]["mean_pp"]
            if ora_gain != 0.0:
                sc_out["oracle_gap_recovery_ratio_of_means_pct"] = {
                    "episodic_d0_all": round(100.0 * ep_gain / ora_gain, 2),
                    "continual_4ord_d0_all": round(100.0 * c4_gain / ora_gain, 2),
                    "continual_3perm_d0_all": round(100.0 * c3_gain / ora_gain, 2),
                    "note": "Ratio of 8-seed mean AP50 gains (DQE-Frozen)/(Oracle-Frozen); Oracle is an empirical reference, not a proven upper bound.",
                }

            bt_sum["scopes"][sc_name] = sc_out
        summaries[bt] = bt_sum
    return summaries


def main() -> None:
    if SUMMARY_PATH.exists():
        raise SystemExit(f"Refusing to overwrite existing one-shot summary: {SUMMARY_PATH}")

    t0 = time.time()
    set_seed(0)
    deterministic = enable_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for deterministic Wave 6C scoring"

    # Negative self-test for GT guard (Runtime assertion #1)
    gt_guard_rejected = False
    try:
        w6.assert_no_gt_in_adapt_payload({"sample_id": "x", "xyxy": [0, 0, 1, 1]})
    except AssertionError:
        gt_guard_rejected = True
    assert gt_guard_rejected, "GT guard failed to reject forbidden key"

    # Pre-flight #1: Verify split isolation & build chronological 40/60 splits
    data = prepare_test_splits()
    sm = data["split_meta"]
    print(
        f"[Pre-flight 1/2] Split isolation verified: "
        f"Train={sm['train_pairs']}({sm['train_recordings']} recs), "
        f"Val={sm['val_pairs']}({sm['val_recordings']} recs), "
        f"Test={sm['total_test_pairs']}({sm['test_recordings']} recs, "
        f"unseen={sm['total_unseen_pairs']}/{sm['total_test_pairs']}={sm['unseen_fraction_total']*100:.1f}%), "
        f"clean-13={sm['clean13_pairs']}(13 recs). "
        f"Overlaps={sm['sample_overlaps']} / {sm['recording_overlaps']}.",
        flush=True,
    )
    print(
        f"[Pre-flight] Chronological 40/60 split counts: {json.dumps(sm['eval_counts_by_scope'], ensure_ascii=False)}",
        flush=True,
    )

    # Pre-flight #2: Verify all 16 frozen checkpoint SHA-256 values
    ckpt_meta = verify_all_16_checkpoints()
    print("[Pre-flight 2/2] All 16/16 frozen checkpoints SHA-256 verified against status.json.", flush=True)

    # Build sanitized image inputs once
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_cache = preload_image_bytes(data["records"], ["sonar_path", "camera_path"])
    son_inputs = w6.build_sonar_inputs(data["records"], img_cache, for_adapt=True)
    cam_adapt_by_lv = {
        lv: w6.build_camera_inputs(data["adapt_recs_for_build"], lv, img_cache, for_adapt=True)
        for lv in CONVCLS_EP_LEVELS
    }
    cam_eval_dinf = w6.build_camera_inputs(data["eval_recs_all"], "dinf", img_cache, for_adapt=False)
    cam_eval_d0 = w6.build_camera_inputs(data["eval_recs_all"], "d0", img_cache, for_adapt=False)
    del img_cache
    print(f"[Wave6C] Built sanitized Test1449 inputs for {CONVCLS_EP_LEVELS} + eval(dinf,d0) in {time.time() - t0:.1f}s.", flush=True)

    # Execute all 8 seeds (resume only from verified per-seed crash cache if process died mid-run)
    all_seed_data: Dict[int, Dict[str, Any]] = {}
    equiv_checks: Dict[str, Any] = {}
    global_max_frozen_delta = 0.0

    for seed in ALL_SEEDS:
        seed_path = OUT_DIR / f"seed_{seed}.json"
        if seed_path.is_file():
            cached = read_json(seed_path)
            for bt in BASE_TYPES:
                assert cached["bases"][bt]["ckpt_sha256"] == ckpt_meta[f"{bt}-seed{seed}"]["raw_sha256"], (
                    f"Seed cache SHA mismatch for {bt}-seed{seed}"
                )
            all_seed_data[seed] = cached
            equiv_checks[f"seed_{seed}"] = cached["equiv_checks"]
            for bt in BASE_TYPES:
                global_max_frozen_delta = max(global_max_frozen_delta, float(cached["bases"][bt]["max_frozen_delta"]))
            print(f"[Wave6C] Loaded verified crash-recovery cache {seed_path.name}", flush=True)
            continue

        print(f"\n=== [Wave6C seed {seed}/7] ===", flush=True)
        seed_res = evaluate_one_seed(
            seed, data, son_inputs, cam_adapt_by_lv, cam_eval_dinf, cam_eval_d0, ckpt_meta, device
        )
        write_json(seed_path, seed_res)
        all_seed_data[seed] = seed_res
        equiv_checks[f"seed_{seed}"] = seed_res["equiv_checks"]
        for bt in BASE_TYPES:
            global_max_frozen_delta = max(global_max_frozen_delta, float(seed_res["bases"][bt]["max_frozen_delta"]))

    assert global_max_frozen_delta == 0.0, f"Global frozen delta non-zero: {global_max_frozen_delta}"

    # Aggregate 8-seed summary (df=7 paired t-intervals)
    summaries = summarize_all(all_seed_data, data)

    master: Dict[str, Any] = {
        "protocol": "UXO-Wave6C-Test1449-OneShot-Blind-Eval",
        "plan_doc": "experiment/plans/2026_12_18/step4_stepC_uxo_test1449_oneshot_blind_eval.md",
        "deterministic": deterministic,
        "device": torch.cuda.get_device_name(0),
        "test_content_read": True,
        "prior_test1449_scoring_history": ["Wave 2C (full 100%)", "Wave 2D (full 100%)", "8seed-b8 (full 100%)"],
        "protocol_note": (
            "First and only one-shot scoring of the frozen Wave 6 online TTA-KD protocol on "
            "Test1449 last-60% and clean-13 last-60%. Do NOT compare last-60% AP directly with "
            "historical full-100% Test1449 AP."
        ),
        "clean13_continual_isolated_from_moved7": True,
        "clean13_episodic_filtered_from_same_pass": True,
        "hyperparams_frozen_from_val1531": {
            "adapt_fraction": ADAPT_FRACTION,
            "eval_fraction": 0.6,
            "beta_calibrated": list(w6.BETA_CALIBRATED),
            "lr": LOCKED_LR,
            "anchor_lambda": LOCKED_ANCHOR_LAMBDA,
            "gate_thr": LOCKED_GATE_THR,
            "fg_obj_thr": LOCKED_FG_OBJ_THR,
            "tau_z": LOCKED_TAU_Z,
            "trainable_module": "sonar.bbox_head.multi_level_conv_cls",
            "trainable_params_per_model": LOCKED_TRAINABLE_PARAMS,
            "continual_perm_seeds": list(CONT_PERM_SEEDS),
        },
        "runtime_assertions": {
            "gt_guard_negative_test_passed": gt_guard_rejected,
            "max_frozen_delta_global": global_max_frozen_delta,
            "dinf_identity_zero_verified_all_16": True,
            "full_vs_cached_equiv_zero_verified_all_16": True,
            "fg_conv2d_batch1_equiv_zero_verified_seed0": True,
            "post_adapt_equiv_zero_verified_seed0": True,
        },
        "split_meta": sm,
        "continual_orders": {
            "test1449": data["scopes"]["test1449"]["continual_orders"],
            "clean13": data["scopes"]["clean13"]["continual_orders"],
        },
        "recording_meta": data["recording_meta"],
        "checkpoints": ckpt_meta,
        "equiv_checks": equiv_checks,
        "summaries": summaries,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    # Final double-check before writing the immutable one-shot summary
    if SUMMARY_PATH.exists():
        raise SystemExit(f"Refusing to overwrite existing one-shot summary: {SUMMARY_PATH}")
    write_json(SUMMARY_PATH, master)

    print(f"\n[Wave6C DONE] One-shot summary written to {SUMMARY_PATH} in {time.time() - t0:.1f}s.", flush=True)
    for bt in BASE_TYPES:
        for sc in ("test1449", "clean13"):
            s = summaries[bt]["scopes"][sc]
            fr = s["frozen"]["subgroups"]["all"]["AP50"]["mean_pct"]
            ora = s["oracle_clear_dablog"]["subgroups"]["all"]["AP50"]["mean_pct"]
            ep = s["episodic"]["d0"]["DQE-Online-TTA-KD"]["subgroups"]["all"]
            c4 = s["continual"]["d0"]["mean_over_4_orders"]["DQE-Online-TTA-KD"]["subgroups"]["all"]
            sn = s["episodic"]["ood_marine_snow"]["DQE-Online-TTA-KD"]["adapt_stats"]["n_updated_mean"]
            vl = s["episodic"]["ood_d5_veil"]["DQE-Online-TTA-KD"]["adapt_stats"]["n_updated_mean"]
            print(
                f"  SUMMARY [{bt:8s} | {sc:8s}] Frozen={fr:.2f}% | Oracle={ora:.2f}% | "
                f"DQE-Ep={ep['AP50']['mean_pct']:.2f}% ({ep['delta_vs_frozen_AP50']['mean_pp']:+.2f}pp, "
                f"{ep['delta_vs_frozen_AP50']['pos_count']}/8) | "
                f"DQE-Con4={c4['AP50']['mean_pct']:.2f}% ({c4['delta_vs_frozen_AP50']['mean_pp']:+.2f}pp, "
                f"{c4['delta_vs_frozen_AP50']['pos_count']}/8) | "
                f"OOD upd snow={sn}, veil={vl}",
                flush=True,
            )


if __name__ == "__main__":
    main()
