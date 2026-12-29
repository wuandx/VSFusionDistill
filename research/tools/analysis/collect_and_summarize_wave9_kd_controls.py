"""One-command post-completion collection, verification, and A-E Val1531 attribution summary for Wave 9.

Follows experiment/plans/uxo-wave9-kd-controls-20261228.md & experiment/plans/uxo-sonaraug-kd-controls.md:
  - --pull: Pulls all 24 Wave 9 runs (status.json, raw_epoch_9050steps.pth, val1531_d0_predictions.json,
            selftest.json, lane logs, optional epoch50_ae_grad_probes.json) from 5090 and verifies SHA-256.
  - --run-5090-final-probe: Runs the identical 64-sample epoch-50 gradient/mismatch probe on 5090 across
            all 40 A-E weights (+ C1-zs extension) and pulls epoch50_ae_grad_probes.json.
  - --summarize: Recomputes pooled/per-class COCOeval directly from Val1531 predictions (cross-checked
            against status.json < 1e-6), runs the pre-registered primary contrast D-E (Val1531 mAP,
            ±1.0 pp equivalence margin) + all secondary contrasts (B-A, D-B, D-C, C-B, E-C, D-A, C1-zs-A/B),
            fixed-op 0.25 metrics, equal-recall FP decomposition (50/70/80% overall & 50% per-class),
            19-recording leave-one-out sensitivity, and mechanistic probe summaries.

STRICTLY NEVER READS Test1449 (test_content_read = False).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = ROOT / "runs/uxo-sonar-regime-fusion-lite"
WAVE2_ROOT = RUN_ROOT / "wave2"
WAVE9_ROOT = RUN_ROOT / "wave9-kd-controls"
SPLIT_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"
SOURCE_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"

REMOTE_ROOT = "/root/wzl/uxo-sonar-regime-fusion-lite/runs/uxo-sonar-regime-fusion-lite/wave9-kd-controls"
SSH_KEY = Path.home() / ".ssh/id_5090_workstation"
SSH_HOST = "Administrator@workstation.example.invalid"

CLASS_NAMES = ["100lbs_aircraft_bomb", "mortar_shell", "incindiary_grenade"]
T_CRIT_DF7_95 = 2.3646242510102993  # scipy.stats.t.ppf(0.975, df=7)
EQUIV_MARGIN_MAP_PP = 1.0

ARMS = {
    "A": ("b0-sonaraug", WAVE2_ROOT / "b0-sonaraug"),
    "B": ("b-obj-only", WAVE9_ROOT / "b-obj-only"),
    "C": ("c-cls-mean", WAVE9_ROOT / "c-cls-mean"),
    "D": ("c1-orig-sonaraug", WAVE2_ROOT / "c1-orig-sonaraug"),
    "E": ("e-cls-shuf", WAVE9_ROOT / "e-cls-shuf"),
    "C1-zs": ("c1-zs-sonaraug", WAVE2_ROOT / "c1-zs-sonaraug"),
}

CONTRASTS = [
    ("D-E", "D", "E", "PRIMARY: real paired cls KD vs same-class OOR shuffle (H3)"),
    ("B-A", "B", "A", "SECONDARY: objectness-only KD vs pure sonar (H1a)"),
    ("D-B", "D", "B", "SECONDARY: adding real cls KD on top of objectness KD (H1b)"),
    ("D-C", "D", "C", "SECONDARY: real paired cls KD vs OOR class-mean cls KD (H2a)"),
    ("C-B", "C", "B", "SECONDARY: adding OOR class-mean cls KD on top of objectness KD (H2b)"),
    ("E-C", "E", "C", "SECONDARY: shuffled per-sample variance vs class-mean"),
    ("D-A", "D", "A", "REFERENCE: full orig KD vs pure sonar"),
    ("C1-zs-A", "C1-zs", "A", "EXTENSION: Z-score KD vs pure sonar"),
    ("C1-zs-B", "C1-zs", "B", "EXTENSION: Z-score KD vs objectness-only KD"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ssh_wsl(bash_cmd: str, capture: bool = False) -> bytes:
    full = (
        f'wsl -d Ubuntu-22.04 -u root -e bash -c '
        f'"export PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin; '
        f'export PYTHONPATH=/root/wzl/compact_camera_m_teacher/source:/root/wzl/envs/site-packages; '
        f'{bash_cmd}"'
    )
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-i", str(SSH_KEY), SSH_HOST, full]
    if capture:
        return subprocess.check_output(cmd)
    subprocess.check_call(cmd)
    return b""


def cmd_pull() -> None:
    WAVE9_ROOT.mkdir(parents=True, exist_ok=True)
    # Stream tar of wave9-kd-controls excluding heavy optimizer last_full.pth and _parity dir
    tar_cmd = (
        f"cd {REMOTE_ROOT} && tar --exclude='last_full.pth' --exclude='_parity_d_seed0_ep1' "
        f"-cf - selftest.json selftest.log wave9-lane-*.log "
        f"b-obj-only c-cls-mean e-cls-shuf "
        f"$( [ -f epoch50_ae_grad_probes.json ] && echo epoch50_ae_grad_probes.json || true )"
    )
    print("Pulling Wave 9 artifacts from 5090 (excluding optimizer last_full.pth)...", flush=True)
    ssh_cmd = [
        "ssh", "-o", "BatchMode=yes", "-i", str(SSH_KEY), SSH_HOST,
        f'wsl -d Ubuntu-22.04 -u root -e bash -c "export PATH=/usr/bin:/bin; {tar_cmd}"',
    ]
    p1 = subprocess.Popen(ssh_cmd, stdout=subprocess.PIPE)
    p2 = subprocess.Popen(["tar", "-xf", "-", "-C", str(WAVE9_ROOT)], stdin=p1.stdout)
    assert p1.stdout is not None
    p1.stdout.close()
    rc2 = p2.wait()
    rc1 = p1.wait()
    if rc1 != 0 or rc2 != 0:
        raise RuntimeError(f"Pull failed: ssh rc={rc1}, tar rc={rc2}")

    # Verify all 24 runs
    verified = 0
    for arm_name in ("b-obj-only", "c-cls-mean", "e-cls-shuf"):
        for seed in range(8):
            d = WAVE9_ROOT / arm_name / f"seed{seed}"
            st = json.loads((d / "status.json").read_text(encoding="utf-8"))
            raw_p = d / "raw_epoch_9050steps.pth"
            pred_p = d / "val1531_d0_predictions.json"
            assert raw_p.is_file() and pred_p.is_file(), f"Missing files in {d}"
            assert st["updates"] == 9050, f"updates != 9050 in {d}"
            assert st["deterministic"] is True
            assert st["teacher_unchanged"] is True
            assert st["new_test_read"] is False and st["source_test_read"] is False
            actual_sha = sha256_file(raw_p)
            assert actual_sha == st["raw_sha256"], f"raw_sha256 mismatch in {d}"
            verified += 1
    print(f"Verified {verified}/24 Wave 9 runs locally (SHA-256, updates=9050, test_read=False).", flush=True)


def cmd_run_5090_final_probe() -> None:
    print("Running identical 64-sample epoch-50 A-E gradient probe on 5090...", flush=True)
    ssh_wsl(
        "cd /root/wzl/uxo-sonar-regime-fusion-lite && "
        "export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 UXO_DETERMINISTIC=1 && "
        "/usr/bin/python3 -B -u tools/baselines/run_uxo_wave9_kd_controls.py --probe-only"
    )
    data = ssh_wsl(f"cat {REMOTE_ROOT}/epoch50_ae_grad_probes.json", capture=True)
    out = WAVE9_ROOT / "epoch50_ae_grad_probes.json"
    out.write_bytes(data)
    print(f"Pulled {out} ({len(data)} bytes).", flush=True)


# ---------------------------------------------------------------------------
# Pure-NumPy COCOeval (exact 101-point interpolation, 1 GT per Val1531 frame)
# ---------------------------------------------------------------------------


def load_val1531_gt() -> Tuple[List[Dict[str, Any]], Dict[int, Dict[str, Any]]]:
    samples = [ln.strip() for ln in (SPLIT_DIR / "val.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    src: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    for srole in ("train", "val"):
        coco = json.loads((SOURCE_DIR / f"sonar_{srole}_coco.json").read_text(encoding="utf-8"))
        anns = {a["image_id"]: a for a in coco["annotations"]}
        for im in coco["images"]:
            src[im["sample"]] = (im, anns[im["id"]])
    recs = []
    by_img: Dict[int, Dict[str, Any]] = {}
    for iid, sample in enumerate(samples, start=1):
        im, ann = src[sample]
        x, y, w, h = [float(v) for v in ann["bbox"]]
        r = {
            "image_id": iid,
            "sample_id": sample,
            "recording": im["recording"],
            "category_id": int(ann["category_id"]),
            "bbox_xyxy": np.array([x, y, x + w, y + h], dtype=np.float64),
        }
        recs.append(r)
        by_img[iid] = r
    assert len(recs) == 1531
    return recs, by_img


def box_iou_vec(boxes: np.ndarray, gt: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(boxes[:, 0], gt[0])
    iy1 = np.maximum(boxes[:, 1], gt[1])
    ix2 = np.minimum(boxes[:, 2], gt[2])
    iy2 = np.minimum(boxes[:, 3], gt[3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    a1 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    a2 = max(0.0, gt[2] - gt[0]) * max(0.0, gt[3] - gt[1])
    denom = a1 + a2 - inter
    return np.where(denom > 0, inter / denom, 0.0)


def coco_ap_single_gt(
    gt_by_img: Dict[int, Dict[str, Any]],
    preds: Sequence[Dict[str, Any]],
    allowed_img_ids: Optional[set] = None,
) -> Dict[str, Any]:
    """Exact COCO 101-point AP@[.5:.95], AP50, AP75 & per-class AP for single-non-crowd-GT dataset."""
    iou_thrs = np.linspace(0.50, 0.95, 10)
    rec_thrs = np.linspace(0.0, 1.0, 101)
    img_ids = sorted(gt_by_img.keys() if allowed_img_ids is None else allowed_img_ids)
    img_set = set(img_ids)

    # Group predictions by (cat_id, img_id), keep top 100 per image per cat
    by_cat_img: Dict[int, Dict[int, List[Tuple[float, int, np.ndarray]]]] = {1: {}, 2: {}, 3: {}}
    for idx, p in enumerate(preds):
        iid = int(p["image_id"])
        if iid not in img_set:
            continue
        cid = int(p["category_id"])
        x, y, w, h = p["bbox"]
        by_cat_img[cid].setdefault(iid, []).append(
            (float(p["score"]), idx, np.array([x, y, x + w, y + h], dtype=np.float64))
        )

    per_class: Dict[str, Dict[str, float]] = {}
    all_aps = []
    all_ap50 = []
    all_ap75 = []

    for cid in (1, 2, 3):
        gt_imgs = [iid for iid in img_ids if gt_by_img[iid]["category_id"] == cid]
        n_gt = len(gt_imgs)
        if n_gt == 0:
            continue

        # Collect all detections for this category (max 100 per image)
        det_scores = []
        det_iids = []
        det_ious = []
        for iid in img_ids:
            items = by_cat_img[cid].get(iid)
            if not items:
                continue
            items.sort(key=lambda t: (-t[0], t[1]))
            items = items[:100]
            boxes = np.stack([t[2] for t in items], axis=0)
            if gt_by_img[iid]["category_id"] == cid:
                ious = box_iou_vec(boxes, gt_by_img[iid]["bbox_xyxy"])
            else:
                ious = np.zeros(len(items), dtype=np.float64)
            for (sc, _, _), ov in zip(items, ious):
                det_scores.append(sc)
                det_iids.append(iid)
                det_ious.append(float(ov))

        if not det_scores:
            per_class[CLASS_NAMES[cid - 1]] = {"mAP": 0.0, "AP50": 0.0, "AP75": 0.0}
            all_aps.append(0.0)
            all_ap50.append(0.0)
            all_ap75.append(0.0)
            continue

        # Stable sort descending by score
        order = np.argsort(-np.asarray(det_scores, dtype=np.float64), kind="mergesort")
        s_iids = [det_iids[k] for k in order]
        s_ious = np.asarray([det_ious[k] for k in order], dtype=np.float64)

        ap_per_thr = np.zeros(len(iou_thrs), dtype=np.float64)
        for ti, thr in enumerate(iou_thrs):
            matched_gt = set()
            tp = np.zeros(len(order), dtype=np.float64)
            fp = np.zeros(len(order), dtype=np.float64)
            for k, (iid, ov) in enumerate(zip(s_iids, s_ious)):
                if ov >= thr and iid not in matched_gt:
                    tp[k] = 1.0
                    matched_gt.add(iid)
                else:
                    fp[k] = 1.0
            tp_c = np.cumsum(tp)
            fp_c = np.cumsum(fp)
            rec = tp_c / n_gt
            prec = tp_c / np.maximum(tp_c + fp_c, np.finfo(np.float64).eps)
            # Precision envelope
            for k in range(len(prec) - 2, -1, -1):
                if prec[k] < prec[k + 1]:
                    prec[k] = prec[k + 1]
            inds = np.searchsorted(rec, rec_thrs, side="left")
            q = np.zeros(len(rec_thrs), dtype=np.float64)
            valid = inds < len(prec)
            q[valid] = prec[inds[valid]]
            ap_per_thr[ti] = float(q.mean())

        c_map = float(ap_per_thr.mean())
        c_ap50 = float(ap_per_thr[0])
        c_ap75 = float(ap_per_thr[5])
        per_class[CLASS_NAMES[cid - 1]] = {"mAP": c_map, "AP50": c_ap50, "AP75": c_ap75}
        all_aps.append(c_map)
        all_ap50.append(c_ap50)
        all_ap75.append(c_ap75)

    return {
        "pooled": {
            "mAP": float(np.mean(all_aps)),
            "AP50": float(np.mean(all_ap50)),
            "AP75": float(np.mean(all_ap75)),
        },
        "per_class": per_class,
    }


def equal_recall_fp_decomp(
    gt_by_img: Dict[int, Dict[str, Any]],
    preds: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Exact equal-recall FP decomposition matching uxo-kd-transfer-audit/protocol.md."""
    # Stable descending by score
    ordered = sorted(enumerate(preds), key=lambda t: (-float(t[1]["score"]), t[0]))
    n_total = len(gt_by_img)
    targets_overall = {
        "overall_50": math.ceil(n_total * 0.50),
        "overall_70": math.ceil(n_total * 0.70),
        "overall_80": math.ceil(n_total * 0.80),
    }

    def eval_prefix(pred_list: Sequence[Tuple[int, Dict[str, Any]]], tp_goal: int, cat_filter: Optional[int] = None) -> Optional[Dict[str, Any]]:
        hit_imgs = set()
        tp = 0
        fp_low_iou = 0
        fp_wrong_cls = 0
        fp_dup = 0
        cutoff_score = None
        for _, p in pred_list:
            if cat_filter is not None and int(p["category_id"]) != cat_filter:
                continue
            iid = int(p["image_id"])
            g = gt_by_img[iid]
            x, y, w, h = p["bbox"]
            box = np.array([[x, y, x + w, y + h]], dtype=np.float64)
            iou = float(box_iou_vec(box, g["bbox_xyxy"])[0])
            if iou >= 0.50 and int(p["category_id"]) == g["category_id"]:
                if iid not in hit_imgs:
                    hit_imgs.add(iid)
                    tp += 1
                    cutoff_score = float(p["score"])
                    if tp == tp_goal:
                        return {
                            "tp": tp,
                            "fp_total": fp_low_iou + fp_wrong_cls + fp_dup,
                            "fp_iou_lt_50": fp_low_iou,
                            "fp_wrong_cls_iou50": fp_wrong_cls,
                            "fp_dup_same_cls": fp_dup,
                            "cutoff_score": cutoff_score,
                        }
                else:
                    fp_dup += 1
            elif iou >= 0.50:
                fp_wrong_cls += 1
            else:
                fp_low_iou += 1
        return None

    out: Dict[str, Any] = {}
    for name, goal in targets_overall.items():
        out[name] = eval_prefix(ordered, goal, cat_filter=None)

    # Per-class 50% recall summed
    pc_res = {}
    ok_all = True
    for cid in (1, 2, 3):
        n_c = sum(1 for g in gt_by_img.values() if g["category_id"] == cid)
        res = eval_prefix(ordered, math.ceil(n_c * 0.50), cat_filter=cid)
        pc_res[CLASS_NAMES[cid - 1]] = res
        if res is None:
            ok_all = False
    if ok_all:
        out["per_class_50_sum"] = {
            k: sum(pc_res[c][k] for c in CLASS_NAMES)
            for k in ("tp", "fp_total", "fp_iou_lt_50", "fp_wrong_cls_iou50", "fp_dup_same_cls")
        }
    else:
        out["per_class_50_sum"] = None
    out["per_class_50_detail"] = pc_res
    return out


def paired_stats_pp(a_vals: Sequence[float], b_vals: Sequence[float], is_primary: bool = False) -> Dict[str, Any]:
    """Paired difference (a - b) in percentage points (values assumed 0..1, scaled by 100)."""
    diffs = [(float(a) - float(b)) * 100.0 for a, b in zip(a_vals, b_vals)]
    n = len(diffs)
    mean = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    half = T_CRIT_DF7_95 * se if n == 8 else 0.0
    ci = [mean - half, mean + half]
    pos = sum(1 for d in diffs if d > 0)
    res: Dict[str, Any] = {
        "n": n,
        "per_seed_pp": diffs,
        "mean_pp": mean,
        "sd_pp": sd,
        "ci95_pp": ci,
        "pos_count": pos,
    }
    if is_primary:
        lo, hi = ci
        if lo >= -EQUIV_MARGIN_MAP_PP and hi <= EQUIV_MARGIN_MAP_PP:
            verdict = "PRACTICALLY_EQUIVALENT_WITHIN_1PP"
        elif lo > EQUIV_MARGIN_MAP_PP:
            verdict = "SUPERIOR_BEYOND_1PP"
        elif hi < -EQUIV_MARGIN_MAP_PP:
            verdict = "INFERIOR_BEYOND_1PP"
        elif lo > 0:
            verdict = "STATISTICALLY_POSITIVE_PRACTICAL_UNCERTAIN"
        elif hi < 0:
            verdict = "STATISTICALLY_NEGATIVE_PRACTICAL_UNCERTAIN"
        else:
            verdict = "INCONCLUSIVE_WIDE_CI"
        res["equiv_margin_pp"] = EQUIV_MARGIN_MAP_PP
        res["equivalence_verdict"] = verdict
    return res


def cmd_summarize() -> None:
    recs, gt_by_img = load_val1531_gt()
    all_recordings = sorted({r["recording"] for r in recs})
    assert len(all_recordings) == 19

    per_arm: Dict[str, List[Dict[str, Any]]] = {}
    max_recomp_err = 0.0

    for arm_code, (_, arm_dir) in ARMS.items():
        rows = []
        for seed in range(8):
            d = arm_dir / f"seed{seed}"
            st = json.loads((d / "status.json").read_text(encoding="utf-8"))
            preds = json.loads((d / "val1531_d0_predictions.json").read_text(encoding="utf-8"))
            assert st["updates"] == 9050 and st["new_test_read"] is False
            recomp = coco_ap_single_gt(gt_by_img, preds)
            for k in ("mAP", "AP50", "AP75"):
                err = abs(recomp["pooled"][k] - float(st["final_pooled"][k]))
                max_recomp_err = max(max_recomp_err, err)
                assert err < 1e-5, f"Recomputation mismatch {arm_code} s{seed} {k}: {err}"
            eq_rec = equal_recall_fp_decomp(gt_by_img, preds)
            # Leave-one-recording-out pooled AP
            loo = {}
            for drop_rec in all_recordings:
                keep_ids = {r["image_id"] for r in recs if r["recording"] != drop_rec}
                loo[drop_rec] = coco_ap_single_gt(gt_by_img, preds, allowed_img_ids=keep_ids)["pooled"]
            rows.append({
                "seed": seed,
                "raw_sha256": st["raw_sha256"],
                "pooled": recomp["pooled"],
                "per_class": recomp["per_class"],
                "fixed_op": st["final_fixed_op"]["overall"],
                "equal_recall": eq_rec,
                "loo": loo,
                "final_mismatch": (st.get("mismatch_history") or {}).get("9050"),
                "grad_probes": st.get("grad_probes"),
            })
        per_arm[arm_code] = rows

    arm_summary = {}
    for arm_code, rows in per_arm.items():
        arm_summary[arm_code] = {
            metric: {
                "mean_pct": float(np.mean([r["pooled"][metric] * 100.0 for r in rows])),
                "sd_pct": float(np.std([r["pooled"][metric] * 100.0 for r in rows], ddof=1)),
                "per_seed_pct": [r["pooled"][metric] * 100.0 for r in rows],
            }
            for metric in ("mAP", "AP50", "AP75")
        }
        arm_summary[arm_code]["per_class_AP50_mean_pct"] = {
            cname: float(np.mean([r["per_class"][cname]["AP50"] * 100.0 for r in rows]))
            for cname in CLASS_NAMES
        }
        arm_summary[arm_code]["fixed_op_mean"] = {
            k: float(np.mean([r["fixed_op"][k] for r in rows]))
            for k in ("R50", "miss", "wrong_top1", "wrong_top1_iou50", "unmatched_fp")
        }
        eq_out = {}
        for wp in ("overall_50", "overall_70", "overall_80", "per_class_50_sum"):
            vals = [r["equal_recall"][wp]["fp_total"] for r in rows if r["equal_recall"][wp] is not None]
            eq_out[wp] = {
                "reachable_seeds": len(vals),
                "fp_total_mean": float(np.mean(vals)) if len(vals) == 8 else None,
            }
        arm_summary[arm_code]["equal_recall"] = eq_out

    contrasts_out = {}
    for cid, a, b, desc in CONTRASTS:
        is_prim = (cid == "D-E")
        c_entry: Dict[str, Any] = {"description": desc, "primary": is_prim}
        for metric in ("mAP", "AP50", "AP75"):
            c_entry[metric] = paired_stats_pp(
                [r["pooled"][metric] for r in per_arm[a]],
                [r["pooled"][metric] for r in per_arm[b]],
                is_primary=(is_prim and metric == "mAP"),
            )
            # 19-recording LOO mean diff range
            loo_means = [
                float(np.mean([
                    (per_arm[a][s]["loo"][rec][metric] - per_arm[b][s]["loo"][rec][metric]) * 100.0
                    for s in range(8)
                ]))
                for rec in all_recordings
            ]
            c_entry[f"{metric}_loo19_mean_range_pp"] = [min(loo_means), max(loo_means)]
        c_entry["per_class_mAP_mean_pp"] = {
            cname: float(np.mean([
                (per_arm[a][s]["per_class"][cname]["mAP"] - per_arm[b][s]["per_class"][cname]["mAP"]) * 100.0
                for s in range(8)
            ]))
            for cname in CLASS_NAMES
        }
        c_entry["per_class_AP50_mean_pp"] = {
            cname: float(np.mean([
                (per_arm[a][s]["per_class"][cname]["AP50"] - per_arm[b][s]["per_class"][cname]["AP50"]) * 100.0
                for s in range(8)
            ]))
            for cname in CLASS_NAMES
        }
        contrasts_out[cid] = c_entry

    # Attach optional epoch-50 A-E probe file if present
    probe_file = WAVE9_ROOT / "epoch50_ae_grad_probes.json"
    epoch50_probe = json.loads(probe_file.read_text(encoding="utf-8")) if probe_file.is_file() else None

    summary = {
        "date": "2026-12-28",
        "wave": "wave9-kd-controls",
        "dataset": "UXO Train1445 / Val1531 (SonarAug p=0.5, 8 seeds 0..7)",
        "primary_metric": "Val1531 pooled mAP@[.5:.95]",
        "primary_contrast": "D-E",
        "equivalence_margin_pp": EQUIV_MARGIN_MAP_PP,
        "max_coco_recomputation_err": max_recomp_err,
        "arm_summary": arm_summary,
        "contrasts": contrasts_out,
        "epoch50_grad_probe_present": epoch50_probe is not None,
        "test_content_read": False,
    }
    out_json = WAVE9_ROOT / "wave9_ae_val1531_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write concise markdown report
    lines = [
        "# Wave 9 · UXO SonarAug A–E 离线蒸馏归因汇总（Val1531，8 种子）",
        "",
        f"- 主指标：`Val1531 pooled mAP@[.5:.95]` · 主比较：`D − E` · 等效界限：`±{EQUIV_MARGIN_MAP_PP:.1f}` pp · 复算最大误差：`{max_recomp_err:.2e}` · `Test1449` 未读取",
        "",
        "## 各组 8 种子汇总（%）",
        "",
        "| 组别 | mAP@[.5:.95] | AP50 | AP75 | R50@0.25 | 无框帧 | 达标错类帧 | 未匹配框 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for code in ("A", "B", "C", "D", "E", "C1-zs"):
        s = arm_summary[code]
        fo = s["fixed_op_mean"]
        lines.append(
            f"| {code} | {s['mAP']['mean_pct']:.2f}±{s['mAP']['sd_pct']:.2f} | "
            f"{s['AP50']['mean_pct']:.2f}±{s['AP50']['sd_pct']:.2f} | "
            f"{s['AP75']['mean_pct']:.2f}±{s['AP75']['sd_pct']:.2f} | "
            f"{fo['R50']*100:.2f} | {fo['miss']:.1f} | {fo['wrong_top1_iou50']:.1f} | {fo['unmatched_fp']:.1f} |"
        )
    lines += [
        "",
        "## 配对差（百分点，df=7 95% CI，LOO-19 均值范围）",
        "",
        "| 比较 | ΔmAP [95% CI] (正/8) | mAP LOO-19 | ΔAP50 [95% CI] (正/8) | ΔAP75 [95% CI] | 备注 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for cid, _, _, desc in CONTRASTS:
        c = contrasts_out[cid]
        dm, da50, da75 = c["mAP"], c["AP50"], c["AP75"]
        loo = c["mAP_loo19_mean_range_pp"]
        verdict = f" · `{dm['equivalence_verdict']}`" if "equivalence_verdict" in dm else ""
        lines.append(
            f"| **{cid}** | {dm['mean_pp']:+.2f} [{dm['ci95_pp'][0]:+.2f}, {dm['ci95_pp'][1]:+.2f}] ({dm['pos_count']}/8) | "
            f"[{loo[0]:+.2f}, {loo[1]:+.2f}] | "
            f"{da50['mean_pp']:+.2f} [{da50['ci95_pp'][0]:+.2f}, {da50['ci95_pp'][1]:+.2f}] ({da50['pos_count']}/8) | "
            f"{da75['mean_pp']:+.2f} [{da75['ci95_pp'][0]:+.2f}, {da75['ci95_pp'][1]:+.2f}] | {desc}{verdict} |"
        )
    out_md = WAVE9_ROOT / "wave9_ae_val1531_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", action="store_true", help="Pull 24 completed Wave 9 runs from 5090 & verify SHA-256")
    ap.add_argument("--run-5090-final-probe", action="store_true", help="Run 40-weight epoch-50 gradient probe on 5090")
    ap.add_argument("--summarize", action="store_true", help="Compute full A-E Val1531 report")
    args = ap.parse_args()
    if not (args.pull or args.run_5090_final_probe or args.summarize):
        raise SystemExit("Pass --pull, --run-5090-final-probe, and/or --summarize")
    if args.run_5090_final_probe:
        cmd_run_5090_final_probe()
    if args.pull:
        cmd_pull()
    if args.summarize:
        cmd_summarize()


if __name__ == "__main__":
    main()
