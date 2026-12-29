#!/usr/bin/env python3
"""Wave 9A Sensitivity Ablation: 0.5x Delta (halved transition widths, frozen tau) on Validation Sets ONLY.

- Keeps frozen Option A (1.0x Delta) in da_cmold_spatial_gate.py completely untouched.
- Reuses exact cached 4-invariant arrays (uxo_gsp_*.npz, rgbs50_gsp_*.npz) and camera summary caches
  from Wave 9A Phase A, verifying <1e-5 float32 exact match with 1.0x Delta first.
- Evaluates exact pooled COCOeval AP50 & mAP across ALL 19 frozen models:
    * UXO Val1531: 8 seeds B0-SonarAug + 8 seeds B0 (16 models)
    * RGBS50 Val6518: 3 seeds s11/23/37 (full 6518 & dual 3945)
  plus RGBS2K Train (1,576) gate audit and 4-factor bottleneck mechanism decomposition.
- Strictly zero Test contact (test_content_read = False).
"""
from __future__ import annotations

import gc
import io
import json
import math
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import stats
import torch

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
sys.path.insert(0, str(ROOT / "tools/baselines"))
sys.path.insert(0, str(ROOT / "tools/analysis"))

import audit_wave8b_local_spatial_freq as w8b
import eval_wave9a_gspatial_phaseA as w9a
import run_rgbs50_wave3_lite as rgbs50_w3
import run_uxo_sonar_regime_shift as regime
from da_cmold_phase27 import DACMOLDLiteModel
from da_cmold_spatial_gate import LocalSpatialScatteringGate
from run_da_cmold_phase1 import coco_eval, letterbox_bgr, preds_to_coco

PHASEA_DIR = ROOT / "runs/uxo-sonar-regime-fusion-lite/wave9a-gspatial-phaseA"
CAM_CACHE_DIR = PHASEA_DIR / "cam_cache"
W8B_CAM_CACHE = ROOT / "runs/uxo-sonar-regime-fusion-lite/wave8b-local-sf-audit/gpu_cam_cache"
OUT_DIR = PHASEA_DIR / "ablation-delta-half"
REVIEW_UIEB_JSON = ROOT / "experiment/archive/uxo-wave9a-gate4-review/uieb.json"
RUN_ROOT = ROOT / "runs/uxo-sonar-regime-fusion-lite"


def _smoothstep_np(z: np.ndarray) -> np.ndarray:
    t = np.clip(z, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def compute_g_and_factors_from_npz(z: Any, delta_scale: float) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    f_floor = _smoothstep_np((z["sigma3_p20"] - 2.05) / (1.00 * delta_scale))
    f_scale = _smoothstep_np((z["rho32"] - 0.66) / (0.20 * delta_scale))
    f_unif = _smoothstep_np((z["unif3"] - 0.45) / (0.20 * delta_scale))
    f_coh = _smoothstep_np((0.28 - z["coh_mid_p80"]) / (0.12 * delta_scale))
    q = f_floor * f_scale * f_unif * f_coh
    g = (1.0 - q).astype(np.float32)
    return g, {
        "f_floor": f_floor,
        "f_scale": f_scale,
        "f_unif": f_unif,
        "f_coh": f_coh,
        "q_scatter": q.astype(np.float32),
    }


def summarize_factors_and_gate(z: Any, g: np.ndarray, fac: Dict[str, np.ndarray]) -> Dict[str, Any]:
    det = {k: z[k] for k in ("sigma3_p20", "rho32", "unif3", "coh_mid_p80")}
    base = w9a.summarize_g_spatial(g, det)
    base["factor_means"] = {
        "f_floor": round(float(fac["f_floor"].mean()), 4),
        "f_scale": round(float(fac["f_scale"].mean()), 4),
        "f_unif": round(float(fac["f_unif"].mean()), 4),
        "f_coh": round(float(fac["f_coh"].mean()), 4),
    }
    base["factor_sat1_rates"] = {
        "f_floor": round(float((fac["f_floor"] >= 1.0 - 1e-6).mean()), 4),
        "f_scale": round(float((fac["f_scale"] >= 1.0 - 1e-6).mean()), 4),
        "f_unif": round(float((fac["f_unif"] >= 1.0 - 1e-6).mean()), 4),
        "f_coh": round(float((fac["f_coh"] >= 1.0 - 1e-6).mean()), 4),
    }
    base["factor_zero_rates"] = {
        "f_floor": round(float((fac["f_floor"] <= 1e-6).mean()), 4),
        "f_scale": round(float((fac["f_scale"] <= 1e-6).mean()), 4),
        "f_unif": round(float((fac["f_unif"] <= 1e-6).mean()), 4),
        "f_coh": round(float((fac["f_coh"] <= 1e-6).mean()), 4),
    }
    return base


def paired_ci_df7(arr: np.ndarray) -> Tuple[float, float, List[float]]:
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=len(arr) - 1))
    hw = t_crit * sd / math.sqrt(len(arr))
    return mean, sd, [round(mean - hw, 3), round(mean + hw, 3)]


def recovery_ratio_pct(raw: float, v: float, dinf: float) -> Optional[float]:
    drop = dinf - raw
    if drop <= 0.1:
        return None
    return round((v - raw) / drop * 100.0, 2)


# ---------------------------------------------------------------------------
# 1. UXO Val1531 (All 16 Models: 8 B0-SonarAug + 8 B0)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_uxo_delta_half(device: torch.device) -> Dict[str, Any]:
    print("\n[Ablation 0.5x Delta · UXO Val1531] Full 16 models (8 B0-SonarAug + 8 B0)...", flush=True)
    t0 = time.time()
    val_recs = sorted(regime.load_split_records("val"), key=lambda r: r["sample_id"])
    assert len(val_recs) == 1531
    son_coco = regime.build_gt_coco(val_recs, "sonar")
    n = len(val_recs)

    # Load cached 4 invariants, assert exact match on 1.0x Delta, compute 0.5x Delta
    g_orig_by_cond: Dict[str, np.ndarray] = {}
    g_half_by_cond: Dict[str, np.ndarray] = {}
    stats_1x: Dict[str, Any] = {}
    stats_05x: Dict[str, Any] = {}
    cam_caches: Dict[str, Dict[str, torch.Tensor]] = {}

    for p in sorted(CAM_CACHE_DIR.glob("uxo_gsp_*.npz")):
        cname = p.stem.replace("uxo_gsp_", "")
        z = np.load(p)
        g1, fac1 = compute_g_and_factors_from_npz(z, 1.0)
        err = float(np.max(np.abs(g1 - z["g"])))
        assert err < 1e-5, f"UXO {cname} 1.0x reconstruction err={err}"
        g05, fac05 = compute_g_and_factors_from_npz(z, 0.5)
        g_orig_by_cond[cname] = g1
        g_half_by_cond[cname] = g05
        stats_1x[cname] = summarize_factors_and_gate(z, g1, fac1)
        stats_05x[cname] = summarize_factors_and_gate(z, g05, fac05)

    for cname in w9a.COCO_UXO_CONDS:
        w8b_p = W8B_CAM_CACHE / f"uxo_{cname}.pt"
        w9a_p = CAM_CACHE_DIR / f"uxo_{cname}.pt"
        cp = w8b_p if w8b_p.is_file() else w9a_p
        assert cp.is_file(), f"Missing UXO camera cache for {cname}"
        cam_caches[cname] = torch.load(str(cp), map_location="cpu", weights_only=True)

    # Verify normal/hard/blur exact invariance
    normal_13 = (
        "d0", "cast", "d1", "d2", "d3", "d4",
        "hard_sharpen", "hard_clahe_sharp", "hard_jpeg85", "hard_mild_iso",
        "d0_blur1p5", "d0_blur2p5", "d2_mild_iso",
    )
    for cname in normal_13:
        assert stats_05x[cname]["lt_099_count"] == 0 and stats_05x[cname]["exact_1_rate"] == 1.0

    # Preload UXO sonar tensors once
    son_tensors: List[torch.Tensor] = []
    son_metas: List[Dict[str, Any]] = []
    for rec in val_recs:
        img = cv2.imread(rec["sonar_path"], cv2.IMREAD_COLOR)
        oh, ow = img.shape[:2]
        pad, r_scale, nh, nw = letterbox_bgr(img, size=640)
        son_tensors.append(torch.from_numpy(pad).permute(2, 0, 1).float())
        son_metas.append({
            "img_shape": (nh, nw), "ori_shape": (oh, ow), "pad_shape": (640, 640),
            "scale_factor": (r_scale, r_scale), "image_id": int(rec["image_id"]), "sample_id": rec["sample_id"],
        })

    bs = 16
    arm_results: Dict[str, Any] = {}
    for arm_name, folder_tpl in (
        ("B0_SonarAug_8seed", "wave2-sonaraug-lite/b0-sonaraug-seed{seed}"),
        ("B0_8seed", "8seed-b8/b0-sonar-seed{seed}"),
    ):
        print(f"\n  --- UXO 0.5x Delta Pooled COCOeval: {arm_name} ---", flush=True)
        per_seed: Dict[str, Any] = {}
        for seed in range(8):
            seed_cache = OUT_DIR / f"uxo_{arm_name}_s{seed}.json"
            orig_seed_p = PHASEA_DIR / f"uxo_{arm_name}_s{seed}.json"
            orig_seed = json.loads(orig_seed_p.read_text(encoding="utf-8"))
            if seed_cache.is_file():
                per_seed[f"seed{seed}"] = json.loads(seed_cache.read_text(encoding="utf-8"))
                print(f"    [{arm_name} seed{seed}] Loaded cache", flush=True)
                continue

            ts = time.time()
            folder = RUN_ROOT / folder_tpl.format(seed=seed)
            with redirect_stdout(io.StringIO()):
                model = DACMOLDLiteModel(num_classes=3, beta_min=1.0, beta_max=12.0, beta_init=8.0)
            sd = torch.load(str(folder / "raw_epoch_20.pth"), map_location="cpu", weights_only=False)
            model.load_state_dict(sd.get("state_dict", sd), strict=True)
            model = model.eval().to(device)

            son_cls_all: List[List[torch.Tensor]] = [[], [], []]
            son_bbox_all: List[List[torch.Tensor]] = [[], [], []]
            son_obj_all: List[List[torch.Tensor]] = [[], [], []]
            for st in range(0, n, bs):
                ed = min(st + bs, n)
                sx = torch.stack(son_tensors[st:ed]).to(device)
                sf = model.sonar.neck(model.sonar.backbone(sx))
                sc, sb, so = model.sonar.bbox_head(sf)
                for lvl in range(3):
                    son_cls_all[lvl].append(sc[lvl].cpu())
                    son_bbox_all[lvl].append(sb[lvl].cpu())
                    son_obj_all[lvl].append(so[lvl].cpu())
            son_cls_cat = [torch.cat(x, dim=0) for x in son_cls_all]
            son_bbox_cat = [torch.cat(x, dim=0) for x in son_bbox_all]
            son_obj_cat = [torch.cat(x, dim=0) for x in son_obj_all]

            def eval_gate(c_evid: Optional[torch.Tensor], c_mobj: Optional[torch.Tensor], gvec: torch.Tensor) -> Dict[str, float]:
                preds: List[Dict[str, Any]] = []
                for st in range(0, n, bs):
                    ed = min(st + bs, n)
                    sc_b = [t[st:ed].to(device) for t in son_cls_cat]
                    sb_b = [t[st:ed].to(device) for t in son_bbox_cat]
                    so_b = [t[st:ed].to(device) for t in son_obj_cat]
                    if c_evid is not None and c_mobj is not None:
                        gb = gvec[st:ed].to(device)
                        if float(gb.max()) > 0.0:
                            sc_b = model.cls_gate(sc_b, c_evid[st:ed].to(device), c_mobj[st:ed].to(device), gb)
                    outs = model.sonar.bbox_head.predict_by_feat(sc_b, sb_b, so_b, batch_img_metas=son_metas[st:ed], rescale=True)
                    preds.extend(preds_to_coco(outs, [int(m["image_id"]) for m in son_metas[st:ed]]))
                m = coco_eval(son_coco, preds)
                return {"AP50": round(m["AP50"] * 100.0, 4), "mAP": round(m["mAP"] * 100.0, 4)}

            dinf_m = eval_gate(None, None, torch.zeros(n, dtype=torch.float32))
            dinf_drift = abs(dinf_m["AP50"] - orig_seed["dinf"]["AP50"])
            assert dinf_drift < 1e-3, f"UXO {arm_name} s{seed} dinf drift={dinf_drift}"

            s_rec: Dict[str, Any] = {"dinf": dinf_m, "dinf_drift_vs_phaseA_pp": round(dinf_drift, 6), "conditions": {}}
            for cname in w9a.COCO_UXO_CONDS:
                cc = cam_caches[cname]
                ge_raw, _ = rgbs50_w3.dqe_forward_from_stats(
                    model.dqe, cc["stats"].to(device), cc["iqm"].to(device), cc["conf"].to(device), cam_img_max=cc["img_max"].to(device)
                )
                ge_raw_cpu = ge_raw.cpu()
                ge_v2_orig = ge_raw_cpu * torch.from_numpy(g_orig_by_cond[cname])
                ge_v2_half = ge_raw_cpu * torch.from_numpy(g_half_by_cond[cname])
                c_evid, c_mobj = cc["evid"], cc["conf"][:, 0]

                raw_prev = orig_seed["conditions"][cname]["raw"]
                v2_prev = orig_seed["conditions"][cname]["v2"]

                if float(ge_v2_half.max()) == 0.0:
                    half_m = dict(dinf_m)
                elif torch.equal(ge_v2_half, ge_v2_orig):
                    half_m = {"AP50": v2_prev["AP50"], "mAP": v2_prev["mAP"]}
                elif torch.equal(ge_v2_half, ge_raw_cpu):
                    half_m = {"AP50": raw_prev["AP50"], "mAP": raw_prev["mAP"]}
                else:
                    half_m = eval_gate(c_evid, c_mobj, ge_v2_half)

                s_rec["conditions"][cname] = {
                    "raw": raw_prev,
                    "v2_1x": v2_prev,
                    "v2_05x": {
                        **half_m,
                        "gate_mean": round(float(ge_v2_half.mean()), 5),
                        "tta_ge035": int((ge_v2_half >= 0.35).sum()),
                    },
                }

            per_seed[f"seed{seed}"] = s_rec
            seed_cache.write_text(json.dumps(s_rec, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
            b4 = s_rec["conditions"]["snow_bokeh_d4"]
            c4 = s_rec["conditions"]["snow_clump_d4"]
            print(
                f"    [{arm_name} s{seed}] bokeh_d4 {b4['raw']['AP50']:.2f}->{b4['v2_1x']['AP50']:.2f}->{b4['v2_05x']['AP50']:.2f} "
                f"| clump_d4 {c4['raw']['AP50']:.2f}->{c4['v2_1x']['AP50']:.2f}->{c4['v2_05x']['AP50']:.2f} (dinf={dinf_m['AP50']:.2f}) [{time.time()-ts:.1f}s]",
                flush=True,
            )
            del model, son_cls_cat, son_bbox_cat, son_obj_cat
            torch.cuda.empty_cache()

        dinf_arr = np.array([per_seed[f"seed{s}"]["dinf"]["AP50"] for s in range(8)])
        dinf_map_arr = np.array([per_seed[f"seed{s}"]["dinf"]["mAP"] for s in range(8)])
        agg: Dict[str, Any] = {}
        for cname in w9a.COCO_UXO_CONDS:
            raw_a = np.array([per_seed[f"seed{s}"]["conditions"][cname]["raw"]["AP50"] for s in range(8)])
            v1_a = np.array([per_seed[f"seed{s}"]["conditions"][cname]["v2_1x"]["AP50"] for s in range(8)])
            v05_a = np.array([per_seed[f"seed{s}"]["conditions"][cname]["v2_05x"]["AP50"] for s in range(8)])
            v1_m = np.array([per_seed[f"seed{s}"]["conditions"][cname]["v2_1x"]["mAP"] for s in range(8)])
            v05_m = np.array([per_seed[f"seed{s}"]["conditions"][cname]["v2_05x"]["mAP"] for s in range(8)])

            d_vs_raw_m, d_vs_raw_sd, d_vs_raw_ci = paired_ci_df7(v05_a - raw_a)
            d_vs_1x_m, d_vs_1x_sd, d_vs_1x_ci = paired_ci_df7(v05_a - v1_a)
            agg[cname] = {
                "raw_AP50": round(float(raw_a.mean()), 3),
                "v2_1x_AP50": round(float(v1_a.mean()), 3),
                "v2_05x_AP50": round(float(v05_a.mean()), 3),
                "v2_1x_mAP": round(float(v1_m.mean()), 3),
                "v2_05x_mAP": round(float(v05_m.mean()), 3),
                "raw_vs_dinf_pp": round(float((raw_a - dinf_arr).mean()), 3),
                "v2_1x_vs_dinf_pp": round(float((v1_a - dinf_arr).mean()), 3),
                "v2_05x_vs_dinf_pp": round(float((v05_a - dinf_arr).mean()), 3),
                "v2_05x_minus_raw_pp": round(d_vs_raw_m, 3),
                "v2_05x_minus_raw_sd": round(d_vs_raw_sd, 3),
                "v2_05x_minus_raw_ci95": d_vs_raw_ci,
                "v2_05x_gt_raw_n_of_8": int(np.sum(v05_a > raw_a + 1e-6)),
                "v2_05x_minus_1x_pp": round(d_vs_1x_m, 3),
                "v2_05x_minus_1x_sd": round(d_vs_1x_sd, 3),
                "v2_05x_minus_1x_ci95": d_vs_1x_ci,
                "v2_05x_gt_1x_n_of_8": int(np.sum(v05_a > v1_a + 1e-6)),
                "v2_05x_lt_1x_n_of_8": int(np.sum(v05_a < v1_a - 1e-6)),
                "recovery_1x_pct": recovery_ratio_pct(float(raw_a.mean()), float(v1_a.mean()), float(dinf_arr.mean())),
                "recovery_05x_pct": recovery_ratio_pct(float(raw_a.mean()), float(v05_a.mean()), float(dinf_arr.mean())),
                "gate_mean_raw": round(float(np.mean([per_seed[f"seed{s}"]["conditions"][cname]["raw"]["gate_mean"] for s in range(8)])), 5),
                "gate_mean_1x": round(float(np.mean([per_seed[f"seed{s}"]["conditions"][cname]["v2_1x"]["gate_mean"] for s in range(8)])), 5),
                "gate_mean_05x": round(float(np.mean([per_seed[f"seed{s}"]["conditions"][cname]["v2_05x"]["gate_mean"] for s in range(8)])), 5),
                "tta_ge035_raw_mean": round(float(np.mean([per_seed[f"seed{s}"]["conditions"][cname]["raw"]["tta_ge035"] for s in range(8)])), 1),
                "tta_ge035_1x_mean": round(float(np.mean([per_seed[f"seed{s}"]["conditions"][cname]["v2_1x"]["tta_ge035"] for s in range(8)])), 1),
                "tta_ge035_05x_mean": round(float(np.mean([per_seed[f"seed{s}"]["conditions"][cname]["v2_05x"]["tta_ge035"] for s in range(8)])), 1),
            }
        arm_results[arm_name] = {
            "dinf_AP50_mean": round(float(dinf_arr.mean()), 3),
            "dinf_mAP_mean": round(float(dinf_map_arr.mean()), 3),
            "summary_8seed": agg,
            "per_seed": per_seed,
        }

    del son_tensors, cam_caches
    gc.collect()
    print(f"[Ablation 0.5x Delta · UXO Val1531] Completed in {time.time() - t0:.1f}s", flush=True)
    return {
        "g_spatial_stats_1x": stats_1x,
        "g_spatial_stats_05x": stats_05x,
        "arms": arm_results,
    }


# ---------------------------------------------------------------------------
# 2. RGBS50 Val6518 (All 3 Seeds: s11, s23, s37)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_rgbs50_delta_half(device: torch.device) -> Dict[str, Any]:
    print("\n[Ablation 0.5x Delta · RGBS50 Val6518] Full 3 seeds (s11, s23, s37)...", flush=True)
    t0 = time.time()
    classes = rgbs50_w3.check_freeze()
    rows = rgbs50_w3.load_paired_rows("val")
    pairs, camids = w8b.load_rgbs50_val_dual()
    assert [r["sample_id"] for r in rows if r["cam_valid"]] == [sid for sid, _ in pairs]
    mapping = {sid: i for i, sid in enumerate(camids)}
    dual_cam_idx = [mapping[sid] for sid, _ in pairs]
    base_cc = torch.load(str(w8b.RGBS50_CACHE / "val_cam_summary_10lv.pt"), map_location="cpu", weights_only=True)

    g_orig_by_cond: Dict[str, np.ndarray] = {}
    g_half_by_cond: Dict[str, np.ndarray] = {}
    stats_1x: Dict[str, Any] = {}
    stats_05x: Dict[str, Any] = {}
    dual_cam_caches: Dict[str, Dict[str, torch.Tensor]] = {}

    for p in sorted(CAM_CACHE_DIR.glob("rgbs50_gsp_*.npz")):
        cname = p.stem.replace("rgbs50_gsp_", "")
        z = np.load(p)
        g1, fac1 = compute_g_and_factors_from_npz(z, 1.0)
        err = float(np.max(np.abs(g1 - z["g"])))
        assert err < 1e-5, f"RGBS50 {cname} 1.0x reconstruction err={err}"
        g05, fac05 = compute_g_and_factors_from_npz(z, 0.5)
        g_orig_by_cond[cname] = g1
        g_half_by_cond[cname] = g05
        stats_1x[cname] = summarize_factors_and_gate(z, g1, fac1)
        stats_05x[cname] = summarize_factors_and_gate(z, g05, fac05)

    for cname in w9a.COCO_RGBS50_CONDS:
        w8b_p = W8B_CAM_CACHE / f"rgbs50_{cname}.pt"
        w9a_p = CAM_CACHE_DIR / f"rgbs50_{cname}.pt"
        if cname in base_cc["levels"]:
            dual_cam_caches[cname] = {k: v[dual_cam_idx] for k, v in base_cc["levels"][cname].items()}
        elif w8b_p.is_file():
            dual_cam_caches[cname] = torch.load(str(w8b_p), map_location="cpu", weights_only=True)
        else:
            dual_cam_caches[cname] = torch.load(str(w9a_p), map_location="cpu", weights_only=True)

    normal_13 = (
        "d0", "cast", "d1", "d2", "d3", "d4",
        "hard_sharpen", "hard_clahe_sharp", "hard_jpeg85", "hard_mild_iso",
        "d0_blur1p5", "d0_blur2p5", "d2_mild_iso",
    )
    for cname in normal_13:
        assert stats_05x[cname]["lt_099_count"] == 0 and stats_05x[cname]["exact_1_rate"] == 1.0

    def fetch(row: Dict[str, Any]) -> Tuple[str, bytes]:
        rel = row["sonar"]["image"]
        return rel, (w8b.RGBS50_DIR / rel).read_bytes()

    with ThreadPoolExecutor(max_workers=10) as pool:
        byte_map = dict(pool.map(fetch, rows))

    c2i = {c: i + 1 for i, c in enumerate(classes)}
    gt_full = {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": c} for i, c in enumerate(classes)]}
    gt_dual = {"images": [], "annotations": [], "categories": list(gt_full["categories"])}
    dual_pos = []
    aid = 1
    for i, r in enumerate(rows):
        iid = i + 1
        entry = {"id": iid, "file_name": r["sample_id"], "width": 640, "height": 640}
        gt_full["images"].append(dict(entry))
        if r["cam_valid"]:
            gt_dual["images"].append(dict(entry))
            dual_pos.append(i)
        for obj in r["sonar"]["objects"]:
            x1, y1, x2, y2 = obj["xyxy"]
            ann = {
                "id": aid, "image_id": iid, "category_id": c2i[obj["category"]],
                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
            }
            gt_full["annotations"].append(ann)
            if r["cam_valid"]:
                gt_dual["annotations"].append(ann)
            aid += 1
    dual_pos_arr = np.array(dual_pos, dtype=np.int64)
    dual_id_set = set(int(i + 1) for i in dual_pos)

    seeds = (11, 23, 37)
    per_seed: Dict[str, Any] = {}
    for seed in seeds:
        seed_cache = OUT_DIR / f"rgbs50_s{seed}.json"
        orig_seed = json.loads((PHASEA_DIR / f"rgbs50_s{seed}.json").read_text(encoding="utf-8"))
        if seed_cache.is_file():
            per_seed[f"s{seed}"] = json.loads(seed_cache.read_text(encoding="utf-8"))
            print(f"  [RGBS50 s{seed}] Loaded cache", flush=True)
            continue

        ts = time.time()
        folder = RUN_ROOT / f"rgbs50-lite/a0-lite-s{seed}"
        raw_ckpt = torch.load(str(folder / "raw_epoch_12.pt"), map_location="cpu", weights_only=True)
        sonar_ck = ROOT / f"runs/rgbs50-c2kd/A0-s{seed}/sonar.pt"
        with redirect_stdout(io.StringIO()):
            model = rgbs50_w3.RGBS50LiteModel(classes)
            model.sonar, _ = rgbs50_w3.load_detector(sonar_ck, "cpu")
            model.dqe.load_state_dict(raw_ckpt["dqe"], strict=True)
            model.cls_gate.load_state_dict(raw_ckpt["cls_gate"], strict=True)
        model = model.eval().to(device)
        heads = rgbs50_w3.extract_sonar_heads_to_ram(model.sonar, rows, byte_map, device, batch_size=16)

        for idx_im, (ow, oh) in enumerate(heads["orig_wh"]):
            gt_full["images"][idx_im]["width"] = ow
            gt_full["images"][idx_im]["height"] = oh
        for k_du, idx_im in enumerate(dual_pos):
            ow, oh = heads["orig_wh"][idx_im]
            gt_dual["images"][k_du]["width"] = ow
            gt_dual["images"][k_du]["height"] = oh

        cfg = rgbs50_w3.make_eval_cfg(model.sonar.head, device)
        metas_batch = [dict(img_shape=(640, 640), scale_factor=(1.0, 1.0)) for _ in range(16)]

        def eval_rgbs50_gate(evid_dual: Optional[torch.Tensor], mobj_dual: Optional[torch.Tensor], gate_dual: Optional[torch.Tensor]) -> Dict[str, float]:
            n_full = len(rows)
            evid_full = torch.zeros((n_full, len(classes)), dtype=torch.float32)
            mobj_full = torch.zeros((n_full,), dtype=torch.float32)
            gate_full = torch.zeros((n_full,), dtype=torch.float32)
            if evid_dual is not None and mobj_dual is not None and gate_dual is not None:
                idx_t = torch.from_numpy(dual_pos_arr)
                evid_full[idx_t] = evid_dual
                mobj_full[idx_t] = mobj_dual
                gate_full[idx_t] = gate_dual

            preds_full: List[Dict[str, Any]] = []
            preds_dual: List[Dict[str, Any]] = []
            for st in range(0, n_full, 16):
                ed = min(st + 16, n_full)
                B = ed - st
                sc_b = [t[st:ed].to(device) for t in heads["cls"]]
                sb_b = [t[st:ed].to(device) for t in heads["bbox"]]
                so_b = [t[st:ed].to(device) for t in heads["obj"]]
                gb = gate_full[st:ed].to(device)
                if float(gb.max()) > 0.0:
                    sc_b = model.cls_gate(sc_b, evid_full[st:ed].to(device), mobj_full[st:ed].to(device), gb)
                results = model.sonar.head.predict_by_feat(
                    sc_b, sb_b, so_b, batch_img_metas=metas_batch[:B], cfg=cfg, with_nms=True
                )
                preds_b = [x[x.scores.argsort(descending=True)[:cfg.max_per_img]] for x in results]
                for j, pred in enumerate(preds_b):
                    idx = st + j
                    iid = idx + 1
                    v = rgbs50_w3.View(
                        image=None, boxes=None, labels=None, ids=(),
                        original_wh=heads["orig_wh"][idx],
                        resized_wh=heads["res_wh"][idx],
                    )
                    for box, label, score in zip(
                        rgbs50_w3.original_boxes(pred.bboxes, v),
                        pred.labels.tolist(),
                        pred.scores.tolist(),
                    ):
                        if box[2] > 0 and box[3] > 0:
                            item = {"image_id": iid, "category_id": label + 1, "bbox": box, "score": score}
                            preds_full.append(item)
                            if iid in dual_id_set:
                                preds_dual.append(item)
            ef = rgbs50_w3.coco_eval_preds(gt_full, preds_full, classes)
            ed_m = rgbs50_w3.coco_eval_preds(gt_dual, preds_dual, classes)
            return {
                "full_AP50": round(ef["AP50"] * 100.0, 4),
                "full_mAP": round(ef["mAP"] * 100.0, 4),
                "dual_AP50": round(ed_m["AP50"] * 100.0, 4),
                "dual_mAP": round(ed_m["mAP"] * 100.0, 4),
            }

        dinf_m = eval_rgbs50_gate(None, None, None)
        dinf_drift = abs(dinf_m["full_AP50"] - orig_seed["dinf"]["full_AP50"])
        assert dinf_drift < 1e-3, f"RGBS50 s{seed} dinf drift={dinf_drift}"
        s_out: Dict[str, Any] = {"dinf": dinf_m, "dinf_drift_vs_phaseA_pp": round(dinf_drift, 6), "conditions": {}}

        for cname in w9a.COCO_RGBS50_CONDS:
            cc = dual_cam_caches[cname]
            ge_raw, _ = rgbs50_w3.dqe_forward_from_stats(
                model.dqe, cc["stats"].to(device), cc["iqm"].to(device), cc["conf"].to(device), cam_img_max=cc["img_max"].to(device)
            )
            ge_raw_cpu = ge_raw.cpu()
            ge_v2_orig = ge_raw_cpu * torch.from_numpy(g_orig_by_cond[cname])
            ge_v2_half = ge_raw_cpu * torch.from_numpy(g_half_by_cond[cname])
            c_evid, c_mobj = cc["evid"], cc["conf"][:, 0]

            raw_prev = orig_seed["conditions"][cname]["raw"]
            v2_prev = orig_seed["conditions"][cname]["v2"]

            if float(ge_v2_half.max()) == 0.0:
                half_m = dict(dinf_m)
            elif torch.equal(ge_v2_half, ge_v2_orig):
                half_m = {k: v2_prev[k] for k in ("full_AP50", "full_mAP", "dual_AP50", "dual_mAP")}
            elif torch.equal(ge_v2_half, ge_raw_cpu):
                half_m = {k: raw_prev[k] for k in ("full_AP50", "full_mAP", "dual_AP50", "dual_mAP")}
            else:
                half_m = eval_rgbs50_gate(c_evid, c_mobj, ge_v2_half)

            s_out["conditions"][cname] = {
                "raw": raw_prev,
                "v2_1x": v2_prev,
                "v2_05x": {
                    **half_m,
                    "gate_mean_dual": round(float(ge_v2_half.mean()), 5),
                    "tta_ge035": int((ge_v2_half >= 0.35).sum()),
                },
            }

        per_seed[f"s{seed}"] = s_out
        seed_cache.write_text(json.dumps(s_out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        b4 = s_out["conditions"]["snow_bokeh_d4"]
        c4 = s_out["conditions"]["snow_clump_d4"]
        print(
            f"  [RGBS50 s{seed}] bokeh_d4 full {b4['raw']['full_AP50']:.2f}->{b4['v2_1x']['full_AP50']:.2f}->{b4['v2_05x']['full_AP50']:.2f} "
            f"| clump_d4 {c4['raw']['full_AP50']:.2f}->{c4['v2_1x']['full_AP50']:.2f}->{c4['v2_05x']['full_AP50']:.2f} (dinf={dinf_m['full_AP50']:.2f}) [{time.time()-ts:.1f}s]",
            flush=True,
        )
        del heads, model
        torch.cuda.empty_cache()

    dinf_f = float(np.mean([per_seed[f"s{s}"]["dinf"]["full_AP50"] for s in seeds]))
    dinf_d = float(np.mean([per_seed[f"s{s}"]["dinf"]["dual_AP50"] for s in seeds]))
    summary_3seed: Dict[str, Any] = {}
    for cname in w9a.COCO_RGBS50_CONDS:
        rf = np.array([per_seed[f"s{s}"]["conditions"][cname]["raw"]["full_AP50"] for s in seeds])
        v1f = np.array([per_seed[f"s{s}"]["conditions"][cname]["v2_1x"]["full_AP50"] for s in seeds])
        v05f = np.array([per_seed[f"s{s}"]["conditions"][cname]["v2_05x"]["full_AP50"] for s in seeds])
        rd = np.array([per_seed[f"s{s}"]["conditions"][cname]["raw"]["dual_AP50"] for s in seeds])
        v1d = np.array([per_seed[f"s{s}"]["conditions"][cname]["v2_1x"]["dual_AP50"] for s in seeds])
        v05d = np.array([per_seed[f"s{s}"]["conditions"][cname]["v2_05x"]["dual_AP50"] for s in seeds])
        summary_3seed[cname] = {
            "raw_full_AP50": round(float(rf.mean()), 3),
            "v2_1x_full_AP50": round(float(v1f.mean()), 3),
            "v2_05x_full_AP50": round(float(v05f.mean()), 3),
            "v2_1x_vs_dinf_full_pp": round(float(v1f.mean() - dinf_f), 3),
            "v2_05x_vs_dinf_full_pp": round(float(v05f.mean() - dinf_f), 3),
            "v2_05x_minus_raw_full_pp": round(float((v05f - rf).mean()), 3),
            "v2_05x_minus_1x_full_pp": round(float((v05f - v1f).mean()), 3),
            "v2_05x_gt_raw_full_n_of_3": int(np.sum(v05f > rf + 1e-6)),
            "v2_05x_gt_1x_full_n_of_3": int(np.sum(v05f > v1f + 1e-6)),
            "recovery_1x_full_pct": recovery_ratio_pct(float(rf.mean()), float(v1f.mean()), dinf_f),
            "recovery_05x_full_pct": recovery_ratio_pct(float(rf.mean()), float(v05f.mean()), dinf_f),
            "raw_dual_AP50": round(float(rd.mean()), 3),
            "v2_1x_dual_AP50": round(float(v1d.mean()), 3),
            "v2_05x_dual_AP50": round(float(v05d.mean()), 3),
            "v2_1x_vs_dinf_dual_pp": round(float(v1d.mean() - dinf_d), 3),
            "v2_05x_vs_dinf_dual_pp": round(float(v05d.mean() - dinf_d), 3),
            "v2_05x_minus_raw_dual_pp": round(float((v05d - rd).mean()), 3),
            "v2_05x_minus_1x_dual_pp": round(float((v05d - v1d).mean()), 3),
            "gate_mean_raw": round(float(np.mean([per_seed[f"s{s}"]["conditions"][cname]["raw"]["gate_mean_dual"] for s in seeds])), 5),
            "gate_mean_1x": round(float(np.mean([per_seed[f"s{s}"]["conditions"][cname]["v2_1x"]["gate_mean_dual"] for s in seeds])), 5),
            "gate_mean_05x": round(float(np.mean([per_seed[f"s{s}"]["conditions"][cname]["v2_05x"]["gate_mean_dual"] for s in seeds])), 5),
            "tta_ge035_raw_mean": round(float(np.mean([per_seed[f"s{s}"]["conditions"][cname]["raw"]["tta_ge035"] for s in seeds])), 1),
            "tta_ge035_1x_mean": round(float(np.mean([per_seed[f"s{s}"]["conditions"][cname]["v2_1x"]["tta_ge035"] for s in seeds])), 1),
            "tta_ge035_05x_mean": round(float(np.mean([per_seed[f"s{s}"]["conditions"][cname]["v2_05x"]["tta_ge035"] for s in seeds])), 1),
        }
    print(f"[Ablation 0.5x Delta · RGBS50 Val6518] Completed in {time.time() - t0:.1f}s", flush=True)
    return {
        "dinf_full_AP50": round(dinf_f, 3),
        "dinf_dual_AP50": round(dinf_d, 3),
        "g_spatial_stats_1x": stats_1x,
        "g_spatial_stats_05x": stats_05x,
        "summary_3seed": summary_3seed,
        "per_seed": per_seed,
    }


# ---------------------------------------------------------------------------
# 3. RGBS2K Train (1,576) 0.5x Delta Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_rgbs2k_delta_half(device: torch.device) -> Dict[str, Any]:
    print("\n[Ablation 0.5x Delta · RGBS2K Train 1,576] Checking normal protection & morphologies...", flush=True)
    t0 = time.time()
    gate_half = LocalSpatialScatteringGate(
        delta_floor=0.50, delta_scale=0.10, delta_unif=0.10, delta_coh=0.06
    ).to(device).eval()
    rows = w8b.load_rgbs2k_train()
    sids = [r[0] for r in rows]
    d0_imgs: List[np.ndarray] = []
    with zipfile.ZipFile(w8b.RGBS2K_DIR / "RGBS2K.zip", "r") as zf:
        for _, mem in rows:
            im = cv2.imdecode(np.frombuffer(zf.read(mem), np.uint8), cv2.IMREAD_COLOR)
            d0_imgs.append(cv2.resize(im, (640, 360), interpolation=cv2.INTER_LINEAR))

    check_conds = (
        "d0", "hard_clahe_sharp", "d0_blur1p5", "d0_blur2p5",
        "snow_blur1p5", "snow_blur2p5", "snow_bokeh_d4", "snow_bokeh_d2", "snow_bokeh_pure",
        "snow_clump_d4", "snow_clump_d2", "snow_streak_d4",
    )
    out: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for cname in check_conds:
            degs = d0_imgs if cname == "d0" else list(ex.map(lambda a: w9a.generate_wave9a_condition(a[0], a[1], a[2]), [(d0_imgs[j], sids[j], cname) for j in range(len(sids))]))
            g_arr, det = w9a.eval_gspatial_on_bgr_list(gate_half, degs, device, batch_size=32)
            out[cname] = w9a.summarize_g_spatial(g_arr, det)
            print(
                f"  [RGBS2K 0.5x {cname:16s}] mean={out[cname]['g_mean']:.4f} <0.99={out[cname]['lt_099_count']:4d} ==0:{out[cname]['exact_0_rate']*100:5.1f}%",
                flush=True,
            )
    print(f"[Ablation 0.5x Delta · RGBS2K] Completed in {time.time() - t0:.1f}s", flush=True)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    t_all = time.time()
    out_json = OUT_DIR / "ablation_delta_half_summary.json"
    summary: Dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
    summary.update({
        "test_content_read": False,
        "experiment": "Wave 9A-Ablation-DeltaHalf",
        "role": "post_hoc_sensitivity_ablation_keeping_optionA_frozen_main",
        "params_frozen_tau": {"tau_floor": 2.05, "tau_scale": 0.66, "tau_unif": 0.45, "tau_coh": 0.28},
        "params_delta_1x": {"delta_floor": 1.00, "delta_scale": 0.20, "delta_unif": 0.20, "delta_coh": 0.12},
        "params_delta_05x": {"delta_floor": 0.50, "delta_scale": 0.10, "delta_unif": 0.10, "delta_coh": 0.06},
    })

    if "UXO_Val1531_16models" not in summary:
        summary["UXO_Val1531_16models"] = run_uxo_delta_half(device)
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    else:
        print("[Ablation 0.5x Delta · UXO Val1531] Loaded completed 16-model summary from cache", flush=True)

    summary["RGBS50_Val6518_3models"] = run_rgbs50_delta_half(device)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    summary["RGBS2K_Train1576_05x"] = run_rgbs2k_delta_half(device)
    if REVIEW_UIEB_JSON.is_file():
        summary["UIEB_Real890_review_ref"] = json.loads(REVIEW_UIEB_JSON.read_text(encoding="utf-8"))

    summary["elapsed_sec"] = round(time.time() - t_all, 2)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n[DONE Wave 9A-Ablation-DeltaHalf] Saved {out_json} in {time.time() - t_all:.1f}s (test_content_read=False)", flush=True)


if __name__ == "__main__":
    main()
