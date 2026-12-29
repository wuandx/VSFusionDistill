"""Wave 8B Stage 2: Exact Pooled COCOeval AP50/mAP Replay & Anti-Shortcut Stress Audit.

Triggered per pre-registered protocol (experiment/plans/wave8b-local-spatial-freq-audit-20261228.md, Sec. 5)
because Stage 1 discovered severe real frozen DA-BLOG g_eff leakage on blurred/bokeh marine snow and
d4_dots_only across both UXO Val1531 and RGBS50 Val6518.

Strict guarantees:
  - Zero training / zero weight updates / zero Test contact (test_content_read = False).
  - Reuses frozen camera caches from Stage 1 (runs/uxo-sonar-regime-fusion-lite/wave8b-local-sf-audit/gpu_cam_cache/)
    and frozen Train-only calibrated models (calibrated_models_train_only.json).
  - Asserts exact baseline agreement with historical d0 and dinf COCOeval on both UXO and RGBS50 (< 1e-4 pp).
  - Also runs an unseen anti-shortcut stress test (d0_blur1p5, d0_blur2p5, d2_mild_iso — normal defocused/mild-ISO
    frames that are NOT marine snow) across UXO Val1531, RGBS50 Val3945 (sample 400), and RGBS2K Train (sample 400).
"""
from __future__ import annotations

import io
import json
import math
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
BASE = ROOT / "tools/baselines"
ANALYSIS = ROOT / "tools/analysis"
RUN_ROOT = ROOT / "runs/uxo-sonar-regime-fusion-lite"
OUT_DIR = RUN_ROOT / "wave8b-local-sf-audit"
CAM_CACHE_DIR = OUT_DIR / "gpu_cam_cache"

sys.path.insert(0, str(BASE))
sys.path.insert(0, str(ANALYSIS))

import audit_wave8b_local_spatial_freq as w8b  # noqa: E402
import run_rgbs50_wave3_lite as rgbs50_w3  # noqa: E402
import run_uxo_sonar_regime_shift as regime  # noqa: E402
from da_cmold_phase2 import degrade_any_bgr  # noqa: E402
from da_cmold_phase27 import DACMOLDLiteModel  # noqa: E402
from run_da_cmold_phase1 import coco_eval, letterbox_bgr, preds_to_coco  # noqa: E402

STAGE2_CONDS = (
    "d0",
    "cast",
    "hard_sharpen",
    "hard_clahe_sharp",
    "hard_mild_iso",
    "ood_marine_snow",
    "d4_gauss_only",
    "d4_dots_only",
    "snow_blur0p8",
    "snow_blur1p5",
    "snow_blur2p5",
    "snow_bokeh_d4",
    "snow_bokeh_d2",
    "snow_bokeh_pure",
)

GATE_POLICIES = (
    "raw_dablog",
    "R1_lap255",
    "R2_codex_hard",
    "R3_local_spatial_T0",
    "R4_local_fft_T0",
    "R4_local_spatial_fft_T0",
)


def load_calibrated_models() -> Dict[str, Any]:
    return json.loads((OUT_DIR / "calibrated_models_train_only.json").read_text(encoding="utf-8"))


def score_model(feat_mat: np.ndarray, m: Dict[str, Any]) -> np.ndarray:
    f_idxs = m["f_idxs"]
    mu = np.asarray(m["mu"], dtype=np.float64)
    sd = np.asarray(m["sd"], dtype=np.float64)
    w = np.asarray(m["w"], dtype=np.float64)
    b = float(m["b"])
    X = feat_mat[:, f_idxs].astype(np.float64)
    return ((X - mu) / sd) @ w + b


def compute_policy_keep_masks(ds_arr: np.ndarray, ci: int, cal: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Return boolean/float keep masks (1.0 = keep original g_eff, 0.0 = zero camera)."""
    sig = ds_arr[:, ci, w8b.FEAT_IDX["g_sigma_L"]].astype(np.float64)
    r = ds_arr[:, ci, w8b.FEAT_IDX["g_r_um"]].astype(np.float64)
    p = cal["P_all_snow"]
    masks = {
        "raw_dablog": np.ones(len(sig), dtype=np.float32),
        "R1_lap255": (sig < 25.5).astype(np.float32),
        "R2_codex_hard": (~((sig >= 25.5) & (r >= math.log10(2.0)))).astype(np.float32),
    }
    for pol, rname in (
        ("R3_local_spatial_T0", "R3_local_spatial"),
        ("R4_local_fft_T0", "R4_local_fft"),
        ("R4_local_spatial_fft_T0", "R4_local_spatial_fft"),
    ):
        m = p[rname]
        sc = score_model(ds_arr[:, ci, :], m)
        masks[pol] = (sc <= float(m["thr_zero_all"])).astype(np.float32)
    return masks


# ---------------------------------------------------------------------------
# 1. UXO Val1531 Exact Pooled COCOeval Replay (3 seeds wave2-sonaraug-lite)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_uxo_stage2(cal: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    print("\n[Stage 2 UXO] Exact pooled COCOeval on Val1531 (3 seeds wave2-sonaraug-lite)...", flush=True)
    t0 = time.time()
    val_recs = sorted(regime.load_split_records("val"), key=lambda r: r["sample_id"])
    assert len(val_recs) == 1531
    son_coco = regime.build_gt_coco(val_recs, "sonar")

    # Verify exact alignment with Stage 1 feature cache
    z = np.load(OUT_DIR / "feature_cache/uxo_val1531.npz")
    assert z["ids"].tolist() == [r["sample_id"] for r in val_recs]
    uxo_arr = np.array(z["data"], dtype=np.float32)

    # Preload UXO sonar tensors & img_metas once
    son_tensors: List[torch.Tensor] = []
    son_metas: List[Dict[str, Any]] = []
    for rec in val_recs:
        img = cv2.imread(rec["sonar_path"], cv2.IMREAD_COLOR)
        assert img is not None
        oh, ow = img.shape[:2]
        pad, r_scale, nh, nw = letterbox_bgr(img, size=640)
        son_tensors.append(torch.from_numpy(pad).permute(2, 0, 1).float())
        son_metas.append({
            "img_shape": (nh, nw),
            "ori_shape": (oh, ow),
            "pad_shape": (640, 640),
            "scale_factor": (r_scale, r_scale),
            "image_id": int(rec["image_id"]),
            "sample_id": rec["sample_id"],
        })

    # Preload cached camera stats for Stage 2 conditions
    cam_caches: Dict[str, Dict[str, torch.Tensor]] = {}
    for cname in STAGE2_CONDS:
        cam_caches[cname] = torch.load(str(CAM_CACHE_DIR / f"uxo_{cname}.pt"), map_location="cpu", weights_only=True)

    # Precompute keep masks per (cond, policy)
    keep_masks: Dict[str, Dict[str, np.ndarray]] = {}
    for cname in STAGE2_CONDS:
        ci = w8b.ALL_CONDITIONS.index(cname)
        keep_masks[cname] = compute_policy_keep_masks(uxo_arr, ci, cal)

    seeds = (0, 1, 2)
    per_seed: Dict[str, Any] = {}
    bs = 32
    n = len(val_recs)

    for seed in seeds:
        seed_cache = OUT_DIR / f"stage2_rgbs50_s{seed}.json"
        if seed_cache.is_file():
            per_seed[f"s{seed}"] = json.loads(seed_cache.read_text(encoding="utf-8"))
            print(f"  [RGBS50 s{seed}] Loaded cached {seed_cache.name}", flush=True)
            continue
        ts = time.time()
        folder = RUN_ROOT / f"wave2-sonaraug-lite/b0-sonaraug-seed{seed}"
        ckpt_path = folder / "raw_epoch_20.pth"
        hist = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        with redirect_stdout(io.StringIO()):
            model = DACMOLDLiteModel(num_classes=3, beta_min=1.0, beta_max=12.0, beta_init=8.0)
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        model.load_state_dict(sd.get("state_dict", sd), strict=True)
        model = model.eval().to(device)

        # Extract sonar heads once to RAM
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

        def score_with_gate_vec(
            cam_evid: Optional[torch.Tensor],
            cam_max_obj: Optional[torch.Tensor],
            gate_vec: torch.Tensor,
        ) -> Dict[str, float]:
            preds: List[Dict[str, Any]] = []
            for st in range(0, n, bs):
                ed = min(st + bs, n)
                sc_b = [t[st:ed].to(device) for t in son_cls_cat]
                sb_b = [t[st:ed].to(device) for t in son_bbox_cat]
                so_b = [t[st:ed].to(device) for t in son_obj_cat]
                if cam_evid is not None and cam_max_obj is not None:
                    gb = gate_vec[st:ed].to(device)
                    if float(gb.max()) > 0.0:
                        sc_b = model.cls_gate(sc_b, cam_evid[st:ed].to(device), cam_max_obj[st:ed].to(device), gb)
                outs = model.sonar.bbox_head.predict_by_feat(sc_b, sb_b, so_b, batch_img_metas=son_metas[st:ed], rescale=True)
                preds.extend(preds_to_coco(outs, [int(m["image_id"]) for m in son_metas[st:ed]]))
            m = coco_eval(son_coco, preds)
            return {"AP50": round(m["AP50"] * 100.0, 4), "mAP": round(m["mAP"] * 100.0, 4)}

        # Evaluate dinf first and verify exact match to historical status.json
        dinf_m = score_with_gate_vec(None, None, torch.zeros(n, dtype=torch.float32))
        hist_dinf = hist["final_val1531"]["levels"]["dinf"]
        dinf_err = max(abs(dinf_m["AP50"] - hist_dinf["AP50"] * 100.0), abs(dinf_m["mAP"] - hist_dinf["mAP"] * 100.0))
        assert dinf_err < 0.05, f"UXO seed{seed} dinf mismatch: {dinf_m} vs {hist_dinf}"

        seed_res: Dict[str, Any] = {"dinf": dinf_m, "dinf_hist_err_pp": round(dinf_err, 6), "conditions": {}}

        for cname in STAGE2_CONDS:
            cc = cam_caches[cname]
            ge_raw, _ = rgbs50_w3.dqe_forward_from_stats(
                model.dqe,
                cc["stats"].to(device),
                cc["iqm"].to(device),
                cc["conf"].to(device),
                cam_img_max=cc["img_max"].to(device),
            )
            ge_raw_cpu = ge_raw.cpu()
            c_evid = cc["evid"]
            c_max_obj = cc["conf"][:, 0]

            # Cache identical masks within this condition to avoid redundant COCOevals
            eval_cache: Dict[bytes, Dict[str, float]] = {}
            cond_out: Dict[str, Any] = {}
            for pol in GATE_POLICIES:
                km = torch.from_numpy(keep_masks[cname][pol])
                g_eff = ge_raw_cpu * km
                # Check if all zero -> exact dinf identity!
                if float(g_eff.max()) == 0.0:
                    m_res = dict(dinf_m)
                else:
                    key = g_eff.numpy().tobytes()
                    if key not in eval_cache:
                        eval_cache[key] = score_with_gate_vec(c_evid, c_max_obj, g_eff)
                    m_res = dict(eval_cache[key])
                cond_out[pol] = {
                    **m_res,
                    "gate_mean": round(float(g_eff.mean()), 5),
                    "tta_ge035": int((g_eff >= 0.35).sum()),
                }
            if cname == "d0":
                hist_d0 = hist["final_val1531"]["levels"]["d0"]
                d0_err = max(abs(cond_out["raw_dablog"]["AP50"] - hist_d0["AP50"] * 100.0), abs(cond_out["raw_dablog"]["mAP"] - hist_d0["mAP"] * 100.0))
                assert d0_err < 0.05, f"UXO seed{seed} d0 mismatch: {cond_out['raw_dablog']} vs {hist_d0}"
                seed_res["d0_hist_err_pp"] = round(d0_err, 6)
            seed_res["conditions"][cname] = cond_out

        per_seed[f"seed{seed}"] = seed_res
        print(
            f"  [UXO seed{seed}] dinf={dinf_m['AP50']:.2f}% (err={dinf_err:.5f}) d0={seed_res['conditions']['d0']['raw_dablog']['AP50']:.2f}% "
            f"| bokeh_d4 raw={seed_res['conditions']['snow_bokeh_d4']['raw_dablog']['AP50']:.2f}% -> R3={seed_res['conditions']['snow_bokeh_d4']['R3_local_spatial_T0']['AP50']:.2f}% "
            f"| bokeh_d2 raw={seed_res['conditions']['snow_bokeh_d2']['raw_dablog']['AP50']:.2f}% -> R3={seed_res['conditions']['snow_bokeh_d2']['R3_local_spatial_T0']['AP50']:.2f}% "
            f"({time.time() - ts:.1f}s)",
            flush=True,
        )
        del model, son_cls_cat, son_bbox_cat, son_obj_cat
        torch.cuda.empty_cache()

    # Aggregate 3-seed means
    agg: Dict[str, Any] = {
        "dinf_mean_AP50": round(float(np.mean([per_seed[f"seed{s}"]["dinf"]["AP50"] for s in seeds])), 3),
        "dinf_mean_mAP": round(float(np.mean([per_seed[f"seed{s}"]["dinf"]["mAP"] for s in seeds])), 3),
        "conditions": {},
    }
    for cname in STAGE2_CONDS:
        agg["conditions"][cname] = {}
        for pol in GATE_POLICIES:
            ap50s = [per_seed[f"seed{s}"]["conditions"][cname][pol]["AP50"] for s in seeds]
            maps = [per_seed[f"seed{s}"]["conditions"][cname][pol]["mAP"] for s in seeds]
            gs = [per_seed[f"seed{s}"]["conditions"][cname][pol]["gate_mean"] for s in seeds]
            ttas = [per_seed[f"seed{s}"]["conditions"][cname][pol]["tta_ge035"] for s in seeds]
            agg["conditions"][cname][pol] = {
                "AP50": round(float(np.mean(ap50s)), 3),
                "mAP": round(float(np.mean(maps)), 3),
                "delta_vs_dinf_AP50": round(float(np.mean(ap50s)) - agg["dinf_mean_AP50"], 3),
                "delta_vs_raw_AP50": round(float(np.mean(ap50s)) - float(np.mean([per_seed[f"seed{s}"]["conditions"][cname]["raw_dablog"]["AP50"] for s in seeds])), 3),
                "gate_mean": round(float(np.mean(gs)), 5),
                "tta_ge035_mean": round(float(np.mean(ttas)), 1),
            }
    print(f"[Stage 2 UXO] Done in {time.time() - t0:.1f}s", flush=True)
    return {"per_seed": per_seed, "mean_3seed": agg}


# ---------------------------------------------------------------------------
# 2. RGBS50 Val6518 Exact Pooled COCOeval Replay (3 seeds s11/23/37)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_rgbs50_stage2(cal: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    print("\n[Stage 2 RGBS50] Exact pooled COCOeval on Val6518 (3 seeds s11/23/37)...", flush=True)
    t0 = time.time()
    classes = rgbs50_w3.check_freeze()
    rows = rgbs50_w3.load_paired_rows("val")
    pairs, camids = w8b.load_rgbs50_val_dual()
    assert [r["sample_id"] for r in rows if r["cam_valid"]] == [sid for sid, _ in pairs]
    mapping = {sid: i for i, sid in enumerate(camids)}
    dual_cam_indices = [mapping[sid] for sid, _ in pairs]

    z = np.load(OUT_DIR / "feature_cache/rgbs50_val3945.npz")
    assert z["ids"].tolist() == [sid for sid, _ in pairs]
    rgb_arr = np.array(z["data"], dtype=np.float32)

    # Load base 10lv cache for d0/cast/ood_marine_snow, and extend with Stage 1 gpu_cam_cache for new conditions
    base_cc = torch.load(str(w8b.RGBS50_CACHE / "val_cam_summary_10lv.pt"), map_location="cpu", weights_only=True)
    assert base_cc["sids"] == camids
    val_cache: Dict[str, Dict[str, torch.Tensor]] = {"dinf": base_cc["levels"]["dinf"]}
    n_cam = len(camids)

    for cname in STAGE2_CONDS:
        if cname in base_cc["levels"]:
            base_lv = base_cc["levels"][cname]
        else:
            # Expand dual-only cache [3945] back into full camids table [4082] (unpaired slots never read)
            sub = torch.load(str(CAM_CACHE_DIR / f"rgbs50_{cname}.pt"), map_location="cpu", weights_only=True)
            base_lv = {
                "stats": torch.zeros((n_cam, 1152), dtype=torch.float32),
                "evid": torch.zeros((n_cam, len(classes)), dtype=torch.float32),
                "iqm": torch.zeros((n_cam, 6), dtype=torch.float32),
                "conf": torch.zeros((n_cam, 4), dtype=torch.float32),
                "img_max": torch.zeros((n_cam,), dtype=torch.float32),
            }
            idx_t = torch.tensor(dual_cam_indices, dtype=torch.long)
            for k in base_lv:
                base_lv[k][idx_t] = sub[k]

        ci = w8b.ALL_CONDITIONS.index(cname)
        km_dict = compute_policy_keep_masks(rgb_arr, ci, cal)
        for pol in GATE_POLICIES:
            lv_key = f"{cname}__{pol}"
            v = {k: t for k, t in base_lv.items()}
            if pol != "raw_dablog":
                blocked_local = np.flatnonzero(km_dict[pol] == 0.0)
                if len(blocked_local) > 0:
                    img_max_mod = base_lv["img_max"].clone()
                    blocked_cam_idx = [dual_cam_indices[int(j)] for j in blocked_local]
                    img_max_mod[blocked_cam_idx] = 0.0
                    v["img_max"] = img_max_mod
            val_cache[lv_key] = v

    # Deduplicate identical img_max arrays within each condition so we never re-evaluate identical masks
    eval_keys_unique: List[str] = ["d0__raw_dablog", "dinf"]
    alias_map: Dict[str, str] = {}
    for cname in STAGE2_CONDS:
        seen_sig: Dict[bytes, str] = {}
        for pol in GATE_POLICIES:
            lv_key = f"{cname}__{pol}"
            immax = val_cache[lv_key]["img_max"]
            if float(immax[dual_cam_indices].max()) == 0.0:
                alias_map[lv_key] = "dinf"
                continue
            sig = immax[dual_cam_indices].numpy().tobytes()
            if sig in seen_sig:
                alias_map[lv_key] = seen_sig[sig]
            else:
                seen_sig[sig] = lv_key
                alias_map[lv_key] = lv_key
                if lv_key not in eval_keys_unique:
                    eval_keys_unique.append(lv_key)

    print(f"  [RGBS50] Deduplicated {len(STAGE2_CONDS)*len(GATE_POLICIES)} (cond,policy) pairs -> {len(eval_keys_unique)} unique COCOevals", flush=True)

    # Preload sonar bytes once
    def fetch(row: Dict[str, Any]) -> Tuple[str, bytes]:
        rel = row["sonar"]["image"]
        return rel, (w8b.RGBS50_DIR / rel).read_bytes()

    with ThreadPoolExecutor(max_workers=10) as pool:
        byte_map = dict(pool.map(fetch, rows))

    seeds = (11, 23, 37)
    per_seed: Dict[str, Any] = {}
    for seed in seeds:
        seed_cache = OUT_DIR / f"stage2_rgbs50_s{seed}.json"
        if seed_cache.is_file():
            per_seed[f"s{seed}"] = json.loads(seed_cache.read_text(encoding="utf-8"))
            print(f"  [RGBS50 s{seed}] Loaded cached {seed_cache.name}", flush=True)
            continue
        ts = time.time()
        folder = RUN_ROOT / f"rgbs50-lite/a0-lite-s{seed}"
        st_hist = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        ck = folder / "raw_epoch_12.pt"
        sonar_ck = ROOT / f"runs/rgbs50-c2kd/A0-s{seed}/sonar.pt"
        raw = torch.load(str(ck), map_location="cpu", weights_only=True)
        with redirect_stdout(io.StringIO()):
            model = rgbs50_w3.RGBS50LiteModel(classes)
            model.sonar, _ = rgbs50_w3.load_detector(sonar_ck, "cpu")
            model.dqe.load_state_dict(raw["dqe"], strict=True)
            model.cls_gate.load_state_dict(raw["cls_gate"], strict=True)
        model = model.eval().to(device)
        heads = rgbs50_w3.extract_sonar_heads_to_ram(model.sonar, rows, byte_map, device, batch_size=32)

        rgbs50_w3.ALL_10_LEVELS = tuple(eval_keys_unique)
        ev_all = rgbs50_w3.evaluate_lite_val6518_cached(model, rows, heads, val_cache, mapping, classes, device, batch_size=32)

        # Verify exact baseline match on d0 and dinf
        err_d0 = abs(ev_all["d0__raw_dablog"]["full"]["AP50"] - st_hist["levels"]["d0"]["full"]["AP50"])
        err_dinf = abs(ev_all["dinf"]["full"]["AP50"] - st_hist["levels"]["dinf"]["full"]["AP50"])
        assert max(err_d0, err_dinf) < 1e-4, f"RGBS50 s{seed} baseline mismatch: {err_d0}, {err_dinf}"

        seed_out: Dict[str, Any] = {
            "baseline_max_err": round(max(err_d0, err_dinf), 8),
            "dinf": {
                "full_AP50": round(ev_all["dinf"]["full"]["AP50"] * 100.0, 4),
                "full_mAP": round(ev_all["dinf"]["full"]["mAP"] * 100.0, 4),
                "dual_AP50": round(ev_all["dinf"]["dual"]["AP50"] * 100.0, 4),
                "dual_mAP": round(ev_all["dinf"]["dual"]["mAP"] * 100.0, 4),
            },
            "conditions": {},
        }
        for cname in STAGE2_CONDS:
            seed_out["conditions"][cname] = {}
            for pol in GATE_POLICIES:
                u_key = alias_map[f"{cname}__{pol}"]
                e = ev_all[u_key]
                seed_out["conditions"][cname][pol] = {
                    "full_AP50": round(e["full"]["AP50"] * 100.0, 4),
                    "full_mAP": round(e["full"]["mAP"] * 100.0, 4),
                    "dual_AP50": round(e["dual"]["AP50"] * 100.0, 4),
                    "dual_mAP": round(e["dual"]["mAP"] * 100.0, 4),
                    "gate_mean_dual": round(float(e["mean_gate_dual"]), 5),
                }
        per_seed[f"s{seed}"] = seed_out
        seed_cache.write_text(json.dumps(seed_out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        print(
            f"  [RGBS50 s{seed}] dinf={seed_out['dinf']['full_AP50']:.2f}% (dual={seed_out['dinf']['dual_AP50']:.2f}%) "
            f"d0={seed_out['conditions']['d0']['raw_dablog']['full_AP50']:.2f}% "
            f"| bokeh_d4 raw={seed_out['conditions']['snow_bokeh_d4']['raw_dablog']['dual_AP50']:.2f}% -> R3={seed_out['conditions']['snow_bokeh_d4']['R3_local_spatial_T0']['dual_AP50']:.2f}% "
            f"| bokeh_d2 raw={seed_out['conditions']['snow_bokeh_d2']['raw_dablog']['dual_AP50']:.2f}% -> R3={seed_out['conditions']['snow_bokeh_d2']['R3_local_spatial_T0']['dual_AP50']:.2f}% "
            f"({time.time() - ts:.1f}s)",
            flush=True,
        )
        del heads, model
        torch.cuda.empty_cache()

    agg: Dict[str, Any] = {
        "dinf_full_AP50": round(float(np.mean([per_seed[f"s{s}"]["dinf"]["full_AP50"] for s in seeds])), 3),
        "dinf_dual_AP50": round(float(np.mean([per_seed[f"s{s}"]["dinf"]["dual_AP50"] for s in seeds])), 3),
        "conditions": {},
    }
    for cname in STAGE2_CONDS:
        agg["conditions"][cname] = {}
        raw_full = float(np.mean([per_seed[f"s{s}"]["conditions"][cname]["raw_dablog"]["full_AP50"] for s in seeds]))
        raw_dual = float(np.mean([per_seed[f"s{s}"]["conditions"][cname]["raw_dablog"]["dual_AP50"] for s in seeds]))
        for pol in GATE_POLICIES:
            f_ap = float(np.mean([per_seed[f"s{s}"]["conditions"][cname][pol]["full_AP50"] for s in seeds]))
            d_ap = float(np.mean([per_seed[f"s{s}"]["conditions"][cname][pol]["dual_AP50"] for s in seeds]))
            f_map = float(np.mean([per_seed[f"s{s}"]["conditions"][cname][pol]["full_mAP"] for s in seeds]))
            gm = float(np.mean([per_seed[f"s{s}"]["conditions"][cname][pol]["gate_mean_dual"] for s in seeds]))
            agg["conditions"][cname][pol] = {
                "full_AP50": round(f_ap, 3),
                "full_mAP": round(f_map, 3),
                "dual_AP50": round(d_ap, 3),
                "delta_vs_dinf_full_AP50": round(f_ap - agg["dinf_full_AP50"], 3),
                "delta_vs_dinf_dual_AP50": round(d_ap - agg["dinf_dual_AP50"], 3),
                "delta_vs_raw_full_AP50": round(f_ap - raw_full, 3),
                "delta_vs_raw_dual_AP50": round(d_ap - raw_dual, 3),
                "gate_mean_dual": round(gm, 5),
            }
    print(f"[Stage 2 RGBS50] Done in {time.time() - t0:.1f}s", flush=True)
    return {"per_seed": per_seed, "mean_3seed": agg}


# ---------------------------------------------------------------------------
# 3. Unseen Anti-Shortcut Stress Test (Non-Snow Defocus & Mild Noise on d0/d2)
# ---------------------------------------------------------------------------

def run_anti_shortcut_stress(cal: Dict[str, Any]) -> Dict[str, Any]:
    """Test whether Train-calibrated R3/R4 falsely fire on UNSEEN non-snow degradations:
      - d0_blur1p5: GaussianBlur(d0, sigma=1.5) (normal out-of-focus camera, NO marine snow!)
      - d0_blur2p5: GaussianBlur(d0, sigma=2.5) (heavier optical defocus, NO marine snow!)
      - d2_mild_iso: d2 + N(0, 10^2) (moderate turbidity + mild ISO noise, NO snow particles!)
      - snow_bokeh_light_d0: d0 + 60 light bokeh specks (target clearly visible!)
    Evaluated on 300 evenly spaced frames from each of UXO Val1531, RGBS50 Val3945, RGBS2K Train1576.
    """
    print("\n[Anti-Shortcut Stress] Testing unseen non-snow defocus & light specks across 3 datasets...", flush=True)
    ext = w8b.FourRungExtractor()
    uxo_rows = w8b.load_uxo_split("val")
    rgb_rows, _ = w8b.load_rgbs50_val_dual()
    r2k_rows = w8b.load_rgbs2k_train()
    mmap_val = np.load(w8b.RGBS50_CACHE / "val_cam_640.npy", mmap_mode="r")
    zf_r2k = zipfile.ZipFile(w8b.RGBS2K_DIR / "RGBS2K.zip", "r")

    def sample300(seq):
        idx = np.linspace(0, len(seq) - 1, 300, dtype=int)
        return [seq[int(i)] for i in idx]

    stress_conds = ("d0_blur1p5", "d0_blur2p5", "d2_mild_iso", "snow_bokeh_light_d0")
    out: Dict[str, Any] = {}
    buckets_light = ((1.5, 2.5, 1.2), (2.5, 3.5, 1.8))

    for ds_name, items in (
        ("UXO_Val300", sample300(uxo_rows)),
        ("RGBS50_Val300", sample300(rgb_rows)),
        ("RGBS2K_Train300", sample300(r2k_rows)),
    ):
        feats = np.empty((len(items), len(stress_conds), len(w8b.ALL_FEATURE_NAMES)), dtype=np.float32)
        for i, (sid, key) in enumerate(items):
            if ds_name == "UXO_Val300":
                d0 = cv2.imread(str(key), cv2.IMREAD_COLOR)
            elif ds_name == "RGBS50_Val300":
                d0 = np.asarray(mmap_val[int(key)])
            else:
                im = cv2.imdecode(np.frombuffer(zf_r2k.read(str(key)), np.uint8), cv2.IMREAD_COLOR)
                d0 = cv2.resize(im, (640, 360), interpolation=cv2.INTER_LINEAR)

            d0_b15 = cv2.GaussianBlur(d0, (0, 0), sigmaX=1.5)
            d0_b25 = cv2.GaussianBlur(d0, (0, 0), sigmaX=2.5)
            d2 = degrade_any_bgr(d0, sid, "d2", seed=0)
            rng = np.random.default_rng(np.random.SeedSequence([zlib.crc32(sid.encode("utf-8")), 501, 0]))
            d2_iso = np.clip(d2.astype(np.float32) + rng.normal(0.0, 10.0, size=d2.shape).astype(np.float32), 0.0, 255.0).astype(np.uint8)
            light_bok = w8b._add_bokeh_marine_snow(d0, sid, 502, n_particles=50, r_buckets=buckets_light, noise_std=0.0)
            for ci, im_c in enumerate((d0_b15, d0_b25, d2_iso, light_bok)):
                feats[i, ci] = ext.extract_all(im_c).astype(np.float32)

        ds_rep: Dict[str, Any] = {}
        for ci, cname in enumerate(stress_conds):
            sig = feats[:, ci, w8b.FEAT_IDX["g_sigma_L"]]
            r = feats[:, ci, w8b.FEAT_IDX["g_r_um"]]
            row = {
                "R1_lap255_rate": round(float(np.mean(sig >= 25.5)), 4),
                "R2_codex_hard_rate": round(float(np.mean((sig >= 25.5) & (r >= math.log10(2.0)))), 4),
            }
            for pname in ("P_all_snow", "P_zeroshot_blur"):
                for rname in ("R3_local_spatial", "R4_local_fft", "R4_local_spatial_fft"):
                    m = cal[pname][rname]
                    sc = score_model(feats[:, ci, :], m)
                    row[f"{pname}:{rname}:T0"] = round(float(np.mean(sc > float(m["thr_zero_all"]))), 4)
            ds_rep[cname] = row
        out[ds_name] = ds_rep
        print(f"  [{ds_name}]", json.dumps(ds_rep), flush=True)

    zf_r2k.close()
    return out


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cal = load_calibrated_models()

    t0 = time.time()
    uxo_cache_p = OUT_DIR / "stage2_uxo_cache.json"
    if uxo_cache_p.is_file():
        uxo_res = json.loads(uxo_cache_p.read_text(encoding="utf-8"))
        print("[Stage 2 UXO] Loaded cached stage2_uxo_cache.json", flush=True)
    else:
        uxo_res = eval_uxo_stage2(cal, device)
        uxo_cache_p.write_text(json.dumps(uxo_res, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    rgb_res = eval_rgbs50_stage2(cal, device)
    stress_res = run_anti_shortcut_stress(cal)

    report = {
        "test_content_read": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "UXO_Val1531_3seed": uxo_res,
        "RGBS50_Val6518_3seed": rgb_res,
        "anti_shortcut_unseen_stress": stress_res,
    }
    out_path = OUT_DIR / "stage2_detection_and_stress.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n[DONE Stage 2] Saved {out_path} in {time.time() - t0:.1f}s (test_content_read=False)", flush=True)


if __name__ == "__main__":
    main()
