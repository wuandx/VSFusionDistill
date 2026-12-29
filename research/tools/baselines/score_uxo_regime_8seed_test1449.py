"""One-shot held-out Test1449 (and clean-13 subset) scoring for finalized 8seed-b8 models.

Strictly follows one-shot test scoring rules:
  - Scores ONLY finalized completed models (24 runs: {b0-sonar, c1-orig, c1-zs} x seed 0..7).
  - Never trains, tunes, or selects models based on Test1449.
  - Refuses to overwrite if output summary already exists.
  - Verifies zero sample/recording overlap across train/val/test and SHA-256 of all 24 checkpoints.
  - Evaluates BOTH full Test1449 (20 recordings, 1,449 pairs) AND clean-13 (13 recordings from
    original Test885, 885 pairs, never in Train2655) from the exact same single inference pass.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))

import da_cmold_phase27 as lite  # noqa: E402
from da_cmold_phase25 import PairedPhase25Dataset, collate_p25  # noqa: E402
from run_da_cmold_phase1 import coco_eval, preds_to_coco, preload_image_bytes, write_json  # noqa: E402

ARMS = ("b0-sonar", "c1-orig", "c1-zs")
SEEDS = tuple(range(8))
CONDITIONS = ("dinf", "d0", "d2", "cast", "ood_d5_veil", "ood_marine_snow", "ood_mud_occlude")
T975_DF7 = 2.3646242515927844


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_test1449_and_clean13() -> Tuple[List[Dict[str, Any]], COCO, COCO, Set[int], Dict[str, Any]]:
    src_dir = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
    reg_dir = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"
    stage_src = ROOT / "test1449_stage/DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
    stage_reg = ROOT / "test1449_stage/DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"
    test_src_dir = stage_src if stage_src.exists() else src_dir
    test_reg_dir = stage_reg if stage_reg.exists() else reg_dir

    train_ids = set(x.strip() for x in (reg_dir / "train.txt").read_text().splitlines() if x.strip())
    val_ids = set(x.strip() for x in (reg_dir / "val.txt").read_text().splitlines() if x.strip())
    test_ids = set(x.strip() for x in (test_reg_dir / "test.txt").read_text().splitlines() if x.strip())

    assert len(train_ids & test_ids) == 0, "Sample overlap train & test!"
    assert len(val_ids & test_ids) == 0, "Sample overlap val & test!"
    assert len(train_ids & val_ids) == 0, "Sample overlap train & val!"
    assert len(test_ids) == 1449, f"Expected 1449 test samples, got {len(test_ids)}"

    rec_roles: Dict[str, str] = {}
    clean13_recs: Set[str] = set()
    moved7_recs: Set[str] = set()
    with (test_reg_dir / "recordings.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["selected_pairs"]) == 0:
                continue
            rec_roles[row["recording"]] = row["role"]
            if row["role"] == "test":
                if "train" in row.get("role_change", ""):
                    moved7_recs.add(row["recording"])
                else:
                    clean13_recs.add(row["recording"])
    assert len(clean13_recs) == 13, f"Expected 13 clean recordings, got {len(clean13_recs)}"
    assert len(moved7_recs) == 7, f"Expected 7 moved recordings, got {len(moved7_recs)}"

    # Build combined sonar COCO (train + test source files) filtered strictly to test_ids
    son_by_stem: Dict[str, Tuple[Dict[str, Any], List[Dict[str, Any]], Path]] = {}
    cam_by_stem: Dict[str, Tuple[Dict[str, Any], List[Dict[str, Any]], Path]] = {}
    categories = None

    for split_name, base_d in (("train", src_dir), ("test", test_src_dir)):
        sc = json.loads((base_d / f"sonar_{split_name}_coco.json").read_text())
        cc = json.loads((base_d / f"camera_{split_name}_coco.json").read_text())
        if categories is None:
            categories = sc["categories"]
        s_anns_by_id: Dict[int, List[Dict[str, Any]]] = {}
        for a in sc["annotations"]:
            s_anns_by_id.setdefault(int(a["image_id"]), []).append(a)
        for im in sc["images"]:
            stem = Path(im["file_name"]).stem
            son_by_stem[stem] = (im, s_anns_by_id.get(int(im["id"]), []), base_d)

        c_anns_by_id: Dict[int, List[Dict[str, Any]]] = {}
        for a in cc["annotations"]:
            c_anns_by_id.setdefault(int(a["image_id"]), []).append(a)
        for im in cc["images"]:
            stem = Path(im["file_name"]).stem
            cam_by_stem[stem] = (im, c_anns_by_id.get(int(im["id"]), []), base_d)

    records: List[Dict[str, Any]] = []
    full_images: List[Dict[str, Any]] = []
    full_anns: List[Dict[str, Any]] = []
    clean_images: List[Dict[str, Any]] = []
    clean_anns: List[Dict[str, Any]] = []
    clean13_iids: Set[int] = set()
    seen_recs: Set[str] = set()

    ann_id = 1
    for idx, sid in enumerate(sorted(test_ids), start=1):
        rec = sid.rsplit("_", 1)[0]
        assert rec_roles.get(rec) == "test", f"Sample {sid} recording {rec} not in test!"
        seen_recs.add(rec)
        s_im, s_anns, s_base = son_by_stem[sid]
        c_im, _, c_base = cam_by_stem[sid]
        s_path = s_base / s_im["file_name"]
        if not s_path.exists():
            s_path = test_src_dir / s_im["file_name"]
        c_path = c_base / c_im["file_name"]
        if not c_path.exists():
            c_path = test_src_dir / c_im["file_name"]
        assert s_path.exists(), f"Missing sonar image {s_path}"
        assert c_path.exists(), f"Missing camera image {c_path}"
        assert len(s_anns) == 1, f"Expected 1 GT ann for {sid}, got {len(s_anns)}"

        im_entry = {
            "id": idx,
            "file_name": s_im["file_name"],
            "width": int(s_im["width"]),
            "height": int(s_im["height"]),
        }
        a0 = dict(s_anns[0])
        a0["id"] = ann_id
        a0["image_id"] = idx
        ann_id += 1

        full_images.append(im_entry)
        full_anns.append(a0)
        if rec in clean13_recs:
            clean13_iids.add(idx)
            clean_images.append(im_entry)
            clean_anns.append(a0)

        records.append({
            "image_id": idx,
            "sample_id": sid,
            "recording": rec,
            "sonar_path": str(s_path),
            "camera_path": str(c_path),
            "sonar_wh": (int(s_im["width"]), int(s_im["height"])),
            "camera_wh": (int(c_im["width"]), int(c_im["height"])),
            "sonar_bbox_xywh": list(a0["bbox"]),
            "category_id": int(a0["category_id"]),
            "label": int(a0["category_id"]) - 1,
            "sonar_gt": [{"bbox": list(a0["bbox"]), "category_id": int(a0["category_id"])}],
            "in_clean13": rec in clean13_recs,
        })

    assert len(seen_recs) == 20, f"Expected 20 test recordings, got {len(seen_recs)}"
    assert len(clean13_iids) == 885, f"Expected 885 clean-13 pairs, got {len(clean13_iids)}"

    def build_coco(images: List[Dict[str, Any]], anns: List[Dict[str, Any]]) -> COCO:
        coco = COCO()
        coco.dataset = {"images": images, "annotations": anns, "categories": categories}
        coco.createIndex()
        return coco

    meta = {
        "total_test_pairs": len(records),
        "total_test_recordings": len(seen_recs),
        "clean13_pairs": len(clean13_iids),
        "clean13_recordings": sorted(clean13_recs),
        "moved7_recordings": sorted(moved7_recs),
        "zero_sample_overlap_verified": True,
        "zero_recording_overlap_verified": True,
        "file_sha256": {
            "test.txt": sha256_file(test_reg_dir / "test.txt"),
            "recordings.csv": sha256_file(test_reg_dir / "recordings.csv"),
            "split-manifest.json": sha256_file(test_reg_dir / "split-manifest.json"),
            "sonar_test_coco.json": sha256_file(test_src_dir / "sonar_test_coco.json"),
            "camera_test_coco.json": sha256_file(test_src_dir / "camera_test_coco.json"),
            "sonar_train_coco.json": sha256_file(src_dir / "sonar_train_coco.json"),
            "camera_train_coco.json": sha256_file(src_dir / "camera_train_coco.json"),
        },
    }
    return records, build_coco(full_images, full_anns), build_coco(clean_images, clean_anns), clean13_iids, meta


def paired_summary(xs: List[float], ys: List[float]) -> Dict[str, Any]:
    diffs = np.array(xs, dtype=np.float64) - np.array(ys, dtype=np.float64)
    m = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    hw = T975_DF7 * sd / math.sqrt(len(diffs))
    return {
        "n": len(diffs),
        "mean_points": round(m, 4),
        "sd_points": round(sd, 4),
        "ci95_points": [round(m - hw, 4), round(m + hw, 4)],
        "pos_count": int(np.sum(diffs > 0)),
        "per_seed_deltas": [round(float(x), 4) for x in diffs],
    }


def main() -> None:
    run_root = ROOT / "runs/uxo-sonar-regime-fusion-lite/8seed-b8"
    out_path = run_root / "test1449_summary.json"
    if out_path.exists():
        raise SystemExit(f"Refusing to overwrite existing one-shot summary: {out_path}")

    t0 = time.time()
    records, coco_full, coco_clean13, clean13_iids, split_meta = load_test1449_and_clean13()
    print(f"[Pre-flight] Verified Test1449 ({len(records)} pairs, 20 recs) & clean-13 ({len(clean13_iids)} pairs, 13 recs).", flush=True)

    # Verify all 24 checkpoints before any inference
    ckpt_meta: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-seed{seed}"
            st = json.loads((run_root / name / "status.json").read_text())
            ckpt = run_root / name / "raw_epoch_20.pth"
            assert ckpt.exists(), f"Missing {ckpt}"
            actual_sha = sha256_file(ckpt)
            assert actual_sha == st["raw_sha256"], f"SHA mismatch for {name}: {actual_sha} != {st['raw_sha256']}"
            ckpt_meta[name] = {
                "raw_sha256": actual_sha,
                "b0_sha256": st["b0_sha256"],
                "learned_beta": float(st["learned_beta"]),
            }
    print("[Pre-flight] All 24/24 8seed-b8 checkpoints SHA-256 verified.", flush=True)

    # Preload image bytes into RAM for fast deterministic evaluation
    img_cache = preload_image_bytes(records, ("sonar_path", "camera_path"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    per_run: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-seed{seed}"
            per_run[name] = {
                "arm": arm,
                "seed": seed,
                "learned_beta": ckpt_meta[name]["learned_beta"],
                "raw_sha256": ckpt_meta[name]["raw_sha256"],
                "test1449": {},
                "clean13": {},
            }

    # Build one reusable model instance on GPU and swap state_dicts per run
    model = lite.DACMOLDLiteModel(num_classes=3, beta_min=1.0, beta_max=12.0, beta_init=8.0).to(device)
    model.eval()

    # Outer loop over conditions: compute deterministic degraded batches ONCE per condition (12x faster, identical outputs)
    for cond in CONDITIONS:
        t_cond = time.time()
        ds = PairedPhase25Dataset(records, train=False, fixed_level=cond, return_d0_pair=False, img_cache=img_cache)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=False, collate_fn=collate_p25
        )
        cached_batches = list(loader)
        print(f"\n[Cond {cond:15s}] Prepared {len(cached_batches)} batches in {time.time() - t_cond:.1f}s.", flush=True)

        for arm in ARMS:
            for seed in SEEDS:
                name = f"{arm}-seed{seed}"
                sd = torch.load(str(run_root / name / "raw_epoch_20.pth"), map_location="cpu", weights_only=False)
                model.load_state_dict(sd.get("state_dict", sd), strict=True)
                model.eval()

                preds_full: List[Dict[str, Any]] = []
                gates_full: List[float] = []
                gates_clean: List[float] = []
                with torch.no_grad():
                    for batch in cached_batches:
                        son_imgs = batch["son_imgs"].to(device)
                        cam_imgs = batch["cam_imgs"].to(device)
                        cam_iqm = batch["iqm_vecs"].to(device)
                        cam_valid_hw = batch["cam_valid_hw"]
                        son_metas = batch["son_metas"]
                        cam_valid = batch["cam_valid"].to(device)
                        iids = [int(m["image_id"]) for m in son_metas]

                        out = model.forward_detailed(
                            son_imgs, cam_imgs, cam_iqm, cam_valid_hw, camera_valid=cam_valid
                        )
                        fused_cls, son_bbox, son_obj = out["fused_outs"]
                        gate_vals = out["gate"].detach().cpu().tolist()
                        for iid, gv in zip(iids, gate_vals):
                            gates_full.append(float(gv))
                            if iid in clean13_iids:
                                gates_clean.append(float(gv))

                        preds = model.sonar.bbox_head.predict_by_feat(
                            fused_cls, son_bbox, son_obj, batch_img_metas=son_metas, rescale=True
                        )
                        preds_full.extend(preds_to_coco(preds, iids))

                preds_clean = [p for p in preds_full if int(p["image_id"]) in clean13_iids]
                m_full = coco_eval(coco_full, preds_full)
                m_full["gate_mean"] = float(np.mean(gates_full))
                m_clean = coco_eval(coco_clean13, preds_clean)
                m_clean["gate_mean"] = float(np.mean(gates_clean))
                per_run[name]["test1449"][cond] = m_full
                per_run[name]["clean13"][cond] = m_clean

        del cached_batches
        b0_ap = np.mean([per_run[f"b0-sonar-seed{s}"]["test1449"][cond]["AP50"] * 100 for s in SEEDS])
        zs_ap = np.mean([per_run[f"c1-zs-seed{s}"]["test1449"][cond]["AP50"] * 100 for s in SEEDS])
        b0_c13 = np.mean([per_run[f"b0-sonar-seed{s}"]["clean13"][cond]["AP50"] * 100 for s in SEEDS])
        zs_c13 = np.mean([per_run[f"c1-zs-seed{s}"]["clean13"][cond]["AP50"] * 100 for s in SEEDS])
        print(
            f"[Cond {cond:15s} DONE in {time.time()-t_cond:4.1f}s] "
            f"T1449 B0={b0_ap:5.2f} C1-zs={zs_ap:5.2f} | C13 B0={b0_c13:5.2f} C1-zs={zs_c13:5.2f}",
            flush=True,
        )

    # Aggregate 8-seed summaries & paired t-tests
    agg: Dict[str, Any] = {}
    for scope in ("test1449", "clean13"):
        agg[scope] = {"per_arm": {}, "paired_d0_vs_dinf": {}, "paired_zs_vs_b0": {}}
        for arm in ARMS:
            agg[scope]["per_arm"][arm] = {}
            for cond in CONDITIONS:
                ap50 = [per_run[f"{arm}-seed{s}"][scope][cond]["AP50"] * 100.0 for s in SEEDS]
                mp = [per_run[f"{arm}-seed{s}"][scope][cond]["mAP"] * 100.0 for s in SEEDS]
                ap75 = [per_run[f"{arm}-seed{s}"][scope][cond]["AP75"] * 100.0 for s in SEEDS]
                gm = [per_run[f"{arm}-seed{s}"][scope][cond]["gate_mean"] for s in SEEDS]
                agg[scope]["per_arm"][arm][cond] = {
                    "AP50_mean": round(float(np.mean(ap50)), 4),
                    "AP50_sd": round(float(np.std(ap50, ddof=1)), 4),
                    "mAP_mean": round(float(np.mean(mp)), 4),
                    "mAP_sd": round(float(np.std(mp, ddof=1)), 4),
                    "AP75_mean": round(float(np.mean(ap75)), 4),
                    "gate_mean": round(float(np.mean(gm)), 6),
                }
            d0_ap = [per_run[f"{arm}-seed{s}"][scope]["d0"]["AP50"] * 100.0 for s in SEEDS]
            di_ap = [per_run[f"{arm}-seed{s}"][scope]["dinf"]["AP50"] * 100.0 for s in SEEDS]
            d0_m = [per_run[f"{arm}-seed{s}"][scope]["d0"]["mAP"] * 100.0 for s in SEEDS]
            di_m = [per_run[f"{arm}-seed{s}"][scope]["dinf"]["mAP"] * 100.0 for s in SEEDS]
            agg[scope]["paired_d0_vs_dinf"][arm] = {
                "AP50": paired_summary(d0_ap, di_ap),
                "mAP": paired_summary(d0_m, di_m),
            }
        for cond in ("d0", "d2", "dinf", "cast", "ood_d5_veil", "ood_marine_snow", "ood_mud_occlude"):
            zs_ap = [per_run[f"c1-zs-seed{s}"][scope][cond]["AP50"] * 100.0 for s in SEEDS]
            b0_ap = [per_run[f"b0-sonar-seed{s}"][scope][cond]["AP50"] * 100.0 for s in SEEDS]
            zs_m = [per_run[f"c1-zs-seed{s}"][scope][cond]["mAP"] * 100.0 for s in SEEDS]
            b0_m = [per_run[f"b0-sonar-seed{s}"][scope][cond]["mAP"] * 100.0 for s in SEEDS]
            agg[scope]["paired_zs_vs_b0"][cond] = {
                "AP50": paired_summary(zs_ap, b0_ap),
                "mAP": paired_summary(zs_m, b0_m),
            }

    summary = {
        "protocol": "one_shot_test1449_and_clean13_8seed_b8",
        "elapsed_seconds": round(time.time() - t0, 2),
        "conditions": list(CONDITIONS),
        "split_meta": split_meta,
        "checkpoints": ckpt_meta,
        "summary": agg,
        "per_run": per_run,
    }
    write_json(out_path, summary)
    print(f"\n[DONE] Saved one-shot summary to {out_path} in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
