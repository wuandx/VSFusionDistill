"""Wave 1 W1-4 (Abl-PostNMS): zero-training evaluation of post-NMS fusion
using the exact same trained DQE-v2 gate and Bcam-deg-regime probabilities
from 8seed-b8/b0-sonar-seed{0,1,2} on Val1531 10 levels.
Never touches Test1449.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))

import da_cmold_phase27 as lite
import run_uxo_sonar_regime_shift as regime
from da_cmold_phase2 import OOD_LEVELS
from da_cmold_phase25 import PairedPhase25Dataset, collate_p25
from run_da_cmold_phase1 import LEVELS, apply_rule_rescoring, coco_eval, preds_to_coco, write_json


def eval_postnms_seed(
    seed: int,
    val_recs: List[Dict[str, Any]],
    son_coco: COCO,
    run_root: Path,
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    ckpt = run_root / "8seed-b8" / f"b0-sonar-seed{seed}" / "raw_epoch_20.pth"
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    model = lite.DACMOLDLiteModel(num_classes=3, beta_min=1.0, beta_max=12.0, beta_init=8.0).to(device)
    sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    model.load_state_dict(sd.get("state_dict", sd), strict=True)
    model.eval()

    all_levels = (*LEVELS, *OOD_LEVELS)
    level_metrics: Dict[str, Any] = {}
    t0 = time.time()

    for lv in all_levels:
        ds = PairedPhase25Dataset(val_recs, train=False, fixed_level=lv, return_d0_pair=False)
        dl = torch.utils.data.DataLoader(
            ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=False, collate_fn=collate_p25
        )
        raw_preds: List[Any] = []
        raw_metas: List[Dict[str, Any]] = []
        gate_vals: List[float] = []
        weights_by_iid: Dict[int, float] = {}
        cam_top1_by_iid: Dict[int, Dict[str, Any]] = {}

        with torch.no_grad():
            for batch in dl:
                son_imgs = batch["son_imgs"].to(device)
                cam_imgs = batch["cam_imgs"].to(device)
                cam_iqm = batch["iqm_vecs"].to(device)
                cam_valid = batch["cam_valid"].to(device)
                son_metas = batch["son_metas"]

                out = model.forward_detailed(
                    son_imgs, cam_imgs, cam_iqm, batch["cam_valid_hw"], camera_valid=cam_valid
                )
                preds = model.sonar.bbox_head.predict_by_feat(
                    *out["raw_head_outs"], batch_img_metas=son_metas, rescale=True
                )
                raw_preds.extend(preds)
                raw_metas.extend(son_metas)

                gate = out["gate"]
                cam_evid = out["cam_evid"]
                cam_max_obj = out["cam_conf"][:, 0]
                evid_sum = cam_evid.sum(dim=-1, keepdim=True)
                has_fg = ((cam_max_obj > 0.05) & (evid_sum.squeeze(-1) > 1e-6)).to(gate.dtype)
                p_cam = (cam_evid / evid_sum.clamp_min(1e-6)).cpu().tolist()
                eff_w = (gate * has_fg).cpu().tolist()

                for m, g_v, w_v, pc in zip(son_metas, gate.cpu().tolist(), eff_w, p_cam):
                    iid = int(m["image_id"])
                    gate_vals.append(float(g_v))
                    weights_by_iid[iid] = float(w_v)
                    best_c = int(max(range(len(pc)), key=lambda idx: pc[idx]))
                    cam_top1_by_iid[iid] = {"category_id": best_c + 1, "score": float(pc[best_c])}

        raw_image_ids = [int(m["image_id"]) for m in raw_metas]
        base_coco_preds = preds_to_coco(raw_preds, raw_image_ids)
        post_preds = apply_rule_rescoring(
            base_coco_preds,
            cam_top1_by_iid,
            weights_by_iid,
            alpha=0.25,
        )
        m = coco_eval(son_coco, post_preds)
        m["gate_mean"] = float(sum(gate_vals) / max(len(gate_vals), 1))
        m["gate_std"] = float(torch.tensor(gate_vals).std(unbiased=False).item()) if gate_vals else 0.0
        level_metrics[lv] = m
        print(f"  [W1-4 PostNMS s{seed} {lv:15s}] mAP={m['mAP']*100:.2f}% AP50={m['AP50']*100:.2f}% g={m['gate_mean']:.4f}", flush=True)

    res = {
        "arm": "w1-4-postnms",
        "seed": seed,
        "source_ckpt": str(ckpt),
        "learned_beta": float(model.cls_gate.current_beta().item()),
        "elapsed_seconds": time.time() - t0,
        "levels": level_metrics,
        "test_content_read": False,
    }
    seed_dir = out_dir / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    write_json(seed_dir / "status.json", res)
    return res


def main() -> None:
    inputs = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    val_recs = regime.load_split_records("val")
    if len(val_recs) != 1531:
        raise ValueError(f"Expected 1531 val recs, got {len(val_recs)}")
    son_coco = regime.build_gt_coco(val_recs, "sonar")

    run_root = ROOT / "runs/uxo-sonar-regime-fusion-lite"
    out_dir = run_root / "wave1/w1-4-postnms"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    all_res = {}
    for s in (0, 1, 2):
        all_res[str(s)] = eval_postnms_seed(s, val_recs, son_coco, run_root, out_dir, device)

    summary = {"arm": "w1-4-postnms", "seeds": [0, 1, 2], "per_seed": all_res, "test_content_read": False}
    for lv in ("d0", "d2", "dinf", "cast", "ood_d5_veil", "ood_marine_snow", "ood_mud_occlude"):
        ap50s = [all_res[str(s)]["levels"][lv]["AP50"] * 100 for s in (0, 1, 2)]
        maps = [all_res[str(s)]["levels"][lv]["mAP"] * 100 for s in (0, 1, 2)]
        gs = [all_res[str(s)]["levels"][lv]["gate_mean"] for s in (0, 1, 2)]
        summary.setdefault("mean", {})[lv] = {
            "AP50": sum(ap50s) / 3.0,
            "mAP": sum(maps) / 3.0,
            "gate_mean": sum(gs) / 3.0,
        }
    write_json(out_dir / "summary.json", summary)
    print("W1-4 PostNMS DONE:", summary["mean"]["d0"], flush=True)


if __name__ == "__main__":
    main()
