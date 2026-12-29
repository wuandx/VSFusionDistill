"""How many cells does the detection loss call positive, versus the cells KD pushes to ~1.0?

YOLOX's `_get_targets_single` sets `obj_target[pos_inds] = 1` and leaves every other
prior at 0, so the detection loss wants exactly `num_pos_per_img` confident cells. The
stage-1 KD pairs the student's top `min(k_student, k_teacher)` confident cells with the
teacher's, and the teacher's objectness target is ~0.997 on all of them. This script
counts both sets on the same frames and reports the overlap, which is the size of the
region where the two objectives directly disagree.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
sys.path.insert(0, str(ROOT / "tools/baselines"))

import run_da_cmold_phase1 as P  # noqa: E402
import run_uxo_sonar_regime_shift as R0  # noqa: E402
from rank_kd_runtime import flatten_rank_inputs  # noqa: E402

OUT = ROOT / "runs/uxo-sonar-regime-kd"
MIN_OBJ = 0.10


def main() -> None:
    device = torch.device("cuda")
    cache = torch.load(str(OUT / "teacher-cache/tcam-ranked-train1445.pt"),
                       map_location="cpu", weights_only=True)
    train_recs = R0.load_split_records("train")
    ds = P.SingleModalityDataset(train_recs, modality="sonar", train=False, fixed_level="d0",
                                 use_deg_aug=False, use_flip=False)
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2,
                    pin_memory=True, collate_fn=P.collate_single)

    report: Dict[str, Any] = {}
    for name in ("b0-sonar-seed1", "c1-orig-seed1", "c1-zs-seed1"):
        ckpt = OUT / name / "raw_epoch_9050steps.pth"
        model = R0.StreamYOLOX(arch="s", num_classes=3).to(device)
        model.load_state_dict(torch.load(str(ckpt), map_location="cpu",
                                          weights_only=True)["state_dict"], strict=True)
        model.eval()
        head = model.bbox_head

        captured: List[Dict[str, Any]] = []
        inner = head._get_targets_single

        def spy(priors, cls_preds, decoded_bboxes, objectness, gt_instances, img_meta,
                gt_instances_ignore=None, _inner=inner):
            out = _inner(priors, cls_preds, decoded_bboxes, objectness, gt_instances,
                         img_meta, gt_instances_ignore)
            fg = out[0].reshape(-1)
            captured.append({"pos": fg.nonzero(as_tuple=True)[0].cpu().numpy(),
                             "obj_target": out[2].reshape(-1).cpu().numpy()})
            return out

        head._get_targets_single = spy

        rows: List[Dict[str, float]] = []
        for batch in dl:
            imgs = batch["imgs"].to(device)
            with torch.no_grad():
                outs = model.forward_head(imgs)
                samples = [SimpleNamespace(img_shape=tuple(m["img_shape"])) for m in batch["metas"]]
                obj_logits, cls_logits, valid, priors, _ = flatten_rank_inputs(head, outs, samples)
                prob = obj_logits.detach().sigmoid()
                keep = valid & (prob >= MIN_OBJ)

                captured.clear()
                gts = [P.make_gt_instance(xy, lb, device)
                       for xy, lb in zip(batch["xyxys"], batch["labels"])]
                model.bbox_head.loss_by_feat(outs[0], outs[1], outs[2], gts, batch["metas"])

            for i, meta in enumerate(batch["metas"]):
                idx = keep[i].nonzero(as_tuple=True)[0].cpu().numpy()
                obj = prob[i].detach().cpu().numpy()
                order = idx[np.argsort(-obj[idx], kind="mergesort")]
                k_t = int(cache[meta["sample_id"]][2])
                kd_cells = order[:min(len(order), k_t)]
                pos = captured[i]["pos"]
                pos_set = set(pos.tolist())
                overlap = np.array([c in pos_set for c in kd_cells])
                rows.append({
                    "n_pos": len(pos),
                    "n_kd": len(kd_cells),
                    "n_kd_also_pos": int(overlap.sum()),
                    "n_kd_not_pos": int((~overlap).sum()),
                    "n_pos_not_kd": len(pos_set - set(kd_cells.tolist())),
                    "obj_pos_mean": float(obj[pos].mean()) if len(pos) else float("nan"),
                    "obj_kdnotpos_mean": float(obj[kd_cells[~overlap]].mean())
                    if (~overlap).any() else float("nan"),
                })
        head._get_targets_single = inner

        n = len(rows)
        report[name] = {
            "frames": n,
            "mean_pos_cells": sum(r["n_pos"] for r in rows) / n,
            "mean_kd_cells": sum(r["n_kd"] for r in rows) / n,
            "mean_kd_also_pos": sum(r["n_kd_also_pos"] for r in rows) / n,
            "mean_kd_not_pos": sum(r["n_kd_not_pos"] for r in rows) / n,
            "mean_pos_not_kd": sum(r["n_pos_not_kd"] for r in rows) / n,
            "obj_on_pos": float(np.nanmean([r["obj_pos_mean"] for r in rows])),
            "obj_on_kd_not_pos": float(np.nanmean([r["obj_kdnotpos_mean"] for r in rows])),
        }
        print(f"{name}: {json.dumps(report[name])}", flush=True)
        del model
        torch.cuda.empty_cache()

    (OUT / "positive-vs-kd-cells.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n" + "=" * 100)
    print(f"{'arm':20s} {'检测正样本':>10s} {'KD格点':>8s} {'两者重合':>9s} "
          f"{'KD独占':>8s} {'正样本独占':>11s} {'正样本obj':>10s} {'KD独占obj':>10s}")
    for k, v in report.items():
        print(f"{k:20s} {v['mean_pos_cells']:10.2f} {v['mean_kd_cells']:8.2f} "
              f"{v['mean_kd_also_pos']:9.2f} {v['mean_kd_not_pos']:8.2f} "
              f"{v['mean_pos_not_kd']:11.2f} {v['obj_on_pos']:10.4f} "
              f"{v['obj_on_kd_not_pos']:10.4f}")


if __name__ == "__main__":
    main()
