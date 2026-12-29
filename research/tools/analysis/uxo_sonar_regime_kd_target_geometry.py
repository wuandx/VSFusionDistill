"""Where do the confident cells of the teacher and of each trained student actually sit?

The stage-1 pre-registration pairs student and teacher candidates by objectness rank,
not by location. That pairing is only meaningful if the ranked candidates on each side
are themselves located on the object. This script measures that directly:

  * teacher `Tcam` on camera TRAIN images (d0, unflipped) -- the exact inputs the KD
    cache was built from;
  * trained students on Val1531 sonar (d0) -- the endpoint the stage-1 comparison uses.

For each frame it reports how many cells pass `sigmoid(obj) >= 0.10`, how many of their
centres fall inside the ground-truth box, and how many distinct spatial clusters the
surviving cells form. Only the KD-eligible cells are counted, i.e. the same mask the
KD losses use.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
sys.path.insert(0, str(ROOT / "tools/baselines"))

import run_da_cmold_phase1 as P  # noqa: E402
import run_uxo_sonar_regime_shift as R0  # noqa: E402
from rank_kd_runtime import flatten_rank_inputs  # noqa: E402

OUT = ROOT / "runs/uxo-sonar-regime-kd"
MIN_OBJ = 0.10
GRID = 40.0


def confident_cells(model, imgs, metas, device):
    """Return per-frame dicts of KD-eligible cells with geometry."""
    outs = model.forward_head(imgs)
    samples = [SimpleNamespace(img_shape=tuple(m["img_shape"])) for m in metas]
    obj_logits, cls_logits, valid, priors, _ = flatten_rank_inputs(model.bbox_head, outs, samples)
    centers = priors[:, :2] + 0.5 * priors[:, 2:]
    prob = obj_logits.detach().sigmoid()
    keep = valid & (prob >= MIN_OBJ)
    out = []
    for i in range(imgs.shape[0]):
        idx = keep[i].nonzero(as_tuple=True)[0]
        out.append({
            "xy": centers[idx].cpu().numpy(),
            "stride": priors[idx, 2].cpu().numpy(),
            "obj": prob[i, idx].cpu().numpy(),
            "cls": cls_logits[i, idx].argmax(-1).cpu().numpy(),
        })
    return out


def summarize_frame(cells: Dict[str, np.ndarray], gt_xyxy: np.ndarray) -> Dict[str, float]:
    xy = cells["xy"]
    n = len(xy)
    if n == 0:
        return {"n_conf": 0, "n_in": 0, "n_out": 0, "n_clusters": 0,
                "obj_max": float("nan"), "obj_min": float("nan")}
    inside = np.zeros(n, dtype=bool)
    for box in gt_xyxy:
        inside |= ((xy[:, 0] >= box[0]) & (xy[:, 0] <= box[2])
                   & (xy[:, 1] >= box[1]) & (xy[:, 1] <= box[3]))
    keys = set(map(tuple, np.floor(xy / GRID).astype(int)))
    return {
        "n_conf": int(n),
        "n_in": int(inside.sum()),
        "n_out": int((~inside).sum()),
        "n_clusters": len(keys),
        "obj_max": float(cells["obj"].max()),
        "obj_min": float(cells["obj"].min()),
    }


def run(model, ds, device, batch_size=8, limit=None):
    from torch.utils.data import DataLoader
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2,
                    pin_memory=True, collate_fn=P.collate_single)
    rows: List[Dict[str, float]] = []
    seen = 0
    for batch in dl:
        cells = confident_cells(model, batch["imgs"].to(device), batch["metas"], device)
        for c, gt in zip(cells, batch["xyxys"]):
            rows.append(summarize_frame(c, np.asarray(gt)))
        seen += len(cells)
        if limit and seen >= limit:
            break
    return rows


def aggregate(rows: List[Dict[str, float]]) -> Dict[str, float]:
    n = len(rows)
    tot = sum(r["n_conf"] for r in rows)
    return {
        "frames": n,
        "mean_conf": tot / n,
        "zero_conf_frac": sum(1 for r in rows if r["n_conf"] == 0) / n,
        "mean_in": sum(r["n_in"] for r in rows) / n,
        "mean_out": sum(r["n_out"] for r in rows) / n,
        "out_frac": sum(r["n_out"] for r in rows) / max(tot, 1),
        "mean_clusters": sum(r["n_clusters"] for r in rows) / n,
        "obj_max_mean": float(np.nanmean([r["obj_max"] for r in rows])),
        "obj_min_mean": float(np.nanmean([r["obj_min"] for r in rows])),
    }


def paired_rows(model, ds, device, cache, batch_size=8):
    """Cells that the rank pairing would actually supervise, and whether they are on target.

    The KD losses rank each side's candidates by objectness and compare the first
    min(k_student, k_teacher) pairs, so the supervised student cells are exactly the
    student's top-k confident cells. This reproduces that selection without building a
    loss, and reports how many of those cells sit outside the sonar ground-truth box --
    each of them receives the teacher's objectness target and its class distribution.
    """
    from torch.utils.data import DataLoader
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2,
                    pin_memory=True, collate_fn=P.collate_single)
    rows: List[Dict[str, float]] = []
    for batch in dl:
        cells = confident_cells(model, batch["imgs"].to(device), batch["metas"], device)
        for c, gt, meta in zip(cells, batch["xyxys"], batch["metas"]):
            xy, obj = c["xy"], c["obj"]
            order = np.argsort(-obj, kind="mergesort")
            k_t = int(cache[meta["sample_id"]][2])
            k = min(len(order), k_t)
            gt = np.asarray(gt)
            inside = np.zeros(len(xy), dtype=bool)
            for box in gt:
                inside |= ((xy[:, 0] >= box[0]) & (xy[:, 0] <= box[2])
                           & (xy[:, 1] >= box[1]) & (xy[:, 1] <= box[3]))
            sel = order[:k]
            off = sel[~inside[sel]]
            rows.append({
                "k_pairs": k,
                "k_off": len(off),
                "off_obj_mean": float(obj[off].mean()) if len(off) else float("nan"),
                "off_obj_max": float(obj[off].max()) if len(off) else float("nan"),
                "k_s": len(order),
            })
    return rows


def aggregate_paired(rows: List[Dict[str, float]]) -> Dict[str, float]:
    n = len(rows)
    tot = sum(r["k_pairs"] for r in rows)
    off = sum(r["k_off"] for r in rows)
    return {
        "frames": n,
        "mean_pairs": tot / n,
        "mean_off_pairs": off / n,
        "off_pair_frac": off / max(tot, 1),
        "frames_with_off_pair": sum(1 for r in rows if r["k_off"] > 0) / n,
        "off_obj_mean": float(np.nanmean([r["off_obj_mean"] for r in rows])),
        "mean_student_cands": sum(r["k_s"] for r in rows) / n,
    }


def main() -> None:
    device = torch.device("cuda")
    report: Dict[str, Any] = {}
    cache = torch.load(str(OUT / "teacher-cache/tcam-ranked-train1445.pt"),
                       map_location="cpu", weights_only=True)

    # --- teacher on the camera images the KD cache was built from
    train_recs = R0.load_split_records("train")
    step = max(1, len(train_recs) // 256)
    sub = train_recs[::step][:256]
    cam_ds = P.SingleModalityDataset(sub, modality="camera", train=False, fixed_level="d0",
                                     use_deg_aug=False, use_flip=False)
    model = R0.StreamYOLOX(arch="m").to(device)
    raw = torch.load(str(ROOT / "runs/uxo-sonar-regime-shift/tcam/raw_epoch_9050steps.pth"),
                     map_location="cpu", weights_only=True)
    model.load_state_dict(raw["state_dict"], strict=True)
    model.eval()
    report["teacher_tcam_camera_train"] = aggregate(run(model, cam_ds, device))
    print("teacher:", json.dumps(report["teacher_tcam_camera_train"]), flush=True)
    del model
    torch.cuda.empty_cache()

    # --- trained students on Val1531 sonar
    val_recs = R0.load_split_records("val")
    son_ds = P.SingleModalityDataset(val_recs, modality="sonar", train=False, fixed_level="d0",
                                     use_deg_aug=False, use_flip=False)
    arms = {
        "b0-sonar-seed1": OUT / "b0-sonar-seed1/raw_epoch_9050steps.pth",
        "c1-orig-seed1": OUT / "c1-orig-seed1/raw_epoch_9050steps.pth",
        "c1-zs-seed1": OUT / "c1-zs-seed1/raw_epoch_9050steps.pth",
    }
    for name, ckpt in arms.items():
        if not ckpt.exists():
            print(f"skip {name}: missing {ckpt}", flush=True)
            continue
        m = R0.StreamYOLOX(arch="s", num_classes=3).to(device)
        m.load_state_dict(torch.load(str(ckpt), map_location="cpu", weights_only=True)["state_dict"],
                          strict=True)
        m.eval()
        report[name] = aggregate(run(m, son_ds, device))
        print(f"{name}:", json.dumps(report[name]), flush=True)
        if name.startswith("c1-"):
            son_train_ds = P.SingleModalityDataset(train_recs, modality="sonar", train=False,
                                                   fixed_level="d0", use_deg_aug=False,
                                                   use_flip=False)
            report[name + "__paired_on_train"] = aggregate_paired(
                paired_rows(m, son_train_ds, device, cache))
            print(f"{name} paired:", json.dumps(report[name + "__paired_on_train"]), flush=True)
        del m
        torch.cuda.empty_cache()

    (OUT / "target-geometry.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n" + "=" * 92)
    print(f"{'arm':26s} {'frames':>6s} {'conf/帧':>8s} {'GT内':>7s} {'GT外':>7s} "
          f"{'外占比':>7s} {'簇/帧':>7s} {'obj最大':>8s} {'obj最小':>8s}")
    for k, v in report.items():
        if "__paired" in k:
            continue
        print(f"{k:26s} {v['frames']:6d} {v['mean_conf']:8.2f} {v['mean_in']:7.2f} "
              f"{v['mean_out']:7.2f} {v['out_frac']*100:6.1f}% {v['mean_clusters']:7.2f} "
              f"{v['obj_max_mean']:8.4f} {v['obj_min_mean']:8.4f}")

    print("\n训练侧实际被 KD 监督的格点（Train1445 声呐，d0 未翻转）")
    print(f"{'arm':26s} {'配对/帧':>8s} {'背景配对/帧':>12s} {'背景占比':>9s} "
          f"{'有背景配对的帧':>14s} {'背景格点 obj 均值':>18s}")
    for k, v in report.items():
        if "__paired" not in k:
            continue
        print(f"{k.replace('__paired_on_train', ''):26s} {v['mean_pairs']:8.2f} "
              f"{v['mean_off_pairs']:12.2f} {v['off_pair_frac']*100:8.1f}% "
              f"{v['frames_with_off_pair']*100:13.1f}% {v['off_obj_mean']:18.4f}")


if __name__ == "__main__":
    main()
