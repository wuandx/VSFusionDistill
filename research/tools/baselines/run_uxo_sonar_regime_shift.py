"""UXO sonar-regime split, stage 0: B0 / B0-stepmatched / Tcam on Train1445 / Val1531.

Follows experiment/plans/uxo-sonar-regime-shift.md. Reads only the frozen 6:2:2
release and the sonar-regime split lists. The new split's test list and the
source release's test COCO are never opened.

Subcommands:
  preflight           Recording/sample disjointness, init provenance, real-batch smoke.
  train-b0            Pure sonar YOLOX-S, 50 epochs (9,050 steps), SonarMirror p=0.5.
  train-b0-stepmatched  Same recipe, 16,600 steps to match the 6:2:2 B0 step count.
  train-tcam          Clear-water camera YOLOX-M, 50 epochs, no augmentation.
  summarize           Read the three status.json files and evaluate the G0 gates.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from pycocotools.coco import COCO
from torch.utils.data import DataLoader

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
ORIG_REPO = Path("/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill")
SOURCE_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
SPLIT_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"
COCO_S_CKPT = ROOT / "runs/recording-repartition-5890/assets/yolox_s_coco.pth"
COCO_M_CKPT = ROOT / "runs/recording-repartition-5890/assets/yolox_m_coco_backbone_neck.pth"
OUT_ROOT = ROOT / "runs/uxo-sonar-regime-shift"

sys.path.insert(0, str(ORIG_REPO))
sys.path.insert(0, str(ROOT / "tools/baselines"))

from da_cmold_models import register_mmdet  # noqa: E402
import run_da_cmold_phase1 as P  # noqa: E402

CLASS_NAMES = ["100lbs_aircraft_bomb", "mortar_shell", "incindiary_grenade"]
SMOKE_BATCH = 8
# Source roles whose COCO files may be opened. The source test COCO is excluded
# on purpose: the new val only draws from source train and source val.
READABLE_SOURCE_ROLES = ("train", "val")


def load_coco_backbone_neck(backbone: nn.Module, neck: nn.Module, ckpt_path: Path) -> Dict[str, int]:
    """Load only backbone.* and neck.*, tensor-only deserialization."""
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = raw.get("state_dict", raw)
    bb_sd = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    nk_sd = {k[len("neck."):]: v for k, v in sd.items() if k.startswith("neck.")}
    bb_res = backbone.load_state_dict(bb_sd, strict=True)
    nk_res = neck.load_state_dict(nk_sd, strict=True)
    assert not bb_res.missing_keys and not bb_res.unexpected_keys
    assert not nk_res.missing_keys and not nk_res.unexpected_keys
    return {"backbone_tensors": len(bb_sd), "neck_tensors": len(nk_sd)}


# --------------------------------------------------------------------------- data


def read_split(role: str) -> List[str]:
    lines = (SPLIT_DIR / f"{role}.txt").read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip()]


def load_split_records(role: str) -> List[Dict[str, Any]]:
    """Build paired records for one role of the sonar-regime split.

    Sample ids are renumbered 1..N per role so predictions and the in-memory GT
    COCO share one id space.
    """
    assert role in ("train", "val"), f"forbidden split {role!r}; new test is never read"
    samples = read_split(role)

    src: Dict[Tuple[str, str], Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    for srole in READABLE_SOURCE_ROLES:
        for modality in ("sonar", "camera"):
            coco = P.read_json(SOURCE_DIR / f"{modality}_{srole}_coco.json")
            anns = {a["image_id"]: a for a in coco["annotations"]}
            for im in coco["images"]:
                src[(modality, im["sample"])] = (im, anns[im["id"]])

    records: List[Dict[str, Any]] = []
    for i, sample in enumerate(samples, start=1):
        sim, sa = src[("sonar", sample)]
        cim, ca = src[("camera", sample)]
        assert sa["category_id"] == ca["category_id"], f"label mismatch on {sample}"
        records.append({
            "image_id": i,
            "sample_id": sample,
            "recording": sim["recording"],
            "scene": sim.get("scene", ""),
            "category_id": int(sa["category_id"]),
            "label": int(sa["category_id"]) - 1,
            "sonar_path": str(SOURCE_DIR / sim["file_name"]),
            "camera_path": str(SOURCE_DIR / cim["file_name"]),
            "sonar_hw": (int(sim["height"]), int(sim["width"])),
            "camera_hw": (int(cim["height"]), int(cim["width"])),
            "sonar_bbox_xywh": [float(v) for v in sa["bbox"]],
            "camera_bbox_xywh": [float(v) for v in ca["bbox"]],
        })
    return records


def build_gt_coco(records: Sequence[Dict[str, Any]], modality: str) -> COCO:
    box_key, hw_key = f"{modality}_bbox_xywh", f"{modality}_hw"
    images, annotations = [], []
    for r in records:
        h, w = r[hw_key]
        images.append({
            "id": r["image_id"],
            "sample": r["sample_id"],
            "recording": r["recording"],
            "width": w,
            "height": h,
            "file_name": r[f"{modality}_path"],
        })
        x, y, bw, bh = r[box_key]
        annotations.append({
            "id": r["image_id"],
            "image_id": r["image_id"],
            "category_id": r["category_id"],
            "bbox": [x, y, bw, bh],
            "area": bw * bh,
            "iscrowd": 0,
        })
    coco = COCO()
    coco.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASS_NAMES)],
    }
    coco.createIndex()
    return coco


def gt_xyxy_map(records: Sequence[Dict[str, Any]], modality: str) -> Dict[int, Tuple[int, np.ndarray]]:
    out: Dict[int, Tuple[int, np.ndarray]] = {}
    for r in records:
        out[r["image_id"]] = (r["category_id"], P.xywh_to_xyxy(r[f"{modality}_bbox_xywh"]))
    return out


# --------------------------------------------------------------------------- model


class StreamYOLOX(nn.Module):
    """Single-stream YOLOX detector; arch='s' or 'm'."""

    def __init__(self, arch: str = "s", num_classes: int = 3):
        super().__init__()
        register_mmdet()
        from mmengine.config import ConfigDict
        from mmdet.registry import MODELS

        if arch == "s":
            deepen, widen, chans, n_csp = 0.33, 0.5, [128, 256, 512], 1
        elif arch == "m":
            deepen, widen, chans, n_csp = 0.67, 0.75, [192, 384, 768], 2
        else:
            raise ValueError(f"unknown arch {arch!r}")
        out_ch = chans[0]

        self.backbone = MODELS.build(dict(
            type="CSPDarknet", deepen_factor=deepen, widen_factor=widen, out_indices=(2, 3, 4)))
        self.neck = MODELS.build(dict(
            type="YOLOXPAFPN", in_channels=chans, out_channels=out_ch, num_csp_blocks=n_csp))
        self.bbox_head = MODELS.build(dict(
            type="YOLOXHead",
            num_classes=num_classes,
            in_channels=out_ch,
            feat_channels=out_ch,
            train_cfg=ConfigDict(assigner=ConfigDict(
                type="SimOTAAssigner", center_radius=2.5, candidate_topk=10)),
            test_cfg=ConfigDict(
                score_thr=0.01,
                nms=ConfigDict(type="nms", iou_threshold=0.65),
                nms_pre=1000,
                max_per_img=100,
                min_bbox_size=0),
        ))
        self.bbox_head.init_weights()
        self.num_classes = num_classes

    def init_coco(self, ckpt_path: Path) -> Dict[str, int]:
        return load_coco_backbone_neck(self.backbone, self.neck, ckpt_path)

    def extract_feat(self, x: torch.Tensor):
        return self.neck(self.backbone(x))

    def forward_head(self, x: torch.Tensor):
        return self.bbox_head(self.extract_feat(x))

    def loss(self, imgs, batch_gt_instances, batch_img_metas):
        outs = self.forward_head(imgs)
        return self.bbox_head.loss_by_feat(*outs, batch_gt_instances, batch_img_metas)

    @torch.no_grad()
    def predict(self, imgs, batch_img_metas, rescale: bool = True):
        outs = self.forward_head(imgs)
        return self.bbox_head.predict_by_feat(*outs, batch_img_metas=batch_img_metas, rescale=rescale)


# --------------------------------------------------------------------------- metrics


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def fixed_op_metrics(
    gt_by_id: Dict[int, Tuple[int, np.ndarray]],
    preds: Sequence[Dict[str, Any]],
    score_thr: float = 0.25,
    iou_thr: float = 0.50,
) -> Dict[str, Any]:
    """Fixed operating point: score>=0.25, same-modality IoU>=0.50.

    wrong_top1 follows the project's existing phase-1 definition (highest-score
    box at score>=0.25 with a wrong category, no IoU gate). wrong_top1_iou50
    adds the IoU gate, i.e. it found the target but named it wrong.
    """
    by_img: Dict[int, List[Dict[str, Any]]] = {}
    for p in preds:
        if p["score"] >= score_thr:
            by_img.setdefault(int(p["image_id"]), []).append(p)

    blank = {"frames": 0, "r50_hit": 0, "wrong_top1": 0, "wrong_top1_iou50": 0,
             "miss": 0, "unmatched_fp": 0}
    per_cls = {c: dict(blank) for c in (1, 2, 3)}
    total = dict(blank)

    for iid, (gc, gb) in gt_by_id.items():
        gb = gb[0]
        ps = sorted(by_img.get(iid, []), key=lambda p: -p["score"])
        for acc in (per_cls[gc], total):
            acc["frames"] += 1
        if not ps:
            for acc in (per_cls[gc], total):
                acc["miss"] += 1
            continue

        top = ps[0]
        tb = np.array([top["bbox"][0], top["bbox"][1],
                       top["bbox"][0] + top["bbox"][2], top["bbox"][1] + top["bbox"][3]])
        top_iou = box_iou(tb, gb)
        if top["category_id"] != gc:
            for acc in (per_cls[gc], total):
                acc["wrong_top1"] += 1
                if top_iou >= iou_thr:
                    acc["wrong_top1_iou50"] += 1

        matched = False
        for p in ps:
            b = np.array([p["bbox"][0], p["bbox"][1],
                          p["bbox"][0] + p["bbox"][2], p["bbox"][1] + p["bbox"][3]])
            if not matched and p["category_id"] == gc and box_iou(b, gb) >= iou_thr:
                matched = True
                continue
            for acc in (per_cls[gc], total):
                acc["unmatched_fp"] += 1
        if matched:
            for acc in (per_cls[gc], total):
                acc["r50_hit"] += 1

    def finalize(d: Dict[str, int]) -> Dict[str, Any]:
        n = max(d["frames"], 1)
        return {**d, "R50": d["r50_hit"] / n}

    return {
        "score_thr": score_thr,
        "iou_thr": iou_thr,
        "overall": finalize(total),
        "per_class": {CLASS_NAMES[c - 1]: finalize(per_cls[c]) for c in (1, 2, 3)},
    }


# --------------------------------------------------------------------------- training


def train_arm(
    modality: str,
    arch: str,
    out_dir: Path,
    total_steps: int,
    batch_size: int = 8,
    seed: int = 0,
    use_flip: bool = True,
    eval_every_epochs: int = 10,
    use_deg_aug: bool = False,
    val_workers: int = 4,
    val_pin_memory: bool = True,
) -> Path:
    P.set_seed(seed)
    deterministic = P.enable_determinism()
    device = torch.device("cuda")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs = load_split_records("train")
    val_recs = load_split_records("val")
    val_coco = build_gt_coco(val_recs, modality)
    gt_map = gt_xyxy_map(val_recs, modality)

    model = StreamYOLOX(arch=arch, num_classes=3).to(device)
    init_ckpt = COCO_M_CKPT if arch == "m" else COCO_S_CKPT
    init_info = model.init_coco(init_ckpt)

    base_lr, min_lr = 0.00125, 0.0000625
    opt = P.build_sgd_yolox(model, base_lr=base_lr, wd=5e-4)

    img_cache = P.preload_image_bytes(train_recs, [f"{modality}_path"])
    ds = P.SingleModalityDataset(
        train_recs, modality=modality, train=True, seed=seed,
        use_deg_aug=use_deg_aug, use_flip=use_flip, img_cache=img_cache,
    )
    steps_per_epoch = math.ceil(len(ds) / batch_size)

    start_epoch, global_step = 0, 0
    val_history: Dict[str, Any] = {}
    ckpt_last = out_dir / "last_full.pth"
    if ckpt_last.exists():
        st = torch.load(str(ckpt_last), map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"], strict=True)
        opt.load_state_dict(st["optimizer"])
        start_epoch = int(st["epoch"])
        global_step = int(st["global_step"])
        val_history = st.get("val_history", {})
        print(f"[{modality}/{arch}] resumed at epoch {start_epoch}, step {global_step}/{total_steps}", flush=True)

    t0 = time.time()
    ep = start_epoch
    final_preds: Optional[List[Dict[str, Any]]] = None
    while global_step < total_steps:
        ds.epoch = ep
        gen = torch.Generator()
        gen.manual_seed(seed * 1000 + ep)
        dl = DataLoader(
            ds, batch_size=batch_size, shuffle=True, num_workers=4,
            pin_memory=True, collate_fn=P.collate_single, generator=gen,
        )
        model.train()
        ep_loss, n_b, lr = 0.0, 0, base_lr
        ep_t0 = time.time()
        for batch in dl:
            if global_step >= total_steps:
                break
            lr = P.cosine_lr(global_step, total_steps, base_lr, min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            imgs = batch["imgs"].to(device, non_blocking=True)
            gts = [P.make_gt_instance(xy, lb, device)
                   for xy, lb in zip(batch["xyxys"], batch["labels"])]
            losses = model.loss(imgs, gts, batch["metas"])
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {ep + 1} step {global_step}: {losses}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=35.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
            global_step += 1

        ep += 1
        msg = (f"[{modality}/{arch}] ep {ep:03d} | step {global_step}/{total_steps} | "
               f"loss={ep_loss / max(n_b, 1):.4f} | lr={lr:.6f} | {time.time() - ep_t0:.1f}s")
        last = global_step >= total_steps
        if last or ep % eval_every_epochs == 0:
            m, preds = P.evaluate_single_stream(
                model, val_recs, val_coco, modality=modality, level="d0", device=device,
                workers=val_workers, pin_memory=val_pin_memory)
            val_history[str(global_step)] = {"d0": m}
            msg += (f" | Val1531 d0 mAP={m['mAP'] * 100:.2f}% AP50={m['AP50'] * 100:.2f}% "
                    f"AP75={m['AP75'] * 100:.2f}%")
            torch.save(
                {"epoch": ep, "global_step": global_step, "model": model.state_dict(),
                 "optimizer": opt.state_dict(), "val_history": val_history},
                str(ckpt_last),
            )
            if last:
                final_preds = preds
        print(msg, flush=True)

    raw_path = out_dir / f"raw_epoch_{total_steps}steps.pth"
    torch.save({"state_dict": model.state_dict(), "updates": global_step}, str(raw_path))

    if final_preds is None:
        _, final_preds = P.evaluate_single_stream(
            model, val_recs, val_coco, modality=modality, level="d0", device=device,
            workers=val_workers, pin_memory=val_pin_memory)
    P.write_json(out_dir / "val1531_d0_predictions.json", final_preds)

    per_class_ap = {
        CLASS_NAMES[c - 1]: P.coco_eval(val_coco, final_preds, cat_ids=[c])
        for c in (1, 2, 3)
    }
    final_metrics = P.coco_eval(val_coco, final_preds)

    status: Dict[str, Any] = {
        "modality": modality,
        "arch": arch,
        "total_steps": total_steps,
        "updates": global_step,
        "steps_per_epoch": steps_per_epoch,
        "epochs_completed": ep,
        "batch_size": batch_size,
        "seed": seed,
        "use_flip": use_flip,
        "use_deg_aug": use_deg_aug,
        "deterministic": deterministic,
        "train_pairs": len(train_recs),
        "val_pairs": len(val_recs),
        "split_dir": str(SPLIT_DIR),
        "init_ckpt": str(init_ckpt),
        "init_sha256": P.file_sha256(init_ckpt),
        "init_info": init_info,
        "raw_ckpt": str(raw_path),
        "raw_sha256": P.file_sha256(raw_path),
        "elapsed_seconds": time.time() - t0,
        "gpu": torch.cuda.get_device_name(0),
        "val_history": val_history,
        "final_pooled": final_metrics,
        "final_per_class": per_class_ap,
        "final_fixed_op": fixed_op_metrics(gt_map, final_preds),
        "new_test_read": False,
        "source_test_read": False,
    }
    P.write_json(out_dir / "status.json", status)
    print(json.dumps({k: status[k] for k in ("final_pooled", "final_fixed_op")}, indent=2), flush=True)
    return raw_path


# --------------------------------------------------------------------------- commands


def cmd_preflight(args) -> None:
    import csv

    report: Dict[str, Any] = {}
    train_s, val_s = set(read_split("train")), set(read_split("val"))
    report["sample_disjoint"] = {
        "train_val_overlap": len(train_s & val_s),
        "counts": {"train": len(train_s), "val": len(val_s)},
    }

    train_recs = load_split_records("train")
    val_recs = load_split_records("val")
    tr_r = {r["recording"] for r in train_recs}
    va_r = {r["recording"] for r in val_recs}

    # The new split's test sample list is deliberately not opened; the recording
    # level check uses the published role column instead.
    role_recs: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    with (SPLIT_DIR / "recordings.csv").open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if int(row["selected_pairs"]) > 0:
                role_recs[row["role"]].add(row["recording"])

    report["recording_disjoint"] = {
        "train_recordings": len(tr_r),
        "val_recordings": len(va_r),
        "test_recordings": len(role_recs["test"]),
        "train_val_overlap": sorted(tr_r & va_r),
        "train_test_overlap": sorted(tr_r & role_recs["test"]),
        "val_test_overlap": sorted(va_r & role_recs["test"]),
        "recordings_csv_matches_lists": (tr_r == role_recs["train"] and va_r == role_recs["val"]),
    }

    report["source_files_opened"] = [
        str(SOURCE_DIR / f"{m}_{r}_coco.json") for r in READABLE_SOURCE_ROLES for m in ("sonar", "camera")
    ]
    report["source_test_opened"] = False
    report["new_test_list_opened"] = False

    device = torch.device("cuda")
    smoke: Dict[str, Any] = {}
    for arch, ckpt, modality in (("s", COCO_S_CKPT, "sonar"), ("m", COCO_M_CKPT, "camera")):
        model = StreamYOLOX(arch=arch, num_classes=3).to(device)
        init_info = model.init_coco(ckpt)
        ds = P.SingleModalityDataset(train_recs[:SMOKE_BATCH], modality=modality, train=True,
                                     seed=0, use_deg_aug=False, use_flip=True)
        dl = DataLoader(ds, batch_size=SMOKE_BATCH, shuffle=False, num_workers=0, collate_fn=P.collate_single)
        batch = next(iter(dl))
        imgs = batch["imgs"].to(device)
        gts = [P.make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]
        losses = model.loss(imgs, gts, batch["metas"])
        loss = sum(losses.values())
        loss.backward()
        n_grad = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None
                     and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0)
        n_train = sum(1 for p in model.parameters() if p.requires_grad)
        smoke[arch] = {
            "init_ckpt": str(ckpt),
            "init_sha256": P.file_sha256(ckpt),
            "init_info": init_info,
            "loss": float(loss.item()),
            "loss_finite": bool(torch.isfinite(loss)),
            "params_with_nonzero_grad": n_grad,
            "trainable_params": n_train,
            "trainable_param_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        }
        del model, imgs, gts, losses, loss
        torch.cuda.empty_cache()
    report["smoke"] = smoke

    ok = (
        report["sample_disjoint"]["train_val_overlap"] == 0
        and report["recording_disjoint"]["recordings_csv_matches_lists"]
        and not report["recording_disjoint"]["train_val_overlap"]
        and not report["recording_disjoint"]["train_test_overlap"]
        and not report["recording_disjoint"]["val_test_overlap"]
        and all(v["loss_finite"] and v["params_with_nonzero_grad"] > 0 for v in smoke.values())
    )
    report["passed"] = bool(ok)
    P.write_json(OUT_ROOT / "preflight.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if not ok:
        raise SystemExit("preflight failed")



def cmd_summarize(args) -> None:
    arms = {"b0-sonar": "B0", "b0-stepmatched": "B0-stepmatched", "tcam": "Tcam"}
    out: Dict[str, Any] = {}
    for d, name in arms.items():
        p = OUT_ROOT / d / "status.json"
        if not p.exists():
            out[name] = {"status": "missing"}
            continue
        s = P.read_json(p)
        out[name] = {
            "updates": s["updates"],
            "AP50": s["final_pooled"]["AP50"],
            "AP75": s["final_pooled"]["AP75"],
            "mAP": s["final_pooled"]["mAP"],
            "per_class_AP50": {k: v["AP50"] for k, v in s["final_per_class"].items()},
            "fixed_op_overall": s["final_fixed_op"]["overall"],
        }
    gates: Dict[str, Any] = {}
    if "AP50" in out.get("B0", {}) and "AP50" in out.get("Tcam", {}):
        gates["G0-a"] = {"b0_AP50": out["B0"]["AP50"], "threshold": 0.92,
                         "pass": out["B0"]["AP50"] <= 0.92}
        gates["G0-b"] = {"b0_wrong_top1_frames": out["B0"]["fixed_op_overall"]["wrong_top1"],
                         "threshold": 15,
                         "pass": out["B0"]["fixed_op_overall"]["wrong_top1"] >= 15}
        gates["G0-c"] = {"tcam_AP50": out["Tcam"]["AP50"], "threshold": 0.95,
                         "b0_AP50": out["B0"]["AP50"],
                         "pass": out["Tcam"]["AP50"] >= 0.95 and out["Tcam"]["AP50"] > out["B0"]["AP50"]}
        gates["all_pass"] = all(g["pass"] for g in gates.values() if isinstance(g, dict))
    if "AP50" in out.get("B0", {}) and "AP50" in out.get("B0-stepmatched", {}):
        d = abs(out["B0"]["AP50"] - out["B0-stepmatched"]["AP50"])
        gates["stepmatch_gap"] = {"abs_AP50_gap": d, "under_1_point": d < 0.01}
    P.write_json(OUT_ROOT / "stage0-summary.json", {"arms": out, "gates": gates})
    print(json.dumps({"arms": out, "gates": gates}, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    register_mmdet()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("preflight")

    for name in ("train-b0", "train-b0-stepmatched", "train-tcam"):
        p = sub.add_parser(name)
        p.add_argument("--batch-size", type=int, default=8)
        p.add_argument("--seed", type=int, default=0)

    sub.add_parser("summarize")

    args = ap.parse_args()
    if args.cmd == "preflight":
        cmd_preflight(args)
    elif args.cmd == "train-b0":
        train_arm("sonar", "s", OUT_ROOT / "b0-sonar", total_steps=9050,
                  batch_size=args.batch_size, seed=args.seed, use_flip=True)
    elif args.cmd == "train-b0-stepmatched":
        train_arm("sonar", "s", OUT_ROOT / "b0-stepmatched", total_steps=16600,
                  batch_size=args.batch_size, seed=args.seed, use_flip=True)
    elif args.cmd == "train-tcam":
        train_arm("camera", "m", OUT_ROOT / "tcam", total_steps=9050,
                  batch_size=args.batch_size, seed=args.seed, use_flip=False)
    elif args.cmd == "summarize":
        cmd_summarize(args)


if __name__ == "__main__":
    main()
