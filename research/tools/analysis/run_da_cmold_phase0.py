"""Phase 0 (P0-1 & P0-3) zero-training audit and 7-level degradation rule baseline on 6:2:2.

Zero training / zero parameter updates:
1. P0-1: Audit the frozen 6:2:2 YOLOX-M camera teacher on full Train2655 (mAP, AP50, AP75,
   detection losses, class probability / entropy distribution at tau=1 and tau=2) and check
   Val885 d0 parity against the archived epoch-50 predictions.
2. P0-3: Recover exact un-rescored Val885 sonar A/B/C predictions (verified to <1e-12 against
   archived summary & permuted outputs), sweep deterministic physical camera degradation
   (d0..d4, dinf, cast) using VSFusionDistill's camera_degradation.py, and benchmark non-DL
   rule-scheduled fusion (Rule-Fixed, Rule-Hard, Rule-IQM, Rule-DCP) vs B0 and Bcam.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
from random import Random
import sys
import time

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
ORIG_REPO = Path("/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill")
LOCAL_REPO = Path("/home/ty/mycode/VSFusionDistill")
DATA_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
CAM_RUN = ROOT / "runs/camera-teacher-train2655-val885/train"
FUSION_DIR = ROOT / "runs/sonar-teacher-cmold-2655/combinations/paired-score-fusion"
OUT_DIR = ROOT / "runs/da-cmold-phase0"

FIELDS = (
    "mAP", "AP50", "AP75", "APsmall", "APmedium", "APlarge",
    "AR1", "AR10", "AR100", "ARsmall", "ARmedium", "ARlarge",
)
LEVELS = ("d0", "d1", "d2", "d3", "d4", "dinf", "cast")


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def coco_eval(gt_coco: COCO, preds: list[dict], cat_ids=None) -> dict[str, float]:
    with redirect_stdout(StringIO()):
        if preds:
            dt = gt_coco.loadRes(deepcopy(preds))
        else:
            dt = COCO()
            dt.dataset = {
                "images": gt_coco.dataset["images"],
                "categories": gt_coco.dataset["categories"],
                "annotations": [],
            }
            dt.createIndex()
        ev = COCOeval(gt_coco, dt, "bbox")
        if cat_ids is not None:
            ev.params.catIds = cat_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return dict(zip(FIELDS, [float(x) for x in ev.stats.tolist()], strict=True))


def compute_iqm(img_bgr: np.ndarray) -> dict[str, float]:
    """Compute classical non-DL underwater image quality / turbidity metrics."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    avg_grad = float(np.mean(np.hypot(gx, gy)))
    rms_contrast = float(gray.std())
    # Dark-channel prior mean transmission estimate (He et al. 2011)
    img_f = img_bgr.astype(np.float64) / 255.0
    min_ch = np.min(img_f, axis=2)
    kernel = np.ones((15, 15), np.uint8)
    dark = cv2.erode(min_ch, kernel)
    # Atmospheric light: top 0.1% brightest pixels in dark channel
    flat_dark = dark.ravel()
    n_top = max(1, int(0.001 * flat_dark.size))
    top_idx = np.argpartition(flat_dark, -n_top)[-n_top:]
    flat_img = img_f.reshape(-1, 3)
    A = np.maximum(flat_img[top_idx].mean(axis=0), 1e-3)
    norm_dark = cv2.erode(np.min(img_f / A[None, None, :], axis=2), kernel)
    dcp_trans = float(np.clip(1.0 - 0.95 * np.mean(norm_dark), 0.0, 1.0))
    return {
        "lap_var": lap_var,
        "avg_grad": avg_grad,
        "rms_contrast": rms_contrast,
        "dcp_trans": dcp_trans,
    }


def load_camera_teacher():
    # Import from original repo read-only (no writes to ORIG_REPO) + local tools
    sys.path.insert(0, str(LOCAL_REPO))
    sys.path.insert(0, str(ROOT / "tools/baselines"))

    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.utils import import_modules_from_strings
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules
    from aodet.cuda_compat import install_nms_cpu_fallback

    register_all_modules()
    install_nms_cpu_fallback()

    status = read_json(CAM_RUN / "status.json")
    raw_path = CAM_RUN / "raw_epoch_50.pth"
    raw_sha = digest(raw_path)
    assert raw_sha == status["raw_sha256"], f"raw sha mismatch: {raw_sha} vs {status['raw_sha256']}"

    cfg = Config.fromfile(str(CAM_RUN / "resolved_config.py"), import_custom_modules=False)
    import_modules_from_strings(**cfg.custom_imports)
    init_default_scope(cfg.default_scope)

    ckpt = torch.load(raw_path, map_location="cpu", weights_only=True)
    assert ckpt["workflow_weight_identity"]["kind"] == "raw"
    assert ckpt["workflow_weight_identity"]["epoch"] == 50

    model = MODELS.build(cfg.model)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model = model.cuda().requires_grad_(False).eval()
    return model, cfg, status, raw_sha


def prepare_canvas_batch(imgs_bgr: list[np.ndarray], img_metas: list[dict], device="cuda"):
    """Exact replica of AOPairedResize(keep_ratio=True, 640x640) + SceneFixedCanvas(pad=114)."""
    from mmdet.structures import DetDataSample
    from mmengine.structures import InstanceData

    tensors = []
    samples = []
    for img, meta in zip(imgs_bgr, img_metas, strict=True):
        h, w = img.shape[:2]
        scale = min(640.0 / h, 640.0 / w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        if (nh, nw) != (h, w):
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        else:
            resized = img
        # CHW uint8 -> canvas (3, 640, 640) filled with 114
        chw = resized.transpose(2, 0, 1)
        canvas = np.full((3, 640, 640), 114, dtype=np.uint8)
        canvas[:, :nh, :nw] = chw
        tensors.append(torch.from_numpy(canvas).float())

        ds = DetDataSample()
        ds.set_metainfo({
            "img_id": meta["id"],
            "coco_image_id": meta["id"],
            "sample_id": meta["sample"],
            "ori_shape": (h, w),
            "img_shape": (nh, nw),
            "pad_shape": (640, 640),
            "batch_input_shape": (640, 640),
            "scale_factor": (nw / w, nh / h),
        })
        if "gt_bboxes" in meta:
            gt = InstanceData()
            b = np.asarray(meta["gt_bboxes"], dtype=np.float32)
            if len(b):
                b[:, [0, 2]] *= (nw / w)
                b[:, [1, 3]] *= (nh / h)
            else:
                b = b.reshape(0, 4)
            gt.bboxes = torch.from_numpy(b).to(device)
            gt.labels = torch.tensor(meta["gt_labels"], dtype=torch.long, device=device)
            ds.gt_instances = gt
        samples.append(ds)

    x = torch.stack(tensors, dim=0).to(device)
    return x, samples


def infer_camera_split(
    model,
    coco_dict: dict,
    level: str = "d0",
    degrade_fn=None,
    compute_loss: bool = False,
    collect_logits: bool = False,
    compute_iqm_stats: bool = False,
    batch_size: int = 16,
):
    """Run frozen camera teacher on a COCO split under a given degradation level."""
    # Map image_id -> GT bboxes/labels (xyxy, 0-based class)
    anns_by_img = {img["id"]: [] for img in coco_dict["images"]}
    for ann in coco_dict["annotations"]:
        anns_by_img[ann["image_id"]].append(ann)

    images = coco_dict["images"]
    preds = []
    iqm_per_img = {}
    loss_sums = {"loss_cls": 0.0, "loss_bbox": 0.0, "loss_obj": 0.0, "batches": 0}
    # Logit / probability statistics for P0-1
    cand_max_p_t1_soft = []
    cand_max_p_t1_sig = []
    cand_max_p_t2_soft = []
    cand_ent_t1_norm = []
    cand_ent_t2_norm = []
    top1_max_p_t1_soft = []
    top1_max_p_t2_soft = []
    top1_correct = 0
    top1_total = 0
    total_cand_010 = 0
    zero_cand_imgs = 0

    for start in range(0, len(images), batch_size):
        chunk = images[start:start + batch_size]
        imgs_bgr = []
        metas = []
        for img_info in chunk:
            fp = DATA_DIR / img_info["file_name"]
            img_bgr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
            assert img_bgr is not None, f"Failed to read {fp}"
            if level != "d0":
                assert degrade_fn is not None
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                deg_rgb = degrade_fn(img_rgb, sample_id=img_info["sample"], level=level, seed=0)
                img_bgr = cv2.cvtColor(deg_rgb, cv2.COLOR_RGB2BGR)
            if compute_iqm_stats:
                iqm_per_img[img_info["id"]] = compute_iqm(img_bgr)
            imgs_bgr.append(img_bgr)
            anns = anns_by_img[img_info["id"]]
            gt_bboxes = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns]
            gt_labels = [a["category_id"] - 1 for a in anns]
            metas.append({
                "id": img_info["id"],
                "sample": img_info["sample"],
                "recording": img_info["recording"],
                "gt_bboxes": gt_bboxes,
                "gt_labels": gt_labels,
            })

        x, samples = prepare_canvas_batch(imgs_bgr, metas)
        with torch.no_grad():
            feats = model.extract_camera_feat(x)
            outs = model.camera_head(feats)  # (cls_scores, bbox_preds, objectnesses)

            if compute_loss:
                from mmdet.models.utils import unpack_gt_instances
                gts, img_meta_list, ignores = unpack_gt_instances(samples)
                ld = model.camera_head.loss_by_feat(*outs, gts, img_meta_list, ignores)
                loss_sums["loss_cls"] += float(ld["loss_cls"].item())
                loss_sums["loss_bbox"] += float(ld["loss_bbox"].item())
                loss_sums["loss_obj"] += float(ld["loss_obj"].item())
                loss_sums["batches"] += 1

            if collect_logits:
                cls_scores, _, objectnesses = outs
                bsz = x.shape[0]
                # Flatten across all FPN levels per image
                flat_cls = torch.cat(
                    [c.permute(0, 2, 3, 1).reshape(bsz, -1, c.shape[1]) for c in cls_scores], dim=1
                )  # (B, N, 3)
                flat_obj = torch.cat(
                    [o.permute(0, 2, 3, 1).reshape(bsz, -1) for o in objectnesses], dim=1
                ).sigmoid()  # (B, N)
                for bi in range(bsz):
                    gt_lbl = metas[bi]["gt_labels"][0]
                    obj_i = flat_obj[bi]
                    cls_i = flat_cls[bi]
                    mask = obj_i >= 0.10
                    n_c = int(mask.sum().item())
                    total_cand_010 += n_c
                    if n_c == 0:
                        zero_cand_imgs += 1
                    else:
                        sel_cls = cls_i[mask]
                        p_t1 = torch.softmax(sel_cls, dim=-1)
                        p_t2 = torch.softmax(sel_cls / 2.0, dim=-1)
                        p_sig = sel_cls.sigmoid()
                        ent1 = -(p_t1 * (p_t1.clamp_min(1e-12)).log()).sum(dim=-1) / math.log(3.0)
                        ent2 = -(p_t2 * (p_t2.clamp_min(1e-12)).log()).sum(dim=-1) / math.log(3.0)
                        cand_max_p_t1_soft.extend(p_t1.max(dim=-1).values.cpu().tolist())
                        cand_max_p_t1_sig.extend(p_sig.max(dim=-1).values.cpu().tolist())
                        cand_max_p_t2_soft.extend(p_t2.max(dim=-1).values.cpu().tolist())
                        cand_ent_t1_norm.extend(ent1.cpu().tolist())
                        cand_ent_t2_norm.extend(ent2.cpu().tolist())
                    top_idx = int(obj_i.argmax().item())
                    top_logits = cls_i[top_idx]
                    tp1 = torch.softmax(top_logits, dim=-1)
                    tp2 = torch.softmax(top_logits / 2.0, dim=-1)
                    top1_max_p_t1_soft.append(float(tp1.max().item()))
                    top1_max_p_t2_soft.append(float(tp2.max().item()))
                    top1_total += 1
                    if int(top_logits.argmax().item()) == gt_lbl:
                        top1_correct += 1

            # Decode detections using exact model test_cfg (score_thr=0.01, nms=0.65, max_per_img=100)
            batch_img_metas = [s.metainfo for s in samples]
            res_list = model.camera_head.predict_by_feat(
                *outs, batch_img_metas=batch_img_metas, rescale=True
            )
            for ds, inst in zip(samples, res_list, strict=True):
                inst = inst.cpu()
                img_id = ds.metainfo["coco_image_id"]
                for b, s, l in zip(inst.bboxes.tolist(), inst.scores.tolist(), inst.labels.tolist()):
                    preds.append({
                        "image_id": img_id,
                        "category_id": int(l) + 1,
                        "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                        "score": float(s),
                    })

    summary = {"predictions": preds, "iqm": iqm_per_img}
    if compute_loss and loss_sums["batches"] > 0:
        nb = loss_sums["batches"]
        summary["losses"] = {
            "loss_cls": loss_sums["loss_cls"] / nb,
            "loss_bbox": loss_sums["loss_bbox"] / nb,
            "loss_obj": loss_sums["loss_obj"] / nb,
            "loss_total": (loss_sums["loss_cls"] + loss_sums["loss_bbox"] + loss_sums["loss_obj"]) / nb,
            "batches": nb,
        }
    if collect_logits:
        def qstats(arr):
            a = np.asarray(arr, dtype=np.float64)
            return {
                "count": int(a.size),
                "mean": float(a.mean()),
                "median": float(np.median(a)),
                "p05": float(np.percentile(a, 5)),
                "p25": float(np.percentile(a, 25)),
                "p75": float(np.percentile(a, 75)),
                "p95": float(np.percentile(a, 95)),
                "frac_ge_095": float((a >= 0.95).mean()),
                "frac_ge_099": float((a >= 0.99).mean()),
                "frac_ge_0999": float((a >= 0.999).mean()),
            }
        summary["logit_stats"] = {
            "total_candidates_obj_ge_010": total_cand_010,
            "mean_candidates_per_img": total_cand_010 / len(images),
            "zero_candidate_imgs": zero_cand_imgs,
            "top1_obj_cell_class_acc": top1_correct / max(1, top1_total),
            "cand_max_prob_tau1_softmax": qstats(cand_max_p_t1_soft),
            "cand_max_prob_tau1_sigmoid": qstats(cand_max_p_t1_sig),
            "cand_max_prob_tau2_softmax": qstats(cand_max_p_t2_soft),
            "cand_norm_entropy_tau1": qstats(cand_ent_t1_norm),
            "cand_norm_entropy_tau2": qstats(cand_ent_t2_norm),
            "top1_max_prob_tau1_softmax": qstats(top1_max_p_t1_soft),
            "top1_max_prob_tau2_softmax": qstats(top1_max_p_t2_soft),
        }
    return summary


def recover_val885_sonar_predictions(sonar_gt_coco: COCO, cam_d0_archived_preds: list[dict]):
    """Recover exact original Val885 sonar A/B/C predictions and verify against archive."""
    arch_summary = read_json(FUSION_DIR / "summary.json")
    cam_top = {}
    for d in cam_d0_archived_preds:
        if d["score"] >= 0.50 and d["score"] > cam_top.get(d["image_id"], {}).get("score", -1.0):
            cam_top[d["image_id"]] = d

    ids = [img["id"] for img in sonar_gt_coco.dataset["images"]]
    shuffled = dict(zip(ids, Random(0).sample(ids, len(ids)), strict=True))

    recovered = {}
    for arm in ("a", "b", "c"):
        paired = read_json(FUSION_DIR / f"{arm}-paired-predictions.json")
        permuted_arch = read_json(FUSION_DIR / f"{arm}-permuted-predictions.json")
        orig = []
        for d in paired:
            ref = cam_top.get(d["image_id"])
            score = d["score"]
            if ref and ref["category_id"] != d["category_id"]:
                score = score / (1.0 - 0.25 * ref["score"])
            orig.append({**d, "score": score})

        # Verify 1: recompute permuted and compare score-by-score
        max_perm_diff = 0.0
        for d_o, d_p in zip(orig, permuted_arch, strict=True):
            ref = cam_top.get(shuffled.get(d_o["image_id"]))
            s_p = d_o["score"]
            if ref and ref["category_id"] != d_o["category_id"]:
                s_p = s_p * (1.0 - 0.25 * ref["score"])
            max_perm_diff = max(max_perm_diff, abs(s_p - d_p["score"]))
        assert max_perm_diff < 1e-12, f"{arm} permuted mismatch: {max_perm_diff}"

        # Verify 2: COCOeval matches archived original summary to <1e-9
        ev = coco_eval(sonar_gt_coco, orig)
        arch_orig = arch_summary["groups"][arm]["original"]
        max_ev_diff = max(abs(ev[k] - arch_orig[k]) for k in FIELDS)
        assert max_ev_diff < 1e-9, f"{arm} COCOeval mismatch: {max_ev_diff}"
        recovered[arm] = orig
        print(f"[Verified] Val885 Sonar {arm.upper()} recovered: {len(orig)} dets, "
              f"mAP={ev['mAP']*100:.2f}%, AP50={ev['AP50']*100:.2f}%, "
              f"max_perm_diff={max_perm_diff:.2e}, max_ev_diff={max_ev_diff:.2e}")
    return recovered


def apply_weighted_late_fusion(sonar_preds: list[dict], cam_top: dict[int, dict], weights: dict[int, float], alpha: float = 0.25):
    out = []
    for d in sonar_preds:
        img_id = d["image_id"]
        w = weights.get(img_id, 0.0)
        ref = cam_top.get(img_id)
        if w > 0.0 and ref is not None and ref["category_id"] != d["category_id"]:
            d = {**d, "score": d["score"] * (1.0 - alpha * w * ref["score"])}
        out.append(d)
    return out


def camera_top1_accuracy(cam_preds: list[dict], cam_gt_dict: dict, score_thr: float = 0.50) -> dict[str, float]:
    gt_cls = {ann["image_id"]: ann["category_id"] for ann in cam_gt_dict["annotations"]}
    top_all = {}
    top_thr = {}
    for d in cam_preds:
        iid = d["image_id"]
        if d["score"] > top_all.get(iid, {}).get("score", -1.0):
            top_all[iid] = d
        if d["score"] >= score_thr and d["score"] > top_thr.get(iid, {}).get("score", -1.0):
            top_thr[iid] = d
    n = len(gt_cls)
    cov_thr = len(top_thr)
    correct_thr = sum(1 for iid, d in top_thr.items() if d["category_id"] == gt_cls[iid])
    wrong_thr = cov_thr - correct_thr
    correct_all = sum(1 for iid, d in top_all.items() if d["category_id"] == gt_cls[iid])
    return {
        "total_imgs": n,
        "confident_views_ge_050": cov_thr,
        "confident_correct": correct_thr,
        "confident_wrong": wrong_thr,
        "confident_precision": correct_thr / max(1, cov_thr),
        "overall_top1_acc": correct_all / n,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Import physical degradation operator read-only from ORIG_REPO
    sys.path.insert(0, str(ORIG_REPO))
    from aodet.datasets.transforms.camera_degradation import degrade_camera

    print("=== Step 1: Loading frozen 6:2:2 YOLOX-M camera teacher ===")
    model, cfg, status, raw_sha = load_camera_teacher()
    print(f"Loaded raw_epoch_50.pth (sha256={raw_sha[:12]}...) on {torch.cuda.get_device_name(0)}")

    cam_train_dict = read_json(DATA_DIR / "camera_train_coco.json")
    cam_val_dict = read_json(DATA_DIR / "camera_val_coco.json")
    son_val_dict = read_json(DATA_DIR / "sonar_val_coco.json")
    with redirect_stdout(StringIO()):
        cam_train_coco = COCO(str(DATA_DIR / "camera_train_coco.json"))
        cam_val_coco = COCO(str(DATA_DIR / "camera_val_coco.json"))
        son_val_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))

    # Gate: verify Val885 d0 inference matches archived monitor_val_actual_raw_epoch050
    print("\n=== Step 2: Parity check on Val885 d0 vs archived epoch-50 ===")
    val_d0 = infer_camera_split(model, cam_val_dict, level="d0", compute_iqm_stats=True)
    val_d0_ev = coco_eval(cam_val_coco, val_d0["predictions"])
    arch_cam_metrics = read_json(CAM_RUN / "monitor_val_actual_raw_epoch050/metrics.json")["pooled"]
    arch_cam_preds = read_json(CAM_RUN / "monitor_val_actual_raw_epoch050/predictions.json")
    d0_max_diff = max(abs(val_d0_ev[k] - arch_cam_metrics[k]) for k in ("mAP", "AP50", "AP75", "AR100"))
    print(f"Val885 d0 local GPU:  mAP={val_d0_ev['mAP']*100:.4f}%, AP50={val_d0_ev['AP50']*100:.4f}%, AP75={val_d0_ev['AP75']*100:.4f}%")
    print(f"Val885 d0 archived:   mAP={arch_cam_metrics['mAP']*100:.4f}%, AP50={arch_cam_metrics['AP50']*100:.4f}%, AP75={arch_cam_metrics['AP75']*100:.4f}%")
    print(f"Max diff vs archive:  {d0_max_diff:.6f}")
    assert d0_max_diff < 2e-3, f"Val885 d0 parity failed: {d0_max_diff}"

    # Part A: P0-1 Full Train2655 audit + clean IQM calibration
    print("\n=== Step 3: P0-1 Full Train2655 teacher audit (2,655 images) ===")
    tr_res = infer_camera_split(
        model, cam_train_dict, level="d0",
        compute_loss=True, collect_logits=True, compute_iqm_stats=True,
    )
    tr_ev = coco_eval(cam_train_coco, tr_res["predictions"])
    tr_per_class = {
        c["name"]: coco_eval(cam_train_coco, tr_res["predictions"], cat_ids=[c["id"]])
        for c in cam_train_dict["categories"]
    }
    print(f"Train2655 Camera Teacher: mAP={tr_ev['mAP']*100:.2f}%, AP50={tr_ev['AP50']*100:.2f}%, AP75={tr_ev['AP75']*100:.2f}%")
    print(f"Train2655 Losses: {tr_res['losses']}")
    ls = tr_res["logit_stats"]
    print(f"Train2655 Top-1 obj cell acc={ls['top1_obj_cell_class_acc']*100:.2f}%, "
          f"mean cands(obj>=0.10)={ls['mean_candidates_per_img']:.2f}")
    print(f"  tau=1 softmax max_p: mean={ls['cand_max_prob_tau1_softmax']['mean']:.5f}, "
          f"frac>=0.99={ls['cand_max_prob_tau1_softmax']['frac_ge_099']*100:.2f}%, "
          f"norm_ent={ls['cand_norm_entropy_tau1']['mean']:.5f}")
    print(f"  tau=2 softmax max_p: mean={ls['cand_max_prob_tau2_softmax']['mean']:.5f}, "
          f"frac>=0.99={ls['cand_max_prob_tau2_softmax']['frac_ge_099']*100:.2f}%, "
          f"norm_ent={ls['cand_norm_entropy_tau2']['mean']:.5f}")

    # Clean Train2655 IQM calibration (zero leakage from Val885)
    iqm_keys = ("lap_var", "avg_grad", "rms_contrast", "dcp_trans")
    train_iqm_cal = {}
    for k in iqm_keys:
        vals = np.array([v[k] for v in tr_res["iqm"].values()], dtype=np.float64)
        train_iqm_cal[k] = {
            "p05": float(np.percentile(vals, 5)),
            "p10": float(np.percentile(vals, 10)),
            "p25": float(np.percentile(vals, 25)),
            "p50": float(np.percentile(vals, 50)),
            "p90": float(np.percentile(vals, 90)),
            "mean": float(vals.mean()),
            "std": float(vals.std()),
        }
    print("Clean Train2655 IQM calibration (P05 / P50):",
          {k: (round(v["p05"], 3), round(v["p50"], 3)) for k, v in train_iqm_cal.items()})

    # Recover Val885 sonar A/B/C predictions
    print("\n=== Step 4: Recovering & verifying Val885 sonar A/B/C predictions ===")
    sonar_val_preds = recover_val885_sonar_predictions(son_val_coco, arch_cam_preds)

    # Part B: P0-3 7-level degradation sweep on Val885
    print("\n=== Step 5: P0-3 7-level degradation sweep & non-DL rule baselines on Val885 ===")
    level_results = {}
    for lv in LEVELS:
        if lv == "d0":
            res = val_d0
        else:
            res = infer_camera_split(
                model, cam_val_dict, level=lv, degrade_fn=degrade_camera, compute_iqm_stats=True
            )
        cam_ev = coco_eval(cam_val_coco, res["predictions"])
        cam_cls_acc = camera_top1_accuracy(res["predictions"], cam_val_dict, score_thr=0.50)

        # Build camera top-1 >= 0.50 lookup (dinf: explicit empty on drop, also check raw zero-img output)
        cam_top = {}
        for d in res["predictions"]:
            if d["score"] >= 0.50 and d["score"] > cam_top.get(d["image_id"], {}).get("score", -1.0):
                cam_top[d["image_id"]] = d

        # Compute per-image non-DL rule weights (calibrated ONLY on Train2655 clean stats)
        w_fixed = {iid: 1.0 for iid in res["iqm"]}
        w_hard = {}
        w_iqm = {}
        w_dcp = {}
        for iid, m in res["iqm"].items():
            # Rule-Hard (Sonar-MASt3R-like threshold switch on sharpness & contrast)
            is_clear = (
                m["avg_grad"] >= train_iqm_cal["avg_grad"]["p05"]
                and m["rms_contrast"] >= train_iqm_cal["rms_contrast"]["p05"]
            )
            w_hard[iid] = 1.0 if is_clear else 0.0
            # Rule-IQM (VIA-SLAM / AOMFDM-like continuous non-DL quality weight)
            r_grad = m["avg_grad"] / max(1e-6, train_iqm_cal["avg_grad"]["p50"])
            r_cont = m["rms_contrast"] / max(1e-6, train_iqm_cal["rms_contrast"]["p50"])
            w_iqm[iid] = float(np.clip(min(r_grad, r_cont), 0.0, 1.0))
            # Rule-DCP (Dark-Channel Prior transmission ratio weight)
            w_dcp[iid] = float(np.clip(m["dcp_trans"] / max(1e-6, train_iqm_cal["dcp_trans"]["p50"]), 0.0, 1.0))

        # Mean IQM and mean rule weights across Val885 at this degradation level
        iqm_means = {k: float(np.mean([v[k] for v in res["iqm"].values()])) for k in iqm_keys}
        weight_means = {
            "Rule-Fixed": float(np.mean(list(w_fixed.values()))),
            "Rule-Hard": float(np.mean(list(w_hard.values()))),
            "Rule-IQM": float(np.mean(list(w_iqm.values()))),
            "Rule-DCP": float(np.mean(list(w_dcp.values()))),
        }

        # Evaluate fusion rules on Sonar A (primary) and Sonar C (reference)
        fusion_eval = {}
        for arm in ("a", "c"):
            base_preds = sonar_val_preds[arm]
            arm_scores = {}
            for rname, wmap in (
                ("Rule-Fixed", w_fixed),
                ("Rule-Hard", w_hard),
                ("Rule-IQM", w_iqm),
                ("Rule-DCP", w_dcp),
            ):
                fused_preds = apply_weighted_late_fusion(base_preds, cam_top, wmap, alpha=0.25)
                arm_scores[rname] = coco_eval(son_val_coco, fused_preds)
            # Also evaluate stronger fusion penalty alpha=0.60 (shows high-trust risk under turbidity!)
            for rname, wmap in (
                ("Rule-Fixed-a060", w_fixed),
                ("Rule-Hard-a060", w_hard),
                ("Rule-IQM-a060", w_iqm),
                ("Rule-DCP-a060", w_dcp),
            ):
                fused_preds = apply_weighted_late_fusion(base_preds, cam_top, wmap, alpha=0.60)
                arm_scores[rname] = coco_eval(son_val_coco, fused_preds)
            fusion_eval[arm] = arm_scores

        level_results[lv] = {
            "camera_only": cam_ev,
            "camera_top1_cls": cam_cls_acc,
            "iqm_means": iqm_means,
            "weight_means": weight_means,
            "sonar_fusion": fusion_eval,
        }
        fa = fusion_eval["a"]
        print(
            f"[{lv:4s}] Bcam mAP={cam_ev['mAP']*100:5.2f}% (conf_ok={cam_cls_acc['confident_correct']:3d}/"
            f"{cam_cls_acc['confident_views_ge_050']:3d}, err={cam_cls_acc['confident_wrong']:3d}) | "
            f"w(Hard/IQM/DCP)={weight_means['Rule-Hard']:.2f}/{weight_means['Rule-IQM']:.2f}/{weight_means['Rule-DCP']:.2f} | "
            f"SonarA+Fixed={fa['Rule-Fixed']['mAP']*100:.2f}% Hard={fa['Rule-Hard']['mAP']*100:.2f}% "
            f"IQM={fa['Rule-IQM']['mAP']*100:.2f}% DCP={fa['Rule-DCP']['mAP']*100:.2f}%"
        )

    # Oracle diagnostic ceiling on Val885 Sonar A (using GT class to downweight wrong-class sonar boxes)
    gt_cam_oracle = {
        ann["image_id"]: {"category_id": ann["category_id"], "score": 1.0}
        for ann in cam_val_dict["annotations"]
    }
    oracle_a_025 = coco_eval(
        son_val_coco,
        apply_weighted_late_fusion(sonar_val_preds["a"], gt_cam_oracle, {i["id"]: 1.0 for i in cam_val_dict["images"]}, alpha=0.25),
    )
    oracle_a_060 = coco_eval(
        son_val_coco,
        apply_weighted_late_fusion(sonar_val_preds["a"], gt_cam_oracle, {i["id"]: 1.0 for i in cam_val_dict["images"]}, alpha=0.60),
    )
    oracle_a_100 = coco_eval(
        son_val_coco,
        apply_weighted_late_fusion(sonar_val_preds["a"], gt_cam_oracle, {i["id"]: 1.0 for i in cam_val_dict["images"]}, alpha=0.999),
    )

    # Save complete structured report JSON
    report = {
        "created_at_unix": time.time(),
        "elapsed_seconds": time.time() - t0,
        "gpu": torch.cuda.get_device_name(0),
        "camera_teacher_identity": {
            "checkpoint": str(CAM_RUN / "raw_epoch_50.pth"),
            "raw_sha256": raw_sha,
            "architecture": "YOLOX-M (CSPDarknet deepen=0.67 widen=0.75 + YOLOXPAFPN 192 + YOLOXHead 3-class)",
            "initialization": "COCO-M detection pretrained weights (backbone. + neck. only; 3-class head random init)",
            "optimizer": "SGD(lr=0.00125, momentum=0.9, nesterov=True, weight_decay=0.0005; norm/bias decay=0)",
            "schedule": "50 epochs, 16,600 updates, cosine without warmup, batch 8, no augmentation",
            "val885_d0_parity_max_diff": d0_max_diff,
        },
        "p0_1_train2655_audit": {
            "pooled": tr_ev,
            "per_class": tr_per_class,
            "losses": tr_res["losses"],
            "logit_stats": tr_res["logit_stats"],
            "clean_iqm_calibration": train_iqm_cal,
        },
        "p0_3_val885_degradation_sweep": {
            "b0_sonar_a": coco_eval(son_val_coco, sonar_val_preds["a"]),
            "b0_sonar_c": coco_eval(son_val_coco, sonar_val_preds["c"]),
            "oracle_late_fusion_sonar_a": {
                "alpha_025": oracle_a_025,
                "alpha_060": oracle_a_060,
                "alpha_100": oracle_a_100,
            },
            "levels": level_results,
        },
    }
    write_json(OUT_DIR / "phase0_summary.json", report)
    print(f"\nSaved {OUT_DIR / 'phase0_summary.json'} in {time.time() - t0:.1f}s")
    print(f"Oracle late fusion ceiling on Val885 Sonar A (mAP): "
          f"B0={report['p0_3_val885_degradation_sweep']['b0_sonar_a']['mAP']*100:.2f}%, "
          f"alpha=0.25 -> {oracle_a_025['mAP']*100:.2f}%, "
          f"alpha=0.60 -> {oracle_a_060['mAP']*100:.2f}%, "
          f"alpha=1.0 -> {oracle_a_100['mAP']*100:.2f}%")


if __name__ == "__main__":
    main()
