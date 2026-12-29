#!/usr/bin/env python3
"""Zero-training Oracle-Cls and optical class-transfer diagnostic on RGBS50 Val6518.

Read-only on runs/rgbs50-c2kd/{A0-s11,teacher-M}/evaluation and DataSet/sources/rgbs50/val.jsonl.
Never touches Test.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
from collections import defaultdict
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


ROOT = Path(__file__).resolve().parents[2]
A0_EVAL = ROOT / "runs/rgbs50-c2kd/A0-s11/evaluation"
TM_EVAL = ROOT / "runs/rgbs50-c2kd/teacher-M/evaluation"
OUT_JSON = ROOT / "runs/rgbs50-c2kd/diag-oracle-cls-s11.json"


def box_iou_xywh(a: list[float], b: list[float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = max(aw * ah, 0.0) + max(bw * bh, 0.0) - inter
    return inter / union if union > 0.0 else 0.0


def run_coco_eval(gt_dict: dict, preds: list[dict], img_ids: list[int] | None = None) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = copy.deepcopy(gt_dict)
        coco_gt.createIndex()
        if not preds:
            return {
                "mAP": 0.0,
                "AP50": 0.0,
                "AP75": 0.0,
                "AR100": 0.0,
                "per_class_mAP": {c["name"]: 0.0 for c in gt_dict["categories"]},
                "per_class_AP50": {c["name"]: 0.0 for c in gt_dict["categories"]},
            }
        coco_dt = coco_gt.loadRes(copy.deepcopy(preds))
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        if img_ids is not None:
            ev.params.imgIds = list(img_ids)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    prec = ev.eval["precision"]  # [T, R, K, A, M]
    cat_names = [c["name"] for c in gt_dict["categories"]]
    per_cls_map = {}
    per_cls_ap50 = {}
    for k, name in enumerate(cat_names):
        p_all = prec[:, :, k, 0, 2]
        p_50 = prec[0, :, k, 0, 2]
        per_cls_map[name] = float(p_all[p_all > -1].mean()) if (p_all > -1).any() else 0.0
        per_cls_ap50[name] = float(p_50[p_50 > -1].mean()) if (p_50 > -1).any() else 0.0

    return {
        "mAP": float(ev.stats[0]),
        "AP50": float(ev.stats[1]),
        "AP75": float(ev.stats[2]),
        "AR100": float(ev.stats[8]),
        "per_class_mAP": per_cls_map,
        "per_class_AP50": per_cls_ap50,
    }


def main() -> None:
    gt = json.loads((A0_EVAL / "coco_gt.json").read_text())
    preds = json.loads((A0_EVAL / "predictions.json").read_text())
    tm_gt = json.loads((TM_EVAL / "coco_gt.json").read_text())
    tm_preds = json.loads((TM_EVAL / "predictions.json").read_text())

    cat_id_to_name = {c["id"]: c["name"] for c in gt["categories"]}

    # Map sample -> optical top-1 prediction (from teacher-M)
    tm_id_to_sample = {img["id"]: img["sample"] for img in tm_gt["images"]}
    tm_samples = set(tm_id_to_sample.values())
    opt_preds_by_sample: dict[str, list[dict]] = defaultdict(list)
    for p in tm_preds:
        opt_preds_by_sample[tm_id_to_sample[p["image_id"]]].append(p)
    opt_top1_by_sample: dict[str, dict] = {}
    for s, plist in opt_preds_by_sample.items():
        opt_top1_by_sample[s] = max(plist, key=lambda x: x["score"])

    # Partition sonar Val6518 images into dual-visible vs sonar-only
    dual_img_ids: list[int] = []
    sonar_only_img_ids: list[int] = []
    img_id_to_sample: dict[int, str] = {}
    for img in gt["images"]:
        img_id_to_sample[img["id"]] = img["sample"]
        if img["sample"] in tm_samples:
            dual_img_ids.append(img["id"])
        else:
            sonar_only_img_ids.append(img["id"])

    # Group GT and preds by image_id
    gt_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in gt["annotations"]:
        gt_by_img[ann["image_id"]].append(ann)

    preds_by_img: dict[int, list[dict]] = defaultdict(list)
    for p in preds:
        preds_by_img[p["image_id"]].append(p)

    # Localization vs classification breakdown (at IoU >= 0.50)
    def analyze_subset(img_ids: list[int]) -> dict:
        total_gt = 0
        correct_cls = 0
        wrong_cls_only = 0
        missed_loc = 0
        per_cls = defaultdict(lambda: {"gt": 0, "correct": 0, "wrong_cls": 0, "missed": 0})
        for iid in img_ids:
            glist = gt_by_img.get(iid, [])
            plist = preds_by_img.get(iid, [])
            for g in glist:
                total_gt += 1
                cname = cat_id_to_name[g["category_id"]]
                per_cls[cname]["gt"] += 1
                has_correct = False
                has_any = False
                for p in plist:
                    if box_iou_xywh(p["bbox"], g["bbox"]) >= 0.50:
                        has_any = True
                        if p["category_id"] == g["category_id"]:
                            has_correct = True
                            break
                if has_correct:
                    correct_cls += 1
                    per_cls[cname]["correct"] += 1
                elif has_any:
                    wrong_cls_only += 1
                    per_cls[cname]["wrong_cls"] += 1
                else:
                    missed_loc += 1
                    per_cls[cname]["missed"] += 1
        return {
            "frames": len(img_ids),
            "total_gt": total_gt,
            "correct_cls_iou50": correct_cls,
            "wrong_cls_only_iou50": wrong_cls_only,
            "missed_loc_iou50": missed_loc,
            "correct_rate": correct_cls / total_gt if total_gt else 0.0,
            "wrong_cls_rate": wrong_cls_only / total_gt if total_gt else 0.0,
            "missed_rate": missed_loc / total_gt if total_gt else 0.0,
            "per_class": dict(per_cls),
        }

    # Build Oracle-Cls predictions (relabel IoU>=0.50 predictions to best-matching GT class)
    oracle_preds = []
    relabeled_count = 0
    for p in preds:
        q = dict(p)
        glist = gt_by_img.get(p["image_id"], [])
        best_iou = 0.0
        best_cat = None
        for g in glist:
            iou = box_iou_xywh(p["bbox"], g["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_cat = g["category_id"]
        if best_iou >= 0.50 and best_cat is not None and best_cat != q["category_id"]:
            q["category_id"] = best_cat
            relabeled_count += 1
        oracle_preds.append(q)

    # Build naive zero-training optical-top1 override (on dual-visible frames where teacher-M score >= 0.25)
    opt_override_preds = []
    opt_overridden_count = 0
    for p in preds:
        q = dict(p)
        sample = img_id_to_sample[p["image_id"]]
        top1 = opt_top1_by_sample.get(sample)
        if top1 is not None and top1["score"] >= 0.25:
            if q["category_id"] != top1["category_id"]:
                opt_overridden_count += 1
            q["category_id"] = top1["category_id"]
        opt_override_preds.append(q)

    # Build Oracle-Cls ONLY on dual-visible frames (fair ceiling for optical-assisted relabeling)
    dual_set = set(dual_img_ids)
    oracle_dual_only_preds = []
    for p, op in zip(preds, oracle_preds):
        oracle_dual_only_preds.append(op if p["image_id"] in dual_set else dict(p))

    all_ids = [img["id"] for img in gt["images"]]
    report = {
        "source": {
            "sonar_eval": str(A0_EVAL.relative_to(ROOT)),
            "optical_eval": str(TM_EVAL.relative_to(ROOT)),
            "test_content_read": False,
        },
        "breakdown": {
            "all_val6518": analyze_subset(all_ids),
            "dual_visible": analyze_subset(dual_img_ids),
            "sonar_only": analyze_subset(sonar_only_img_ids),
        },
        "coco_eval": {
            "all_val6518": {
                "base_A0": run_coco_eval(gt, preds, all_ids),
                "oracle_cls_all": run_coco_eval(gt, oracle_preds, all_ids),
                "oracle_cls_dual_only": run_coco_eval(gt, oracle_dual_only_preds, all_ids),
                "naive_opt_top1_thr025": run_coco_eval(gt, opt_override_preds, all_ids),
            },
            "dual_visible": {
                "base_A0": run_coco_eval(gt, preds, dual_img_ids),
                "oracle_cls": run_coco_eval(gt, oracle_preds, dual_img_ids),
                "naive_opt_top1_thr025": run_coco_eval(gt, opt_override_preds, dual_img_ids),
            },
            "sonar_only": {
                "base_A0": run_coco_eval(gt, preds, sonar_only_img_ids),
                "oracle_cls": run_coco_eval(gt, oracle_preds, sonar_only_img_ids),
            },
        },
        "counts": {
            "oracle_relabeled_preds": relabeled_count,
            "opt_top1_overridden_preds": opt_overridden_count,
        },
    }

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved: {OUT_JSON}")

    # Concise summary printout
    for split_name in ["all_val6518", "dual_visible", "sonar_only"]:
        b = report["breakdown"][split_name]
        print(
            f"\n[{split_name}] frames={b['frames']}, GT={b['total_gt']} | "
            f"correct={b['correct_cls_iou50']} ({b['correct_rate']*100:.1f}%), "
            f"wrong_cls_only={b['wrong_cls_only_iou50']} ({b['wrong_cls_rate']*100:.1f}%), "
            f"missed_loc={b['missed_loc_iou50']} ({b['missed_rate']*100:.1f}%)"
        )
        for k, m in report["coco_eval"][split_name].items():
            print(f"  {k:24s}: mAP={m['mAP']*100:6.2f}%  AP50={m['AP50']*100:6.2f}%  AP75={m['AP75']*100:6.2f}%")

    print("\n[dual_visible per-class AP50: base -> oracle -> opt_top1]")
    b_pc = report["coco_eval"]["dual_visible"]["base_A0"]["per_class_AP50"]
    o_pc = report["coco_eval"]["dual_visible"]["oracle_cls"]["per_class_AP50"]
    t_pc = report["coco_eval"]["dual_visible"]["naive_opt_top1_thr025"]["per_class_AP50"]
    for cname in b_pc:
        st = report["breakdown"]["dual_visible"]["per_class"].get(cname, {})
        print(
            f"  {cname:22s}: {b_pc[cname]*100:5.1f}% -> {o_pc[cname]*100:5.1f}% -> {t_pc[cname]*100:5.1f}% "
            f"(gt={st.get('gt',0)}, ok={st.get('correct',0)}, wrong={st.get('wrong_cls',0)}, miss={st.get('missed',0)})"
        )


if __name__ == "__main__":
    main()
