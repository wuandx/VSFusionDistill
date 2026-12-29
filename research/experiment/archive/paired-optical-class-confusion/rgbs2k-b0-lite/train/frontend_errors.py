"""Score the final RGBS2K camera or B0 checkpoint against its own development boxes."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import evaluate as ev


def validation(data, modality, identity):
    freeze = ev.read(data / "freeze.json")
    truth = {}
    for name in ("sonar", "camera"):
        filename = f"{name}-val.json"
        actual = ev.digest(data / filename)
        if actual != freeze["annotation_sha256"][filename] or actual != identity["labels_sha256"][filename]:
            raise ValueError(f"Different development annotations: {filename}")
        truth[name] = ev.read(data / filename)
    # Both GT files are consulted only for frame-level membership and fragmentation flags.
    manifest = ev.load_manifest(data / "freeze.json", truth["sonar"], freeze["annotation_sha256"]["sonar-val.json"])
    flagged = set()
    for name, gt in truth.items():
        frames, categories, objects = ev.validated_gt(gt, manifest)
        for iid, annotations in objects.items():
            by_class = Counter(a["category_id"] for a in annotations)
            if any(a["components_of_class"] != by_class[a["category_id"]] for a in annotations):
                raise ValueError(f"Component count mismatch at {name} frame {iid}")
            if any(n > 1 for n in by_class.values()):
                flagged.add(iid)
        if name == modality:
            native = (gt, frames, categories, objects)
    return (*native, flagged)


def predict_rows(args, data, images, modality, raw):
    import cv2
    import torch
    from da_cmold_models import SingleStreamYOLOX
    from dataset import PairedFrames, stack_inputs
    from export import grid_rows
    from run import prepared_loader

    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    val = PairedFrames(data, images, "val", modality, args.seed, False)
    model = SingleStreamYOLOX(num_classes=len(val.classes))
    model.load_state_dict(torch.load(raw, map_location="cpu", weights_only=True))
    model.to(device).eval()
    with torch.inference_mode():
        for batch in prepared_loader(val, args, 0, False):
            metas = [row[modality + "_meta"] for row in batch]
            heads = model.forward_head(stack_inputs(batch, modality, device))
            for meta, values in zip(metas, grid_rows(model.bbox_head, heads, metas)):
                yield meta["image_id"], values


def score(gt, frames, categories, objects, flagged, rows):
    ap_rows, ledger = [], []
    by_frame, class_counts, confusions = {}, {}, {}
    axis = np.asarray(sorted(categories))
    for iid, values in rows:
        if iid not in frames or iid in by_frame:
            raise ValueError(f"Unknown or duplicate prediction frame {iid}")
        if values.ndim != 2 or values.shape[1] != 5 + len(axis) or not np.isfinite(values).all():
            raise ValueError(f"Invalid raw predictions at frame {iid}")
        keys = np.arange(len(values))
        for _, cid, confidence, box in ev.reduce_raw(keys, values, axis, diagnostic=False):
            ap_rows.append(dict(image_id=iid, category_id=cid, score=confidence, bbox=box))
        operating = ev.reduce_raw(keys, values, axis, diagnostic=True)
        anns = objects[iid]
        matches = ev.match(anns, operating)
        by_frame[iid] = ev.frame_counts(anns, matches, len(operating))
        counts = defaultdict(Counter)
        wrong = Counter()
        assigned = {m["candidate_id"] for m in matches.values()}
        for key, cid, _, _ in operating:
            counts[cid]["predictions"] += 1
            counts[cid]["unmatched_predictions"] += int(key not in assigned)
        gt_rows = []
        for ann in anns:
            cid = ann["category_id"]
            counts[cid]["gt"] += 1
            hit = matches.get(ann["id"])
            if hit is not None:
                counts[cid]["localized"] += 1
                if cid == hit["category_id"]:
                    counts[cid]["correct"] += 1
                else:
                    wrong[cid, hit["category_id"]] += 1
            gt_rows.append(dict(annotation_id=ann["id"], category_id=cid, match=hit))
        class_counts[iid], confusions[iid] = counts, wrong
        ledger.append(dict(image_id=iid, sample_id=frames[iid]["sample_id"], gt=gt_rows))

    if by_frame.keys() != frames.keys():
        raise ValueError("Raw predictions must cover every frozen validation frame")
    pooled = ev.PooledAP(gt, ap_rows)
    all_ids = set(frames)
    complex_ids = {iid for iid in frames if frames[iid]["complex_shared_multiclass"]}
    groups = {}
    for name, subset in (("all", all_ids), ("complex_shared_multiclass", complex_ids),
                         ("without_flagged_components", all_ids - flagged),
                         ("complex_without_flagged_components", complex_ids - flagged)):
        ap50, aps = pooled.score(np.asarray([i in subset for i in pooled.ids], dtype=int))
        counts = ev.total(by_frame, subset, next(iter(by_frame.values())).keys())
        local = ev.arm_rates(counts)
        local["wrong_class"] = counts["localized"] - counts["correct"]
        local["wrong_class_among_localized"] = ev.ratio(local["wrong_class"], counts["localized"])
        local["AP50"] = ap50
        per_class = {}
        wrong = Counter()
        totals = defaultdict(Counter)
        for iid in subset:
            wrong.update(confusions[iid])
            for cid, row in class_counts[iid].items():
                totals[cid].update(row)
        for cid in sorted(categories):
            row = totals[cid]
            truth, localized, correct = row["gt"], row["localized"], row["correct"]
            per_class[cid] = dict(
                gt=truth, localized=localized, correct=correct, wrong_class=localized - correct,
                wrong_class_among_localized=ev.ratio(localized - correct, localized),
                localization_recall=ev.ratio(localized, truth), correct_class_recall=ev.ratio(correct, truth),
                predictions=row["predictions"], unmatched_predictions=row["unmatched_predictions"],
                class_false_positives=row["predictions"] - correct, AP50=aps[cid])
        local["by_category_id"] = per_class
        local["wrong_class_pairs"] = [
            dict(gt_category_id=a, predicted_category_id=b, count=wrong[a, b]) for a, b in sorted(wrong)]
        groups[name] = local
    return {"groups": groups, "per_frame": ledger}


def run(args):
    root = args.root.resolve()
    run_dir = root / args.run
    data, images = root / "data", root / "images"
    identity = ev.read(run_dir / "identity.json")
    complete = ev.read(run_dir / "complete.json")
    modality, args.seed = identity["arm"], identity["seed"]
    if modality not in {"camera", "sonar"} or complete["epochs"] != 50 or identity["epochs"] != complete["epochs"]:
        raise ValueError("A completed 50-epoch camera or B0 run is required")
    raw = run_dir / "raw.pth"
    if ev.digest(raw) != complete["raw_sha256"]:
        raise ValueError("Final raw checkpoint differs from the completion record")
    freeze_hash = ev.digest(data / "freeze.json")
    if freeze_hash != identity["freeze_sha256"] or freeze_hash != complete["freeze_sha256"]:
        raise ValueError("Final raw checkpoint split differs from the data freeze")
    gt, frames, categories, objects, flagged = validation(data, modality, identity)
    if len(frames) != complete["val_images"]:
        raise ValueError("Validation size differs from final training record")
    scores = score(gt, frames, categories, objects, flagged, predict_rows(args, data, images, modality, raw))
    cache = images / "cache.json"
    result = dict(
        modality=modality, seed=args.seed, epochs=complete["epochs"], updates=complete["updates"],
        raw_sha256=complete["raw_sha256"], freeze_sha256=freeze_hash,
        gt_sha256=identity["labels_sha256"][f"{modality}-val.json"],
        image_cache_sha256=ev.digest(cache) if cache.is_file() else None,
        script_sha256=ev.digest(__file__), evaluator_sha256=ev.digest(ev.__file__),
        grid_export_sha256=ev.digest(Path(__file__).with_name("export.py")),
        categories=gt["categories"], input_condition="native d0",
        AP50_score_floor=ev.AP_THRESHOLD, operating_score_floor=ev.OPERATING_THRESHOLD,
        nms_iou=ev.NMS_IOU, matching_iou=0.5, operating_max_boxes=ev.MAX_BOXES,
        flagged_samples=sorted(frames[i]["sample_id"] for i in flagged),
        flagged_definition="Multiple connected components of the same class in either native mask.",
        target_unit="Native mask component; no physical instance matching across sensors.",
        class_counting="GT, localized, correct and wrong_class are by GT class; false positives and predictions by predicted class.",
        training_validation_AP50=complete["raw_validation"]["AP50"], **scores)
    ev.write_result(run_dir / "frontend-errors.json", result)
    summary = result["groups"]["all"]
    print(f"{modality} seed {args.seed}: {summary['wrong_class']}/{summary['localized']} wrong among localized")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Task root containing data/ and images/")
    parser.add_argument("--run", type=Path, required=True, help="Completed run, relative to root or absolute")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    run(parser.parse_args())
