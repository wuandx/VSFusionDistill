"""Pooled COCO bbox evaluation on the original sonar image canvas."""
import copy
import errno
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .data import collate
from .model import LitterDetector


def replace_output(temporary, destination):
    """Commit an artifact after short-lived Windows file sharing locks clear."""
    for delay in (.02, .05, .10, .20, .40, .80, None):
        try:
            temporary.replace(destination)
            return
        except OSError as error:
            if delay is None or error.errno not in (errno.EACCES, errno.EPERM, errno.EBUSY):
                raise
            time.sleep(delay)


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
                   encoding="utf-8")
    replace_output(tmp, path)


def load_detector(path, device="cpu"):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    scale = {f"litter-yolox-{k}-v1": k for k in "sml"}.get(artifact.get("format"))
    if not scale:
        raise ValueError("expected an exported LitterDetector")
    net = LitterDetector(artifact["classes"], scale)
    net.load_state_dict(artifact["state_dict"], strict=True)
    return net.to(device).eval(), artifact["meta"]


def original_boxes(boxes, view):
    """Undo top-left letterbox with the actual independently rounded scales."""
    w, h = view.original_wh
    nw, nh = view.resized_wh
    out = boxes.detach().cpu().double().clone()
    if not torch.isfinite(out).all():
        raise FloatingPointError("nonfinite detection")
    out[:, 0::2].mul_(w / nw).clamp_(0, w)
    out[:, 1::2].mul_(h / nh).clamp_(0, h)
    out[:, 2:] -= out[:, :2]
    return out.tolist()


@torch.inference_mode()
def infer(model, val, batch_size, threshold, progress=None):
    if not val.sonar_only or tuple(model.classes) != val.classes:
        raise ValueError("evaluation requires a sonar-only dataset with aligned classes")
    model.eval()
    device = next(model.parameters()).device
    gt = dict(images=[], annotations=[], categories=[
        dict(id=i, name=name) for i, name in enumerate(val.classes, 1)])
    predictions = []
    for batch_index, batch in enumerate(DataLoader(val, batch_size=batch_size, shuffle=False,
                                                   collate_fn=collate)):
        images = torch.stack([s.sonar.image for s in batch]).to(device)
        outputs = model.predict(images, score_thr=threshold)
        for sample, pred in zip(batch, outputs, strict=True):
            i = len(gt["images"]) + 1
            view = sample.sonar
            w, h = view.original_wh
            row = val.rows[i-1]
            gt["images"].append(dict(id=i, width=w, height=h, sample=sample.sample_id,
                                     recording=sample.recording, file_name=row["sonar"]["image"]))
            for obj, label in zip(row["sonar"]["objects"], view.labels.tolist(), strict=True):
                x, y, right, bottom = obj["xyxy"]
                box = [x, y, right-x, bottom-y]
                gt["annotations"].append(dict(id=len(gt["annotations"])+1, image_id=i,
                    category_id=label+1, bbox=box, area=box[2]*box[3], iscrowd=0))
            if not torch.isfinite(pred.scores).all():
                raise FloatingPointError("nonfinite confidence")
            for box, label, score in zip(original_boxes(pred.bboxes, view),
                                         pred.labels.tolist(), pred.scores.tolist(), strict=True):
                if box[2] > 0 and box[3] > 0:
                    predictions.append(dict(image_id=i, category_id=label+1, bbox=box, score=score))
        if progress and (batch_index % 8 == 0 or len(gt["images"]) == len(val)):
            progress(len(gt["images"]))
    if len(gt["images"]) != len(val):
        raise RuntimeError("incomplete validation")
    return gt, predictions


def coco_metrics(gt, predictions):
    if not gt["annotations"]:
        raise ValueError("AP is undefined when the entire validation set has no annotations")
    with redirect_stdout(io.StringIO()):
        truth = COCO()
        truth.dataset = gt
        truth.createIndex()
        if predictions:
            detections = truth.loadRes(copy.deepcopy(predictions))
        else:
            # COCO.loadRes assumes the first item exists. Preserve every image.
            detections = COCO()
            detections.dataset = dict(gt, annotations=[])
            detections.createIndex()
        ev = COCOeval(truth, detections, "bbox")
        ev.params.maxDets = [1, 10, 100]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    names = ("mAP", "AP50", "AP75", "APsmall", "APmedium", "APlarge",
             "AR1", "AR10", "AR100", "ARsmall", "ARmedium", "ARlarge")
    metrics = {key: float(x) if x >= 0 else None for key, x in zip(names, ev.stats, strict=True)}
    metrics["per_class_mAP"] = {}
    for i, cat in enumerate(ev.params.catIds):
        p = ev.eval["precision"][:, :, i, 0, -1]
        valid = p[p >= 0]
        metrics["per_class_mAP"][truth.cats[cat]["name"]] = float(valid.mean()) if valid.size else None
    metrics.update(frames=len(gt["images"]), targets=len(gt["annotations"]),
                   predictions=len(predictions))
    return metrics


def evaluate(model, val, folder, batch_size, threshold=.01, *, reference=None, progress=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    gt, predictions = infer(model, val, batch_size, threshold, progress)
    if reference is not None and (gt, predictions) != reference:
        raise RuntimeError("validation changed after reloading the sonar export")
    result = coco_metrics(gt, predictions)
    result.update(score_thr=threshold, nms_iou=.65, max_dets=100)
    write_json(folder / "coco_gt.json", gt)
    write_json(folder / "predictions.json", predictions)
    write_json(folder / "metrics.json", result)
    return result
