"""Fixed CPU synthetic train/export/reload/COCO test. No external manifests."""
import argparse
import importlib.metadata
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from mmengine.logging import MMLogger

from .evaluation import coco_metrics, write_json
from .smoke import CLASSES
from .train import Config, fit


def generate(root, split, count, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(count):
        name = f"{split}-{i:03d}"
        row = dict(sample_id=name, recording=f"{split}-mock-{i//4}")
        w, h = ((148, 111), (101, 139), (128, 128))[i%3]
        objects = []
        if i % 8 != 7:
            for j in range(1 + i%2):
                x = int(rng.integers(3, w//2 - 32)) + j*(w//2)
                y = int(rng.integers(3, h-44))
                bw, bh = map(int, rng.integers(17, 35, size=2))
                # Keep both boxes on canvas after the synthetic optical +2 shift.
                bw, bh = min(bw, w-x-2), min(bh, h-y-2)
                objects.append(dict(category=CLASSES[(i+j)%4],
                                    xyxy=[x, y, x+bw, y+bh],
                                    pair_id=None if i%5 == 0 and j else str(j)))
        for side in ("sonar", "optical"):
            color = side == "optical"
            if color and (split == "val" or i == 6):
                continue
            im = Image.fromarray(rng.integers(0, 42, (h, w, 3), dtype=np.uint8))
            draw = ImageDraw.Draw(im)
            labels = []
            for obj in objects:
                box = [value+int(color)*2 for value in obj["xyxy"]]
                k = CLASSES.index(obj["category"])
                fill = ((217,85,90), (42,175,170), (70,125,210), (180,180,45))[k] if color else (165,)*3
                if k == 0:
                    draw.ellipse(box, fill=fill)
                elif k == 1:
                    draw.rectangle(box, fill=fill)
                elif k == 2:
                    draw.rounded_rectangle(box, radius=6, outline=fill, width=4)
                else:
                    draw.rectangle(box, outline=fill, width=2)
                    for t in range(box[0], box[2], 5):
                        draw.line([t, box[1], t, box[3]], fill=fill)
                labels.append(dict(obj, xyxy=box))
            image_name = f"{name}-{side}.png"
            im.save(root / image_name)
            row[side] = dict(image=image_name, objects=labels[::-1] if color else labels)
        rows.append(row)
    path = root / (split + ".jsonl")
    path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(output):
    if not __debug__:
        raise RuntimeError("assertions required for this test")
    output.mkdir(parents=True, exist_ok=False)
    data = output / "simulated"
    data.mkdir()
    train = generate(data, "train", 16, 314)
    val = generate(data, "val", 8, 159)
    configs = [Config(a, CLASSES, size=128, epochs=4, batch=4, seed=17, lr=.0005,
                      synthetic=True) for a in ("A0", "M1", "M3")]
    summaries = {}
    for cfg in configs:
        dst = output / cfg.arm
        resume = cfg.arm == "M3"
        if resume:
            fit(cfg, train, val, dst, pause_after=2)
            assert len(read(dst/"history.json")) == 2 and (dst/"last.pt").exists()
        summary = fit(cfg, train, val, dst, resume=resume)
        summaries[cfg.arm] = summary
        assert summary["updates"] == 16 and summary["predictions_equal_after_reload"]
        assert summary["primary"]["frames"] == 8 and summary["diagnostic_only"]["predictions"] > 0
        for sub, key in (("", "primary"), ("score0", "diagnostic_only")):
            folder = dst/summary["evaluation"]/sub
            gt, pred = read(folder/"coco_gt.json"), read(folder/"predictions.json")
            recomputed = coco_metrics(gt, pred)
            assert all(summary[key][k] == v for k, v in recomputed.items())
        print(cfg.arm, "mAP", summary["primary"]["mAP"],
              "score0 diagnostic", summary["diagnostic_only"]["mAP"], flush=True)

    assert len({s["initial"] for s in summaries.values()}) == 1
    assert len({s["state_sha256"] for s in summaries.values()}) == 3
    assert summaries["M1"]["teacher_start"] == summaries["M3"]["teacher_start"]
    assert summaries["M1"]["teacher_start"] == summaries["M1"]["teacher_end"]
    assert summaries["M3"]["teacher_start"] != summaries["M3"]["teacher_end"]
    assert summaries["A0"]["teacher_start"] is None
    with tempfile.TemporaryDirectory(prefix="litter-check-") as work:
        check = Path(work)/"continuous"
        other = fit(configs[-1], train, val, check)
        for key in ("state_sha256", "teacher_end", "primary", "diagnostic_only"):
            assert summaries["M3"][key] == other[key], key
        assert read(check/"history.json") == read(output/"M3"/"history.json")
    perfect = [dict(image_id=a["image_id"], category_id=a["category_id"],
                    bbox=a["bbox"], score=1.) for a in gt["annotations"]]
    oracle_ap = coco_metrics(gt, perfect)["mAP"]
    blank_ap = coco_metrics(gt, [])["mAP"]
    assert abs(oracle_ap-1.) < 1e-9 and blank_ap == 0
    write_json(output/"report.json", dict(synthetic_only=True, device="cpu", train_frames=16,
               val_frames=8, m3_resume_equal=True, saved_predictions_rescored=True,
               oracle_mAP=oracle_ap, no_predictions_mAP=blank_ap, arms=summaries,
               versions={p: importlib.metadata.version(p) for p in
                         ("torch", "mmdet", "mmcv", "mmengine", "pycocotools")}))
    print("PASS", output/"report.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    MMLogger.get_current_instance().setLevel(logging.WARNING)
    run(parser.parse_args().out)
