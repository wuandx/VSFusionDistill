"""Fit a category-blind position mapping from training-only weak region matches."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def centers(boxes, meta):
    xywh = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return (xywh[:, :2] + 0.5 * xywh[:, 2:]) / [meta["width"], meta["height"]]


def design(x):
    return np.column_stack([x, np.ones(len(x))])


def paired_regions(root, split):
    views = {}
    for view in ("sonar", "camera"):
        labels = read(root / f"{view}-{split}.json")
        meta = {r["id"]: r for r in labels["images"]}
        rows = defaultdict(list)
        for a in labels["annotations"]:
            rows[a["image_id"]].append(a)
        views[view] = (meta, rows)
    sonar_meta, sonar = views["sonar"]
    camera_meta, camera = views["camera"]
    pairs = []
    for iid, im in sonar_meta.items():
        assert im["sample"] == camera_meta[iid]["sample"]
        cam_rows = camera[iid]
        cats = np.array([a["category_id"] for a in cam_rows], dtype=int)
        cam_counts = Counter(cats.tolist())
        son_counts = Counter(a["category_id"] for a in sonar[iid])
        camera_xy = centers([a["bbox"] for a in cam_rows], camera_meta[iid])
        for a in sonar[iid]:
            cid = a["category_id"]
            if son_counts[cid] == cam_counts[cid] == 1:
                pairs.append(dict(iid=iid, sample=im["sample"], block=im["block"], cid=cid,
                                  x=centers([a["bbox"]], im)[0], y=camera_xy[cats == cid][0],
                                  cameras=camera_xy, categories=cats))
    return pairs


def fit(train):
    matrix, _, rank, _ = np.linalg.lstsq(design([r["x"] for r in train]), [r["y"] for r in train], rcond=None)
    if rank != 3:
        raise ValueError("Training region centers do not span an affine plane")
    return matrix


def errors(rows, matrix):
    projected = design([r["x"] for r in rows]) @ matrix
    return np.linalg.norm(projected - np.array([r["y"] for r in rows]), axis=1)


def association(rows, projected, radius, donor_rows=None):
    result = Counter(pairs=0, accepted=0, accepted_same_class=0)
    for r, xy in zip(rows, projected):
        if len(set(r["categories"])) < 2:
            continue
        if donor_rows is None:
            positions, cats = r["cameras"], r["categories"]
        else:
            positions, cats = donor_rows[r["iid"]]
        result["pairs"] += 1
        if not len(cats):
            continue
        d = np.linalg.norm(positions - xy, axis=1)
        j = int(np.argmin(d))
        if d[j] <= radius:
            result["accepted"] += 1
            result["accepted_same_class"] += int(cats[j] == r["cid"])
    return dict(result)


def calibrate(data):
    train = paired_regions(data, "train")
    blocks = sorted(set(r["block"] for r in train),
                    key=lambda k: hashlib.sha256(k.encode("utf8")).hexdigest())
    folds = {name: i % 5 for i, name in enumerate(blocks)}
    xy = np.empty((len(train), 2), dtype=float)
    for fold in range(5):
        take = np.array([folds[r["block"]] == fold for r in train])
        fit_rows = [r for r, val in zip(train, take) if not val]
        xy[take] = design([r["x"] for r, val in zip(train, take) if val]) @ fit(fit_rows)
    distances = np.linalg.norm(xy - np.array([r["y"] for r in train]), axis=1)
    radius = float(np.quantile(distances, 0.9))
    return dict(matrix=fit(train).tolist(), radius=radius, train_pairs=len(train),
                train_frames=len(set(r["iid"] for r in train)), train_blocks=len(blocks),
                oof_median_distance=float(np.median(distances)), folds=folds,
                train_multiclass_oof=association(train, xy, radius))


def validate_geometry(data, result, mapping):
    rows = paired_regions(data, "val")
    xy = design([r["x"] for r in rows]) @ np.array(result["matrix"])
    camera = read(data / "camera-val.json")
    meta = {im["id"]: im for im in camera["images"]}
    by_image = defaultdict(list)
    for a in camera["annotations"]:
        by_image[a["image_id"]].append(a)
    donor_rows = {}
    for iid, donor in mapping.items():
        annotations = by_image[donor]
        donor_rows[iid] = (centers([a["bbox"] for a in annotations], meta[donor]),
                           [a["category_id"] for a in annotations])
    return dict(val_unique_pairs=len(rows), val_multiclass=association(rows, xy, result["radius"]),
                val_shuffled_multiclass=association(rows, xy, result["radius"], donor_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--donors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    calibration = calibrate(args.data)
    mapping = {int(i): v for i, v in read(args.donors)["image_id_to_rgb_donor"].items()}
    calibration["development"] = validate_geometry(args.data, calibration, mapping)
    calibration["training_label_sha256"] = {v: hashlib.sha256((args.data / f"{v}-train.json").read_bytes()).hexdigest()
                                           for v in ("sonar", "camera")}
    args.out.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
