"""Paired litter annotations. No implicit pairing by box order or class."""
from dataclasses import dataclass
from hashlib import blake2b, sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


@dataclass
class View:
    image: torch.Tensor  # float32 CHW, letterboxed
    boxes: torch.Tensor  # xyxy pixels on the input canvas
    labels: torch.Tensor
    ids: tuple[str | None, ...]
    original_wh: tuple[int, int] | None = None
    resized_wh: tuple[int, int] | None = None


@dataclass
class Sample:
    sample_id: str
    recording: str
    sonar: View
    optical: View | None


class LitterPairs(Dataset):
    """One JSON line per sample, pre-split by recording. Each view is fully labeled."""
    def __init__(self, manifest, classes, size=640, sonar_only=False, *,
                 input_format="rgb01", flip_seed=None, epoch=0):
        path = Path(manifest)
        self.root = path.parent
        self.classes = tuple(classes)
        if len(set(classes)) != len(classes) or not all(isinstance(c, str) and c for c in classes):
            raise ValueError("classes must be unique names")
        if not classes or size < 64 or size % 32:
            raise ValueError("need classes and a canvas divisible by 32, size >=64")
        self.size, self.sonar_only = size, sonar_only
        if input_format not in ("rgb01", "bgr255"):
            raise ValueError("unsupported input format")
        self.input_format = input_format
        self.flip_seed, self.epoch = flip_seed, epoch
        self.rows = [json.loads(x) for x in path.read_text(encoding="utf-8-sig").splitlines()
                     if x.strip()]
        seen = set()
        for r in self.rows:
            if not all(isinstance(r[k], str) and r[k] for k in ("sample_id", "recording")):
                raise ValueError("missing sample_id or recording")
            if r["sample_id"] in seen:
                raise ValueError("duplicate sample_id")
            seen.add(r["sample_id"])

    def __len__(self):
        return len(self.rows)

    def _view(self, entry, flip):
        path = self.root / entry["image"]
        if self.input_format == "bgr255":
            import cv2
            buf = path.read_bytes()
            if "sha256" in entry and sha256(buf).hexdigest() != entry["sha256"]:
                raise ValueError(f"image changed: {path}")
            image = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"could not decode {path}")
            h, w = image.shape[:2]
            ratio = self.size / max(w, h)
            nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
            pixels = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        else:
            with Image.open(path) as src:
                w, h = src.size
                ratio = self.size / max(w, h)
                nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
                pixels = np.asarray(src.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR))
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[:nh, :nw] = pixels[:, ::-1] if flip else pixels
        image = torch.from_numpy(canvas).permute(2, 0, 1).float()
        if self.input_format == "rgb01":
            image.div_(255)
        boxes, labels, ids = [], [], []
        for obj in entry["objects"]:
            x1, y1, x2, y2 = obj["xyxy"]
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                raise ValueError("invalid xyxy")
            x1, x2 = x1*nw/w, x2*nw/w
            if flip:
                x1, x2 = nw-x2, nw-x1
            boxes.append((x1, y1*nh/h, x2, y2*nh/h))
            labels.append(self.classes.index(obj["category"]))
            key = obj.get("pair_id")
            if key is not None and (not isinstance(key, str) or not key.strip() or key in ids):
                raise ValueError("pair_id must be unique per view, or null")
            ids.append(key)
        return View(image, torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                    torch.tensor(labels, dtype=torch.long), tuple(ids), (w, h), (nw, nh))

    def __getitem__(self, index):
        row = self.rows[index]
        flip = False
        if self.flip_seed is not None:
            key = f"{self.flip_seed}:{self.epoch}:{row['sample_id']}".encode()
            flip = blake2b(key, digest_size=8).digest()[0] < 128
        s = self._view(row["sonar"], flip)
        v = None if self.sonar_only or row.get("optical") is None else self._view(row["optical"], flip)
        if v is not None:
            known = {i: y for i, y in zip(s.ids, s.labels.tolist()) if i is not None}
            for i, y in zip(v.ids, v.labels.tolist()):
                if i in known and known[i] != y:
                    raise ValueError(f"inconsistent class for pair {i} in {row['sample_id']}")
        return Sample(row["sample_id"], row["recording"], s, v)


def collate(samples):
    """Pass as DataLoader(collate_fn=collate) to allow variable numbers of objects."""
    return list(samples)
