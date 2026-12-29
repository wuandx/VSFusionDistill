"""Wave 7C (Verification 2b): RGBS50 7-class A0-SonarAug-s11 on local WSL RTX 5060 Ti.

Strict single-variable contrast against existing runs/rgbs50-c2kd/A0-s11:
  - Identical frozen manifests (DataSet/sources/rgbs50/{train,val}.jsonl, FREEZE verified)
  - Identical initial weights (runs/rgbs50-c2kd/init/sonar11.pt, SHA-256 verified against A0-s11)
  - Identical hyperparameters (Config('A0', classes, 640, 20, 8, 11, 0.00125, bgr255, flip=True, bf16=True, workers=4))
  - Identical GPU (local RTX 5060 Ti), RGBS50_WORKER_CAP=2, CPU MMCV NMS
  - ONLY change: deterministic Wave 2 SonarAug (p=0.5) applied to training sonar BGR images before letterbox;
    Val6518 images remain strictly unaugmented.
  - NEVER reads Test6382; NEVER transmits RGBS50 files to 5090; NEVER modifies existing A0-s11 or queue.json.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import logging
import os
import sys
import time
import traceback
from hashlib import blake2b, sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from mmengine.logging import MMLogger

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))

from marine_debris_c2kd import data as md_data
from marine_debris_c2kd import train as md_train
from marine_debris_c2kd.data import LitterPairs, Sample, View
from marine_debris_c2kd.evaluation import load_detector, write_json
from marine_debris_c2kd.model import LitterDetector
from marine_debris_c2kd.train import Config, file_sha, fit, model_sha
from run_uxo_wave2_sonaraug import apply_sonar_appearance_aug

DATA = ROOT / "DataSet/sources/rgbs50"
OUT_ROOT = ROOT / "runs/rgbs50-c2kd"
RUN_NAME = "A0-SonarAug-s11"
RUN_DIR = OUT_ROOT / RUN_NAME
QUEUE_PATH = OUT_ROOT / "wave7c_queue.json"
FREEZE_SHA = "0780044b00f1c018f074630a765b64b40ecfd71b142de0ba15c374bb8192ef19"
INIT_PATH = OUT_ROOT / "init/sonar11.pt"


def det_aug_seed(seed: int, epoch: int, sample_id: str) -> int:
    digest = blake2b(f"sonar-aug:{seed}:{epoch}:{sample_id}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


class SonarAugLitterPairs(LitterPairs):
    """LitterPairs with deterministic Wave 2 SonarAug on training sonar frames only."""

    def _view_aug(self, entry, flip: bool, apply_aug: bool, sample_id: str) -> View:
        path = self.root / entry["image"]
        if self.input_format != "bgr255":
            return super()._view(entry, flip)
        buf = path.read_bytes()
        if "sha256" in entry and sha256(buf).hexdigest() != entry["sha256"]:
            raise ValueError(f"image changed: {path}")
        image = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"could not decode {path}")
        if apply_aug:
            aug_seed = det_aug_seed(int(self.flip_seed), int(self.epoch), sample_id)
            image = apply_sonar_appearance_aug(image, aug_seed)
        h, w = image.shape[:2]
        ratio = self.size / max(w, h)
        nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
        pixels = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[:nh, :nw] = pixels[:, ::-1] if flip else pixels
        tensor = torch.from_numpy(canvas).permute(2, 0, 1).float()
        boxes, labels, ids = [], [], []
        for obj in entry["objects"]:
            x1, y1, x2, y2 = obj["xyxy"]
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                raise ValueError("invalid xyxy")
            x1, x2 = x1 * nw / w, x2 * nw / w
            if flip:
                x1, x2 = nw - x2, nw - x1
            boxes.append((x1, y1 * nh / h, x2, y2 * nh / h))
            labels.append(self.classes.index(obj["category"]))
            key = obj.get("pair_id")
            if key is not None and (not isinstance(key, str) or not key.strip() or key in ids):
                raise ValueError("pair_id must be unique per view, or null")
            ids.append(key)
        return View(
            tensor,
            torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            torch.tensor(labels, dtype=torch.long),
            tuple(ids),
            (w, h),
            (nw, nh),
        )

    def __getitem__(self, index: int) -> Sample:
        row = self.rows[index]
        is_train = self.flip_seed is not None
        flip = False
        if is_train:
            key = f"{self.flip_seed}:{self.epoch}:{row['sample_id']}".encode()
            flip = blake2b(key, digest_size=8).digest()[0] < 128
        s = self._view_aug(row["sonar"], flip, apply_aug=is_train, sample_id=row["sample_id"])
        v = None if self.sonar_only or row.get("optical") is None else self._view(row["optical"], flip)
        return Sample(row["sample_id"], row["recording"], s, v)


def verify_inputs() -> tuple[str, ...]:
    if file_sha(DATA / "freeze.json") != FREEZE_SHA:
        raise ValueError("RGBS50 freeze.json SHA-256 mismatch")
    info = json.loads((DATA / "freeze.json").read_text(encoding="utf-8"))
    for name in ("train", "val"):
        if file_sha(DATA / f"{name}.jsonl") != info["files"][name]["sha256"]:
            raise ValueError(f"RGBS50 {name}.jsonl SHA-256 mismatch")
    if not INIT_PATH.is_file():
        raise FileNotFoundError(INIT_PATH)
    a0_sum = json.loads((OUT_ROOT / "A0-s11/summary.json").read_text(encoding="utf-8"))
    init_net, _ = load_detector(INIT_PATH, "cpu")
    init_hash = model_sha(init_net)
    assert init_hash == a0_sum["initial"], f"sonar11.pt mismatch: {init_hash} vs {a0_sum['initial']}"
    del init_net
    return tuple(info["classes"])


def run_selftest(classes: tuple[str, ...]) -> None:
    ds_tr_aug = SonarAugLitterPairs(DATA / "train.jsonl", classes, 640, sonar_only=True, input_format="bgr255", flip_seed=11)
    ds_tr_raw = LitterPairs(DATA / "train.jsonl", classes, 640, sonar_only=True, input_format="bgr255", flip_seed=11)
    ds_va_aug = SonarAugLitterPairs(DATA / "val.jsonl", classes, 640, sonar_only=True, input_format="bgr255", flip_seed=None)
    ds_va_raw = LitterPairs(DATA / "val.jsonl", classes, 640, sonar_only=True, input_format="bgr255", flip_seed=None)

    # 1) Val strictly unaugmented (bitwise identical)
    val_max_diff = 0.0
    for i in range(16):
        s1, s2 = ds_va_aug[i], ds_va_raw[i]
        val_max_diff = max(val_max_diff, float((s1.sonar.image - s2.sonar.image).abs().max().item()))
        assert torch.equal(s1.sonar.boxes, s2.sonar.boxes)
        assert torch.equal(s1.sonar.labels, s2.sonar.labels)
    assert val_max_diff == 0.0, f"Val perturbed: {val_max_diff}"

    # 2) Train deterministic, ~50% triggered, boxes/labels unchanged
    changed = 0
    max_det_diff = 0.0
    for i in range(64):
        s_a1 = ds_tr_aug[i]
        s_a2 = ds_tr_aug[i]
        s_r = ds_tr_raw[i]
        max_det_diff = max(max_det_diff, float((s_a1.sonar.image - s_a2.sonar.image).abs().max().item()))
        assert torch.equal(s_a1.sonar.boxes, s_r.sonar.boxes)
        assert torch.equal(s_a1.sonar.labels, s_r.sonar.labels)
        if float((s_a1.sonar.image - s_r.sonar.image).abs().max().item()) > 0.0:
            changed += 1
    assert max_det_diff == 0.0, f"Non-deterministic train aug: {max_det_diff}"
    assert 15 <= changed <= 50, f"Unexpected trigger count: {changed}/64"

    # 3) 1-step CUDA forward/backward finite check
    net, _ = load_detector(INIT_PATH, "cuda:0")
    net.bf16 = True
    net.train()
    batch = [ds_tr_aug[i] for i in range(4)]
    from marine_debris_c2kd.model import objective
    loss, _, log = objective("A0", net, None, batch, 0.0)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    del net
    torch.cuda.empty_cache()

    report = {
        "passed": True,
        "run_name": RUN_NAME,
        "freeze_sha256": FREEZE_SHA,
        "init_sha256_matches_a0_s11": True,
        "train_triggered_of_64": changed,
        "train_determinism_max_diff": max_det_diff,
        "val_unaugmented_max_diff": val_max_diff,
        "step0_loss": float(loss.detach().cpu().item()),
        "test_content_read": False,
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    write_json(RUN_DIR / "selftest.json", report)
    print("WAVE7C SELFTEST PASSED:", json.dumps(report, indent=2), flush=True)


def run_train(classes: tuple[str, ...]) -> None:
    if not (RUN_DIR / "selftest.json").is_file():
        run_selftest(classes)

    os.environ.setdefault("RGBS50_WORKER_CAP", "2")
    # Hook LitterPairs -> SonarAugLitterPairs inside marine_debris_c2kd.train
    md_train.LitterPairs = SonarAugLitterPairs
    md_data.LitterPairs = SonarAugLitterPairs

    def record(status: str, **kw):
        write_json(
            QUEUE_PATH,
            dict(
                status=status,
                pid=os.getpid(),
                time=time.time(),
                freeze=FREEZE_SHA,
                current=RUN_NAME if status == "running" else None,
                run_name=RUN_NAME,
                test_content_read=False,
                **kw,
            ),
        )

    cfg = Config(
        "A0",
        classes,
        640,
        20,
        8,
        11,
        0.00125,
        input_format="bgr255",
        flip=True,
        bf16=True,
        workers=4,
    )
    record("running")
    try:
        log_path = OUT_ROOT / f"{RUN_NAME}.log"
        with log_path.open("a", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            if not (RUN_DIR / "summary.json").exists():
                print("Loader worker cap:", os.getenv("RGBS50_WORKER_CAP", "default"), flush=True)
                print("Augmentation: Wave 2 SonarAug (p=0.5) on training sonar frames only", flush=True)
                fit(
                    cfg,
                    DATA / "train.jsonl",
                    DATA / "val.jsonl",
                    RUN_DIR,
                    optical=None,
                    initial=INIT_PATH,
                    device="cuda:0",
                    resume=RUN_DIR.exists(),
                    role="sonar",
                    eval_batch=8,
                    live=True,
                )
        result = json.loads((RUN_DIR / "summary.json").read_text(encoding="utf-8"))
        a0_sum = json.loads((OUT_ROOT / "A0-s11/summary.json").read_text(encoding="utf-8"))
        assert result["updates"] == 47560, f"Unexpected updates: {result['updates']}"
        assert file_sha(RUN_DIR / "sonar.pt") == result["export_sha256"]
        assert result["initial"] == a0_sum["initial"]
        delta_map_pp = 100.0 * (result["primary"]["mAP"] - a0_sum["primary"]["mAP"])
        delta_ap50_pp = 100.0 * (result["primary"]["AP50"] - a0_sum["primary"]["AP50"])
        record(
            "completed",
            mAP=result["primary"]["mAP"],
            AP50=result["primary"]["AP50"],
            a0_s11_mAP=a0_sum["primary"]["mAP"],
            a0_s11_AP50=a0_sum["primary"]["AP50"],
            delta_mAP_pp=delta_map_pp,
            delta_AP50_pp=delta_ap50_pp,
        )
    except BaseException:
        record("failed", error=traceback.format_exc())
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest-only", action="store_true")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()

    cv2.setNumThreads(1)
    LitterDetector.cpu_nms = True
    MMLogger.get_current_instance().setLevel(logging.WARNING)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with (OUT_ROOT / "wave7c.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        classes = verify_inputs()
        if args.selftest_only:
            run_selftest(classes)
        elif args.train:
            run_train(classes)
        else:
            parser.error("Specify --selftest-only or --train")


if __name__ == "__main__":
    main()
