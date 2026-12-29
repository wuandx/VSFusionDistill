"""Wave 2 (UXO SonarAug-KD):
  - b0-sonaraug:    Pure sonar B0 + generic acoustic appearance perturbations (p=0.5)
  - c1-zs-sonaraug: Same sonar perturbations + frozen clear-water Tcam C1-zs KD

Strict deterministic Train1445 / Val1531, 9050 updates, seed 0..2 pilot (expand to 3..7 if gate passes).
Never touches Test1449.
"""
from __future__ import annotations

import os
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))

import run_da_cmold_phase1 as P
import run_uxo_sonar_regime_kd as rkd
import run_uxo_sonar_regime_shift as regime


def apply_sonar_appearance_aug(bgr: np.ndarray, seed_int: int) -> np.ndarray:
    """Generic acoustic imaging perturbations (master plan §3.2):
      With p=0.5, sample 1-2 of:
        1. Additive gray-fog reverberation background
        2. Local multipath stripe / sidelobe interference
        3. Acoustic contrast (gamma) & multiplicative speckle attenuation
    """
    rng = np.random.default_rng(seed_int)
    if rng.random() >= 0.5:
        return bgr

    img = bgr.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    k = int(rng.integers(1, 3))
    ops = rng.choice(3, size=k, replace=False)

    for op in ops:
        if op == 0:
            # 1. Additive gray-fog reverberation background
            gamma = float(rng.uniform(0.15, 0.55))
            mu_fog = float(rng.uniform(0.35, 0.65))
            sigma = float(rng.uniform(0.01, 0.04))
            noise = rng.normal(0.0, sigma, size=(h, w, 1)).astype(np.float32)
            img = (1.0 - gamma) * img + gamma * mu_fog + noise
        elif op == 1:
            # 2. Local multipath stripe / sidelobe interference
            amp = float(rng.uniform(0.05, 0.25))
            freq = float(rng.uniform(1.5, 5.0))
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            if rng.random() < 0.5:
                coord = np.linspace(0.0, 2.0 * np.pi * freq, h, dtype=np.float32)[:, None]
                stripe = 0.5 * (1.0 + np.sin(coord + phase))
                band_c = float(rng.uniform(0.2, 0.8))
                y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
                env = np.exp(-0.5 * ((y - band_c) / 0.22) ** 2)
                pat = (amp * stripe * env)[:, :, None]
            else:
                coord = np.linspace(0.0, 2.0 * np.pi * freq, w, dtype=np.float32)[None, :]
                stripe = 0.5 * (1.0 + np.sin(coord + phase))
                band_c = float(rng.uniform(0.2, 0.8))
                x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
                env = np.exp(-0.5 * ((x - band_c) / 0.22) ** 2)
                pat = (amp * stripe * env)[:, :, None]
            img = img + pat
        else:
            # 3. Acoustic contrast (gamma) + multiplicative speckle noise
            gamma_c = float(rng.uniform(0.6, 1.8))
            img = np.power(np.clip(img, 0.0, 1.0), gamma_c)
            speckle_std = float(rng.uniform(0.05, 0.18))
            speckle = rng.normal(1.0, speckle_std, size=(h, w, 1)).astype(np.float32)
            img = img * np.clip(speckle, 0.4, 1.8)

    return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)


class SonarAugDataset(P.SingleModalityDataset):
    """SingleModalityDataset with deterministic sonar appearance perturbation during training."""

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.modality == "sonar" and self.train:
            rec = self.records[idx]
            sid = rec["sample_id"]
            orig_cache = self.img_cache
            raw_bgr = P.read_bgr_cached(rec["sonar_path"], orig_cache)
            aug_seed = P.det_int(f"sonar-aug:{self.seed}:{self.epoch}:{sid}")
            aug_bgr = apply_sonar_appearance_aug(raw_bgr, aug_seed)
            ok, buf = cv2.imencode(".png", aug_bgr)
            assert ok, "cv2.imencode failed"
            local_cache = {rec["sonar_path"]: buf.tobytes()}
            self.img_cache = local_cache
            try:
                return super().__getitem__(idx)
            finally:
                self.img_cache = orig_cache
        return super().__getitem__(idx)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--jobs", type=str, required=True, help="Comma-separated arm:seed pairs (b0-sonaraug:0,c1-zs-sonaraug:0,...)")
    args = parser.parse_args()

    os.environ["UXO_DETERMINISTIC"] = "1"
    inputs = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    regime.COCO_S_CKPT = ROOT / "runs/recording-repartition-5890/assets/yolox_s_coco.pth"

    run_root = ROOT / "runs/uxo-sonar-regime-fusion-lite"
    wave2_root = run_root / "wave2"
    wave2_root.mkdir(parents=True, exist_ok=True)

    rkd.ROOT = ROOT
    rkd.R0 = regime
    rkd.TCAM_CKPT = run_root / "inputs/tcam.pth"
    rkd.OUT_ROOT = wave2_root
    rkd.CACHE_PATH = wave2_root / "teacher-cache/tcam-ranked-train1445.pt"
    rkd.CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not rkd.CACHE_PATH.is_file():
        rkd.cmd_teacher_cache(Namespace())

    # Hook SingleModalityDataset -> SonarAugDataset for training
    P.SingleModalityDataset = SonarAugDataset
    import torch.utils.data
    _orig_dl = torch.utils.data.DataLoader
    def _safe_dl(*args, **kwargs):
        kwargs["num_workers"] = 0
        kwargs["pin_memory"] = False
        return _orig_dl(*args, **kwargs)
    rkd.DataLoader = _safe_dl
    regime.DataLoader = _safe_dl
    P.DataLoader = _safe_dl

    for job in args.jobs.split(","):
        job = job.strip()
        if not job:
            continue
        arm, seed_s = job.split(":")
        seed = int(seed_s)
        out_dir = wave2_root / arm / f"seed{seed}"
        if (out_dir / "status.json").is_file():
            print(f"PHASE completed {arm}-seed{seed}", flush=True)
            continue
        print(f"PHASE training {arm}-seed{seed}", flush=True)
        if arm == "b0-sonaraug":
            regime.train_arm(
                modality="sonar",
                arch="s",
                out_dir=out_dir,
                seed=seed,
                total_steps=9050,
                batch_size=8,
                use_flip=True,
                use_deg_aug=False,
                eval_every_epochs=10,
            )
        elif arm == "c1-zs-sonaraug":
            rkd.train_arm_kd(
                kd_form="zs",
                out_dir=out_dir,
                seed=seed,
                total_steps=9050,
                batch_size=8,
                use_flip=True,
                eval_every_epochs=10,
            )
        elif arm == "c1-orig-sonaraug":
            rkd.train_arm_kd(
                kd_form="orig",
                out_dir=out_dir,
                seed=seed,
                total_steps=9050,
                batch_size=8,
                use_flip=True,
                eval_every_epochs=10,
            )
        else:
            raise ValueError(f"Unknown arm {arm!r}")
        print(f"PHASE completed {arm}-seed{seed}", flush=True)


if __name__ == "__main__":
    main()
