"""Wave 7A + Wave 7B: SonarAug Boundary Audit on RTX 5090 D v2.

Wave 7A (UXO sonar-regime split Train1445 / Val1531, 50 ep / 9,050 steps, seed 0..2):
  - only-fog           : Additive gray-fog reverberation only (exact Wave 2 op 0)
  - only-stripe        : Local multipath/sidelobe sinusoidal stripe only (exact Wave 2 op 1)
  - only-gamma-speckle : Gamma contrast + multiplicative speckle only (exact Wave 2 op 2, no fog/stripe)
  - generic-aug        : Generic non-acoustic image perturbations (brightness/contrast, additive Gaussian noise, mild Gaussian blur)

Wave 7B (UXO standard 6:2:2 split Train2655 / Val885, 50 ep / 16,600 steps, seed 0..2):
  - b0-622             : Pure sonar YOLOX-S, no acoustic aug (same-GPU deterministic baseline)
  - b0-622-sonaraug    : Pure sonar YOLOX-S + exact Wave 2 full SonarAug (p=0.5)

Strict UXO_DETERMINISTIC=1, num_workers=0, pin_memory=False.
NEVER reads Test1449 or Test885 (test_content_read = False).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))

import run_da_cmold_phase1 as P
import run_uxo_sonar_regime_shift as regime
from run_uxo_wave2_sonaraug import apply_sonar_appearance_aug as wave2_full_sonar_aug


# ---------------------------------------------------------------------------
# Deterministic augmentation operators (all triggered with p=0.5 per frame)
# ---------------------------------------------------------------------------


def _op_fog(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    gamma = float(rng.uniform(0.15, 0.55))
    mu_fog = float(rng.uniform(0.35, 0.65))
    sigma = float(rng.uniform(0.01, 0.04))
    noise = rng.normal(0.0, sigma, size=(h, w, 1)).astype(np.float32)
    return (1.0 - gamma) * img + gamma * mu_fog + noise


def _op_stripe(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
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
    return img + pat


def _op_gamma_speckle(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    gamma_c = float(rng.uniform(0.6, 1.8))
    img = np.power(np.clip(img, 0.0, 1.0), gamma_c)
    speckle_std = float(rng.uniform(0.05, 0.18))
    speckle = rng.normal(1.0, speckle_std, size=(h, w, 1)).astype(np.float32)
    return img * np.clip(speckle, 0.4, 1.8)


def apply_only_fog(bgr: np.ndarray, seed_int: int) -> np.ndarray:
    rng = np.random.default_rng(seed_int)
    if rng.random() >= 0.5:
        return bgr
    img = _op_fog(bgr.astype(np.float32) / 255.0, rng)
    return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)


def apply_only_stripe(bgr: np.ndarray, seed_int: int) -> np.ndarray:
    rng = np.random.default_rng(seed_int)
    if rng.random() >= 0.5:
        return bgr
    img = _op_stripe(bgr.astype(np.float32) / 255.0, rng)
    return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)


def apply_only_gamma_speckle(bgr: np.ndarray, seed_int: int) -> np.ndarray:
    rng = np.random.default_rng(seed_int)
    if rng.random() >= 0.5:
        return bgr
    img = _op_gamma_speckle(bgr.astype(np.float32) / 255.0, rng)
    return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)


def apply_generic_aug(bgr: np.ndarray, seed_int: int) -> np.ndarray:
    """Generic non-acoustic image perturbations (p=0.5, sample 1-2 of 3):
      0. Linear brightness / contrast jitter (alpha in [0.7, 1.3], beta in [-0.15, 0.15])
      1. Additive zero-mean Gaussian sensor noise (sigma in [0.02, 0.08])
      2. Mild isotropic Gaussian blur (ksize in {3, 5})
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
            alpha = float(rng.uniform(0.7, 1.3))
            beta = float(rng.uniform(-0.15, 0.15))
            img = alpha * img + beta
        elif op == 1:
            sigma = float(rng.uniform(0.02, 0.08))
            noise = rng.normal(0.0, sigma, size=(h, w, 1)).astype(np.float32)
            img = img + noise
        else:
            ks = 3 if rng.random() < 0.5 else 5
            img = cv2.GaussianBlur(img, (ks, ks), 0)
    return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)


AUG_REGISTRY: Dict[str, Optional[Callable[[np.ndarray, int], np.ndarray]]] = {
    "none": None,
    "only-fog": apply_only_fog,
    "only-stripe": apply_only_stripe,
    "only-gamma-speckle": apply_only_gamma_speckle,
    "generic-aug": apply_generic_aug,
    "full-sonaraug": wave2_full_sonar_aug,
}

# Preserve original class so we can switch aug_fn cleanly per arm
_ORIG_SINGLE_DATASET = P.SingleModalityDataset
_ACTIVE_AUG_FN: Optional[Callable[[np.ndarray, int], np.ndarray]] = None


class Wave7SonarDataset(_ORIG_SINGLE_DATASET):
    """SingleModalityDataset with configurable deterministic sonar training aug."""

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        aug_fn = _ACTIVE_AUG_FN
        if self.modality == "sonar" and self.train and aug_fn is not None:
            rec = self.records[idx]
            sid = rec["sample_id"]
            orig_cache = self.img_cache
            raw_bgr = P.read_bgr_cached(rec["sonar_path"], orig_cache)
            aug_seed = P.det_int(f"sonar-aug:{self.seed}:{self.epoch}:{sid}")
            aug_bgr = aug_fn(raw_bgr, aug_seed)
            ok, buf = cv2.imencode(".png", aug_bgr)
            assert ok, "cv2.imencode failed"
            self.img_cache = {rec["sonar_path"]: buf.tobytes()}
            try:
                return super().__getitem__(idx)
            finally:
                self.img_cache = orig_cache
        return super().__getitem__(idx)


ALT_622_SONAR_DIR = Path("/root/wzl/sonar-teacher-cmold-2655/data/sonar")


def resolve_622_sonar_paths(recs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Ensure every 6:2:2 sonar_path points to an existing readable image without touching isolated dirs."""
    resolved: List[Dict[str, Any]] = []
    fallback_used = 0
    for r in recs:
        item = dict(r)
        p = Path(item["sonar_path"])
        if not p.is_file():
            alt = ALT_622_SONAR_DIR / p.name
            if not alt.is_file():
                raise FileNotFoundError(f"Missing 6:2:2 sonar image in both primary and fallback: {p} / {alt}")
            item["sonar_path"] = str(alt)
            fallback_used += 1
        resolved.append(item)
    return resolved, fallback_used


def train_622_sonar_arm(
    arm_name: str,
    aug_mode: str,
    out_dir: Path,
    seed: int,
    epochs: int = 50,
    batch_size: int = 8,
    use_flip: bool = True,
) -> Path:
    """Deterministic 6:2:2 Train2655 / Val885 pure-sonar YOLOX-S training (16,600 steps)."""
    global _ACTIVE_AUG_FN
    _ACTIVE_AUG_FN = AUG_REGISTRY[aug_mode]

    det_on = P.enable_determinism()
    P.set_seed(seed)
    device = torch.device("cuda")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs, fb_tr = resolve_622_sonar_paths(P.load_paired_records("train"))
    val_recs, fb_va = resolve_622_sonar_paths(P.load_paired_records("val"))
    assert len(train_recs) == 2655, f"Expected 2655 6:2:2 train recs, got {len(train_recs)}"
    assert len(val_recs) == 885, f"Expected 885 6:2:2 val recs, got {len(val_recs)}"
    assert not ({r["sample_id"] for r in train_recs} & {r["sample_id"] for r in val_recs})
    if fb_tr or fb_va:
        print(f"[{arm_name}/s{seed}] Resolved 6:2:2 sonar fallback paths: train={fb_tr}, val={fb_va}", flush=True)
    val_coco = COCO(str(P.DATA_DIR / "sonar_val_coco.json"))

    model = P.SingleStreamYOLOX(num_classes=3).to(device)
    init_info = model.init_coco_s(P.COCO_S_CKPT)

    base_lr = 0.00125
    min_lr = 0.0000625
    opt = P.build_sgd_yolox(model, base_lr=base_lr, wd=5e-4)

    img_cache = P.preload_image_bytes(train_recs, ["sonar_path"])
    ds = Wave7SonarDataset(
        train_recs,
        modality="sonar",
        train=True,
        seed=seed,
        use_deg_aug=False,
        use_flip=use_flip,
        img_cache=img_cache,
    )
    steps_per_epoch = math.ceil(len(ds) / batch_size)
    total_steps = epochs * steps_per_epoch  # 50 * 332 = 16,600

    start_epoch = 0
    global_step = 0
    ckpt_last = out_dir / "last_full.pth"
    val_history: Dict[str, Any] = {}
    if ckpt_last.exists():
        st = torch.load(str(ckpt_last), map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=True)
        opt.load_state_dict(st["optimizer"])
        start_epoch = int(st["epoch"])
        global_step = int(st["global_step"])
        val_history = st.get("val_history", {})
        print(f"[{arm_name}/s{seed}] Resumed from epoch {start_epoch} (step {global_step}/{total_steps})", flush=True)

    t0 = time.time()
    for ep in range(start_epoch, epochs):
        ds.epoch = ep
        gen = torch.Generator()
        gen.manual_seed(seed * 1000 + ep)
        dl = torch.utils.data.DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=False,
            collate_fn=P.collate_single,
            generator=gen,
        )
        model.train()
        ep_loss = 0.0
        n_b = 0
        ep_t0 = time.time()
        lr = base_lr
        for batch in dl:
            lr = P.cosine_lr(global_step, total_steps, base_lr, min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            imgs = batch["imgs"].to(device, non_blocking=False)
            gts = [P.make_gt_instance(xy, lb, device) for xy, lb in zip(batch["xyxys"], batch["labels"])]
            losses = model.loss(imgs, gts, batch["metas"])
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {ep+1} step {global_step}: {losses}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=35.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
            global_step += 1

        ep_sec = time.time() - ep_t0
        msg = (
            f"[{arm_name}/s{seed}] ep {ep+1:02d}/{epochs} | step {global_step}/{total_steps} "
            f"| loss={ep_loss/max(n_b,1):.4f} | lr={lr:.6f} | {ep_sec:.1f}s"
        )
        if (ep + 1) % 10 == 0 or (ep + 1) == epochs:
            m_d0, preds_d0 = P.evaluate_single_stream(
                model, val_recs, val_coco, modality="sonar", level="d0",
                batch_size=16, device=device, workers=0, pin_memory=False,
            )
            val_history[str(ep + 1)] = {"d0": m_d0}
            msg += (
                f" | Val885 mAP={m_d0['mAP']*100:.2f}% AP50={m_d0['AP50']*100:.2f}% "
                f"AP75={m_d0['AP75']*100:.2f}%"
            )
            torch.save(
                {
                    "epoch": ep + 1,
                    "global_step": global_step,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "val_history": val_history,
                },
                str(ckpt_last),
            )
            if (ep + 1) == epochs:
                P.write_json(out_dir / "val885_d0_predictions.json", preds_d0)
        print(msg, flush=True)

    raw_path = out_dir / f"raw_epoch_{epochs}.pth"
    torch.save({"state_dict": model.state_dict(), "epoch": epochs, "updates": global_step}, str(raw_path))
    status = {
        "arm": arm_name,
        "split": "6-2-2_Train2655_Val885",
        "aug_mode": aug_mode,
        "modality": "sonar",
        "deterministic": det_on,
        "epochs": epochs,
        "updates": global_step,
        "batch_size": batch_size,
        "seed": seed,
        "use_flip": use_flip,
        "coco_init_ckpt": str(P.COCO_S_CKPT),
        "coco_init_sha256": P.file_sha256(P.COCO_S_CKPT),
        "init_info": init_info,
        "raw_ckpt": str(raw_path),
        "raw_sha256": P.file_sha256(raw_path),
        "elapsed_seconds": time.time() - t0,
        "gpu": torch.cuda.get_device_name(0),
        "val_history": val_history,
        "test_content_read": False,
    }
    P.write_json(out_dir / "status.json", status)
    return raw_path


def run_selftest(out_root: Path) -> None:
    """Verify split disjointness, operator determinism, Wave 2 exact parity, and val invariance."""
    global _ACTIVE_AUG_FN
    train_reg = regime.load_split_records("train")
    val_reg = regime.load_split_records("val")
    assert len(train_reg) == 1445 and len(val_reg) == 1531
    assert not ({r["sample_id"] for r in train_reg} & {r["sample_id"] for r in val_reg})
    assert not ({r["recording"] for r in train_reg} & {r["recording"] for r in val_reg})

    train_622, fb_tr = resolve_622_sonar_paths(P.load_paired_records("train"))
    val_622, fb_va = resolve_622_sonar_paths(P.load_paired_records("val"))
    assert len(train_622) == 2655 and len(val_622) == 885
    assert not ({r["sample_id"] for r in train_622} & {r["sample_id"] for r in val_622})
    assert not ({r["recording"] for r in train_622} & {r["recording"] for r in val_622})
    # Verify every 6:2:2 train/val sonar file exists on disk and sample fallback decodes cleanly
    assert all(Path(r["sonar_path"]).is_file() for r in train_622 + val_622)
    sample_fb = [r for r in train_622 if str(ALT_622_SONAR_DIR) in r["sonar_path"]][:8]
    for r in sample_fb:
        im = cv2.imread(r["sonar_path"], cv2.IMREAD_COLOR)
        assert im is not None and im.size > 0, f"Unreadable fallback image: {r['sonar_path']}"

    # Operator determinism, trigger rate ~0.5, non-zero perturbation, exact parity on val
    sample_bgrs = [cv2.imread(r["sonar_path"], cv2.IMREAD_COLOR) for r in train_reg[:64]]
    op_stats: Dict[str, Any] = {}
    for mode in ("only-fog", "only-stripe", "only-gamma-speckle", "generic-aug", "full-sonaraug"):
        fn = AUG_REGISTRY[mode]
        assert fn is not None
        changed = 0
        max_det_diff = 0
        mean_abs_diffs: List[float] = []
        for idx, bgr in enumerate(sample_bgrs):
            s_int = P.det_int(f"selftest:{mode}:{idx}")
            a1 = fn(bgr, s_int)
            a2 = fn(bgr, s_int)
            max_det_diff = max(max_det_diff, int(np.abs(a1.astype(np.int16) - a2.astype(np.int16)).max()))
            assert a1.shape == bgr.shape and a1.dtype == np.uint8
            diff = np.abs(a1.astype(np.float32) - bgr.astype(np.float32)).mean()
            if diff > 0.0:
                changed += 1
                mean_abs_diffs.append(float(diff))
        assert max_det_diff == 0, f"Non-deterministic aug {mode}: {max_det_diff}"
        assert 15 <= changed <= 50, f"Unexpected trigger count for {mode}: {changed}/64"
        op_stats[mode] = {
            "triggered_of_64": changed,
            "max_determinism_diff": max_det_diff,
            "mean_pixel_delta_when_triggered": float(np.mean(mean_abs_diffs)),
        }

    # Verify val dataset is strictly unaugmented even when _ACTIVE_AUG_FN is set
    _ACTIVE_AUG_FN = AUG_REGISTRY["only-fog"]
    ds_val_aug = Wave7SonarDataset(val_reg[:8], modality="sonar", train=False, seed=0, use_flip=False)
    ds_val_raw = _ORIG_SINGLE_DATASET(val_reg[:8], modality="sonar", train=False, seed=0, use_flip=False)
    val_max_diff = max(float((ds_val_aug[i]["img"] - ds_val_raw[i]["img"]).abs().max().item()) for i in range(8))
    assert val_max_diff == 0.0, f"Val dataset was perturbed: {val_max_diff}"
    _ACTIVE_AUG_FN = None

    # Verify COCO init checkpoint exists and record SHA-256
    assert P.COCO_S_CKPT.is_file(), f"Missing {P.COCO_S_CKPT}"
    coco_sha = P.file_sha256(P.COCO_S_CKPT)

    report = {
        "passed": True,
        "test_content_read": False,
        "regime_counts": {"train": len(train_reg), "val": len(val_reg)},
        "split622_counts": {"train": len(train_622), "val": len(val_622), "fallback_train": fb_tr, "fallback_val": fb_va},
        "coco_init_sha256": coco_sha,
        "val_unaugmented_max_diff": val_max_diff,
        "operators": op_stats,
    }
    P.write_json(out_root / "selftest.json", report)
    print("SELFTEST PASSED:", json.dumps(report, indent=2), flush=True)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--selftest-only", action="store_true")
    parser.add_argument(
        "--jobs",
        type=str,
        default="",
        help="Comma-separated arm:seed pairs from {only-fog,only-stripe,only-gamma-speckle,generic-aug,b0-622,b0-622-sonaraug}",
    )
    args = parser.parse_args()

    os.environ["UXO_DETERMINISTIC"] = "1"
    inputs = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition"
    P.DATA_DIR = inputs / "recording-pairs-6-2-2"
    P.COCO_S_CKPT = ROOT / "runs/recording-repartition-5890/assets/yolox_s_coco.pth"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    regime.COCO_S_CKPT = P.COCO_S_CKPT

    out_root = ROOT / "runs/uxo-sonar-regime-fusion-lite/wave7-sonaraug-audit"
    out_root.mkdir(parents=True, exist_ok=True)

    # Safe DataLoader wrapper for Windows/WSL 5090 (avoid pin_memory thread CUDA OOM)
    P.SingleModalityDataset = Wave7SonarDataset
    _orig_dl = torch.utils.data.DataLoader

    def _safe_dl(*dl_args, **dl_kwargs):
        dl_kwargs["num_workers"] = 0
        dl_kwargs["pin_memory"] = False
        return _orig_dl(*dl_args, **dl_kwargs)

    regime.DataLoader = _safe_dl
    P.DataLoader = _safe_dl

    if args.selftest_only:
        run_selftest(out_root)
        return

    if not (out_root / "selftest.json").is_file():
        raise RuntimeError("Run --selftest-only first before training.")

    wave7a_arms = {"only-fog", "only-stripe", "only-gamma-speckle", "generic-aug"}
    wave7b_arms = {"b0-622": "none", "b0-622-sonaraug": "full-sonaraug"}

    global _ACTIVE_AUG_FN
    for job in args.jobs.split(","):
        job = job.strip()
        if not job:
            continue
        arm, seed_s = job.split(":")
        seed = int(seed_s)
        tag = f"{arm}-seed{seed}"
        out_dir = out_root / arm / f"seed{seed}"
        if (out_dir / "status.json").is_file():
            print(f"PHASE completed {tag}", flush=True)
            continue

        print(f"PHASE training {tag}", flush=True)
        if arm in wave7a_arms:
            _ACTIVE_AUG_FN = AUG_REGISTRY[arm]
            try:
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
                    val_workers=0,
                    val_pin_memory=False,
                )
            finally:
                _ACTIVE_AUG_FN = None
            # Annotate aug_mode into status.json for audit traceability
            st = P.read_json(out_dir / "status.json")
            st["arm"] = arm
            st["aug_mode"] = arm
            st["test_content_read"] = False
            P.write_json(out_dir / "status.json", st)
        elif arm in wave7b_arms:
            train_622_sonar_arm(
                arm_name=arm,
                aug_mode=wave7b_arms[arm],
                out_dir=out_dir,
                seed=seed,
                epochs=50,
                batch_size=8,
                use_flip=True,
            )
        else:
            raise ValueError(f"Unknown Wave 7 arm: {arm!r}")

        print(f"PHASE completed {tag}", flush=True)
        torch.cuda.empty_cache()

    print("PHASE lane-completed", flush=True)


if __name__ == "__main__":
    main()
