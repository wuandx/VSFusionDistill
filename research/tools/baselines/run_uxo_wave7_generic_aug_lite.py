"""Run calibrated beta=(1.0, 12.0, 8.0) DA-BLOG (DA-CMOLD-Lite) on frozen Wave 7A GenericAug (seed 0..2).

Pre-registration: experiment/plans/uxo-wave7-generic-aug-lite-20261228.md
Identical recipe to 8seed-b8 and wave2-sonaraug-lite (52,898 trainable params, DQE-v2 6-dim IQM +
BayesianLogOddsGate, son_cls_drop=0.25, 20 epochs / 3,620 steps, batch 8, lr=3e-4, workers=0, pin_memory=False).
Unique change: frozen sonar backbone replaced with Wave 7A generic-aug seed 0..2 weights.
Outputs to runs/uxo-sonar-regime-fusion-lite/wave7-generic-aug-lite/. Never reads Test1449.
"""
from argparse import ArgumentParser, Namespace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))

import da_cmold_phase27 as lite  # noqa: E402
import run_uxo_sonar_regime_shift as regime  # noqa: E402

BETA = (1.0, 12.0, 8.0)
EXPECTED_BCAM_SHA256 = "4ebeb585dfb1e70672a1286adf871ae27218ffddd17e9d0b250fe0487eff21d5"
EXPECTED_GENERIC_AUG_SHA256 = {
    0: "d4fd3c8a9c5530f8fefa5880cf785b2ceeb4119cd3b7e86e97480392e78749d1",
    1: "0b70a8c5d9b5edb64808a433c4e7e5c04391e7c23dc375200d382e574a2ed541",
    2: "eaa959cd9edad1d2ceb28f3879b5392396ea300f51d845ead3173002af5b481b",
}


def verify_sha(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    actual = lite.file_sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {label} ({path}): actual={actual} expected={expected}")
    return actual


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--selftest-only", action="store_true")
    args = parser.parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip() != ""]

    inputs = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    run = ROOT / "runs/uxo-sonar-regime-fusion-lite"
    out_root = run / "wave7-generic-aug-lite"
    out_root.mkdir(parents=True, exist_ok=True)

    camera = run / "bcam-deg-regime/raw_epoch_9050steps.pth"
    verify_sha(camera, EXPECTED_BCAM_SHA256, "bcam-deg-regime")

    train_recs = regime.load_split_records("train")
    val_recs = regime.load_split_records("val")
    if len(train_recs) != 1445 or len(val_recs) != 1531:
        raise ValueError(f"Unexpected membership counts: train={len(train_recs)}, val={len(val_recs)}")
    if {r["sample_id"] for r in train_recs} & {r["sample_id"] for r in val_recs}:
        raise ValueError("Train/Val sample_id overlap detected")
    if {r["recording"] for r in train_recs} & {r["recording"] for r in val_recs}:
        raise ValueError("Train/Val recording overlap detected")

    seed_zero = run / "wave7-sonaraug-audit/generic-aug/seed0/raw_epoch_9050steps.pth"
    seed_zero_sha = verify_sha(seed_zero, EXPECTED_GENERIC_AUG_SHA256[0], "generic-aug seed0")

    lite.load_paired_records = regime.load_split_records
    lite.OUT_ROOT = out_root
    lite.BCAM_DEG_CKPT = camera
    lite.verify_frozen_ckpt = lite.file_sha256
    lite.resolve_b0_paths = lambda seed: (seed_zero, None, None, seed_zero_sha)

    if args.selftest_only:
        print("PHASE preflight", flush=True)
        lite.cmd_selftest(Namespace(), beta=BETA)
        print("PHASE preflight-passed", flush=True)
        return

    if not lite.read_json(out_root / "selftest.json").get("passed"):
        raise RuntimeError("Missing passed wave7-generic-aug-lite selftest")

    for seed in seeds:
        if seed not in EXPECTED_GENERIC_AUG_SHA256:
            raise ValueError(f"Unsupported seed for GenericAug + DA-BLOG: {seed}")
        ckpt = run / f"wave7-sonaraug-audit/generic-aug/seed{seed}/raw_epoch_9050steps.pth"
        verify_sha(ckpt, EXPECTED_GENERIC_AUG_SHA256[seed], f"generic-aug seed{seed}")
        name = f"generic-aug-seed{seed}"
        dest = out_root / name
        if (dest / "status.json").is_file():
            st = lite.read_json(dest / "status.json")
            if st.get("updates") == 3620 and (dest / "raw_epoch_20.pth").is_file():
                print(f"PHASE completed {name}", flush=True)
                continue
        print(f"PHASE training {name}", flush=True)
        lite.cmd_train_lite(
            Namespace(seed=seed, epochs=20, batch_size=8, lr=3e-4),
            experiment=dict(
                sonar=ckpt,
                camera=camera,
                out=dest,
                gt=regime.build_gt_coco,
                beta=BETA,
                drop=0.25,
            ),
        )
        print(f"PHASE completed {name}", flush=True)
    print("PHASE lane-completed", flush=True)


if __name__ == "__main__":
    main()
