"""Run the Val1531 fusion preflight and the nine pilot arms on the 5090."""
from argparse import ArgumentParser, Namespace
from pathlib import Path

import da_cmold_phase27 as lite
import run_uxo_sonar_regime_shift as regime


def main():
    parser = ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(1, 2))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    inputs = root / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    run = root / "runs/uxo-sonar-regime-fusion-lite"
    arms = ("b0-sonar", "c1-orig", "c1-zs")
    checkpoints = {
        (arm, seed): run / "inputs" / f"{arm}-seed{seed}.pth"
        for seed in (range(3) if args.seed is None else (args.seed,)) for arm in arms
    }
    camera = run / "bcam-deg-regime/raw_epoch_9050steps.pth"
    for checkpoint in (*checkpoints.values(), camera):
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    for role, expected in (("train", 1445), ("val", 1531)):
        if len(regime.load_split_records(role)) != expected:
            raise ValueError(f"Unexpected {role} membership count")
    lite.load_paired_records = regime.load_split_records
    lite.OUT_ROOT = run / "pilot"
    lite.BCAM_DEG_CKPT = camera
    lite.verify_frozen_ckpt = lite.file_sha256
    seed_zero = checkpoints.get(("b0-sonar", 0), run / "inputs" / "b0-sonar-seed0.pth")
    lite.resolve_b0_paths = lambda seed: (seed_zero, None, None, lite.file_sha256(seed_zero))
    beta = (0.20, 10.0, 2.0)
    if args.seed is None:
        print("PHASE preflight", flush=True)
        lite.cmd_selftest(Namespace(), beta=beta)
    elif not lite.read_json(lite.OUT_ROOT / "selftest.json").get("passed"):
        raise RuntimeError("Missing passed pilot selftest")
    for (arm, seed), checkpoint in checkpoints.items():
        name = f"{arm}-seed{seed}"
        destination = run / "pilot" / name
        if (destination / "status.json").is_file():
            continue
        print(f"PHASE training {name}", flush=True)
        lite.cmd_train_lite(
            Namespace(seed=seed, epochs=20, batch_size=8, lr=3e-4),
            experiment=dict(sonar=checkpoint, camera=camera, out=destination,
                            gt=regime.build_gt_coco, beta=beta, drop=0.25),
        )
        print(f"PHASE completed {name}", flush=True)
    print("PHASE pilot-completed", flush=True)


if __name__ == "__main__":
    main()
