"""Run calibrated beta=(1.0, 12.0, 8.0) DA-CMOLD-Lite on frozen Wave 2 B0-SonarAug (seed 0..2).
Identical recipe to 8seed-b8; only the frozen sonar backbone is replaced with Wave 2 B0-SonarAug.
Outputs to runs/uxo-sonar-regime-fusion-lite/wave2-sonaraug-lite/. Never touches Test1449.
"""
from argparse import ArgumentParser, Namespace
from pathlib import Path

import da_cmold_phase27 as lite
import run_uxo_sonar_regime_shift as regime

BETA = (1.0, 12.0, 8.0)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--selftest-only", action="store_true")
    args = parser.parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip() != ""]

    root = Path(__file__).resolve().parents[2]
    inputs = root / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    run = root / "runs/uxo-sonar-regime-fusion-lite"
    out_root = run / "wave2-sonaraug-lite"
    out_root.mkdir(parents=True, exist_ok=True)

    camera = run / "bcam-deg-regime/raw_epoch_9050steps.pth"
    if not camera.is_file():
        raise FileNotFoundError(camera)
    for role, expected in (("train", 1445), ("val", 1531)):
        if len(regime.load_split_records(role)) != expected:
            raise ValueError(f"Unexpected {role} membership count")

    seed_zero = run / "wave2/b0-sonaraug/seed0/raw_epoch_9050steps.pth"
    if not seed_zero.is_file():
        raise FileNotFoundError(seed_zero)

    lite.load_paired_records = regime.load_split_records
    lite.OUT_ROOT = out_root
    lite.BCAM_DEG_CKPT = camera
    lite.verify_frozen_ckpt = lite.file_sha256
    lite.resolve_b0_paths = lambda seed: (seed_zero, None, None, lite.file_sha256(seed_zero))

    if args.selftest_only:
        print("PHASE preflight", flush=True)
        lite.cmd_selftest(Namespace(), beta=BETA)
        print("PHASE preflight-passed", flush=True)
        return

    if not lite.read_json(out_root / "selftest.json").get("passed"):
        raise RuntimeError("Missing passed wave2-sonaraug-lite selftest")

    for seed in seeds:
        ckpt = run / f"wave2/b0-sonaraug/seed{seed}/raw_epoch_9050steps.pth"
        if not ckpt.is_file():
            raise FileNotFoundError(ckpt)
        name = f"b0-sonaraug-seed{seed}"
        dest = out_root / name
        if (dest / "status.json").is_file():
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
