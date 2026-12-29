"""Run calibrated beta=(1.0, 12.0, 8.0) DA-CMOLD-Lite 8-seed main loop on 5090.
Supports --seeds 0,1 for parallel lane execution; outputs to runs/uxo-sonar-regime-fusion-lite/8seed-b8/.
"""
from argparse import ArgumentParser, Namespace
from pathlib import Path

import da_cmold_phase27 as lite
import run_uxo_sonar_regime_shift as regime

BETA = (1.0, 12.0, 8.0)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4,5,6,7")
    parser.add_argument("--selftest-only", action="store_true")
    args = parser.parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip() != ""]

    root = Path(__file__).resolve().parents[2]
    inputs = root / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    run = root / "runs/uxo-sonar-regime-fusion-lite"
    out_root = run / "8seed-b8"
    out_root.mkdir(parents=True, exist_ok=True)

    arms = ("b0-sonar", "c1-orig", "c1-zs")
    camera = run / "bcam-deg-regime/raw_epoch_9050steps.pth"
    if not camera.is_file():
        raise FileNotFoundError(camera)
    for role, expected in (("train", 1445), ("val", 1531)):
        if len(regime.load_split_records(role)) != expected:
            raise ValueError(f"Unexpected {role} membership count")

    lite.load_paired_records = regime.load_split_records
    lite.OUT_ROOT = out_root
    lite.BCAM_DEG_CKPT = camera
    lite.verify_frozen_ckpt = lite.file_sha256
    seed_zero = run / "inputs" / "b0-sonar-seed0.pth"
    lite.resolve_b0_paths = lambda seed: (seed_zero, None, None, lite.file_sha256(seed_zero))

    if args.selftest_only:
        print("PHASE preflight", flush=True)
        lite.cmd_selftest(Namespace(), beta=BETA)
        print("PHASE preflight-passed", flush=True)
        return

    if not lite.read_json(out_root / "selftest.json").get("passed"):
        raise RuntimeError("Missing passed 8seed-b8 selftest")

    for seed in seeds:
        for arm in arms:
            ckpt = run / "inputs" / f"{arm}-seed{seed}.pth"
            if not ckpt.is_file():
                raise FileNotFoundError(ckpt)
            name = f"{arm}-seed{seed}"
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
