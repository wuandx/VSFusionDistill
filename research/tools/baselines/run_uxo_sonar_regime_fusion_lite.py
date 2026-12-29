"""Train the degradation-augmented camera for the Val1531 fusion pilot."""
from pathlib import Path

import run_uxo_sonar_regime_shift as regime


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    inputs = root / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    regime.COCO_S_CKPT = root / "runs/recording-repartition-5890/assets/yolox_s_coco.pth"
    train = regime.load_split_records("train")
    val = regime.load_split_records("val")
    if len(train) != 1445 or len(val) != 1531:
        raise ValueError("Unexpected Train1445 / Val1531 membership count")
    if {r["recording"] for r in train} & {r["recording"] for r in val}:
        raise ValueError("Train and Val share recordings")
    for rec in train + val:
        if not Path(rec["camera_path"]).is_file():
            raise FileNotFoundError(rec["camera_path"])
    regime.train_arm(
        modality="camera",
        arch="s",
        out_dir=root / "runs/uxo-sonar-regime-fusion-lite/bcam-deg-regime",
        total_steps=9050,
        use_deg_aug=True,
        eval_every_epochs=1,
        val_workers=0,
        val_pin_memory=False,
    )


if __name__ == "__main__":
    main()
