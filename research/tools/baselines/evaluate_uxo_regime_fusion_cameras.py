"""Evaluate both fixed camera checkpoints on the ten Val1531 conditions."""
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from da_cmold_phase2 import OOD_LEVELS, degrade_any_bgr
import run_uxo_sonar_regime_shift as regime


class CameraSweepDataset(regime.P.SingleModalityDataset):
    def __getitem__(self, index):
        if self.fixed_level not in OOD_LEVELS:
            return super().__getitem__(index)
        record = self.records[index]
        image = regime.P.read_bgr_cached(record["camera_path"], self.img_cache)
        image = degrade_any_bgr(image, record["sample_id"], self.fixed_level, 0)
        padded, scale, height, width = regime.P.letterbox_bgr(image)
        return {
            "img": torch.from_numpy(padded.transpose(2, 0, 1).copy()).float(),
            "meta": {
                "img_shape": (height, width), "ori_shape": image.shape[:2],
                "scale_factor": (scale, scale), "image_id": record["image_id"],
                "pad_shape": (640, 640),
            },
        }


def collate_camera(samples):
    return torch.stack([sample["img"] for sample in samples]), [sample["meta"] for sample in samples]


@torch.inference_mode()
def evaluate():
    root = Path(__file__).resolve().parents[2]
    inputs = root / "DataSet/paired_scene_coverage_compact/recording-repartition"
    regime.SOURCE_DIR = inputs / "recording-pairs-6-2-2"
    regime.SPLIT_DIR = inputs / "recording-pairs-sonar-regime-20261212"
    records = regime.load_split_records("val")
    if len(records) != 1531:
        raise ValueError("Unexpected Val1531 count")
    gt = regime.build_gt_coco(records, "camera")
    run = root / "runs/uxo-sonar-regime-fusion-lite"
    cache = regime.P.preload_image_bytes(records, ["camera_path"])
    for name, arch, checkpoint in (
        ("bcam-deg-regime", "s", run / "bcam-deg-regime/raw_epoch_9050steps.pth"),
        ("tcam", "m", run / "inputs/tcam.pth"),
    ):
        model = regime.StreamYOLOX(arch=arch, num_classes=3).cuda().eval()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"])
        destination = run / "camera-sweep" / name
        destination.mkdir(parents=True, exist_ok=True)
        metrics = {}
        for level in (*regime.P.LEVELS, *OOD_LEVELS):
            dataset = CameraSweepDataset(records, "camera", train=False, fixed_level=level, img_cache=cache)
            predictions = []
            for images, metadata in DataLoader(dataset, batch_size=16, collate_fn=collate_camera):
                results = model.predict(images.cuda(), metadata, rescale=True)
                predictions.extend(regime.P.preds_to_coco(results, [item["image_id"] for item in metadata]))
            metrics[level] = regime.P.coco_eval(gt, predictions)
            regime.P.write_json(destination / f"{level}-predictions.json", predictions)
            print(name, level, json.dumps(metrics[level]), flush=True)
        regime.P.write_json(destination / "metrics.json", metrics)


if __name__ == "__main__":
    evaluate()
