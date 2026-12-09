"""Read one archived Core86 training epoch, and check SonarMirror without training."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.utils import import_modules_from_strings
from mmdet.utils import register_all_modules
import torch

from sonar_2655_combinations_runtime import SonarMirror

CORE = Path(__file__).resolve().parents[2] / 'sonar-human-pseudo-kd/train2091-core86'


def main():
    freeze = json.loads((CORE / 'freeze.json').read_bytes())
    baseline = json.loads((CORE / 'evidence/initial/complete.json').read_bytes())
    cfg = Config.fromfile(str(CORE / 'evidence/initial/config.py'), import_custom_modules=False)
    assert cfg.known_deviations.augmentation is False
    register_all_modules()
    import_modules_from_strings(**cfg.custom_imports)
    loader = Runner.build_dataloader(cfg.train_dataloader, seed=0)
    mirror = SonarMirror(0)
    visited = []
    flips = 0
    for batch in loader:
        original, repeated = deepcopy(batch), deepcopy(batch)
        decisions = mirror.apply(batch, 0)
        assert mirror.apply(repeated, 0) == decisions
        visited.extend(batch['sample_id'])
        for i, flip in enumerate(decisions):
            before = original['data_samples_sonar'][i]
            after = batch['data_samples_sonar'][i]
            height, width = before.img_shape
            expected = original['img_sonar'][i].copy()
            boxes = before.gt_instances.bboxes.clone()
            if flip:
                expected[:, :height, :width] = expected[:, :height, :width][:, :, ::-1].copy()
                boxes[:, 0] = width - before.gt_instances.bboxes[:, 2]
                boxes[:, 2] = width - before.gt_instances.bboxes[:, 0]
            assert np.array_equal(batch['img_sonar'][i], expected)
            assert np.array_equal(repeated['img_sonar'][i], expected)
            assert torch.equal(after.gt_instances.bboxes, boxes)
            assert torch.equal(repeated['data_samples_sonar'][i].gt_instances.bboxes, boxes)
            assert torch.equal(after.gt_instances.labels, before.gt_instances.labels)
        flips += sum(decisions)
    assert len(visited) == len(set(visited)) == 86
    assert set(visited) == set(freeze['core']) == set(baseline['membership'])
    assert 0 < flips < len(visited)
    print(f'Core86 preflight: {len(visited)} real samples, {flips} mirrored, pixels, padding, boxes, labels and repeatability verified')


if __name__ == '__main__':
    main()
