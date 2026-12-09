"""Dry-run the D and E hook chain on one batch without launching training."""
import hashlib
import json
from pathlib import Path

import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.runner import Runner
from mmdet.registry import MODELS

import common as base
from common import ROOT, read
import kd_instance as K
import run_instance as R
from aodet.torch_load_compat import trusted_torch_load
from objective import PaperHard
from rank_kd_runtime import flatten_rank_inputs
from sonar_2655_combinations_runtime import SonarMirror


class FakeRunner:
    epoch = 0


def main():
    cfg = base.template('c')
    cfg.work_dir = '/tmp/kdi/dry'
    cfg.train_dataloader = base.train_spec('c')
    source = Path(read(ROOT / 'finetune/complete.json')['weights'])
    cfg.model.sonar_backbone.pop('init_cfg', None)
    cfg.model.sonar_neck.pop('init_cfg', None)
    cfg.load_from = str(source)
    with trusted_torch_load():
        runner = Runner.from_cfg(cfg)
    dataset = runner.train_dataloader.dataset
    tr = read(ROOT / 'camera/complete.json')
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        teacher = MODELS.build(Config.fromfile(tr['config'], import_custom_modules=False).model)
        teacher.load_state_dict(torch.load(tr['weights'], map_location='cpu', weights_only=True)['state_dict'], strict=True)
        teacher.cuda().eval().requires_grad_(False)
    perm = read(ROOT / 'permutation-seed0.json')
    assert perm['table_sha256'] == hashlib.sha256(json.dumps(perm['table'], sort_keys=True).encode()).hexdigest()
    for arm in ('d', 'e'):
        batch = pseudo_collate([dataset[i] for i in range(8)])
        ids = list(batch['sample_id'])
        hook = None
        if arm == 'e':
            hook = R.Permutation(perm['table'], dataset)
        SonarMirror(0).before_train_iter(FakeRunner(), 0, batch)
        if hook:
            hook.before_train_iter(FakeRunner(), 0, batch)
        kd = K.InstanceAlignedKD(teacher, Path('/tmp/kdi'))
        kd.before_train_iter(FakeRunner(), 0, batch)
        cam_ids, boxes, _ = kd.targets
        print(arm, 'camera ids:', cam_ids[:2], '| == sonar ids:', cam_ids == ids)
        PaperHard().before_train(runner)
        kd.install_positive_capture(runner.model.uncoupled_sonar_head)
        packed = runner.model.data_preprocessor(batch, training=True)
        losses = runner.model.loss(packed['inputs'], packed['data_samples'])
        with torch.no_grad():
            outs = runner.model.uncoupled_sonar_head(runner.model.extract_sonar_feat(packed['inputs']['sonar']))
        student = flatten_rank_inputs(runner.model.uncoupled_sonar_head, outs, packed['data_samples']['sonar'])
        print(arm, 'positives:', kd.positives.sum(1).tolist(), '| det losses', {k: round(float(v), 4) for k, v in losses.items()})
        vals = kd.branch_responses(student, kd.targets)
        print(arm, 'KD:', {k: round(float(v), 5) for k, v in vals.items()})
        runner.model.uncoupled_sonar_head.loss_obj._forward_pre_hooks.clear()


if __name__ == '__main__':
    main()
