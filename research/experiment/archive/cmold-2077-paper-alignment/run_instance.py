"""Train the D/E arms of the instance-aligned protocol on top of the verified A/C runner.

D and E reuse every frozen choice of the A/C pipeline (data, start weights, teacher,
recipe, evaluation). The only new pieces are the instance-aligned KD hook and, for E, a
frozen same-class cross-recording permutation of the camera side.

Launch: python run_instance.py {d|e} <seed>
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from mmengine.config import Config
from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmdet.registry import MODELS

from common import *
from aodet.cuda_compat import install_nms_cpu_fallback
from aodet.torch_load_compat import trusted_torch_load
from camera_baseline_runtime import evaluate_val
from scene_baseline_runtime import identified_state, equal_state
from scene_stratified_camera_runtime import SceneStratifiedLearningRateHook
from sonar_2655_combinations_runtime import SonarMirror
import run as base
from objective import PaperHard
from kd_instance import InstanceAlignedKD


# table sha256 by seed, copied from each frozen permutation-seed<seed>.json
PERMUTATION_SHA256 = {
    0: '3b6ce97cf9395adcf71c5214fe8db8968249495efce855c45b2bd3809fd64558',
    1: 'cc25bb146aec340dc149c6a20136986077c171e93cb1f640723ccd9ea501e645',
    2: '985814872d5fbd9b9fe916203607b838564a2baa2e0da7b4a8d62eb59dc3192f',
}


class Permutation(Hook):
    """Replace the camera side by the frozen permutation before each teacher forward."""

    priority = 'NORMAL'

    def __init__(self, table, dataset):
        self.table = table
        self.dataset = dataset
        self.index = {dataset.get_data_info(i)['sample_id']: i for i in range(len(dataset))}

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        batch = data_batch['teacher_batch']
        donors = [self.table[s] for s in batch['sample_id']]
        items = [self.dataset[self.index[name]] for name in donors]
        data_batch['teacher_batch'] = {
            'img_camera': [item['teacher_batch']['img_camera'] for item in items],
            'data_samples_camera': [item['teacher_batch']['data_samples_camera'] for item in items],
            'sample_id': donors,
        }
        if runner.iter == 0 and batch_idx == 0:
            # The swapped batch must equal an independent load of each donor.
            reference = Runner.build_dataloader(base.train_spec('c'), seed=0).dataset
            for name, item in zip(donors, items):
                assert np.array_equal(item['teacher_batch']['img_camera'],
                                      reference[self.index[name]]['teacher_batch']['img_camera'])


def check_permutation(table, sonar_rows):
    """Re-verify the four frozen properties against the frozen member list."""
    members = set(sonar_rows)
    assert set(table) == members, 'permutation must be defined on every member'
    assert len(set(table.values())) == len(members), 'permutation must be a bijection'
    for source, donor in table.items():
        assert source != donor, 'permutation must have no fixed point'
        assert sonar_rows[source]['recording'] != sonar_rows[donor]['recording'], 'donor must come from another recording'
        assert sonar_rows[source]['labels_sonar'] == sonar_rows[donor]['labels_sonar'], 'donor must share the sonar class'
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=['d', 'e', 'wi'])
    parser.add_argument('seed', type=int, default=0)
    args = parser.parse_args()
    arm, seed = args.arm, args.seed
    worker_sha = sha(Path(__file__))
    inputs = read(ROOT/'inputs.json')
    assert sha(ROOT/'loader-audit.json') == inputs['audit_sha256']
    for s in DATA:
        assert sha(ROOT/'data'/f'{s}-train.json') == inputs['manifest_sha256'][s]
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    assert os.environ.get('CMOLD_GPU_MODEL', '5060 Ti') in torch.cuda.get_device_name()
    name = f'{arm}-{seed}'
    path = ROOT/name
    path.mkdir(exist_ok=True)
    assert not (path/'complete.json').exists()
    out = path/f'attempt-{len(list(path.glob("attempt-*")))+1:02d}'
    out.mkdir()
    cfg = base.template('c')
    cfg.work_dir = str(out)
    cfg.experiment_name = name
    cfg.randomness = dict(deterministic=True, seed=seed)
    cfg.env_cfg.cudnn_benchmark = False
    cfg.train_dataloader = base.train_spec('c')
    epochs = 200
    cfg.max_epochs = cfg.train_cfg.max_epochs = epochs
    cfg.default_hooks.checkpoint.update(interval=10, max_keep_ckpts=2, save_optimizer=True)
    cfg.default_hooks.logger.interval = 260
    cfg.custom_hooks = [h for h in cfg.custom_hooks if h.type in ('FiniteCameraLossHook', 'EMAHook', 'SceneWeightIdentityHook')]
    cfg.custom_hooks.append(dict(type='SceneStratifiedLearningRateHook', total_updates=260*epochs))
    source = Path(read(ROOT/'finetune/complete.json')['weights'])
    assert sha(source) == read(ROOT/'finetune/complete.json')['raw_sha256']
    cfg.model.sonar_backbone.pop('init_cfg', None)
    cfg.model.sonar_neck.pop('init_cfg', None)
    cfg.load_from = str(source)
    recovery = base.recovery_checkpoint(path, out, 'c')
    cfg.resume = recovery is not None
    if recovery:
        cfg.load_from = str(recovery)
    cfg.known_deviations = dict(protocol=str(ROOT/'protocol.md'), members=2077,
        initialization=str(source),
        hard_loss='paper equations 20-23 with one-hot target')
    cfg.dump(str(out/'config.py'))
    with trusted_torch_load():
        runner = Runner.from_cfg(cfg)
        assert len(runner.train_dataloader) == 260 and cfg.train_dataloader.batch_size == 8
        runner.register_hook(base.Evidence(out, source, inputs['members']))
        test = read(ROOT/'fixed-batch-instance.json')
        assert test['kd_sha256'] == sha(ROOT/'kd_instance.py')
        assert test['verifier_sha256'] == sha(ROOT/'verify_instance.py')
        assert test['student_sha256'] == sha(source)
        assert read(ROOT/'fixed-batch.json')['objective_sha256'] == sha(ROOT/'objective.py')
        runner.register_hook(PaperHard())
        runner.register_hook(SonarMirror(seed))
        tr = read(ROOT/'camera/complete.json')
        teacher_sha = sha(Path(tr['weights']))
        assert teacher_sha == tr['raw_sha256'] == read(ROOT/'fixed-batch-instance.json')['teacher_sha256']
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            model = MODELS.build(Config.fromfile(tr['config'], import_custom_modules=False).model)
            model.load_state_dict(torch.load(tr['weights'], map_location='cpu', weights_only=True)['state_dict'], strict=True)
            model.cuda().eval().requires_grad_(False)
        table = None
        if arm == 'e':
            perm_path = ROOT/'permutation'/f'permutation-seed{seed}.json'
            perm = read(perm_path)
            table_digest = hashlib.sha256(json.dumps(perm['table'], sort_keys=True).encode()).hexdigest()
            assert perm['table_sha256'] == table_digest == PERMUTATION_SHA256[seed], 'permutation table not registered for this seed'
            table = perm['table']
            sonar_rows = {row['sample_id']: row for row in read(ROOT/'data/sonar-train.json')}
            check_permutation(table, sonar_rows)
            runner.register_hook(Permutation(table, runner.train_dataloader.dataset))
        # wi = the D arm with every pair weighted by teacher confidence x camera-box IoU
        kd = InstanceAlignedKD(model, out, mode='conf_iou' if arm == 'wi' else None)
        runner.register_hook(kd)
        runner.train()
        assert runner.iter == 260*epochs
        assert abs(runner.optim_wrapper.optimizer.param_groups[0]['lr'] - .0000625) < 1e-14
        ckpt = torch.load(out/f'epoch_{epochs}.pth', map_location='cpu', weights_only=False)
        state = identified_state(ckpt, 'raw')
        assert equal_state(state, runner.model.state_dict())
        raw = out/'raw.pth'
        torch.save(dict(state_dict=state), raw)
        scores = base.val(runner.model, 'sonar', out/'val')
    save(path/'complete.json', dict(
        arm=arm, seed=seed, weights=str(raw), raw_sha256=sha(raw), config=str(out/'config.py'),
        config_sha256=sha(out/'config.py'), updates=260*epochs, epochs=epochs,
        teacher_sha256=teacher_sha, order_sha256=sha(out/'orders.jsonl'),
        initial=read(out/'initial.json'), inputs_sha256=sha(ROOT/'inputs.json'),
        predictions_sha256=sha(out/'val/predictions.json'), scores=scores,
        run_sha256=worker_sha, device=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__), cuda=torch.version.cuda,
        kd_sha256=sha(ROOT/'kd_instance.py'),
        permutation_sha256=sha(perm_path) if arm == 'e' else None,
        weight_mode='conf_iou' if arm == 'wi' else None))


if __name__ == '__main__':
    main()
