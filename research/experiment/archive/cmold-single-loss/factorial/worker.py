"""Run the frozen Train2091 entry point with the two hard-loss switches separated."""
import argparse
import fcntl
import hashlib
import importlib.util
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from mmengine.hooks import Hook

ROOT = Path(__file__).resolve().parent
PARENT = Path('/root/wzl/cmold-gap-2091/train.py')
EXPECTED_PARENT = 'cec94cda3ab1f0552aed537e62ab89722ccc494de83ebbdfad089c9ca8a89375'
assert hashlib.sha256(PARENT.read_bytes()).hexdigest() == EXPECTED_PARENT
spec = importlib.util.spec_from_file_location('frozen_train_2091', PARENT)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.HERE = ROOT
OBJECTIVES = ('native', 'eq21', 'eq23', 'eq21_23')


def assert_determinism():
    assert torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'


class FactorialObjective(Hook):
    priority = 'HIGH'

    def __init__(self, change, out):
        assert change in OBJECTIVES
        self.change, self.out = change, out

    def before_train(self, runner):
        assert_determinism()
        head = runner.model.uncoupled_sonar_head
        assert head.loss_bbox.mode == 'square' and head.loss_bbox.loss_weight == 5
        assert head.loss_obj.reduction == 'sum' and head.loss_obj.loss_weight == 1 and not head.use_l1
        assert not torch.distributed.is_initialized()
        all_cells = self.change in ('eq21', 'eq21_23')
        if self.change in ('eq23', 'eq21_23'):
            head.loss_bbox.mode, head.loss_bbox.loss_weight = 'linear', 1.

        def normalize(module, args, summed_bce):
            logits, targets = args
            assert targets.numel() == len(logits) and targets.numel() % 8400 == 0
            if all_cells:
                return summed_bce * (targets.detach().sum().clamp_min(1) / targets.numel())
            return summed_bce

        head.loss_obj.register_forward_hook(normalize)
        base.save(self.out/'objective.json', dict(change=self.change, bbox_mode=head.loss_bbox.mode,
                  bbox_weight=head.loss_bbox.loss_weight, head_code_sha256=base.sha(Path(inspect.getfile(type(head)))),
                  obj_normalizer='Nall' if all_cells else 'Npos', cls_target='native IoU weighted', world_size=1))
        base.save(self.out/'execution.json', dict(strict=True, benchmark=False, cudnn_deterministic=True,
                  cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], torch=torch.__version__,
                  cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), pythonhashseed=os.environ['PYTHONHASHSEED'],
                  device=torch.cuda.get_device_name(), driver=base.read(ROOT/'preflight.json')['gpu'],
                  worker_sha256=base.sha(Path(__file__)), original_worker_sha256=EXPECTED_PARENT))

    def after_train_epoch(self, runner):
        assert_determinism()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=('a', 'c'))
    parser.add_argument('objective', choices=OBJECTIVES)
    parser.add_argument('seed', type=int, choices=(0, 1))
    parser.add_argument('attempt', type=int)
    args = parser.parse_args()
    assert args.attempt >= 1 and (ROOT/'preflight.json').is_file()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    assert_determinism()
    base.HardObjective = FactorialObjective
    base.HERE = ROOT / f'{args.objective}-{args.arm}-{args.seed}'
    assert (base.HERE/'protocol.md').resolve() == ROOT/'protocol.md'
    lock = (base.HERE/'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    name = f'attempt-{args.attempt:02d}'
    base.train(SimpleNamespace(name=name, arm=args.arm, objective=args.objective, seed=args.seed,
                               epochs=200, threshold=.1))
    assert_determinism()
