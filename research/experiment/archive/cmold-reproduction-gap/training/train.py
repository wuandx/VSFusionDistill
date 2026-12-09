"""Paired interventions on the supervised YOLOX loss, with the deployed CMOLD hook."""
import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path

import torch
from mmengine.config import Config
from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmengine.utils import import_modules_from_strings
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
from aodet.torch_load_compat import trusted_torch_load
from scene_baseline_runtime import identified_state
from sonar_2655_combinations_runtime import CombinationKD, SonarMirror
from rank_kd_runtime import flatten_rank_inputs, select_confident

SOURCE = Path('/root/wzl/sonar-ap50-flyby')
HERE = Path(__file__).resolve().parent
STEPS = 262
BUDGET = 200


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    temp.replace(path)


def state_hash(model):
    digest = hashlib.sha256()
    for k, v in model.state_dict().items():
        digest.update(k.encode())
        digest.update(v.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class BatchEvidence(Hook):
    priority = 'LOW'
    def __init__(self, out):
        self.out = out
        self.order = hashlib.sha256()
        self.seen = 0

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        if runner.iter == 0:
            save(self.out/'initial.json', dict(student_sha256=state_hash(runner.model)))
        for name, flip in zip(data_batch['sample_id'], data_batch['flip_applied'], strict=True):
            self.order.update(f'{name}/{int(flip)}\n'.encode())
            self.seen += 1

    def after_train_epoch(self, runner):
        assert self.seen == 2091
        with (self.out/'orders.jsonl').open('a') as stream:
            print(json.dumps(dict(epoch=runner.epoch+1, count=self.seen, sha256=self.order.hexdigest())), file=stream)
        self.order = hashlib.sha256()
        self.seen = 0


class ObservedKD(CombinationKD):
    def __init__(self, teacher, out, threshold):
        super().__init__(teacher, [], False, audit_targets=True)
        self.out = out
        self.minimum_objectness = threshold
        self.records = []

    def branch_responses(self, student, targets):
        losses = super().branch_responses(student, targets)
        n = student[2]
        t = targets[0][2]
        k = n.minimum(t)
        vals = torch.stack([k.sum(), (k>0).sum(), n.sum(), (t>0).sum(), t.sum(),
                            losses['kd/loss_obj'].detach(), losses['kd/loss_cls'].detach()]).tolist()
        self.records.append([len(n), *vals])
        return losses

    def after_train_epoch(self, runner):
        super().after_train_epoch(runner)
        assert sum(row[0] for row in self.records) == 2091 and len(self.records) == STEPS
        values = list(map(sum, zip(*self.records)))
        result = dict(epoch=runner.epoch+1, images=values[0], pairs=int(values[1]), active=int(values[2]),
                      student_candidates=int(values[3]), with_teacher=int(values[4]), teacher_candidates=int(values[5]),
                      mean_soft_obj=values[6]/STEPS, mean_soft_cls=values[7]/STEPS, batches=self.records)
        with (self.out/'kd.jsonl').open('a') as stream:
            print(json.dumps(result), file=stream)
        self.records = []


class HardObjective(Hook):
    priority = 'HIGH'

    def __init__(self, change, out):
        self.change, self.out = change, out

    def before_train(self, runner):
        head = runner.model.uncoupled_sonar_head
        assert head.loss_bbox.mode == 'square' and head.loss_bbox.loss_weight == 5
        assert head.loss_obj.reduction == 'sum' and head.loss_obj.loss_weight == 1 and not head.use_l1
        assert not torch.distributed.is_initialized()
        if self.change == 'eq21_23':
            head.loss_bbox.mode = 'linear'
            head.loss_bbox.loss_weight = 1.
        # The installed head divides the summed loss by max(total positives, 1).
        # Re-scale its numerator immediately before that division, on the same targets.
        def normalize(module, args, summed_bce):
            logits, targets = args
            n = targets.numel()
            assert n == len(logits) and n % 8400 == 0
            if self.change != 'native':
                return summed_bce * (targets.detach().sum().clamp_min(1) / n)
            return summed_bce
        head.loss_obj.register_forward_hook(normalize)
        save(self.out/'objective.json', dict(change=self.change, bbox_mode=head.loss_bbox.mode,
             bbox_weight=head.loss_bbox.loss_weight, head_code_sha256=sha(Path(inspect.getfile(type(head)))),
             obj_normalizer='Npos' if self.change=='native' else 'Nall', cls_target='native IoU weighted',
             world_size=1))


def train(args):
    out = HERE/args.name
    out.mkdir()
    parent = SOURCE/f'seed-{args.seed}'/args.arm/'train'
    teacher_root = SOURCE/'camera-teacher/train'
    cfg_path = parent/'resolved_config.py'
    parent_status = read(parent/'status.json')
    assert parent_status['status'] == 'completed' and parent_status['updates'] == STEPS*50
    cfg = Config.fromfile(str(cfg_path), import_custom_modules=False)
    register_all_modules()
    import_modules_from_strings(**cfg.custom_imports)
    assert cfg.randomness.seed == args.seed and cfg.train_dataloader.batch_size == 8
    assert cfg.param_scheduler == [] and cfg.test_dataloader is None and cfg.load_from is None
    assert cfg.model.test_cfg.score_thr == .01 and cfg.model.test_cfg.nms.iou_threshold == .65
    assert len(cfg.custom_hooks)>0
    cfg.work_dir = str(out)
    cfg.experiment_name = args.name
    cfg.max_epochs = cfg.train_cfg.max_epochs = args.epochs
    interval = 50 if args.epochs == BUDGET else args.epochs
    cfg.default_hooks.checkpoint.update(interval=interval, max_keep_ckpts=4)
    for hook in cfg.custom_hooks:
        if hook.type == 'SceneStratifiedLearningRateHook':
            hook.update(total_updates=BUDGET*STEPS, completion_updates=args.epochs*STEPS)
        if hook.type in ('WeakCoverageSonarValHook', 'RankKDSonarValHook'):
            assert hook.expected_count == 725
            hook.interval = interval
    cfg.dump(str(out/'resolved_config.py'))
    seed_file = Path(cfg.model.sonar_backbone.init_cfg.checkpoint)
    assert sha(seed_file) == parent_status['checkpoint_sha256'] or sha(seed_file) == read(parent/'inputs.json')['evidence']['checkpoint_sha256']
    sonar_data = SOURCE/'sonar-data'
    camera_data = SOURCE/'camera-teacher/data'
    members = read(SOURCE/'freeze.json')['membership']
    ledgers = {}
    for side, path in [('sonar',sonar_data),('camera',camera_data)]:
        ledger = read(path/'files-sha256.json')
        for role in ('train','val'):
            ann = path/f'{side}-{role}-dataset.json'
            assert sha(ann)==ledger[ann.name]
            rows = read(ann)
            assert [row['sample_id'] for row in rows]==members[role]
            for row in rows:
                rel = row['fp_'+side]
                assert (path/rel).resolve().is_relative_to(path) and sha(path/rel)==ledger[rel]
        ledgers[side] = sha(path/'files-sha256.json')
    assert len(members['train'])==2091 and len(members['val'])==725
    assert set(members['train']).isdisjoint(members['val'])
    torch.set_num_threads(3)
    with trusted_torch_load():
        runner = Runner.from_cfg(cfg)
        assert len(runner.train_dataloader)==STEPS
        runner.register_hook(HardObjective(args.objective, out))
        runner.register_hook(SonarMirror(args.seed))
        runner.register_hook(BatchEvidence(out))
        raw = teacher_root/'raw_epoch_50.pth'
        if args.arm == 'c':
            assert sha(raw) == read(teacher_root/'status.json')['raw_sha256']
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                model = MODELS.build(Config.fromfile(str(teacher_root/'resolved_config.py'), import_custom_modules=False).model)
                weights = torch.load(raw, map_location='cpu', weights_only=True)
                assert weights['workflow_weight_identity']['kind']=='raw'
                model.load_state_dict(weights['state_dict'], strict=True)
                model.cuda().requires_grad_(False).eval()
            runner.register_hook(ObservedKD(model, out, args.threshold))
        contract = dict(seed=args.seed, arm=args.arm, hard_loss=args.objective, kd_threshold=args.threshold,
                        epochs=args.epochs, schedule_epochs=BUDGET, steps_per_epoch=STEPS,
                        teacher_sha256=sha(raw) if args.arm=='c' else None, split_sha256=sha(SOURCE/'freeze.json'),
                        initialization_sha256=sha(seed_file), ledgers=ledgers, prior_cfg_sha256=sha(cfg_path),
                        protocol_sha256=sha(HERE/'protocol.md'), worker_sha256=sha(Path(__file__)), gpu=torch.cuda.get_device_name())
        save(out/'contract.json',contract)
        runner.train()
        assert runner.iter==args.epochs*STEPS
        final = out/f'epoch_{args.epochs}.pth'
        ckpt = torch.load(final,map_location='cpu',weights_only=False)
        assert ckpt['workflow_weight_identity']['verified_against_live_models']
        state = identified_state(ckpt,'raw')
        assert all(torch.equal(t.cpu(),state[k]) for k,t in runner.model.state_dict().items())
        valdir=out/f'monitor_val_actual_raw_epoch{args.epochs:03d}'
        val=read(valdir/'metrics.json')
        assert val['counts']['images']==val['counts']['gt']==725
        save(out/'complete.json',dict(**contract, updates=runner.iter, last_lr=runner.optim_wrapper.optimizer.param_groups[0]['lr'],
             final_checkpoint_sha256=sha(final), live_raw_sha256=state_hash(runner.model),
             pooled=val['pooled'], predictions_sha256=sha(valdir/'predictions.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('arm',choices=('a','c'))
    parser.add_argument('objective',choices=('native','eq21','eq21_23'))
    parser.add_argument('seed',type=int,choices=(0,1))
    parser.add_argument('epochs',type=int,choices=(2,200))
    parser.add_argument('--threshold',type=float,default=.10)
    train(parser.parse_args())
