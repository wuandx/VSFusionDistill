"""Fine-tune the complete Core420 raw weights on the frozen union."""

import argparse
from datetime import datetime
import fcntl
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

from prepare_union import EVIDENCE, HERE, read, save, sha

sys.path.insert(0, str(HERE.parents[1] / 'core210/paired-a'))
from score import score
from train import config, run, stage, torch

ARM = 'core420-merged'
UPDATES = 10350
EPOCHS = 40
STEPS = 260


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


class InitializationAudit(run.VisitAudit):
    def __init__(self, out, targets, start, cfg, val, ids):
        super().__init__(out, targets)
        self.start, self.cfg, self.val, self.ids = start, cfg, val, ids

    def before_train(self, runner):
        if runner.iter:
            return
        assert run.equal_state(self.start, runner.model.state_dict())
        assert len(runner.optim_wrapper.optimizer.state) == 0
        before = self.out/'before-val'
        before.mkdir(exist_ok=True)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            run.predict(runner.model, self.cfg, self.val, self.ids, before)
        save(before/'scores.json', score(before))
        runner.logger.info('Verified exact Core420 initialization and all 725 starting predictions.')

    def after_train_epoch(self, runner):
        super().after_train_epoch(runner)
        if runner.epoch == 0:
            assert self.checked == set(self.labels) and sum(self.seen.values()) == len(self.labels)


def fine_tune(work, coco, checkpoint, inputs):
    train_dir = work/'train'
    assert sha(run.GT) == '9c9e0dad6d1dc3ed1a776cee98e46560d98f223d5ba1f5f4a33f1ab7e694b1b7'
    assert sha(run.SPLIT) == inputs['split_sha256'] and sha(HERE/'protocol.md') == inputs['protocol_sha256']
    assert sha(checkpoint) == inputs['core420_initial_weight_sha256']
    train_file, val, ids, targets = stage(work, train_dir, inputs, ARM, EVIDENCE)
    run.register_all_modules()
    cfg = config(train_dir, train_file, coco, images=2074, log_interval=40)
    cfg.train_cfg = dict(type='CoreBudgetEpochLoop', max_epochs=EPOCHS, max_updates=UPDATES)
    cfg.max_epochs = EPOCHS
    cfg.load_from = str(checkpoint)
    for hook in cfg.custom_hooks:
        if hook.type == 'SceneStratifiedLearningRateHook':
            hook.total_updates = UPDATES
    run.import_modules_from_strings(**cfg.custom_imports)
    cfg.dump(str(train_dir/'resolved_config.py'))
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict']
    audit = InitializationAudit(train_dir, targets, state, cfg, val, ids)
    with run.trusted_torch_load():
        runner = run.Runner.from_cfg(cfg)
        runner.register_hook(audit)
        runner.train()
        assert runner.iter == UPDATES and audit.checked == set(targets)
        assert sum(audit.seen.values()) == 39*2074 + 210*8
        trained = torch.load(train_dir/'epoch_40.pth', map_location='cpu', weights_only=False)
        assert (trained['meta']['epoch'], trained['meta']['iter']) == (EPOCHS, UPDATES)
        raw = run.identified_state(trained,'raw')
        assert run.equal_state(raw, runner.model.state_dict())
        torch.save(dict(state_dict=raw), train_dir/'raw_epoch_40.pth')
        run.predict(runner.model, cfg, val, ids, train_dir)

    release = EVIDENCE/'completed'
    release.mkdir(exist_ok=False)
    shutil.copytree(train_dir/'before-val', release/'before-val')
    for name in ('resolved_config.py', 'initial.json', 'progress.json', 'predictions.json', 'evaluated-ids.json'):
        shutil.copyfile(train_dir/name, release/name)
    shutil.copyfile(train_dir/'raw_epoch_40.pth', release/'raw.pth')
    final = score(release)
    before = read(release/'before-val/scores.json')
    assert score(release/'before-val') == before
    metrics = ('AP50','AP75','mAP')
    info = dict(
        start=before, final=final, delta_points={key:100*(final[key]-before[key]) for key in metrics},
        train_images=len(targets), val_images=len(ids), updates=runner.iter, epochs=EPOCHS, seed=0,
        gpu=torch.cuda.get_device_name(), labels_sha256=inputs['label_sha256s'][ARM],
        initialization_sha256=read(release/'initial.json'), start_weight_sha256=sha(checkpoint),
        raw_sha256=sha(release/'raw.pth'), predictions_sha256=sha(release/'predictions.json'),
        start_predictions_sha256=sha(release/'before-val/predictions.json'),
        val_sha256=sha(run.GT), exact_weight_load=True, empty_initial_optimizer=True)
    save(HERE/'results.json', info)
    final_dir = train_dir/'val_actual_raw_epoch40'
    final_dir.mkdir(exist_ok=True)
    save(final_dir/'metrics.json', dict(
        pooled={key:final[key] for key in metrics}, per_class=final['per_class'],
        counts={'images':725,'detections':final['predictions']}))
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('coco', type=Path)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    train_dir = work/'train'
    train_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with (work/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (EVIDENCE/'completed').exists() or (train_dir/'last_checkpoint').exists():
            parser.error('Existing weight artifacts require a new, separate attempt')
        inputs = read(EVIDENCE/'inputs.json')
        status = dict(name='Core420 · 合并集续训', status='training', training_started_at=now(),
                      train_images=2074, val_images=725, epochs=EPOCHS, steps_per_epoch=STEPS,
                      total_updates=UPDATES, seed=0, batch=8, augmentation='none', distillation=False,
                      initialization_label='Core420 第 550 步 actual raw',
                      validation_cadence='第 10,350 步 · Val725 · actual raw',
                      checkpoint_selection='第 10,350 步 actual raw',
                      dataset_sha256=inputs['label_sha256s'][ARM])
        path = train_dir/'status.json'
        save(path, status)
        try:
            info = fine_tune(work, args.coco.resolve(), args.checkpoint.resolve(), inputs)
        except Exception as error:
            save(path, {**status, 'status':'failed', 'failed_at':now(), 'error':str(error)})
            raise
        save(path, {**status, 'status':'completed', 'training_completed_at':now(), 'updates':UPDATES,
                    'completed_epochs':EPOCHS, 'raw_sha256':info['raw_sha256'],
                    'initialization_sha256':info['initialization_sha256']})
        print(info, flush=True)


if __name__ == '__main__':
    main()
