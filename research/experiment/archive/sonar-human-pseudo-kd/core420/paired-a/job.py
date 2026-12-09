"""Run the paired A experiment and publish actual raw board results."""

import argparse
from datetime import datetime
import fcntl
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'evidence'
ARMS = ('core210', 'core420')
IMAGES = 1654
EPOCHS = 50
STEPS = 207
UPDATES = EPOCHS * STEPS

sys.path.insert(0, str(HERE.parents[1] / 'core210/paired-a'))
from score import Config, declared_train, freeze, read, score, sha


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def train_arm(work, checkpoint, arm):
    from train import torch, train
    torch.set_num_threads(4)
    train(arm, work, checkpoint, evidence=EVIDENCE, protocol=HERE/'protocol.md',
          arms=ARMS, images=IMAGES, monitor=True)


def verify_arm(arm):
    release = EVIDENCE / arm
    meta = read(release / 'complete.json')
    assert meta['inputs_sha256'] == sha(EVIDENCE / 'inputs.json') and meta['updates'] == UPDATES
    assert read(release / 'progress.json') == dict(epoch=EPOCHS, steps=UPDATES)
    for name, key in (('raw.pth', 'raw_sha256'), ('recipe.py', 'recipe_sha256'),
                      ('predictions.json', 'predictions_sha256')):
        assert sha(release / name) == meta[key]
    return meta, score(release)


def verify_pair():
    manifest = read(EVIDENCE / 'inputs.json')
    meta, scores, recipes, orders, staged = {}, {}, {}, {}, {}
    for arm in ARMS:
        release = EVIDENCE / arm
        meta[arm], scores[arm] = verify_arm(arm)
        cfg = Config.fromfile(str(release / 'recipe.py'), import_custom_modules=False)
        staged[arm] = declared_train(cfg, arm, meta[arm], manifest, EVIDENCE)
        recipes[arm] = cfg.to_dict()
        recipes[arm].pop('work_dir')
        recipes[arm]['train_dataloader']['dataset'].pop('ann_file')
        orders[arm] = [read(release / 'orders' / f'epoch-{i:02d}.json') for i in range(1, EPOCHS+1)]
    a, b = ARMS
    assert staged[a] == staged[b] and recipes[a] == recipes[b] and orders[a] == orders[b]
    for key in ('inputs_sha256', 'val_sha256', 'checkpoint_sha256', 'initial_sha256', 'gpu', 'nms'):
        assert meta[a][key] == meta[b][key], key
    result = dict(arms=scores, delta_points={metric: 100*(scores[b][metric]-scores[a][metric])
                                            for metric in ('AP50', 'AP75', 'mAP')},
                  delta_class_points={
                      name: {metric: 100*(scores[b]['per_class'][name][metric]-scores[a]['per_class'][name][metric])
                             for metric in ('AP50', 'AP75')}
                      for name in scores[a]['per_class']},
                  train_images=IMAGES, val_images=725, steps=STEPS, epochs=EPOCHS, updates=UPDATES, seed=0,
                  initial_sha256=meta[a]['initial_sha256'], gpu=meta[a]['gpu'],
                  inputs_sha256=sha(EVIDENCE/'inputs.json'))
    freeze(HERE/'results.json', result)
    return result


def queue(work, checkpoint):
    from datetime import timezone
    import json
    import os

    work.mkdir(parents=True, exist_ok=True)
    with (work/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs = read(EVIDENCE/'inputs.json')
        base = dict(train_images=IMAGES, val_images=725, batch=8, seed=0,
                    epochs=EPOCHS, steps_per_epoch=STEPS, total_updates=UPDATES,
                    distillation=False, augmentation='none', fresh_coco=True,
                    validation_cadence='第 50 轮 · Val725 · actual raw',
                    checkpoint_selection='第 50 轮 actual raw')

        def write_status(arm, **state):
            destination = work/arm/'train/status.json'
            destination.parent.mkdir(parents=True, exist_ok=True)
            temp = destination.with_suffix('.tmp')
            payload = dict(base, name=f'纯声呐 A · {arm} 框', dataset_sha256=inputs['label_sha256s'][arm], **state)
            temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
            temp.replace(destination)

        for arm in ARMS:
            if not (work/arm/'train/status.json').exists():
                write_status(arm, status='queued')
        for arm in ARMS:
            began = now()
            board_train = work/arm/'train'
            prior = read(board_train/'status.json')
            if prior['status'] == 'completed':
                continue
            write_status(arm, status='training', training_started_at=began)
            path = work/arm/'train.log'
            try:
                command = [sys.executable, '-B', '-u', __file__, str(work), str(checkpoint), '--arm', arm]
                with path.open('ab') as log:
                    log.write(f'\n{datetime.now(timezone.utc).isoformat()} {arm}\n'.encode())
                    log.flush()
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                meta, metrics = verify_arm(arm)
                assert (board_train/f'epoch_{EPOCHS}.pth').is_file()
                link = board_train/f'raw_epoch_{EPOCHS}.pth'
                if not link.exists():
                    os.link(board_train/'raw.pth', link)
                assert sha(link) == meta['raw_sha256']
                final = board_train/f'val_actual_raw_epoch{EPOCHS}'
                final.mkdir(exist_ok=True)
                freeze(final/'metrics.json',
                       dict(pooled={key: metrics[key] for key in ('mAP', 'AP50', 'AP75')},
                            per_class=metrics['per_class'], counts={'images': 725, 'detections': metrics['predictions']}))
                write_status(arm, status='completed', training_started_at=began, training_completed_at=now(),
                             completed_epochs=EPOCHS, updates=UPDATES, raw_sha256=meta['raw_sha256'],
                             initialization_sha256=meta['initial_sha256'])
            except Exception as error:
                write_status(arm, status='failed', training_started_at=began, failed_at=now(), error=str(error))
                for later in ARMS[ARMS.index(arm)+1:]:
                    write_status(later, status='blocked', error='前一组训练需修复')
                raise
        print(verify_pair(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    if args.arm:
        train_arm(args.work.resolve(), args.checkpoint.resolve(), args.arm)
    else:
        queue(args.work.resolve(), args.checkpoint.resolve())
