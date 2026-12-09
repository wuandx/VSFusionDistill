"""Run the frozen Core420 experiment and publish its monitor files."""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CORE210 = HERE.parent / 'core210'
RELEASE = HERE / 'evidence/core420'
BOARD = ROOT / 'runs/sonar-core420'
TRAIN = BOARD / 'train'
STATUS = TRAIN / 'status.json'
sys.path.insert(0, str(CORE210))
from score import GT, read, score, sha


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def publish(path, content):
    if path.exists() and path.read_bytes() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_bytes(content)
    temp.replace(path)


def save(path, data):
    publish(path, (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode())


def refresh(work, log):
    attempts = sorted((work / 'core420').glob('attempt-*'))
    if attempts:
        latest = attempts[-1]
        config = latest / 'config.py'
        if config.exists():
            publish(TRAIN / 'resolved_config.py', config.read_bytes())
        scalars = sorted(latest.glob('*/vis_data/scalars.json'))
        if scalars:
            complete_lines = scalars[-1].read_bytes().rpartition(b'\n')[0]
            if complete_lines:
                publish(TRAIN / 'vis_data/scalars.json', complete_lines + b'\n')
    if log.exists():
        with log.open('rb') as handle:
            handle.seek(max(0, log.stat().st_size - 16000))
            tail = b'\n'.join(handle.read().splitlines()[-36:])
        publish(BOARD / 'train.log', tail + b'\n')


def results(work):
    info = read(RELEASE / 'complete.json')
    reference = read(CORE210 / 'evidence/core210/complete.json')
    for key in ('initial', 'split_sha256', 'gt_sha256', 'val_input_sha256', 'seed',
                'updates', 'gpu', 'torch', 'nms_backend'):
        assert info[key] == reference[key], key
    assert sha(GT) == info['gt_sha256']
    assert (info['images'], info['epochs'], info['updates'], info['batches_last_epoch']) == (420, 11, 550, 20)
    assert len(read(RELEASE / 'visited-training.json')) == 420
    for filename, key in (('predictions.json', 'predictions_sha256'),
                          ('config.py', 'config_sha256'), ('raw.pth', 'weight_sha256')):
        assert sha(RELEASE / filename) == info[key], filename
    attempt = work / 'core420' / info['attempt']
    assert read(attempt / 'progress.json') == {'epoch': 11, 'steps': 550}
    assert (attempt / 'epoch_11.pth').is_file()
    rows = (TRAIN / 'vis_data/scalars.json').read_bytes().splitlines()
    assert rows and all(math.isfinite(json.loads(line)['loss']) for line in rows)
    values = score(RELEASE)
    previous = read(CORE210 / 'results.json')
    delta = {key: 100 * (values[key] - previous['core210'][key]) for key in ('mAP', 'AP50', 'AP75')}
    outcome = {key: previous[key] for key in ('core86', 'core210')}
    outcome.update(core420=values, delta_vs_core210_points=delta, verified=info)
    save(HERE / 'results.json', outcome)
    save(TRAIN / 'val_actual_raw_epoch11/metrics.json', {
        'pooled': {key: values[key] for key in ('mAP', 'AP50', 'AP75')},
        'per_class': {name: {'AP50': ap} for name, ap in values['class_AP50'].items()},
        'counts': {'images': 725, 'detections': values['detections']},
    })
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    saved_status = read(STATUS) if STATUS.exists() else {}
    if RELEASE.exists() or saved_status.get('status') in ('training', 'completed'):
        parser.error('a Core420 attempt is already running or its evidence exists')
    reference = read(CORE210 / 'evidence/core210/complete.json')
    status = {
        'name': 'sonar-core420', 'status': 'training', 'training_started_at': now(),
        'train_images': 420, 'val_images': 725, 'batch': 8, 'seed': 0,
        'epochs': 11, 'steps_per_epoch': 53, 'total_updates': 550,
        'augmentation': 'none', 'fresh_coco': True, 'distillation': False,
        'checkpoint_selection': '第 550 步 actual raw',
        'validation_cadence': '第 550 步 · Val725 · actual raw',
        'gpu_name': reference['gpu'],
        'initialization_sha256': reference['initial'],
        'dataset_sha256': '22e2d196dd5e7008cce2903cbdf831220720b1262d9df1214514c4ff8341a5e7',
    }
    log = work / ('job-' + datetime.now().strftime('%Y%m%d-%H%M%S') + '.log')
    env = {**os.environ, 'PYTHONUNBUFFERED': '1'}
    command = [sys.executable, str(CORE210 / 'run.py'), 'core420', str(work), str(args.checkpoint.resolve())]
    save(STATUS, status)
    try:
        with log.open('xb') as output, subprocess.Popen(
            command, env=env, stdout=output, stderr=subprocess.STDOUT
        ) as process:
            try:
                while True:
                    refresh(work, log)
                    try:
                        process.wait(timeout=3)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                process.terminate()
                raise
        refresh(work, log)
        if process.returncode:
            raise RuntimeError(f'训练进程退出，退出码 {process.returncode}，见训练日志。')
        info = results(work)
        save(STATUS, {**status, 'status': 'completed', 'training_completed_at': now(),
                      'gpu_name': info['gpu'], 'completed_epochs': info['epochs'],
                      'updates': info['updates'], 'raw_sha256': info['weight_sha256']})
    except Exception as error:
        save(STATUS, {**status, 'status': 'failed', 'failed_at': now(), 'error': str(error)})
        raise


if __name__ == '__main__':
    main()
