"""Re-score fixed sonar A/B predictions on the full and nested validation sets."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools/baselines'))

from prepare_scene_baselines import CLASSES, sha
from run_recording_paper_scale_teacher import score_subset

EPOCHS = (10, 20, 50)
GROUPS = ('a', 'b')
KEYS = ('mAP', 'AP50', 'AP75', 'AR1', 'AR100')
CLASS_LABELS = dict(zip(CLASSES, ('炸弹', '迫击炮', '燃烧弹')))
SUBSET_COUNTS = {'val1045': 1045, 'val600': 600}
CUDA_GPU = 'NVIDIA GeForce RTX 5090 D v2'
STEPS = 225


def read(path):
    return json.loads(path.read_bytes())


def check(condition, description):
    if not condition:
        raise ValueError(description)


def write(path, text):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def validate_data(data, manifest_path, student_path):
    manifest = read(manifest_path)
    selection = read(student_path)
    freeze = read(data / 'dataset-freeze.json')
    dataset_hash = sha(data / 'files-sha256.json')
    check(dataset_hash == freeze['dataset_sha256'] and not freeze['test_content_read'],
          'The dataset freeze must match the Train/Val ledger.')
    check(selection['candidate_manifest_sha256'] == sha(manifest_path), 'Candidate manifest changed.')
    check(selection['source_freeze_sha256'] == manifest['source_freeze_sha256'] == freeze['source_freeze_sha256'],
          'Train/Val release differs across inputs.')
    check(selection['files'] == {**manifest['files'], **manifest['sonar_files']},
          'Student input hashes differ from the candidate manifest.')
    for name in ('sonar-train-dataset.json', 'sonar-val-dataset.json', 'sonar-val-coco.json'):
        check(sha(data / name) == selection['files'][name], f'Frozen input mismatch for {name}.')

    selected = set(manifest['candidates'][selection['candidate']]['sample_ids'])
    check(len(selected) == 1800, 'Expected 1,800 paired training members.')
    rows = [row for row in read(data / 'sonar-train-dataset.json') if row['sample_id'] in selected]
    check([row['sample_id'] for row in rows] == selection['sample_ids'] and len(rows) == 1800,
          'Student training order differs from the frozen member order.')
    check(Counter(row['labels_sonar'][0] for row in rows) == {0: 600, 1: 600, 2: 600}
          and all(row['role'] == 'train' for row in rows), 'Training class or role mismatch.')

    gt = read(data / 'sonar-val-coco.json')
    images = {row['id']: row for row in gt['images']}
    ann = {row['image_id']: row for row in gt['annotations']}
    by_sample = {row['sample']: row for row in gt['images']}
    check(len(images) == len(ann) == len(by_sample) == len(gt['images']) == len(gt['annotations']) == 1045
          and set(ann) == set(images), 'Val1045 identities or annotation counts differ.')
    check({row['id']: row['name'] for row in gt['categories']} == dict(enumerate(CLASSES, 1)),
          'Val class IDs differ from the student class order.')
    val_rows = read(data / 'sonar-val-dataset.json')
    check(len(val_rows) == 1045 and {row['sample_id'] for row in val_rows} == set(by_sample),
          'Val loader and COCO do not have the same members.')
    for row in val_rows:
        image = by_sample[row['sample_id']]
        box = ann[image['id']]
        check(row['role'] == 'val' and row['coco_sonar_image_id'] == image['id']
              and row['boxes_sonar'] == [box['bbox']] and row['labels_sonar'] == [box['category_id'] - 1],
              f"Val ground truth mismatch at {row['sample_id']}.")
    check(set(by_sample).isdisjoint(selected), 'Train and Val share a sample identity.')
    all_recordings = {image['recording'] for image in images.values()}
    check(len(all_recordings) == 11 and all_recordings.isdisjoint(row['recording'] for row in rows),
          'Train/Val recording boundary changed.')

    subset = {by_sample[sample]['id'] for sample in manifest['val600_sample_ids']}
    check(len(subset) == len(manifest['val600_sample_ids']) == 600
          and Counter(ann[i]['category_id'] for i in subset) == {1: 200, 2: 200, 3: 200},
          'Val600 must contain 200 unique members per class.')
    quotas = Counter(images[i]['recording'] for i in subset)
    check(set(quotas) == all_recordings and quotas == manifest['val600_per_recording'],
          'Val600 recording allocation differs from the manifest.')
    ids = {'val1045': set(images), 'val600': subset}
    recording_sizes = {scope: Counter(images[i]['recording'] for i in members) for scope, members in ids.items()}
    return freeze, selection, ids, recording_sizes


def validate_runs(runs, selection, freeze, student_path, epochs):
    statuses = {g: read(runs[g] / 'status.json') for g in GROUPS}
    contracts = {g: read(runs[g] / 'training-contract.json') for g in GROUPS}
    check(contracts['a'] == contracts['b'], 'A/B initialization or sampler order differs.')
    contract = contracts['a']
    check(contract['initial_student_sha256'] == selection['initial_student_sha256']
          and contract['seed'] == 0 and contract['batch'] == 8, 'Student initialization contract differs.')
    check(len(contract['sampler_sha256_by_epoch']) == 50, 'No complete 50-epoch sampler contract.')
    shared = ('gpu', 'torch', 'cuda', 'seed', 'epochs', 'steps_per_epoch', 'total_updates',
              'dataloader_workers', 'dataset_sha256', 'source_freeze_sha256', 'manifest_sha256')
    check(all(statuses['a'][key] == statuses['b'][key] for key in shared), 'A/B environment or dataset differs.')
    for g, status in statuses.items():
        check(status['group'] == g and status['gpu'] == CUDA_GPU and status['seed'] == 0
              and status['epochs'] == 50 and status['steps_per_epoch'] == STEPS
              and status['total_updates'] == STEPS * 50 and status['counts'] == {'train': 1800, 'val': 1045},
              f'{g.upper()} did not use the declared GPU or training budget.')
        check(status['dataset_sha256'] == freeze['dataset_sha256']
              and status['source_freeze_sha256'] == freeze['source_freeze_sha256']
              and status['manifest_sha256'] == sha(student_path) and status['test_content_read'] is False,
              f'{g.upper()} did not use the specified frozen manifests.')
        check(status['completed_epochs'] >= max(epochs) and status['status'] in ('training', 'completed'),
              f'{g.upper()} has not completed the requested evaluation checkpoints.')
        if max(epochs) == 50:
            check(status['status'] == 'completed' and status['completed_epochs'] == 50
                  and status['updates'] == 11250, f'{g.upper()} is missing the final training completion record.')
            check(all(re.fullmatch(r'[0-9a-f]{64}', status[key]) for key in ('checkpoint_sha256', 'raw_sha256')),
                  f'{g.upper()} is missing the recorded final weight identities.')
    check(statuses['a'].get('teacher_sha256') is None and statuses['b']['teacher_sha256'] == selection['teacher_sha256'],
          'Teacher assignment differs from the student manifest.')
    return statuses, contract


def compare_metrics(rebuilt, stored, recording_sizes, scope):
    count = SUBSET_COUNTS[scope]
    check(rebuilt['counts']['images'] == rebuilt['counts']['gt'] == count, f'{scope} image or GT count differs.')
    check(set(rebuilt['per_class']) == set(CLASSES), f'{scope} class coverage differs.')
    check({rec: row['images'] for rec, row in rebuilt['per_recording'].items()} == recording_sizes,
          f'{scope} recording coverage differs.')
    if stored is None:
        return
    check(rebuilt['counts'] == stored['counts'], 'Saved Val1045 counts differ from the re-score.')
    check(set(stored['per_recording']) == set(rebuilt['per_recording'])
          and set(stored['per_class']) == set(rebuilt['per_class']), 'Saved Val1045 class or recording coverage differs.')
    pairs = [(rebuilt['pooled'], stored['pooled'])]
    pairs += [(rebuilt['per_class'][key], row) for key, row in stored['per_class'].items()]
    for rec, row in stored['per_recording'].items():
        check(row['images'] == row['gt'] == recording_sizes[rec], f'Wrong saved Val1045 GT count at {rec}.')
        pairs.append((rebuilt['per_recording'][rec]['metrics'], row['metrics']))
    check(all(math.isclose(left[key], right[key], rel_tol=0, abs_tol=1e-10)
              for left, right in pairs for key in KEYS), 'Saved Val1045 metrics differ from the re-score.')


def score(data, runs, epochs, ids, recording_sizes):
    results = {}
    for epoch in epochs:
        results[epoch] = {}
        for g in GROUPS:
            path = runs[g] / f'monitor_val_actual_raw_epoch{epoch:03d}'
            stored = read(path / 'metrics.json')
            with redirect_stdout(io.StringIO()):
                whole = score_subset(data, path, ids['val1045'], modality='sonar')
                nested = score_subset(data, path, ids['val600'], modality='sonar')
            compare_metrics(whole, stored, recording_sizes['val1045'], 'val1045')
            compare_metrics(nested, None, recording_sizes['val600'], 'val600')
            results[epoch][g] = {'val1045': whole, 'val600': nested}
    return results


def format_pair(a, b):
    return f'{a:.2%} / {b:.2%} / {100 * (b - a):+.2f} 点'


def format_weak(result):
    category = min(CLASSES, key=lambda name: result['per_class'][name]['mAP'])
    return f'{CLASS_LABELS[category]} {result["per_class"][category]["mAP"]:.2%}'


def render(results, candidate, full):
    last = max(results)
    lines = ['# Train1800 声呐 A/B 录音级开发对照', '',
             f'训练清单为 `{candidate}`，三类各 600 对。A 为纯声呐 YOLOX-S，B 使用固定相机 M Top-1 KD。'
             '两组均在同一张 5090 上训练。评价使用固定节点 actual raw，推理只输入声呐。'
             'Val600 是 Val1045 内的每类 200 对子集，两个集合覆盖同样的 11 条录音。', '']
    for scope in SUBSET_COUNTS:
        lines += [f'## {scope.capitalize()}', '',
                  '| 轮次 | 步数 | mAP A / B / B−A | AP50 A / B / B−A | AP75 A / B / B−A | 最弱类 A / B |',
                  '|---:|---:|---:|---:|---:|---|']
        for epoch, values in results.items():
            a, b = (values[g][scope] for g in GROUPS)
            pairs = [format_pair(a['pooled'][key], b['pooled'][key]) for key in KEYS[:3]]
            lines.append('| ' + ' | '.join([str(epoch), f'{epoch * STEPS:,}', *pairs,
                                            f'{format_weak(a)} / {format_weak(b)}']) + ' |')
        a, b = (results[last][g][scope] for g in GROUPS)
        lines += ['', f'### 第 {last} 轮逐类与总体召回', '',
                  '| 类别 | mAP A / B / B−A | AP50 A / B / B−A | AP75 A / B / B−A | AR1 A / B / B−A | AR100 A / B / B−A |',
                  '|---|---:|---:|---:|---:|---:|']
        for category in CLASSES:
            cells = [format_pair(a['per_class'][category][key], b['per_class'][category][key]) for key in KEYS]
            lines.append('| ' + ' | '.join([CLASS_LABELS[category], *cells]) + ' |')
        lines.append('| ' + ' | '.join(['总体', *(format_pair(a['pooled'][key], b['pooled'][key]) for key in KEYS)]) + ' |')
        lines += ['', f'### 第 {last} 轮逐录音', '',
                  '| 录音 | 图像数 | AP A / B / B−A | AP50 A / B / B−A | AP75 A / B / B−A |',
                  '|---|---:|---:|---:|---:|']
        for recording, left in a['per_recording'].items():
            right = b['per_recording'][recording]
            cells = [format_pair(left['metrics'][key], right['metrics'][key]) for key in KEYS[:3]]
            lines.append('| ' + ' | '.join([recording, str(left['images']), *cells]) + ' |')
        lines.append('')
    if full:
        a, b = (results[50][g]['val1045']['pooled'] for g in GROUPS)
        lines += ['## 与 Train3872 末轮对照', '',
                  '两次评价使用相同 Val1045。Train3872 的 24,200 步和 Train1800 的 11,250 步同时改变了更新预算与成员。', '',
                  '| 指标 | Train3872 A / B / B−A | Train1800 A / B / B−A |', '|---|---:|---:|']
        for key in KEYS:
            old = format_pair(full['a'][key], full['b'][key])
            lines.append(f'| {key} | {old} | {format_pair(a[key], b[key])} |')
        lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'manifest', 'student-manifest', 'a', 'b', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--epochs', type=int, nargs='+', default=EPOCHS)
    parser.add_argument('--full', type=Path, help='Previous Train3872 Val1045 report.json for the end-point comparison')
    args = parser.parse_args()
    epochs = tuple(args.epochs)
    check(epochs == EPOCHS[:len(epochs)] and args.output.suffix == '.md',
          'Use a fixed checkpoint prefix 10, 10 20, or 10 20 50 and a .md output path.')
    check(not args.full or epochs == EPOCHS, 'The full-data comparison requires the completed 50-epoch run.')
    freeze, selection, ids, sizes = validate_data(args.data, args.manifest, args.student_manifest)
    runs = {g: getattr(args, g) for g in GROUPS}
    statuses, contract = validate_runs(runs, selection, freeze, args.student_manifest, epochs)
    results = score(args.data, runs, epochs, ids, sizes)
    full = None
    if args.full:
        reference = read(args.full)
        for g in GROUPS:
            prior = reference['status'][g]
            check(prior['dataset_sha256'] == freeze['dataset_sha256'] and prior['gpu'] == CUDA_GPU
                  and prior['updates'] == 24200 and prior['completed_epochs'] == 50,
                  'Train3872 comparison does not match the same-GPU Val1045 reference.')
            check(reference['epochs']['50'][g]['counts']['images'] == 1045, 'Reference Val1045 count differs.')
        full = {g: reference['epochs']['50'][g]['pooled'] for g in GROUPS}
    report = dict(candidate=selection['candidate'], candidate_manifest_sha256=sha(args.manifest),
                  student_manifest_sha256=sha(args.student_manifest),
                  sonar_val_gt_sha256=selection['files']['sonar-val-coco.json'], checkpoint_epochs=epochs,
                  status=statuses, training_contract=contract, metrics=results, full_comparison=full)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output.with_suffix('.json'), json.dumps(report, indent=2, allow_nan=False) + '\n')
    write(args.output, render(results, selection['candidate'], full))
    print(args.output)


if __name__ == '__main__':
    main()
