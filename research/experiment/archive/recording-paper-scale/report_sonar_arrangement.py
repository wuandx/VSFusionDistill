"""Compare two pure-sonar Train1800 arrangements at their fixed early checkpoints."""

import argparse
import json
import math
from pathlib import Path
import re

from report_sonar_ab import (
    CLASS_LABELS, CLASSES, CUDA_GPU, KEYS, ROOT, STEPS, SUBSET_COUNTS,
    check, format_pair, format_weak, read, score, sha, validate_data, write,
)


EPOCHS = (10, 20)
TOTAL_STEPS = 11250
PLAN = ROOT / 'experiment/plans/recording-paper-scale-sonar-uniform.md'


def load_run(data, manifest, directory, role, epochs):
    student_path = directory.parent / 'student-manifest.json'
    freeze, selection, ids, sizes = validate_data(data, manifest, student_path)
    status = read(directory / 'status.json')
    contract = read(directory / 'training-contract.json')
    check(selection['candidate'] == role and status['group'] == 'a' and not status.get('teacher_sha256'),
          f'{role} must be the declared pure-sonar A run.')
    check(status['gpu'] == CUDA_GPU and status['seed'] == 0 and status['epochs'] == epochs
          and status['steps_per_epoch'] == STEPS and status['total_updates'] == STEPS * epochs
          and status['counts'] == {'train': 1800, 'val': 1045}, f'{role} used an unexpected GPU or update budget.')
    check(status['test_content_read'] is False and status['manifest_sha256'] == sha(student_path)
          and status['dataset_sha256'] == freeze['dataset_sha256']
          and status['source_freeze_sha256'] == freeze['source_freeze_sha256'],
          f'{role} did not use the specified Train/Val data.')
    check(contract['initial_student_sha256'] == selection['initial_student_sha256']
          and contract['seed'] == 0 and contract['batch'] == 8, f'{role} did not use the declared initialization.')
    digests = contract['sampler_sha256_by_epoch']
    check(len(digests) == epochs and all(re.fullmatch(r'[0-9a-f]{64}', item) for item in digests),
          f'{role} has an incomplete sampler contract.')
    check(status['completed_epochs'] >= 20 and status['status'] in ('training', 'completed'),
          f'{role} has not finished the 20-epoch checkpoint.')
    if role == 'uniform':
        last_step = 20 * STEPS - 1
        lr = .0000625 + (.00125 - .0000625) * (1 + math.cos(math.pi * last_step / (TOTAL_STEPS - 1))) / 2
        check(status['status'] == 'completed' and status['completed_epochs'] == 20
              and status['updates'] == STEPS * 20 and status['schedule_updates'] == TOTAL_STEPS,
              'Uniform A must end at step 4,500 on the full cosine schedule.')
        check(math.isclose(status['first_lr'], .00125, rel_tol=0, abs_tol=1e-14)
              and math.isclose(status['last_lr'], lr, rel_tol=0, abs_tol=1e-14), 'Uniform A learning-rate endpoints differ.')
        check(all(re.fullmatch(r'[0-9a-f]{64}', status[key]) for key in ('raw_sha256', 'checkpoint_sha256')),
              'Uniform A is missing the final weight identities.')
        check(all(status[key] == selection[key] for key in ('plan_sha256', 'reference_training_contract_sha256')),
              'Uniform A status does not match its pre-registered plan or reference contract.')
    return status, contract, selection, ids, sizes


def render(result):
    lines = ['# Train1800 纯声呐训练清单对照', '',
             '两组各用 1,800 对、每类 600 对。均匀组覆盖 34 条录音，覆盖组覆盖 15 条。'
             '使用同一张 5090、相同起点、采样索引顺序和 11,250 步余弦日程的前缀，比较第 10 和第 20 轮 actual raw。'
             'Val600 为 Val1045 内的固定子集，覆盖同样 11 条录音。', '']
    change = {scope: result[20]['b'][scope]['pooled']['mAP'] - result[20]['a'][scope]['pooled']['mAP']
              for scope in SUBSET_COUNTS}
    if change['val1045'] * change['val600'] > 0:
        direction = '提高' if change['val1045'] > 0 else '降低'
        lines += [f'第 20 轮覆盖组在两份 Val 的 mAP 均{direction}，'
                  f'Val1045 为 {100 * change["val1045"]:+.2f} 点，Val600 为 {100 * change["val600"]:+.2f} 点。', '']
    else:
        lines += ['第 20 轮的两份 Val 未得到一致的 mAP 变化方向。', '']
    for scope in SUBSET_COUNTS:
        lines += [f'## {scope.capitalize()}', '',
                  '| 轮次 | 更新步数 | mAP 均匀 / 覆盖 / 覆盖−均匀 | AP50 均匀 / 覆盖 / 差值 | AP75 均匀 / 覆盖 / 差值 | 最弱类均匀 / 覆盖 |',
                  '|---:|---:|---:|---:|---:|---|']
        for epoch, values in result.items():
            u, c = (values[g][scope] for g in ('a', 'b'))
            cells = [format_pair(u['pooled'][key], c['pooled'][key]) for key in KEYS[:3]]
            lines.append('| ' + ' | '.join((str(epoch), f'{epoch * STEPS:,}', *cells,
                                           f'{format_weak(u)} / {format_weak(c)}')) + ' |')
        u, c = (result[20][g][scope] for g in ('a', 'b'))
        deltas = {name: c['per_class'][name]['mAP'] - u['per_class'][name]['mAP'] for name in CLASSES}
        largest = max(deltas, key=lambda name: abs(deltas[name]))
        lines += ['', f'第 20 轮变化最大的类别为{CLASS_LABELS[largest]}（{100 * deltas[largest]:+.2f} 点）。', '',
                  '| 第 20 轮 | 图像数 | AP 均匀 / 覆盖 / 差值 | AP50 均匀 / 覆盖 / 差值 | AP75 均匀 / 覆盖 / 差值 |',
                  '|---|---:|---:|---:|---:|']
        for name in CLASSES:
            cells = [format_pair(u['per_class'][name][key], c['per_class'][name][key]) for key in KEYS[:3]]
            lines.append('| ' + ' | '.join((CLASS_LABELS[name], '—', *cells)) + ' |')
        for name, left in u['per_recording'].items():
            right = c['per_recording'][name]
            cells = [format_pair(left['metrics'][key], right['metrics'][key]) for key in KEYS[:3]]
            lines.append('| ' + ' | '.join((name, str(left['images']), *cells)) + ' |')
        lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'manifest', 'coverage', 'uniform', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    check(args.output.suffix == '.md', 'Expected an output .md path.')
    u_status, u_contract, u_selection, ids, sizes = load_run(args.data, args.manifest, args.uniform, 'uniform', 20)
    c_status, c_contract, c_selection, c_ids, c_sizes = load_run(args.data, args.manifest, args.coverage,
                                                               'quality-coverage', 50)
    check(ids == c_ids and sizes == c_sizes and u_selection['files'] == c_selection['files'],
          'The two runs do not reference the same Val images and ground truth.')
    check(set(u_selection['sample_ids']) != set(c_selection['sample_ids']), 'The two training arrangements are identical.')
    check(u_selection['plan_sha256'] == sha(PLAN)
          and u_selection['reference_training_contract_sha256'] == sha(args.coverage / 'training-contract.json'),
          'Uniform A does not reference the pre-registered plan and coverage A contract.')
    check(all(u_status[k] == c_status[k] for k in ('gpu', 'torch', 'cuda', 'dataloader_workers')),
          'Training environments differ.')
    keys = ('initial_student_sha256', 'initialization_sha256', 'seed', 'batch')
    check(all(u_contract[k] == c_contract[k] for k in keys)
          and u_contract['sampler_sha256_by_epoch'] == c_contract['sampler_sha256_by_epoch'][:20],
          'Initial weights or sampler-index sequence differ.')
    result = score(args.data, {'a': args.uniform, 'b': args.coverage}, EPOCHS, ids, sizes)
    report = {epoch: {'uniform': row['a'], 'quality-coverage': row['b']} for epoch, row in result.items()}
    output = dict(manifest_sha256=sha(args.manifest), plan_sha256=sha(PLAN),
                  sonar_val_gt_sha256=u_selection['files']['sonar-val-coco.json'],
                  status={'uniform': u_status, 'quality-coverage': c_status},
                  sampler_prefix=u_contract['sampler_sha256_by_epoch'], metrics=report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output.with_suffix('.json'), json.dumps(output, indent=2, allow_nan=False) + '\n')
    write(args.output, render(result))
    print(args.output)


if __name__ == '__main__':
    main()
