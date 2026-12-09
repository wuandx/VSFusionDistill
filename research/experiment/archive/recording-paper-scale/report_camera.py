"""Compare the paper-scale camera teachers at fixed validation epochs."""
import argparse
import json
from hashlib import sha256
from pathlib import Path


CANDIDATES = ('uniform', 'optical-quality', 'quality-coverage')
VAL_COUNTS = (1045, 600)


def read(path):
    return json.loads(path.read_bytes())


def measure(root, candidate, stage, epoch, manifest_sha, recordings):
    root = root / candidate / stage
    status = read(root / 'status.json')
    assert status['status'] == 'completed' and status['updates'] == 225 * (20 if stage == 'pilot' else 50)
    assert status['manifest_sha256'] == manifest_sha and status['test_content_read'] is False
    assert status['identity']['candidate'] == candidate
    path = root / f'monitor_val_actual_raw_epoch{epoch:03d}'
    metrics = [read(path / file) for file in ('metrics.json', 'val600-metrics.json')]
    for stats, count in zip(metrics, VAL_COUNTS):
        assert stats['counts']['images'] == stats['counts']['gt'] == count
        assert len(stats['per_class']) == 3
        assert set(stats['per_recording']) == recordings
    return dict(zip(('val1045', 'val600'), metrics))


def qualifies(candidate, control):
    both = all(candidate[split]['pooled']['mAP'] >= control[split]['pooled']['mAP']
               for split in ('val1045', 'val600'))
    improved = candidate['val1045']['pooled']['mAP'] > control['val1045']['pooled']['mAP']
    classes_safe = all(candidate['val1045']['per_class'][label]['mAP'] >= before['mAP'] - .03
                       for label, before in control['val1045']['per_class'].items())
    return both and improved and classes_safe


def pick(pilot, candidates):
    control = pilot['uniform']

    def ranking(name):
        stats = pilot[name]['val1045']
        return (qualifies(pilot[name], control), stats['pooled']['mAP'],
                min(row['mAP'] for row in stats['per_class'].values()),
                len(candidates[name]['per_recording']))

    return max(CANDIDATES[1:], key=ranking)


def render(results):
    rows = ['# 论文规模相机教师 Val 对照', '',
            '| 轮次 | 清单 | Val1045 mAP | AP50 | AP75 | AR1 | 最弱类 AP | Val600 mAP |',
            '|---:|---|---:|---:|---:|---:|---:|---:|']
    for epoch, candidates in results['epochs'].items():
        for name, value in candidates.items():
            scores = value['val1045']['pooled']
            weakest = min(value['val1045']['per_class'].values(), key=lambda entry: entry['mAP'])
            numbers = (*[scores[key] for key in ('mAP', 'AP50', 'AP75', 'AR1')],
                       weakest['mAP'], value['val600']['pooled']['mAP'])
            rows.append('| ' + ' | '.join((str(epoch), name, *(f'{v:.2%}' for v in numbers))) + ' |')
    rows += ['', f"按预登记规则续训 `uniform` 与 `{results['shortlist']}`。"]
    if 'limited_pilot_improved' in results:
        rule = '达到补测的短训改善门槛，续训至第 50 轮。' if results['limited_pilot_improved'] else '未达到补测的短训改善门槛。'
        rows += [f'`limited-filter` {rule}']
    final = results['epochs'].get(50)
    if final:
        teacher = results['teacher']
        outcome = '通过末轮改善判据。' if results['final_improved'] else '筛选组未通过全部末轮改善判据，按主验证集 mAP 选择作诊断。'
        rows += ['', f"{outcome}采用 `{teacher}`。{results['gate_message']}"]
        full = results['train3872_reference']
        labels = ' | '.join(final)
        rows += ['', '## 固定 Val1045 的第 50 轮逐类 AP', '',
                 f'| 类别 | Train3872 | {labels} |', '|---|---:|' + '---:|' * len(final)]
        for name, entry in full['per_class'].items():
            values = ' | '.join(f"{row['val1045']['per_class'][name]['mAP']:.2%}" for row in final.values())
            rows.append(f"| {name} | {entry['mAP']:.2%} | {values} |")
        uniform_records = final['uniform']['val1045']['per_recording']
        rows += ['', '## 固定 Val1045 的第 50 轮逐录音 AP', '',
                 f'| 录音 | GT | {labels} |', '|---|---:|' + '---:|' * len(final)]
        for name, control in uniform_records.items():
            values = ' | '.join(f"{row['val1045']['per_recording'][name]['metrics']['mAP']:.2%}"
                                for row in final.values())
            rows.append(f"| {name} | {control['gt']} | {values} |")
        full600 = results['train3872_val600_reference']['pooled']['mAP']
        rows += ['', f"Train3872 相机参考的 Val1045、Val600 pooled mAP 为 "
                 f"{full['pooled']['mAP']:.2%}、{full600:.2%}，训练步数为 24,200。"
                 'Train1800 统一使用 11,250 步的日程。']
    rows += ['', '两个验证规模使用相同录音与标注。逐类和逐录音读数见 JSON。']
    return '\n'.join(rows) + '\n'


def report(run, manifest_path, finish=False, limited_manifest=None):
    manifest = read(manifest_path)
    checksum = sha256(manifest_path.read_bytes()).hexdigest()
    recordings = set(manifest['val600_per_recording'])
    epochs = {epoch: {name: measure(run, name, 'pilot', epoch, checksum, recordings)
                      for name in CANDIDATES} for epoch in (10, 20)}
    initial = [read(run / name / 'pilot/status.json')['initial_model_sha256'] for name in CANDIDATES]
    assert len(set(initial)) == 1 and len(initial[0]) == 64
    shortlisted = pick(epochs[20], manifest['candidates'])
    report_data = dict(manifest_sha256=checksum, initial_model_sha256=initial[0], epochs=epochs,
                       shortlist=shortlisted,
                       pilot_improved=qualifies(epochs[20][shortlisted], epochs[20]['uniform']))
    finishers = {'uniform': checksum, shortlisted: checksum}
    if limited_manifest:
        assert not report_data['pilot_improved']
        limited = read(limited_manifest)
        assert limited['primary_manifest_sha256'] == checksum
        assert limited['val600_sample_ids'] == manifest['val600_sample_ids']
        limited_sha = sha256(limited_manifest.read_bytes()).hexdigest()
        candidate = 'limited-filter'
        for epoch in (10, 20):
            epochs[epoch][candidate] = measure(run, candidate, 'pilot', epoch, limited_sha, recordings)
        assert read(run / candidate / 'pilot/status.json')['initial_model_sha256'] == initial[0]
        limited_improved = qualifies(epochs[20][candidate], epochs[20]['uniform'])
        report_data.update(limited_pilot_improved=limited_improved, limited_manifest_sha256=limited_sha)
        if limited_improved:
            finishers[candidate] = limited_sha
    if finish:
        epochs[50] = {name: measure(run, name, 'continue', 50, digest, recordings)
                      for name, digest in finishers.items()}
        for name in epochs[50]:
            past = read(run / name / 'pilot/status.json')
            resumed = read(run / name / 'continue/status.json')
            assert past['checkpoint_sha256'] == resumed['parent_checkpoint_sha256']
            assert resumed['resumed_updates'] == 4500 and past['identity'] == resumed['identity']
        passing = [name for name, value in epochs[50].items() if qualifies(value, epochs[50]['uniform'])]
        teacher = max(passing or epochs[50], key=lambda name: epochs[50][name]['val1045']['pooled']['mAP'])
        result = epochs[50][teacher]['val1045']
        gate = result['pooled']['mAP'] >= .80 and result['pooled']['AP50'] >= .95 and all(
            row['AP50'] >= .90 for row in result['per_class'].values())
        reference = read(run.parent / 'recording-repartition-5890/evaluation/val-teacher/metrics.json')
        assert reference['counts']['images'] == reference['counts']['gt'] == 1045
        subset_reference = read(run / 'full-teacher-val600-metrics.json')
        assert subset_reference['manifest_sha256'] == checksum
        assert subset_reference['counts']['images'] == subset_reference['counts']['gt'] == 600
        report_data.update(teacher=teacher, final_improved=bool(passing), sonar_gate=gate,
                           train3872_reference=reference, train3872_val600_reference=subset_reference,
                           gate_message='达到声呐 A/B 的教师门槛。' if gate else '教师门槛未通过。')
    (run / 'camera-report.json').write_text(json.dumps(report_data, indent=2, ensure_ascii=False,
                                                     allow_nan=False) + '\n', encoding='utf-8')
    (run / 'camera-report.md').write_text(render(report_data), encoding='utf-8')
    return report_data


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--limited-manifest', type=Path)
    p.add_argument('--finish', action='store_true')
    args = p.parse_args()
    results = report(args.run, args.manifest, args.finish, args.limited_manifest)
    if args.finish:
        print(f"{results['teacher']} sonar_gate={results['sonar_gate']}")
    else:
        print(f"{results['shortlist']} pilot_improved={results['pilot_improved']}")
        if args.limited_manifest:
            print(f"limited-filter pilot_improved={results['limited_pilot_improved']}")
