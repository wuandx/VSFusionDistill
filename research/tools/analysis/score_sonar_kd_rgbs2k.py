"""Lock RGBS2K student weights and score the frozen external mechanism."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
from math import ceil, isclose
from pathlib import Path

from pycocotools.coco import COCO

from diagnose_sonar_kd_teacher_availability import best
from evaluate_sonar_recording_holdout import evaluate
from prepare_scene_baselines import dump, sha
from recording_repartition_runtime import read
from score_sonar_kd_development import iou, score


def lock(root, output):
    release = read(root / 'freeze.json')
    selection = read(root / 'student-selection.json')
    count = release['counts']['train']
    files = ('raw_epoch_50.pth', 'epoch_50.pth', 'resolved_config.py')
    models = {}
    for seed in (0, 1):
        checks = [read(root / f'seed-{seed}/{method}/preflight/status.json')['checks'] for method in ('a', 'c')]
        left, right = checks
        assert left['first_epoch_sampler_sha256'] == right['first_epoch_sampler_sha256']
        for batch in ('full', 'tail'):
            assert left[f'{batch}_mirrors'] == right[f'{batch}_mirrors']
            baseline, candidate = (s[f'{batch}_hard_losses'] for s in checks)
            assert baseline.keys() == candidate.keys()
            assert all(isclose(v, candidate[k], rel_tol=1e-5, abs_tol=1e-5) for k, v in baseline.items())
        for method in ('a', 'c'):
            key = f'seed-{seed}/{method}'
            branch = root / key / 'train'
            status = read(branch / 'status.json')
            assert (status['status'], status['updates'], status['completed_epochs'], status['seed']) == (
                'completed', 50 * ceil(count/8), 50, seed)
            assert status['source_freeze_sha256'] == sha(root / 'freeze.json')
            if method == 'c':
                assert status['teacher_sha256'] == selection['teacher_sha256']
            identities = {f: sha(branch / f) for f in files}
            assert identities['raw_epoch_50.pth'] == status['raw_sha256']
            assert identities['epoch_50.pth'] == status['checkpoint_sha256']
            models[key] = identities
    assert not output.exists()
    dump(output, dict(models=models, source_freeze_sha256=sha(root / 'freeze.json'),
                      protocol_sha256=sha(root / 'protocol.md'), student_selection_sha256=sha(root / 'student-selection.json')))


def summarize(gt_file, manifest, files, destination):
    stored = read(gt_file)
    thresholds = manifest['small_relative_area_by_class']
    annotations = {a['image_id']: a for a in stored['annotations']}
    widths = {im['id']: im['width']*im['height'] for im in stored['images']}
    assert len(annotations) == len(stored['annotations']) == len(widths)
    assert annotations.keys() == widths.keys()
    small = {key for key, a in annotations.items() if a['area'] / widths[key] < thresholds[str(a['category_id'])]}
    assert small, 'The frozen small-target thresholds select no images.'
    with redirect_stdout(StringIO()):
        gt = COCO(str(gt_file))
    small_by_class = {str(c): {i for i in small if annotations[i]['category_id'] == c} for c in gt.cats}
    groups = {}
    for method, file in files.items():
        rows = read(file)
        ranks = []
        for row in rows:
            a = annotations[row['image_id']]
            overlap = iou(a['bbox'], row['bbox']) if a['category_id'] == row['category_id'] else 0.
            ranks.append(dict(row, score=overlap))
        best_iou = best(annotations, rows)
        by_class = {}
        for category, ids in small_by_class.items():
            if ids:
                selected = [int(category)]
                by_class[category] = dict(actual=score(gt, rows, small, categories=selected),
                                          ideal=score(gt, ranks, small, categories=selected),
                                          same75=sum(best_iou[i] >= .75 for i in ids))
        groups[method] = dict(prediction_sha256=sha(file), overall=score(gt, rows, annotations),
                              small=score(gt, rows, small), small_ideal=score(gt, ranks, small),
                              small_iou75=sum(best_iou[i] >= .75 for i in small), small_by_class=by_class)
    dump(destination, dict(gt_sha256=sha(gt_file), small_ids=sorted(small),
                           small_counts_by_class={c: len(ids) for c, ids in small_by_class.items()}, models=groups))


def run(args):
    root = args.root
    if args.mode == 'lock':
        return lock(root, args.output)
    locked = read(args.weight_lock)
    assert locked['source_freeze_sha256'] == sha(root / 'freeze.json')
    assert locked['protocol_sha256'] == sha(root / 'protocol.md')
    manifest = read(root / 'freeze.json')
    if args.mode == 'development':
        files = {k: root / k / 'train/monitor_val_actual_raw_epoch050/predictions.json' for k in locked['models']}
        return summarize(root / 'sonar-data/sonar-val-coco.json', manifest, files, args.output)
    holdout = args.holdout.resolve()
    test_manifest = holdout / 'freeze.json'
    test = read(test_manifest)
    assert test['official_test_read'] and test['weight_lock_sha256'] == sha(args.weight_lock)
    assert test['train_freeze_sha256'] == locked['source_freeze_sha256']
    data = holdout / 'sonar-holdout-data'
    gt_file = data / 'sonar-holdout-coco.json'
    gt = read(gt_file)
    options = dict(count=test['counts']['holdout'], recordings={im['recording'] for im in gt['images']},
                   categories={a['category_id'] for a in gt['annotations']}, image_ids=[im['id'] for im in gt['images']])
    args.output.mkdir()
    files = {}
    for key in locked['models']:
        destination = args.output / key
        evaluate(root / key / 'train', data, args.repo, destination, args.weight_lock, key, test_manifest, selection=options)
        files[key] = destination / 'predictions.json'
    summarize(gt_file, manifest, files, args.output / 'summary.json')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('lock', 'development', 'holdout'))
    for flag in ('root', 'repo', 'output', 'holdout', 'weight-lock'):
        parser.add_argument(f'--{flag}', type=Path, required=flag in ('root', 'output'))
    run(parser.parse_args())
