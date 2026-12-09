"""Lock same-device flyby checkpoints and compare the fixed 224-frame holdout."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from math import isclose
from pathlib import Path
import sys

from diagnose_sonar_kd_teacher_availability import best
from evaluate_sonar_recording_holdout import coverage, evaluate
from prepare_scene_baselines import dump, sha
from recording_repartition_runtime import read
from score_sonar_kd_development import score


def ordinary_scores(root, val_predictions):
    from pycocotools.coco import COCO

    ground_truth = root / 'sonar-data/sonar-val-coco.json'
    val = read(ground_truth)
    by_class = defaultdict(set)
    for image in val['images']:
        label, setting, direction = image['scene'].split('|')
        if (setting, direction) == ('standard', 'L_to_R'):
            by_class[label].add(image['recording'])
    assert len(by_class) == 3
    recordings = {min(group) for group in by_class.values()}
    ids = {im['id'] for im in val['images'] if im['recording'] in recordings}
    with redirect_stdout(StringIO()):
        gt = COCO(str(ground_truth))
    return dict(recordings=sorted(recordings), n=len(ids), **score(gt, read(val_predictions), ids))


def score_camera(train, data, repo, output, freeze):
    sys.path.insert(0, str(repo))
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules

    from aodet.cuda_compat import install_nms_cpu_fallback
    from camera_baseline_runtime import evaluate_val

    status = read(train / 'status.json')
    assert (status['status'], status['completed_epochs'], status['updates']) == ('completed', 50, 13100)
    assert status['identity']['source_freeze_sha256'] == sha(freeze)
    release = read(data / 'dataset-freeze.json')
    assert release['source_freeze_sha256'] == sha(freeze) and release['counts'] == {'holdout': 224}
    ledger_path = data / 'files-sha256.json'
    assert sha(ledger_path) == release['dataset_sha256']
    assert all(sha(data / n) == h for n, h in read(ledger_path).items())
    weights = train / 'raw_epoch_50.pth'
    assert sha(weights) == status['raw_sha256']
    cfg = Config.fromfile(str(train / 'resolved_config.py'), import_custom_modules=False)
    assert cfg.model.camera_head is not None and cfg.model.uncoupled_sonar_head is None
    spec = deepcopy(cfg.train_dataloader)
    spec.sampler.shuffle = False
    spec.dataset.ann_file = str(data / 'camera-holdout-dataset.json')
    spec.dataset.pipeline = deepcopy(cfg.test_pipeline)
    register_all_modules()
    import_modules_from_strings(**cfg.custom_imports)
    init_default_scope(cfg.default_scope)
    install_nms_cpu_fallback()
    raw = torch.load(weights, map_location='cpu', weights_only=True)
    assert raw['workflow_weight_identity']['parent_sha256'] == status['checkpoint_sha256']
    model = MODELS.build(cfg.model)
    model.load_state_dict(raw['state_dict'], strict=True)
    model = model.cuda()
    loader = Runner.build_dataloader(spec, seed=0)
    assert len(loader.dataset) == 224
    output.mkdir()
    result = evaluate_val(model, loader, data / 'camera-holdout-coco.json', output)
    assert result['counts']['images'] == result['counts']['gt'] == 224


def run(args):
    root = args.root
    freeze = root / 'freeze.json'
    manifest = read(freeze)
    selection = dict(count=manifest['counts']['holdout'], recordings=manifest['held_recordings'], categories=[1, 2, 3],
                     image_ids=[r['image']['id'] for r in manifest['modalities']['sonar']['holdout']])
    models = {}
    for seed in (0, 1):
        reference = read(root / f'seed-{seed}/a/preflight/status.json')['checks']
        for method in args.methods:
            key = f'seed-{seed}/{method}'
            train = root / key / 'train'
            status = read(train / 'status.json')
            assert (status['status'], status['updates'], status['completed_epochs'], status['seed']) == (
                'completed', 13100, 50, seed), key
            assert status['source_freeze_sha256'] == sha(freeze)
            models[key] = {name: sha(train / name) for name in ('raw_epoch_50.pth', 'epoch_50.pth', 'resolved_config.py')}
            assert models[key]['raw_epoch_50.pth'] == status['raw_sha256']
            assert models[key]['epoch_50.pth'] == status['checkpoint_sha256']
            checks = read(train.parent / 'preflight/status.json')['checks']
            assert checks['first_epoch_sampler_sha256'] == reference['first_epoch_sampler_sha256']
            for label in ('full', 'tail'):
                assert checks[f'{label}_mirrors'] == reference[f'{label}_mirrors']
                losses, target = checks[f'{label}_hard_losses'], reference[f'{label}_hard_losses']
                assert losses.keys() == target.keys()
                assert all(isclose(loss, target[k], rel_tol=1e-5, abs_tol=1e-5) for k, loss in losses.items())
    student_keys = list(models)
    if args.teacher_check:
        train = root / 't/train'
        status = read(train / 'status.json')
        assert (status['status'], status['updates'], status['completed_epochs']) == ('completed', 13100, 50)
        assert status['source_freeze_sha256'] == sha(freeze)
        models['t'] = {name: sha(train / name) for name in ('raw_epoch_50.pth', 'epoch_50.pth', 'resolved_config.py')}
        assert models['t']['raw_epoch_50.pth'] == status['raw_sha256']
        assert models['t']['epoch_50.pth'] == status['checkpoint_sha256']
    args.output.mkdir()
    checked = args.output / 'weights-freeze.json'
    dump(checked, dict(models=models, protocol_sha256=sha(root / 'protocol.md'), source_freeze_sha256=sha(freeze)))
    holdout = read(root / 'holdout-data/sonar-holdout-coco.json')
    scores = {}
    for key in student_keys:
        train = root / key / 'train'
        destination = args.output / key
        evaluate(train, root / 'holdout-data', args.repo, destination, checked, key, freeze, selection=selection)
        outcome = read(destination / 'summary.json')
        predictions = read(destination / 'predictions.json')
        by_recording = {}
        for recording in selection['recordings']:
            images = [im for im in holdout['images'] if im['recording'] == recording]
            ids = {im['id'] for im in images}
            ground_truth = dict(holdout, images=images, annotations=[a for a in holdout['annotations'] if a['image_id'] in ids])
            geometry = coverage(ground_truth, [p for p in predictions if p['image_id'] in ids])
            by_recording[recording] = {k: v for k, v in geometry.items() if k != 'rows'}
        scores[key] = dict(holdout=outcome['pooled'], candidates=by_recording,
                          ordinary=ordinary_scores(root, train / 'monitor_val_actual_raw_epoch050/predictions.json'))
    deltas = {}
    for key, value in scores.items():
        seed, method = key.split('/')
        if method == 'a':
            continue
        baseline = scores[f'{seed}/a']
        deltas[key] = {split: {metric: value[split][metric] - baseline[split][metric]
                               for metric in ('mAP', 'AP50', 'AP75', 'AP90')} for split in ('holdout', 'ordinary')}
    dump(args.output / 'comparisons.json', dict(scores=scores, deltas=deltas))
    if args.teacher_check:
        evaluate(root / 't/train', root / 'holdout-data', args.repo, args.output / 't', checked, 't', freeze, selection=selection)
        optical = root / 'camera-holdout-data'
        score_camera(root / 'camera-teacher/train', optical, args.repo, args.output / 'camera-teacher', freeze)
        sonar_gt = {a['image_id']: a for a in holdout['annotations']}
        camera_gt = {a['image_id']: a for a in read(optical / 'camera-holdout-coco.json')['annotations']}
        assert {key: value['category_id'] for key, value in sonar_gt.items()} == {
            key: value['category_id'] for key, value in camera_gt.items()}
        source = {im['id']: im['recording'] for im in holdout['images']}
        sonar_hits = best(sonar_gt, read(args.output / 't/predictions.json'))
        camera_hits = best(camera_gt, read(args.output / 'camera-teacher/predictions.json'))
        teacher = {}
        for seed in (0, 1):
            a_hits = best(sonar_gt, read(args.output / f'seed-{seed}/a/predictions.json'))
            teacher[str(seed)] = {}
            for rec in selection['recordings']:
                teacher[str(seed)][rec] = {}
                for threshold in (.5, .75, .90):
                    misses = [i for i, group in source.items() if group == rec and a_hits[i] < threshold]
                    teacher[str(seed)][rec][str(threshold)] = dict(
                        a_misses=len(misses), sonar=sum(sonar_hits[i] >= threshold for i in misses),
                        camera_at_50=sum(camera_hits[i] >= .5 for i in misses))
        dump(args.output / 'teacher-availability.json', teacher)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'repo', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', default=['a', 'b', 'c'])
    parser.add_argument('--teacher-check', action='store_true')
    args = parser.parse_args()
    assert 'a' in args.methods
    run(args)
