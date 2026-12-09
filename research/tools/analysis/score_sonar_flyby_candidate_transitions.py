"""Compare same-image post-NMS geometry and category coverage on the flyby recordings."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from score_sonar_kd_development import digest, iou, read
from prepare_scene_baselines import dump


def candidates(folder, seed, method, annotations, gt_hash):
    arm = folder / f'seed-{seed}' / method
    file = arm / 'predictions.json'
    identity = read(arm / 'summary.json')
    pred_hash = digest(file)
    assert identity['gt_sha256'] == gt_hash and identity['predictions_sha256'] == pred_hash
    best_iou = defaultdict(float)
    for pred in read(file):
        image_id = pred['image_id']
        truth = annotations[image_id]
        key = image_id, pred['category_id'] == truth['category_id']
        best_iou[key] = max(best_iou[key], iou(pred['bbox'], truth['bbox']))
    return best_iou, pred_hash


def state(best_iou, image_id, threshold):
    if best_iou[image_id, True] >= threshold:
        return 'same_class'
    if best_iou[image_id, False] >= threshold:
        return 'wrong_class_only'
    return 'none_at_iou'


def compare(left, right, image_ids, threshold):
    transitions = Counter((state(left, i, threshold), state(right, i, threshold)) for i in image_ids)
    states = ('same_class', 'wrong_class_only', 'none_at_iou')
    return {before: {after: transitions[before, after] for after in states} for before in states}


def run(args):
    ground_truth = args.core / 'sonar-holdout-coco.json'
    gt_hash = digest(ground_truth)
    gt = read(ground_truth)
    annotations = {a['image_id']: a for a in gt['annotations']}
    assert len(annotations) == len(gt['images']) == 224
    groups = defaultdict(list)
    for image in gt['images']:
        groups[image['recording']].append(image['id'])
        groups['all'].append(image['id'])
    assert len(groups) == 4
    methods = {'b': args.core, 'c': args.core}
    if args.objectness:
        methods['c-obj'] = args.objectness

    results = {}
    for seed in (0, 1):
        base, base_hash = candidates(args.core, seed, 'a', annotations, gt_hash)
        if args.objectness:
            repeat, _ = candidates(args.objectness, seed, 'a', annotations, gt_hash)
            assert base == repeat
        arms = {}
        for name, folder in methods.items():
            kd, kd_hash = candidates(folder, seed, name, annotations, gt_hash)
            arms[name] = dict(prediction_sha256=kd_hash, transitions={
                rec: {str(t): compare(base, kd, ids, t) for t in (.5, .75, .90)} for rec, ids in groups.items()})
        results[str(seed)] = dict(baseline_sha256=base_hash, arms=arms)
    dump(args.output, dict(gt_sha256=gt_hash, seeds=results))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--core', required=True, type=Path)
    parser.add_argument('--objectness', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args())
