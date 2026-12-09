"""Compare finished Train2315 bbox-KD arms and their candidate geometry."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from prepare_scene_baselines import dump, sha
from recording_repartition_runtime import read
from score_sonar_kd_development import iou, score


METHODS = ('a', 'b', 'b-no-box', 'b-box')


def run(args):
    root = args.root
    ground_truth = root / 'sonar-data/sonar-val-coco.json'
    release = read(root / 'sonar-data/dataset-freeze.json')
    with redirect_stdout(StringIO()):
        gt = COCO(str(ground_truth))
    assert len(gt.imgs) == len(gt.anns) == 725
    annotations = {row['image_id']: row for row in gt.anns.values()}
    cohorts = defaultdict(list)
    for image_id, image in gt.imgs.items():
        cohorts[image['recording']].append(image_id)
    stages = {'overall': set(gt.imgs), 'small': set(), 'large': set()}
    for ids in cohorts.values():
        order = sorted(ids, key=lambda i: (annotations[i]['area'] / (gt.imgs[i]['width'] * gt.imgs[i]['height']),
                                            gt.imgs[i]['sample']))
        count = len(ids) // 3
        stages['small'].update(order[:count])
        stages['large'].update(order[-count:])
    assert len(stages['small']) == len(stages['large']) == 239
    train = root / f'seed-{args.seed}'
    results, geometry = {}, {}
    reference = read(train / 'a/train/status.json')
    init = read(train / 'a/train/inputs.json')['evidence']['checkpoint_sha256']
    for name in args.methods:
        arm = train / name / 'train'
        status = read(arm / 'status.json')
        assert (status['status'], status['updates'], status['completed_epochs'], status['seed']) == (
            'completed', 14500, 50, args.seed)
        for key in ('gpu', 'dataset_sha256', 'source_freeze_sha256'):
            assert status[key] == reference[key]
        assert read(arm / 'inputs.json')['evidence']['checkpoint_sha256'] == init
        assert status['raw_sha256'] == sha(arm / 'raw_epoch_50.pth')
        assert release['dataset_sha256'] == status['dataset_sha256']
        score_dir = arm / 'monitor_val_actual_raw_epoch050'
        pred_file = score_dir / 'predictions.json'
        predictions = read(pred_file)
        covered = {}
        for p in predictions:
            annotation = annotations[p['image_id']]
            if p['category_id'] == annotation['category_id']:
                sid = p['image_id']
                overlap = iou(p['bbox'], annotation['bbox'])
                if sid not in covered or overlap > covered[sid][0]:
                    covered[sid] = (overlap, p['bbox'])
        geometry[name] = covered
        model = {}
        for partition, ids in stages.items():
            result = score(gt, predictions, ids)
            model[partition] = dict(result, **{f'candidate{int(100*tau)}': sum(
                sid in covered and covered[sid][0] >= tau for sid in ids) for tau in (.5, .75, .9)})
        for key in ('mAP', 'AP50', 'AP75'):
            assert abs(model['overall'][key] - read(score_dir / 'metrics.json')['pooled'][key]) < 1e-9
        results[name] = dict(scores=model, predictions_sha256=sha(pred_file), raw_sha256=status['raw_sha256'])

    for partition, ids in stages.items():
        common = [i for i in sorted(ids) if all(i in geometry[name] and geometry[name][i][0] >= .5 for name in args.methods)]
        for name, boxes in geometry.items():
            residuals = []
            for i in common:
                x, y, w, h = boxes[i][1]
                a, b, c, d = annotations[i]['bbox']
                residuals.append([abs(x+w/2-a-c/2)/c, abs(y+h/2-b-d/2)/d, abs(w/c-1), abs(h/d-1)])
            summary = results[name]['scores'][partition]
            summary['common_candidate50_count'] = len(common)
            summary['common_median_relative_center_width_height_errors'] = np.median(residuals, axis=0).tolist() if common else []
    dump(args.output, dict(seed=args.seed, gt_sha256=sha(ground_truth), groups=results))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=(0, 1), required=True)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    args = parser.parse_args()
    assert 'a' in args.methods
    run(args)
