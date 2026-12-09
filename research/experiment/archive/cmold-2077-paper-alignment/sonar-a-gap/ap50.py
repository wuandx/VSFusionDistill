"""Re-score frozen Val725 detections and check the source of the AP50 deficit."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import sys
from zipfile import ZipFile

from pycocotools.coco import COCO

from audit import ALIGNMENT, FACTORIAL, HERE, digest, read

sys.path.insert(0, str(ALIGNMENT.parent / 'cmold-reproduction-gap/training'))
from viewer_candidate_gap import evaluate, iou, select_ideal


def ground_truth(source, expected):
    contents = source.read_bytes()
    assert digest(contents) == expected
    gt = COCO()
    gt.dataset = json.loads(contents)
    with redirect_stdout(StringIO()):
        gt.createIndex()
    targets = {row['image_id']: row for row in gt.anns.values()}
    assert set(targets) == set(gt.imgs) and len(targets) == len(gt.anns) == 725
    assert len(gt.cats) == 3 and all(not a['iscrowd'] and not a.get('ignore') for a in targets.values())
    return gt, targets


def check_predictions(gt, targets, data, expected_sha, expected_ap50):
    assert digest(data) == expected_sha
    predictions = json.loads(data)
    grouped = defaultdict(list)
    reranked = []
    for p in predictions:
        target = targets[p['image_id']]
        overlap = iou(p['bbox'], target['bbox'])
        same_class = p['category_id'] == target['category_id']
        grouped[p['image_id']].append((p['score'], overlap, same_class))
        reranked.append(dict(p, score=overlap if same_class else 0))

    modes = {
        'actual': predictions,
        'rerank_only': reranked,
        'best_correct_class': select_ideal(predictions, targets, False),
        'best_any_class_relabelled': select_ideal(predictions, targets, True),
    }
    scores = {}
    for key, rows in modes.items():
        result = evaluate(gt, rows, targets)
        scores[key] = {
            'AP50': result['metrics']['AP50'],
            'per_class_AP50': {k: v['50'] for k, v in result['per_class_ap_by_iou'].items()},
        }
    assert abs(scores['actual']['AP50'] - expected_ap50) < 1e-10
    cases = dict(top_pass=0, good_candidate_below_top=0, only_wrong_class=0, no_candidate_at_iou50=0)
    for image in targets:
        group = grouped[image]
        if not any(v[1] >= .50 for v in group):
            cases['no_candidate_at_iou50'] += 1
        elif not any(v[1] >= .50 and v[2] for v in group):
            cases['only_wrong_class'] += 1
        else:
            _, overlap, same_class = max(group, key=lambda row: row[0])
            cases['top_pass' if overlap >= .50 and same_class else 'good_candidate_below_top'] += 1
    assert sum(cases.values()) == len(targets)
    return {'scores': scores, 'image_cases': cases, 'predictions_sha256': expected_sha}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('polar_artifacts', type=Path)
    args = parser.parse_args()
    raw = read(HERE / 'results.json')
    archived_polar = ALIGNMENT / 'polar2-seed0-5090'
    polar = read(archived_polar / 'candidate-audit/results.json')
    raw_gt, raw_targets = ground_truth(FACTORIAL / 'val725-coco.json', raw['raw_gt_sha256'])
    polar_gt, polar_targets = ground_truth(
        args.polar_artifacts / 'source/sonar-data/sonar-val-coco.json', polar['gt_sha256'],
    )
    assert {i['sample'] for i in raw_gt.imgs.values()} == {i['sample'] for i in polar_gt.imgs.values()}

    reports = {}
    for run in ('native-a-0', 'native-a-1', 'eq21-a-0', 'eq21-a-1',
                'eq23-a-0', 'eq23-a-1', 'eq21_23-a-0', 'eq21_23-a-1'):
        item = raw['predictions'][run]
        with ZipFile(FACTORIAL / f'evidence/{run}.zip') as z:
            data = z.read('monitor_val_actual_raw_epoch200/predictions.json')
        reports[run] = check_predictions(
            raw_gt, raw_targets, data, item['predictions_sha256'], item['scores']['AP50'],
        )
    for seed in (0, 1, 2):
        arm = f'a-{seed}'
        key = f'2077-raw-{arm}'
        item = raw['predictions'][key]
        source = ALIGNMENT / 'evidence' / arm
        attempt = Path(read(source / 'complete.json')['weights']).parent.name
        data = (source / attempt / 'val/predictions.json').read_bytes()
        reports[key] = check_predictions(
            raw_gt, raw_targets, data, item['predictions_sha256'], item['scores']['AP50'],
        )
    for arm in ('a-0', 'c-0'):
        completed = read(archived_polar / 'evidence' / f'{arm}-complete.json')
        item = polar['arms'][arm]
        assert completed['predictions_sha256'] == item['predictions_sha256']
        attempt = Path(completed['weights']).parent.name
        data = (args.polar_artifacts / arm / attempt / 'val/predictions.json').read_bytes()
        report = check_predictions(
            polar_gt, polar_targets, data, item['predictions_sha256'], item['scores']['actual']['metrics']['AP50'],
        )
        prev_keys = ('actual', 'rerank_only', 'same_class', 'any_class')
        for prev, row in zip(prev_keys, report['scores'].values(), strict=True):
            assert abs(item['scores'][prev]['metrics']['AP50'] - row['AP50']) < 1e-10
        reports[f'2077-polar2-{arm}'] = report

    def validate_cases(report, summary):
        cases = report['image_cases']
        n_same = cases['top_pass'] + cases['good_candidate_below_top']
        n_any = n_same + cases['only_wrong_class']
        assert (n_same, n_any) == (summary['same_class'], summary['any_class'])

    for key, report in reports.items():
        if key.startswith('2077-polar2-'):
            validate_cases(report, polar['arms'][key.removeprefix('2077-polar2-')]['coverage']['50'])
        else:
            validate_cases(report, raw['predictions'][key]['coverage']['0.50'])
    result = dict(raw_gt_sha256=raw['raw_gt_sha256'], polar2_gt_sha256=polar['gt_sha256'], arms=reports)
    (HERE / 'ap50.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
