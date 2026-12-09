"""Audit available teacher responses on fixed-scale student misses."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

from score_sonar_kd_development import digest, iou, read


def best(annotations, predictions):
    result = defaultdict(float)
    for prediction in predictions:
        image = prediction['image_id']
        annotation = annotations[image]
        if prediction['category_id'] == annotation['category_id']:
            result[image] = max(result[image], iou(prediction['bbox'], annotation['bbox']))
    return result


def run(args):
    data = args.archive
    bins = read(data / 'results.json')['slices']
    ids = set(bins['small']) | set(bins['large'])
    sonar = read(args.sonar_gt)
    camera = read(args.camera_gt)
    assert {r['id']: r['sample'] for r in sonar['images'] if r['id'] in ids} == {
        r['id']: r['sample'] for r in camera['images'] if r['id'] in ids}
    gt = {name: {a['image_id']: a for a in coco['annotations']} for name, coco in [('sonar', sonar), ('camera', camera)]}
    files = {name: data / f'{name}-teacher-predictions.json' for name in gt}
    scores = {name: best(gt[name], read(path)) for name, path in files.items()}
    groups = {}
    for seed in (0, 1):
        models = {name: best(gt['sonar'], read(data / 'predictions' / f'seed-{seed}-{name}-flip.json'))
                  for name in ('a', 'b', 'c', 'f')}
        reports = {}
        for name, selected in bins.items():
            rows = {}
            for tau in (.5, .75, .9):
                misses = {i for i in selected if models['a'][i] < tau}
                sonar_signal = {i for i in misses if scores['sonar'][i] >= tau}
                camera_signal = {i for i in misses if scores['camera'][i] >= .5}
                arms = {}
                for kd in ('b', 'c', 'f'):
                    fixed = {i for i in misses if models[kd][i] >= tau}
                    lost = {i for i in selected if models['a'][i] >= tau > models[kd][i]}
                    arms[kd] = dict(gained=len(fixed), lost=len(lost), gained_with_sonar_signal=len(fixed & sonar_signal),
                                    gained_with_camera_signal=len(fixed & camera_signal))
                rows[str(tau)] = dict(a_misses=len(misses), sonar_teacher_hits=len(sonar_signal),
                                      camera_teacher_hits_at_50=len(camera_signal),
                                      both_teachers=len(sonar_signal & camera_signal), arms=arms)
            reports[name] = rows
        groups[str(seed)] = reports
    args.output.write_text(json.dumps(dict(teacher_prediction_sha256={name: digest(path) for name, path in files.items()},
                                           groups=groups), indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('archive', 'sonar-gt', 'camera-gt', 'output'):
        parser.add_argument(f'--{flag}', type=Path, required=True)
    run(parser.parse_args())
