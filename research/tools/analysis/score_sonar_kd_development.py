"""Score frozen sonar development predictions by recording and box scale."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def iou(left, right):
    x, y, w, h = left
    a, b, c, d = right
    overlap = max(0, min(x + w, a + c) - max(x, a)) * max(0, min(y + h, b + d) - max(y, b))
    union = w * h + c * d - overlap
    return overlap / union if union > 0 else 0.0


def score(gt, predictions, ids, *, categories=None):
    chosen = set(ids)
    rows = [p for p in predictions if p['image_id'] in chosen]
    if not rows:
        return dict(mAP=0.0, AP50=0.0, AP75=0.0, AP90=0.0)
    with redirect_stdout(StringIO()):
        dt = gt.loadRes(deepcopy(rows))
        evaluator = COCOeval(gt, dt, 'bbox')
        evaluator.params.imgIds = sorted(chosen)
        if categories is not None:
            evaluator.params.catIds = sorted(categories)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    precision = evaluator.eval['precision'][8, :, :, 0, -1]
    return dict(mAP=float(evaluator.stats[0]), AP50=float(evaluator.stats[1]), AP75=float(evaluator.stats[2]),
                AP90=float(np.mean(precision[precision >= 0])))


def run(args):
    source = read(args.gt)
    records = read(args.recordings)
    images = {im['id']: im for im in source['images'] if not records[im['recording']]['original_research_held_out']}
    annotations = {a['image_id']: a for a in source['annotations'] if a['image_id'] in images}
    assert len(images) == len(annotations) == 725
    by_recording = defaultdict(list)
    for image_id, im in images.items():
        by_recording[im['recording']].append(image_id)
    assert len(by_recording) == 9
    slices = dict(small=[], large=[])
    per_recording = {}
    for name, ids in sorted(by_recording.items()):
        ordered = sorted(ids, key=lambda i: (annotations[i]['area'] / (images[i]['width'] * images[i]['height']),
                                             images[i]['sample']))
        count = len(ids) // 3
        per_recording[name] = dict(small=ordered[:count], large=ordered[-count:])
        for kind, selected in per_recording[name].items():
            slices[kind].extend(selected)
    assert all(len(ids) == 239 for ids in slices.values()) and not set(slices['small']).intersection(slices['large'])
    gt = COCO()
    gt.dataset = dict(source, images=list(images.values()), annotations=list(annotations.values()))
    with redirect_stdout(StringIO()):
        gt.createIndex()

    groups = {}
    for path in sorted(args.predictions.glob('*.json')):
        predictions = read(path)
        assert all(p['image_id'] in images for p in predictions), path
        if args.oracle_rank:
            def oracle_value(prediction):
                annotation = annotations[prediction['image_id']]
                if annotation['category_id'] != prediction['category_id']:
                    return 0.0
                return iou(annotation['bbox'], prediction['bbox'])

            predictions = [dict(p, score=oracle_value(p)) for p in predictions]
        indexed = defaultdict(list)
        for p in predictions:
            indexed[p['image_id']].append(p)
        candidates = {}
        for image_id, ann in annotations.items():
            ranked = sorted(indexed[image_id], key=lambda p: -p['score'])
            overlap = [iou(p['bbox'], ann['bbox']) for p in ranked]
            matching = [x for p, x in zip(ranked, overlap, strict=True) if p['category_id'] == ann['category_id']]
            same = bool(ranked and ranked[0]['category_id'] == ann['category_id'])
            candidates[image_id] = (max(overlap, default=0.0), max(matching, default=0.0),
                                    overlap[0] if same else 0.0, bool(ranked and not same and overlap[0] >= .5))

        def summarize(ids):
            values = [candidates[i] for i in ids]
            return dict(score(gt, predictions, ids), n=len(ids), any50=sum(x[0] >= .5 for x in values),
                        same50=sum(x[1] >= .5 for x in values), same75=sum(x[1] >= .75 for x in values),
                        same90=sum(x[1] >= .90 for x in values), wrong_top1=sum(x[3] for x in values),
                        lower_rank75=sum(x[1] >= .75 > x[2] for x in values))

        groups[path.stem] = dict(prediction_sha256=digest(path), eligible=summarize(images),
                                 slices={key: summarize(ids) for key, ids in slices.items()},
                                 recording={rec: {k: summarize(ids) for k, ids in bins.items()}
                                            for rec, bins in per_recording.items()},
                                 leave_recording_out={rec: {k: summarize(sorted(set(slices[k])-set(ids)))
                                                           for k, ids in bins.items()}
                                                      for rec, bins in per_recording.items()})
    assert set(groups) == {f'seed-{seed}-{name}-flip' for seed in (0, 1) for name in ('a', 'b', 'c', 'f')}
    effects = {}
    for seed in (0, 1):
        baseline = groups[f'seed-{seed}-a-flip']['slices']
        effects[str(seed)] = {}
        for name in ('b', 'c', 'f'):
            result = groups[f'seed-{seed}-{name}-flip']['slices']
            effects[str(seed)][name] = {
                key: {metric: result[key][metric] - baseline[key][metric] for metric in ('mAP', 'AP50', 'AP75', 'AP90')}
                for key in slices}
    args.output.write_text(json.dumps(dict(gt_sha256=digest(args.gt), recordings_sha256=digest(args.recordings),
                                           slices=slices, groups=groups, deltas_vs_a=effects,
                                           oracle_rank=args.oracle_rank), indent=2) + '\n', 'utf-8')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--oracle-rank', action='store_true')
    for flag in ('gt', 'recordings', 'predictions', 'output'):
        parser.add_argument(f'--{flag}', type=Path, required=True)
    run(parser.parse_args())
