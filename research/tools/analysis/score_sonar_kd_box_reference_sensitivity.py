"""Measure fixed predictions under one-pixel synthetic reference-box changes."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

from pycocotools.coco import COCO

from score_sonar_kd_development import digest, iou, read, score


CHANGES = {
    'original': (0, 0, 0, 0),
    'x_minus_one': (-1, 0, -1, 0),
    'x_plus_one': (1, 0, 1, 0),
    'y_minus_one': (0, -1, 0, -1),
    'y_plus_one': (0, 1, 0, 1),
    'expand_one_each_edge': (-1, -1, 1, 1),
    'shrink_one_each_edge': (1, 1, -1, -1),
}


def adjusted_box(box, image, offsets):
    x, y, w, h = box
    left, top, right, bottom = offsets
    x0, y0 = max(0, x + left), max(0, y + top)
    x1, y1 = min(image['width'], x + w + right), min(image['height'], y + h + bottom)
    assert x1 > x0 and y1 > y0
    return [x0, y0, x1 - x0, y1 - y0]


def run(args):
    root = args.archive
    bins = read(root / 'results.json')['slices']
    ids = set(bins['small']) | set(bins['large'])
    source = read(args.gt)
    images = {im['id']: im for im in source['images'] if im['id'] in ids}
    annotations = [a for a in source['annotations'] if a['image_id'] in ids]
    assert len(images) == len(annotations) == 478
    predictions = {f.stem: [p for p in read(f) if p['image_id'] in ids] for f in (root / 'predictions').glob('*.json')}
    cases = {}
    for name, offsets in CHANGES.items():
        gt = COCO()
        boxes = [adjusted_box(a['bbox'], images[a['image_id']], offsets) for a in annotations]
        gt.dataset = dict(source, images=list(images.values()),
                          annotations=[dict(a, bbox=b, area=b[2]*b[3]) for a, b in zip(annotations, boxes, strict=True)])
        with redirect_stdout(StringIO()):
            gt.createIndex()
        reference_overlap = {a['image_id']: iou(a['bbox'], b) for a, b in zip(annotations, boxes, strict=True)}
        cases[name] = dict(
            reference_iou90={label: sum(reference_overlap[i] >= .9 for i in members) for label, members in bins.items()},
            models={model: {label: score(gt, values, members) for label, members in bins.items()}
                    for model, values in predictions.items()})
    args.output.write_text(json.dumps(dict(gt_sha256=digest(args.gt), transformations=CHANGES, cases=cases),
                                      indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('gt', 'archive', 'output'):
        parser.add_argument(f'--{flag}', type=Path, required=True)
    run(parser.parse_args())
