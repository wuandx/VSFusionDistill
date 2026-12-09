"""Compare saved A predictions on identical raw Val725 references and audit training labels."""
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ALIGNMENT = HERE.parent
FACTORIAL = ALIGNMENT.parent / 'cmold-single-loss/factorial'
ROOT = HERE.parents[3]
OLD_FREEZE = ROOT / 'runs/sonar-teacher-cmold-2655/ap50-followup/flyby/freeze.json'
METRICS = ('mAP', 'AP50', 'AP75')
THRESHOLDS = (.50, .75, .90)


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha256(data).hexdigest()


def box_iou(left, right):
    x, y, w, h = left
    a, b, c, d = right
    intersection = max(0, min(x + w, a + c) - max(x, a)) * max(0, min(y + h, b + d) - max(y, b))
    return intersection / (w * h + c * d - intersection)


def coverage(rows, targets):
    by_image = defaultdict(list)
    for row in rows:
        assert row['image_id'] in targets and min(row['bbox'][2:]) > 0
        by_image[row['image_id']].append(row)
    any_class, same_class = [], []
    for image_id, target in targets.items():
        overlaps = [(box_iou(p['bbox'], target['bbox']), p['category_id']) for p in by_image[image_id]]
        any_class.append(max((iou for iou, _ in overlaps), default=0))
        same_class.append(max((iou for iou, category in overlaps if category == target['category_id']), default=0))
    return {
        'predictions': len(rows),
        'best_iou_median': {'any_class': median(any_class), 'same_class': median(same_class)},
        'coverage': {
            f'{t:.2f}': {
                'any_class': sum(v >= t for v in any_class),
                'same_class': sum(v >= t for v in same_class),
            } for t in THRESHOLDS
        },
    }


def label_comparison(inputs):
    old_bytes = OLD_FREEZE.read_bytes()
    assert digest(old_bytes) == read(FACTORIAL / 'preflight.json')['split_sha256']
    old = {row['image']['sample']: row for row in json.loads(old_bytes)['modalities']['sonar']['train']}
    train_path = ALIGNMENT / 'evidence/data/sonar-train.json'
    train_bytes = train_path.read_bytes()
    assert digest(train_bytes) == inputs['manifest_sha256']['sonar']
    new = json.loads(train_bytes)
    audit_bytes = (ALIGNMENT / 'evidence/loader-audit.json').read_bytes()
    assert digest(audit_bytes) == inputs['audit_sha256']
    provenance = {row['sample']: row['source'] for row in json.loads(audit_bytes)}
    assert len(old) == 2091 and [row['sample_id'] for row in new] == inputs['members']
    groups = defaultdict(list)
    for row in new:
        sample = row['sample_id']
        previous = old[sample]
        image, label = previous['image'], previous['annotation']
        assert previous['bytes'] == row['source_image_sha256']
        assert (image['recording'], image['width'], image['height']) == (row['recording'], row['width'], row['height'])
        (box,), (category,) = row['boxes_sonar'], row['labels_sonar']
        _, _, w, h = box
        _, _, ow, oh = label['bbox']
        groups[provenance[sample]].append((box_iou(box, label['bbox']), category != label['category_id'] - 1, w / ow, h / oh))
    comparison = {}
    for group, values in [('all', [row for rows in groups.values() for row in rows]), *sorted(groups.items())]:
        comparison[group] = dict(
            frames=len(values), class_changes=sum(r[1] for r in values),
            box_iou_median=median(r[0] for r in values),
            box_iou_below_50=sum(r[0] < .50 for r in values),
            box_iou_below_75=sum(r[0] < .75 for r in values),
            width_ratio_median=median(r[2] for r in values),
            height_ratio_median=median(r[3] for r in values),
        )
    return dict(old_freeze_sha256=digest(old_bytes), sonar_train_sha256=digest(train_bytes), groups=comparison)


def main():
    inputs = read(ALIGNMENT / 'evidence/inputs.json')
    old = read(FACTORIAL / 'results.json')
    new = read(ALIGNMENT / 'results.json')['endpoints']
    gt = (FACTORIAL / 'val725-coco.json').read_bytes()
    assert digest(gt) == old['gt_sha256'] == inputs['val_sha256']
    targets = {r['image_id']: r for r in json.loads(gt)['annotations']}
    assert len(targets) == 725
    predictions = {}
    for seed in (0, 1):
        reference = old['arms'][f'native-a-{seed}']
        for loss in ('native', 'eq21', 'eq23', 'eq21_23'):
            arm = f'{loss}-a-{seed}'
            run = old['arms'][arm]
            assert all(run[key] == reference[key] for key in ('initial', 'order'))
            evidence = FACTORIAL / f'evidence/{arm}.zip'
            assert digest(evidence.read_bytes()) == run['evidence_sha256']
            with ZipFile(evidence) as archive:
                accepted = json.loads(archive.read('accepted.json'))
                archived = archive.read('monitor_val_actual_raw_epoch200/predictions.json')
            assert accepted['final_raw_sha256'] == run['raw'] and accepted['teacher'] is None
            scores = {k: run['scores']['200']['pooled'][k] for k in METRICS}
            assert scores['mAP'] == accepted['mAP']
            predictions[arm] = dict(
                scores=scores, predictions_sha256=digest(archived), **coverage(json.loads(archived), targets),
            )
    for seed in (0, 1, 2):
        arm = f'a-{seed}'
        directory = ALIGNMENT / 'evidence' / arm
        metadata = read(directory / 'complete.json')
        assert metadata['teacher_sha256'] is None and metadata['weights']
        archived = (directory / Path(metadata['weights']).parent.name / 'val/predictions.json').read_bytes()
        assert digest(archived) == new[arm]['predictions_sha256'] == metadata['predictions_sha256']
        assert digest(gt) == new[arm]['gt_sha256']
        scores = {k: new[arm]['scores'][k] for k in METRICS}
        predictions[f'2077-raw-{arm}'] = dict(
            scores=scores, predictions_sha256=digest(archived), **coverage(json.loads(archived), targets),
        )
    result = dict(raw_gt_sha256=digest(gt), predictions=predictions, labels=label_comparison(inputs))
    (HERE / 'results.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
