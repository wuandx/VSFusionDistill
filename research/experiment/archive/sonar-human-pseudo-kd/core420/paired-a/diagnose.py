"""Diagnose the paired A gap on archived Val725 candidates, without new inference."""

from collections import Counter, defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'core210/paired-a'))
from gap import COCO, evaluate, freeze, iou, read, sha, summarize


def main():
    gt_path = HERE.parents[2] / 'cmold-single-loss/factorial/val725-coco.json'
    verification = read(HERE / 'verification.json')
    assert sha(gt_path) == verification['validation_sha256']
    with redirect_stdout(StringIO()):
        gt = COCO(str(gt_path))
    targets = {a['image_id']: a for a in gt.anns.values()}
    assert len(targets) == len(gt.anns) == len(gt.imgs) == 725
    recordings = defaultdict(list)
    for image_id, image in gt.imgs.items():
        recordings[image['recording']].append(image_id)
    assert all(len({targets[i]['category_id'] for i in ids}) == 1 for ids in recordings.values())

    scheduled = read(HERE / 'results.json')['arms']
    outputs, wrong_only = {}, {}
    focus = '2023-09-21_101622'
    for arm in ('core210', 'core420'):
        release = HERE / 'evidence' / arm
        path = release / 'predictions.json'
        assert sha(path) == read(release / 'complete.json')['predictions_sha256']
        assert sorted(targets) == read(release / 'evaluated-ids.json')
        predictions = read(path)
        audit = summarize(predictions, gt, targets)
        actual = audit['scores']['actual']['pooled']
        assert all(abs(actual[k] - scheduled[arm][k]) < 1e-10 for k in ('AP50', 'AP75', 'mAP'))
        per_class_cases = {c: Counter() for c in gt.cats}
        per_recording = {}
        for recording, ids in sorted(recordings.items()):
            category = targets[ids[0]]['category_id']
            cases = audit['cases'][recording]
            per_class_cases[category].update(cases)
            values = evaluate(gt, predictions, ids)['metrics']
            per_recording[recording] = dict(n=len(ids), category_id=category, cases=cases,
                                            AP50=values['AP50'], AP75=values['AP75'])
        outputs[arm] = {**audit, 'per_recording': per_recording,
                        'per_class_cases': per_class_cases, 'predictions_sha256': sha(path)}
        focus_ids = set(recordings[focus])
        localized = defaultdict(list)
        for prediction in predictions:
            image_id = prediction['image_id']
            if image_id in focus_ids and iou(prediction['bbox'], targets[image_id]['bbox']) >= .50:
                localized[image_id].append(prediction)
        wrong_only[arm] = [
            dict(image_id=image_id, sample=gt.imgs[image_id]['sample'],
                 top_localized=max(rows, key=lambda p: p['score']))
            for image_id, rows in sorted(localized.items())
            if all(p['category_id'] != targets[image_id]['category_id'] for p in rows)
        ]
        assert len(wrong_only[arm]) == per_recording[focus]['cases'].get('0.50 only_wrong_class', 0)
    freeze(HERE / 'candidate-diagnostic.json', dict(gt_sha256=sha(gt_path), arms=outputs))
    freeze(HERE / '101622-wrong-class.json', dict(recording=focus, iou=.50, arms=wrong_only))
    mortar = next(i for i, c in gt.cats.items() if c['name'] == 'mortar_shell')
    for arm, output in outputs.items():
        print(arm, output['per_class_cases'][mortar])
        print('mortar AP50/AP75:', {name: [round(data['class_AP_by_iou']['mortar_shell'][k]*100, 2)
                                         for k in ('50', '75')] for name, data in output['scores'].items()})
        for rec, values in output['per_recording'].items():
            if values['category_id'] == mortar:
                print(rec, values, output['box_shapes'][rec])


if __name__ == '__main__':
    main()
