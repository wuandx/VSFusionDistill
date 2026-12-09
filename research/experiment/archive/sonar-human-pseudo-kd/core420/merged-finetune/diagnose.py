"""Compare the frozen Val725 detections before and after the Core420 fine-tune."""

from collections import Counter, defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'core210/paired-a'))
from gap import COCO, evaluate, freeze, read, sha, summarize


def main():
    archived = read(HERE / 'results.json')
    gt_file = HERE.parents[2] / 'cmold-single-loss/factorial/val725-coco.json'
    assert sha(gt_file) == archived['val_sha256']
    with redirect_stdout(StringIO()):
        gt = COCO(str(gt_file))
    targets = {a['image_id']: a for a in gt.anns.values()}
    assert len(targets) == len(gt.anns) == len(gt.imgs) == 725
    rec_ids = defaultdict(list)
    for image_id, image in gt.imgs.items():
        rec_ids[image['recording']].append(image_id)
    for ids in rec_ids.values():
        assert len({targets[image_id]['category_id'] for image_id in ids}) == 1

    final = HERE / 'evidence/completed'
    output = {}
    for phase, folder, fingerprint in (
        ('start', final / 'before-val', 'start_predictions_sha256'),
        ('final', final, 'predictions_sha256'),
    ):
        prediction_file = folder / 'predictions.json'
        assert sha(prediction_file) == archived[fingerprint]
        assert read(folder/'evaluated-ids.json') == sorted(targets)
        predictions = read(prediction_file)
        scores = summarize(predictions, gt, targets)
        assert all(abs(scores['scores']['actual']['pooled'][m] - archived[phase][m]) < 1e-10
                   for m in ('AP50', 'AP75', 'mAP'))
        class_cases = {c['name']: Counter() for c in gt.cats.values()}
        by_recording = {}
        for rec, ids in sorted(rec_ids.items()):
            name = gt.cats[targets[ids[0]]['category_id']]['name']
            class_cases[name].update(scores['cases'][rec])
            pooled = evaluate(gt, predictions, ids)['metrics']
            by_recording[rec] = dict(images=len(ids), cat=name, AP50=pooled['AP50'], AP75=pooled['AP75'])
        output[phase] = {**scores, 'predictions_sha256': archived[fingerprint],
                         'class_cases': class_cases, 'recordings': by_recording}
    freeze(HERE/'candidate-diagnostic.json', dict(val_sha256=sha(gt_file), phases=output))
    for phase, data in output.items():
        print(phase, data['class_cases'])
        print({v:round(100*p['pooled']['AP50'], 2) for v,p in data['scores'].items()})
        print({v:round(100*p['class_AP_by_iou']['mortar_shell']['50'], 2) for v,p in data['scores'].items()})
        print({key: val for key, val in data['recordings'].items() if val['cat'] == 'mortar_shell'})


if __name__ == '__main__':
    main()
