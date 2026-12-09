"""Independently score archived detections on all 725 frozen validation images."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

HERE = Path(__file__).resolve().parent
GT = HERE.parents[1] / 'cmold-single-loss/factorial/val725-coco.json'
HISTORY = HERE.parents[1] / 'cmold-2077-paper-alignment/evidence/finetune/attempt-01/before-val'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def score(folder):
    with redirect_stdout(StringIO()):
        gt = COCO(str(GT))
        ids = sorted(gt.getImgIds())
        visited = read(folder / 'evaluated-ids.json')
        assert len(visited) == len(ids) == 725 and sorted(visited) == ids
        predictions = read(folder / 'predictions.json')
        assert all(d['image_id'] in gt.imgs and d['category_id'] in gt.cats for d in predictions)
        if predictions:
            dt = gt.loadRes(predictions)
        else:
            dt = COCO()
            dt.dataset = dict(gt.dataset, annotations=[])
            dt.createIndex()
        e = COCOeval(gt, dt, 'bbox')
        e.params.imgIds = ids
        e.params.maxDets = [1, 10, 100]
        e.evaluate()
        e.accumulate()
        e.summarize()
    mAP, AP50, AP75 = map(float, e.stats[:3])
    # precision axes are IoU, recall, category, area and maximum detections.
    iou50 = list(e.params.iouThrs).index(.5)
    classes = {}
    for i, category in enumerate(e.params.catIds):
        values = e.eval['precision'][iou50, :, i, 0, -1]
        classes[gt.cats[category]['name']] = float(values[values > -1].mean())
    return dict(mAP=mAP, AP50=AP50, AP75=AP75, class_AP50=classes,
                detections=len(predictions), predictions_sha256=sha(folder/'predictions.json'))


def main():
    gt_sha = sha(GT)
    assert gt_sha == '9c9e0dad6d1dc3ed1a776cee98e46560d98f223d5ba1f5f4a33f1ab7e694b1b7'
    original = score(HISTORY)
    historical = read(HISTORY / 'metrics.json')
    for key in ('AP50', 'AP75', 'mAP'):
        assert abs(original[key] - historical['pooled'][key]) < 1e-10
    result = dict(gt_sha256=gt_sha, historical_core86=original)
    metadata = {}
    for name in ('core86', 'core210'):
        folder = HERE / 'evidence' / name
        info = read(folder / 'complete.json')
        values = score(folder)
        assert info['gt_sha256'] == gt_sha and info['updates'] == 550 and info['seed'] == 0
        for file, key in [('config.py','config_sha256'), ('raw.pth','weight_sha256'),
                          ('predictions.json','predictions_sha256')]:
            assert info[key] == sha(folder / file)
        visited = read(folder / 'visited-training.json')
        assert len(visited) == info['images'] == int(name.removeprefix('core'))
        result[name] = values
        metadata[name] = info
    for key in ('initial', 'split_sha256', 'val_input_sha256', 'gpu', 'nms_backend'):
        assert metadata['core86'][key] == metadata['core210'][key], key
    result['initial_sha256'] = metadata['core86']['initial']
    result['matches_historical_initial'] = metadata['core86']['initial'] == metadata['core86']['old_initial']
    result['delta_vs_matched_points'] = {key: 100*(result['core210'][key]-result['core86'][key])
                                         for key in ('AP50', 'AP75', 'mAP')}
    result['delta_AP50_vs_historical_points'] = 100*(result['core210']['AP50']-original['AP50'])
    path = HERE / 'results.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
