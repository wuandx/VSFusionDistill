"""Count Val725 images where an arm has a same-class candidate at IoU >= .75.

The protocol lists this coverage as the mechanism readout.  For every val image
the best same-class prediction (highest IoU with the single ground-truth box)
is compared with .75; ``images_with_candidate`` is the number of images that
clear it.  Predictions are the ones the val loop wrote, so no re-inference.
"""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
IOU = .75


def iou(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix = max(0, min(ax1 + aw, bx1 + bw) - max(ax1, bx1))
    iy = max(0, min(ay1 + ah, by1 + bh) - max(ay1, by1))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.


def main():
    val = json.loads((ROOT / 'source/sonar-data/sonar-val-dataset.json').read_text())
    gt = {r['coco_sonar_image_id']: (r['labels_sonar'][0], r['boxes_sonar'][0]) for r in val}
    for name in sys.argv[2:]:
        pred_path = (ROOT / name / 'attempt-02/val/predictions.json') if (ROOT / name / 'attempt-02/val/predictions.json').exists() and not (ROOT / name / 'attempt-01/val/predictions.json').exists() else (ROOT / name / 'attempt-01/val/predictions.json')
        if not pred_path.exists():
            print(name, 'missing')
            continue
        preds = json.loads(pred_path.read_text())
        best = {}
        for p in preds:
            image, category, box = p['image_id'], p['category_id'] - 1, p['bbox']
            if image not in gt or category != gt[image][0]:
                continue
            value = iou(box, gt[image][1])
            best[image] = max(best.get(image, 0.), value)
        covered = sum(v >= IOU for v in best.values())
        out = dict(images=len(gt), images_with_candidate=covered, iou=IOU, predictions=len(preds))
        (ROOT / name / 'coverage.json').write_text(json.dumps(out, indent=2))
        print(name, out)


if __name__ == '__main__':
    main()
