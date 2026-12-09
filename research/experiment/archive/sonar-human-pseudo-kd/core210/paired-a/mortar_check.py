"""Count high-IoU mortar candidates by category on frozen Val725 predictions."""
from collections import Counter, defaultdict
from prepare import ARMS, EVIDENCE, HERE, ROOT, freeze, read, sha

GT = ROOT/'experiment/archive/cmold-single-loss/factorial/val725-coco.json'


def iou(a,b):
    x,y,w,h = a
    u,v,m,n = b
    intersection = max(0,min(x+w,u+m)-max(x,u))*max(0,min(y+h,v+n)-max(y,v))
    return intersection/(w*h+m*n-intersection)


def main():
    gt = read(GT)
    images = {im['id']:im['recording'] for im in gt['images']}
    mortar = [g for g in gt['annotations'] if g['category_id']==2]
    assert len(images)==725 and len(mortar)==161
    coverage = {}
    for arm in ARMS:
        path = EVIDENCE/arm/'predictions.json'
        assert sha(path)==read(EVIDENCE/arm/'complete.json')['predictions_sha256']
        candidates = defaultdict(list)
        for row in read(path):
            candidates[row['image_id']].append(row)
        counts, recording_counts = Counter(), defaultdict(Counter)
        for gt_row in mortar:
            image_id=gt_row['image_id']
            predictions=candidates[image_id]
            overlaps=[(iou(gt_row['bbox'],p['bbox']),p['category_id']) for p in predictions]
            best_any=max((v for v,_ in overlaps),default=0)
            best_same=max((v for v,c in overlaps if c==2),default=0)
            values = dict(correct_class_iou50=best_same>=.5,correct_class_iou75=best_same>=.75,
                          any_class_iou75=best_any>=.75,top_class=bool(predictions) and
                          max(predictions,key=lambda d:d['score'])['category_id']==2)
            counts.update(values)
            recording_counts[images[image_id]].update(values)
        coverage[arm]=dict(total=dict(counts),recordings={k:dict(v) for k,v in sorted(recording_counts.items())})
    freeze(HERE/'mortar.json',dict(gt_sha256=sha(GT),image_count=len(mortar),coverage=coverage))


if __name__=='__main__':
    main()
