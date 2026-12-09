"""Compare frozen Val725 candidates against the closest historical old-label A."""
from collections import Counter, defaultdict
from hashlib import sha256
from statistics import median
from zipfile import ZipFile
import json
import sys

from prepare import HERE, ROOT, EVIDENCE, freeze, read, sha

ARCHIVE = ROOT / 'experiment/archive'
OLD = ARCHIVE/'cmold-single-loss/factorial'
sys.path.insert(0,str(ARCHIVE/'cmold-reproduction-gap/teacher'))
from evaluate import evaluate, iou
from pycocotools.coco import COCO


def summarize(predictions, gt, targets):
    groups=defaultdict(list)
    for pred in predictions:
        target=targets[pred['image_id']]
        groups[pred['image_id']].append((pred,iou(pred['bbox'],target['bbox'])))

    variants={'actual':predictions,'rerank':[],'same_class_best':[],'any_class_best':[]}
    cases=defaultdict(Counter)
    shapes=defaultdict(list)
    for image_id,gt_ann in targets.items():
        rows=groups[image_id]
        correct=[pair for pair in rows if pair[0]['category_id']==gt_ann['category_id']]
        recording=gt.imgs[image_id]['recording']
        top=max(rows,key=lambda p:p[0]['score'],default=None)
        same_best=max(correct,key=lambda p:p[1],default=None)
        any_best=max(rows,key=lambda p:p[1],default=None)
        any_score = any_best[1] if any_best else 0.
        same_score = same_best[1] if same_best else 0.
        variants['rerank'].extend({**p,'score':v if p['category_id']==gt_ann['category_id'] else 0.}
                                  for p,v in rows)
        if same_best:
            variants['same_class_best'].append({**same_best[0],'score':same_score})
        if any_best:
            variants['any_class_best'].append({**any_best[0],'category_id':gt_ann['category_id'],'score':any_score})
            x,y,w,h=any_best[0]['bbox']
            gx,gy,gw,gh=gt_ann['bbox']
            shapes[recording].append((any_score,h/gh,w/gw,(y-gy)/gh,(y+h-gy-gh)/gh))
        for threshold in (.50,.75):
            if any_score<threshold:
                case='missing_location'
            elif same_score<threshold:
                case='only_wrong_class'
            elif top[0]['category_id']==gt_ann['category_id'] and top[1]>=threshold:
                case='top_hit'
            else:
                case='hit_below_top'
            for subset in ('all',recording):
                cases[subset][f'{threshold:.2f} {case}']+=1
    stats={key:evaluate(gt,pred,targets) for key,pred in variants.items()}
    return dict(scores={key:{'pooled':x['metrics'],'class_AP_by_iou':x['per_class_ap_by_iou']}
                        for key,x in stats.items()}, cases={k:dict(v) for k,v in cases.items()},
                box_shapes={k:dict(zip(('iou','height_ratio','width_ratio','upper_edge_shift_gt_height',
                                       'lower_edge_shift_gt_height'),map(median,zip(*v)),strict=True))
                            for k,v in shapes.items()})


def main():
    historical=read(OLD/'seed-0-epoch050.json')
    gt_path=OLD/'val725-coco.json'
    assert historical['gt_sha256']==sha(gt_path)
    gt=COCO(str(gt_path))
    targets={v['image_id']:v for v in gt.anns.values()}
    assert set(targets)==set(gt.imgs) and len(targets)==725
    archive=OLD/'seed-0-epoch050.zip'
    assert sha(archive)==historical['zip_sha256']
    results={}
    expected=read(HERE/'results.json')['arms']
    for arm in ('old50','core86','core210'):
        if arm=='old50':
            with ZipFile(archive) as z:
                payload=z.read('native-a-0/predictions.json')
            record=historical['arms']['native-a-0']
            expected_scores=record['pooled']
        else:
            folder=EVIDENCE/arm
            payload=(folder/'predictions.json').read_bytes()
            record=read(folder/'complete.json')
            expected_scores=expected[arm]
        assert sha256(payload).hexdigest()==record['predictions_sha256']
        audit=summarize(json.loads(payload),gt,targets)
        actual=audit['scores']['actual']['pooled']
        assert max(abs(actual[m]-expected_scores[m]) for m in ('AP50','AP75','mAP'))<1e-10
        results[arm]=dict(**audit,predictions_sha256=record['predictions_sha256'])
        print(arm, {k:{m:round(100*v['pooled'][m],2) for m in ('AP50','AP75','mAP')}
                   for k,v in audit['scores'].items()},audit['cases']['all'],flush=True)
        for rec in ('2023-09-21_101416','2023-09-21_101622'):
            print(rec,audit['cases'][rec],audit['box_shapes'][rec],flush=True)
    freeze(HERE/'gap.json',dict(gt_sha256=sha(gt_path),arms=results))


if __name__=='__main__':
    main()
