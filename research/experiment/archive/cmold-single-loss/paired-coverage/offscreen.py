"""Remove only strictly nonintersecting final predictions at frozen nodes."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

from factorial_ranking import evaluate, frozen_inputs


def area_of_intersection(box, other):
    x, y, w, h = box
    l, t, width, height = other
    return max(0, min(x+w, l+width)-max(x, l)) * max(0, min(y+h, t+height)-max(y, t))


def analyze(gt, targets, raw, reference):
    original = json.loads(raw)
    retained = []
    by_class = Counter()
    by_image = Counter()
    for p in original:
        iid = p['image_id']
        im = gt.imgs[iid]
        box = p['bbox']
        assert len(box)==4 and all(math.isfinite(v) for v in box) and min(box[2:])>0
        if area_of_intersection(box, (0, 0, im['width'], im['height'])) > 0:
            retained.append(p)
        else:
            assert area_of_intersection(box, targets[iid]['bbox']) == 0
            by_class[p['category_id']] += 1
            by_image[iid] += 1
    assert len(retained)+sum(by_class.values())==len(original)
    old = evaluate(gt, [dict(p) for p in original])
    assert max(abs(m-reference[k]) for k,m in old.items())<1e-9
    new = evaluate(gt, [dict(p) for p in retained])
    return dict(predictions_sha256=sha256(raw).hexdigest(), original_count=len(original),
                removed=len(original)-len(retained), retained=len(retained), removed_by_class=by_class,
                images_with_removals=len(by_image), images_with_predictions=len({r['image_id'] for r in original}),
                images_with_retained=len({r['image_id'] for r in retained}),
                actual=old, filtered=new, difference_pp={k:100*(new[k]-v) if v>=0 else None for k,v in old.items()})


def run(milestone, out):
    nodes, gt, targets, gt_sha = frozen_inputs(milestone)
    gt_outside = []
    for i, ann in targets.items():
        x,y,w,h = ann['bbox']
        im = gt.imgs[i]
        assert min(w,h)>0 and all(math.isfinite(v) for v in (x,y,w,h))
        if x<0 or y<0 or x+w>im['width'] or y+h>im['height']:
            gt_outside.append(i)
    arms = {k:analyze(gt,targets,raw,saved) for k,(raw,saved) in nodes.items()}
    pairs = {}
    for a_name, a in arms.items():
        if '-a-' not in a_name:
            continue
        c_name = a_name.replace('-a-', '-c-')
        if c_name in arms:
            c = arms[c_name]
            pairs[a_name.replace('-a-','-')] = {k:{m:100*(c[k][m]-a[k][m]) for m in ('mAP','AP50','AP75','AR1','AR10','AR100')} for k in ('actual','filtered')}
    result = dict(gt_sha256=gt_sha, gt_outside=gt_outside, arms=arms, pairs=pairs)
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    for name, a in arms.items():
        print(name, a['removed'], '/', a['original_count'], round(100*a['actual']['mAP'],4), round(100*a['filtered']['mAP'],4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--milestone', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    run(args.milestone,args.out)
