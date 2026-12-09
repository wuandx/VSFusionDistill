"""Explain frozen AP using candidate coverage, within-image ranks and fixed-box bounds."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from pycocotools.coco import COCO

HERE = Path(__file__).resolve().parent
FACTORIAL = HERE.parent/'factorial'
sys.path.insert(0, str(HERE.parents[1]/'cmold-reproduction-gap'/'training'))
from ranking import evaluate, iou, probes


def inspect(gt, targets, rows, archived):
    actual = evaluate(gt, [dict(row) for row in rows])
    assert max(abs(n-archived[k]) for k, n in actual.items()) < 1e-9
    reordered, ideal, hits = probes(rows, targets)
    scores = {'actual': actual, 'within_image': evaluate(gt, reordered), 'ideal': evaluate(gt, ideal)}
    assert scores['ideal']['mAP'] + 1e-9 >= max(scores[n]['mAP'] for n in ('actual', 'within_image'))
    same = defaultdict(list)
    for row in rows:
        image_id = row['image_id']
        target = targets[image_id]
        if row['category_id'] == target['category_id']:
            same[image_id].append((row['score'], iou(row['bbox'], target['bbox'])))
    thresholds = {}
    for q in (50, 75, 90):
        t = q/100
        members = [i for i, group in same.items() if any(v>=t for _,v in group)]
        rank1 = [i for i, group in same.items() if max(group, key=lambda x:x[0])[1]>=t]
        if q in (50, 75):
            assert hits[str(t)]['any'] == len(members) and hits[str(t)]['rank1'] == len(rank1)
        thresholds[q] = dict(boxes=sum(v>=t for group in same.values() for _,v in group),
                             images=len(members), rank1=len(rank1), member_ids=sorted(members))
    return dict(scores=scores, thresholds=thresholds, predictions=len(rows),
                within_image_gain_pp=100*(scores['within_image']['mAP']-actual['mAP']),
                ideal_headroom_pp=100*(scores['ideal']['mAP']-actual['mAP']))


def frozen_inputs(milestone):
    nodes = {}
    if milestone:
        with ZipFile(milestone) as z:
            dataset = z.read('sonar-val-coco.json')
            for k in z.namelist():
                if k.endswith('/predictions.json'):
                    arm = k.split('/')[0]
                    nodes[arm] = z.read(k), json.loads(z.read(arm+'/metrics.json'))['pooled']
    else:
        dataset = (FACTORIAL/'val725-coco.json').read_bytes()
        report = json.loads((FACTORIAL/'results.json').read_bytes())
        assert sha256(dataset).hexdigest()==report['gt_sha256']
        for arm, audit in sorted(report['arms'].items()):
            archive = FACTORIAL/'evidence'/(arm+'.zip')
            assert sha256(archive.read_bytes()).hexdigest() == audit['evidence_sha256']
            with ZipFile(archive) as z:
                for e in (50, 200):
                    k = f'monitor_val_actual_raw_epoch{e:03d}'
                    nodes[f'{arm}@{e}'] = z.read(k+'/predictions.json'), audit['scores'][str(e)]['pooled']
    assert sha256(dataset).hexdigest() == '9c9e0dad6d1dc3ed1a776cee98e46560d98f223d5ba1f5f4a33f1ab7e694b1b7'
    gt = COCO()
    gt.dataset = json.loads(dataset)
    with redirect_stdout(StringIO()):
        gt.createIndex()
    targets = {r['image_id']:r for r in gt.anns.values()}
    assert len(targets)==len(gt.imgs)==len(gt.anns)==725 and len(gt.cats)==3
    return nodes, gt, targets, sha256(dataset).hexdigest()


def run(milestone, out):
    nodes, gt, targets, gt_sha256 = frozen_inputs(milestone)
    scores = {}
    for name, (raw, metrics) in nodes.items():
        scores[name] = inspect(gt, targets, json.loads(raw), metrics)
        scores[name]['predictions_sha256'] = sha256(raw).hexdigest()
    pairs = {}
    for a_name, a_data in scores.items():
        if '-a-' not in a_name:
            continue
        c_name = a_name.replace('-a-', '-c-')
        if c_name not in scores:
            continue
        c_data = scores[c_name]
        pair = {}
        for q in (50, 75, 90):
            a, c = (set(v['thresholds'][q]['member_ids']) for v in (a_data, c_data))
            pair[q] = dict(both=len(a&c), lost=len(a-c), gained=len(c-a), neither=len(targets)-len(a|c),
                           lost_ids=sorted(a-c), gained_ids=sorted(c-a))
        pairs[a_name.replace('-a-', '-')] = pair
    out.write_text(json.dumps(dict(gt_sha256=gt_sha256, nodes=scores, paired=pairs),
                              allow_nan=False, separators=(',', ':'))+'\n')
    print('Verified',len(scores),'frozen prediction files and',len(pairs),'paired comparisons')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--milestone', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    run(args.milestone, args.out)
