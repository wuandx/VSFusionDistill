"""Permute only existing within-image, within-class scores on frozen Val725."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from zipfile import ZipFile

from pycocotools.coco import COCO
from verify import evaluate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'teacher'))
from evaluate import iou


def probes(rows, targets):
    groups = defaultdict(list)
    for p in rows:
        groups[p['image_id'], p['category_id']].append(p)
    permuted, ideals = [], []
    ranks = {threshold: [] for threshold in (.5, .75)}
    for (image_id, cls), group in groups.items():
        target = targets[image_id]
        if cls != target['category_id']:
            permuted.extend(dict(row) for row in group)
            continue
        overlaps = [iou(row['bbox'], target['bbox']) for row in group]
        ordered = sorted(range(len(group)), key=lambda j: -overlaps[j])
        best = ordered[0]
        ideals.append(dict(group[best], score=overlaps[best]))
        by_score = sorted(range(len(group)), key=lambda j: -group[j]['score'])
        scores = [group[j]['score'] for j in by_score]
        new_scores = dict(zip(ordered, scores, strict=True))
        assert sorted(new_scores.values()) == sorted(row['score'] for row in group)
        # Keep the original within-group input order, including stable-score ties.
        permuted.extend(dict(row, score=new_scores[i]) for i, row in enumerate(group))
        for threshold in ranks:
            hit = next((rank for rank, i in enumerate(by_score, 1) if overlaps[i] >= threshold), None)
            if hit is not None:
                ranks[threshold].append(hit)
    hits = {str(t): dict(rank1=sum(n == 1 for n in rr), rank10=sum(n <= 10 for n in rr), any=len(rr),
                         median_among_hits=median(rr) if rr else None) for t, rr in ranks.items()}
    return permuted, ideals, hits


def main(stage):
    archive = HERE / ('ranking-050-inputs.zip' if stage == 'first' else 'full-evidence.zip')
    results = {}
    with ZipFile(archive) as z:
        get = lambda f: json.loads(z.read(f))
        gt = COCO()
        gt.dataset = get('sonar-data/sonar-val-coco.json')
        gt.createIndex()
        targets = {a['image_id']: a for a in gt.anns.values()}
        assert len(gt.imgs) == len(gt.anns) == len(targets) == 725
        for epoch in ((50,) if stage == 'first' else (50, 100, 150, 200)):
            for method in ('native', 'eq21_23'):
                for arm in ('a', 'c'):
                    node = f'full-{method}-{arm}-0/monitor_val_actual_raw_epoch{epoch:03d}'
                    rows = get(node + '/predictions.json')
                    actual = evaluate(gt, [dict(p) for p in rows])
                    assert max(abs(actual[k] - v) for k, v in get(node+'/metrics.json')['pooled'].items() if k in actual) < 1e-9
                    permuted, oracle, hits = probes(rows, targets)
                    assert len(permuted) == len(rows)
                    reordered = evaluate(gt, permuted)
                    upper = evaluate(gt, oracle)
                    assert upper['mAP'] + 1e-9 >= max(reordered['mAP'], actual['mAP'])
                    results[node] = dict(actual=actual, within_image_reorder=reordered, oracle=upper,
                         reorder_gain_pp=100*(reordered['mAP']-actual['mAP']),
                         attained_mAP_gap_pp=100*(upper['mAP']-actual['mAP']), hits=hits,
                         predictions=len(rows), images_with_true_class_candidate=len(oracle))
    if stage == 'all':
        first = json.loads((HERE/'ranking-first.json').read_bytes())['results']
        assert all(results[node] == data for node, data in first.items())
    report = dict(stage=stage, archive_sha256=sha256(archive.read_bytes()).hexdigest(), results=results)
    (HERE/f'ranking-{stage}.json').write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['first', 'all'])
    main(parser.parse_args().stage)
