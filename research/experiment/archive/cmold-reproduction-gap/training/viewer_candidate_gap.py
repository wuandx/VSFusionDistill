"""Identify fixed-candidate limits of the two Train2655 mirror runs displayed in the viewer."""
from collections import defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

from pycocotools.coco import COCO

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / 'teacher'))
from evaluate import evaluate, iou

DATA = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2'
SCALE = ROOT / 'runs/sonar-teacher-cmold-2655/ap50-followup/scale'


def read(path):
    return json.loads(path.read_bytes())


def select_ideal(rows, targets, allow_relabel):
    groups = defaultdict(list)
    for row in rows:
        groups[row['image_id']].append(row)
    chosen = []
    for image_id, target in targets.items():
        group = groups[image_id]
        if not allow_relabel:
            group = [p for p in group if p['category_id'] == target['category_id']]
        if group:
            p = max(group, key=lambda r: iou(r['bbox'], target['bbox']))
            chosen.append(dict(p, category_id=target['category_id'], score=iou(p['bbox'], target['bbox'])))
    return chosen


def main():
    reference = read(SCALE/'results.json')
    oracle = read(SCALE/'oracle-rank.json')
    path = DATA/'sonar_val_coco.json'
    assert sha256(path.read_bytes()).hexdigest() == reference['gt_sha256']
    source = read(path)
    recs = read(DATA/'recordings.json')
    images = [r for r in source['images'] if recs[r['recording']]['original_research_held_out'] is False]
    ids = {r['id'] for r in images}
    anns = [r for r in source['annotations'] if r['image_id'] in ids]
    targets = {r['image_id']:r for r in anns}
    assert len(ids) == len(targets) == len(anns) == 725
    assert not any(a.get('iscrowd') or a.get('ignore') for a in anns)
    gt = COCO()
    gt.dataset = dict(images=images, annotations=anns, categories=source['categories'])
    with redirect_stdout(StringIO()):
        gt.createIndex()
    report = {}
    for seed in (0, 1):
        arms = {}
        for arm in ('a', 'c'):
            key = f'seed-{seed}-{arm}-flip'
            path = SCALE/'predictions'/f'{key}.json'
            signature = sha256(path.read_bytes()).hexdigest()
            assert signature == reference['groups'][key]['prediction_sha256']
            rows = read(path)
            assert all(p['image_id'] in ids for p in rows)
            metrics = {}
            reranked = []
            for p in rows:
                target = targets[p['image_id']]
                quality = iou(p['bbox'],target['bbox']) if p['category_id'] == target['category_id'] else 0
                reranked.append(dict(p, score=quality))
            for name, selected in [('actual', rows), ('rerank_only', reranked),
                                   ('same_class', select_ideal(rows, targets, False)),
                                   ('any_class', select_ideal(rows, targets, True))]:
                result = evaluate(gt, selected, ids)
                metrics[name] = {k:result[k] for k in ('metrics','ap_by_iou')}
            for name, archive in [('actual', reference), ('rerank_only', oracle)]:
                saved = archive['groups'][key]['eligible']
                errors = {m:metrics[name]['metrics'][m]-saved[m] for m in ('mAP','AP50','AP75')}
                assert max(map(abs, errors.values())) < 1e-9, (key, name, errors)
            omissions = {}
            for recording in sorted({im['recording'] for im in images}):
                remaining = {im['id'] for im in images if im['recording'] != recording}
                assert len({targets[i]['category_id'] for i in remaining}) == len(gt.cats)
                omissions[recording] = evaluate(gt, rows, remaining)['metrics']['mAP']
            arms[arm] = dict(scores=metrics, prediction_sha256=signature, predictions=len(rows),
                             omit_one_recording_mAP=omissions)
        target = arms['a']['scores']['actual']['metrics']['mAP'] + .136
        upper = arms['c']['scores']['any_class']['metrics']['mAP']
        deltas = {name:100*(c-arms['a']['scores']['actual']['ap_by_iou'][name])
                  for name,c in arms['c']['scores']['actual']['ap_by_iou'].items()}
        omit_deltas = {rec:100*(v-arms['a']['omit_one_recording_mAP'][rec])
                       for rec,v in arms['c']['omit_one_recording_mAP'].items()}
        report[seed] = dict(arms=arms, paper_gain_target=target, any_class_ceiling_gap_pp=100*(target-upper),
                            delta_ap_by_iou_pp=deltas, omit_one_recording_delta_pp=omit_deltas)
    (HERE/'viewer-candidate-gap.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    for seed,row in report.items():
        print(seed, row['any_class_ceiling_gap_pp'], row['delta_ap_by_iou_pp'])
        for arm,result in row['arms'].items():
            print(arm, {k:v['metrics'] for k,v in result['scores'].items()})


if __name__ == '__main__':
    main()
