"""Infer and assess same-image Core210/Core420 first detections."""

import argparse
from collections import Counter
from pathlib import Path
import secrets
import sys

HERE = Path(__file__).resolve().parent
CORE210 = HERE.parents[1] / 'core210'
ARMS = ('core210', 'core420')
EVIDENCE = HERE / 'evidence'
DRAW = HERE / 'draw.json'
KEY = EVIDENCE / 'blind-key.json'
OBSERVATIONS = HERE / 'blind-observations.json'

sys.path.insert(0, str(CORE210 / 'pseudo-audit'))
from score import adjudicate, compare, iou, labels, visual_stats
from infer import infer, run
from review import candidate_groups, clip, render_sheets, stratified_draw, top


def scope():
    split = run.read(run.SPLIT)
    core210, core420 = run.read(run.CORE210), run.read(run.CORE420)
    assert run.sha(run.SPLIT) == core210['train2091_freeze_sha256'] == core420['train2091_freeze_sha256']
    hashes = {'core210_sha256': run.sha(run.CORE210), 'core420_sha256': run.sha(run.CORE420)}
    for field in ('images', 'annotations'):
        assert len(core420[field]) == 420 and core420[field][:210] == core210[field]
    excluded = {row['sample'] for row in core420['images']}
    train = set(split['membership']['train'])
    assert len(excluded) == 420 and excluded <= train
    members = sorted(train - excluded)
    assert len(train) == 2091 and len(members) == 1671
    assert set(members).isdisjoint(set(split['membership']['val']) | set(split['membership']['holdout']))
    refs = {row['image']['sample']: row for row in split['modalities']['sonar']['train']}
    assert set(refs) == train
    return members, refs, hashes


def preview(cache, members, refs, hashes):
    frames, bands = stratified_draw(members, refs)
    draw = dict(rows=frames, bands=bands, members=len(members), **hashes, split_sha256=run.sha(run.SPLIT))
    if DRAW.exists():
        assert run.read(DRAW) == draw
    else:
        run.save(DRAW, draw)
    print('Frozen 82 frames before inference', flush=True)
    if not (EVIDENCE / 'inference.json').exists():
        releases = {arm: HERE.parents[1] / arm / 'evidence' / arm for arm in ARMS}
        infer(cache, members, refs, EVIDENCE, releases, hashes)
    expected_ids = [refs[sample]['image']['id'] for sample in members]
    arms = candidate_groups(EVIDENCE, ARMS, expected_ids)
    if KEY.exists():
        key = run.read(KEY)
        assert key['draw_sha256'] == run.sha(DRAW)
    else:
        random = secrets.SystemRandom()
        key = dict(draw_sha256=run.sha(DRAW), slots={str(row['id']): random.sample(ARMS, 2) for row in frames})
        run.save(KEY, key)
    render_sheets(cache / 'review', frames, refs, arms, key)


def audit(members, refs, hashes):
    manifest = run.read(EVIDENCE / 'membership.json')
    assert manifest['samples'] == members and all(manifest[k] == v for k, v in hashes.items())
    expected_ids = [refs[sample]['image']['id'] for sample in members]
    assert manifest['image_ids'] == expected_ids and manifest['split_sha256'] == run.sha(run.SPLIT)
    draw, key, observations = map(run.read, (DRAW, KEY, OBSERVATIONS))
    assert key['draw_sha256'] == run.sha(DRAW) and observations['draw_sha256'] == run.sha(DRAW)
    groups = candidate_groups(EVIDENCE, ARMS, expected_ids)
    rows = []
    for sample in members:
        ref = refs[sample]
        image = ref['image']
        row = dict(sample=sample, recording=image['recording'],
                   category=ref['annotation']['category_id'], band=draw['bands'][sample])
        for arm in ARMS:
            row[arm] = labels(ref, top(ref, groups[arm].get(image['id'], ())))
        rows.append(row)
    visual_rows = adjudicate(draw, key, {r['sample']: r for r in rows}, observations, ARMS)
    weak = [r for r in rows if r['band'] == 'weak']
    mortar_weak = [r for r in weak if r['category'] == 2]
    visual_mortar_weak = [r for r in visual_rows if r['category'] == 2 and r['stratum'] in ('weak', 'extra_mortar_weak')]
    full = compare(rows, ARMS)
    per_category = {str(i): compare([r for r in rows if r['category'] == i], ARMS) for i in (1, 2, 3)}
    per_recording = {rec: compare([r for r in rows if r['recording'] == rec], ARMS)
                     for rec in sorted({r['recording'] for r in rows})}
    before, after = [full['arms'][arm] for arm in ARMS]
    changes = {metric: after[metric] - before[metric] for metric in
               ('accepted', 'no_box', 'wrong_class', 'wrong_class_score90', 'correct_iou50', 'correct_iou75')}
    passed_counts = (min(changes['correct_iou50'], changes['correct_iou75']) >= 0
                     and max(changes['correct_iou50'], changes['correct_iou75']) > 0
                     and changes['wrong_class_score90'] <= 0)
    result = dict(full=full, per_category=per_category, per_recording=per_recording,
                  weak=compare(weak, ARMS), mortar_weak=compare(mortar_weak, ARMS),
                  visual=visual_stats(visual_rows, ARMS),
                  visual_mortar_weak=visual_stats(visual_mortar_weak, ARMS),
                  changes=changes, passed_counts=passed_counts, **hashes,
                  overlap_accepted=sum(all(r[arm]['state'] == 'accepted' for arm in ARMS) for r in rows),
                  observations_sha256=run.sha(OBSERVATIONS))
    run.save(EVIDENCE / 'top1-ledger.json', rows)
    run.save(HERE / 'decoded-review.json', visual_rows)
    run.save(HERE / 'results.json', result)
    print({field: result[field] for field in ('full', 'weak', 'mortar_weak', 'visual', 'visual_mortar_weak',
                                               'changes', 'passed_counts', 'overlap_accepted')})
    print('Blind geometry codes:', dict(Counter(tuple(r['slots']) for r in observations['rows'])))


def export(members, refs, hashes):
    ledger = run.read(EVIDENCE / 'top1-ledger.json')
    result = run.read(HERE / 'results.json')
    manifest = run.read(EVIDENCE / 'membership.json')
    assert members == manifest['samples'] == [row['sample'] for row in ledger]
    assert all(hashes[k] == manifest[k] == result[k] for k in hashes)
    groups = candidate_groups(EVIDENCE, ARMS, manifest['image_ids'])
    categories = run.read(run.CORE420)['categories']
    directory = run.CORE420.parent / 'pseudo-labels'
    directory.mkdir(exist_ok=True)
    files, missing = {}, {}
    for arm in ARMS:
        images, annotations = [], []
        missing[arm] = []
        for row in ledger:
            ref = refs[row['sample']]
            im, prediction = ref['image'], row[arm]
            assert prediction == labels(ref, top(ref, groups[arm].get(im['id'], ())))
            if prediction['state'] == 'no_box':
                missing[arm].append(row['sample'])
                continue
            x, y, w, h = prediction['bbox']
            assert 0 <= x < x+w <= im['width'] and 0 <= y < y+h <= im['height']
            assert 0.50 <= prediction['score'] <= 1 and prediction['category'] in (1, 2, 3)
            images.append({**im, 'image_sha256': ref['bytes'], 'annotation_lineage': f'{arm}_pseudo_top1'})
            annotations.append(dict(id=im['id'], image_id=im['id'], category_id=prediction['category'],
                                    bbox=prediction['bbox'], area=w*h, iscrowd=0, source_score=prediction['score']))
        assert len(images) == result['full']['arms'][arm]['accepted']
        output = directory / f'{arm}-top1.coco.json'
        run.save(output, dict(images=images, annotations=annotations, categories=categories))
        files[arm] = dict(file=output.name, images=len(images), sha256=run.sha(output))
    excluded = set().union(*missing.values())
    common = [sample for sample in members if sample not in excluded]
    assert len(common) == result['overlap_accepted']
    run.save(directory / 'membership.json', dict(
        inference_members=members, accepted_by_both=common, no_box=missing, labels=files, **hashes,
        split_sha256=manifest['split_sha256'], inference_manifest_sha256=run.sha(EVIDENCE / 'membership.json'),
        audit_sha256=run.sha(HERE / 'results.json'), score_threshold=0.50, qc_passed=result['passed_counts']))

    # Investigate the recording with the largest decline in correct IoU 0.50 first boxes.
    affected = min(result['per_recording'], key=lambda recording:
        result['per_recording'][recording]['arms'][ARMS[1]]['correct_iou50']
        - result['per_recording'][recording]['arms'][ARMS[0]]['correct_iou50'])
    focus = [row for row in ledger if row['recording'] == affected]
    scores = []
    for threshold in (0.50, 0.45, 0.40, 0.35, 0.30):
        rescored = []
        for row in focus:
            ref = refs[row['sample']]
            rescored.append({arm: labels(ref, top(ref, groups[arm].get(ref['image']['id'], ()), threshold))
                             for arm in ARMS})
        scores.append(dict(threshold=threshold, **compare(rescored, ARMS)))
    missed_rows = []
    for row in focus:
        if row['core420']['state'] != 'no_box':
            continue
        ref = refs[row['sample']]
        gt, image = ref['annotation'], ref['image']
        detections = groups['core420'].get(image['id'], ())
        first = top(ref, detections, 0.01)
        matching = []
        for detection in detections:
            box = clip(detection['bbox'], image['width'], image['height'])
            if box and detection['category_id'] == gt['category_id'] and iou(box, gt['bbox']) >= .50:
                matching.append(detection)
        best_matching = top(ref, matching, 0.01)
        missed_rows.append(dict(sample=row['sample'], band=row['band'], first=labels(ref, first),
                                correct_iou50_candidate=labels(ref, best_matching)))
    run.save(HERE / 'recording-gap.json', dict(recording=affected, images=len(focus),
            score_sweep=scores, no_box_at50=missed_rows,
            diagnostic_only=True, label_threshold=0.50))
    print(files, 'common', len(common), 'recording', affected, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('preview', 'audit', 'export'))
    parser.add_argument('cache', type=Path)
    args = parser.parse_args()
    if args.phase == 'preview':
        preview(args.cache, *scope())
    elif args.phase == 'audit':
        audit(*scope())
    else:
        export(*scope())
