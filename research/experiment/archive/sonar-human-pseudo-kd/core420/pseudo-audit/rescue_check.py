"""Compare recording-class filtering of stored candidates on the frozen 1,671 images.

These are retrospective diagnostics. Keep the archived COCO exports and A launch
condition intact. Compare the two sources under the same filtering rule and use
the old frame boxes only to score candidate geometry.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import secrets

from audit import ARMS, EVIDENCE, HERE, candidate_groups, compare, labels, run, scope, top
from review import render_sheets

DIAGNOSTIC = HERE / 'recording-class-diagnostic.json'
DRAW = HERE / 'rescue-review-draw.json'
KEY = EVIDENCE / 'rescue-review-key.json'


def main():
    members, refs, hashes = scope()
    manifest_path = EVIDENCE / 'membership.json'
    manifest = run.read(manifest_path)
    assert members == manifest['samples'] and len(members) == 1671
    assert all(manifest[key] == value for key, value in hashes.items())
    groups = candidate_groups(EVIDENCE, ARMS, manifest['image_ids'])
    split = run.read(run.SPLIT)
    cameras = {r['image']['sample']: r for r in split['modalities']['camera']['train']}
    classes = defaultdict(set)
    for sample in members:
        record = refs[sample]
        camera = cameras[sample]
        assert record['image']['recording'] == camera['image']['recording']
        category = record['annotation']['category_id']
        assert category == camera['annotation']['category_id']
        classes[record['image']['recording']].add(category)
    assert len(classes) == 25 and all(len(categories) == 1 for categories in classes.values())
    recording_class = {recording: categories.pop() for recording, categories in classes.items()}
    focus = '2023-09-21_105230'
    ledger = run.read(EVIDENCE / 'top1-ledger.json')
    assert [row['sample'] for row in ledger] == members
    stages = [(0.50, False), (0.50, True), (0.30, True), (0.15, True), (0.05, True)]
    result = {}
    for threshold, use_recording_class in stages:
        rows = []
        for original in ledger:
            sample = original['sample']
            ref = refs[sample]
            image, recording = ref['image'], original['recording']
            assert image['recording'] == recording
            row = {key: original[key] for key in ('sample', 'recording', 'category', 'band')}
            for arm in ARMS:
                candidates = groups[arm].get(image['id'], ())
                if use_recording_class:
                    candidates = [d for d in candidates if d['category_id'] == recording_class[recording]]
                row[arm] = labels(ref, top(ref, candidates, threshold))
                if not use_recording_class:
                    assert original[arm] == row[arm]
            rows.append(row)
        focused = [r for r in rows if r['recording'] == focus]
        weak_mortar = [r for r in rows if r['category'] == 2 and r['band'] == 'weak']
        status = {
            'full': compare(rows, ARMS),
            'focus': compare(focused, ARMS),
            'weak_mortar': compare(weak_mortar, ARMS),
            'accepted_by_both': sum(all(row[arm]['state'] == 'accepted' for arm in ARMS) for row in rows),
            'below_original_score': {arm: [r['sample'] for r in rows
                                            if r[arm]['state'] == 'accepted' and r[arm]['score'] < .50]
                                     for arm in ARMS},
            'focus_core420_unresolved': [r['sample'] for r in focused
                                         if r['core420']['state'] != 'accepted' or r['core420']['wrong']
                                         or r['core420']['iou'] < .50],
        }
        result[f'{"recording_class" if use_recording_class else "original"}_{threshold:.2f}'] = status
    run.save(DIAGNOSTIC, dict(
        only_training_candidates=True, focus=focus, inference_membership_sha256=run.sha(manifest_path),
        recording_classes=recording_class, rules=result))


def review_preview(out):
    diagnostic = run.read(DIAGNOSTIC)
    rule = diagnostic['rules']['recording_class_0.15']
    selected = set(rule['focus_core420_unresolved'])
    for samples in rule['below_original_score'].values():
        selected.update(samples)
    _, refs, _ = scope()
    manifest = run.read(EVIDENCE / 'membership.json')
    candidates = candidate_groups(EVIDENCE, ARMS, manifest['image_ids'])
    random = secrets.SystemRandom()
    if DRAW.exists():
        draw = run.read(DRAW)
        assert {row['sample'] for row in draw['rows']} == selected
        assert draw['diagnostic_sha256'] == run.sha(DIAGNOSTIC)
    else:
        samples = sorted(selected)
        random.shuffle(samples)
        draw = dict(diagnostic_sha256=run.sha(DIAGNOSTIC),
                    rows=[dict(id=i, sample=s, image_sha256=refs[s]['bytes'])
                          for i, s in enumerate(samples, 1)])
        run.save(DRAW, draw)
    if KEY.exists():
        key = run.read(KEY)
        assert key['draw_sha256'] == run.sha(DRAW)
    else:
        key = dict(draw_sha256=run.sha(DRAW), slots={str(row['id']): random.sample(ARMS, 2)
                                                  for row in draw['rows']})
        run.save(KEY, key)
    picked = {arm: defaultdict(list) for arm in ARMS}
    for row in draw['rows']:
        ref = refs[row['sample']]
        image = ref['image']
        category = diagnostic['recording_classes'][image['recording']]
        for arm in ARMS:
            picked[arm][image['id']] = [d for d in candidates[arm].get(image['id'], ())
                                        if d['category_id'] == category]
    render_sheets(out, draw['rows'], refs, picked, key, threshold=0.15)


def review_summary():
    draw, key = map(run.read, (DRAW, KEY))
    observations = run.read(HERE / 'rescue-review-observations.json')
    assert key['draw_sha256'] == observations['draw_sha256'] == run.sha(DRAW)
    assert [r['id'] for r in observations['rows']] == [r['id'] for r in draw['rows']]
    source = run.read(DIAGNOSTIC)['rules']['recording_class_0.15']
    recovered = {arm: set(source['below_original_score'][arm]) for arm in ARMS}
    counts = {arm: Counter() for arm in ARMS}
    totals = {arm: Counter() for arm in ARMS}
    rows = []
    for frame, verdict in zip(draw['rows'], observations['rows'], strict=True):
        subject = dict(zip(key['slots'][str(frame['id'])], verdict['slots'], strict=True))
        assert all(code in observations['geometry_codes'] for code in subject.values())
        sample = frame['sample']
        for arm in ARMS:
            totals[arm][subject[arm]] += 1
            if sample in recovered[arm]:
                counts[arm][subject[arm]] += 1
        rows.append(dict(sample=sample, geometry=subject))
    run.save(HERE / 'rescue-review-results.json',
             dict(n=len(rows), selected=dict(totals=totals, lower_score=counts), decoded=rows,
                  observations_sha256=run.sha(HERE / 'rescue-review-observations.json')))
    print(totals, counts)
    compare_screened(rows)


def compare_screened(review_rows):
    """Estimate membership and paired geometry after applying the reviewed risk exclusions."""
    diagnostic = run.read(DIAGNOSTIC)
    excluded = {row['sample'] for row in review_rows if any(code != 'F' for code in row['geometry'].values())}
    members, refs, _ = scope()
    manifest = run.read(EVIDENCE / 'membership.json')
    assert members == manifest['samples']
    groups = candidate_groups(EVIDENCE, ARMS, manifest['image_ids'])
    eligible = []
    for sample in members:
        ref = refs[sample]
        image = ref['image']
        rec = image['recording']
        row = dict(sample=sample, recording=rec)
        for arm in ARMS:
            candidates = [d for d in groups[arm].get(image['id'], ())
                          if d['category_id'] == diagnostic['recording_classes'][rec]]
            row[arm] = labels(ref, top(ref, candidates, 0.15))
        if sample not in excluded and all(row[arm]['state'] == 'accepted' for arm in ARMS):
            eligible.append(row)
    focused = [row for row in eligible if row['recording'] == diagnostic['focus']]
    result = dict(diagnostic_only=True, members=[row['sample'] for row in eligible],
                  excluded_by_review=sorted(excluded), full=compare(eligible, ARMS), focus=compare(focused, ARMS),
                  review_sha256=run.sha(HERE / 'rescue-review-results.json'))
    run.save(HERE / 'rescue-screened-members.json', result)
    print('Diagnostic shared membership:', len(eligible), 'for focus recording:', len(focused))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', type=Path)
    parser.add_argument('--review-summary', action='store_true')
    args = parser.parse_args()
    if args.preview:
        review_preview(args.preview)
    elif args.review_summary:
        review_summary()
    else:
        main()
