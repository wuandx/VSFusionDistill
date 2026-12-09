"""Freeze paired training boxes using the reviewed common 1,654 members."""

from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / 'pseudo-audit'
EVIDENCE = HERE / 'evidence'
sys.path.insert(0, str(AUDIT))
from audit import ARMS, EVIDENCE as PREDICTIONS, candidate_groups, run, scope, top


def main():
    protocol = HERE / 'protocol.md'
    screened_path = AUDIT / 'rescue-screened-members.json'
    review = AUDIT / 'rescue-review-results.json'
    diagnostic = run.read(AUDIT / 'recording-class-diagnostic.json')
    screened = run.read(screened_path)
    assert screened['diagnostic_only'] and screened['review_sha256'] == run.sha(review)
    proposed = screened['members']
    assert len(proposed) == len(set(proposed)) == 1654
    members, refs, hashes = scope()
    previous = run.read(PREDICTIONS / 'membership.json')
    assert previous['samples'] == members
    assert all(previous[key] == expected for key, expected in hashes.items())
    split = run.read(run.SPLIT)
    groups = candidate_groups(PREDICTIONS, ARMS, previous['image_ids'])
    images, annotations = [], {arm: [] for arm in ARMS}
    keep = []
    excluded = set(screened['excluded_by_review'])
    for sample in members:
        ref = refs[sample]
        image, old = ref['image'], ref['annotation']
        category = diagnostic['recording_classes'][image['recording']]
        assert category == old['category_id']
        evaluated = {
            arm: top(ref, (p for p in groups[arm].get(image['id'], ()) if p['category_id'] == category), .15)
            for arm in ARMS
        }
        if sample in excluded or any(box is None for box in evaluated.values()):
            continue
        keep.append(sample)
        images.append({**image, 'image_sha256': ref['bytes'], 'class_lineage': 'frozen_recording_category'})
        for arm, selected in evaluated.items():
            x, y, w, h = selected['bbox']
            assert 0 <= x < x+w <= image['width'] and 0 <= y < y+h <= image['height']
            annotations[arm].append(dict(id=image['id'], image_id=image['id'], category_id=category,
                                         bbox=selected['bbox'], area=w*h, iscrowd=0,
                                         source_score=selected['score']))
    assert keep == proposed
    assert set(keep).isdisjoint(set(split['membership']['val']) | set(split['membership']['holdout']))
    EVIDENCE.mkdir(exist_ok=True)
    categories = run.read(run.CORE420)['categories']
    paths = {}
    for arm in ARMS:
        assert len(annotations[arm]) == len(keep)
        paths[arm] = EVIDENCE / f'{arm}-labels.coco.json'
        run.save(paths[arm], dict(images=images, annotations=annotations[arm], categories=categories))
    earlier, later = (annotations[arm] for arm in ARMS)
    assert all((a['image_id'], a['category_id']) == (b['image_id'], b['category_id'])
               for a, b in zip(earlier, later, strict=True))
    info = dict(members=keep, images=len(keep), recordings=len({im['recording'] for im in images}),
                protocol_sha256=run.sha(protocol), split_sha256=run.sha(run.SPLIT), **hashes,
                source_review_sha256=run.sha(review), screened_members_sha256=run.sha(screened_path),
                label_sha256s={arm: run.sha(path) for arm, path in paths.items()},
                box_changes=sum(a['bbox'] != b['bbox'] for a, b in zip(earlier, later, strict=True)),
                class_changes=0, class_counts=dict(Counter(row['category_id'] for row in earlier)),
                score_threshold=.15)
    run.save(EVIDENCE / 'inputs.json', info)
    print({key: info[key] for key in ('images', 'recordings', 'box_changes', 'class_changes', 'class_counts')})


if __name__ == '__main__':
    main()
