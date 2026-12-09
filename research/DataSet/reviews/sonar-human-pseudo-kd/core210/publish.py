"""Merge the original Core86 with the 124-by-eye review decisions."""
from collections import Counter
from hashlib import sha256

from select_frames import CORE, DATA, HERE, SPLIT, load, write


def main():
    original = load(CORE)
    selected = load(HERE / 'selection.json')
    observations = load(HERE / 'observations.json')
    split = load(SPLIT)
    assert selected['core_sha256'] == sha256(CORE.read_bytes()).hexdigest()
    assert selected['split_sha256'] == sha256(SPLIT.read_bytes()).hexdigest()
    assert len(selected['rows']) == len(observations) == 124
    registered = {row['image']['sample']: row for row in split['modalities']['sonar']['train']}
    images = [{**image, 'file_name': registered[image['sample']]['image']['file_name']}
              for image in original['images']]
    annotations = original['annotations'].copy()
    decisions = []
    for idx, (row, observation) in enumerate(zip(selected['rows'], observations, strict=True), 1):
        assert row['review_id'] == idx
        sample, im, old = row['sample'], row['image'], row['old']
        assert registered[sample]['image'] == im and registered[sample]['annotation'] == old
        assert sha256((DATA / im['file_name']).read_bytes()).hexdigest() == row['sha256']
        x, y, w, h = old['bbox']
        box, decision = old['bbox'], '边界不确定'
        if observation is not None:
            l, t, r, b = observation
            edges = (max(0, round(x + w * l / 100)), max(0, round(y + h * t / 100)),
                     min(im['width'], round(x + w * r / 100)), min(im['height'], round(y + h * b / 100)))
            if any(abs(prev - current) > limit for prev, current, limit in zip(
                    (x, y, x + w, y + h), edges, (max(3, .05 * w), max(3, .05 * h)) * 2, strict=True)):
                box = [edges[0], edges[1], edges[2] - edges[0], edges[3] - edges[1]]
                decision = '修改'
            else:
                decision = '保留'
        assert box[2] > 0 and box[3] > 0
        assert 0 <= box[0] < box[0] + box[2] <= im['width']
        assert 0 <= box[1] < box[1] + box[3] <= im['height']
        images.append({**im, 'annotation_lineage': 'assistant_core210_continuous_echo',
                       'assistant_review_status': decision})
        annotations.append({**old, 'bbox': box, 'area': box[2] * box[3]})
        decisions.append(dict(review_id=idx, sample=sample, recording=row['rec'], category=old['category_id'],
                              image_sha256=row['sha256'], legacy=old['bbox'], reviewed=box, status=decision))
    assert len({i['sample'] for i in images}) == len({i['id'] for i in images}) == 210
    assert len({a['id'] for a in annotations}) == len(annotations) == 210
    assert Counter(a['category_id'] for a in annotations) == {1: 70, 2: 70, 3: 70}
    assert set(i['sample'] for i in images).isdisjoint(split['membership']['val'])
    write(HERE / 'train2091-core210.coco.json', dict(images=images, annotations=annotations,
          categories=original['categories'], core86_sha256=selected['core_sha256'],
          train2091_freeze_sha256=selected['split_sha256']))
    write(HERE / 'review.json', dict(added=124, counts=dict(Counter(d['status'] for d in decisions)), rows=decisions))
    print('Core210 verified:', Counter(d['status'] for d in decisions))


if __name__ == '__main__':
    main()
