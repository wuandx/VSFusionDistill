"""Freeze the reviewed Core420 labels and selected pseudo-labels together."""

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
EVIDENCE = HERE / 'evidence'
VIEW = ROOT / 'DataSet/reviews/sonar-human-pseudo-kd/core420/train2091-core420.coco.json'
PAIR = HERE.parent / 'paired-a/evidence'
START = HERE.parent / 'evidence/core420'
SPLIT = ROOT / 'runs/sonar-teacher-cmold-2655/ap50-followup/flyby/freeze.json'


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def main():
    manifest = read(PAIR/'inputs.json')
    pseudo_file = PAIR/'core420-labels.coco.json'
    assert sha(pseudo_file) == manifest['label_sha256s']['core420']
    assert sha(VIEW) == manifest['core420_sha256']
    assert sha(SPLIT) == manifest['split_sha256']
    assert sha(START/'raw.pth') == read(START/'complete.json')['weight_sha256']
    assert read(START/'complete.json')['updates'] == 550
    split = read(SPLIT)
    train = {row['image']['sample']: row for row in split['modalities']['sonar']['train']}
    core, pseudo = [read(path) for path in (VIEW, pseudo_file)]
    assert core['categories'] == pseudo['categories']
    images, labels = {}, {}
    for source, count, lineage in ((core, 420, 'core420_reviewed'), (pseudo, 1654, 'core420_pseudo')):
        annotations = {row['image_id']: row for row in source['annotations']}
        assert len(source['images']) == len(annotations) == count
        for image in source['images']:
            sample = image['sample']
            ref = train[sample]
            proof = ref['image']
            annotation = annotations[image['id']]
            assert sample not in images and (image['id'], image['width'], image['height']) == (
                proof['id'], proof['width'], proof['height'])
            assert annotation['category_id'] == ref['annotation']['category_id']
            images[sample] = {**proof, 'image_sha256': ref['bytes'], 'annotation_lineage': lineage}
            labels[sample] = annotation
    members = sorted(images)
    assert len(members) == 2074 and [image['sample'] for image in pseudo['images']] == manifest['members']
    assert set(members).isdisjoint(set(split['membership']['val']) | set(split['membership']['holdout']))
    EVIDENCE.mkdir(exist_ok=True)
    merged = EVIDENCE/'core420-merged-labels.coco.json'
    save(merged, dict(images=[images[i] for i in members], annotations=[labels[i] for i in members],
                      categories=core['categories']))
    save(EVIDENCE/'inputs.json', dict(
        images=2074, reviewed=420, pseudo=1654, steps=260, updates=10350, epochs=40,
        members=members, split_sha256=sha(SPLIT), core_sha256=sha(VIEW),
        pseudo_sha256=sha(pseudo_file), core420_initial_weight_sha256=sha(START/'raw.pth'),
        protocol_sha256=sha(HERE/'protocol.md'), label_sha256s={'core420-merged': sha(merged)}))
    print('2,074 training images verified')


if __name__ == '__main__':
    main()
