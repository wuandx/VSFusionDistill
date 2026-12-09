"""Prepare development-only sonar KD follow-up manifests and verified stages."""

from argparse import ArgumentParser
from pathlib import Path
import json
import os

from prepare_scene_baselines import CLASSES, dump, sha
from recording_repartition_runtime import read


FLYBY = {'2023-09-20_182317', '2023-09-21_110049', '2023-09-21_124735'}


def freeze(source, protocol, mode):
    prior = read(source / 'freeze.json')
    inputs = ['recordings.json', 'pairs.jsonl']
    inputs.extend(f'{modality}_{role}_coco.json' for modality in ('camera', 'sonar') for role in ('train', 'val'))
    for name in inputs:
        assert sha(source / name) == prior['manifest_sha256'][name], name
    recordings = read(source / 'recordings.json')
    pairs = {}
    with (source / 'pairs.jsonl').open(encoding='utf-8') as stream:
        for pair in map(json.loads, stream):
            if pair['role'] in ('train', 'val') and not recordings[pair['recording']]['original_research_held_out']:
                assert pair['sample'] not in pairs
                pairs[pair['sample']] = pair
    splits = {'train': [], 'val': []}
    if mode == 'flyby':
        splits['holdout'] = []
    for sample, pair in pairs.items():
        role = 'holdout' if mode == 'flyby' and pair['recording'] in FLYBY else pair['role']
        splits[role].append(sample)
    counts = {role: len(members) for role, members in splits.items()}
    expected = dict(train=2091, val=725, holdout=224) if mode == 'flyby' else dict(train=2315, val=725)
    assert counts == expected
    counts_by_recording = {role: len({pairs[s]['recording'] for s in members}) for role, members in splits.items()}
    modalities = {}
    for modality in ('sonar', 'camera'):
        groups = {}
        for parent_role in ('train', 'val'):
            coco = read(source / f'{modality}_{parent_role}_coco.json')
            assert [r['name'] for r in coco['categories']] == CLASSES
            anns = {r['image_id']: r for r in coco['annotations']}
            samples = {im['sample']: im for im in coco['images']}
            for role, members in splits.items():
                if ('train' if role == 'holdout' else role) != parent_role:
                    continue
                rows = []
                for sample in members:
                    pair, im = pairs[sample], samples[sample]
                    a = anns[im['id']]
                    assert (im['id'], im['recording'], a['category_id'], im['file_name']) == (
                        pair['image_id'], pair['recording'], pair['category_id'], pair[modality]['file_name'])
                    x, y, w, h = a['bbox']
                    assert 0 <= x < x+w <= im['width'] and 0 <= y < y+h <= im['height']
                    rows.append(dict(image=im, annotation=a, bytes=pair[modality]['file_sha256'],
                                     pixels=pair[modality]['pixel_sha256']))
                groups[role] = rows
        for field in ('bytes', 'pixels'):
            seen = set()
            for rows in groups.values():
                values = {row[field] for row in rows}
                assert seen.isdisjoint(values)
                seen.update(values)
        modalities[modality] = groups
    return dict(mode=mode, counts=counts, recordings=counts_by_recording, membership=splits, modalities=modalities,
                held_recordings=sorted(FLYBY) if mode == 'flyby' else [], parent_sha256=sha(source / 'freeze.json'),
                inputs={name: prior['manifest_sha256'][name] for name in inputs}, protocol_sha256=sha(protocol))


def stage(root, manifest_path, protocol, modality, source, *, holdout=False, parent_layout=False):
    manifest = read(manifest_path)
    assert manifest['protocol_sha256'] == sha(protocol)
    original = manifest['modalities'][modality]
    roles = ('holdout',) if holdout else ('train', 'val')
    parent_ledger = None
    if parent_layout:
        identity = read(source / 'dataset-freeze.json')
        ledger_path = source / 'files-sha256.json'
        assert identity['source_freeze_sha256'] == manifest['parent_sha256']
        assert identity['dataset_sha256'] == sha(ledger_path)
        parent_ledger = read(ledger_path)
    (root / modality).mkdir(parents=True)
    ledger = {}
    for role in roles:
        images, annotations, dataset = [], [], []
        for row in original[role]:
            im, a = row['image'], row['annotation']
            name = f"{modality}/{Path(im['file_name']).name}"
            path = source / (name if parent_layout else im['file_name'])
            assert (parent_ledger is None or parent_ledger[name] == row['bytes']) and sha(path) == row['bytes']
            assert name not in ledger
            os.link(path, root / name)
            ledger[name] = row['bytes']
            images.append(dict(im, file_name=name))
            annotations.append(a)
            item = dict(sample_id=im['sample'], recording=im['recording'], role=role, scene_id=im['scene'],
                        width=im['width'], height=im['height'], source_image_sha256=row['bytes'],
                        fp_camera=None, fp_sonar=None, boxes_camera=[], boxes_sonar=[], labels_camera=[],
                        labels_sonar=[], deg_level='d0', deg_seed=0)
            item.update({f'fp_{modality}': name, f'boxes_{modality}': [a['bbox']],
                         f'labels_{modality}': [a['category_id'] - 1], f'coco_{modality}_image_id': im['id']})
            dataset.append(item)
        assert [row['sample_id'] for row in dataset] == manifest['membership'][role]
        categories = [dict(id=i, name=name) for i, name in enumerate(CLASSES, 1)]
        for form, value in (('coco', dict(images=images, annotations=annotations, categories=categories)), ('dataset', dataset)):
            filename = f'{modality}-{role}-{form}.json'
            dump(root / filename, value)
            ledger[filename] = sha(root / filename)
    index = root / 'files-sha256.json'
    dump(index, ledger)
    proof = {field: {r: manifest[field][r] for r in roles} for field in ('counts', 'recordings', 'membership')}
    dump(root / 'dataset-freeze.json', dict(proof, source_freeze_sha256=sha(manifest_path), dataset_sha256=sha(index),
         only_sonar_trainval=modality == 'sonar' and not holdout, modalities=[modality], test_content_read=False))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('full', 'flyby'))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    assert not args.output.exists()
    value = freeze(args.source, args.protocol, args.mode)
    dump(args.output, value)
    print(value['counts'], value['recordings'])
