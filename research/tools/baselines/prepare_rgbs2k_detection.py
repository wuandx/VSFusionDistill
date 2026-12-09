"""Materialize single-instance detection pairs from the frozen RGBS2K mask release."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import md5, sha256
from io import BytesIO, RawIOBase
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from prepare_scene_baselines import dump, sha


MODALITIES = {'camera': 'RGB', 'sonar': 'SNR'}


class ArchiveRanges(RawIOBase):
    def __init__(self, prefix, tail):
        layout = json.loads((tail / 'layout.json').read_bytes())
        self.size = layout['archive_size']
        assert self.size == 10418274368 and layout['archive_md5'] == 'md5:63425b0b135f66fcb2b1494db93beb57'
        assert prefix.stat().st_size >= layout['prefix_end']
        self.spans = [(0, layout['prefix_end'], prefix)]
        for row in layout['segments']:
            path = tail / row['name']
            assert path.stat().st_size == row['end'] - row['start']
            self.spans.append((row['start'], row['end'], path))
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = {0: 0, 1: self.position, 2: self.size}[whence] + offset
        return self.position

    def read(self, length=-1):
        remaining = self.size - self.position
        length = remaining if length < 0 else min(length, remaining)
        chunks = []
        while length > 0:
            span = next((row for row in self.spans if row[0] <= self.position < row[1]), None)
            if span is None:
                raise ValueError(f'Archive range not available at {self.position}')
            start, end, path = span
            n = min(length, end - self.position)
            with path.open('rb') as stream:
                stream.seek(self.position - start)
                data = stream.read(n)
            assert len(data) == n
            chunks.append(data)
            self.position += n
            length -= n
        return b''.join(chunks)


def box(mask):
    values = np.unique(mask)
    foreground = values[values > 0]
    if len(foreground) != 1:
        return None
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(mask == foreground[0], dtype=np.uint8), connectivity=8)
    if component_count != 2:
        return None
    return dict(category=int(foreground[0]), bbox=stats[1, :4].tolist(), mask_size=[mask.shape[1], mask.shape[0]])


def measure(source, entry):
    with Image.open(BytesIO(source.read(entry))) as mask:
        data = np.asarray(mask)
    assert data.ndim == 2, entry.filename
    return box(data)


def native_image(raw, modality, sonar_input='linear'):
    with Image.open(BytesIO(raw)) as source:
        if modality == 'camera' or sonar_input == 'brass':
            return source.convert('RGB')
        pixels = np.asarray(source)
        assert pixels.ndim == 2 and pixels.dtype.kind in ('i', 'u')
        assert pixels.min() >= 0 and pixels.max() <= 65535
        if pixels.dtype.itemsize > 1:
            pixels = ((pixels.astype(np.uint32) + 128) // 257).astype(np.uint8)
        return Image.fromarray(pixels).convert('RGB')


def assign_training_roles(records):
    by_class = defaultdict(list)
    for sample, record in records.items():
        by_class[record['category']].append(sample)
    roles = {}
    for category, samples in sorted(by_class.items()):
        order = sorted(samples, key=lambda s: sha256(f'rgbs2k-dev-v1:{s}'.encode()).hexdigest())
        count = len(order) // 5
        assert count > 0, category
        roles.update({key: ('val' if i < count else 'train') for i, key in enumerate(order)})
    return roles


def stage(args):
    root = args.output
    if args.ranges is not None:
        archive = ArchiveRanges(args.archive, args.ranges)
    else:
        assert args.archive.stat().st_size == 10418274368
        archive = args.archive
    if args.linear_freeze is not None:
        return stage_brass_training(args, archive)
    train_bytes = args.train_list.read_bytes()
    heldout = args.train_freeze is not None
    expected_md5 = '6169402603eaa18b9b3a4563e2282d93' if heldout else 'ec57bf63c0b0d18361949767bf832dd4'
    assert md5(train_bytes).hexdigest() == expected_md5
    ids = train_bytes.decode('utf-8-sig').splitlines()
    assert len(ids) == len(set(ids)) == (395 if heldout else 1576)
    prior = None
    if heldout:
        prior = json.loads(args.train_freeze.read_bytes())
        locked = json.loads(args.weight_lock.read_bytes())
        assert locked['source_freeze_sha256'] == sha(args.train_freeze)
        assert locked['protocol_sha256'] == sha(args.protocol)
        assert prior.get('sonar_input', 'linear') == args.sonar_input
        assert set(locked['models']) == {f'seed-{s}/{m}' for s in (0, 1) for m in ('a', 'c')}
        assert not set(ids).intersection(prior['candidates'].keys() | prior['exclusions'].keys())
    else:
        assert args.sonar_input == 'linear', 'Brass Train requires the frozen linear Train membership.'
    root.mkdir()
    data_roots = ({'camera': root / 'camera-holdout-data', 'sonar': root / 'sonar-holdout-data'} if heldout
                  else {'camera': root / 'camera-teacher/data', 'sonar': root / 'sonar-data'})
    for mod, destination in data_roots.items():
        (destination / mod).mkdir(parents=True)
    candidates, exclusions = {}, {}
    pixel_records = {mod: {r[mod]['pixels_sha256'] for r in prior['candidates'].values()} if heldout else set()
                     for mod in MODALITIES}
    with ZipFile(archive) as source:
        members = {PurePosixPath(info.filename): info for info in source.infolist() if not info.is_dir()}
        labels = json.loads(source.read(members[PurePosixPath('RGBS2K/scripts/map.json')]).decode('utf-8-sig'))
        categories = [dict(id=i, name=name) for name, i in sorted(labels.items(), key=lambda item: item[1]) if i]
        assert [c['id'] for c in categories] == list(range(1, 11))
        files = {(p.parts[1], p.parts[2], p.stem.removesuffix(f'_{p.parts[1]}')): entry
                 for p, entry in members.items() if len(p.parts) == 4 and p.parts[0] == 'RGBS2K'
                 and p.parts[1] in MODALITIES.values() and p.parts[2] in ('Imgs', 'Msks', 'Viss')}
        for sample in sorted(ids):
            annotation = {m: measure(source, files[tag, 'Msks', sample]) for m, tag in MODALITIES.items()}
            if any(a is None for a in annotation.values()):
                exclusions[sample] = 'not_single_instance_in_both_modalities'
                continue
            if annotation['camera']['category'] != annotation['sonar']['category']:
                exclusions[sample] = 'cross_modal_class_mismatch'
                continue
            images, hashes = {}, {}
            shapes_match = True
            for mod, tag in MODALITIES.items():
                folder = 'Viss' if mod == 'sonar' and args.sonar_input == 'brass' else 'Imgs'
                native = native_image(source.read(files[tag, folder, sample]), mod, args.sonar_input)
                if list(native.size) != annotation[mod]['mask_size']:
                    shapes_match = False
                    break
                hashes[mod] = sha256(native.tobytes()).hexdigest()
                images[mod] = native
            if not shapes_match:
                exclusions[sample] = 'native_image_mask_shape_mismatch'
                continue
            if any(hashes[m] in pixel_records[m] for m in MODALITIES):
                exclusions[sample] = 'duplicate_decoded_pixels'
                continue
            pair = {'category': annotation['sonar']['category']}
            for mod, image in images.items():
                name = f'{mod}/{sample}.png'
                path = data_roots[mod] / name
                image.save(path, compress_level=1)
                pixel_records[mod].add(hashes[mod])
                pair[mod] = dict(annotation[mod], file_name=name, pixels_sha256=hashes[mod], bytes_sha256=sha(path))
            candidates[sample] = pair
    assert len(candidates) + len(exclusions) == len(ids)
    if heldout:
        split = {'holdout': sorted(candidates)}
        assert len({r['category'] for r in candidates.values()}) >= 2
    else:
        roles = assign_training_roles(candidates)
        assert {r['category'] for r in candidates.values()} == set(range(1, 11))
        split = {role: sorted(key for key, member_role in roles.items() if member_role == role) for role in ('train', 'val')}
    counts = {role: len(members) for role, members in split.items()}
    class_counts = {role: dict(Counter(candidates[s]['category'] for s in members)) for role, members in split.items()}
    grouping = {role: len(class_counts[role]) for role in split}
    area_by_class = defaultdict(list)
    for sample in split.get('train', []):
        record = candidates[sample]['sonar']
        w, h = record['mask_size']
        _, _, bw, bh = record['bbox']
        area_by_class[record['category']].append(bw * bh / (w * h))
    area_thresholds = (prior['small_relative_area_by_class'] if heldout else
                       {category: float(np.quantile(values, 1/3)) for category, values in sorted(area_by_class.items())})
    chart = {c['id']: c['name'] for c in categories}
    manifest = dict(source='10.5281/zenodo.19114162',
                    archive_ranged=args.ranges is not None,
                    range_layout_sha256=sha(args.ranges / 'layout.json') if args.ranges is not None else None,
                    protocol_sha256=sha(args.protocol), counts=counts, class_counts=class_counts,
                    categories=categories, membership=split, recordings=grouping, small_relative_area_by_class=area_thresholds,
                    grouping_is_category_within_role=True, official_test_read=heldout,
                    candidates=candidates, exclusions=exclusions)
    if args.sonar_input == 'brass':
        manifest['sonar_input'] = 'brass'
    if heldout:
        manifest.update(official_test_sha256=sha(args.train_list), train_freeze_sha256=sha(args.train_freeze),
                        weight_lock_sha256=sha(args.weight_lock))
    else:
        manifest['official_train_sha256'] = sha(args.train_list)
    write_dataset(root, data_roots, manifest)
    print(json.dumps(dict(counts=counts, class_counts=class_counts, exclusion_counts=Counter(exclusions.values()))))


def stage_brass_training(args, archive_path):
    assert args.sonar_input == 'brass' and args.train_freeze is None
    base = json.loads(args.linear_freeze.read_bytes())
    assert not base['official_test_read'] and base.get('sonar_input', 'linear') == 'linear'
    train_bytes = args.train_list.read_bytes()
    assert md5(train_bytes).hexdigest() == 'ec57bf63c0b0d18361949767bf832dd4'
    assert base['official_train_sha256'] == sha(args.train_list)
    ids = set(train_bytes.decode('utf-8-sig').splitlines())
    assert ids == base['candidates'].keys() | base['exclusions'].keys()
    candidates = base['candidates']
    root = args.output
    root.mkdir()
    sonar_root = root / 'sonar-data'
    (sonar_root / 'sonar').mkdir(parents=True)
    seen = set()
    with ZipFile(archive_path) as archive:
        for sample, pair in candidates.items():
            record = pair['sonar']
            entry = f'RGBS2K/SNR/Viss/{sample}_SNR.png'
            image = native_image(archive.read(entry), 'sonar', 'brass')
            assert list(image.size) == record['mask_size'], sample
            pixels = sha256(image.tobytes()).hexdigest()
            assert pixels not in seen, sample
            seen.add(pixels)
            path = sonar_root / record['file_name']
            image.save(path, compress_level=1)
            record.update(pixels_sha256=pixels, bytes_sha256=sha(path), source_member=entry)
    manifest = dict(base, protocol_sha256=sha(args.protocol), sonar_input='brass',
                    camera_source_freeze_sha256=sha(args.linear_freeze))
    write_dataset(root, {'sonar': sonar_root}, manifest)
    print(json.dumps(dict(counts=manifest['counts'], class_counts=manifest['class_counts'], sonar_input='brass')))


def write_dataset(root, data_roots, manifest):
    counts = manifest['counts']
    split = manifest['membership']
    candidates = manifest['candidates']
    grouping = manifest['recordings']
    categories = manifest['categories']
    heldout = manifest['official_test_read']
    chart = {c['id']: c['name'] for c in categories}
    freeze = root / 'freeze.json'
    dump(freeze, manifest)
    for mod, destination in data_roots.items():
        ledger = {}
        for role, members in split.items():
            images, annotations, rows = [], [], []
            for image_id, sample in enumerate(members, 1):
                record = candidates[sample][mod]
                name, category = record['file_name'], record['category']
                w, h = record['mask_size']
                x, y, bw, bh = record['bbox']
                assert 0 <= x < x+bw <= w and 0 <= y < y+bh <= h
                group = f'{role}/{chart[category]}'
                image = dict(id=image_id, sample=sample, recording=group, width=w, height=h, scene=chart[category], file_name=name)
                images.append(image)
                annotations.append(dict(id=image_id, image_id=image_id, category_id=category,
                                        bbox=record['bbox'], area=bw*bh, iscrowd=0))
                row = dict(sample_id=sample, recording=group, role=role, scene_id=chart[category], width=w, height=h,
                           source_image_sha256=record['bytes_sha256'], fp_camera=None, fp_sonar=None,
                           boxes_camera=[], boxes_sonar=[], labels_camera=[], labels_sonar=[], deg_level='d0', deg_seed=0)
                row.update({f'fp_{mod}': name, f'boxes_{mod}': [record['bbox']], f'labels_{mod}': [category-1],
                            f'coco_{mod}_image_id': image_id})
                rows.append(row)
                ledger[name] = record['bytes_sha256']
            for kind, value in (('coco', dict(images=images, annotations=annotations, categories=categories)), ('dataset', rows)):
                filename = f'{mod}-{role}-{kind}.json'
                dump(destination / filename, value)
                ledger[filename] = sha(destination / filename)
        dump(destination / 'files-sha256.json', ledger)
        dump(destination / 'dataset-freeze.json', dict(counts=counts, recordings=grouping, membership=split,
             source_freeze_sha256=sha(freeze), dataset_sha256=sha(destination / 'files-sha256.json'),
             only_sonar_trainval=mod == 'sonar' and not heldout, modalities=[mod], test_content_read=heldout))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('archive', 'train-list', 'output', 'protocol'):
        parser.add_argument(f'--{flag}', type=Path, required=True)
    parser.add_argument('--ranges', type=Path)
    parser.add_argument('--train-freeze', type=Path)
    parser.add_argument('--weight-lock', type=Path)
    parser.add_argument('--sonar-input', choices=('linear', 'brass'), default='linear')
    parser.add_argument('--linear-freeze', type=Path)
    stage(parser.parse_args())
