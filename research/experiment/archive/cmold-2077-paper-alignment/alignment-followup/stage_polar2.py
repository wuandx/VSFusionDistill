"""Render the frozen Train2077/Val725 sonar pairs in public UXO polar2 coordinates."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1]
ROOT = HERE.parents[3]
sys.path.append(str(ROOT / 'tools/annotation'))
from check_official_sonar_coordinates import Geometry, MetadataShim, load_beam_tables, official_reference
sys.path.remove(str(ROOT / 'tools/dependencies/_sonar_audit_deps'))

EVIDENCE = HERE.parent / 'evidence'
DATA = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2'
TRAIN = ARCHIVE / 'sonar-human-pseudo-kd/train2091-core86/random-review/train-core-and-pseudo.coco.json'
VAL = ARCHIVE / 'cmold-single-loss/factorial/val725-coco.json'
METADATA_KEYS = ('SoundSpeed', 'SampleStartDelay', 'SamplePeriod', 'PingMode', 'SamplesPerBeam')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    temp.replace(path)


class Renderer:
    def __init__(self, source):
        self.source = source
        self.tables = load_beam_tables()
        self.reference = official_reference(self.tables)
        self.verified = set()

    @lru_cache(maxsize=40)
    def recording(self, recording):
        folders = list(self.source.glob(f'*/{recording}'))
        assert len(folders) == 1, (recording, folders)
        folder = folders[0]
        with (folder / 'aris_frame_meta.csv').open(encoding='utf-8-sig', newline='') as stream:
            meta = {int(m['FrameIndex']): m for m in csv.DictReader(stream)}
        return folder, meta

    @lru_cache(maxsize=1)
    def lookup(self, key, width):
        params = dict(zip(METADATA_KEYS, key, strict=True))
        geometry = Geometry(params, self.tables[width], 1000)
        indices = np.arange(1, geometry.h * geometry.w + 1, dtype=np.int32).reshape(geometry.h, geometry.w)
        lookup = np.zeros((geometry.H, geometry.W), dtype=np.int32)
        for shift in (0, 8, 16):
            lookup += geometry.render(((indices >> shift) & 255).astype(np.uint8)).astype(np.int32) << shift
        return lookup, params

    def render(self, raw, recording, frame, box):
        folder, frames = self.recording(recording)
        source_path = folder / 'aris_raw' / f'{frame:04d}.pgm'
        source = cv2.imread(str(source_path), cv2.IMREAD_GRAYSCALE)
        assert source is not None and np.array_equal(raw, source), source_path
        m = frames[frame]
        key = tuple(float(m[k]) for k in METADATA_KEYS[:3]) + tuple(int(m[k]) for k in METADATA_KEYS[3:])
        lookup, params = self.lookup(key, raw.shape[1])
        fan = np.r_[np.uint8(0), raw.ravel()][lookup]
        x, y, w, h = box
        yy, xx = np.ogrid[:raw.shape[0], :raw.shape[1]]
        mask = (xx + .5 >= x) & (xx + .5 < x + w) & (yy + .5 >= y) & (yy + .5 < y + h)
        mapped = np.r_[False, mask.ravel()][lookup]
        fy, fx = np.nonzero(mapped)
        assert len(fy), (recording, frame, box)
        tag = (key, raw.shape[1])
        if tag not in self.verified:
            assert np.array_equal(self.reference(raw, 0, MetadataShim(params), 1000), fan)
            assert np.array_equal(self.reference(mask.astype(np.uint8), 0, MetadataShim(params), 1000), mapped)
            self.verified.add(tag)
        return fan, [int(fx.min()), int(fy.min()), int(fx.max() - fx.min() + 1), int(fy.max() - fy.min() + 1)]


def stage_recording(task):
    source, role, out, pairs = task
    renderer = Renderer(source)
    images, labels, ledger = [], [], []
    for im, label in pairs:
        sample, recording = im['sample'], im['recording']
        assert sample.rsplit('_', 1)[0] == recording
        png = DATA / 'images' / 'sonar' / role / f'{sample}.png'
        raw = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
        assert raw is not None and raw.shape == (im['height'], im['width']), png
        fan, box = renderer.render(raw, recording, int(sample.rsplit('_', 1)[1]), label['bbox'])
        name = Path('images') / role / f'{sample}.png'
        dest = out / name
        if dest.exists():
            assert np.array_equal(cv2.imread(str(dest), cv2.IMREAD_GRAYSCALE), fan), dest
        else:
            temp = dest.with_suffix('.tmp.png')
            assert cv2.imwrite(str(temp), fan, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            temp.replace(dest)
        x, y, w, h = box
        assert x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= fan.shape[1] and y + h <= fan.shape[0]
        images.append(dict(im, file_name=name.as_posix(), width=fan.shape[1], height=fan.shape[0]))
        labels.append(dict(label, bbox=box, area=w * h))
        ledger.append(dict(sample=sample, raw_sha256=digest(png), fan_sha256=digest(dest), raw_box=label['bbox']))

    return images, labels, ledger, renderer.verified


def stage_role(role, frozen, registry, source, out, limit, workers):
    src = TRAIN if role == 'train' else VAL
    sha_key = 'merged_sha256' if role == 'train' else 'val_sha256'
    member_key = 'members' if role == 'train' else 'val'
    assert digest(src) == frozen[sha_key]
    original = read(src)
    imgs, annotations = original['images'], {row['image_id']: row for row in original['annotations']}
    assert sorted(row['sample'] for row in imgs) == sorted(frozen[member_key])
    assert len(imgs) == len(annotations) == (2077 if role == 'train' else 725)
    expected_records = frozen['train_recordings' if role == 'train' else 'val_recordings']
    assert {im['recording'] for im in imgs} == set(expected_records)

    groups = defaultdict(list)
    for im in sorted(imgs, key=lambda row: row['sample'])[:limit]:
        assert not registry[im['recording']]['original_research_held_out']
        groups[im['recording']].append((im, annotations[im['id']]))
    tasks = [(source, role, out, pairs) for pairs in groups.values()]
    images, labels, ledger, geometries = [], [], [], set()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for stage_images, stage_labels, stage_ledger, verified in pool.map(stage_recording, tasks):
            images.extend(stage_images)
            labels.extend(stage_labels)
            ledger.extend(stage_ledger)
            geometries.update(verified)
            print(f'{role}: {len(images)}/{sum(map(len, groups.values()))}', flush=True)

    assert [r['category_id'] for r in labels] == [annotations[r['id']]['category_id'] for r in images]
    save(out / f'sonar-{role}.coco.json', dict(images=images, annotations=labels, categories=original['categories']))
    save(out / f'sonar-{role}-hashes.json', ledger)
    return len(images), geometries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    assert args.source.is_dir() and args.workers >= 1
    assert args.limit is None or 1 <= args.limit < 725
    assert not (args.output / 'complete.json').exists()
    cv2.setNumThreads(1)
    for role in ('train', 'val'):
        (args.output / 'images' / role).mkdir(parents=True, exist_ok=True)
    frozen = read(EVIDENCE / 'inputs.json')
    assert not set(frozen['train_recordings']) & set(frozen['val_recordings'])
    registry = read(DATA / 'recordings.json')
    counts, verified = {}, set()
    for role in ('train', 'val'):
        count, geometries = stage_role(role, frozen, registry, args.source, args.output, args.limit, args.workers)
        counts[role] = count
        verified.update(geometries)
    files = sorted(args.output.glob('sonar-*.json'))
    assert len(files) == 4
    result = dict(counts=counts, smoke=args.limit is not None, pixels_per_metre=1000,
                  official_geometries_verified=len(verified),
                  files={path.name: digest(path) for path in files},
                  input_sha256=digest(EVIDENCE / 'inputs.json'))
    save(args.output / 'complete.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
