"""Inspect a fixed training-mask sample from the RGBS2K public release."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import urllib.request
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
import zlib

import cv2
import numpy as np
from PIL import Image


RECORD = 'https://zenodo.org/api/records/19114162'


class RemoteZipIndex(io.RawIOBase):
    def __init__(self, file):
        self.size = file['size']
        self.url = file['links']['self']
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

    def range(self, start, length):
        assert 0 <= start < self.size and 0 < length <= min(12 * 1024 ** 2, self.size - start)
        end = start + length - 1
        request = urllib.request.Request(self.url, headers={'Range': f'bytes={start}-{end}'})
        with urllib.request.urlopen(request, timeout=30) as response:
            assert response.status == 206 and response.headers['Content-Range'] == f'bytes {start}-{end}/{self.size}'
            result = response.read(length)
        assert len(result) == length
        return result

    def read(self, length=-1):
        remainder = self.size - self.position
        length = remainder if length < 0 else min(length, remainder)
        if length == 0:
            return b''
        data = self.range(self.position, length)
        self.position += length
        return data

    def member(self, entry):
        # Read the local header and payload in one request. ZipInfo carries the verified central-directory CRC.
        raw = self.range(entry.header_offset, 4096 + entry.compress_size)
        assert raw[:4] == b'PK\x03\x04'
        start = 30 + int.from_bytes(raw[26:28], 'little') + int.from_bytes(raw[28:30], 'little')
        packed = raw[start:start+entry.compress_size]
        assert len(packed) == entry.compress_size
        assert entry.compress_type in (ZIP_DEFLATED, ZIP_STORED)
        data = zlib.decompress(packed, -15) if entry.compress_type == ZIP_DEFLATED else packed
        assert len(data) == entry.file_size and zlib.crc32(data) == entry.CRC
        return data


def inspect_mask(data):
    with Image.open(io.BytesIO(data)) as image:
        info = dict(mode=image.mode, size=image.size, sha256=hashlib.sha256(data).hexdigest())
        mask = np.asarray(image)
    assert mask.ndim == 2, (info['mode'], mask.shape)
    counts = {}
    for value in np.unique(mask).tolist():
        if value == 0:
            continue
        n, _, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(mask == value, dtype=np.uint8), connectivity=8)
        counts[str(value)] = dict(count=n-1, areas=sorted(stats[1:, cv2.CC_STAT_AREA].tolist(), reverse=True))
    return dict(info, components=counts)


def run(output):
    with urllib.request.urlopen(RECORD, timeout=20) as response:
        record = json.load(response)
    files = {row['key']: row for row in record['files']}
    train = files['train.txt']
    with urllib.request.urlopen(train['links']['self'], timeout=20) as response:
        source = response.read()
    assert hashlib.md5(source).hexdigest() == train['checksum'].removeprefix('md5:')
    ids = source.decode('utf-8-sig').splitlines()
    assert len(ids) == len(set(ids)) == 1576
    by_class = defaultdict(list)
    for sample in sorted(ids):
        by_class[sample.rsplit('_', 1)[0]].append(sample)
    selected = [members[i] for members in by_class.values() for i in (0, len(members)//2, len(members)-1)]
    assert len(selected) == len(set(selected))
    archive = RemoteZipIndex(files['RGBS2K.zip'])
    with ZipFile(archive) as z:
        entries = {PurePosixPath(e.filename): e for e in z.infolist() if not e.is_dir()}
    masks = {(path.parts[1], path.stem.removesuffix(f'_{path.parts[1]}')): info for path, info in entries.items()
             if len(path.parts) == 4 and path.parts[0] == 'RGBS2K' and path.parts[2] == 'Msks'}
    label_map = next(info for path, info in entries.items() if path.as_posix() == 'RGBS2K/scripts/map.json')
    mapping = json.loads(archive.member(label_map).decode('utf-8-sig'))

    def inspect(sample):
        by_modality = {modality: inspect_mask(archive.member(masks[modality, sample])) for modality in ('RGB', 'SNR')}
        rgb, sonar = (by_modality[key]['components'] for key in ('RGB', 'SNR'))
        single = (len(rgb) == len(sonar) == 1 and rgb.keys() == sonar.keys()
                  and all(row['count'] == 1 for row in [*rgb.values(), *sonar.values()]))
        return sample, dict(by_modality=by_modality, same_single_component=single)

    with ThreadPoolExecutor(max_workers=4) as pool:
        samples = dict(pool.map(inspect, selected))
    output.write_text(json.dumps(dict(doi=record['doi'], training_md5=train['checksum'], label_map=mapping,
                                      train_per_prefix={k: len(v) for k, v in by_class.items()}, samples=samples),
                                 indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
