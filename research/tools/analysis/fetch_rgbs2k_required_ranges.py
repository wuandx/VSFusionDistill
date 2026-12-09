"""Fetch source ZIP ranges needed for RGBS2K detection without visualizations."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path, PurePosixPath
from time import sleep
import urllib.request
from zipfile import ZipFile

from audit_rgbs2k_training_masks import RECORD, RemoteZipIndex


def download(root, url, size, start, end, name):
    dest = root / name
    partial = dest.with_suffix('.part')
    if dest.is_file():
        assert dest.stat().st_size == end - start
        return
    for attempt in range(6):
        offset = partial.stat().st_size if partial.is_file() else 0
        if offset == end - start:
            partial.replace(dest)
            return
        assert 0 <= offset < end - start
        first = start + offset
        req = urllib.request.Request(url, headers={'Range': f'bytes={first}-{end-1}'})
        try:
            with urllib.request.urlopen(req, timeout=35) as response:
                actual = response.headers.get('Content-Range')
                assert response.status == 206 and actual == f'bytes {first}-{end-1}/{size}', actual
                with partial.open('ab') as stream:
                    while raw := response.read(1024 ** 2):
                        stream.write(raw)
            assert partial.stat().st_size == end - start
            partial.replace(dest)
            print(f'{name} complete ({end-start} bytes)', flush=True)
            return
        except OSError as exc:
            print(f'{name} paused at {partial.stat().st_size if partial.exists() else 0} bytes ({type(exc).__name__})', flush=True)
            if attempt == 5:
                raise
            sleep(2 ** attempt)


def run(args):
    with urllib.request.urlopen(RECORD, timeout=20) as response:
        record = json.load(response)
    file = next(row for row in record['files'] if row['key'] == 'RGBS2K.zip')
    source = RemoteZipIndex(file)
    with ZipFile(source) as archive:
        optical, acoustic = [], []
        for info in archive.infolist():
            p = PurePosixPath(info.filename)
            if len(p.parts) == 4 and p.parts[0] == 'RGBS2K' and p.parts[2] in ('Imgs', 'Msks') and not info.is_dir():
                (optical if p.parts[1] == 'RGB' else acoustic).append(info)
            if p.as_posix() == 'RGBS2K/scripts/map.json':
                acoustic.append(info)
        prefix_end = max(i.header_offset + i.compress_size + 16384 for i in acoustic)
        tail_start = min(i.header_offset for i in optical)
    assert 0 < prefix_end < tail_start < source.size
    args.output.mkdir(exist_ok=True)
    cuts = [tail_start + (source.size - tail_start) * i // args.streams for i in range(args.streams+1)]
    segments = [dict(start=left, end=right, name=f'tail-{i}.bin') for i, (left, right) in enumerate(zip(cuts, cuts[1:]))]
    layout = dict(archive_size=source.size, archive_md5=file['checksum'], prefix_end=prefix_end, segments=segments,
                  membership_source_doi=record['doi'], index_checked=True)
    path = args.output / 'layout.json'
    if path.is_file():
        assert json.loads(path.read_bytes()) == layout
    else:
        path.write_text(json.dumps(layout, indent=2)+'\n', encoding='utf-8')
    print(f'Need prefix through {prefix_end} and archive tail from {tail_start}.', flush=True)

    def fetch(item):
        download(args.output, source.url, source.size, item['start'], item['end'], item['name'])

    with ThreadPoolExecutor(max_workers=args.streams) as pool:
        list(pool.map(fetch, segments))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--streams', type=int, default=4, choices=(2, 3, 4))
    run(parser.parse_args())
