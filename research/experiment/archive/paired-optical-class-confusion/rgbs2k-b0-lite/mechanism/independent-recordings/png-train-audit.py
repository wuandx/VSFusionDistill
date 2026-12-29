"""Inspect only the two PNGs named by each RGBS2K official Train ID."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import struct
from tempfile import gettempdir
from zipfile import ZipFile
from zlib import crc32


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[5] / "DataSet/sources/rgbs2k"
TRAIN_SHA256 = "dbab6e51cdd1833eaf345cd912374d17c0b82d4e4ba1cfc347c06190d6607620"
METADATA = ("tIME", "tEXt", "zTXt", "iTXt", "eXIf")


def png_chunks(data):
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG signature")
    offset = 8
    kinds = set()
    while offset + 12 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, offset)
        offset += 12 + size
        if offset > len(data):
            raise ValueError("Truncated PNG chunk")
        kinds.add(kind.decode("ascii"))
        if kind == b"IEND":
            if size:
                raise ValueError("IEND contains data")
            return kinds, len(data) - offset
    raise ValueError("PNG has no IEND")


def inspect_mode(archive, ids, cache, mode, prefix, suffix):
    origins = Counter()
    chunk_counts = Counter()
    mtime = set()
    trailing_files = 0
    for sample in ids:
        member = f"RGBS2K/{prefix}/{sample}_{suffix}.png"
        info = archive.getinfo(member)
        local = cache / mode / f"{sample}.png"
        if local.is_file():
            data = local.read_bytes()
            origins["cache"] += 1
        else:
            data = archive.read(member)
            origins["archive"] += 1
        if len(data) != info.file_size or crc32(data) != info.CRC:
            raise ValueError(f"Archive size or CRC32 disagrees for {member}")
        try:
            kinds, trailing = png_chunks(data)
        except ValueError as ex:
            raise ValueError(f"{member}: {ex}") from ex
        chunk_counts.update(kinds)
        trailing_files += bool(trailing)
        mtime.add(datetime(*info.date_time).isoformat(timespec="seconds"))
    return {
        "source_by_verified_size_and_crc32": dict(origins),
        "files": len(ids),
        "files_by_chunk_type": dict(sorted(chunk_counts.items())),
        "files_by_metadata_chunk": {key: chunk_counts[key] for key in METADATA},
        "files_with_trailing_data": trailing_files,
        "zip_member_mtime": {"distinct": len(mtime), "min": min(mtime), "max": max(mtime)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Directory containing train.txt and RGBS2K.zip")
    parser.add_argument("--cache", type=Path, default=Path(gettempdir()) / "rgbs2k-b0-lite-official-train",
                        help="Optional byte-identical cached camera/ and sonar/ PNGs (missing images are read from ZIP)")
    parser.add_argument("--out", type=Path, default=HERE / "png-train-audit.json")
    args = parser.parse_args()
    raw = (args.source / "train.txt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA256:
        raise ValueError("Train whitelist SHA-256 differs from the frozen author list")
    ids = raw.decode("utf-8-sig").splitlines()
    if len(ids) != 1576 or len(set(ids)) != 1576 or not all(re.fullmatch(r"[A-Za-z]+_\d+", s) for s in ids):
        raise ValueError("Unexpected Train whitelist membership")
    modes = {}
    with ZipFile(args.source / "RGBS2K.zip") as archive:
        for mode, prefix, suffix in (("camera", "RGB/Imgs", "RGB"), ("sonar", "SNR/Viss", "SNR")):
            modes[mode] = inspect_mode(archive, ids, args.cache, mode, prefix, suffix)
    report = {
        "doi": "10.5281/zenodo.19114162",
        "train_txt_sha256": TRAIN_SHA256,
        "unique_train_pairs": len(ids),
        "total_pngs": sum(v["files"] for v in modes.values()),
        "archive_member_selection": "Exact RGB/Imgs and SNR/Viss paths from official train.txt only",
        "timestamp_convention": "ZIP member modification times, timezone unspecified; acquisition time unverified",
        "modes": modes,
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {report['total_pngs']} PNGs from {len(ids)} official Train IDs.")


if __name__ == "__main__":
    main()
