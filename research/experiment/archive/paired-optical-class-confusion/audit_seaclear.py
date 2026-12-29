"""Audit the original SeaClear2.0 v1 sample ZIP. Requires Python 3.10+ and Pillow.

Usage: python audit_seaclear.py sc2_marseilles_udod.zip output.json
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
import zipfile

from PIL import Image


DATASET = "79b4c858-2344-41e0-bd12-6e44b4d83d39"
ROOT_URL = "https://data.4tu.nl"
EXPECTED_MD5 = "f8ce2698f08c3c37b42949fda44af88d"
NAMES = ["ROV", "plant", "animal", "trash"]
MODALITIES = ["camera", "sonar"]


def summarize_frames(rows, keys):
    frames = [rows[k] for k in keys]
    return {
        "images": len(frames),
        "label_files": sum(row["has_txt"] for row in frames),
        "empty_txt": sum(row["has_txt"] and not sum(row["raw"]) for row in frames),
        "no_valid_box": sum(not sum(row["valid"]) for row in frames),
        "multi_instance": sum(sum(row["valid"]) >= 2 for row in frames),
        "multi_class": sum(sum(n > 0 for n in row["valid"]) >= 2 for row in frames),
        "repeated_class": sum(max(row["valid"]) >= 2 for row in frames),
        "positive_frames": [sum(row["valid"][k] > 0 for row in frames) for k in range(4)],
        "raw_instances": [sum(row["raw"][k] for row in frames) for k in range(4)],
        "valid_instances": [sum(row["valid"][k] for row in frames) for k in range(4)],
    }


def count_labels(blob, name, issues):
    raw = [0] * 4
    valid = [0] * 4
    for line_no, line in enumerate(blob.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        class_field, *fields = line.split()
        category = int(class_field)
        assert 0 <= category < len(NAMES), (name, line_no, category)
        x, y, width, height = map(float, fields)
        raw[category] += 1
        corners = [x - width/2, y - height/2, x + width/2, y + height/2]
        if (not all(math.isfinite(v) for v in corners)
                or width <= 0 or height <= 0
                or min(corners) < -1e-5 or max(corners) > 1 + 1e-5):
            issues.append({"path": name, "line": line_no, "text": line})
        else:
            valid[category] += 1
    return raw, valid


def audit(archive):
    archive_md5 = hashlib.md5()
    archive_sha256 = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            archive_md5.update(block)
            archive_sha256.update(block)
    if archive_md5.hexdigest() != EXPECTED_MD5:
        raise ValueError("Archive MD5 differs from the v1 4TU record")

    data = {}
    image_info = {}
    issues = []
    with zipfile.ZipFile(archive) as z:
        entries = defaultdict(dict)
        for item in z.infolist():
            if item.is_dir():
                continue
            path = PurePosixPath(item.filename)
            top, folder, filename = path.parts
            assert top == "sc2_marseilles_udod" and path.stem.isdigit() and len(path.stem) == 5
            assert path.suffix == (".txt" if folder.endswith("_labels") else ".jpg")
            assert path.stem not in entries[folder]
            entries[folder][path.stem] = item.filename
        assert set(entries) == {m + "_" + t for m in MODALITIES for t in ("images", "labels")}
        for mode in MODALITIES:
            images = entries[mode + "_images"]
            labels = entries[mode + "_labels"]
            assert labels.keys() <= images.keys()
            data[mode] = {}
            sizes = Counter()
            jpeg_info = Counter()
            exif_tags = Counter()
            hashes = defaultdict(list)
            modification_times = []
            for key, image_path in sorted(images.items()):
                raw_image = z.read(image_path)
                modification_times.append(datetime(*z.getinfo(image_path).date_time).isoformat())
                hashes[hashlib.sha256(raw_image).hexdigest()].append(key)
                with Image.open(BytesIO(raw_image)) as im:
                    assert im.format == "JPEG"
                    im.load()
                    sizes[f"{im.width}x{im.height}"] += 1
                    jpeg_info.update(im.info.keys())
                    exif_tags.update(str(tag) for tag in im.getexif().keys())
                label_path = labels.get(key)
                blob = z.read(label_path) if label_path else b""
                raw, valid = count_labels(blob, label_path, issues)
                data[mode][key] = {"has_txt": bool(label_path), "raw": raw, "valid": valid}
            image_info[mode] = {
                "dimensions": sizes, "jpeg_metadata_keys_counts": jpeg_info,
                "exif_tag_counts": exif_tags,
                "zip_modification_time_range": [min(modification_times), max(modification_times)],
                "distinct_zip_modification_times": len(set(modification_times)),
                "byte_identical_jpeg_groups": [group for group in hashes.values() if len(group) > 1],
            }

    camera, sonar = [data[m] for m in MODALITIES]
    keys = sorted(camera.keys() & sonar.keys())
    cross = Counter()
    coframes = [0] * 4
    camera_only_class = [0] * 4
    sonar_only_class = [0] * 4
    max_same_class = [0] * 4
    for key in keys:
        cam, son = camera[key]["valid"], sonar[key]["valid"]
        na, nb = sum(cam), sum(son)
        cross["both_positive"] += bool(na and nb)
        cross["camera_positive_only"] += bool(na and not nb)
        cross["sonar_positive_only"] += bool(nb and not na)
        cross["both_empty"] += not (na or nb)
        cross["both_multi_instance"] += min(na, nb) > 1
        cross["either_multi_instance"] += max(na, nb) > 1
        cross["any_shared_class"] += any(a and b for a, b in zip(cam, son))
        for k, (a, b) in enumerate(zip(cam, son)):
            coframes[k] += bool(a and b)
            camera_only_class[k] += bool(a and not b)
            sonar_only_class[k] += bool(b and not a)
            max_same_class[k] += min(a, b)
    return {
        "doi": f"10.4121/{DATASET}.v1",
        "license": "CC BY 4.0",
        "landing": f"{ROOT_URL}/datasets/{DATASET}/1",
        "publisher_readme": f"{ROOT_URL}/file/{DATASET}/09ae57cc-a51e-479c-b1cd-dd1a121fb84c",
        "publisher_readme_sha256": "3a0babdf35badfc53822155807767590042bccd1b4cdb0d9b6189ce44a49b513",
        "original_archive_url": f"{ROOT_URL}/file/{DATASET}/76faf52b-6f7b-414c-bdd4-03f2a5885f63",
        "archive_bytes": archive.stat().st_size,
        "archive_md5_matches_publisher": True,
        "archive_md5": archive_md5.hexdigest(),
        "archive_sha256": archive_sha256.hexdigest(),
        "classes_in_array_order": NAMES,
        "geometry_rule": "Finite corners within normalized image bounds (1e-5 tolerance), width > 0, height > 0.",
        "invalid_boxes": issues,
        "image_metadata": image_info,
        "inventory": {m: summarize_frames(data[m], data[m].keys()) for m in MODALITIES},
        "paired": {m: summarize_frames(data[m], keys) for m in MODALITIES},
        "unpaired_ids": {m: sorted(data[m].keys() - set(keys)) for m in MODALITIES},
        "paired_frame_counts": cross,
        "paired_positive_in_both_by_class": coframes,
        "paired_camera_only_positive_by_class": camera_only_class,
        "paired_sonar_only_positive_by_class": sonar_only_class,
        "upper_bound_same_class_instance_pairs": max_same_class,
        "label_ledger": data,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.archive), indent=2) + "\n", encoding="utf-8")
