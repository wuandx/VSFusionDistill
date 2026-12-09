"""Build the local review index from the current frozen camera and sonar COCO files."""
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "DataSet/paired_scene_coverage_compact/bomb-val-test-swap-4787"
TRAIN = ROOT / "DataSet/reviews/grenade_paired_camera_expansion"
VIEWER = SPLIT / "pairs"
COUNTS = {"train": 4787, "val": 445, "test": 608}


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def index_coco(path, frozen, expected):
    content = path.read_bytes()
    assert sha(content) == frozen[path.relative_to(ROOT).as_posix()], path
    coco = json.loads(content)
    samples = {row["sample"]: row for row in coco["images"]}
    ids = {row["id"] for row in coco["images"]}
    boxes = {row["image_id"]: row for row in coco["annotations"]}
    assert len(samples) == len(ids) == len(coco["images"]) == expected, path
    assert len(boxes) == len(coco["annotations"]) == expected and boxes.keys() == ids, path
    return samples, boxes, coco["categories"]


def image_entry(image, box, role, side, hashes):
    path = (ROOT / image["file_name"]).resolve()
    assert path.is_relative_to(ROOT / "DataSet"), path
    size = (image["width"], image["height"])
    content = path.read_bytes()
    hashes[side][sha(content)][role].append(image["sample"])
    with Image.open(path) as source:
        assert source.size == size, path
        source.load()
    x, y, w, h = box["bbox"]
    assert all(map(math.isfinite, (x, y, w, h)))
    assert w > 0 and h > 0
    # Retain any published boxes extending beyond the image.
    outside = x < 0 or y < 0 or x + w > size[0] or y + h > size[1]
    url = quote(Path(os.path.relpath(path, VIEWER)).as_posix(), safe="/")
    return [url, *size, [x, y, w, h]], outside


def main():
    heldout = read(SPLIT / "verification.json")["generated_sha256"]
    frozen = {**read(TRAIN / "freeze.json")["inputs_outputs_sha256"], **heldout}
    result, summary, samples_seen, recordings_seen = {}, {}, set(), set()
    hashes = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for role, count in COUNTS.items():
        directory = TRAIN if role == "train" else SPLIT
        camera, camera_boxes, cats = index_coco(directory / f"camera_{role}_coco.json", frozen, count)
        sonar, sonar_boxes, sonar_cats = index_coco(directory / f"sonar_{role}_coco.json", frozen, count)
        assert camera.keys() == sonar.keys() and cats == sonar_cats, role
        if role != "train":
            manifest = SPLIT / f"{role}.txt"
            data = manifest.read_bytes()
            assert sha(data) == frozen[manifest.relative_to(ROOT).as_posix()]
            members = data.decode().splitlines()
            assert len(members) == count and set(members) == camera.keys()
        recordings = {image["recording"] for image in camera.values()}
        assert samples_seen.isdisjoint(camera) and recordings_seen.isdisjoint(recordings), role
        samples_seen.update(camera)
        recordings_seen.update(recordings)
        out_of_bounds, classes, pairs = Counter(), Counter(), []
        for sample in sorted(camera):
            cam, son = camera[sample], sonar[sample]
            cam_box, son_box = camera_boxes[cam["id"]], sonar_boxes[son["id"]]
            assert cam["recording"] == son["recording"], sample
            scene = cam.get("scene_id") or cam["scene"]
            assert scene == (son.get("scene_id") or son["scene"]), sample
            category = cam_box["category_id"]
            assert category == son_box["category_id"] and category in (1, 2, 3), sample
            sides = []
            for side, image, box in (("camera", cam, cam_box), ("sonar", son, son_box)):
                entry, outside = image_entry(image, box, role, side, hashes)
                sides.append(entry)
                out_of_bounds[side] += outside
            classes[category] += 1
            pairs.append([sample, cam["recording"], category, scene, *sides])
        result[role] = pairs
        summary[role] = dict(pairs=count, recordings=len(recordings), class_counts=dict(classes),
                             out_of_bounds_boxes=dict(out_of_bounds))
    duplicates = {
        side: {digest: dict(roles) for digest, roles in entries.items() if len(roles) > 1}
        for side, entries in hashes.items()
    }
    audit = dict(splits=summary, cross_split_identical_files=duplicates,
                 decoded_images=2 * len(samples_seen))
    manifest = "const pairedData = " + json.dumps(result, separators=(",", ":"), ensure_ascii=False) + ";\n"
    (VIEWER / "pairs.js").write_text(manifest, encoding="utf-8")
    (VIEWER / "verification.json").write_text(
        json.dumps({**audit, "viewer_manifest_sha256": sha((VIEWER / "pairs.js").read_bytes())},
                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
