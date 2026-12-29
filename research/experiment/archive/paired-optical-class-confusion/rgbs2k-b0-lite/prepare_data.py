"""Build paired COCO development data using only RGBS2K official Train members."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import tarfile
import tempfile
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
SOURCE = PROJECT / "DataSet/sources/rgbs2k"
HISTORY = PROJECT / "runs/sonar-teacher-cmold-2655/ap50-followup/rgbs2k-brass/freeze.json"
MODALITIES = {"camera": ("RGB", "Imgs"), "sonar": ("SNR", "Viss")}


def save(path, content):
    prepared = path.with_suffix(".pending")
    prepared.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    prepared.replace(path)


def prefix_and_number(sample):
    prefix, suffix = sample.rsplit("_", 1)
    return prefix, int(suffix)


def block(sample):
    prefix, number = prefix_and_number(sample)
    return f"{prefix}/{(number - 1) // 20:03d}"


def has_neighbor(ids_by_prefix, sample):
    prefix, number = prefix_and_number(sample)
    return any(number + shift in ids_by_prefix[prefix] for shift in range(-2, 3))


def by_prefix(samples):
    numbers = defaultdict(set)
    for sample in samples:
        prefix, number = prefix_and_number(sample)
        numbers[prefix].add(number)
    return numbers


def components(buffer):
    with Image.open(BytesIO(buffer)) as image:
        rect = image.getbbox()
        if not rect:
            return image.size, []
        origin_x, origin_y = rect[:2]
        cropped = image.crop(rect)
        pixels = np.asarray(cropped)
        boxes = []
        for _, category in sorted(cropped.getcolors(256), key=lambda item: item[1]):
            if category == 0:
                continue
            assert 1 <= category <= 10
            mask = np.ascontiguousarray(pixels == category, dtype=np.uint8)
            count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for x, y, width, height, area in stats[1:].tolist():
                boxes.append(dict(category_id=category, bbox=[x + origin_x, y + origin_y, width, height],
                                  mask_area=area, components_of_class=count - 1))
        return image.size, boxes


def inspect_sample(archive, sample, image_root):
    row = {}
    for modality, (folder, image_subdir) in MODALITIES.items():
        base = f"RGBS2K/{folder}/"
        mask = archive.read(base + f"Msks/{sample}_{folder}.tiff")
        size, boxes = components(mask)
        source_name = base + f"{image_subdir}/{sample}_{folder}.png"
        source_bytes = archive.read(source_name)
        with Image.open(BytesIO(source_bytes)) as image:
            assert image.size == size
            pixels_digest = sha256(image.convert("RGB").tobytes()).hexdigest()
        relative = f"{modality}/{sample}.png"
        destination = image_root / relative
        source_digest = sha256(source_bytes).hexdigest()
        if not destination.exists() or sha256(destination.read_bytes()).hexdigest() != source_digest:
            staged = destination.with_suffix(".tmp")
            staged.write_bytes(source_bytes)
            staged.replace(destination)
        row[modality] = dict(file_name=relative, width=size[0], height=size[1], boxes=boxes,
                             png_sha256=source_digest, pixels_sha256=pixels_digest,
                             mask_sha256=sha256(mask).hexdigest())
    return sample, row


def class_sets(row):
    return [set(box["category_id"] for box in row[mode]["boxes"]) for mode in MODALITIES]


def indicators(row):
    cam, son = class_sets(row)
    shared = cam & son
    return [1, int(len(shared) >= 2), *[int(c in shared) for c in range(1, 11)]]


def select_validation(rows, old_samples, old_hashes):
    groups = defaultdict(list)
    for sample in rows:
        groups[block(sample)].append(sample)
    old_blocks = {block(s) for s in old_samples}
    old_neighbors = by_prefix(old_samples)
    eligible = {
        group: [s for s in members if not has_neighbor(old_neighbors, s) and
                all(rows[s][m]["pixels_sha256"] not in old_hashes[m] for m in MODALITIES)]
        for group, members in groups.items() if group not in old_blocks
    }
    all_new = [s for s in rows if s not in old_samples]
    target = np.mean([indicators(rows[s]) for s in all_new], axis=0) * 100.0
    blocks = sorted(g for g in eligible if eligible[g])
    features = np.array([np.sum([indicators(rows[s]) for s in eligible[g]], axis=0) for g in blocks])
    # Select six ~20-ID blocks, approximating 100 frames and the available class mix.
    # Missing classes cost first. Remaining loss is standardized count deviation.
    choices = np.array(list(combinations(range(len(blocks)), 6)))
    if choices.size == 0:
        raise ValueError("Fewer than six uncontaminated candidate blocks")
    values = features[choices].sum(axis=1)
    costs = ((values - target) ** 2 / np.maximum(target, 1.0)).sum(axis=1)
    costs += 2.0 * (values[:, 0] - 100) ** 2 / 100
    costs += 1e6 * (values[:, 2:] == 0).sum(axis=1)
    selected = [blocks[i] for i in choices[np.argmin(costs)]]
    return selected, sorted(s for g in selected for s in eligible[g])


def build_roles(rows, history):
    old = set(history["candidates"])
    old_val = set(history["membership"]["val"])
    old_hashes = {mode: {r[mode]["pixels_sha256"] for r in history["candidates"].values()} for mode in MODALITIES}
    old_development_hashes = {mode: {history["candidates"][s][mode]["pixels_sha256"] for s in old_val}
                              for mode in MODALITIES}
    selected, proposed = select_validation(rows, old, old_hashes)
    val_hashes = {m: set() for m in MODALITIES}
    val, dropped = [], {}
    for s in proposed:
        if any(rows[s][m]["pixels_sha256"] in val_hashes[m] for m in MODALITIES):
            dropped[s] = "same_pixels_inside_validation"
            continue
        val.append(s)
        for m in MODALITIES:
            val_hashes[m].add(rows[s][m]["pixels_sha256"])
    val_set = set(val)
    near_val = by_prefix(val)
    train = []
    for s in sorted(rows.keys() - val_set - dropped.keys()):
        if block(s) in selected:
            dropped[s] = "validation_block_neighbor_of_history_or_duplicate"
        elif has_neighbor(near_val, s):
            dropped[s] = "validation_boundary_buffer"
        elif any(rows[s][m]["pixels_sha256"] in val_hashes[m] for m in MODALITIES):
            dropped[s] = "same_pixels_across_split"
        elif any(rows[s][m]["pixels_sha256"] in old_development_hashes[m] for m in MODALITIES):
            dropped[s] = "same_pixels_as_retired_development"
        else:
            train.append(s)
    assert old_val.isdisjoint(rows) and old.isdisjoint(val)
    assert not ({block(s) for s in train} & set(selected))
    assert not any(has_neighbor(near_val, s) for s in train)
    assert all(val_hashes[m].isdisjoint(old_hashes[m]) for m in MODALITIES)
    return dict(train=train, val=val), selected, dropped


def emit_coco(members, rows, modality, ids, categories):
    images, annotations = [], []
    for sample in members:
        item = rows[sample][modality]
        camera_classes, sonar_classes = class_sets(rows[sample])
        images.append(dict(id=ids[sample], sample=sample, file_name=item["file_name"],
                           width=item["width"], height=item["height"], block=block(sample),
                           shared_multiclass=len(camera_classes & sonar_classes) >= 2))
        for box in item["boxes"]:
            w, h = box["bbox"][2:]
            annotations.append(dict(id=len(annotations)+1, image_id=ids[sample], area=w*h,
                                    iscrowd=0, **box))
    return dict(info={"description": "RGBS2K development; boxes from semantic mask components"},
                images=images, annotations=annotations, categories=categories)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--history", type=Path, default=HISTORY)
    p.add_argument("--out", type=Path, default=HERE / "data")
    p.add_argument("--bundle", type=Path, help="Write an uncompressed TAR for transfer. PNGs are already compressed.")
    p.add_argument("--image-root", type=Path,
                   default=Path(tempfile.gettempdir()) / "rgbs2k-b0-lite-official-train")
    args = p.parse_args()
    train_list = (args.source / "train.txt").read_bytes()
    assert md5(train_list).hexdigest() == "ec57bf63c0b0d18361949767bf832dd4"
    samples = sorted(train_list.decode("utf-8-sig").splitlines())
    assert len(samples) == len(set(samples)) == 1576
    history_bytes = args.history.read_bytes()
    history = json.loads(history_bytes)
    assert history["sonar_input"] == "brass" and not history["official_test_read"]
    assert set(samples) == history["candidates"].keys() | history["exclusions"].keys()
    retired = set(history["membership"]["val"])
    assert len(retired) == 210
    active = sorted(set(samples) - retired)
    cv2.setNumThreads(1)
    for modality in MODALITIES:
        (args.image_root / modality).mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    with ZipFile(args.source / "RGBS2K.zip") as archive, ThreadPoolExecutor(max_workers=6) as pool:
        mapping = json.loads(archive.read("RGBS2K/scripts/map.json"))
        categories = sorted([dict(id=int(i), name=n) for n,i in mapping.items() if i], key=lambda x:x["id"])
        rows = dict(pool.map(lambda s: inspect_sample(archive, s, args.image_root), active))
    for s in history["membership"]["train"]:
        for m in MODALITIES:
            assert rows[s][m]["pixels_sha256"] == history["candidates"][s][m]["pixels_sha256"], (s,m)
    roles, groups, excluded = build_roles(rows, history)
    ids = {s: index for index, s in enumerate(samples, 1)}
    evidence = {}
    stats = defaultdict(dict)
    for role, members in roles.items():
        for mode in MODALITIES:
            coco = emit_coco(members, rows, mode, ids, categories)
            path = args.out / f"{mode}-{role}.json"
            save(path, coco)
            evidence[path.name] = sha256(path.read_bytes()).hexdigest()
            stats[role][mode] = dict(images=len(coco["images"]), boxes=len(coco["annotations"]),
                                     by_class=dict(Counter(b["category_id"] for b in coco["annotations"])),
                                     boxes_in_fragmented_classes=sum(b["components_of_class"]>1 for b in coco["annotations"]))
        stats[role]["shared_multiclass"] = sum(indicators(rows[s])[1] for s in members)
        stats[role]["both_strict_single"] = sum(
            all(len(rows[s][m]["boxes"]) == 1 for m in MODALITIES) and len(set.intersection(*class_sets(rows[s])))==1
            for s in members)
    inventory = {s: {mode: {key: rows[s][mode][key] for key in ("png_sha256", "pixels_sha256", "mask_sha256")}
                     for mode in MODALITIES} for s in sorted(rows)}
    save(args.out / "input-hashes.json", inventory)
    freeze = dict(source_doi="10.5281/zenodo.19114162", source_train_sha256=sha256(train_list).hexdigest(),
                  history_sha256=sha256(history_bytes).hexdigest(),
                  prepared_by_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  input_hashes_sha256=sha256((args.out / "input-hashes.json").read_bytes()).hexdigest(),
                  image_root=str(args.image_root.resolve()), counts={k:len(v) for k,v in roles.items()},
                  membership=roles, per_role=stats, selected_blocks=groups, excluded=excluded,
                  retired_prior_val=sorted(retired), annotation_sha256=evidence, official_test_accessed=False,
                  selection="train.txt only; 6 entire 20-number blocks containing no prior members, two-number buffer",
                  recording_mapping_available=False, cross_modal_instance_ids_available=False,
                  geometry="Every 8-connected component of each nonzero semantic class supplies one enclosing box. Multiple components can be fragments and one component can merge instances. No true instance identity is asserted.")
    save(args.out / "freeze.json", freeze)
    print(json.dumps({k:freeze[k] for k in ("counts", "selected_blocks", "per_role", "image_root")}), flush=True)
    if args.bundle:
        stage = args.bundle.with_suffix(".pending")
        with tarfile.open(stage, "w") as archive:
            for key in sorted(set(roles["train"]) | set(roles["val"])):
                for modality in MODALITIES:
                    member = rows[key][modality]["file_name"]
                    archive.add(args.image_root / member, arcname="images/" + member)
            for filename in [*evidence, "freeze.json", "input-hashes.json"]:
                archive.add(args.out / filename, arcname="data/" + filename)
        stage.replace(args.bundle)
        print(str(args.bundle.resolve()), args.bundle.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
