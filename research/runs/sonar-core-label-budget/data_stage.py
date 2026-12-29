"""Freeze allowed Core210/Core420 labels, Train2091 pair IDs and Val725 image inputs."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUTS = HERE / "inputs"
ARCHIVE = ROOT / "experiment/archive/sonar-human-pseudo-kd"
REVIEW = ROOT / "DataSet/reviews/sonar-human-pseudo-kd"
DATA = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
VAL_GT = ROOT / "experiment/archive/cmold-single-loss/factorial/val725-coco.json"
LABEL_SHA = {210: "ff992173ce12d761fc08e872a13d9ac036be939690dcfa97bd571308af93a1b9",
             420: "22e2d196dd5e7008cce2903cbdf831220720b1262d9df1214514c4ff8341a5e7"}
VAL_SHA = "9c9e0dad6d1dc3ed1a776cee98e46560d98f223d5ba1f5f4a33f1ab7e694b1b7"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def core_source(n):
    return REVIEW / f"core{n}/train2091-core{n}.coco.json"


def membership(n):
    path = ARCHIVE / f"core{n}/pseudo-audit/evidence/membership.json"
    d = read(path)
    assert set(d) <= {"samples", "image_ids", "split_sha256", "core210_sha256", "core420_sha256", "input_sha256"}
    assert len(d["samples"]) == len(d["image_ids"]) == 2091-n
    assert d[f"core{n}_sha256"] == LABEL_SHA[n]
    return dict(zip(d["samples"], d["image_ids"], strict=True))


def pixel_row(args):
    side, sample, image_id = args
    sonar = DATA / "images" / "sonar" / side / (sample + ".png")
    camera = DATA / "images" / "camera" / side / (sample + ".jpg")
    if not camera.is_file():
        camera = camera.with_suffix(".png")
    with Image.open(sonar) as im:
        width, height = im.size
    with Image.open(camera) as im:
        rgb_width, rgb_height = im.size
    return dict(sample_id=sample, image_id=image_id, recording=sample.rsplit("_", 1)[0],
                fp_sonar=sonar.relative_to(ROOT).as_posix(), fp_camera=camera.relative_to(ROOT).as_posix(),
                width=width, height=height, camera_width=rgb_width, camera_height=rgb_height,
                sonar_sha256=sha(sonar), camera_sha256=sha(camera))


def prepare():
    cores = {}
    for n in (210, 420):
        src = core_source(n)
        assert sha(src) == LABEL_SHA[n]
        d = read(src)
        labels = {a["image_id"]: a for a in d["annotations"]}
        cores[n] = {i["sample"]: dict(sample_id=i["sample"], image_id=i["id"],
                                      bbox=labels[i["id"]]["bbox"], category_id=labels[i["id"]]["category_id"])
                    for i in d["images"]}
        assert len(d["images"]) == len(cores[n]) == len(labels) == n
        assert all(row["category_id"] in (1, 2, 3) for row in cores[n].values())
    assert all(cores[420][s] == row for s, row in cores[210].items())
    train = membership(210)
    assert not set(train).intersection(cores[210])
    train.update({s: r["image_id"] for s, r in cores[210].items()})
    assert {s: i for s, i in train.items() if s not in cores[420]} == membership(420)
    assert len(train) == len(set(train.values())) == 2091
    assert sha(VAL_GT) == VAL_SHA
    val = {i["sample"]: i["id"] for i in read(VAL_GT)["images"]}
    assert len(val) == len(set(val.values())) == 725
    expected_recordings = {}
    for side, members in (("train", train), ("val", val)):
        top_level_members = set((DATA / (side + ".txt")).read_text(encoding="utf-8").splitlines())
        assert members.keys() <= top_level_members
        expected_recordings[side] = sorted({s.rsplit("_", 1)[0] for s in members})
    assert len(expected_recordings["train"]) == 25 and len(expected_recordings["val"]) == 9
    assert set(expected_recordings["train"]).isdisjoint(expected_recordings["val"])
    out = {}
    for side, members in (("train", train), ("val", val)):
        items = [(side, s, i) for s, i in sorted(members.items(), key=lambda pair: pair[1])]
        with ThreadPoolExecutor(max_workers=12) as pool:
            rows = list(pool.map(pixel_row, items))
        name = "train2091" if side == "train" else "val725"
        out[name] = rows
    for modality in ("sonar", "camera"):
        train_hashes = {r[f"{modality}_sha256"] for r in out["train2091"]}
        assert train_hashes.isdisjoint(r[f"{modality}_sha256"] for r in out["val725"])
    for n in (210, 420):
        out[f"core{n}"] = list(cores[n].values())
    for name, rows in out.items():
        save(INPUTS / (name + ".json"), rows)
    save(INPUTS / "freeze.json", dict(recordings=expected_recordings,
         files={name: sha(INPUTS / (name + ".json")) for name in out}, core_source_sha256=LABEL_SHA,
         val_gt_sha256=VAL_SHA, membership_source="Core210/Core420 pseudo-audit membership only",
         test_content_read=False, hidden_sonar_labels_read=False))


if __name__ == "__main__":
    prepare()
