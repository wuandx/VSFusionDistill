"""Extract the previous frozen 96 training frames as an editable LabelMe starter set."""
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from PIL import Image


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
EXP = ROOT / "experiment/archive/sonar-human-pseudo-kd"
DATA = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"


def read(path):
    return json.loads(path.read_bytes())


def write_new(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    freeze = read(EXP / "freeze.json")
    dataset = read(DATA / "sonar_train_coco.json")
    recordings = read(DATA / "recordings.json")
    members = set(freeze["core"])
    assert len(members) == 96 and members <= set(freeze["train"])
    images = [i.copy() for i in dataset["images"] if i["sample"] in members]
    ids = {i["id"] for i in images}
    annotations = [a for a in dataset["annotations"] if a["image_id"] in ids]
    by_id = {a["image_id"]: a for a in annotations}
    categories = {c["id"]: c["name"] for c in dataset["categories"]}
    assert len(images) == len(ids) == len(by_id) == len(annotations) == 96
    assert Counter(a["category_id"] for a in annotations) == {1:32, 2:32, 3:32}
    folder = OUT / "labelme"
    folder.mkdir(exist_ok=False)
    checklist = []
    for i in images:
        s, rec = i["sample"], i["recording"]
        r = freeze["rows"][s]
        assert r["role"] == recordings[rec]["role"] == "train"
        assert not recordings[rec]["original_research_held_out"]
        ann = by_id[i["id"]]
        assert (ann["bbox"], ann["category_id"]) == (r["sonar"]["box"], r["cat"])
        src = DATA / i["file_name"]
        dest = folder / src.name
        raw = src.read_bytes()
        fingerprint = sha256(raw).hexdigest()
        assert fingerprint == r["sonar"]["sha256"] and dest.stem == s
        with dest.open("xb") as stream:
            stream.write(raw)
        with Image.open(dest) as image:
            assert image.size == (i["width"], i["height"])
            image.verify()
        name = categories[ann["category_id"]]
        x,y,w,h = ann["bbox"]
        assert 0 <= x < x+w <= i["width"] and 0 <= y < y+h <= i["height"]
        shape = dict(label=name, points=[[x,y],[x+w,y+h]], group_id=None, description="",
                     shape_type="rectangle", flags={})
        write_new(dest.with_suffix(".json"), dict(version="5.5.0", flags={}, shapes=[shape],
                  imagePath=dest.name, imageData=None, imageWidth=i["width"], imageHeight=i["height"]))
        checklist.append([s,rec,name,i["annotation_lineage"],"待人工复核","","",fingerprint])
        i["file_name"] = dest.relative_to(OUT).as_posix()
    write_new(OUT / "initial.coco.json", dict(images=images, annotations=annotations,
                                               categories=dataset["categories"]))
    with (OUT / "review.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["样本","录音","初始类别","旧框来源","复核状态","标注者","备注","原图SHA256"])
        writer.writerows(checklist)


if __name__ == "__main__":
    main()
