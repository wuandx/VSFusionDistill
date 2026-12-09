"""Apply the model-free visual review to the frozen Core96 initial boxes."""
import csv
import json
import shutil
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

OUT = Path(__file__).resolve().parent
CORE = OUT.parent
ROOT = CORE.parents[3]


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    old = read(CORE / "initial.coco.json")
    new = deepcopy(old)
    decisions = read(OUT / "visual-decisions.json")
    frozen = read(ROOT / "experiment/archive/sonar-human-pseudo-kd/freeze.json")
    assert len(decisions) == len(new["images"]) == 96
    anns = {a["image_id"]:a for a in new["annotations"]}
    cats = {c["id"]:c["name"] for c in new["categories"]}
    cases = []
    folder = OUT / "labelme"
    folder.mkdir(exist_ok=False)
    for n, (im, decision) in enumerate(zip(new["images"], decisions),1):
        s = im["sample"]
        source = frozen["rows"][s]
        ann = anns[im["id"]]
        original = ann["bbox"][:]
        x,y,w,h = original
        old_edges = [x,y,x+w,y+h]
        dims = (im["width"],im["height"])
        assert s in frozen["core"] and source["role"] == "train"
        assert decision["n"] == n and source["sonar"]["box"] == original
        assert cats[ann["category_id"]] == source["scene"].split("|")[0]
        delta = decision["delta"]
        edges = old_edges[:]
        if delta is None:
            status = "边界不确定"
        else:
            mark = [e+d for e,d in zip(old_edges,delta)]
            l,t,r,b = mark
            assert 0 <= l < r <= dims[0] and 0 <= t < b <= dims[1], s
            for j, (m,o,span,limit) in enumerate(zip(mark,old_edges,[r-l,b-t]*2,[0,0,*dims])):
                if m==limit or abs(m-o) > max(3,.05*span):
                    edges[j] = m
            status = "修改" if edges != old_edges else "保留"
        l,t,r,b = edges
        box = [l,t,r-l,b-t]
        assert 0 <= l < r <= dims[0] and 0 <= t < b <= dims[1]
        ann.update(bbox=box,area=box[2]*box[3])
        im["assistant_review_status"] = status
        if status == "修改":
            im["annotation_lineage"] = "assistant_core96_continuous_echo_v1"
        src = CORE / im["file_name"]
        assert sha256(src.read_bytes()).hexdigest() == source["sonar"]["sha256"]
        dest = OUT / im["file_name"]
        shutil.copyfile(src,dest)
        label = dict(version="5.5.0",flags={},shapes=[dict(label=cats[ann["category_id"]],
                points=[[l,t],[r,b]],group_id=None,description="",shape_type="rectangle",flags={})],
                imagePath=dest.name,imageData=None,imageWidth=dims[0],imageHeight=dims[1])
        save(dest.with_suffix(".json"),label)
        cases.append([s,im["id"],im["recording"],cats[ann["category_id"]],status,
                      json.dumps(original),json.dumps(box),decision["note"]])
    fields = ["样本","图像ID","录音","类别","助手复核结果","原框xywh","复核框xywh","逐图依据"]
    with (OUT/"review.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(cases)
    save(OUT/"core96.coco.json",new)
    save(OUT/"lock.json",{n:sha256((OUT/n).read_bytes()).hexdigest()
         for n in ["../initial.coco.json","visual-decisions.json","core96.coco.json","review.csv"]})
    print(dict(Counter(row[4] for row in cases)))


if __name__ == "__main__":
    main()
