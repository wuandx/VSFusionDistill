"""Filter frozen predictions, prepare an image review and export the audited release."""
from collections import Counter, defaultdict
from hashlib import sha256
import math
import os
from pathlib import Path
from statistics import median
import sys

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from prepare import DATA, REVIEW, ROOT, read, write


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def iou(a, b):
    x,y,w,h = a
    X,Y,W,H = b
    area = max(0, min(x+w,X+W)-max(x,X)) * max(0, min(y+h,Y+H)-max(y,Y))
    return area/(w*h+W*H-area)


def render(ids, images, candidates):
    # Full, unmarked sonar and an enlarged context crop with the prediction on the right.
    for start in range(0, len(ids), 5):
        page = Image.new("RGB", (1200, 800), "white")
        draw = ImageDraw.Draw(page)
        for j,s in enumerate(ids[start:start+5]):
            slot = j*240
            row = candidates[s]
            im = Image.open(DATA/images[s]["file_name"]).convert("RGB")
            x,y,w,h = row["bbox"]
            draw.text((slot+3,5),s,fill="black")
            draw.text((slot+3,23),f"class {row['cat']}   score {row['score']:.3f}",fill="black")
            full = im.copy()
            full.thumbnail((225,430))
            page.paste(full,(slot+(240-full.width)//2,44))
            dx,dy = max(12,w*.45), max(16,h*.45)
            crop = (max(0,math.floor(x-dx)),max(0,math.floor(y-dy)),
                    min(im.width,math.ceil(x+w+dx)),min(im.height,math.ceil(y+h+dy)))
            boxview = im.crop(crop)
            scale = min(225/boxview.width,280/boxview.height)
            boxview = boxview.resize((round(boxview.width*scale),round(boxview.height*scale)))
            pencil = ImageDraw.Draw(boxview)
            pencil.rectangle([(x-crop[0])*scale,(y-crop[1])*scale,
                              (x+w-crop[0])*scale,(y+h-crop[1])*scale],outline="#52ffa7",width=2)
            page.paste(boxview,(slot+(240-boxview.width)//2,495))
        page.save(OUT/f"review-{start//5+1}.png")


def main(finalize=False):
    freeze = read(OUT/"freeze.json")
    done = read(OUT/"evidence/initial/complete.json")
    preds = OUT/"evidence/initial/predictions.json"
    assert digest(preds) == done["predictions_sha256"] and digest(OUT/"freeze.json") == done["freeze_sha256"]
    assert digest(OUT/"evidence/initial/raw.pth") == done["weight_sha256"]
    split = ROOT/"runs/sonar-teacher-cmold-2655/ap50-followup/flyby/freeze.json"
    assert digest(split) == freeze["split_sha256"]
    train = read(split)["modalities"]["sonar"]["train"]
    images = {r["image"]["sample"]:r["image"] for r in train}
    old = {r["image"]["sample"]:r["annotation"] for r in train}
    members = done["eval_members"]
    assert len(members) == 2005 and set(members) == set(images)-set(freeze["core"])
    allowed_ids = {images[s]["id"] for s in members}
    groups = defaultdict(list)
    for p in read(preds):
        assert p["image_id"] in allowed_ids and p["category_id"] in (1,2,3)
        assert math.isfinite(p["score"]) and 0 <= p["score"] <= 1 and all(map(math.isfinite,p["bbox"]))
        groups[p["image_id"]].append(p)
    audit = {}
    for s in members:
        img = images[s]
        group = groups[img["id"]]
        first = max(group,key=lambda p:p["score"],default=None)
        row = dict(candidates=len(group), over_threshold=sum(p["score"]>=.5 for p in group),
                   score=first["score"] if first else None)
        audit[s] = row
        if not first or first["score"] < .5:
            row["state"] = "no_candidate_at_0.50"
            continue
        x,y,w,h = first["bbox"]
        x1,y1,x2,y2 = max(0,x),max(0,y),min(img["width"],x+w),min(img["height"],y+h)
        if x2 <= x1 or y2 <= y1:
            row["state"] = "outside"
            continue
        box = [x1,y1,x2-x1,y2-y1]
        row.update(bbox=box, cat=first["category_id"], registered_cat=old[s]["category_id"],
                   old_box_iou=iou(box,old[s]["bbox"]),
                   state="candidate" if first["category_id"] == old[s]["category_id"] else "class_conflict")
    checks = []
    for cat in (1,2,3):
        pool = [s for s,r in audit.items() if r["state"]=="candidate" and r["cat"]==cat]
        checks.extend(sorted(pool,key=lambda s:sha256(("core86-qa-v1/"+s).encode()).digest())[:5])
    write(OUT/"candidate-review.json",dict(source=done["predictions_sha256"],rows=audit,review=checks))
    if not finalize:
        render(checks,images,audit)
        print(Counter(r["state"] for r in audit.values()),"visual sample",checks)
        return
    decisions = read(OUT/"visual-decisions.json")
    assert set(decisions)==set(checks)
    for s,row in decisions.items():
        assert row["decision"] in ("accept","reject","uncertain") and row["reason"].strip()
        audit[s]["visual_review"] = row
        if row["decision"]!="accept":
            audit[s]["state"] = "visual_"+row["decision"]
    for r in audit.values():
        if r["state"]=="candidate":
            r["state"]="accepted"
    core_path = REVIEW/"core96/assistant-review-v1/train2091-core86.coco.json"
    assert digest(core_path)==freeze["core_sha256"]
    core = read(core_path)
    core_ann = {a["image_id"]:a for a in core["annotations"]}
    core_labels = {i["sample"]:core_ann[i["id"]] for i in core["images"]}
    selected, annotations, types = [], [], Counter()
    for s in freeze["train"]:
        image = images[s]
        if s in core_labels:
            a=core_labels[s]
            box, cat, origin = a["bbox"],a["category_id"],"core86_agent_review"
        elif audit[s]["state"] == "accepted":
            r=audit[s]
            box, cat, origin = r["bbox"],r["cat"],"core86_detector_pseudo"
        else:
            continue
        types[origin] += 1
        path = Path(os.path.relpath(DATA/image["file_name"],OUT)).as_posix()
        selected.append(dict(id=image["id"],sample=s,recording=image["recording"],width=image["width"],
                             height=image["height"],file_name=path))
        annotations.append(dict(id=image["id"],image_id=image["id"],category_id=cat,bbox=box,
                                area=box[2]*box[3],iscrowd=0,label_source=origin))
    ious = [r["old_box_iou"] for r in audit.values() if r["state"]=="accepted"]
    write(OUT/"quality-ledger.json", dict(model_sha256=done["weight_sha256"],predictions_sha256=digest(preds),
          decisions_sha256=digest(OUT/"visual-decisions.json"),rows=audit))
    write(OUT/"train-core-and-pseudo.coco.json",dict(images=selected,annotations=annotations,
          categories=core["categories"],ledger_sha256=digest(OUT/"quality-ledger.json")))
    pseudo_annotations = [a for a in annotations if a["label_source"]=="core86_detector_pseudo"]
    pseudo_ids = {a["image_id"] for a in pseudo_annotations}
    write(OUT/"pseudo-only.coco.json",dict(images=[i for i in selected if i["id"] in pseudo_ids],
          annotations=pseudo_annotations, categories=core["categories"],ledger_sha256=digest(OUT/"quality-ledger.json")))
    summary = dict(inferred=len(audit),states=dict(Counter(r["state"] for r in audit.values())),
                   retained_by_source=dict(types),combined=len(selected),
                   accepted_per_class=dict(Counter(r["cat"] for r in audit.values() if r["state"]=="accepted")),
                   visual=dict(Counter(r["decision"] for r in decisions.values())),
                   multi_at_threshold=sum(r["over_threshold"]>1 for r in audit.values()),
                   median_iou_existing=median(ious) if ious else None,below_50=sum(v<.5 for v in ious),
                   below_75=sum(v<.75 for v in ious))
    write(OUT/"summary.json",summary)
    print(summary)


if __name__ == "__main__":
    main(sys.argv[1:] == ["finalize"])
