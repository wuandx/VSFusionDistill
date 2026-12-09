"""Rebuild single-target pseudo labels without consulting previous class registrations."""
from collections import Counter, defaultdict
import math
import os
from pathlib import Path
import random
import sys

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
sys.path.insert(0,str(BASE))
import quality
from quality import DATA, REVIEW, digest, read, write


def candidates():
    freeze = read(BASE/"freeze.json")
    done = read(BASE/"evidence/initial/complete.json")
    predictions = BASE/"evidence/initial/predictions.json"
    assert digest(predictions) == done["predictions_sha256"]
    assert digest(BASE/"freeze.json") == done["freeze_sha256"]
    members = done["eval_members"]
    assert len(members) == len(set(members)) == 2005 and set(members) == set(freeze["train"]) - set(freeze["core"])
    rows = freeze["rows"]
    by_id = {rows[s]["image_id"]: s for s in members}
    assert len(by_id) == len(members)
    groups = defaultdict(list)
    for p in read(predictions):
        assert p["category_id"] in (1,2,3) and 0 <= p["score"] <= 1
        assert all(map(math.isfinite,p["bbox"]))
        groups[by_id[p["image_id"]]].append(p)
    ledger = {}
    for s in members:
        group = groups[s]
        top = max(group,key=lambda p:p["score"],default=None)
        r = {"over_threshold":sum(p["score"] >= .5 for p in group),
             "score":top["score"] if top else None, "state":"below_threshold"}
        ledger[s] = r
        if not top or top["score"] < .5:
            continue
        x,y,w,h = top["bbox"]
        W,H = rows[s]["sonar"]["size"]
        l,t,right,bottom = max(0,x),max(0,y),min(W,x+w),min(H,y+h)
        if l >= right or t >= bottom:
            r["state"] = "outside"
            continue
        r.update(state="candidate",bbox=[l,t,right-l,bottom-t],cat=top["category_id"])
    pool = sorted(s for s,r in ledger.items() if r["state"]=="candidate")
    sample = random.Random(20261204).sample(pool,15)
    key = {f"QA-{n:02d}":s for n,s in enumerate(sample,1)}
    write(OUT/"draw.json",dict(seed=20261204,key=key,pool=len(pool),predictions_sha256=digest(predictions),
                              protocol_sha256=digest(OUT/"protocol.md")))
    return freeze,ledger,key


def main(finalize):
    freeze,ledger,key = candidates()
    rows = freeze["rows"]
    if not finalize:
        quality.OUT = OUT
        quality.render(list(key),{k:dict(file_name=rows[s]["sonar"]["path"]) for k,s in key.items()},
                       {k:ledger[s] for k,s in key.items()})
        return
    decisions = read(OUT/"visual-decisions.json")
    assert set(key)==set(decisions)
    prior_visual = read(BASE/"visual-decisions.json")
    for s,r in prior_visual.items():
        if r["decision"] in ("uncertain","reject"):
            assert ledger[s]["state"] == "candidate"
            ledger[s]["state"] = "previous_visual_"+r["decision"]
    for k,s in key.items():
        d = decisions[k]
        assert d["decision"] in ("accept","uncertain","reject") and d["reason"]
        ledger[s]["random_review"] = k
        if d["decision"]!="accept":
            ledger[s]["state"]="visual_"+d["decision"]
    core_file=REVIEW/"core96/assistant-review-v1/train2091-core86.coco.json"
    assert digest(core_file) == freeze["core_sha256"]
    core=read(core_file)
    core_labels={a["image_id"]:a for a in core["annotations"]}
    core_ids=set(freeze["core"])
    images,annotations,pseudo_ids=[],[],set()
    for s in freeze["train"]:
        row=rows[s]
        i=row["image_id"]
        if s in core_ids:
            ann=core_labels[i]
            box,cat,origin=ann["bbox"],ann["category_id"],"core86_agent_review"
        elif ledger[s]["state"]=="candidate":
            r=ledger[s]
            box,cat,origin=r["bbox"],r["cat"],"core86_detector_pseudo"
            r["state"]="accepted"
            pseudo_ids.add(i)
        else:
            continue
        source=DATA/row["sonar"]["path"]
        assert digest(source)==row["sonar"]["sha256"]
        W,H=row["sonar"]["size"]
        images.append(dict(id=i,sample=s,recording=row["rec"],width=W,height=H,
                           file_name=Path(os.path.relpath(source,OUT)).as_posix()))
        annotations.append(dict(id=i,image_id=i,bbox=box,category_id=cat,iscrowd=0,
                                area=box[2]*box[3],label_source=origin))
    write(OUT/"quality-ledger.json",dict(rows=ledger,draw_sha256=digest(OUT/"draw.json"),
          decisions_sha256=digest(OUT/"visual-decisions.json"),previous_visual_sha256=digest(BASE/"visual-decisions.json")))
    for name,only in (("pseudo-only.coco.json",True),("train-core-and-pseudo.coco.json",False)):
        write(OUT/name,dict(images=[i for i in images if not only or i["id"] in pseudo_ids],
              annotations=[a for a in annotations if not only or a["image_id"] in pseudo_ids],
              categories=core["categories"],ledger_sha256=digest(OUT/"quality-ledger.json")))
    # Compare the two releases only after writing the new training labels.
    previous=read(BASE/"quality-ledger.json")["rows"]
    conflicts={s:ledger[s]["state"] for s,v in previous.items() if v["state"]=="class_conflict"}
    assert len(conflicts)==85
    before={s for s,r in previous.items() if r["state"]=="accepted"}
    after={s for s,r in ledger.items() if r["state"]=="accepted"}
    for s in after:
        assert ledger[s]["cat"]==previous[s]["cat"] and ledger[s]["bbox"]==previous[s]["bbox"]
    summary=dict(states=dict(Counter(r["state"] for r in ledger.values())),combined=len(images),
                 original_conflicts=conflicts,conflict_states=dict(Counter(conflicts.values())),
                 sampled_original_conflicts=sum(s in conflicts for s in key.values()),
                 added=sorted(after-before),removed=sorted(before-after),
                 pseudo_counts=dict(Counter(a["category_id"] for a in annotations if a["image_id"] in pseudo_ids)))
    write(OUT/"comparison.json",summary)
    print(summary["states"],summary["combined"],summary["conflict_states"],summary["sampled_original_conflicts"],
          "added",len(summary["added"]),"removed",len(summary["removed"]))


if __name__=="__main__":
    main(sys.argv[1:]==["finalize"])
