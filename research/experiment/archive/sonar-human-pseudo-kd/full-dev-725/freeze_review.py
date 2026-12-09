from copy import deepcopy
from members import EXP, OUT, digest, read, write

UNRESOLVED = "2023-09-21_155609_0339"

def main():
    old = read(OUT / "old-725.coco.json")
    new = deepcopy(old)
    anns = {a["image_id"]: a for a in new["annotations"]}
    images = {i["sample"]: i for i in new["images"]}
    prior = EXP / "continuous-echo-53"
    carried = read(prior / "continuous-echo-53-v1.coco.json")
    carried_anns = {a["image_id"]: a for a in carried["annotations"]}
    audit = read(prior / "changes.json")
    for im in carried["images"]:
        images[im["sample"]].update(im)
        anns[im["id"]].update(carried_anns[im["id"]])
    for row in audit:
        row["review"] = "prior53"
        row["unresolved"] = False
    decisions = read(OUT / "visual-decisions.json")
    cases = read(OUT / "proposals.json")
    assert len(cases) == 672 and len(decisions) == 56
    offsets = {}
    for page, (_, entries) in decisions.items():
        for entry in filter(None, entries.split(";")):
            n, *d = map(int, entry.split(","))
            assert (n-1)//12+1 == int(page) and len(d) == 4 and n not in offsets
            offsets[n] = d
    for case in cases:
        s, n = case["sample"], case["n"]
        im = images[s]
        ann = anns[im["id"]]
        x,y,w,h = ann["bbox"]
        assert ann["bbox"] == case["old"]
        original = [x,y,x+w,y+h]
        W,H = case["size"]
        delta = offsets.get(n,[0]*4)
        mark = [max(0,min(v+d,lim)) for v,d,lim in zip(case["proposal"],delta,[W,H,W,H])]
        l,t,r,b = mark
        assert l < r and t < b
        edges = [v if v == border or abs(v-u) > max(3, .05*span) else u
                 for v,u,border,span in zip(mark,original,[0,0,W,H],[r-l,b-t]*2)]
        reason = decisions[str((n-1)//12+1)][0]
        uncertain = s == UNRESOLVED
        if uncertain:
            edges = original
            reason = "重看完整原图，左缘只有淡纹，无法可靠确定回波右端和下边界。按协议保留旧框。"
        changed = [side for side, u, v in zip("左上右下", original,edges) if u != v]
        l,t,r,b = edges
        assert 0 <= l < r <= W and 0 <= t < b <= H
        box = [l,t,r-l,b-t]
        lineage = im["annotation_lineage"]
        if changed:
            ann.update(bbox=box,area=box[2]*box[3])
            im["annotation_lineage"] = "continuous_echo_725_assistant_review_v1"
        audit.append(dict(sample=s,image_id=im["id"],review="new672",unresolved=uncertain,
                          old_xywh=case["old"],proposal_xyxy=case["proposal"],delta_xyxy=delta,
                          visual_xyxy=None if uncertain else mark,final_xywh=box,changed_edges=changed,
                          confidence="边界不确定" if uncertain else "逐图复核，未单独分级",
                          reason=reason,old_lineage=lineage))
    audit.sort(key=lambda row:row["sample"])
    assert len({r["sample"] for r in audit}) == len(audit) == len(anns) == 725
    changed_ids = {r["image_id"] for r in audit if r["changed_edges"]}
    write(OUT / "continuous-echo-725-v1.coco.json", new)
    write(OUT / "changes.json",audit)
    write(OUT / "changed-only.coco.json",dict(images=[i for i in new["images"] if i["id"] in changed_ids],
          annotations=[a for a in anns.values() if a["image_id"] in changed_ids],categories=new["categories"]))
    names = ["protocol.md","members.json","proposals.json","visual-decisions.json","old-725.coco.json",
             "continuous-echo-725-v1.coco.json","changes.json","changed-only.coco.json","freeze_review.py"]
    write(OUT / "lock.json",dict(files={n:digest(OUT/n) for n in names},prior_lock_sha256=digest(prior/"lock.json")))
    print(len(changed_ids), "changed,", sum(r["unresolved"] for r in audit), "unresolved")

if __name__ == "__main__":
    main()

