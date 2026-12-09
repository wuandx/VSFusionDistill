from members import EXP, OUT, digest, read, write
from score import measure

def main():
    lock = read(OUT / "lock.json")
    for n,h in lock["files"].items():
        assert digest(OUT/n) == h, n
    refs = {"old":"old-725.coco.json","v1":"continuous-echo-725-v1.coco.json"}
    cases = read(OUT / "changes.json")
    member_hash = digest(OUT / "members.json")
    previous = read(EXP / "continuous-echo-53/scores.json")["scores"]
    weights = {}
    scores = {}
    for ref, filename in refs.items():
        data = read(OUT / filename)
        anns = {a["image_id"]:a for a in data["annotations"]}
        rows = {i["sample"]:dict(image_id=i["id"],cat=anns[i["id"]]["category_id"],
                                 sonar=dict(size=[i["width"],i["height"]])) for i in data["images"]}
        rec = {i["sample"]:i["recording"] for i in data["images"]}
        assert len(rows) == len(anns) == len(data["annotations"]) == 725
        splits = dict(full=set(rows),other672={r["sample"] for r in cases if r["review"]=="new672"},
                      prior53={r["sample"] for r in cases if r["review"]=="prior53"},
                      adjudicable={r["sample"] for r in cases if not r["unresolved"]})
        for recording in sorted(set(rec.values())):
            splits["omit_"+recording] = {s for s in rows if rec[s]!=recording}
        scores[ref] = {split:{} for split in splits}
        for kind in ("existing","mixed"):
            for arm in ("a","c"):
                for seed in (0,1):
                    run = f"{kind}-{arm}-{seed}"
                    path = OUT / "predictions" / (run+".json")
                    check = read(OUT / "checks" / (run+".json"))
                    assert digest(path) == check["predictions"] and check["members"] == member_hash
                    weights[run] = check
                    pred = read(path)
                    assert all(p["image_id"] in anns for p in pred)
                    for split, samples in splits.items():
                        boxes = {s:anns[rows[s]["image_id"]]["bbox"] for s in sorted(samples)}
                        value = measure(dict(rows=rows),boxes,pred)
                        assert value is not None
                        scores[ref][split][run] = value
                        if split == "prior53":
                            for metric, v in value.items():
                                assert abs(previous[run][ref][metric]-v) < 1e-10
                    print(ref,run,flush=True)
    write(OUT / "scores.json",dict(lock=digest(OUT/"lock.json"),inputs=weights,
                                   sizes={k:len(v) for k,v in splits.items()},scores=scores))

if __name__ == "__main__":
    main()

