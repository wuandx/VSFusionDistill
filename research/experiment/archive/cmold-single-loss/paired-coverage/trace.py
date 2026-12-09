"""Pair every eligible validation image's finalized detections at fixed checkpoints."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ARCHIVE_ROOT = HERE.parents[1]
ROOT = ARCHIVE_ROOT.parents[1]
SOURCE = ARCHIVE_ROOT / "cmold-reproduction-gap/training/full-evidence.zip"
REGISTRY = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/recordings.json"
THRESHOLDS = tuple(range(50, 100, 5))


def overlap(box, ref):
    x, y, w, h = box
    a, b, c, d = ref
    intersection = max(0, min(x+w, a+c)-max(x,a)) * max(0, min(y+h, b+d)-max(y,b))
    return intersection / (w*h + c*d - intersection)


def describe(predictions, gt):
    out = defaultdict(list)
    for p in predictions:
        ref = gt[p["image_id"]]
        out[p["image_id"]].append((overlap(p["bbox"],ref["bbox"]), p["category_id"] == ref["category_id"], p))
    result = {}
    for iid in gt:
        vals = out[iid]
        same = [(v, p) for v, correct, p in vals if correct]
        best_iou, best = max(same, key=lambda row: row[0]) if same else (0., None)
        result[iid] = dict(same=best_iou, any=max((v for v,_,_ in vals),default=0.), best=best,
                           has_same=bool(same), n=len(vals),
                           accurate={str(t):sum(v>=t/100 for v,_ in same) for t in THRESHOLDS})
    return result


def compare(images, models, threshold):
    t = threshold / 100
    counts = Counter()
    by_rec = defaultdict(Counter)
    by_cat = defaultdict(Counter)
    reasons = {k:Counter() for k in ("lost","gained")}
    members = defaultdict(list)
    margins = defaultdict(list)
    candidate_totals = dict(a=0, c=0)
    for iid, meta in images.items():
        a,c = (models[k][iid] for k in ("a","c"))
        aa, cc = a["same"] >= t, c["same"] >= t
        role = "both" if aa and cc else "lost" if aa else "gained" if cc else "neither"
        members[role].append(meta["sample"])
        counts[role] += 1
        by_rec[meta["recording"]][role] += 1
        by_cat[meta["scene"].split("|")[0]][role] += 1
        for arm, m in (("a",a),("c",c)):
            candidate_totals[arm] += m["accurate"][str(threshold)]
        if aa != cc:
            failed, passed = (c, a) if aa else (a, c)
            reason = ("other_class_overlaps" if failed["any"] >= t else "no_correct_class"
                      if not failed["has_same"] else "correct_class_below_iou")
            reasons[role][reason] += 1
            margins[role].append([passed["same"]-t, t-failed["same"], passed["same"]-failed["same"]])
    contribution = {r:v["gained"]-v["lost"] for r,v in by_rec.items()}
    net=counts["gained"]-counts["lost"]
    assert sum(counts.values())==len(images) and sum(contribution.values())==net
    return dict(counts=counts, net=net, by_recording=by_rec, by_class=by_cat, symptoms=reasons,
                same_class_candidates=candidate_totals, members=members,
                joint_median_margins={k:[median(col) for col in zip(*v)] for k,v in margins.items()},
                subtract_one_recording={r:net-x for r,x in contribution.items()})


def main():
    sums, details = {}, {}
    with ZipFile(SOURCE) as z:
        get = lambda key: json.loads(z.read(key))
        dataset = get("sonar-data/sonar-val-coco.json")
        registry=json.loads(REGISTRY.read_bytes())
        images={r["id"]:r for r in dataset["images"]}
        gt={a["image_id"]:a for a in dataset["annotations"]}
        assert len(images)==len(gt)==len(dataset["annotations"])==725
        assert all(not registry[m["recording"]]["original_research_held_out"] for m in images.values())
        for epoch in (50,100,150,200):
            models={arm:describe(get(f"full-native-{arm}-0/monitor_val_actual_raw_epoch{epoch:03d}/predictions.json"),gt)
                    for arm in ("a","c")}
            sums[epoch]={str(t):compare(images,models,t) for t in THRESHOLDS}
            details[epoch]={images[i]["sample"]:{arm:{k:m[i][k] for k in ("same","any","best","n")}
                                                   for arm,m in models.items()} for i in gt}
    timeline={}
    for threshold in (50,75,90):
        by_id={m["sample"]:[] for m in images.values()}
        for e in sums:
            for key, ids in sums[e][str(threshold)]["members"].items():
                for sid in ids:by_id[sid].append(key)
        summary=Counter(tuple(roles) for roles in by_id.values())
        timeline[threshold]={"patterns":{"|".join(k):n for k,n in summary.items()},
              "lost_all_four":summary[("lost",)*4],"gained_all_four":summary[("gained",)*4],
              "both_lost_and_gained":sum(n for r,n in summary.items() if "lost" in r and "gained" in r)}
    source_sha=sha256(SOURCE.read_bytes()).hexdigest()
    reference=json.loads((SOURCE.parent/"full-results.json").read_bytes())
    assert source_sha==reference["archive_sha256"]
    complete={"source_zip_sha256":source_sha,"registry_sha256":sha256(REGISTRY.read_bytes()).hexdigest(),
              "thresholds":sums,"cross_epoch":timeline,"per_image":details}
    (HERE/"paired-results.json").write_text(json.dumps(complete,separators=(",",":"),allow_nan=False)+"\n")
    for e,table in sums.items():
        print(e, table["75"]["counts"], table["75"]["symptoms"], table["75"]["joint_median_margins"])
    print("temporal",[(t,v["lost_all_four"],v["gained_all_four"],v["both_lost_and_gained"]) for t,v in timeline.items()])


if __name__=="__main__":
    main()
