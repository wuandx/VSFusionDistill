"""Compare saved low-budget pseudo labels with the later 210 core reviews, off-line."""
import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from evaluate import as_json, digest, iou, read, require


def index(rows):
    lookup = {r["sample_id"]: r for r in rows}
    require(len(lookup) == len(rows), "duplicate IDs")
    return lookup


def describe(rows):
    accepted = [row for row in rows if row["score"] is not None]
    good_class = [row for row in accepted if row["predicted"] == row["reference"]]
    return dict(n=len(rows), accepted=len(accepted), wrong_class=len(accepted)-len(good_class),
                wrong_class_at_90=sum(row["score"] >= .90 and row["predicted"] != row["reference"] for row in accepted),
                correct_class_iou50=sum(row["iou"] >= .50 for row in good_class),
                correct_class_iou75=sum(row["iou"] >= .75 for row in good_class),
                iou50_any_class=sum(row["iou"] >= .50 for row in accepted),
                median_iou=median(row["iou"] for row in accepted) if accepted else None,
                median_height_ratio=median(row["height_ratio"] for row in accepted) if accepted else None)


def main():
    inputs = BASE / "inputs"
    freeze = read(inputs / "freeze.json")
    for n in (210, 420):
        require(digest(inputs / f"core{n}.json") == freeze["files"][f"core{n}"], "changed core input")
    small, large = [index(read(inputs / f"core{n}.json")) for n in (210, 420)]
    require(all(large[s] == row for s, row in small.items()), "cores are not nested")
    extra = sorted(large.keys()-small.keys())
    require(len(extra) == 210, "wrong number of held-out reviews")
    results = {}
    for seed in range(3):
        stage = BASE / f"shared/seed-{seed}/budget-210/stage1"
        receipt = read(stage / "complete.json")
        require(receipt["pseudo_sha256"] == digest(stage / "pseudo.json"), "pseudo-label SHA mismatch")
        pseudo = index(read(stage / "pseudo.json"))
        require(small.keys().isdisjoint(pseudo), "core used as unsupervised samples")
        rows = []
        for sid in extra:
            ref, pred = large[sid], pseudo.get(sid)
            if pred:
                require(pred["image_id"] == ref["image_id"] and pred["score"] >= .50, "mismatched training label")
            rows.append(dict(sample=sid, reference=ref["category_id"], predicted=pred["category_id"] if pred else None,
                             score=pred["score"] if pred else None,
                             iou=iou(pred["bbox"], ref["bbox"]) if pred else None,
                             height_ratio=pred["bbox"][3]/ref["bbox"][3] if pred else None))
        results[seed] = dict(pseudo_sha256=receipt["pseudo_sha256"], overall=describe(rows),
                             by_class={c: describe([row for row in rows if row["reference"] == c]) for c in (1, 2, 3)},
                             rows=rows)
    as_json(HERE/"pseudo-review.json", dict(selection="Core420 minus Core210; 210 reviewed examples, 70 per class",
            reference="existing agent-reviewed boxes and registered classes, used off-line",
            stage1_updates=550, by_seed=results))


if __name__ == "__main__":
    main()
