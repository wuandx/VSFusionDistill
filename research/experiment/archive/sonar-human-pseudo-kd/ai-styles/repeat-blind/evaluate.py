"""Verify independent AI ballots and score fixed predictions on their common frames."""
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

OUT = Path(__file__).resolve().parent
EXP = OUT.parent.parent
sys.path.insert(0, str(EXP))
from prepare import REVIEW, read, write
from report import write_view
from score import ballot, best_by_image, measure, overlap


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_packet(role, freeze):
    path = REVIEW / f"{role}.html"
    task, _ = json.JSONDecoder().raw_decode(path.read_text(encoding="utf-8").split("const task=", 1)[1])
    key = read(EXP / f"key-{role}.json")
    assert task["role"] == role and len(task["items"]) == len(key) == 54
    assert {i["id"] for i in task["items"]} == set(key)
    assert set(key.values()) == set(freeze["val"])
    submission = OUT / f"{role}-ai.json"
    assert read(submission)["token"] == task["token"]
    for item in task["items"]:
        image = freeze["rows"][key[item["id"]]]["sonar"]
        assert image["size"] == item["size"]
        assert hashlib.sha256(base64.b64decode(item["src"].split(",")[1])).hexdigest() == image["sha256"]
    name, rows = ballot(submission, role, freeze, ai=True)
    assert all(r.get("note", "").strip() for r in rows.values())
    return name, rows, dict(packet=digest(path), submission=digest(submission))


def main():
    freeze = read(EXP / "freeze.json")
    samples = freeze["val"]
    submissions = {role: read_packet(role, freeze) for role in ("R1", "R2")}
    assert submissions["R1"][0] != submissions["R2"][0]
    rows = {role: entry[1] for role, entry in submissions.items()}
    tight, extent = rows["R1"], rows["R2"]
    counts = Counter((tight[s]["state"] + "/" + extent[s]["state"]) for s in samples)
    common = [s for s in samples if tight[s]["state"] == extent[s]["state"] == "box"]
    assert {freeze["rows"][s]["cat"] for s in common} == {1, 2, 3}
    paired = {s: overlap(tight[s]["box"], extent[s]["box"]) for s in common}
    ratios = [(extent[s]["box"][2] * extent[s]["box"][3]) /
              (tight[s]["box"][2] * tight[s]["box"][3]) for s in common]
    refs = {role: {s: answers[s]["box"] for s in common} for role, answers in rows.items()}
    refs["original"] = {s: freeze["rows"][s]["sonar"]["box"] for s in common}
    same_style = {}
    for role in rows:
        _, prior = ballot(OUT.parent / f"{role}-ai.json", role, freeze, ai=True)
        ious = [overlap(prior[s]["box"], rows[role][s]["box"]) for s in samples
                if prior[s]["state"] == rows[role][s]["state"] == "box"]
        same_style[role] = dict(n=len(ious), median_iou=median(ious) if ious else None)
    scores, gains, inputs, top = {}, {}, {}, {}
    for seed in (0, 1):
        for condition, a, c in (("existing", "existing-a", "existing-c"),
                                ("mixed", "mixed-a", "mixed-c"),
                                ("corrected", "pseudo-box-a", "corrected-c")):
            names = [f"{prefix}-{seed}" for prefix in (a, c)]
            for name in names:
                path = EXP / "evidence" / name / "predictions.json"
                done = read(path.with_name("complete.json"))
                assert done["eval_members"] == samples and done["seed"] == seed
                assert done["predictions_sha256"] == digest(path)
                pred = read(path)
                inputs[name] = dict(predictions=digest(path), weights=done["weight_sha256"])
                scores[name] = {role: measure(freeze, boxes, pred) for role, boxes in refs.items()}
                top[name] = best_by_image(pred)
            gains[f"{condition}-{seed}"] = {
                role: {m: 100 * (scores[names[1]][role][m] - scores[names[0]][role][m])
                       for m in scores[names[0]][role]} for role in refs}
    doc = dict(protocol=digest(OUT / "protocol.md"), freeze=digest(EXP / "freeze.json"),
               ballots={role: entry[2] for role, entry in submissions.items()}, states=dict(counts),
               common=common, paired_iou=paired, median_iou=median(paired.values()),
               median_area_ratio=median(ratios), same_style=same_style, inputs=inputs,
               scores=scores, gain_pp=gains)
    write(OUT / "scores.json", doc)
    view_refs = {label: {s: rows[role][s].get("box") for s in samples}
                 for label, role in (("紧框", "R1"), ("可见范围框", "R2"))}
    view_refs["original"] = {s: freeze["rows"][s]["sonar"]["box"] for s in samples}
    write_view(OUT, freeze, view_refs, top, False)
    print(dict(states=doc["states"], median_iou=doc["median_iou"], same_style=same_style))


if __name__ == "__main__":
    main()
