"""Audit native frontend ledgers using a frozen frame-and-GT-category proxy."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SONAR = ("correct", "wrong", "missed")
CAMERA = SONAR + ("gt_absent", "ambiguous")
QUADS = {"both_correct": ("correct", "correct"), "sonar_wrong_camera_correct": ("wrong", "correct"),
         "sonar_correct_camera_wrong": ("correct", "wrong"), "both_wrong": ("wrong", "wrong")}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def status(region):
    hit = region["match"]
    if hit is None:
        return "missed"
    return "correct" if hit["category_id"] == region["category_id"] else "wrong"


def native_ledger(root, directory, name, seed, freeze, manifest, fingerprints):
    path = root / "train/state/runs" / directory
    record_path = path / "frontend-errors.json"
    record, end = read(record_path), read(path / "complete.json")
    gt_path = root / "data" / f"{name}-val.json"
    gt = read(gt_path)
    require(digest(gt_path) == record["gt_sha256"] == manifest["annotation_sha256"][gt_path.name],
            f"{directory} GT mismatch")
    require(record["modality"] == name and record["seed"] == seed
            and record["epochs"] == end["epochs"] == 50 and record["updates"] == end["updates"]
            and record["raw_sha256"] == end["raw_sha256"] and record["freeze_sha256"] == end["freeze_sha256"] == freeze,
            f"{directory} checkpoint identity mismatch")
    require((record["input_condition"], record["operating_score_floor"], record["nms_iou"],
             record["matching_iou"], record["operating_max_boxes"]) == ("native d0", .25, .65, .50, 100),
            f"{directory} operating point mismatch")
    by_image = {row["id"]: row["sample"] for row in gt["images"]}
    gt_rows = {r["id"]: (by_image[r["image_id"]], r["category_id"]) for r in gt["annotations"]}
    require(len(gt_rows) == len(gt["annotations"]) and sorted(by_image.values()) == sorted(manifest["membership"]["val"]),
            f"{directory} invalid frozen members/annotations")
    frames, seen = {}, set()
    for frame in record["per_frame"]:
        sample = frame["sample_id"]
        require(by_image.get(frame["image_id"]) == sample and sample not in frames, f"{directory} invalid sample")
        frames[sample] = frame["gt"]
        assigned = set()
        for row in frame["gt"]:
            aid = row["annotation_id"]
            require(aid not in seen and gt_rows.get(aid) == (sample, row["category_id"]), f"{directory} invalid GT {aid}")
            seen.add(aid)
            hit = row["match"]
            if hit is not None:
                require(hit["candidate_id"] not in assigned and .5 <= hit["iou"] <= 1 and .25 <= hit["score"] <= 1,
                        f"{directory} invalid native assignment")
                assigned.add(hit["candidate_id"])
    require(seen == gt_rows.keys() and set(frames) == set(by_image.values()), f"{directory} incomplete ledger")
    states = Counter(status(row) for regions in frames.values() for row in regions)
    reported = record["groups"]["all"]
    require((reported["gt"], reported["localized"], reported["wrong_class"], reported["correct"])
            == (len(seen), states["correct"] + states["wrong"], states["wrong"], states["correct"]),
            f"{directory} ledger disagrees with frontend summary")
    fingerprints[directory] = {"report_sha256": digest(record_path), "complete_sha256": digest(path / "complete.json"),
                                **{k: record[k] for k in ("raw_sha256", "gt_sha256", "image_cache_sha256",
                                                         "evaluator_sha256", "script_sha256")}}
    return gt, frames, dict(states)


def count_group(rows):
    matrix = {s: {c: 0 for c in CAMERA} for s in SONAR}
    for r in rows:
        matrix[r["sonar_status"]][r["camera_proxy"]] += 1
    quads = {k: matrix[s][c] for k, (s, c) in QUADS.items()}
    return {"frames": len({r["sample"] for r in rows}), "sonar_gt": len(rows), "matrix": matrix,
            "both_uniquely_localized": sum(quads.values()), **quads}


def project(frames, camera, flagged, complex_ids):
    rows = []
    for sample, native in sorted(frames.items()):
        sonar_classes = Counter(r["category_id"] for r in native)
        optical = defaultdict(list)
        for r in camera[sample]:
            optical[r["category_id"]].append(r)
        for r in native:
            cid = r["category_id"]
            same = optical[cid]
            if not same:
                proxy = "gt_absent"
            elif len(same) != 1 or sonar_classes[cid] != 1:
                proxy = "ambiguous"
            else:
                proxy = status(same[0])
            event = dict(sample=sample, sonar_annotation_id=r["annotation_id"], true_category_id=cid,
                         sonar_status=status(r), camera_proxy=proxy, flagged_frame=sample in flagged,
                         complex_frame=sample in complex_ids)
            if event["sonar_status"] == "correct" and proxy == "wrong":
                event.update(sonar_match=r["match"], camera_true_class_regions=same)
            if event["sonar_status"] == "wrong":
                mistaken = r["match"]["category_id"]
                event.update(
                    sonar_match=r["match"], camera_true_class_regions=same,
                    camera_mistaken_class_regions=optical[mistaken],
                    sonar_gt_contains_mistaken_class=sonar_classes[mistaken] > 0,
                    camera_gt_contains_true_class=bool(same),
                    camera_gt_contains_mistaken_class=bool(optical[mistaken]),
                    both_classes_in_camera_gt=bool(same and optical[mistaken]))
            rows.append(event)
    return rows


def repeated(all_events):
    by_id = defaultdict(list)
    for seed, rows in all_events.items():
        for r in rows:
            by_id[r["sonar_annotation_id"]].append((seed, r))
    wrong = []
    for aid, events in sorted(by_id.items()):
        failures = [(s, r) for s, r in events if r["sonar_status"] == "wrong"]
        if not failures:
            continue
        sample = failures[0][1]
        wrong.append(dict(sample=sample["sample"], sonar_annotation_id=aid, true_category_id=sample["true_category_id"],
                          seeds_with_wrong_class=[s for s, _ in failures], camera_proxy=sample["camera_proxy"],
                          predicted_classes_by_seed={s: r["sonar_match"]["category_id"] for s, r in failures}))
    near = []
    for a, b in combinations(wrong, 2):
        ap, an = a["sample"].rsplit("_", 1)
        bp, bn = b["sample"].rsplit("_", 1)
        if ap != bp or not 0 < abs(int(an) - int(bn)) <= 2 or a["true_category_id"] != b["true_category_id"]:
            continue
        same_wrong = set(a["predicted_classes_by_seed"].values()) & set(b["predicted_classes_by_seed"].values())
        if same_wrong:
            near.append(dict(first=a["sample"], second=b["sample"], gt=a["true_category_id"], wrong=sorted(same_wrong),
                             sonar_annotation_ids=[a["sonar_annotation_id"], b["sonar_annotation_id"]]))
    union = {}
    for name, pair in QUADS.items():
        eligible = [(s, r) for events in by_id.values() for s, r in events
                    if (r["sonar_status"], r["camera_proxy"]) == pair]
        ids = sorted({r["sonar_annotation_id"] for _, r in eligible})
        union[name] = dict(seed_region_events=len(eligible), unique_sonar_regions=len(ids),
                           unique_frames=len({r["sample"] for _, r in eligible}))
        if name in {"sonar_wrong_camera_correct", "sonar_correct_camera_wrong"}:
            union[name]["sonar_annotation_ids"] = ids
    return dict(unique_sonar_wrong_regions=wrong, wrong_distinct_regions=len(wrong),
                wrong_region_events=sum(len(r["seeds_with_wrong_class"]) for r in wrong),
                wrong_region_events_by_camera_proxy=dict(Counter(
                    r["camera_proxy"] for rs in all_events.values() for r in rs if r["sonar_status"] == "wrong")),
                unique_wrong_regions_by_camera_proxy=dict(Counter(r["camera_proxy"] for r in wrong)),
                wrong_distinct_frames=len({r["sample"] for r in wrong}), quadrants_deduplicated=union,
                adjacent_distinct_wrong_regions_with_same_confusion=near)


def run(root, out):
    freeze_path = root / "data/freeze.json"
    freeze, manifest = digest(freeze_path), read(freeze_path)
    require(freeze == "7ff743d097e392084fdca5117b91afd44c9c4ac016142179fbbdfbbe7dce84ca", "Different data freeze")
    fingerprints, baseline = {}, {}
    cam_gt, camera, cam_counts = native_ledger(root, "camera", "camera", 0, freeze, manifest, fingerprints)
    categories = {r["id"]: r["name"] for r in cam_gt["categories"]}
    flagged = set()
    for sample, rows in camera.items():
        if any(n > 1 for n in Counter(r["category_id"] for r in rows).values()):
            flagged.add(sample)
    require(flagged == {"MO_535", "MO_536", "MO_537", "MO_538", "MO_602"}, "Different camera fragmentation flags")
    complex_ids = {r["sample"] for r in cam_gt["images"] if r["shared_multiclass"]}
    all_events = {}
    for seed in range(3):
        gt, frames, counts = native_ledger(root, f"seed-{seed}/b0", "sonar", seed, freeze, manifest, fingerprints)
        require(gt["categories"] == cam_gt["categories"] and {r["sample"] for r in gt["images"] if r["shared_multiclass"]} == complex_ids
                and all(len({r["category_id"] for r in v}) == len(v) for v in frames.values()),
                "Different class/fragmentation/group definitions")
        rows = project(frames, camera, flagged, complex_ids)
        all_events[seed] = rows
        groups = {"all": count_group(rows), "complex": count_group([r for r in rows if r["complex_frame"]]),
                  "without_flagged": count_group([r for r in rows if not r["flagged_frame"]]),
                  "complex_without_flagged": count_group([r for r in rows if r["complex_frame"] and not r["flagged_frame"]])}
        baseline[str(seed)] = dict(native=counts, groups=groups, wrong_regions=[r for r in rows if r["sonar_status"] == "wrong"],
                                   risk_regions=[r for r in rows if r["sonar_status"] == "correct" and r["camera_proxy"] == "wrong"])
    result = dict(freeze_sha256=freeze, protocol_sha256=digest(HERE / "stage0-protocol.md"),
                  program_sha256=digest(Path(__file__)),
                  inputs=fingerprints, classes=categories, flagged_samples=sorted(flagged),
                  native_camera=cam_counts, seeds=baseline, cross_seed=repeated(all_events),
                  unit="Same sample and native GT class, once per sonar region. No cross-sensor physical identity.")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path, default=HERE / "stage0-opportunities.json")
    args = parser.parse_args()
    run(args.root, args.out)
