"""Replay the predeclared Val725 archive checks and single-frame baselines."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
DATA = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
P1 = ROOT / "runs/da-cmold-phase1"
LITE = ROOT / "runs/da-cmold-phase27/seed-0"
LEVELS = ("d0", "d3", "d4", "ood_d5_veil", "dinf")
EXPECTED = {
    "d0": [703, 22, 0, 0, 74, 130], "d3": [703, 22, 0, 0, 72, 130],
    "d4": [703, 22, 0, 0, 57, 130], "ood_d5_veil": [172, 7, 531, 15, 486, 130],
    "dinf": [0, 0, 703, 22, 0, 130],
}
SCORE = IOU = 0.5


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def iou(a, b):
    x, y, w, h = a
    X, Y, W, H = b
    intersection = max(0, min(x+w, X+W)-max(x, X)) * max(0, min(y+h, Y+H)-max(y, Y))
    return intersection / (w*h + W*H - intersection)


def coco_index(table):
    images = {im["sample"]: im for im in table["images"]}
    annotations = {a["image_id"]: a for a in table["annotations"]}
    assert len(images) == len(table["images"]) == len(annotations) == len(table["annotations"])
    assert {im["id"] for im in images.values()} == annotations.keys()
    return {sid: (im, annotations[im["id"]]) for sid, im in images.items()}


def prepare_predictions(predictions, full_ids, allowed_ids):
    by_image = defaultdict(list)
    for det in predictions:
        assert det["image_id"] in full_ids
        if det["image_id"] not in allowed_ids or det["score"] < SCORE:
            continue
        assert 0 <= det["score"] <= 1 and det["category_id"] in {1, 2, 3}
        assert all(math.isfinite(x) for x in det["bbox"]) and min(det["bbox"][2:]) > 0
        by_image[det["image_id"]].append(det)
    return {k: sorted(v, key=lambda d: -d["score"]) for k, v in by_image.items()}


def measure(detections, gt, view):
    """Match the unique labelled object once, then describe every extra alarm."""
    hit = False
    errors = []
    keys = []
    for rank, det in enumerate(detections):
        cls = det["category_id"]
        localized = iou(det["bbox"], gt["bbox"]) >= IOU
        if localized and cls == gt["category_id"] and not hit:
            hit = True
            continue
        if not localized:
            kind = "background"
            key = f"{kind}:{view}:{rank}"
        elif cls == gt["category_id"]:
            kind = "duplicate"
            key = f"{kind}:{cls}"
        else:
            kind = "wrong_class"
            key = f"{kind}:{cls}"
        errors.append({"kind": kind, "cls": cls, "box": det["bbox"], "view": view})
        keys.append(key)
    return {
        "n": len(detections), "top_class": detections[0]["category_id"] if detections else None,
        "gap": detections[0]["score"] - detections[1]["score"] if len(detections) > 1 else None,
        "hit": hit, "fp": len(errors), "fp_keys": keys, "errors": errors,
    }


def class_agnostic_nms(detections):
    kept = []
    for det in detections:
        if all(iou(det["bbox"], prior["bbox"]) < 0.75 for prior in kept):
            kept.append(det)
    return kept


def prepare():
    sources = {}

    def read(path):
        raw = path.read_bytes()
        sources[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    allowed = coco_index(read(ROOT / "experiment/archive/cmold-single-loss/factorial/val725-coco.json"))
    cams = coco_index(read(DATA / "camera_val_coco.json"))
    sons = coco_index(read(DATA / "sonar_val_coco.json"))
    assert len(allowed) == 725 and len(cams) == len(sons) == 885
    assert allowed.keys() <= cams.keys() == sons.keys()
    ids = {cams[s][0]["id"] for s in allowed}
    full = {im["id"] for im, gt in cams.values()}
    records = Counter()
    for sid in allowed:
        cam, cgt = cams[sid]
        son, sgt = sons[sid]
        members, mg = allowed[sid]
        assert cam["id"] == son["id"] and cgt["category_id"] == sgt["category_id"] == mg["category_id"]
        assert cam["recording"] == son["recording"] == members["recording"]
        assert sgt["bbox"] == mg["bbox"] and not cgt["iscrowd"] and not sgt["iscrowd"]
        assert min(cgt["bbox"][2:] + sgt["bbox"][2:]) > 0
        records[cam["recording"]] += 1
    assert len(ids) == 725 and len(records) == 9
    sc = read(P1 / "bcam-deg/status.json")
    ss = read(P1 / "b0-sonar/status.json")
    sl = read(LITE / "b0-gatecls/status.json")
    assert sc["seed"] == ss["seed"] == sl["seed"] == 0
    assert sc["raw_sha256"] == sl["bcam_deg_sha256"] and ss["raw_sha256"] == sl["b0_sha256"]
    fields = ("avg_grad", "rms_contrast")
    calibration = read(ROOT / "runs/da-cmold-phase0/phase0_summary.json")["p0_1_train2655_audit"]["clean_iqm_calibration"]
    p05 = {k: calibration[k]["p05"] for k in fields}
    quality = read(ROOT / "runs/da-cmold-phase27/val885_iqm_10levels.json")
    sonar_predictions = prepare_predictions(read(P1 / "b0-sonar/val885_d0_predictions.json"), full, ids)
    all_rows = []
    counts = {}
    for level in LEVELS:
        rgb_path = P1 / f"bcam-deg/val885_{level}_predictions.json"
        lite_dir = LITE / "b0-gatecls"
        if level == "ood_d5_veil":
            rgb_path = ROOT / "runs/da-cmold-phase2/seed-0/stress-test/bcam_deg_ood_d5_veil_predictions.json"
            lite_dir = LITE / "stress-test/b0-gatecls"
        camera_predictions = prepare_predictions(read(rgb_path), full, ids)
        lite_predictions = prepare_predictions(read(lite_dir / f"val885_{level}_predictions.json"), full, ids)
        summary = [0] * 6
        for sid in sorted(allowed):
            cam, cgt = cams[sid]
            son, sgt = sons[sid]
            idx = cam["id"]
            q = quality[level][str(idx)]
            row = {"level": level, "recording": cam["recording"], "sample": sid, "image_id": idx}
            row["hard_source"] = "camera" if all(q[f] >= p05[f] for f in fields) else "sonar"
            for side, predictions, gt in (("camera", camera_predictions, cgt), ("sonar", sonar_predictions, sgt)):
                detections = predictions.get(idx, [])
                row[side] = measure(detections, gt, side)
                row[side+"_nms"] = measure(class_agnostic_nms(detections), gt, side)
                row[side+"_top1"] = measure(detections[:1], gt, side)
            row["lite"] = measure(lite_predictions.get(idx, []), sgt, "sonar")
            c, s = row["camera"], row["sonar"]
            summary[3 - (2 * c["hit"] + s["hit"])] += 1
            summary[4] += c["fp"]
            summary[5] += s["fp"]
            all_rows.append(row)
        assert summary == EXPECTED[level], (level, summary, EXPECTED[level])
        counts[level] = summary
    path = OUT / "uxo-frames.jsonl"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)
    save(OUT / "stage1.json", {
        "phase": 1, "samples": len(allowed), "recordings": records,
        "summary_columns": ["both", "camera_only", "sonar_only", "neither", "camera_fp", "sonar_fp"],
        "levels": counts, "rows": len(all_rows), "archive_check_passed": True,
        "input_sha256": sources, "frame_cache_sha256": digest(path), "quality_p05_train2655": p05,
        "seed": 0, "model_weight_sha256_from_status": {"camera": sc["raw_sha256"], "sonar": ss["raw_sha256"], "lite": sl["raw_sha256"]},
    })


def fp_changes(base, pred):
    """Associate GT-linked wrong labels/duplicates; match background only in its native view."""
    def tied(obs):
        return Counter((e["kind"], e["cls"]) for e in obs["errors"] if e["kind"] != "background")

    common = sum((tied(base) & tied(pred)).values())
    old = [e for e in base["errors"] if e["kind"] == "background"]
    new = [e for e in pred["errors"] if e["kind"] == "background"]
    overlaps = [(iou(a["box"], b["box"]), i, j) for i, a in enumerate(old) for j, b in enumerate(new)
                if (a["view"], a["cls"]) == (b["view"], b["cls"])]
    paired_old, paired_new = set(), set()
    for overlap, i, j in sorted(overlaps, reverse=True):
        if overlap >= IOU and i not in paired_old and j not in paired_new:
            common += 1
            paired_old.add(i)
            paired_new.add(j)
    return pred["fp"] - common, base["fp"] - common


def decisions(row):
    c, s = row["camera"], row["sonar"]
    fewer = "sonar" if s["n"] and (not c["n"] or s["n"] < c["n"]) else "camera"
    oracle = min(("camera", "sonar"), key=lambda k: (not row[k]["hit"], row[k]["fp"]))
    selections = dict(camera="camera", sonar="sonar", fewer=fewer, hard=row["hard_source"], oracle=oracle)
    for name, side in selections.items():
        yield name, side, row[side]
    for side in ("camera", "sonar"):
        for suffix in ("nms", "top1"):
            name = f"{side}_{suffix}"
            yield name, side, row[name]
    yield "lite", "sonar", row["lite"]


def empty_totals():
    return {
        "tp": 0, "fn": 0, "fp": 0, "select_camera": 0, "select_sonar": 0,
        "wrong_class": 0, "duplicate": 0, "background": 0,
        **{f"vs_{side}": dict(g=0, l=0, fp_added=0, fp_removed=0) for side in ("camera", "sonar")},
    }


def tally(out, row, chosen, pred):
    out["tp"] += pred["hit"]
    out["fn"] += not pred["hit"]
    out["fp"] += pred["fp"]
    out["select_" + chosen] += 1
    for err in pred["errors"]:
        out[err["kind"]] += 1
    for side in ("camera", "sonar"):
        ref = row[side]
        change = out["vs_"+side]
        change["g"] += pred["hit"] and not ref["hit"]
        change["l"] += ref["hit"] and not pred["hit"]
        add, remove = fp_changes(ref, pred)
        change["fp_added"] += add
        change["fp_removed"] += remove


def score():
    manifest = json.loads((OUT / "stage1.json").read_bytes())
    frames = OUT / "uxo-frames.jsonl"
    assert manifest["archive_check_passed"] and digest(frames) == manifest["frame_cache_sha256"]
    pooled = defaultdict(lambda: defaultdict(empty_totals))
    recordings = defaultdict(lambda: defaultdict(lambda: defaultdict(empty_totals)))
    maxima = defaultdict(lambda: {side: Counter() for side in ("camera", "sonar")})
    for line in frames.read_bytes().splitlines():
        row = json.loads(line)
        level, recording = row["level"], row["recording"]
        for name, side, pred in decisions(row):
            tally(pooled[level][name], row, side, pred)
            tally(recordings[level][recording][name], row, side, pred)
        for reference, other in (("camera", "sonar"), ("sonar", "camera")):
            b, o = row[reference], row[other]
            maxima[level][reference]["max_new_hits"] += o["hit"] and not b["hit"]
            if not b["hit"] or o["hit"]:
                maxima[level][reference]["max_fp_reduction_preserving_all_reference_hits"] += max(0, b["fp"]-o["fp"])
    for level, methods in pooled.items():
        for name, row in methods.items():
            assert row["tp"] + row["fn"] == 725 and row["fp"] == sum(row[k] for k in ("duplicate", "wrong_class", "background"))
            for side in ("camera", "sonar"):
                diff = row["vs_"+side]
                assert diff["g"] - diff["l"] == row["tp"] - methods[side]["tp"]
                assert diff["fp_added"] - diff["fp_removed"] == row["fp"] - methods[side]["fp"]
            assert all(sum(m[name][k] for m in recordings[level].values()) == row[k] for k in ("tp","fn","fp"))
    assert pooled["d0"]["fewer"]["fp"] == 1 and pooled["d0"]["fewer"]["tp"] in (724, 725)
    save(OUT / "stage2-recordings.json", recordings)
    save(OUT / "stage2.json", {
        "phase": 2, "stage1_sha256": digest(OUT / "stage1.json"),
        "recordings_sha256": digest(OUT / "stage2-recordings.json"), "pooled": pooled, "oracle_bounds": maxima,
        "metric": "score>=.5, native IoU>=.5, at most one correct-class match per frame",
        "lite_levels_available": list(LEVELS), "source": "frozen Val725 selection only",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("1", "2"))
    args = parser.parse_args()
    if args.stage == "1":
        prepare()
    else:
        score()
