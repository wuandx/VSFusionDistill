"""Frozen UXO routing rules on existing RGBS2K Val210 predictions (stage 4)."""
from base64 import b64decode
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import subprocess

import specificity
import uxo


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PREVIOUS = ROOT / "experiment/archive/paired-optical-class-confusion"
CAMERA_SOURCE = "/root/wzl/sonar-ap50-rgbs2k-brass/camera-teacher/train/monitor_val_actual_raw_epoch050/predictions.json"


def checked_local(record):
    path = ROOT / record["path"]
    content = path.read_bytes()
    assert hashlib.sha256(content).hexdigest() == record["sha256"], path
    return json.loads(content)


def camera_predictions(source):
    """Keep a local byte-identical copy of the named development prediction file."""
    assert source["path"] == CAMERA_SOURCE
    cache = OUT / "stage4-camera-predictions.json"
    if cache.exists():
        raw = cache.read_bytes()
    else:
        command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-F",
                   str(ROOT / "tools/maintenance/ssh-5090.conf"), "5090-training",
                   "wsl -d Ubuntu-22.04 -u root -e base64 -w0 " + CAMERA_SOURCE]
        raw = b64decode(subprocess.run(command, capture_output=True, check=True,
                                       timeout=60).stdout, validate=True)
    assert hashlib.sha256(raw).hexdigest() == source["sha256"], "camera prediction identity"
    if not cache.exists():
        temp = cache.with_suffix(".tmp")
        temp.write_bytes(raw)
        temp.replace(cache)
    return json.loads(raw)


def score_filtered(predictions, ids, categories):
    grouped = defaultdict(list)
    for det in predictions:
        assert det["image_id"] in ids and det["category_id"] in categories
        assert math.isfinite(det["score"]) and 0 <= det["score"] <= 1
        assert all(math.isfinite(x) for x in det["bbox"]) and min(det["bbox"][2:]) > 0
        if det["score"] >= uxo.SCORE:
            grouped[det["image_id"]].append(det)
    return {i: sorted(grouped[i], key=lambda d: -d["score"]) for i in ids}


def differences(reference, selected):
    added, removed = uxo.fp_changes(reference, selected)
    return {"g": int(selected["hit"] and not reference["hit"]),
            "l": int(reference["hit"] and not selected["hit"]),
            "fp_added": added, "fp_removed": removed}


def run_seed(samples, indexes, boxes, table, category_names):
    pooled = defaultdict(uxo.empty_totals)
    agreement = Counter({"both": 0, "camera_only": 0, "sonar_only": 0, "neither": 0})
    cases = Counter()
    per_sample = {}
    transfer_vs_fewest = Counter()
    for sample in samples:
        row = {}
        for view in ("camera", "sonar"):
            image, gt = indexes[view][sample]
            ordered = boxes[view][image["id"]]
            row[view] = uxo.measure(ordered, gt, view)
            row[view + "_nms"] = uxo.measure(uxo.class_agnostic_nms(ordered), gt, view)
        cam, sonar = row["camera"], row["sonar"]
        cls = indexes["camera"][sample][1]["category_id"]
        if cam["top_class"] is not None and cam["top_class"] != cls:
            cases["camera_top_class_wrong"] += 1
            cases["camera_top_wrong_has_qualifying_correct_box"] += cam["hit"]
            cases["camera_top_wrong_lacks_qualifying_correct_box"] += not cam["hit"]
            cases["camera_top_wrong_sonar_top_right_and_localized"] += (
                uxo.measure(boxes["sonar"][indexes["sonar"][sample][0]["id"]][:1],
                            indexes["sonar"][sample][1], "sonar")["hit"])
        label = ["neither", "sonar_only", "camera_only", "both"][2 * cam["hit"] + sonar["hit"]]
        agreement[label] += 1
        features = {view: {k: row[view][k] for k in ("n","top_class","gap")}
                    for view in ("camera", "sonar")}
        decision = specificity.choose(table, features["camera"], features["sonar"])
        simple = specificity.fewest(features["camera"], features["sonar"])
        unseen = specificity.key_for(features["camera"], features["sonar"], False) not in table["cells"]
        cases["unseen_uxo_cell"] += unseen
        oracle = min(("camera","sonar"), key=lambda side: (not row[side]["hit"], row[side]["fp"]))
        choices = {"camera": "camera", "sonar": "sonar", "camera_nms": "camera",
                   "sonar_nms": "sonar", "fewest": simple, "uxo_transfer": decision,
                   "oracle_diagnostic": oracle}
        frame = {"gt_class": category_names[cls], "agreement": label, "features": features,
                 "unseen_uxo_cell": unseen, "arms": {}}
        for name, view in choices.items():
            selected = row[name] if name.endswith("_nms") else row[view]
            uxo.tally(pooled[name], row, view, selected)
            frame["arms"][name] = {
                "view": view, "hit": selected["hit"], "fp": selected["fp"],
                "vs_camera": differences(cam, selected), "vs_sonar": differences(sonar, selected)}
        frame["transfer_vs_fewest"] = differences(row[simple], row[decision])
        transfer_vs_fewest.update(frame["transfer_vs_fewest"])
        per_sample[sample] = frame
    for arm in pooled.values():
        assert arm["tp"] + arm["fn"] == len(samples)
        assert sum(arm[key] for key in ("duplicate", "wrong_class", "background")) == arm["fp"]
        for view in ("camera", "sonar"):
            change = arm["vs_"+view]
            assert change["g"] - change["l"] == arm["tp"] - pooled[view]["tp"]
            assert change["fp_added"] - change["fp_removed"] == arm["fp"] - pooled[view]["fp"]
    assert sum(agreement.values()) == len(samples)
    return {"pooled": pooled, "paired_native_hits": agreement, "top_class_and_cells": cases,
            "uxo_transfer_vs_fewest": transfer_vs_fewest}, per_sample


def main():
    historical = json.loads((PREVIOUS / "rgbs2k-val210-paired-errors.json").read_bytes())
    inputs = historical["inputs"]
    ground = {k: checked_local(inputs[k + "_gt"]) for k in ("camera","sonar")}
    indexes = {k: uxo.coco_index(v) for k, v in ground.items()}
    assert ground["camera"]["categories"] == ground["sonar"]["categories"]
    category_names = {v["id"]: v["name"] for v in ground["camera"]["categories"]}
    freeze = checked_local(inputs["membership_freeze"])
    samples = sorted(freeze["membership"]["val"])
    assert len(set(samples)) == len(samples) == 210 and len(category_names) == 10
    assert not set(samples) & set(freeze["membership"]["train"])
    assert freeze["grouping_is_category_within_role"]
    assert set(samples) == indexes["camera"].keys() == indexes["sonar"].keys()
    old_rows = {r["sample_id"]: r for r in historical["rows"]}
    assert set(old_rows) == set(samples)
    for sample in samples:
        ci, cg = indexes["camera"][sample]
        si, sg = indexes["sonar"][sample]
        assert ci["id"] == si["id"] == old_rows[sample]["image_id"]
        assert cg["category_id"] == sg["category_id"] == old_rows[sample]["gt_category_id"]
        assert ci["recording"] == si["recording"] == "val/" + category_names[cg["category_id"]]
    ids = {indexes["camera"][s][0]["id"] for s in samples}
    arms = inputs["arms"]
    camera = score_filtered(camera_predictions(arms["camera_m"]["predictions"]), ids, category_names)
    stage1 = json.loads((OUT / "stage1.json").read_bytes())
    stage3 = json.loads((OUT / "stage3.json").read_bytes())
    assert stage1["archive_check_passed"] and stage3
    assert uxo.digest(OUT / "uxo-frames.jsonl") == stage1["frame_cache_sha256"]
    with (OUT / "uxo-frames.jsonl").open(encoding="utf-8") as f:
        d0 = [r for line in f if (r := json.loads(line))["level"] == "d0"]
    assert len(d0) == 725 and len({r["recording"] for r in d0}) == 9
    table = specificity.fit_table(d0)
    fit_export = OUT / "stage3-fit-all.json"
    fit_hash = uxo.digest(fit_export)
    assert fit_hash == "22a6bc0edbd9f310a0fea11eb516526cdc99355e0d79da5394898815dea6c800"
    assert specificity.serial_table(table) == json.loads(fit_export.read_bytes())["paired"]
    summaries, observations = {}, {}
    for seed in (0,1):
        sonar = checked_local(arms[f"sonar_a_seed{seed}"]["predictions"])
        boxes = {"camera": camera, "sonar": score_filtered(sonar, ids, category_names)}
        summaries[f"seed{seed}"], observations[f"seed{seed}"] = run_seed(
            samples, indexes, boxes, table, category_names)
    multi = json.loads((PREVIOUS / "rgbs2k-train-multiclass.json").read_bytes())
    multi_ids = {s for s, f in multi["frames"].items() if len(f["RGB"].keys() & f["SNR"].keys()) >= 2}
    assert len(multi_ids) == multi["counts"]["at_least_two_shared_classes"] == 441
    assert not multi_ids.intersection(samples) and multi["counts"]["rgb_empty"] == multi["counts"]["sonar_empty"] == 0
    sea = json.loads((PREVIOUS / "seaclear-audit.json").read_bytes())
    data_gate = {
        "independent_recording_verified": False, "ready_to_score_stage5": False,
        "rgbs2k_val210": {"grouping": "val/<GT class>, not acquisition or time",
                           "gt_boxes_per_view_per_pair": 1,
                           "eligible_source": "official Train only; existing development split"},
        "rgbs2k_train1576": {"shared_two_or_more_classes": len(multi_ids),
                             "rgb_empty": 0, "sonar_empty": 0, "val210_overlap": 0,
                             "scoring_gap": "No capture IDs, cross-view physical IDs/visibility or frozen full-pool predictions verified."},
        "seaclear_marseille_archived_metadata": {"paired_frame_counts": sea["paired_frame_counts"],
             "sonar_positive_by_raw_class": sea["inventory"]["sonar"]["positive_frames"],
             "scoring_gap": "No independent capture mapping; sonar only one positive class; no verified per-instance correspondence."},
        "real_30_ntu": "No localized synchronized recording and GT manifest in the project data inventory.",
        "next_required": ["traceable complete capture/time intervals isolated from development",
                          "timestamped frozen outputs and labeled native detections including explicit empty frames",
                          "event IDs for whole-passage recovery; cross-view physical object IDs and visibility for object fusion"]}
    uxo.save(OUT/"stage4-frames.json", observations)
    sources = {
        "legacy_audit": uxo.digest(PREVIOUS/"rgbs2k-val210-paired-errors.json"),
        "legacy_multiclass_inventory": uxo.digest(PREVIOUS/"rgbs2k-train-multiclass.json"),
        "seaclear_inventory": uxo.digest(PREVIOUS/"seaclear-audit.json"),
        "stage1_frame_cache": stage1["frame_cache_sha256"], "stage3": uxo.digest(OUT/"stage3.json"),
        "stage3_frozen_rule": fit_hash,
        "specificity.py": uxo.digest(OUT/"specificity.py"), "uxo.py": uxo.digest(OUT/"uxo.py"),
        "external.py": uxo.digest(Path(__file__)), "stage4_frames": uxo.digest(OUT/"stage4-frames.json")}
    uxo.save(OUT/"stage4.json", {
        "phase": 4, "n": len(samples), "score": uxo.SCORE, "native_iou": uxo.IOU, "nms_iou": 0.75,
        "fit_origin": "All 725 UXO d0 labels, 9 recordings, frozen table; no RGBS2K fitting.",
        "input_sha256": sources, "frozen_prediction_and_gt_sources": inputs,
        "seeds_share_camera_and_frames": True, "results": summaries, "stage5_gate": data_gate,
        "historical_score025_max_iou_not_comparable": historical["summary"]["paired_by_sonar_arm"],
    })
    for seed, result in summaries.items():
        print(seed, {k: [v["tp"], v["fn"], v["fp"]] for k, v in result["pooled"].items()})


if __name__ == "__main__":
    main()
