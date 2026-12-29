"""Audit the shared epoch-15 fork and score its six saved epoch-50 Val885 predictions."""

import argparse
import json
import os
import re
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/baselines"))
from da_cmold_geom import build_coco_from_dict, coco_eval_full

RUN = ROOT / "runs/da-cmold-geom/patha-fork"
DATA = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
FREEZE_SHA = "a5c24647cffc5679ca00970dacd088b1adc254083c95ca84cadd97a30b439476"
METRICS = ("mAP", "AP75", "AP85")
SEEDS = (0, 1, 2)
MORTAR_RECORDINGS = ("2023-09-21_101416", "2023-09-21_101622")
STATE_HASHES = ("model_sha256", "optimizer_sha256", "rng_sha256")
NUMERICAL_SETTINGS = ("determinism", "deterministic_algorithms", "cudnn_benchmark", "cudnn_deterministic",
                      "cublas_workspace_config", "cudnn_tf32", "matmul_tf32", "cuda_version", "torch_version", "cudnn_version", "gpu")


def check(condition, error):
    if not condition:
        raise ValueError(error)


def read_document(path):
    blob = path.read_bytes()
    return json.loads(blob), sha256(blob).hexdigest()


def is_hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def frozen_validation():
    freeze, freeze_sha = read_document(DATA / "freeze.json")
    check(freeze_sha == FREEZE_SHA, "Unexpected 6:2:2 freeze SHA-256")
    gt_doc, gt_sha = read_document(DATA / "sonar_val_coco.json")
    check(gt_sha == freeze["manifest_sha256"]["sonar_val_coco.json"], "Unexpected Val885 annotation hash")
    gt = build_coco_from_dict(gt_doc)
    ids = sorted(gt.imgs)
    check(len(ids) == len(gt.anns) == 885 and all(len(gt.imgToAnns[i]) == 1 for i in ids), "Val885 GT count")
    rows = []
    for i in ids:
        im, ann = gt.imgs[i], gt.imgToAnns[i][0]
        rows.append([i, im["sample"], im["recording"], im["width"], im["height"], ann["category_id"],
                     [float(x) for x in ann["bbox"]]])
    semantic_sha = sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    groups = {"Val885": (ids, sorted(gt.cats))}
    for cat, record in sorted(gt.cats.items()):
        groups[record["name"]] = (ids, [cat])
    for recording in MORTAR_RECORDINGS:
        subset = [i for i in ids if gt.imgs[i]["recording"] == recording]
        categories = sorted({gt.imgToAnns[i][0]["category_id"] for i in subset})
        check(len(categories) == 1 and gt.cats[categories[0]]["name"] == "mortar_shell", f"Bad group {recording}")
        groups[recording] = (subset, categories)
    return gt, groups, {"freeze_sha256": freeze_sha, "val_annotation_sha256": gt_sha, "val_sonar_semantic_sha256": semantic_sha}


def load_seed(folder, seed, semantic_sha):
    documents, files = {}, {}
    for mode in ("prefix", "off", "on"):
        src = folder / mode / "status.json"
        status, files[mode + "/status.json"] = read_document(src)
        context = f"seed {seed} {mode}"
        expected_epochs = 15 if mode == "prefix" else 50
        expected_mode, expected_kd = ("prefix", None) if mode == "prefix" else ("branch", mode)
        check((status["stage"], status["status"], status["seed"], status["mode"], status["kd"]) ==
              ("G1-PathA-fork", "complete", seed, expected_mode, expected_kd), f"{context} status/identity")
        check((status["epochs"], status["updates"]) == (expected_epochs, 332 * expected_epochs), f"{context} endpoint")
        check(status.get("test885_accessed", status.get("test_content_read")) is False, f"{context} split declaration")
        check(status["input_sha256"]["val_sonar_semantic_sha256"] == semantic_sha, f"{context} Val885 identity and labels")
        check({"coco_s", "bcam_m", "train_sonar_semantic_sha256"} |
              {f"{side}_{split}_coco.json" for side in ("sonar", "camera") for split in ("train", "val")} <= status["input_sha256"].keys(),
              f"{context} input audit coverage")
        check(all(is_hash(v) for v in status["input_sha256"].values()), f"{context} input digest")
        check(is_hash(status["teacher_cache_sha256"]), f"{context} teacher cache")
        check(all(is_hash(status[k]) for k in STATE_HASHES), f"{context} student/optimizer/RNG state")
        check(set(status["epoch_audit"]) == {str(e) for e in range(1, expected_epochs + 1)}, f"{context} epoch audit coverage")
        documents[mode] = status

    prefix, off, on = (documents[k] for k in ("prefix", "off", "on"))
    parent_sha = prefix["epoch15_checkpoint_sha256"]
    check(is_hash(parent_sha), f"seed {seed}: epoch-15 checkpoint SHA-256")
    check(all(off[k] == on[k] == prefix[k] for k in (*NUMERICAL_SETTINGS, "input_sha256", "teacher_cache_sha256")),
          f"seed {seed}: prescribed training sources/cache/settings differ")
    for mode, status in (("off", off), ("on", on)):
        check(status["parent_checkpoint_sha256"] == parent_sha, f"seed {seed} {mode}: different snapshot file")
        check(all(status["parent_state"][k] == prefix[k] for k in STATE_HASHES), f"seed {seed} {mode}: different loaded state")
        check(is_hash(status["raw_ckpt_sha256"]), f"seed {seed} {mode}: missing final checkpoint digest")
        check(all(status["epoch_audit"][k] == v for k, v in prefix["epoch_audit"].items()), f"seed {seed} {mode}: prefix trace differs")
        first = status["first_step"]
        check((first["epoch"], first["update"], first["pre_model_sha256"]) == (16, 4981, prefix["model_sha256"]),
              f"seed {seed} {mode}: first branch step")

    check(all(off["first_step"][k] == on["first_step"][k] for k in ("batch_sha256", "sample_ids", "flip_flags")),
          f"seed {seed}: different first post-fork batch")

    for epoch in range(1, 51):
        a, b = off["epoch_audit"][str(epoch)], on["epoch_audit"][str(epoch)]
        check(is_hash(a["data_order_sha256"]) and a["data_order_sha256"] == b["data_order_sha256"],
              f"seed {seed} epoch {epoch}: sample order and mirror flags")
        check(a["kd_scale"] == 0 and abs(b["kd_scale"] - min(1, max(0, (epoch - 15) / 10))) < 1e-8,
              f"seed {seed} epoch {epoch}: KD schedule")
    return documents, files


def seed_stats(values):
    return {"by_seed": values, "mean": mean(values), "sample_std": stdev(values)}


def evaluate(run):
    gt, groups, gt_sources = frozen_validation()
    scores = {key: {mode: {m: [] for m in METRICS} for mode in ("off", "on")} for key in groups}
    sources = {}
    max_error = 0.
    for seed in SEEDS:
        folder = run / f"seed-{seed}"
        docs, files = load_seed(folder, seed, gt_sources["val_sonar_semantic_sha256"])
        prefix = docs["prefix"]
        settings = {k: prefix[k] for k in NUMERICAL_SETTINGS}
        if seed != SEEDS[0]:
            reference = sources[SEEDS[0]]
            check(reference["input_sha256"] == prefix["input_sha256"] and reference["numerical_settings"] == settings,
                  f"seed {seed}: training inputs or numerical settings differ across seeds")
        sources[seed] = {"file_sha256": files, "epoch15_checkpoint_sha256_from_status": prefix["epoch15_checkpoint_sha256"],
                         "shared_epoch15_state": {k: prefix[k] for k in STATE_HASHES},
                         "teacher_cache_sha256": prefix["teacher_cache_sha256"], "input_sha256": prefix["input_sha256"],
                         "numerical_settings": settings,
                         "first_branch_step_same_forward": docs["off"]["first_step"]["forward_sha256"] == docs["on"]["first_step"]["forward_sha256"],
                         "first_branch_step_same_detection_loss": docs["off"]["first_step"]["det_loss_sha256"] == docs["on"]["first_step"]["det_loss_sha256"],
                         "epoch50_raw_checkpoint_sha256_from_status": {}}
        for mode in ("off", "on"):
            status = docs[mode]
            file = f"{mode}/val885_d0_predictions.json"
            pred, files[file] = read_document(folder / file)
            check(files[file] == status["prediction_sha256"], f"seed {seed} {mode}: prediction file SHA-256")
            check(isinstance(pred, list) and all(p["image_id"] in gt.imgs and p["category_id"] in gt.cats for p in pred),
                  f"seed {seed} {mode}: invalid image/category IDs")
            sources[seed]["epoch50_raw_checkpoint_sha256_from_status"][mode] = status["raw_ckpt_sha256"]
            for key, (image_ids, cat_ids) in groups.items():
                measured = coco_eval_full(gt, pred, img_ids=image_ids, cat_ids=cat_ids)
                for m in METRICS:
                    score = measured[m] * 100
                    check(0 <= score <= 100, f"Undefined metric: {seed} {mode} {key} {m}")
                    scores[key][mode][m].append(score)
                    if key == "Val885":
                        logged = status["final_val885"]["metrics"][m] * 100
                        check(abs(logged - score) <= 1e-8, f"seed {seed} {mode}: epoch-50 prediction vs status {m}")
                        check(round(logged, 2) == status["val_history"]["50"][m], f"seed {seed} {mode}: epoch-50 history {m}")
                        max_error = max(max_error, abs(logged - score))

    report = {}
    for key, arms in scores.items():
        ids, cats = groups[key]
        differences = {}
        for m in METRICS:
            ds = [on - off for on, off in zip(arms["on"][m], arms["off"][m], strict=True)]
            differences[m] = {**seed_stats(ds), "n_positive": sum(d > 1e-10 for d in ds)}
        report[key] = {"n_images_evaluated": len(ids), "n_annotations_evaluated": sum(gt.imgToAnns[i][0]["category_id"] in cats for i in ids),
                       "evaluated_classes": [gt.cats[c]["name"] for c in cats],
                       "scores_pct": {mode: {m: seed_stats(vals) for m, vals in metrics.items()} for mode, metrics in arms.items()},
                       "on_minus_off_pp": differences}
    result = {"protocol": "G1 Polar2 same-epoch-15 fork; epoch 50 actual raw; Val885 pooled COCOeval bbox, area all, maxDets=100",
              "seeds_in_order": SEEDS, "source": "six saved d0 prediction JSON files", "model_inference_run": False,
              "test_content_read": False, "pycocotools_version": version("pycocotools"), "ground_truth": gt_sources,
              "sources_by_seed": sources, "max_abs_error_pp_vs_final_status": max_error,
              "audit_script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "evaluator_sha256": sha256((ROOT / "tools/baselines/da_cmold_geom.py").read_bytes()).hexdigest(), "groups": report}
    dest = run / "paired_summary.json"
    with NamedTemporaryFile(dir=run, suffix=".json", mode="w", encoding="utf8", delete=False) as tmp:
        json.dump(result, tmp, ensure_ascii=False, allow_nan=False, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(dest)
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    evaluate(parser.parse_args().run_dir)
