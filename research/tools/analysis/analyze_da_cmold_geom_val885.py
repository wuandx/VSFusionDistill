"""Recompute G1 paired diagnostics from the nine saved Val885 prediction lists."""

import argparse
import json
import os
import sys
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
RUN = ROOT / "runs/da-cmold-geom"
OUTPUT = RUN / "g1_val885_attribution.json"
FIGURE = RUN / "g1_val885_recordings.png"
FREEZE_SHA = "a5c24647cffc5679ca00970dacd088b1adc254083c95ca84cadd97a30b439476"
SEEDS = (0, 1, 2)
ISO, POLAR, WARM = ARMS = ("g1-b0-iso", "g1-b0-iso-polar2", "g1-b1-polar2-warm")
PAIRS = {"polar2_minus_iso": (POLAR, ISO), "warm_minus_polar2": (WARM, POLAR), "warm_minus_iso": (WARM, ISO)}
METRICS = ("mAP", "AP50", "AP75", "AP85", "AP90")


def audit_file(path):
    return {"path": str(path.relative_to(ROOT)), "sha256": sha256(path.read_bytes()).hexdigest()}


def seed_stats(values):
    return {"by_seed": [round(x, 6) for x in values], "mean": round(mean(values), 6),
            "sample_std": round(stdev(values), 6)}


def main():
    sys.path.insert(0, str(ROOT / "tools/baselines"))
    from da_cmold_geom import build_coco_from_dict, coco_eval_full, read_json

    inputs = {name: audit_file(DATA / name) for name in ("freeze.json", "sonar_val_coco.json", "val.txt")}
    assert inputs["freeze.json"]["sha256"] == FREEZE_SHA
    manifest = read_json(DATA / "freeze.json")["manifest_sha256"]
    for name in ("sonar_val_coco.json", "val.txt"):
        assert inputs[name]["sha256"] == manifest[name]
    dataset = read_json(DATA / "sonar_val_coco.json")
    gt = build_coco_from_dict(dataset)
    images, names = gt.imgs, {c["id"]: c["name"] for c in dataset["categories"]}
    all_ids = set(images)
    assert len(all_ids) == len(gt.anns) == 885 and all(len(gt.imgToAnns[i]) == 1 for i in all_ids)
    assert {im["sample"] for im in images.values()} == set((DATA / "val.txt").read_text().splitlines())
    categories = {i: gt.imgToAnns[i][0]["category_id"] for i in all_ids}
    recordings = sorted({im["recording"] for im in images.values()})
    heights = sorted({im["height"] for im in images.values()})
    assert len(recordings) == 11 and heights == [441, 603, 780] and len(names) == 3

    groups = {"global": {"all": (all_ids, sorted(names))}, "recording": {}, "category": {},
              "height": {}, "leave_one_recording_out": {}}
    composition = {}
    for recording in recordings:
        ids = {i for i, im in images.items() if im["recording"] == recording}
        groups["recording"][recording] = (ids, sorted({categories[i] for i in ids}))
        kept = all_ids - ids
        groups["leave_one_recording_out"][recording] = (kept, sorted({categories[i] for i in kept}))
        counts = Counter((names[categories[i]], images[i]["height"]) for i in ids)
        composition[recording] = [{"category": c, "height": h, "n_images": n} for (c, h), n in sorted(counts.items())]
    for cat, name in names.items():
        groups["category"][name] = (all_ids, [cat])  # Wrong-class detections on other images can be false positives.
    for height in heights:
        ids = {i for i, im in images.items() if im["height"] == height}
        groups["height"][str(height)] = (ids, sorted({categories[i] for i in ids}))

    preds, endpoints, run_inputs = {}, {}, {}
    for arm in ARMS:
        run_inputs[arm] = {}
        for seed in SEEDS:
            folder = RUN / f"seed-{seed}" / arm
            pred_path, status_path = folder / "val885_d0_predictions.json", folder / "status.json"
            status = read_json(status_path)
            assert (status["arm"], status["seed"], status["epochs"], status["updates"]) == (arm, seed, 50, 16600)
            assert status["test885_accessed"] is False and status["val_history"]["50"] == status["final_val885"]["metrics_pct"]
            pred = read_json(pred_path)
            assert pred and {p["image_id"] for p in pred} <= all_ids and {p["category_id"] for p in pred} <= set(names)
            preds[arm, seed], endpoints[arm, seed] = pred, status["final_val885"]
            run_inputs[arm][seed] = {
                "predictions": audit_file(pred_path), "status": audit_file(status_path),
                "raw_checkpoint_sha256_from_status": status["raw_ckpt_sha256"],
                "n_images_with_detections": len({p["image_id"] for p in pred}),
            }

    results = {}
    max_diff = 0.0
    for kind, group in groups.items():
        results[kind] = {}
        for key, (ids, cat_ids) in group.items():
            scores = {arm: {m: [] for m in METRICS} for arm in ARMS}
            for arm in ARMS:
                for seed in SEEDS:
                    metrics = coco_eval_full(gt, preds[arm, seed], img_ids=sorted(ids), cat_ids=cat_ids)
                    endpoint = endpoints[arm, seed]
                    for m in METRICS:
                        value = metrics[m] * 100
                        assert 0 <= value <= 100
                        scores[arm][m].append(value)
                        if kind == "global":
                            max_diff = max(max_diff, abs(value - endpoint["metrics"][m] * 100))
                            assert max_diff < 1e-8
                        if kind in ("category", "height"):
                            cached = endpoint["per_class" if kind == "category" else "by_sonar_h"][key]
                            if m in cached:
                                assert round(value, 2) == cached[m]
            deltas = {}
            for pair, (a, b) in PAIRS.items():
                deltas[pair] = {}
                for m in METRICS:
                    diffs = [x - y for x, y in zip(scores[a][m], scores[b][m], strict=True)]
                    deltas[pair][m] = {**seed_stats(diffs), "n_positive": sum(d > 1e-10 for d in diffs)}
            results[kind][key] = {
                "n_images_evaluated": len(ids), "n_gt_evaluated": sum(categories[i] in cat_ids for i in ids),
                "evaluated_classes": [names[c] for c in cat_ids],
                "n_recordings_evaluated": len({images[i]["recording"] for i in ids}),
                "scores_pct": {arm: {m: seed_stats(v) for m, v in row.items()} for arm, row in scores.items()},
                "paired_delta_pp": deltas,
            }

    result = {
        "split": "Val885", "checkpoint": "epoch 50 actual raw", "seeds_in_order": SEEDS,
        "test_content_read": False, "model_inference_run": False,
        "protocol": {"metrics": METRICS, "evaluator": "pycocotools bbox pooled, area all, maxDets=100",
                     "category": "Evaluate the named category on all 885 images, including its false positives on other classes.",
                     "recording_and_height": "Evaluate only the subset of images; average over categories with ground truth.",
                     "leave_one_recording_out": "Exclude the named recording; rerun pooled COCOeval on all remaining images.",
                     "paired_delta": "Same seed, unrounded COCO score in percentage points; sample SD across seeds."},
        "pycocotools_version": version("pycocotools"),
        "sources": {"dataset": inputs, "runs": run_inputs, "analysis_script": audit_file(Path(__file__).resolve()),
                    "evaluator_script": audit_file(ROOT / "tools/baselines/da_cmold_geom.py")},
        "global_validation": {"n_endpoints": 9, "n_metrics": 5, "max_abs_error_pp_vs_status": max_diff},
        "recording_composition": composition, "groups": results,
    }
    with NamedTemporaryFile("w", encoding="utf-8", dir=RUN, delete=False) as temp:
        json.dump(result, temp, ensure_ascii=False, indent=2, allow_nan=False)
        temp.write("\n")
    Path(temp.name).replace(OUTPUT)
    print(OUTPUT, flush=True)


def plot_recordings():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    records = sorted(data["groups"]["recording"])
    seeds = data["seeds_in_order"]
    labels = {"100lbs_aircraft_bomb": "炸弹", "mortar_shell": "迫击炮弹", "incindiary_grenade": "燃烧弹"}
    panels = [
        ("polar2_minus_iso", "mAP", "Polar2 − ISO", 10),
        ("warm_minus_polar2", "AP85", "Polar2 加入 Path A", 40),
    ]
    colors = LinearSegmentedColormap.from_list("paired_ap", ["#8e361d", "#fefbf6", "#1e6180"])
    plt.rcParams.update({"font.family": ["DejaVu Sans", "Droid Sans Fallback", "Noto Sans CJK SC"],
                         "axes.unicode_minus": True})
    fig = plt.figure(figsize=(12.2, 7.6), facecolor="white")
    grid = fig.add_gridspec(2, 3, width_ratios=(2.6, 2.1, 2.1), height_ratios=(12, 0.23),
                            left=0.04, right=0.98, top=0.81, bottom=0.09, hspace=0.18, wspace=0.12)
    fig.text(0.04, 0.94, "Val885 逐录音配对差值", fontsize=23, fontweight="bold", va="center")
    fig.text(0.04, 0.885, "同一录音、同一 seed，差值单位为百分点（pp）", fontsize=12, color="#454c52")

    label_ax = fig.add_subplot(grid[0, 0])
    label_ax.set_ylim(len(records) - 0.5, -0.5)
    label_ax.set_axis_off()
    for x, title in [(0, "录音"), (0.62, "类别"), (0.88, "高度")]:
        label_ax.text(x, 1.025, title, transform=label_ax.transAxes, fontsize=12, fontweight="bold")
    for row, rec in enumerate(records):
        composition, = data["recording_composition"][rec]
        columns = [(0, rec, "DejaVu Sans Mono"), (0.62, labels[composition["category"]], plt.rcParams["font.family"]),
                   (0.88, f"H{composition['height']}", "DejaVu Sans")]
        for x, text, font in columns:
            label_ax.text(x, row, text, transform=label_ax.get_yaxis_transform(),
                          va="center", fontsize=11.5, fontfamily=font)
        if row and data["recording_composition"][records[row - 1]][0]["category"] != composition["category"]:
            label_ax.axhline(row - 0.5, color="#dce2e6", linewidth=1)

    for col, (pair, metric, title, bound) in enumerate(panels, start=1):
        ax = fig.add_subplot(grid[0, col])
        matrix = [data["groups"]["recording"][r]["paired_delta_pp"][pair][metric]["by_seed"] for r in records]
        assert max(abs(x) for row in matrix for x in row) <= bound
        norm = Normalize(-bound, bound)
        im = ax.imshow(matrix, cmap=colors, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_title(f"{title}   ·   Δ{metric}", fontsize=13.5, fontweight="bold", pad=12)
        ax.set_xticks(range(len(seeds)), labels=[f"seed {s}" for s in seeds], fontsize=11.5)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=5)
        ax.set_yticks([])
        ax.set_xticks([i - 0.5 for i in range(1, len(seeds))], minor=True)
        ax.set_yticks([i - 0.5 for i in range(1, len(records))], minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="white", linewidth=1.4)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for row, values in enumerate(matrix):
            for idx, value in enumerate(values):
                r, g, b, _ = colors(norm(value))
                brightness = 0.2126 * r + 0.7152 * g + 0.0722 * b
                text = f"{value:+.2f}".replace("-", "−")
                ax.text(idx, row, text, color="white" if brightness < 0.50 else "#162228",
                        ha="center", va="center", fontsize=12, fontweight="medium")
        cax = fig.add_subplot(grid[1, col])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal",
                          ticks=[-bound, -bound / 2, 0, bound / 2, bound])
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=2, labelsize=10)
        cb.set_label(f"Δ{metric} (pp)", fontsize=11, labelpad=2)
    fig.savefig(FIGURE, dpi=150, metadata={"Description": "G1 Val885 recording-wise paired differences."})
    plt.close(fig)
    print(FIGURE, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Render the two-panel heatmap from the existing JSON.")
    if parser.parse_args().plot:
        plot_recordings()
    else:
        main()
