"""One-shot Test885 scoring for the completed DA-CMOLD phase-2.7 models.

Protocol: experiment/plans/da-cmold-phase27-test885.md.  Inference only: no training,
no weight or config change.  Each seed scores two arms on the frozen 6:2:2 Test885
(885 images / 885 boxes / 13 recordings) at d0 only:

  b0    frozen pure-sonar B0(s)                      (50 epochs, 16,600 updates)
  lite  DA-CMOLD-Lite = frozen B0(s) + frozen Bcam-deg + DQE-v2 + BayesianLogOddsGate

Val885 d0 is replayed first with the same inference functions and must reproduce the
recorded readings, which proves the loaded weights are the registered ones.  The score
is written once into runs/da-cmold-phase27/seed-{s}/test885/ and never recomputed; it
is recorded, never used to select a method or to decide whether to keep training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from pycocotools.coco import COCO
from torch.utils.data import DataLoader

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
ORIG_REPO = Path("/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill")
DATA_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
OUT_ROOT = ROOT / "runs/da-cmold-phase27"
PLAN = ROOT / "experiment/plans/da-cmold-phase27-test885.md"

sys.path.insert(0, str(ORIG_REPO))
sys.path.insert(0, str(ROOT / "tools/baselines"))
sys.path.insert(0, str(ROOT / "tools/analysis"))

from da_cmold_models import SingleStreamYOLOX  # noqa: E402
from da_cmold_phase2 import verify_frozen_ckpt  # noqa: E402
from da_cmold_phase25 import PairedPhase25Dataset, collate_p25  # noqa: E402
from da_cmold_phase27 import BCAM_DEG_CKPT, DACMOLDLiteModel, resolve_b0_paths  # noqa: E402
from run_da_cmold_phase1 import (  # noqa: E402
    CLASS_NAMES,
    FIELDS,
    coco_eval,
    evaluate_single_stream,
    file_sha256,
    load_paired_records,
    preds_to_coco,
    read_json,
    write_json,
)

FREEZE_SHA256 = "a5c24647cffc5679ca00970dacd088b1adc254083c95ca84cadd97a30b439476"
SONAR_TEST_COCO_SHA256 = "52e3c4b49048ca515c3c3b3c49f5a9edd5524d198b264162ea7dcae9024cca97"
TEST_ROWS = 885
TEST_RECORDINGS = 13
VAL_TOL = 1e-3
LEVEL = "d0"


# ---------------------------------------------------------------------------
# Split verification
# ---------------------------------------------------------------------------


def build_records(role: str) -> List[Dict[str, Any]]:
    """Same schema and body as run_da_cmold_phase1.load_paired_records, for any 6:2:2 role."""
    cam_coco = read_json(DATA_DIR / f"camera_{role}_coco.json")
    son_coco = read_json(DATA_DIR / f"sonar_{role}_coco.json")
    cam_ann = {a["image_id"]: a for a in cam_coco["annotations"]}
    son_ann = {a["image_id"]: a for a in son_coco["annotations"]}
    cam_by_id = {im["id"]: im for im in cam_coco["images"]}
    son_by_id = {im["id"]: im for im in son_coco["images"]}

    records: List[Dict[str, Any]] = []
    for im in son_coco["images"]:
        iid = im["id"]
        cim = cam_by_id[iid]
        assert cim["sample"] == im["sample"], f"sample mismatch on id={iid}"
        sa = son_ann[iid]
        ca = cam_ann[iid]
        assert sa["category_id"] == ca["category_id"]
        records.append({
            "image_id": iid,
            "sample_id": im["sample"],
            "recording": im["recording"],
            "scene": im.get("scene", ""),
            "category_id": int(sa["category_id"]),
            "label": int(sa["category_id"]) - 1,
            "sonar_path": str(DATA_DIR / im["file_name"]),
            "camera_path": str(DATA_DIR / cim["file_name"]),
            "sonar_hw": (int(im["height"]), int(im["width"])),
            "camera_hw": (int(cim["height"]), int(cim["width"])),
            "sonar_bbox_xywh": [float(v) for v in sa["bbox"]],
            "camera_bbox_xywh": [float(v) for v in ca["bbox"]],
        })
    return records


def assert_loader_equivalent() -> None:
    """The test records must be built exactly like the frozen phase-1 loader builds val."""
    assert build_records("val") == load_paired_records("val"), "record loader diverged from phase 1"


def verify_split(role: str) -> Dict[str, Any]:
    freeze_path = DATA_DIR / "freeze.json"
    assert file_sha256(freeze_path) == FREEZE_SHA256, "6:2:2 freeze.json is not the frozen copy"
    freeze = read_json(freeze_path)
    manifest = freeze["manifest_sha256"]
    checked = {}
    for name in (f"camera_{role}_coco.json", f"sonar_{role}_coco.json", f"{role}.txt"):
        digest = file_sha256(DATA_DIR / name)
        assert digest == manifest[name], f"{name} does not match the frozen manifest"
        checked[name] = digest

    spec = freeze["roles"][role]
    son_coco = read_json(DATA_DIR / f"sonar_{role}_coco.json")
    cam_coco = read_json(DATA_DIR / f"camera_{role}_coco.json")
    assert len(son_coco["images"]) == len(son_coco["annotations"]) == spec["pairs"]
    assert len(cam_coco["images"]) == len(cam_coco["annotations"]) == spec["pairs"]
    assert len({im["recording"] for im in son_coco["images"]}) == spec["recordings"]
    names = {c["id"]: c["name"] for c in son_coco["categories"]}
    counts = {names[c["id"]]: 0 for c in son_coco["categories"]}
    for ann in son_coco["annotations"]:
        counts[names[ann["category_id"]]] += 1
    assert counts == spec["classes"], (counts, spec["classes"])
    return {
        "pairs": spec["pairs"],
        "recordings": spec["recordings"],
        "classes": counts,
        "manifest_sha256": checked,
        "freeze_sha256": FREEZE_SHA256,
    }


def split_keys(role: str) -> Tuple[set, set]:
    coco = read_json(DATA_DIR / f"sonar_{role}_coco.json")
    return (
        {im["sample"] for im in coco["images"]},
        {im["recording"] for im in coco["images"]},
    )


def assert_disjoint() -> Dict[str, int]:
    test_samples, test_recs = split_keys("test")
    for role in ("train", "val"):
        samples, recs = split_keys(role)
        assert not (test_samples & samples), f"test shares samples with {role}"
        assert not (test_recs & recs), f"test shares recordings with {role}"
    assert len(test_samples) == TEST_ROWS and len(test_recs) == TEST_RECORDINGS
    return {"test_samples": len(test_samples), "test_recordings": len(test_recs)}


def assert_files_exist(records: Sequence[Dict[str, Any]]) -> None:
    for rec in records:
        assert Path(rec["sonar_path"]).is_file(), rec["sonar_path"]
        assert Path(rec["camera_path"]).is_file(), rec["camera_path"]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def load_state(path: Path) -> Dict[str, Any]:
    return torch.load(str(path), map_location="cpu", weights_only=True)["state_dict"]


def load_b0(seed: int, device: torch.device) -> Tuple[SingleStreamYOLOX, Dict[str, Any], Path]:
    ckpt, status_path, _, sha = resolve_b0_paths(seed)
    status = read_json(status_path)
    assert status["raw_sha256"] == sha and status["seed"] == seed
    assert (status["modality"], status["epochs"], status["updates"]) == ("sonar", 50, 16600)
    model = SingleStreamYOLOX(num_classes=3)
    model.load_state_dict(load_state(ckpt), strict=True)
    return model.to(device).eval(), status, ckpt


def load_lite(seed: int, device: torch.device) -> Tuple[DACMOLDLiteModel, Dict[str, Any], Path]:
    b0_ckpt, _, _, b0_sha = resolve_b0_paths(seed)
    status = read_json(OUT_ROOT / f"seed-{seed}/b0-gatecls/status.json")
    raw = Path(status["raw_ckpt"])
    assert (status["arm"], status["seed"], status["epochs"], status["updates"]) == ("b0-gatecls", seed, 20, 6640)
    assert file_sha256(raw) == status["raw_sha256"], "Lite weights are not the registered ones"
    assert status["b0_sha256"] == b0_sha, "Lite was trained on a different B0"
    assert verify_frozen_ckpt(BCAM_DEG_CKPT) == status["bcam_deg_sha256"]

    model = DACMOLDLiteModel(num_classes=3, beta_min=0.20, beta_max=1.50, beta_init=0.85)
    model.sonar.load_state_dict(load_state(b0_ckpt), strict=True)
    model.camera.load_state_dict(load_state(BCAM_DEG_CKPT), strict=True)
    saved = load_state(raw)
    model.load_state_dict(saved, strict=True)
    frozen = load_state(b0_ckpt)
    for key, tensor in frozen.items():
        assert torch.equal(saved[f"sonar.{key}"], tensor), f"frozen B0 drifted at {key}"
    return model.to(device).eval(), status, raw


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


@torch.no_grad()
def infer_lite(
    model: DACMOLDLiteModel,
    records: Sequence[Dict[str, Any]],
    son_coco: COCO,
    device: torch.device,
) -> Tuple[Dict[str, float], List[Dict[str, Any]], List[float]]:
    """Same dataset, batch size and loop as da_cmold_phase27.evaluate_lite_levels."""
    model.eval()
    ds = PairedPhase25Dataset(list(records), train=False, fixed_level=LEVEL, return_d0_pair=False)
    assert len(ds) == len(records)
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_p25)
    preds: List[Dict[str, Any]] = []
    gates: List[float] = []
    for batch in dl:
        outs, gate = model.predict(
            batch["son_imgs"].to(device, non_blocking=True),
            batch["cam_imgs"].to(device, non_blocking=True),
            batch["iqm_vecs"].to(device, non_blocking=True),
            batch["cam_valid_hw"],
            batch["son_metas"],
            camera_valid=batch["cam_valid"].to(device, non_blocking=True),
            rescale=True,
        )
        preds.extend(preds_to_coco(outs, [m["image_id"] for m in batch["son_metas"]]))
        gates.extend(gate.detach().cpu().tolist())
    return coco_eval(son_coco, preds), preds, gates


def assert_predictions(preds: Sequence[Dict[str, Any]], expected_ids: set, count: int) -> None:
    seen = {p["image_id"] for p in preds}
    assert seen <= expected_ids, "prediction on an image outside the split"
    assert len(seen) <= count
    for p in preds:
        assert 1 <= p["category_id"] <= 3, p
        assert 0.0 <= p["score"] <= 1.0, p
        assert all(np.isfinite(v) for v in p["bbox"]) and p["bbox"][2] >= 0.0 and p["bbox"][3] >= 0.0, p
    per_image: Dict[int, int] = {}
    for p in preds:
        per_image[p["image_id"]] = per_image.get(p["image_id"], 0) + 1
    assert max(per_image.values(), default=0) <= 100


def sub_coco(gt_coco: COCO, image_ids: Sequence[int]) -> COCO:
    keep = set(image_ids)
    sub = COCO()
    sub.dataset = {
        "images": [im for im in gt_coco.dataset["images"] if im["id"] in keep],
        "annotations": [a for a in gt_coco.dataset["annotations"] if a["image_id"] in keep],
        "categories": gt_coco.dataset["categories"],
    }
    sub.createIndex()
    return sub


def full_metrics(
    gt_coco: COCO,
    preds: Sequence[Dict[str, Any]],
    records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    pooled = coco_eval(gt_coco, list(preds))
    per_class = {name: coco_eval(gt_coco, list(preds), cat_ids=[i + 1]) for i, name in enumerate(CLASS_NAMES)}
    by_recording: Dict[str, set] = {}
    for rec in records:
        by_recording.setdefault(rec["recording"], set()).add(rec["image_id"])
    per_recording = {}
    for name in sorted(by_recording):
        ids = by_recording[name]
        sub_preds = [p for p in preds if p["image_id"] in ids]
        m = coco_eval(sub_coco(gt_coco, sorted(ids)), sub_preds)
        per_recording[name] = {
            "images": len(ids),
            "gt": len(sub_coco(gt_coco, sorted(ids)).dataset["annotations"]),
            "mAP": m["mAP"],
            "AP50": m["AP50"],
            "AP75": m["AP75"],
        }
    return {
        "counts": {
            "images": len(gt_coco.dataset["images"]),
            "gt": len(gt_coco.dataset["annotations"]),
            "predictions": len(preds),
            "images_with_predictions": len({p["image_id"] for p in preds}),
        },
        "pooled": pooled,
        "per_class": per_class,
        "per_recording": per_recording,
    }


def assert_replay(replayed: Dict[str, float], recorded: Dict[str, Any], label: str) -> Dict[str, float]:
    deltas = {key: float(replayed[key]) - float(recorded[key]) for key in FIELDS}
    worst = max(abs(v) for v in deltas.values())
    assert worst < VAL_TOL, f"{label} Val885 replay does not match the record: {deltas}"
    return deltas


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="verify splits, weights and the Val885 replay without running any Test885 inference",
    )
    args = parser.parse_args()
    seed = args.seed

    out_dir = OUT_ROOT / f"seed-{seed}" / "test885"
    assert not out_dir.exists(), f"{out_dir} already exists: a recorded test score is never recomputed or overwritten"

    device = torch.device("cuda")
    assert_loader_equivalent()
    test_info = verify_split("test")
    val_info = verify_split("val")
    disjoint = assert_disjoint()

    test_recs = build_records("test")
    val_recs = load_paired_records("val")
    assert len(test_recs) == TEST_ROWS and len(val_recs) == val_info["pairs"]
    assert_files_exist(test_recs)

    test_coco = COCO(str(DATA_DIR / "sonar_test_coco.json"))
    val_coco = COCO(str(DATA_DIR / "sonar_val_coco.json"))
    test_ids = {im["id"] for im in test_coco.dataset["images"]}
    val_ids = {im["id"] for im in val_coco.dataset["images"]}
    assert len(test_ids) == TEST_ROWS and len(val_ids) == val_info["pairs"]

    b0, b0_status, b0_ckpt = load_b0(seed, device)
    lite, lite_status, lite_raw = load_lite(seed, device)

    print(f"[seed {seed}] Val885 d0 replay ...", flush=True)
    b0_val, b0_val_preds = evaluate_single_stream(b0, val_recs, val_coco, modality="sonar", level=LEVEL, device=device)
    b0_val_deltas = assert_replay(b0_val, b0_status["val_history"]["50"]["d0"], "B0")
    lite_val, lite_val_preds, lite_val_gates = infer_lite(lite, val_recs, val_coco, device)
    recorded_lite = lite_status["final_val885"]["levels"][LEVEL]
    lite_val_deltas = assert_replay(lite_val, recorded_lite, "DA-CMOLD-Lite")
    gate_val_delta = float(np.mean(lite_val_gates)) - float(recorded_lite["gate_mean"])
    assert abs(gate_val_delta) < VAL_TOL, f"Lite gate replay drifted: {gate_val_delta}"
    assert_predictions(b0_val_preds, val_ids, len(val_ids))
    assert_predictions(lite_val_preds, val_ids, len(val_ids))
    val_check = full_metrics(val_coco, lite_val_preds, val_recs)
    assert val_check["counts"]["images"] == len(val_ids) and len(val_check["per_recording"]) == val_info["recordings"]
    print(
        f"[seed {seed}] replay ok | B0 mAP={b0_val['mAP']*100:.2f}% "
        f"| Lite mAP={lite_val['mAP']*100:.2f}% g_eff={np.mean(lite_val_gates):.4f}",
        flush=True,
    )
    if args.dry_run:
        print(f"[seed {seed}] dry run ok: no Test885 image was read", flush=True)
        return

    print(f"[seed {seed}] Test885 d0 inference (once) ...", flush=True)
    b0_test, b0_test_preds = evaluate_single_stream(b0, test_recs, test_coco, modality="sonar", level=LEVEL, device=device)
    assert_predictions(b0_test_preds, test_ids, TEST_ROWS)
    lite_test, lite_test_preds, lite_test_gates = infer_lite(lite, test_recs, test_coco, device)
    assert_predictions(lite_test_preds, test_ids, TEST_ROWS)

    b0_metrics = full_metrics(test_coco, b0_test_preds, test_recs)
    lite_metrics = full_metrics(test_coco, lite_test_preds, test_recs)
    gates = np.asarray(lite_test_gates, dtype=np.float64)
    lite_metrics["gate"] = {
        "mean": float(gates.mean()),
        "std": float(gates.std()),
        "max": float(gates.max()),
        "active_frames": int((gates > 0.0).sum()),
        "frames": int(gates.size),
    }

    assert not out_dir.exists(), f"{out_dir} appeared during the run: refusing to overwrite"
    for arm, metrics, preds in (("b0", b0_metrics, b0_test_preds), ("lite", lite_metrics, lite_test_preds)):
        arm_dir = out_dir / arm
        arm_dir.mkdir(parents=True)
        write_json(arm_dir / "predictions.json", preds)
        write_json(arm_dir / "metrics.json", metrics)

    completion = {
        "seed": seed,
        "arms": ["b0", "lite"],
        "protocol": "Train2655/Val885 selection, frozen 6:2:2 Test885, d0 only, one inference per image",
        "level": LEVEL,
        "gpu": torch.cuda.get_device_name(0),
        "split": {"test": test_info, "val": val_info, "disjoint": disjoint},
        "weights": {
            "b0_ckpt": str(b0_ckpt),
            "b0_sha256": b0_status["raw_sha256"],
            "bcam_deg_sha256": lite_status["bcam_deg_sha256"],
            "lite_ckpt": str(lite_raw),
            "lite_sha256": lite_status["raw_sha256"],
            "lite_learned_beta": lite_status["learned_beta"],
        },
        "val885_replay": {
            "b0_recorded": b0_status["val_history"]["50"]["d0"],
            "b0_deltas": b0_val_deltas,
            "lite_recorded": {k: recorded_lite[k] for k in FIELDS},
            "lite_deltas": lite_val_deltas,
            "lite_gate_delta": gate_val_delta,
            "tolerance": VAL_TOL,
        },
        "test885": {
            "b0_pooled": b0_metrics["pooled"],
            "lite_pooled": lite_metrics["pooled"],
            "lite_minus_b0": {
                key: lite_metrics["pooled"][key] - b0_metrics["pooled"][key] for key in ("mAP", "AP50", "AP75")
            },
            "lite_gate": lite_metrics["gate"],
        },
        "file_sha256": {
            "b0_predictions": file_sha256(out_dir / "b0/predictions.json"),
            "b0_metrics": file_sha256(out_dir / "b0/metrics.json"),
            "lite_predictions": file_sha256(out_dir / "lite/predictions.json"),
            "lite_metrics": file_sha256(out_dir / "lite/metrics.json"),
        },
        "plan_sha256": file_sha256(PLAN),
        "evaluator_sha256": file_sha256(Path(__file__)),
        "test_content_read": True,
        "viewed": "Test885 was scored once after training completed; the score is recorded and not used for selection",
        "annotation_lineage": "Test885 and Train2655/Val885 share the original 6:2:2 annotations; not comparable with the 2,077 lineage",
    }
    write_json(out_dir / "completion.json", completion)
    print(
        json.dumps(
            {
                "seed": seed,
                "b0": {k: round(100 * b0_metrics["pooled"][k], 2) for k in ("mAP", "AP50", "AP75")},
                "lite": {k: round(100 * lite_metrics["pooled"][k], 2) for k in ("mAP", "AP50", "AP75")},
                "lite_gate_mean": round(lite_metrics["gate"]["mean"], 4),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
