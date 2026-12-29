"""Frozen phase-0 image-quality switch on native RGBS2K Val210 RGB images."""
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

import uxo

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SOURCE = ROOT / "tools/analysis/run_da_cmold_phase0.py"
FIELDS = ("avg_grad", "rms_contrast")


def phase0_reference():
    # The owning module also imports detector training dependencies. Execute its
    # pure IQM function in isolation, retaining the exact archived expressions.
    code = SOURCE.read_text(encoding="utf-8")
    functions = [n for n in ast.parse(code).body
                 if isinstance(n, ast.FunctionDef) and n.name == "compute_iqm"]
    assert len(functions) == 1
    namespace = {"cv2": cv2, "np": np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["compute_iqm"]


def quality(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return {"avg_grad": float(np.mean(np.hypot(gx, gy))), "rms_contrast": float(gray.std())}


def main():
    cv2.setNumThreads(1)
    st4_path = OUT / "stage4.json"
    stage4 = json.loads(st4_path.read_bytes())
    frame_path = OUT / "stage4-frames.json"
    assert uxo.digest(frame_path) == stage4["input_sha256"]["stage4_frames"]
    frames = json.loads(frame_path.read_bytes())
    st1_path = OUT / "stage1.json"
    train_p05 = json.loads(st1_path.read_bytes())["quality_p05_train2655"]
    recorded = stage4["frozen_prediction_and_gt_sources"]
    membership_path = ROOT / recorded["membership_freeze"]["path"]
    gt_path = ROOT / recorded["camera_gt"]["path"]
    assert uxo.digest(membership_path) == recorded["membership_freeze"]["sha256"]
    assert uxo.digest(gt_path) == recorded["camera_gt"]["sha256"]
    freeze = json.loads(membership_path.read_bytes())
    samples = sorted(freeze["membership"]["val"])
    camera = uxo.coco_index(json.loads(gt_path.read_bytes()))
    assert len(samples) == len(set(samples)) == 210 and set(samples) == camera.keys()
    assert all(set(rows) == set(samples) for rows in frames.values())
    manifest_path = gt_path.parent / "files-sha256.json"
    ledger = json.loads(manifest_path.read_bytes())
    reference = phase0_reference()
    native_sizes, decisions, matched = Counter(), Counter(), []
    image_data = {}
    for i, sample in enumerate(samples):
        im, _ = camera[sample]
        record = freeze["candidates"][sample]["camera"]
        assert im["file_name"] == record["file_name"] == f"camera/{sample}.png"
        image_file = gt_path.parent / record["file_name"]
        raw = image_file.read_bytes()
        file_hash = sha256(raw).hexdigest()
        assert file_hash == record["bytes_sha256"] == ledger[record["file_name"]]
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        w, h = im["width"], im["height"]
        assert bgr.shape == (h,w,3) and bgr.dtype == np.uint8 and record["mask_size"] == [w,h]
        pixel_hash = sha256(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()).hexdigest()
        assert pixel_hash == record["pixels_sha256"]
        numbers = quality(bgr)
        if i in (0, len(samples)//2, len(samples)-1):
            source_readout = reference(bgr)
            assert all(numbers[k] == source_readout[k] for k in FIELDS)
            matched.append(sample)
        use_camera = all(numbers[k] >= train_p05[k] for k in FIELDS)
        route = "camera" if use_camera else "sonar"
        decisions[route] += 1
        native_sizes[f"{w}x{h}"] += 1
        image_data[sample] = {**numbers, "view":route, "bytes_sha256":file_hash,
                              "native_rgb_sha256":pixel_hash, "width":w, "height":h}

    results = {}
    for seed, rows in frames.items():
        totals = Counter({"tp":0, "fn":0, "fp":0})
        comparators = ("camera", "sonar", "fewest", "uxo_transfer")
        paired = {arm: Counter() for arm in comparators}
        for sample in samples:
            arms = rows[sample]["arms"]
            view = image_data[sample]["view"]
            selected = arms[view]
            totals["tp"] += int(selected["hit"])
            totals["fn"] += int(not selected["hit"])
            totals["fp"] += selected["fp"]
            # Each comparator also delivered an unmodified full native list.
            # Reuse stage-4's GT-linked and native-background FP associations.
            changes = {arm:selected["vs_"+arms[arm]["view"]] for arm in comparators}
            image_data[sample][seed] = {"hit":selected["hit"],"fp":selected["fp"],"vs":changes}
            for arm, delta in changes.items():
                paired[arm].update(delta)
        original = stage4["results"][seed]["pooled"]
        assert totals["tp"] + totals["fn"] == 210
        for arm, delta in paired.items():
            assert totals["tp"] - original[arm]["tp"] == delta["g"] - delta["l"]
            assert totals["fp"] - original[arm]["fp"] == delta["fp_added"] - delta["fp_removed"]
        results[seed] = {**totals, "versus":paired}

    summary = {field: {
        "min":min(v[field] for v in image_data.values()),
        "median":float(np.median([v[field] for v in image_data.values()])),
        "max":max(v[field] for v in image_data.values()),
        "below_frozen_p05":sum(v[field]<train_p05[field] for v in image_data.values())}
        for field in FIELDS}
    uxo.save(OUT/"stage4-quality.json", {
        "phase":"4, supplemental predeclared scene-quality control",
        "source_sha256":{p.relative_to(ROOT).as_posix():uxo.digest(p)
                         for p in (frame_path,st4_path,st1_path,SOURCE,gt_path,membership_path,
                                   manifest_path,Path(__file__))},
        "opencv":cv2.__version__, "numpy":np.__version__, "image_count":len(samples),
        "verified_encoded_and_decoded_images":len(samples),"native_sizes":native_sizes,
        "exact_quality_parity_with_phase0_reference":matched, "train2655_p05":train_p05,
        "iqm":summary,"selected_view":{k:decisions[k] for k in ("camera","sonar")},
        "scale_note":"Native decoder resolution, Sobel over original pixels, no resizing or target calibration.",
        "methods":results, "by_sample":image_data,
    })
    print(dict(decisions), json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
