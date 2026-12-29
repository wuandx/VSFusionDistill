"""Frozen WSL execution of the C²KD arms on the UXO sonar-regime split."""
import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
REPARTITION = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition"
SPLIT = REPARTITION / "recording-pairs-sonar-regime-20261212"
SOURCE = REPARTITION / "recording-pairs-6-2-2"
COCO = ROOT / "runs/recording-repartition-5890/assets/yolox_s_coco.pth"
RUN = ROOT / "runs/uxo-c2kd-sonar-regime"
CLASSES = ("100lbs_aircraft_bomb", "mortar_shell", "incindiary_grenade")
SEEDS = (11, 23, 37)
ARMS = ("A0", "M1", "M3")
JOBS = {"teacher": ("A0", 0), **{
    f"{arm.lower()}-s{seed}": (arm, seed) for seed in SEEDS for arm in ARMS
}}
SIZE, EPOCHS, BATCH, LR = 640, 50, 8, .00125
TEACHER = RUN / "teacher/optical.pt"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare():
    from PIL import Image
    from .evaluation import write_json
    from .train import file_sha

    index = {}
    source_hashes = {}
    modality_keys = {"sonar": "sonar", "camera": "optical"}
    for role in ("train", "val"):
        for modality, view in modality_keys.items():
            path = SOURCE / f"{modality}_{role}_coco.json"
            source_hashes[path.name] = file_sha(path)
            data = read(path)
            if tuple((c["id"], c["name"]) for c in data["categories"]) != tuple(enumerate(CLASSES, 1)):
                raise ValueError(f"class mapping mismatch in {path.name}")
            annotations = defaultdict(list)
            for annotation in data["annotations"]:
                annotations[annotation["image_id"]].append(annotation)
            for image in data["images"]:
                key = view, image["sample"]
                if key in index:
                    raise ValueError(f"duplicate source sample {key}")
                index[key] = role, image, annotations[image["id"]]

    bundle = {}
    evidence = {}
    hashes = {}
    folder = RUN / "data"
    for role, expected_size, expected_recordings in (("train", 1445, 17), ("val", 1531, 19)):
        source = SPLIT / f"{role}.txt"
        source_hashes[f"regime/{source.name}"] = file_sha(source)
        members = source.read_text(encoding="utf-8").split()
        rows, recording_classes, source_groups = [], {}, set()
        hashes[role] = {key: set() for key in modality_keys.values()}
        image_digest = {key: hashlib.sha256() for key in modality_keys.values()}
        if len(members) != expected_size or len(set(members)) != expected_size:
            raise ValueError(f"unexpected {role} membership")
        for sample in members:
            s_role, s_image, s_ann = index["sonar", sample]
            v_role, v_image, v_ann = index["optical", sample]
            for key in ("id", "recording", "source_group", "scene"):
                if s_image[key] != v_image[key] or v_role != s_role:
                    raise ValueError(f"published frame association mismatch: {sample}")
            if len(s_ann) != 1 or len(v_ann) != 1:
                raise ValueError(f"expected one published target annotation per view: {sample}")
            category = s_ann[0]["category_id"]
            if category != v_ann[0]["category_id"] or not 1 <= category <= len(CLASSES):
                raise ValueError(f"label mismatch: {sample}")
            recording = s_image["recording"]
            if recording_classes.setdefault(recording, category) != category:
                raise ValueError(f"recording category changed: {recording}")
            source_groups.add(s_image["source_group"])
            row = dict(sample_id=sample, recording=recording)
            for key, image, anns in (("sonar", s_image, s_ann), ("optical", v_image, v_ann)):
                path = SOURCE / image["file_name"]
                with Image.open(path) as decoded:
                    width, height = decoded.size
                x, y, w, h = anns[0]["bbox"]
                if ((width, height) != (image["width"], image["height"]) or anns[0]["iscrowd"]
                        or not (0 <= x < x+w <= width and 0 <= y < y+h <= height)):
                    raise ValueError(f"invalid source annotation or dimensions: {sample}/{key}")
                sha = file_sha(path)
                hashes[role][key].add(sha)
                image_digest[key].update(sha.encode())
                row[key] = dict(image=os.path.relpath(path, folder), objects=[
                    dict(category=CLASSES[category-1], xyxy=[x, y, x+w, y+h], pair_id=sample)])
            rows.append(row)
        if len(recording_classes) != expected_recordings:
            raise ValueError(f"unexpected {role} recording count")
        bundle[role] = rows
        evidence[role] = dict(
            size=len(rows), recordings=recording_classes, source_groups=sorted(source_groups),
            categories=dict(Counter(row["sonar"]["objects"][0]["category"] for row in rows)),
            ordered_image_sha256={key: value.hexdigest() for key, value in image_digest.items()})
    if ({r["sample_id"] for r in bundle["train"]} & {r["sample_id"] for r in bundle["val"]}
            or evidence["train"]["recordings"].keys() & evidence["val"]["recordings"].keys()
            or any(hashes["train"][key] & hashes["val"][key] for key in hashes["train"])):
        raise ValueError("Train/Val overlap")

    # The last recording in sorted order per class is the fixed, internal optical holdout.
    recordings = evidence["train"]["recordings"]
    held = {max(rec for rec, value in recordings.items() if value == c) for c in range(1, 4)}
    for row in bundle["train"]:
        key = "optical-holdout" if row["recording"] in held else "optical-train"
        bundle.setdefault(key, []).append(dict(sample_id=row["sample_id"],
                                             recording=row["recording"], sonar=row["optical"]))
    folder.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for role, rows in bundle.items():
        path = folder / f"{role}.jsonl"
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        if path.exists():
            if path.read_text(encoding="utf-8") != content:
                raise ValueError(f"frozen manifest would change: {path}")
        else:
            temp = path.with_suffix(".tmp")
            temp.write_text(content, encoding="utf-8")
            temp.replace(path)
        manifests[role] = dict(sha256=file_sha(path), pairs=len(rows))
    result = dict(split=SPLIT.name, source_hashes=source_hashes, manifests=manifests,
                  splits=evidence, optical_holdout_recordings=sorted(held),
                  shared_source_groups=sorted(set(evidence["train"]["source_groups"])
                                              & set(evidence["val"]["source_groups"])),
                  pairing="published frame mapping plus sole annotated target; no independent object ID",
                  test_read=False, coco_init_sha256=file_sha(COCO))
    freeze = folder / "freeze.json"
    if freeze.exists() and read(freeze) != result:
        raise ValueError("frozen data evidence would change")
    write_json(freeze, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def setup():
    import cv2
    import torch
    from mmengine.logging import MMLogger

    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available() or "5060 Ti" not in torch.cuda.get_device_name():
        raise RuntimeError("the designated local RTX 5060 Ti is unavailable")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("the frozen CUDA BF16 training precision is unavailable")
    # Same read-only compatibility shim as the prior UXO baseline on this GPU.
    sys.path.insert(0, str(ROOT.parent / "声呐目标检测/code/VSFusionDistill"))
    from da_cmold_models import register_mmdet
    register_mmdet()
    MMLogger.get_current_instance().setLevel(logging.WARNING)


def initialize(seed, role):
    import torch
    from .model import LitterDetector
    from .train import export_detector, file_sha

    sha = file_sha(COCO)
    if sha != read(RUN / "data/freeze.json")["coco_init_sha256"]:
        raise ValueError("COCO initialization changed")
    path = RUN / "initial" / f"{role}-s{seed}.pt"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        torch.manual_seed(seed)
        model = LitterDetector(CLASSES)
        state = torch.load(COCO, map_location="cpu", weights_only=True)["state_dict"]
        for prefix in ("backbone", "neck"):
            getattr(model, prefix).load_state_dict({k.split(".", 1)[1]: v for k, v in state.items()
                                                    if k.startswith(prefix + ".")}, strict=True)
        export_detector(model, path, dict(role=role, coco_sha256=sha, seed=seed,
                                          config=dict(input_format="bgr255")))
    return path


def run_one(name):
    from .train import Config, file_sha, fit

    setup()
    arm, seed = JOBS[name]
    role = "optical" if name == "teacher" else "sonar"
    train, val = ("optical-train", "optical-holdout") if role == "optical" else ("train", "val")
    data = RUN / "data"
    freeze = read(data / "freeze.json")
    paths = [data / f"{split}.jsonl" for split in (train, val)]
    for split, path in zip((train, val), paths, strict=True):
        if file_sha(path) != freeze["manifests"][split]["sha256"]:
            raise ValueError(f"manifest changed: {split}")
    initial = initialize(seed, role)
    output = RUN / name
    cfg = Config(arm, CLASSES, SIZE, EPOCHS, BATCH, seed, LR, input_format="bgr255",
                 flip=True, bf16=True, workers=4)
    if arm != "A0" and file_sha(TEACHER) != read(TEACHER.parent / "summary.json")["export_sha256"]:
        raise ValueError("optical teacher checkpoint changed")
    fit(cfg, *paths, output, optical=TEACHER if arm != "A0" else None, initial=initial,
        device="cuda:0", resume=output.exists(), role=role, eval_batch=4, live=True)
    if role == "sonar":
        record_comparison()


def record_comparison():
    from .evaluation import write_json

    teacher = read(TEACHER.parent / "summary.json")
    rows, deltas = [], []
    for seed in SEEDS:
        runs = {}
        for arm in ARMS:
            path = RUN / f"{arm.lower()}-s{seed}" / "summary.json"
            if not path.exists():
                continue
            record = read(path)
            metrics = record["primary"]
            if (record["config"]["seed"] != seed or record["config"]["arm"] != arm
                    or record["updates"] != 9050 or metrics["frames"] != 1531
                    or not record["reloaded"]):
                raise ValueError(f"unexpected endpoint identity: {path}")
            if arm != "A0" and record["teacher_start"] != teacher["state_sha256"]:
                raise ValueError(f"teacher identity mismatch: {path}")
            runs[arm] = record
        if len({value["initial"] for value in runs.values()}) > 1:
            raise ValueError(f"student initializations do not match for seed {seed}")
        delta = None
        if {"A0", "M3"} <= runs.keys():
            delta = runs["M3"]["primary"]["mAP"] - runs["A0"]["primary"]["mAP"]
            deltas.append(delta)
        rows.append(dict(seed=seed, m3_minus_a0=delta, endpoints={
            arm: dict(metrics=r["primary"], sha256=r["export_sha256"], updates=r["updates"],
                      initial=r["initial"]) for arm, r in runs.items()}))
    complete = len(deltas) == len(SEEDS)
    avg = mean(deltas) if complete else None
    positive = sum(x > 0 for x in deltas) if complete else None
    write_json(RUN / "comparison.json", dict(
        primary="pooled Val1531 bbox mAP@[.5:.95]", teacher_internal_holdout=teacher["primary"],
        seeds=rows, completed=sum(len(row["endpoints"]) for row in rows), mean_delta=avg,
        positive_seeds=positive, confirmation_gate=(avg >= .01 and positive >= 2) if complete else None))


def preflight():
    import torch
    from .data import LitterPairs
    from .evaluation import load_detector, write_json
    from .model import make_optimizer, objective

    setup()
    student, _ = load_detector(initialize(SEEDS[0], "sonar"), "cuda:0")
    camera, _ = load_detector(initialize(0, "optical"), "cuda:0")
    student.bf16 = camera.bf16 = True
    dataset = LitterPairs(RUN / "data/train.jsonl", CLASSES, SIZE, input_format="bgr255")
    ids = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(SEEDS[0]))
    batch = [dataset[i] for i in ids[:BATCH].tolist()]
    opt = make_optimizer(student, camera, lr=LR)
    torch.cuda.reset_peak_memory_stats()
    loss, _, stats = objective("M3", student, camera, batch, .5)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        list(student.parameters()) + list(camera.parameters()), 35., error_if_nonfinite=True)
    opt.step()
    if not torch.isfinite(loss) or not stats["paired"] or float(norm) <= 0:
        raise RuntimeError("real-data CUDA probe failed")
    peak = torch.cuda.max_memory_reserved()
    del loss, opt, camera
    student.eval().predict(batch[0].sonar.image.unsqueeze(0).cuda(), score_thr=0.)
    write_json(RUN / "preflight.json", dict(gpu=torch.cuda.get_device_name(), probe_only=True,
               batch=BATCH, precision="bf16", peak_reserved_mib=peak / 2**20,
               loss=float(stats["det_s"] + stats["det_v"] + stats["weighted_kd"]), **stats))


def queue():
    from .evaluation import write_json

    with (RUN / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in JOBS:
            folder = RUN / name
            if (folder / "summary.json").exists():
                continue
            status = dict(state="running", active=name, pid=os.getpid(), observed_at=time.time())
            write_json(RUN / "queue.json", status)
            with (RUN / f"{name}.log").open("a", encoding="utf-8") as log:
                print(f"\n{time.strftime('%FT%T%z')} {name} started", file=log, flush=True)
                command = [sys.executable, "-B", "-u", "-m", __spec__.name, "run-one", name]
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
            if result.returncode:
                write_json(RUN / "queue.json", dict(status, state="failed", exit_code=result.returncode,
                                                   observed_at=time.time()))
                raise SystemExit(result.returncode)
        write_json(RUN / "queue.json", dict(state="completed", active=None, observed_at=time.time()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    commands.add_parser("preflight")
    commands.add_parser("queue")
    one = commands.add_parser("run-one")
    one.add_argument("name", choices=JOBS)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "preflight":
        preflight()
    elif args.command == "queue":
        queue()
    else:
        run_one(args.name)


if __name__ == "__main__":
    main()
