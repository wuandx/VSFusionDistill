"""Stage two of the preregistered nested sonar-label budget experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "experiment/archive/sonar-human-pseudo-kd/core210"
STUDENT_CFG = ARCHIVE / "evidence/core210/config.py"
VAL_GT = ROOT / "experiment/archive/cmold-single-loss/factorial/val725-coco.json"
TEACHER = Path("/home/ty/workspace/data/cmold-native-one-step/teacher")
TEACHER_SHA = "29f5427ade829851a0536f68f4cd87abd89d5b76818d34e50560c2ff96b4d2eb"
VAL_SHA = "9c9e0dad6d1dc3ed1a776cee98e46560d98f223d5ba1f5f4a33f1ab7e694b1b7"
STEPS = 550
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path[:0] = [str(ARCHIVE), str(ROOT / "tools/baselines"),
                str(ROOT.parent / "声呐目标检测/code/VSFusionDistill")]

import run as core_runtime
import cv2
import torch
from mmengine.config import Config
from mmengine.dataset import Compose, pseudo_collate
from mmengine.optim import build_optim_wrapper
from mmengine.runner import set_random_seed
from mmengine.utils import import_modules_from_strings
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
from torch.utils.data import DataLoader

from rank_kd_runtime import cmold_responses, RankKDHook
from scene_stratified_camera_runtime import SceneStratifiedLearningRateHook


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    os.replace(tmp, path)


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def signed(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def by_id(path):
    rows = read(path)
    lookup = {r["sample_id"]: r for r in rows}
    assert len(lookup) == len(rows)
    return lookup


def make_schedule(core_ids, unused_ids, seed):
    def cycle(ids, salt):
        rng = random.Random(f"core-budget-shuffle/{seed}/{salt}")
        while True:
            order = sorted(ids)
            rng.shuffle(order)
            yield from order
    core, unused = cycle(core_ids, "core"), cycle(unused_ids, "unused")
    return [[next(core) for _ in range(4)] + [next(unused) for _ in range(4)] for _ in range(STEPS)]


class FrameDataset:
    def __init__(self, records, labels, sonar_cfg, teacher_cfg=None):
        self.records, self.labels = records, labels
        self.sonar = Compose(sonar_cfg.train_dataloader.dataset.pipeline)
        self.camera = Compose(teacher_cfg.train_dataloader.dataset.pipeline) if teacher_cfg else None

    def frame(self, side, rec, label):
        pipe = self.sonar if side == "sonar" else self.camera
        sample = rec["sample_id"]
        path = ROOT / rec[f"fp_{side}"]
        box, cls = ([label["bbox"]], [label["category_id"] - 1]) if label else ([], [])
        row = dict(sample_id=sample, **{f"fp_{side}": str(path), f"coco_{side}_image_id": rec["image_id"],
                                        f"boxes_{side}": box, f"labels_{side}": cls})
        packed = pipe(row)
        assert packed[f"img_{side}"] is not None and not packed["flip_applied"], sample
        assert len(packed[f"data_samples_{side}"].gt_instances) == len(cls)
        return packed

    def __getitem__(self, sample):
        rec = self.records[sample]
        label = self.labels.get(sample)
        sonar = self.frame("sonar", rec, label)
        rgb = self.frame("camera", rec, None) if self.camera and label else None
        return sonar, rgb, bool(label)


def keep_valid(batch):
    visited = [s["sample_id"] for s, _, _ in batch]
    mask = [enabled for _, _, enabled in batch]
    sonars = [s for s, _, enabled in batch if enabled]
    cameras = [c for _, c, enabled in batch if enabled and c is not None]
    assert len(visited) == 8 and all(mask[:4]) and len(sonars) >= 4
    return visited, mask, pseudo_collate(sonars), pseudo_collate(cameras) if cameras else None


def load_model(cfg, weights):
    model = MODELS.build(cfg.model)
    state = torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(state, strict=True)
    assert all(torch.equal(state[key], value) for key, value in model.state_dict().items())
    return model.cuda()


def step_losses(model, sonar, kd, camera, verify):
    packed = model.data_preprocessor(sonar, training=True)
    assert packed["inputs"]["camera"] is None
    inputs, samples = packed["inputs"], packed["data_samples"]
    if kd is None:
        return model.loss(inputs, samples), {}, {}
    assert camera["sample_id"] == sonar["sample_id"]
    assert all(len(sample.gt_instances) == 0 for sample in camera["data_samples_camera"])
    target = kd.teacher_forward(camera, camera["sample_id"])
    hard, responses = kd.kd_detection(model, model.loss, inputs, samples)
    soft = cmold_responses(responses, target)
    grad = {}
    if verify:
        assert soft["kd/mean_pairs"].item() > 0
        head = model.uncoupled_sonar_head
        for name, layers in (("obj", head.multi_level_conv_obj), ("cls", head.multi_level_conv_cls)):
            derivatives = torch.autograd.grad(soft["kd/loss_" + name], tuple(layers.parameters()), retain_graph=True)
            norm = torch.sqrt(sum(g.square().sum() for g in derivatives))
            assert norm.isfinite().item() and norm.item() > 0
            grad[name] = norm.item()
        assert not kd.teacher.training and all(not p.requires_grad and p.grad is None for p in kd.teacher.parameters())
    return hard, soft, grad


def validate(model, cfg, val, out):
    eval_set = FrameDataset(val, {}, cfg)
    ordered = sorted(val, key=lambda s: val[s]["image_id"])
    loader = DataLoader(eval_set, sampler=ordered, batch_size=8, collate_fn=keep_val, num_workers=2)
    core_runtime.install_nms_cpu_fallback()
    records, seen = [], []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            assert all(im is None for im in batch["img_camera"])
            for item in model.test_step(batch)["sonar_uncoupled"]:
                image_id = int(item.coco_image_id)
                seen.append(image_id)
                pred = item.pred_instances.cpu()
                for b, c, p in zip(pred.bboxes.tolist(), pred.labels.tolist(), pred.scores.tolist(), strict=True):
                    records.append(dict(image_id=image_id, category_id=c + 1, score=p,
                                        bbox=[b[0], b[1], b[2] - b[0], b[3] - b[1]]))
    expected = sorted(i["id"] for i in read(VAL_GT)["images"])
    assert seen == expected and len(set(seen)) == 725
    save(out / "predictions.json", records)
    save(out / "evaluated-ids.json", seen)


def keep_val(batch):
    return pseudo_collate([s for s, _, _ in batch])


def run(args):
    n, seed, arm = args.budget, args.seed, args.arm
    base = Path(args.run_root).resolve()
    shared = base / "shared" / f"seed-{seed}" / f"budget-{n}"
    stage1 = shared / "stage1"
    out = base / f"seed-{seed}" / f"budget-{n}" / (f"preflight-{arm}" if args.preflight else arm)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        raise FileExistsError(out / "complete.json")
    assert (stage1 / "complete.json").is_file() and sha(VAL_GT) == VAL_SHA
    stage1_receipt = read(stage1 / "complete.json")
    assert (stage1_receipt["budget"], stage1_receipt["seed"], stage1_receipt["updates"]) == (n, seed, STEPS)
    assert sha(stage1 / "pseudo.json") == stage1_receipt["pseudo_sha256"]
    freeze = read(base / "inputs/freeze.json")
    assert freeze["val_gt_sha256"] == VAL_SHA
    for name in ("train2091", "val725", f"core{n}"):
        assert sha(base / "inputs" / f"{name}.json") == freeze["files"][name]
    train = by_id(base / "inputs/train2091.json")
    val = by_id(base / "inputs/val725.json")
    core = by_id(base / f"inputs/core{n}.json")
    pseudo = by_id(stage1 / "pseudo.json")
    assert len(train) == 2091 and len(core) == n and len(val) == 725 and set(train).isdisjoint(val)
    train_recs, val_recs = ({r["recording"] for r in items.values()} for items in (train, val))
    assert train_recs.isdisjoint(val_recs) and (len(train_recs), len(val_recs)) == (25, 9)
    unused = set(train) - core.keys()
    assert set(core) <= train.keys() and set(pseudo) <= unused
    assert all(.50 <= r["score"] <= 1. for r in pseudo.values())
    labels = {**core, **pseudo}
    for sample, label in labels.items():
        assert label["image_id"] == train[sample]["image_id"] and label["category_id"] in (1, 2, 3)
        x, y, w, h = label["bbox"]
        row = train[sample]
        assert w > 0 and h > 0 and -.001 <= x < x+w <= row["width"]+.001 and -.001 <= y < y+h <= row["height"]+.001
    schedule = make_schedule(core, unused, seed)
    schedfile = shared / "schedule.json"
    if schedfile.exists():
        assert read(schedfile) == schedule
    else:
        save(schedfile, schedule)
    assert {s for batch in schedule for s in batch} == train.keys()
    mask_expected = [[s in labels for s in batch] for batch in schedule]
    cv2.setNumThreads(0)
    torch.set_num_threads(4)
    set_random_seed(seed, deterministic=True)
    register_all_modules()
    cfg = Config.fromfile(str(STUDENT_CFG), import_custom_modules=False)
    import_modules_from_strings(**cfg.custom_imports)
    assert cfg.model.test_cfg.score_thr == .01 and cfg.model.test_cfg.nms.iou_threshold == .65
    assert cfg.model.test_cfg.max_per_img == 100
    init = stage1 / "raw.pth"
    init_sha = sha(init)
    assert init_sha == stage1_receipt["weight_sha256"]
    model = load_model(cfg, init).train()
    camera_cfg, kd = None, None
    if arm == "c":
        teacher_root = Path(args.teacher_dir)
        assert sha(teacher_root / "raw.pth") == TEACHER_SHA
        camera_cfg = Config.fromfile(str(teacher_root / "config.py"), import_custom_modules=False)
        teacher = load_model(camera_cfg, teacher_root / "raw.pth").requires_grad_(False).eval()
        kd = RankKDHook(teacher, [], minimum_objectness=.10)
    dataset = FrameDataset(train, labels, cfg, camera_cfg)
    loader = DataLoader(dataset, batch_sampler=schedule, collate_fn=keep_valid, num_workers=args.workers)
    wrapper = build_optim_wrapper(model, cfg.optim_wrapper)
    assert not wrapper.optimizer.state
    lr = SceneStratifiedLearningRateHook(STEPS)
    visited, masks, active = [], [], []
    first = None
    for step, (ids, mask, sonar, camera) in enumerate(loader):
        assert ids == schedule[step] and mask == mask_expected[step]
        assert sonar["sample_id"] == [sid for sid, enabled in zip(ids, mask) if enabled]
        for group in wrapper.optimizer.param_groups:
            group["lr"] = lr.value(step)
        hard, soft, grad = step_losses(model, sonar, kd, camera, step == 0)
        loss = sum(value for key, value in {**hard, **soft}.items() if "loss" in key)
        assert loss.isfinite().item()
        pairs = float(soft["kd/mean_pairs"].detach()) * sum(mask) if soft else 0.
        if step == 0:
            first = dict(visited=ids, mask=mask, initial_sha256=init_sha,
                         sonar_targets=[ds.gt_instances.labels.tolist() for ds in sonar["data_samples_sonar"]],
                         hard={k: float(v.detach()) for k, v in hard.items()},
                         soft={k: float(v.detach()) for k, v in soft.items()}, kd_gradient_norm=grad)
            save(out / "first-batch.json", first)
            if args.preflight:
                save(out / "complete.json", {"updates": 0, "first": first, "teacher_sha256": TEACHER_SHA if kd else None})
                return
        wrapper.update_params(loss)
        visited.append(ids)
        masks.append(mask)
        active.append(pairs)
        if (step + 1) % 25 == 0:
            print(f"{arm} seed {seed} budget {n} {step+1}/{STEPS} loss={float(loss.detach()):.5f}", flush=True)
            save(out / "progress.json", dict(updates=step+1, loss=float(loss.detach())))
    assert len(visited) == STEPS and visited == schedule and masks == mask_expected
    assert abs(wrapper.optimizer.param_groups[0]["lr"] - .0000625) < 1e-14
    assert not kd or sum(active) > 0
    tmp = out / "raw.tmp"
    torch.save(dict(state_dict=model.state_dict()), tmp)
    os.replace(tmp, out / "raw.pth")
    validate(model, cfg, val, out)
    save(out / "complete.json", dict(arm=arm, budget=n, seed=seed, updates=STEPS, total_updates=2*STEPS,
         initial_sha256=init_sha, weight_sha256=sha(out / "raw.pth"), gt_sha256=VAL_SHA,
         predictions_sha256=sha(out / "predictions.json"), schedule_sha256=signed(schedule),
         visits_sha256=signed(visited), mask_sha256=signed(masks), pseudo_sha256=sha(stage1 / "pseudo.json"),
         members_sha256=sha(base / "inputs/train2091.json"), core_sha256=sha(base / f"inputs/core{n}.json"),
         validation_sha256=sha(base / "inputs/val725.json"), valid_visits=sum(map(sum, masks)),
         teacher_sha256=TEACHER_SHA if kd else None, kd_pairs=round(sum(active)), first_batch=first,
         kd_positive_gradient=bool(kd and all(v > 0 for v in first["kd_gradient_norm"].values())),
         gpu=torch.cuda.get_device_name(), torch=torch.__version__, code_sha256=sha(Path(__file__))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True, choices=(0, 1, 2))
    ap.add_argument("--budget", type=int, required=True, choices=(210, 420))
    ap.add_argument("--arm", choices=("a", "c"), required=True)
    ap.add_argument("--run-root", type=Path, default=HERE)
    ap.add_argument("--teacher-dir", type=Path, default=TEACHER)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--preflight", action="store_true")
    run(ap.parse_args())
