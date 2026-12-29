"""Fit one labelled-core YOLOX-S and create its shared train-only pseudo labels."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import gc
from hashlib import sha256
import io
from itertools import chain
from math import ceil, isfinite
import os
from pathlib import Path
import shutil
import sys

from data_stage import ARCHIVE, HERE, INPUTS, LABEL_SHA, ROOT, VAL_GT, VAL_SHA, read, save, sha

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path[:0] = [str(ARCHIVE / "core210"), str(ROOT / "tools/baselines"),
                str(ROOT.parent / "声呐目标检测/code/VSFusionDistill")]
import run as legacy
import torch
from mmengine.dataset import DefaultSampler
from torch.utils.data import BatchSampler
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

CACHE = Path(os.environ.get("SONAR_BUDGET_STAGE1_CACHE", Path.home() / ".cache/sonar-core-label-budget-stage1"))
CHECKPOINT = ROOT / "assets/checkpoints/yolox_s_coco.pth"


def stage(name, rows, lookup=None):
    directory = CACHE / "inputs" / name
    pixels = directory / "sonar"
    pixels.mkdir(parents=True, exist_ok=True)
    records = []
    for r in rows:
        sample = r["sample_id"]
        src = ROOT / r["fp_sonar"]
        local = pixels / src.name
        if not local.exists():
            shutil.copyfile(src, local)
        assert sha(local) == r["sonar_sha256"]
        target = lookup[sample] if lookup is not None else None
        records.append(dict(sample_id=sample, recording=r["recording"], role="train" if lookup is not None else "val",
                            scene_id="sonar", width=r["width"], height=r["height"], fp_camera=None,
                            fp_sonar="sonar/" + src.name, boxes_camera=[],
                            boxes_sonar=[target["bbox"]] if target else [[0, 0, 1, 1]],
                            labels_camera=[], labels_sonar=[target["category_id"]-1] if target else [0],
                            deg_level="d0", deg_seed=0, coco_sonar_image_id=r["image_id"]))
    manifest = directory / (name + ".json")
    save(manifest, records)
    return manifest


def planned_order(samples, seed):
    sampler = DefaultSampler(samples, shuffle=True, seed=seed)
    orders = []
    for epoch in range(ceil(550 / ceil(len(samples)/8))):
        sampler.set_epoch(epoch)
        for batch in BatchSampler(sampler, batch_size=8, drop_last=False):
            orders.append([samples[i] for i in batch])
            if len(orders) == 550:
                return orders
    raise AssertionError("incomplete sampler plan")


class ProbePassed(Exception):
    pass


class Audit(legacy.VisitAudit):
    def __init__(self, out, labels, order, initial_probe=False):
        super().__init__(out, labels)
        self.preplanned = order
        self.initial_probe = initial_probe
        self.actual = []

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        super().before_train_iter(runner, batch_idx, data_batch)
        batch = list(data_batch["sample_id"])
        assert batch == self.preplanned[runner.iter], (runner.iter, batch)
        self.actual.append(batch)
        if self.initial_probe:
            raise ProbePassed


def build_cfg(hist, out, train_file, seed, n):
    cfg = legacy.Config.fromfile(str(hist/"config.py"), import_custom_modules=False)
    assert cfg.model.camera_backbone is None and cfg.model.camera_head is None
    assert cfg.model.sonar_backbone.widen_factor == .5 and cfg.model.sonar_backbone.deepen_factor == .33
    assert cfg.model.uncoupled_sonar_head.type == "YOLOXHead" and cfg.model.uncoupled_sonar_head.num_classes == 3
    assert cfg.model.test_cfg == dict(max_per_img=100, min_bbox_size=0, nms=dict(iou_threshold=.65, type="nms"),
                                      nms_pre=1000, score_thr=.01)
    assert cfg.train_dataloader.batch_size == 8 and cfg.train_cfg.max_updates == 550
    assert cfg.train_cfg.max_epochs == ceil(550/ceil(n/8)) and cfg.train_dataloader.num_workers == 0
    assert cfg.train_dataloader.sampler == dict(type="DefaultSampler", shuffle=True)
    assert cfg.load_from is None and not cfg.resume
    legacy.register_all_modules()
    legacy.import_modules_from_strings(**cfg.custom_imports)
    cfg.train_dataloader.dataset.ann_file = str(train_file)
    for part in (cfg.model.sonar_backbone, cfg.model.sonar_neck):
        part.init_cfg.checkpoint = str(CHECKPOINT)
    cfg.randomness.seed = seed
    cfg.work_dir = str(out)
    return cfg


def get_candidates(model, cfg, manifest, expected):
    spec = deepcopy(cfg.train_dataloader)
    spec.dataset.ann_file = str(manifest)
    spec.sampler = dict(type="DefaultSampler", shuffle=False)
    loader = legacy.Runner.build_dataloader(spec, seed=0)
    legacy.install_nms_cpu_fallback()
    sys.path.insert(0, str(ARCHIVE / "core210/pseudo-audit"))
    from infer import predict
    visited, candidates = predict(model, loader, expected)
    return visited, candidates


def try_reuse_zero(hist, cfg, audit, out, train_file, val_file, order, scope):
    meta = read(hist/"complete.json")
    assert meta["updates"] == 550 and meta["seed"] == 0
    assert (meta["input_sha256"], meta["val_input_sha256"]) == (sha(train_file), sha(val_file))
    assert meta["labels_sha256"] == LABEL_SHA[meta["images"]] and meta["gt_sha256"] == VAL_SHA
    for fn, k in (("raw.pth", "weight_sha256"), ("config.py", "config_sha256"), ("predictions.json", "predictions_sha256")):
        assert sha(hist/fn) == meta[k]
    assert meta["torch"] == torch.__version__
    previous_visits = read(hist/"visited-training.json")
    trace = Counter(chain.from_iterable(order))
    assert list(trace) == list(previous_visits) and dict(trace) == previous_visits
    audit.initial_probe = True
    with legacy.trusted_torch_load():
        runner = legacy.Runner.from_cfg(cfg)
        runner.register_hook(audit)
        try:
            runner.train()
        except ProbePassed:
            pass
        else:
            raise AssertionError("initial-state probe did not stop on first batch")
    local_initial = read(out/"initial.json")
    assert local_initial == meta["initial"], f"initial-state SHA mismatch: current={local_initial}, archived={meta['initial']}"
    weight, val, val_visit = hist/"raw.pth", hist/"predictions.json", hist/"evaluated-ids.json"
    name = f'core{meta["images"]}'
    old = ARCHIVE / name / "pseudo-audit/evidence"
    predictions = old / f"{name}-candidates.json"
    pseudo_visit = read(old/f"{name}-visited.json")
    run_info = read(old/"inference.json")["models"][name]
    assert (run_info["weight_sha256"], run_info["config_sha256"]) == (meta["weight_sha256"], meta["config_sha256"])
    assert run_info["predictions_sha256"] == sha(predictions)
    assert pseudo_visit == [r["image_id"] for r in scope]
    for path in (weight, val, val_visit):
        shutil.copyfile(path, out / path.name)
    save(out/"reuse-check.json", dict(archive=str(hist.relative_to(ROOT)), input_sha256=meta["input_sha256"],
         first_batch_initial_sha256=meta["initial"], deterministic_sampler="MMEngine DefaultSampler, epoch seed, batch=8",
         first_epoch_order_and_total_visits_match=True, order_source="reconstructed from frozen sampler, original full step log unavailable",
         old_unlabelled_predictions_sha256=sha(predictions)))
    return read(predictions)


def select_pseudo(candidates, unlabeled):
    ids = {r["image_id"]: r for r in unlabeled}
    best = {}
    for pred in candidates:
        i, b, s, c = pred["image_id"], pred["bbox"], pred["score"], pred["category_id"]
        assert i in ids and c in (1, 2, 3) and 0 <= s <= 1 and all(isfinite(v) for v in b)
        x, y, w, h = b
        left, top = max(x, 0), max(y, 0)
        right, bottom = min(x+w, ids[i]["width"]), min(y+h, ids[i]["height"])
        if s < .5 or right <= left or bottom <= top:
            continue
        b = [left, top, right-left, bottom-top]
        if i not in best or s > best[i]["score"]:
            best[i] = dict(sample_id=ids[i]["sample_id"], image_id=i, bbox=b, category_id=c, score=s)
    return [best[i] for i in ids if i in best]


def evaluate(out):
    with redirect_stdout(io.StringIO()):
        gt = COCO(str(VAL_GT))
        rows = read(out/"predictions.json")
        if rows:
            dt = gt.loadRes(rows)
        else:
            dt = COCO()
            dt.dataset = dict(gt.dataset, annotations=[])
            dt.createIndex()
        e = COCOeval(gt, dt, "bbox")
        e.params.imgIds = sorted(gt.getImgIds())
        e.evaluate()
        e.accumulate()
        e.summarize()
    return dict(mAP=float(e.stats[0]), AP50=float(e.stats[1]), AP75=float(e.stats[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(0, 1, 2))
    parser.add_argument("budget", type=int, choices=(210, 420))
    parser.add_argument("--finish-saved", action="store_true",
                        help="finish a verified 550-step run whose saved inference preceded unsuccessful pseudo-label export")
    args = parser.parse_args()
    n, seed = args.budget, args.seed
    torch.set_num_threads(4)
    assert torch.cuda.is_available() and sha(CHECKPOINT) == "4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760"
    out = HERE / f"shared/seed-{seed}/budget-{n}/stage1"
    out.mkdir(parents=True, exist_ok=True)
    if (out/"complete.json").is_file():
        info = read(out/"complete.json")
        for fn, key in (("raw.pth","weight_sha256"), ("predictions.json","predictions_sha256"), ("pseudo.json","pseudo_sha256")):
            assert sha(out/fn) == info[key]
        return
    f = read(INPUTS/"freeze.json")
    for name in ("train2091","val725",f"core{n}"):
        assert sha(INPUTS/(name+".json")) == f["files"][name]
    assert sha(VAL_GT) == f["val_gt_sha256"] == VAL_SHA
    members = {r["sample_id"]: r for r in read(INPUTS/"train2091.json")}
    targets = {r["sample_id"]:r for r in read(INPUTS/f"core{n}.json")}
    val = read(INPUTS/"val725.json")
    unlabeled = [members[s] for s in sorted(members.keys()-targets.keys())]
    assert len(unlabeled) == 2091-n and len(val) == 725
    train_file = stage(f"core{n}", [members[s] for s in targets], targets)
    val_file = stage("val725",val)
    order = planned_order(list(targets), seed)
    hist = ARCHIVE / f"core{n}/evidence/core{n}"
    scratch = CACHE / "runs" / f"seed-{seed}-core{n}"
    scratch.mkdir(parents=True, exist_ok=True)
    cfg = build_cfg(hist, scratch, train_file, seed, n)
    cfg.dump(str(out/"config.py"))
    labels = {s:(r["bbox"],r["category_id"]) for s,r in targets.items()}
    reused = False
    if args.finish_saved:
        assert read(out/"progress.json")["steps"] == 550
        assert read(out/"order.json") == order
        assert read(out/"unlabelled-ids.json") == [r["image_id"] for r in unlabeled]
        original = torch.load(scratch/f"epoch_{cfg.max_epochs}.pth", map_location="cpu", weights_only=False)
        raw = legacy.identified_state(original, "raw")
        assert legacy.equal_state(raw, torch.load(out/"raw.pth", map_location="cpu", weights_only=True)["state_dict"])
        candidates = read(out/"unlabelled-candidates.json")
    elif seed == 0:
        try:
            candidates = try_reuse_zero(hist,cfg,Audit(out,labels,order),out,train_file,val_file,order,unlabeled)
            reused = True
        except (AssertionError, FileNotFoundError) as err:
            save(out/"reuse-declined.json", dict(reason=f"{type(err).__name__}: {err}",
                 current_initial_sha256=read(out/"initial.json") if (out/"initial.json").is_file() else None,
                 archived_initial_sha256=read(hist/"complete.json")["initial"]))
            gc.collect()
            torch.cuda.empty_cache()
    if not reused and not args.finish_saved:
        audit = Audit(out,labels,order)
        with legacy.trusted_torch_load():
            runner = legacy.Runner.from_cfg(cfg)
            runner.register_hook(audit)
            runner.train()
            assert runner.iter == len(audit.actual) == 550 and audit.checked == set(targets)
            assert audit.actual == order
            saved = torch.load(scratch/f"epoch_{cfg.max_epochs}.pth", map_location="cpu", weights_only=False)
            raw = legacy.identified_state(saved,"raw")
            assert legacy.equal_state(raw,runner.model.state_dict())
            torch.save(dict(state_dict=raw),out/"raw.pth")
            val_ids, boxes = get_candidates(runner.model,cfg,val_file,[r["image_id"] for r in val])
            save(out/"evaluated-ids.json",val_ids)
            save(out/"predictions.json",boxes)
            u_file = stage(f"unlabelled{n}",unlabeled)
            _,candidates = get_candidates(runner.model,cfg,u_file,[r["image_id"] for r in unlabeled])
    assert read(out/"evaluated-ids.json") == [r["image_id"] for r in val]
    sibling = HERE / f"shared/seed-{seed}/budget-{630-n}/stage1/complete.json"
    if sibling.is_file():
        assert read(sibling)["initial_sha256"] == read(out/"initial.json"), "unequal same-seed starts across budgets"
    save(out/"order.json", order)
    save(out/"unlabelled-ids.json",[r["image_id"] for r in unlabeled])
    save(out/"unlabelled-candidates.json",candidates)
    pseudo = select_pseudo(candidates,unlabeled)
    save(out/"pseudo.json",pseudo)
    m = evaluate(out)
    save(out/"complete.json",dict(seed=seed,budget=n,updates=550,initial_sha256=read(out/"initial.json"),
         gt_sha256=VAL_SHA, config_sha256=sha(out/"config.py"), predictions_sha256=sha(out/"predictions.json"),
         weight_sha256=sha(out/"raw.pth"), evaluated_ids_sha256=sha(out/"evaluated-ids.json"),
         train_order_sha256=sha(out/"order.json"), pseudo_sha256=sha(out/"pseudo.json"), n_pseudo=len(pseudo),
         n_unlabelled=len(unlabeled), train_candidate_sha256=sha(out/"unlabelled-candidates.json"),
         seed0_archive_reused=reused, val=m, test_content_read=False, hidden_sonar_labels_read=False))
    print(f"seed={seed}, core={n}, archive={reused}, pseudo={len(pseudo)}/{len(unlabeled)}, Val={m}", flush=True)


if __name__ == "__main__":
    main()
