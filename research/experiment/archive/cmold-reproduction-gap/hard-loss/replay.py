"""Read-only replay of hard and soft losses at fixed Train4787 weights."""
import hashlib
import inspect
import json
from pathlib import Path
from statistics import median

import mmdet
import torch
import torch.nn.functional as F
from mmdet.registry import DATASETS, MODELS
from mmdet.structures.bbox import bbox_overlaps
from mmdet.utils import register_all_modules
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.utils import import_modules_from_strings

from rank_kd_runtime import cmold_responses, select_confident
from scene_baseline_runtime import identified_state

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
RUN = ROOT / "runs/cmold-topk-4787"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def load(cfg, path):
    model = MODELS.build(cfg.model)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    receipt = saved["workflow_weight_identity"]
    assert receipt["verified_against_live_models"] and receipt["kind"] == "raw" and receipt["epoch"] == 50
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.cuda().eval().requires_grad_(False)


def replay(model, teacher, batch):
    s = model.data_preprocessor(batch, training=False)
    t = teacher.data_preprocessor(batch["teacher_batch"], training=False)
    ss, ts = s["data_samples"]["sonar"], t["data_samples"]["camera"]
    assert [row.sample_id for row in ss] == [row.sample_id for row in ts] == batch["sample_id"]
    sh, th = model.uncoupled_sonar_head, teacher.camera_head
    with torch.no_grad():
        frozen = sh(model.extract_sonar_feat(s["inputs"]["sonar"]))
        teacher_out = th(teacher.extract_camera_feat(t["inputs"]["camera"]))
        teacher_rank = select_confident(th, teacher_out, ts, minimum_objectness=0.1)
    out = [[v.detach().requires_grad_() for v in level] for level in frozen]
    leaves = [v for level in out for v in level]
    rank = select_confident(sh, out, ss, minimum_objectness=0.1)
    soft = cmold_responses(rank, teacher_rank)
    kd = soft["kd/loss_obj"] + soft["kd/loss_cls"]
    # Capture the actual inputs to loss modules after deployed SimOTA assignment.
    args = {}
    hooks = []
    for name in ("obj", "cls", "bbox"):
        def record(_module, pair, key=name):
            args[key] = pair
        hooks.append(getattr(sh, "loss_" + name).register_forward_pre_hook(record))
    try:
        hard = sh.loss_by_feat(*out, [v.gt_instances for v in ss], [v.metainfo for v in ss])
    finally:
        for hook in hooks:
            hook.remove()
    n = int(args["obj"][1].sum().item())
    total = args["obj"][0].numel()
    assert 0 < n == len(args["bbox"][0]) and total == 8400 * len(ss)
    bce = F.binary_cross_entropy_with_logits(*args["obj"], reduction="sum")
    logits, cls_targets = args["cls"]
    coded = F.one_hot(cls_targets.argmax(dim=-1), logits.shape[-1]).to(logits.dtype)
    iou = bbox_overlaps(*args["bbox"], is_aligned=True)
    assert iou.min() > sh.loss_bbox.eps
    components = dict(
        current_obj=bce/n,
        paper_obj=bce/total,
        current_bbox=(5*(1-iou.square())).mean(),
        paper_bbox=(1-iou).mean(),
        current_cls=F.binary_cross_entropy_with_logits(logits, cls_targets, reduction="sum")/n,
        one_hot_cls=F.binary_cross_entropy_with_logits(logits, coded, reduction="sum")/n,
    )
    for name in ("obj", "bbox", "cls"):
        torch.testing.assert_close(components["current_"+name], hard["loss_"+name])
    objectives = dict(
        native=sum(hard.values()),
        papersoft=components["paper_obj"]+components["paper_bbox"]+components["current_cls"],
        paperhot=components["paper_obj"]+components["paper_bbox"]+components["one_hot_cls"],
    )

    def grad(loss):
        values = torch.autograd.grad(loss, leaves, allow_unused=True, retain_graph=True)
        return torch.cat([(g if g is not None else torch.zeros_like(v)).reshape(-1)
                          for g, v in zip(values, leaves)])

    torch.testing.assert_close(grad(hard["loss_obj"]), grad(components["paper_obj"]) * (total/n),
                               atol=2e-8, rtol=1e-5)
    kdgrad = grad(kd)
    grads = {}
    for name, obj in objectives.items():
        g = grad(obj)
        denom = g.norm() * kdgrad.norm()
        grads[name] = dict(hard_grad_norm=g.norm().item(), kd_grad_norm=kdgrad.norm().item(),
                           kd_over_hard=(kdgrad.norm()/g.norm()).item(),
                           cosine=(g @ kdgrad / denom).item() if denom else None)
    return dict(ids=batch["sample_id"], positives=n, all_locations=total,
                actual_obj_over_paper=total/n, iou_mean=iou.mean().item(),
                cls_gt_weight_mean=cls_targets.sum(-1).mean().item(),
                components={k:float(v.detach()) for k,v in components.items()},
                kd={k:float(v.detach()) for k,v in soft.items()}, gradients=grads)


def main():
    register_all_modules()
    ac, kc = [Config.fromfile(str(RUN/name/"train/resolved_config.py"))
              for name in ("a-sonar","b-cmold")]
    import_modules_from_strings(**kc.custom_imports)
    tc = Config.fromfile(kc.rank_kd.teacher_config)
    weight_paths = {name: RUN/folder/"train/raw_epoch_50.pth"
                    for name,folder in [("A","a-sonar"),("CMOLD","b-cmold")]}
    paths = {**weight_paths, "teacher":Path(kc.rank_kd.teacher_checkpoint)}
    hashes = {k:sha(v) for k,v in paths.items()}
    assert hashes["teacher"] == kc.rank_kd.teacher_sha256
    assert hashes["CMOLD"] == read(RUN/"b-cmold/train/status.json")["raw_sha256"]
    parent = RUN/"a-sonar/train/epoch_50.pth"
    assert sha(parent) == read(RUN/"a-sonar/train/status.json")["checkpoint_sha256"]
    saved = torch.load(parent, map_location="cpu", weights_only=False)
    raw = torch.load(paths["A"], map_location="cpu", weights_only=True)
    state = identified_state(saved, "raw")
    assert state.keys() == raw["state_dict"].keys()
    assert all(torch.equal(item, raw["state_dict"][k]) for k,item in state.items())
    del saved, raw, state
    trainer = DATASETS.build(kc.train_dataloader.dataset)
    assert len(trainer) == 4787
    order = sorted(range(len(trainer)), key=lambda k:hashlib.sha256(
        trainer.data_list[k]["sample_id"].encode()).digest())[:64]
    ledger_hashes = {}
    for side,ds in [("camera",trainer.camera),("sonar",trainer)]:
        root = Path(ds.ann_file).parent
        ledger = read(root/"files-sha256.json")
        ledger_hashes[side] = sha(root/"files-sha256.json")
        assert ledger_hashes[side] == read(RUN/"b-cmold/train/inputs.json")["sonar_camera_data"][side]
        assert sha(ds.ann_file) == ledger[Path(ds.ann_file).name]
        for k in order:
            sid=trainer.data_list[k]["sample_id"]
            row=ds.data_list[trainer.camera_indices[sid] if side=="camera" else k]
            path=Path(row["fp_"+side])
            assert sha(path) == ledger[path.relative_to(root.resolve()).as_posix()]
    teacher = load(tc, paths["teacher"])
    rows, summary = {}, {}
    for name, cfg in [("A",ac),("CMOLD",kc)]:
        model = load(cfg, paths[name])
        rows[name] = [replay(model,teacher,pseudo_collate([trainer[i] for i in order[start:start+8]]))
                      for start in range(0,len(order),8)]
        pairs = rows[name]
        # Median over eight equally sized batches. Keep the raw per-batch quantities.
        summary[name] = dict(
            positive_counts=[r["positives"] for r in pairs],
            obj_multiplier_median=median(r["actual_obj_over_paper"] for r in pairs),
            box_multiplier_median=median(r["components"]["current_bbox"]/r["components"]["paper_bbox"] for r in pairs),
            gradient_ratio_medians={k:median(r["gradients"][k]["kd_over_hard"] for r in pairs)
                                    for k in ("native","papersoft","paperhot")})
        del model
    result = dict(protocol_sha256=sha(OUT/"protocol.md"), replay_sha256=sha(__file__),
                  torch=torch.__version__, mmdet=mmdet.__version__, device=torch.cuda.get_device_name(),
                  head_source_sha256=sha(inspect.getsourcefile(type(teacher.camera_head))),
                  weights=hashes, train_ledgers=ledger_hashes, optimizer_steps=0,
                  summary=summary, batches=rows)
    (OUT/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
