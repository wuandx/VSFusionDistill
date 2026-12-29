"""Probe Polar2 training reproducibility and train KD-off/on from the same epoch-15 state.

All modes reuse the G1 50-epoch learning-rate schedule. A probe is a separate process
with KD disabled and fresh teacher precomputation enabled or skipped. Prefix computes
and freezes the cache once. Both branches restore identical optimizer, student and RNG
states and load that same cache. Only train and val are read.
"""
import argparse
import fcntl
from hashlib import blake2b, sha256
import json
import math
import os
from pathlib import Path
import random
import re
import time
import traceback


def config():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["probe", "prefix", "branch"])
    p.add_argument("--out-root", required=True, type=Path)
    for name in ("sonar-dir", "camera-dir", "orig-repo", "coco-s-ckpt", "bcam-m-ckpt"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--seed", required=True, type=int, choices=range(3))
    p.add_argument("--determinism", choices=["native", "strict"], default="strict")
    p.add_argument("--precache", choices=["off", "on"])
    p.add_argument("--kd", choices=["off", "on"])
    p.add_argument("--probe-epochs", type=int, default=10)
    p.add_argument("--probe-steps", type=int)
    p.add_argument("--replica", default="")
    a = p.parse_args()
    if a.mode == "probe" and a.precache is None:
        p.error("probe needs --precache off/on")
    if a.mode == "branch" and a.kd is None:
        p.error("branch needs --kd off/on")
    if a.mode != "branch" and a.kd is not None or a.mode != "probe" and (
        a.precache is not None or a.probe_steps is not None or a.replica or a.probe_epochs != 10
    ):
        p.error("probe and branch options apply only to the corresponding mode")
    if not 1 <= a.probe_epochs <= 15 or a.probe_steps is not None and not 1 <= a.probe_steps <= 332 * a.probe_epochs:
        p.error("probe supports 1..15 epochs, with probe steps within that span")
    if a.replica and not re.fullmatch("[A-Za-z0-9_-]+", a.replica):
        p.error("replica must be a path-safe label")
    return a


def json_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def file_sha(path):
    with path.open("rb") as f:
        h = sha256()
        for part in iter(lambda: f.read(2**20), b""):
            h.update(part)
    return h.hexdigest()


def atomic(path, obj):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as f:
        if path.suffix == ".json":
            f.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n")
        else:
            torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def tree_sha(obj):
    """Canonical fingerprints spanning tensor names, shapes, dtypes, values and containers."""
    h = sha256()

    def add(chunk):
        h.update(len(chunk).to_bytes(8, "big"))
        h.update(chunk)

    def visit(x):
        if isinstance(x, (torch.Tensor, np.ndarray)):
            arr = x.detach().cpu().contiguous().numpy() if isinstance(x, torch.Tensor) else np.ascontiguousarray(x)
            add(b"array")
            add(json_bytes([str(arr.dtype), arr.shape]))
            add(memoryview(arr.reshape(-1)).cast("B"))
        elif isinstance(x, dict):
            add(b"dict")
            for k in sorted(x, key=lambda key: (type(key).__name__, key)):
                visit(k)
                visit(x[k])
        elif isinstance(x, (list, tuple)):
            add(b"list" if isinstance(x, list) else b"tuple")
            add(json_bytes(len(x)))
            for v in x:
                visit(v)
        else:
            add(json_bytes(x))
    visit(obj)
    return h.hexdigest()


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def fingerprints(model, opt):
    return {"model_sha256": tree_sha(model.state_dict()), "optimizer_sha256": tree_sha(opt.state_dict()),
            "rng_sha256": tree_sha(rng_state())}


def inputs(a, train, val):
    result = {"coco_s": file_sha(a.coco_s_ckpt), "bcam_m": file_sha(a.bcam_m_ckpt)}
    expected = ("4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760",
                "4754fc17f04537f3238a56f3132d1668261639e7617bc680eaedd04dbde88bdd")
    if (result["coco_s"], result["bcam_m"]) != expected:
        raise ValueError("COCO-S/Bcam-M checkpoint checksum mismatch")
    frozen = {
        ("train", "sonar"): "cd61672d9888fc25ee53c62dd177df2be0f32250d21d525906181761e3b01430",
        ("train", "camera"): "adc5cb4b8986e874a852246e1778b6c5f5615cd01f4fdaf93c19de21527d08e3",
        ("val", "sonar"): "cb4f6a86a40aa0e7d17c583a66b0bb823911eda8a8879f8f3c7d264ae41ac9c2",
        ("val", "camera"): "ae1595259d19f452a61373ad5696c377c75ee449a8dfd1964f1437c1b15de16f",
    }
    for split, rows in (("train", train), ("val", val)):
        for side in ("sonar", "camera"):
            folder = getattr(a, side + "_dir")
            name = f"{side}_{split}_coco.json"
            path = folder / name
            result[name] = file_sha(path if path.exists() else folder / name.replace("_", "-"))
            records = [[r["image_id"], r["sample_id"], r["recording"], r[f"{side}_w"], r[f"{side}_h"],
                        r["category_id"], r[f"{side}_bbox_xywh"]] for r in sorted(rows, key=lambda r: r["image_id"])]
            content = sha256(json_bytes(records)).hexdigest()
            if content != frozen[split, side]:
                raise ValueError(f"{split} {side} identity, sizes or boxes differ from frozen cohort")
            result[f"{split}_{side}_semantic_sha256"] = content
    return result


def load_state(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def teacher_cache(a, folder, train, ids):
    from da_cmold_geom import _load_frozen_bcam_m_from_path
    from da_cmold_phase2 import precompute_bcam_m_ranked_cache
    if a.mode == "probe" and a.precache == "off":
        return None, None
    path = folder.parent / "prefix" / "teacher_cache.pth"
    if a.mode != "probe" and path.exists():
        obj = load_state(path)
        if obj["input_sha256"] != ids or obj["determinism"] != a.determinism:
            raise ValueError("existing teacher cache belongs to different inputs or mode")
        cache = obj["cache"]
    else:
        if a.mode == "branch":
            raise FileNotFoundError(path)
        teacher, _ = _load_frozen_bcam_m_from_path(a.bcam_m_ckpt, torch.device("cuda"))
        cache = precompute_bcam_m_ranked_cache(teacher, train, torch.device("cuda"), min_obj=.10, batch_size=16)
        del teacher
        torch.cuda.empty_cache()
        if a.mode == "prefix":
            atomic(path, {"input_sha256": ids, "determinism": a.determinism, "cache": cache})
    if set(cache) != {r["sample_id"] for r in train}:
        raise ValueError("teacher cache does not cover the frozen training records")
    return cache, tree_sha(cache)


def run(a, folder):
    import da_cmold_geom as geom
    geom._ensure_torch_imports(a.orig_repo)
    from da_cmold_phase2 import compute_path_a_cmold_loss, pack_cached_teacher_ranked
    from run_da_cmold_phase1 import build_sgd_yolox, cosine_lr, make_gt_instance, preload_image_bytes, set_seed
    from torch.utils.data import DataLoader

    strict = a.determinism == "strict"
    if strict:
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    _, Model, Dataset = geom._build_g1_runtime_classes()
    train, _, _ = geom.load_paired_records_strict("train", a.sonar_dir, a.camera_dir)
    val, val_sonar, _ = geom.load_paired_records_strict("val", a.sonar_dir, a.camera_dir)
    assert len(train) == 2655 and len(val) == 885
    gt = geom.build_coco_from_dict(val_sonar)
    ids = inputs(a, train, val)
    goal_epochs = {"probe": math.ceil(a.probe_steps/332) if a.probe_steps else a.probe_epochs,
                   "prefix": 15, "branch": 50}[a.mode]
    signature = {"mode": a.mode, "seed": a.seed, "determinism": a.determinism, "kd": a.kd,
                 "precache": a.precache, "target_epochs": goal_epochs, "probe_steps": a.probe_steps,
                 "input_sha256": ids}
    status_file = folder / "status.json"
    if status_file.exists():
        old = json.loads(status_file.read_bytes())
        if "signature" in old and old["signature"] != signature:
            raise ValueError("output directory belongs to another configuration")
        if old.get("status") == "complete":
            if a.mode == "prefix":
                if old["epochs"] != 15 or old["updates"] != 4980:
                    raise ValueError("invalid completed prefix counters")
                frozen = load_state(folder / "epoch15_full.pth")
                for key in ("model_sha256", "optimizer_sha256", "rng_sha256", "epoch_audit"):
                    if frozen["audit"][key] != old[key]:
                        raise ValueError(f"prefix stored state disagrees with status for {key}")
                if file_sha(folder / "teacher_cache.pth") != old["teacher_cache_file_sha256"]:
                    raise ValueError("completed prefix teacher cache file checksum mismatch")
            for path, key in (("val885_d0_predictions.json", "prediction_sha256"),
                              (f"raw_epoch_{old['epochs']}.pth", "raw_ckpt_sha256"),
                              ("epoch15_full.pth", "epoch15_checkpoint_sha256")):
                if key in old and file_sha(folder / path) != old[key]:
                    raise ValueError(f"completed output checksum mismatch: {path}")
            print("Already complete:", folder, flush=True)
            return
    cache, cache_digest = teacher_cache(a, folder, train, ids)
    set_seed(a.seed)
    model = Model(num_classes=3, polar_mode="polar2").to(device)
    model.init_coco_s(a.coco_s_ckpt)
    base_lr, min_lr = .00125, .0000625
    opt = build_sgd_yolox(model, base_lr=base_lr, wd=.0005)
    ds = Dataset(train, input_mode="iso640", train=True, seed=a.seed, use_flip=True,
                 img_cache=preload_image_bytes(train, ["sonar_path"]))
    n_batches = math.ceil(len(ds) / 8)
    initial = fingerprints(model, opt)
    initial["head_sha256"] = tree_sha(model.bbox_head.state_dict())
    historical = sha256()
    for _, tensor in sorted(model.bbox_head.state_dict().items()):
        historical.update(tensor.detach().cpu().numpy().tobytes())
    state = {
        "signature": signature, **signature, "stage": "G1-PathA-fork", "status": "running",
        "initial_state": initial, "first_step": {}, "epoch_audit": {}, "val_history": {}, "updates": 0,
        "epochs": 0, "test885_accessed": False, "teacher_cache_sha256": cache_digest,
        "head_init_sha256": historical.hexdigest(),
        "gpu": torch.cuda.get_device_name(), "torch_version": str(torch.__version__),
        "cudnn_version": torch.backends.cudnn.version(), "cuda_version": torch.version.cuda,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_tf32": torch.backends.cudnn.allow_tf32, "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
    }
    checkpoint = folder / "last_full.pth"
    parent = folder.parent / "prefix" / "epoch15_full.pth"
    if a.mode != "probe":
        state["teacher_cache_file_sha256"] = file_sha(parent.with_name("teacher_cache.pth"))
    if a.mode == "branch":
        parent_manifest = json.loads(parent.with_name("status.json").read_bytes())
        parent_sha = file_sha(parent)
        if not (parent_manifest["status"] == "complete" and parent_manifest["epochs"] == 15 and
                parent_sha == parent_manifest["epoch15_checkpoint_sha256"] and
                state["teacher_cache_file_sha256"] == parent_manifest["teacher_cache_file_sha256"] and
                cache_digest == parent_manifest["teacher_cache_sha256"] and ids == parent_manifest["input_sha256"] and
                parent_manifest["determinism"] == a.determinism and parent_manifest["seed"] == a.seed):
            raise ValueError("prefix checkpoint/cache/input/determinism verification failed")
        state["parent_checkpoint_sha256"] = parent_sha
    source = checkpoint if checkpoint.exists() else parent if a.mode == "branch" else None
    if source is not None:
        st = load_state(source)
        audit = st["audit"]
        if source == checkpoint:
            if audit["signature"] != signature or audit["teacher_cache_sha256"] != cache_digest or (
                    a.mode == "branch" and audit["parent_checkpoint_sha256"] != state["parent_checkpoint_sha256"]):
                raise ValueError("resume checkpoint provenance mismatch")
            state.update(audit)
        else:
            for k in ("epochs", "updates", "initial_state", "epoch_audit", "val_history"):
                state[k] = audit[k]
        model.load_state_dict(st["model"], strict=True)
        opt.load_state_dict(st["optimizer"])
        restore_rng(st["rng"])
        actual = fingerprints(model, opt)
        if any(actual[k] != audit[k] for k in actual):
            raise ValueError("checkpoint restore is not bit-exact")
        if source == parent:
            state["parent_state"] = actual
            assert state["epochs"] == 15 and state["updates"] == 15*n_batches
        del st
    state["status"] = "running"
    atomic(status_file, state)
    step, start_epoch = state["updates"], state["epochs"]
    total_steps = 50 * n_batches

    for epoch in range(start_epoch + 1, goal_epochs + 1):
        since = time.monotonic()
        ds.epoch = epoch - 1
        generator = torch.Generator().manual_seed(a.seed * 1000 + ds.epoch)
        loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=2, pin_memory=False,
                            collate_fn=geom._collate_g1, generator=generator)
        model.train()
        order = sha256()
        kd_scale = max(0., min(1., (epoch - 15) / 10.)) if a.mode == "branch" and a.kd == "on" else 0.
        obj_sum = cls_sum = det_sum = 0.
        for batch_idx, batch in enumerate(loader, start=1):
            samples = batch["sample_ids"]
            flips = [blake2b(f"sonar-horizontal:{a.seed}:{ds.epoch}:{sid}".encode(), digest_size=8).digest()[0] < 128
                     for sid in samples]
            order.update(json_bytes([samples, flips]) + b"\n")
            lr = cosine_lr(step, total_steps, base_lr, min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            imgs = batch["imgs"].to(device, non_blocking=True)
            metas = batch["metas"]
            gts = [make_gt_instance(xy, label, device) for xy, label in zip(batch["xyxys"], batch["labels"])]
            trace = {}
            audit_step = not state["first_step"]
            if audit_step:
                trace = {"sample_ids": samples, "flip_flags": flips, "batch_sha256": tree_sha(batch),
                         "epoch": epoch, "update": step + 1, "pre_model_sha256": tree_sha(model.state_dict())}
            outs = model.forward_head(imgs, metas)
            losses = model.bbox_head.loss_by_feat(*outs, gts, metas)
            det = sum(losses.values())
            loss = det
            if kd_scale:
                ranked = pack_cached_teacher_ranked(samples, cache, device)
                kd = compute_path_a_cmold_loss(outs[0], outs[2], [m["img_shape"] for m in metas], ranked,
                                               alpha_obj=.5*kd_scale, beta_cls=.25*kd_scale, tau_z=2., min_obj=.10)
                loss = det + kd["kd/loss_obj"] + kd["kd/loss_cls_zscore"]
                obj_sum += float(kd["kd/loss_obj"].item())
                cls_sum += float(kd["kd/loss_cls_zscore"].item())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss at epoch {epoch}, update {step + 1}")
            if audit_step:
                trace.update(forward_sha256=tree_sha(outs), det_loss_sha256=tree_sha(losses))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if audit_step:
                gradients = {n: p.grad for n, p in model.named_parameters()}
                trace["gradient_sha256"] = tree_sha(gradients)
                trace["gradient_by_parameter_sha256"] = {n: tree_sha(g) for n, g in gradients.items()}
                del gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=35.)
            if audit_step:
                trace["clipped_gradient_sha256"] = tree_sha({n: p.grad for n, p in model.named_parameters()})
            opt.step()
            step += 1
            det_sum += float(det.item())
            if audit_step:
                trace.update(post_model_sha256=tree_sha(model.state_dict()), post_optimizer_sha256=tree_sha(opt.state_dict()))
                state["first_step"] = trace
                atomic(status_file, state)
            if a.probe_steps == step and batch_idx < n_batches:
                state.update(status="complete", updates=step, partial_epoch=epoch, **fingerprints(model, opt))
                atomic(status_file, state)
                print(f"Completed short probe at update {step}", flush=True)
                return
        state.update(epochs=epoch, updates=step, **fingerprints(model, opt))
        state["epoch_audit"][str(epoch)] = {
            "data_order_sha256": order.hexdigest(), "kd_scale": kd_scale, "updates": step,
            "model_sha256": state["model_sha256"], "optimizer_sha256": state["optimizer_sha256"],
            "det_loss_mean": det_sum / n_batches, "kd_obj_mean": obj_sum/n_batches, "kd_cls_mean": cls_sum/n_batches,
        }
        is_final = epoch == goal_epochs or a.probe_steps == step
        if epoch % 10 == 0 or is_final:
            # Epoch 15 and other off-schedule evaluations must not advance training RNG.
            before_eval = rng_state() if epoch % 10 else None
            ev, preds = geom._evaluate_g1_model(model, val, val_sonar, gt, "iso640", device, Dataset)
            if before_eval is not None:
                restore_rng(before_eval)
            state["val_history"][str(epoch)] = ev["metrics_pct"]
            if is_final:
                state["final_val885"] = ev
                atomic(folder / "val885_d0_predictions.json", preds)
                state["prediction_sha256"] = file_sha(folder / "val885_d0_predictions.json")
                raw = folder / f"raw_epoch_{epoch}.pth"
                atomic(raw, {"state_dict": model.state_dict(), "epoch": epoch, "updates": step})
                state["raw_ckpt_sha256"] = file_sha(raw)
        rng = rng_state()
        state["rng_sha256"] = tree_sha(rng)
        state["epoch_audit"][str(epoch)]["rng_sha256"] = state["rng_sha256"]
        obj = {"model": model.state_dict(), "optimizer": opt.state_dict(), "rng": rng, "audit": state}
        atomic(checkpoint, obj)
        if is_final:
            break
        atomic(status_file, state)
        print(f"epoch={epoch} updates={step} kd={kd_scale:.2f} seconds={time.monotonic()-since:.1f}", flush=True)
    # A retry can arrive after the final checkpoint was committed, before the status.
    if a.mode == "prefix":
        frozen = folder / "epoch15_full.pth"
        if frozen.exists():
            if file_sha(frozen) != file_sha(checkpoint):
                raise ValueError("frozen epoch-15 checkpoint differs from committed prefix")
        else:
            os.link(checkpoint, frozen)
        state["epoch15_checkpoint_sha256"] = file_sha(frozen)
    state["status"] = "complete"
    atomic(status_file, state)
    print(f"Complete: {folder}, {state['updates']} updates", flush=True)


def main():
    a = config()
    if a.determinism == "strict":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    global torch, np
    import torch
    import numpy as np
    label = a.kd if a.mode == "branch" else a.mode
    if a.mode == "probe":
        label = f"probe-{a.determinism}-{a.precache}" + (f"-{a.replica}" if a.replica else "")
    folder = a.out_root / f"seed-{a.seed}" / label
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(a, folder)
        except Exception:
            failure = {"mode": a.mode, "seed": a.seed, "determinism": a.determinism,
                       "traceback": traceback.format_exc(), "time": time.time()}
            atomic(folder / f"failure-{time.time_ns()}.json", failure)
            atomic(folder / "last_failure.json", failure)
            raise


if __name__ == "__main__":
    main()
