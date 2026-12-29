"""Explicit training and validation APIs. No paths, data or jobs selected on import."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader
from mmengine.logging import MMLogger

from .data import LitterPairs, collate
from .evaluation import evaluate, infer, load_detector, replace_output, write_json
from .model import LitterDetector, make_optimizer, objective, schedule_lr


@dataclass(frozen=True)
class Config:
    arm: str
    classes: tuple[str, ...]
    size: int = 640
    epochs: int = 100
    batch: int = 16
    seed: int = 17
    lr: float = .0025
    synthetic: bool = False
    input_format: str = "rgb01"
    flip: bool = False
    bf16: bool = False
    workers: int = 0

    def __post_init__(self):
        if self.arm not in ("A0", "M1", "M3", "M4") or self.batch < 1 or self.epochs < 1:
            raise ValueError("invalid arm, batch size or epoch count")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("invalid learning rate")
        if self.arm == "M3" and len(self.classes) < 3:
            raise ValueError("M3 needs at least three classes")


def file_sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def model_sha(net):
    h = hashlib.sha256()
    for name, x in net.state_dict().items():
        h.update(name.encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def atomic_save(path, data):
    temp = path.with_suffix(".part")
    torch.save(data, temp)
    replace_output(temp, path)


def export_detector(net, path, meta):
    atomic_save(Path(path), dict(format=f"litter-yolox-{net.scale}-v1", classes=net.classes,
                                state_dict=net.state_dict(), meta=meta))


def audit_splits(train, val):
    if not len(train) or not len(val):
        raise ValueError("empty split")
    for key in ("sample_id", "recording"):
        if {r[key] for r in train.rows} & {r[key] for r in val.rows}:
            raise ValueError(f"train/val overlap: {key}")
    def fingerprint(data):
        digest = hashlib.sha256()
        images = {"sonar": set(), "optical": set()}
        for row in data.rows:
            for name in ("sonar", "optical"):
                if (name == "optical" and data.sonar_only) or row.get(name) is None:
                    continue
                # Frozen BGR manifests also verify these digests at every decode.
                sha = row[name].get("sha256") if data.input_format == "bgr255" else None
                sha = sha or file_sha(data.root / row[name]["image"])
                images[name].add(sha)
                digest.update(sha.encode())
        return digest.hexdigest(), images
    a, train_images = fingerprint(train)
    b, val_images = fingerprint(val)
    for modality in train_images:
        if train_images[modality] & val_images[modality]:
            raise ValueError(f"train/val overlap: identical {modality} image files")
    return a, b


def wait_for_commit_headroom():
    """Only a live Windows guard can ask the RGBS50 worker to wait."""
    path = os.environ.get("RGBS50_GUARD_FILE")
    while path:
        try:
            status = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not status.get("memory_hold") or status.get("mode") == "paused" or abs(time.time()-status["observed_at"]) > 90:
            return
        time.sleep(5)


def epoch_pass(cfg, net, teacher, opt, dataset, epoch, steps_per_epoch, report=None):
    start = time.monotonic()
    dataset.epoch = epoch
    workers = min(cfg.workers, int(os.environ.get("RGBS50_WORKER_CAP", cfg.workers)))
    loader = DataLoader(dataset, batch_size=cfg.batch, shuffle=True, collate_fn=collate,
                        num_workers=workers,
                        prefetch_factor=1 if workers and "RGBS50_WORKER_CAP" in os.environ else None,
                        generator=torch.Generator().manual_seed(cfg.seed + epoch))
    totals = {}
    coverage = {} if report and cfg.arm != "A0" else None
    for j, batch in enumerate(loader):
        if j % 10 == 0:
            wait_for_commit_headroom()
        step = epoch * steps_per_epoch + j
        total_steps = cfg.epochs * steps_per_epoch
        schedule_lr(opt, step, total_steps)
        opt.zero_grad(set_to_none=True)
        progress = step / total_steps
        if cfg.arm == "M4" and progress >= .1:
            from rgbs50.dual import objective as dual_loss
            loss, _, log = dual_loss(net, teacher, batch, progress, coverage)
        else:
            arm = "A0" if cfg.arm == "M4" else cfg.arm
            loss, _, log = objective(arm, net, teacher, batch, progress, coverage=coverage)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at step {step}")
        loss.backward()
        params = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
        norm = torch.nn.utils.clip_grad_norm_(params, 35., error_if_nonfinite=True)
        opt.step()
        log.update(total=float(loss.detach()), grad_norm=float(norm))
        for key, value in log.items():
            totals[key] = totals.get(key, 0) + value
        if report and (j == 0 or (j + 1) % 10 == 0 or j + 1 == len(loader)):
            report("training", epoch + 1, step + 1, batch_loss=log["total"],
                   paired=log["paired"], passed=log["passed"])
    for key in totals:
        if key not in ("paired", "passed", "sonar_objects"):
            totals[key] /= len(loader)
    if report:
        totals["seconds_per_step"] = (time.monotonic()-start)/len(loader)
    if coverage:
        totals["coverage"] = [dict(recording=rec, category=cat, sonar=counts[0],
                                   paired=counts[1], passed=counts[2])
                              for (rec, cat), counts in sorted(coverage.items())]
    return dict(epoch=epoch+1, updates=(epoch+1)*steps_per_epoch,
                last_lr=opt.param_groups[0]["lr"], **totals)


def fit(cfg, train_path, val_path, output, *, optical=None, initial=None, device="cpu",
        resume=False, pause_after=None, role="sonar", eval_batch=None, live=False):
    """Epoch-boundary resume, last weights only. pause_after is for interruption checks."""
    output = Path(output)
    if cfg.arm == "A0" and optical:
        raise ValueError("A0 has no teacher")
    if cfg.arm != "A0" and not optical and not cfg.synthetic:
        raise ValueError("provide an optical detector export for distillation")
    if role not in ("sonar", "optical") or (role == "optical" and cfg.arm != "A0"):
        raise ValueError("invalid detector role")
    eval_batch = eval_batch or cfg.batch
    train = LitterPairs(train_path, cfg.classes, cfg.size, sonar_only=cfg.arm == "A0",
                        input_format=cfg.input_format, flip_seed=cfg.seed if cfg.flip else None)
    val = LitterPairs(val_path, cfg.classes, cfg.size, sonar_only=True,
                      input_format=cfg.input_format)
    signature = dict(config=asdict(cfg), train=file_sha(train_path), val=file_sha(val_path),
                     image_hashes=audit_splits(train, val), device=str(device),
                     optical=file_sha(optical) if optical else None,
                     initial=file_sha(initial) if initial else None)
    steps = math.ceil(len(train)/cfg.batch)
    last = output / "last.pt"
    if role != "sonar" or live:
        signature.update(role=role, eval_batch=eval_batch)
    if resume and (output / "summary.json").exists():
        raise FileExistsError("completed run, choose a new output path")
    output.mkdir(exist_ok=resume, parents=True)
    progress_warning_at = None

    def report(phase, epoch, updates, **extra):
        nonlocal progress_warning_at
        try:
            write_json(output / "progress.json", dict(
                phase=phase, epoch=epoch, epochs=cfg.epochs, updates=updates,
                total=steps*cfg.epochs, observed_at=time.time(), **extra))
        except PermissionError as error:
            now = time.monotonic()
            if progress_warning_at is None or now - progress_warning_at >= 30:
                logging.warning("Live progress snapshot temporarily unavailable: %s", error)
                progress_warning_at = now

    torch.manual_seed(cfg.seed)
    student = LitterDetector(cfg.classes).to(device)
    teacher = None
    for weight_role, path in ((role, initial), ("optical", optical)):
        if path:
            model, meta = load_detector(path, device)
            if model.classes != cfg.classes or meta.get("role") != weight_role:
                raise ValueError("wrong detector role or class order")
            if meta.get("config", {}).get("input_format", "rgb01") != cfg.input_format:
                raise ValueError("input format differs from the exported weights")
            if meta.get("synthetic") and not cfg.synthetic:
                raise ValueError("synthetic weights cannot initialize a real run")
            if path == initial:
                student = model
            else:
                teacher = model
    if cfg.arm != "A0" and teacher is None:
        teacher = LitterDetector(cfg.classes).to(device)
    student.bf16 = cfg.bf16
    if teacher is not None:
        teacher.bf16 = cfg.bf16
    initial_hash = model_sha(student)
    teacher_hash = model_sha(teacher) if teacher is not None else None
    if cfg.arm == "M4":
        from rgbs50 import dual
        dual.attach(student, cfg.seed + 11000)
        dual.attach(teacher, cfg.seed + 22000)
        teacher.requires_grad_(False).eval()
    opt = make_optimizer(student, teacher if cfg.arm in ("M3","M4") else None, lr=cfg.lr)
    history = []
    if resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        # Checkpoints from before these options existed imply the original defaults.
        old_cfg = ck["signature"]["config"]
        for key in ("input_format", "flip", "bf16", "workers"):
            old_cfg.setdefault(key, Config.__dataclass_fields__[key].default)
        if ck["signature"] != signature or ck["initial"] != initial_hash or ck["teacher_start"] != teacher_hash:
            raise ValueError("resume inputs or configuration changed")
        student.load_state_dict(ck["student"])
        if teacher is not None:
            teacher.load_state_dict(ck["teacher"])
        opt.load_state_dict(ck["optimizer"])
        history = ck["history"]
        torch.set_rng_state(ck["rng"])
        if ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        del ck
        if live:
            print(f"Resumed from epoch {len(history)} at step {len(history)*steps}/{cfg.epochs*steps}",
                  flush=True)
    else:
        if (output / "config.json").exists():
            old_signature = json.loads((output / "config.json").read_text(encoding="utf-8"))
            if json.dumps(old_signature, sort_keys=True) != json.dumps(signature, sort_keys=True):
                raise ValueError("startup inputs or configuration changed")
        write_json(output / "config.json", signature)
    for epoch in range(len(history), cfg.epochs):
        stats = epoch_pass(cfg, student, teacher, opt, train, epoch, steps, report if live else None)
        wait_for_commit_headroom()
        history.append(stats)
        atomic_save(last, dict(signature=signature, initial=initial_hash, teacher_start=teacher_hash,
                  student=student.state_dict(), teacher=teacher.state_dict() if teacher else None,
                  optimizer=opt.state_dict(), history=history, rng=torch.get_rng_state(),
                  cuda_rng=torch.cuda.get_rng_state_all() if torch.device(device).type=="cuda" else None))
        write_json(output / "history.json", history)
        if live:
            print(json.dumps(stats), flush=True)
        if pause_after == epoch+1:
            return None

    if teacher is not None and cfg.arm == "M1" and model_sha(teacher) != teacher_hash:
        raise RuntimeError("frozen teacher or BN changed")
    if teacher is not None and not any(x["passed"] for x in history):
        raise RuntimeError("no active distillation, check pair coverage, steps and gate")
    if cfg.arm == "M4":
        dual.remove(student, [train[0],train[1]])
        del teacher.proxy
    raw = output / f"{role}.pt"
    meta = dict(role=role, config=asdict(cfg), synthetic=cfg.synthetic, updates=steps*cfg.epochs)
    export_detector(student, raw, meta)
    state_hash = model_sha(student)
    teacher_end = model_sha(teacher) if teacher is not None else None
    del teacher, opt
    # On the synthetic path verify all final boxes and scores before and after export,
    # including the zero-threshold probe so an empty default result cannot pass alone.
    reference = infer(student, val, cfg.batch, .01) if cfg.synthetic else None
    probe_ref = infer(student, val, cfg.batch, 0.) if cfg.synthetic else None
    del student
    fresh, saved = load_detector(raw, device)
    if model_sha(fresh) != state_hash or saved != meta:
        raise RuntimeError("sonar export did not round-trip")
    # Finalization can be retried after a crash without erasing partial evidence.
    folder = output / "evaluation"
    i = 0
    while folder.exists():
        i += 1
        folder = output / f"evaluation-{i}"
    def validation_progress(seen):
        report("validating", cfg.epochs, steps*cfg.epochs,
               val_frames=seen, val_total=len(val))

    if live:
        validation_progress(0)
    main = evaluate(fresh, val, folder, eval_batch, reference=reference,
                    progress=validation_progress if live else None)
    result = dict(**meta, initial=initial_hash, teacher_start=teacher_hash, teacher_end=teacher_end,
                  state_sha256=state_hash, export_sha256=file_sha(raw), reloaded=True,
                  evaluation=folder.name, primary=main)
    if cfg.synthetic:
        result["diagnostic_only"] = evaluate(fresh, val, folder / "score0", cfg.batch,
                                               threshold=0., reference=probe_ref)
        result["predictions_equal_after_reload"] = True
    write_json(output / "summary.json", result)
    if live:
        report("completed", cfg.epochs, steps*cfg.epochs, val_frames=len(val), val_total=len(val))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("fit")
    run.add_argument("--arm", required=True, choices=("A0","M1","M3"))
    run.add_argument("--train", required=True)
    run.add_argument("--classes", nargs="+", required=True)
    run.add_argument("--optical")
    run.add_argument("--initial")
    run.add_argument("--epochs", type=int, default=100)
    run.add_argument("--size", type=int, default=640)
    run.add_argument("--lr", type=float, default=.0025)
    run.add_argument("--seed", type=int, default=17)
    run.add_argument("--resume", action="store_true")
    check = sub.add_parser("evaluate")
    check.add_argument("--weights", required=True)
    for cmd in (run, check):
        cmd.add_argument("--val", required=True)
        cmd.add_argument("--out", required=True)
        cmd.add_argument("--batch", type=int, default=16)
        cmd.add_argument("--device", default="cpu")
    args = parser.parse_args()
    MMLogger.get_current_instance().setLevel(logging.WARNING)
    if args.action == "fit":
        cfg = Config(args.arm, tuple(args.classes), args.size, args.epochs,
                     args.batch, args.seed, args.lr)
        result = fit(cfg, args.train, args.val, args.out, optical=args.optical,
                     initial=args.initial, device=args.device, resume=args.resume)
    else:
        net, meta = load_detector(args.weights, args.device)
        if meta["role"] != "sonar":
            raise ValueError("expected a sonar export")
        val = LitterPairs(args.val, net.classes, meta["config"]["size"], sonar_only=True,
                          input_format=meta["config"].get("input_format", "rgb01"))
        result = evaluate(net, val, args.out, args.batch)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
