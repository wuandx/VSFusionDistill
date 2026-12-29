"""CPU-only, synthetic-only wiring check. No formal training CLI or checkpoints."""
import hashlib
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader
from mmengine.logging import MMLogger
import mmcv
import mmdet

from .data import LitterPairs, collate
from .model import LitterDetector, make_optimizer, objective

CLASSES = ("bottle", "can", "bag", "net")


def fixtures(root):
    rng = np.random.default_rng(73)
    rows = []
    # Three objects per view. Repeated IDs in different samples are intentional.
    for i in range(6):
        row = dict(sample_id=f"mock-{i}", recording="synthetic-only")
        for optical, key in enumerate(("sonar", "optical")):
            if i == 4 and optical:
                continue
            image = Image.fromarray(rng.integers(0, 50, (112, 128, 3), dtype=np.uint8))
            draw = ImageDraw.Draw(image)
            objects = []
            for j, (x, y) in enumerate(((6, 8), (74, 15), (40, 65))):
                if i == 5:
                    break
                x += optical * 6
                box = [x, y, x + 34, y + 38]
                color = (210, 160, 70) if optical else (165, 165, 165)
                if j == 1:
                    draw.ellipse(box, fill=color)
                else:
                    draw.rectangle(box, outline=color, width=5)
                pair_id = None if j == 2 and i % 2 else str(j)
                objects.append(dict(xyxy=box, pair_id=pair_id, category=CLASSES[(i+j) % 4]))
            name = f"{key}-{i}.png"
            image.save(root / name)
            row[key] = dict(image=name, objects=objects[::-1] if optical else objects)
        rows.append(row)
    manifest = root / "synthetic.jsonl"
    manifest.write_text("".join(json.dumps(x)+"\n" for x in rows), encoding="utf-8")
    return manifest


def digest(net, parameters_only=False):
    h = hashlib.sha256()
    items = net.named_parameters() if parameters_only else net.state_dict().items()
    for name, x in items:
        h.update(name.encode())
        h.update(x.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def check_arm(arm, manifest):
    dataset = LitterPairs(manifest, CLASSES, size=128, sonar_only=arm == "A0")
    batch = next(iter(DataLoader(dataset, batch_size=6, collate_fn=collate)))
    torch.manual_seed(17)
    student = LitterDetector(CLASSES)
    teacher = None if arm == "A0" else LitterDetector(CLASSES)
    opt = make_optimizer(student, teacher if arm == "M3" else None, lr=0.0001)
    result = dict(student_initial=digest(student), steps=[])
    if teacher is not None:
        result["teacher_initial"] = digest(teacher)
    for pct in (0., .20, .60):
        opt.zero_grad(set_to_none=True)
        s0 = digest(student, True)
        if teacher is not None:
            t0 = digest(teacher, True)
        total, kd, info = objective(arm, student, teacher, batch, pct)
        assert torch.isfinite(total) and info["sonar_objects"] == 15
        joint = arm == "M3" and pct >= .1
        if arm == "A0" or not pct:
            assert info["paired"] == 0 and not info["kd"] and not info["det_v"]
        else:
            assert 0 < info["paired"] <= 10
            assert bool(info["det_v"]) == joint
            if arm == "M1":
                assert info["paired"] == info["passed"]
        info["kd_grad_norms"] = {}
        if info["passed"]:
            assert info["kd"] > 0
            for side, net in [("sonar", student), ("optical", teacher)]:
                if side == "optical" and not joint:
                    assert not any(p.requires_grad for p in net.parameters())
                    continue
                weights = list(net.head.multi_level_conv_cls.parameters())
                grads = torch.autograd.grad(kd, weights, retain_graph=True, allow_unused=True)
                norm = sum(g.square().sum() for g in grads if g is not None).sqrt()
                assert torch.isfinite(norm) and norm > 0
                info["kd_grad_norms"][side] = float(norm)
        total.backward()
        all_params = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
        grad_norm = torch.nn.utils.clip_grad_norm_(all_params, 35., error_if_nonfinite=True)
        opt.step()
        assert digest(student, True) != s0
        if teacher is not None:
            assert (digest(teacher, True) != t0) == joint
            if not joint:
                assert digest(teacher) == result["teacher_initial"]
        if pct == 0:
            result["student_after_warmup"] = digest(student)
        result["steps"].append(dict(progress=pct, total=float(total.detach()),
                                    grad_norm=float(grad_norm), teacher_updated=joint, **info))
    if arm != "A0":
        assert sum(x["passed"] for x in result["steps"]) > 0
    if arm == "M3":
        assert any(x["paired"] > x["passed"] for x in result["steps"])
    result["teacher_final"] = digest(teacher) if teacher is not None else None
    result["student_final"] = digest(student)
    del teacher, opt
    images = torch.stack([x.sonar.image for x in batch])
    student.eval()
    preds = student.predict(images)
    assert len(preds) == len(batch)
    for p in preds:
        assert torch.isfinite(p.bboxes).all() and torch.isfinite(p.scores).all()
        assert len(p.bboxes) <= 100 and p.bboxes.shape[-1] == 4
    result["sonar_inference_frames"] = len(preds)
    result["decoded_counts"] = [len(x) for x in preds]
    # Random weights usually emit nothing at the normal threshold. Exercise
    # nonempty decode and NMS separately without changing the model's config.
    probe = student.predict(images[:1], score_thr=0.)[0]
    assert student.head.test_cfg.score_thr == .01
    assert 0 < len(probe) <= 100 and torch.isfinite(probe.bboxes).all()
    assert (probe.scores[:-1] >= probe.scores[1:]).all()
    assert torch.isfinite(probe.scores).all() and ((probe.labels >= 0) & (probe.labels < 4)).all()
    result["probe_only_score0_boxes_first_frame"] = len(probe)
    return result


def main():
    if not __debug__:
        raise RuntimeError("smoke checks require assertions enabled")
    torch.set_num_threads(2)
    MMLogger.get_current_instance().setLevel(logging.WARNING)
    with tempfile.TemporaryDirectory(prefix="litter-mock-") as tmp:
        manifest = fixtures(Path(tmp))
        arms = {a: check_arm(a, manifest) for a in ("A0", "M1", "M3")}
    for field in ("student_initial", "student_after_warmup"):
        assert len({r[field] for r in arms.values()}) == 1
    assert arms["M1"]["teacher_initial"] == arms["M3"]["teacher_initial"]
    assert len({r["student_final"] for r in arms.values()}) == 3
    print(json.dumps(dict(status="passed", device="cpu", data="synthetic only", size=128,
                          seed=17, torch=torch.__version__, mmcv=mmcv.__version__,
                          mmdet=mmdet.__version__, arms=arms), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
