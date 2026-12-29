"""Run one pre-registered Core210 loss-component ablation with the original stage-two engine."""
import argparse
import math
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PARENT = HERE.parents[1]
sys.path.insert(0, str(PARENT))
# The parent engine imports the archived core210/run.py. Keep it ahead of this
# script's directory so its legacy import resolves to that archived module.
import stage2


def same_number(left, right):
    return math.isclose(float(left), float(right), rel_tol=1e-6, abs_tol=1e-6)


def attach_ablation(term, original_c, original_a, out):
    original_step = stage2.step_losses
    other = "obj" if term == "cls" else "cls"

    def losses(model, sonar, kd, camera, verify):
        hard, soft, _ = original_step(model, sonar, kd, camera, verify=False)
        enabled = soft["kd/loss_" + term]
        removed = soft.pop("kd/loss_" + other)
        # Only keys containing "loss" are summed by stage2. Keep the original
        # magnitude for the audit without adding it or its gradient to training.
        soft["kd/diagnostic_" + other] = removed.detach()
        assert enabled.requires_grad and not soft["kd/diagnostic_" + other].requires_grad
        norms = {}
        if verify:
            for arm in (original_c, original_a):
                assert set(hard) == set(arm["hard"])
                assert all(same_number(hard[k].detach(), arm["hard"][k]) for k in hard)
            assert same_number(enabled.detach(), original_c["soft"]["kd/loss_" + term])
            assert same_number(removed.detach(), original_c["soft"]["kd/loss_" + other])
            for key in ("kd/mean_pairs", "kd/active_fraction", "kd/teacher_candidates", "kd/student_candidates"):
                assert same_number(soft[key], original_c["soft"][key])
            assert soft["kd/mean_pairs"].item() > 0
            assert not kd.teacher.training and all(not p.requires_grad and p.grad is None for p in kd.teacher.parameters())
            head = model.uncoupled_sonar_head
            soft_total = sum(v for k, v in soft.items() if "loss" in k)
            assert same_number(soft_total.detach(), enabled.detach())
            gradient_norms = {}
            for branch in ("obj", "cls"):
                layers = getattr(head, "multi_level_conv_" + branch)
                grads = stage2.torch.autograd.grad(soft_total, tuple(layers.parameters()),
                                                  retain_graph=True, allow_unused=True)
                norm = math.sqrt(sum(g.detach().square().sum().item() for g in grads if g is not None))
                assert math.isfinite(norm) and ((norm > 0) if branch == term else (norm == 0))
                gradient_norms[branch] = norm
            assert same_number(gradient_norms[term], original_c["kd_gradient_norm"][term])
            norms[term] = gradient_norms[term]
            stage2.save(out/"gradient-audit.json", dict(term=term, excluded_term=other,
                optical_gradient_norm=gradient_norms, enabled_unscaled=enabled.item(),
                excluded_unscaled=removed.item(), teacher_frozen=True,
                parent_A_C_hard_loss_checked=True, parent_C_full_response_checked=True))
        return hard, soft, norms

    stage2.step_losses = losses


def check_receipt(folder, references, term):
    receipt = stage2.read(folder / "complete.json")
    shared = ("seed", "budget", "updates", "total_updates", "initial_sha256", "schedule_sha256",
              "visits_sha256", "mask_sha256", "pseudo_sha256", "members_sha256", "core_sha256",
              "validation_sha256", "gt_sha256", "valid_visits", "gpu", "torch", "code_sha256")
    for old in references:
        assert all(receipt[key] == old[key] for key in shared)
        for field in ("visited", "mask", "initial_sha256", "sonar_targets"):
            assert receipt["first_batch"][field] == old["first_batch"][field]
    assert receipt["teacher_sha256"] == references[1]["teacher_sha256"] == stage2.TEACHER_SHA
    assert receipt["kd_pairs"] > 0 and receipt["kd_positive_gradient"] is True
    for filename, field in (("predictions.json", "predictions_sha256"), ("raw.pth", "weight_sha256")):
        assert stage2.sha(folder / filename) == receipt[field]
    ids = stage2.read(folder / "evaluated-ids.json")
    assert len(ids) == 725 and ids == sorted(row["id"] for row in stage2.read(stage2.VAL_GT)["images"])
    stage2.save(folder / "component-verified.json", dict(term=term, excluded="obj" if term=="cls" else "cls",
                component_sha256=stage2.sha(Path(__file__)), comparisons=list(shared), matched=True,
                gradient_audit=stage2.read(folder/"gradient-audit.json"), endpoint_sha256=stage2.sha(folder/"complete.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("term", choices=("cls", "obj"))
    parser.add_argument("seed", type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    base = HERE / (args.term + "-only")
    base.mkdir(parents=True, exist_ok=True)
    # Directory links give stage2 a separate result root while keeping original
    # manifests, starts and schedules byte-identical. Only existing schedules
    # are permitted, so the parent engine never writes into the original tree.
    for name in ("inputs", "shared"):
        link = base / name
        if not link.exists():
            link.symlink_to(PARENT / name, target_is_directory=True)
        assert link.resolve(strict=True) == PARENT / name
    run_path = Path(f"seed-{args.seed}/budget-210")
    assert (PARENT / "shared" / run_path / "schedule.json").is_file()
    old = [stage2.read(PARENT / run_path / arm / "complete.json") for arm in ("a", "c")]
    assert all(r["code_sha256"] == stage2.sha(Path(stage2.__file__)) for r in old)
    out = base / run_path / "c"
    if not (out / "complete.json").exists():
        attach_ablation(args.term, old[1]["first_batch"], old[0]["first_batch"], out)
        stage2.run(SimpleNamespace(budget=210, seed=args.seed, arm="c", run_root=base,
                                   preflight=False, teacher_dir=stage2.TEACHER, workers=2))
    check_receipt(out, old, args.term)
    print(f"Verified {args.term}-only seed {args.seed}, 550 updates and all 725 validation images.", flush=True)


if __name__ == "__main__":
    main()
