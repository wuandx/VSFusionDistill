"""Verify the two completed students against the shared inputs before the next pair."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    hasher = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(seed, budget):
    manifest = read(HERE / "manifest.json")
    common = HERE / "shared" / f"seed-{seed}" / f"budget-{budget}"
    stage1 = common / "stage1"
    base = HERE / f"seed-{seed}" / f"budget-{budget}"
    a, c = [read(base / arm / "complete.json") for arm in ("a", "c")]
    shared = ("initial_sha256", "code_sha256", "visits_sha256", "schedule_sha256", "valid_visits",
              "pseudo_sha256", "mask_sha256", "members_sha256", "core_sha256", "validation_sha256",
              "gt_sha256", "gpu", "torch")
    check(all(a[k] == c[k] for k in shared), "Paired student evidence differs")
    check(a["initial_sha256"] == digest(stage1 / "raw.pth"), "Student start differs from supervised model")
    check(a["pseudo_sha256"] == digest(stage1 / "pseudo.json"), "Pseudo-label identity differs")
    check(a["gt_sha256"] == manifest["validation_receipt_sha256"], "Wrong validation GT")
    check(a["visits_sha256"] == a["schedule_sha256"], "Not all frozen updates were visited as planned")
    check(a["teacher_sha256"] is None and a["kd_pairs"] == 0, "Wrong pure-sonar control")
    check(c["teacher_sha256"] == manifest["teacher_sha256"] and c["kd_pairs"] > 0, "Inactive or wrong teacher")
    expected_ids = sorted(row["image_id"] for row in read(HERE / "inputs/val725.json"))
    for arm, receipt in (("a", a), ("c", c)):
        folder = base / arm
        check((receipt["arm"], receipt["seed"], receipt["budget"]) == (arm, seed, budget), "Wrong arm")
        check((receipt["updates"], receipt["total_updates"]) == (550, 1100), "Wrong update budget")
        check(digest(folder / "predictions.json") == receipt["predictions_sha256"], "Prediction hash differs")
        check(digest(folder / "raw.pth") == receipt["weight_sha256"], "Checkpoint hash differs")
        check(read(folder / "evaluated-ids.json") == expected_ids, "Val725 coverage differs")
    first_a, first_c = a["first_batch"], c["first_batch"]
    check(all(first_a[k] == first_c[k] for k in ("visited", "mask", "sonar_targets")), "First batch differs")
    ah, ch = first_a["hard"], first_c["hard"]
    check(ah.keys() == ch.keys() and all(math.isclose(x, ch[k], rel_tol=1e-6, abs_tol=1e-6)
                                         for k, x in ah.items()), "Hard loss differs for the first shared batch")
    check(all(math.isfinite(first_c["kd_gradient_norm"][k]) and first_c["kd_gradient_norm"][k] > 0
              for k in ("obj", "cls")), "Missing finite nonzero teacher signal")
    result = dict(seed=seed, budget=budget, updates_per_arm=550, evaluated_frames=725,
                  shared_initial=a["initial_sha256"], paired_visits=a["visits_sha256"],
                  pseudo_sha256=a["pseudo_sha256"], valid_visits=a["valid_visits"], kd_pairs=c["kd_pairs"],
                  passed=True)
    path = base / "pair-verified.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    parser.add_argument("--budget", required=True, type=int, choices=(210, 420))
    options = parser.parse_args()
    verify(options.seed, options.budget)
