"""Compare two KD-off G1 probe traces and record the first observed divergence."""

import argparse
import hashlib
import json
import re
from pathlib import Path


INITIAL = ("model_sha256", "head_sha256", "optimizer_sha256", "rng_sha256")
FIRST_STEP = (
    "sample_ids", "flip_flags", "batch_sha256", "pre_model_sha256", "forward_sha256",
    "det_loss_sha256", "gradient_sha256", "clipped_gradient_sha256", "post_model_sha256",
    "post_optimizer_sha256",
)
EPOCH = ("data_order_sha256", "model_sha256", "optimizer_sha256", "rng_sha256", "kd_scale")


def compare(first, second, full):
    differences = []
    checked = 0

    def check(name, x, y):
        nonlocal checked
        checked += 1
        if name.endswith("_sha256"):
            for value in (x, y):
                if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
                    raise ValueError(f"Invalid digest in {name}")
        if x != y:
            differences.append({"field": name, "left": x, "right": y})

    for trace in (first, second):
        if trace["mode"] != "probe" or trace["status"] != "complete" or trace["kd"] is not None:
            raise ValueError("Both traces must come from completed KD-off probes")
        if trace["test885_accessed"] is not False:
            raise ValueError("Unexpected split access")
    check("seed", first["seed"], second["seed"])
    check("inputs", first["input_sha256"], second["input_sha256"])
    check("determinism", first["determinism"], second["determinism"])
    if full and ({first["precache"], second["precache"]} != {"on", "off"} or
                 any((t["epochs"], t["updates"]) != (10, 3320) for t in (first, second))):
        raise ValueError("Full check requires both cache paths at 3,320 updates")
    if full and first["determinism"] == "strict" and not all(
        t["deterministic_algorithms"] and t["cudnn_deterministic"] for t in (first, second)
    ):
        raise ValueError("Strict probes must enforce deterministic algorithms")
    for section, fields in (("initial_state", INITIAL), ("first_step", FIRST_STEP)):
        for field in fields:
            check(f"{section}.{field}", first[section][field], second[section][field])

    epochs = sorted(first["epoch_audit"], key=int)
    check("epochs", epochs, sorted(second["epoch_audit"], key=int))
    if full and epochs != [str(n) for n in range(1, 11)]:
        raise ValueError("Ten full probe epochs required for release")
    for epoch in epochs:
        left, right = first["epoch_audit"][epoch], second["epoch_audit"][epoch]
        if any(float(data["kd_scale"]) != 0.0 for data in (left, right)):
            raise ValueError(f"KD was active in epoch {epoch}")
        for field in EPOCH:
            check(f"ep{epoch}.{field}", left[field], right[field])

    if full:
        for key in ("mAP", "AP75", "AP85"):
            check(f"epoch10.{key}", first["final_val885"]["metrics"][key], second["final_val885"]["metrics"][key])
        check("prediction_sha256", first["prediction_sha256"], second["prediction_sha256"])
    return {"all_fields_match": not differences, "n_fields_compared": checked,
            "first_difference": differences[0] if differences else None, "differences": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="Require ten epochs and validation")
    args = parser.parse_args()
    if args.first.resolve() == args.second.resolve():
        raise ValueError("Expected distinct runs")
    files = [p.read_bytes() for p in (args.first, args.second)]
    a, b = [json.loads(data) for data in files]
    result = compare(a, b, args.full)
    result["sources"] = [{"path": str(p), "sha256": hashlib.sha256(data).hexdigest()}
                         for p, data in zip((args.first, args.second), files, strict=True)]
    result["ten_epochs_checked"] = args.full
    result["seed"] = a["seed"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output.exists():
        if args.output.read_text() != data:
            raise FileExistsError(args.output)
    else:
        with args.output.open("x") as out:
            out.write(data)
    print(json.dumps({k: v for k, v in result.items() if k not in ("sources", "differences")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
