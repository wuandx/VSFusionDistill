"""Evaluate the two class-corrected C endpoints against their paired A/C controls."""
from pathlib import Path

from evaluate import (
    Config, EXP, FULL, MODELS, OUT, import_modules_from_strings,
    install_nms_cpu_fallback, loader, measure, read, register_all_modules,
    torch, verify_labels, w,
)


def endpoint(seed, labels):
    run = f"corrected-c-{seed}"
    release = EXP / "evidence" / run
    done = read(release / "complete.json")
    base = read(EXP / "evidence" / f"mixed-c-{seed}" / "complete.json")
    for field in ("membership", "eval_members", "initial", "orders_sha256", "seed",
                  "steps", "freeze_sha256", "teacher_sha256"):
        assert done[field] == base[field], (run, field)
    assert done["steps"] == 2400 and done["seed"] == seed
    assert done["freeze_sha256"] == w.sha(EXP / "freeze.json")
    assert done["teacher_sha256"] == read(EXP / "evidence/camera/complete.json")["weight_sha256"]
    assert done["membership"] == labels["members"] and done["eval_members"] == w.F["val"]
    weight = Path(done["weights"])
    assert w.sha(weight) == done["weight_sha256"]
    assert w.sha(release / "predictions.json") == done["predictions_sha256"]
    orders = weight.parent / "orders.txt"
    assert w.sha(orders) == done["orders_sha256"] and len(orders.read_text().splitlines()) == 50
    assert read(weight.parent / "progress.json") == dict(epoch=50, step=2400)
    def normalized_config(record):
        cfg = Path(record["config"])
        return cfg.read_text().replace(str(cfg.parent), "{RUN}")
    assert normalized_config(done) == normalized_config(base)
    for side in ("sonar", "camera"):
        verify_labels(weight.parent / "data" / f"{side}-train-dataset.json", side,
                      labels["members"], w.F, labels["labels"] if side == "sonar" else None)
    return done


def main():
    lock = FULL / "lock.json"
    for file, checksum in read(lock)["files"].items():
        assert w.sha(FULL / file) == checksum
    labels_path = EXP / "pseudo-final-class-corrected-8.json"
    assert w.sha(labels_path) == "a7b05f82eec72255875160cfbd7cdf78fe75687776fdcd3998238affb8831de6"
    labels = read(labels_path)
    members = read(FULL / "members.json")["hashes"]
    initial = w.F["val"]
    extra = sorted(set(members) - set(initial))
    assert len(initial) == 54 and len(extra) == 671 and len(members) == 725
    references = {}
    for key, file in (("old", "old-725.coco.json"), ("v1", "continuous-echo-725-v1.coco.json")):
        data = read(FULL / file)
        anns = {a["image_id"]: a for a in data["annotations"]}
        rows, boxes = {}, {}
        for image in data["images"]:
            sample, image_id = image["sample"], image["id"]
            rows[sample] = dict(image_id=image_id, cat=anns[image_id]["category_id"],
                                sonar=dict(size=[image["width"], image["height"]]))
            boxes[sample] = anns[image_id]["bbox"]
            if sample in extra:
                w.F["rows"][sample] = dict(image_id=image_id)
        assert set(rows) == set(members) and len(anns) == 725
        references[key] = (dict(rows=rows), boxes)

    register_all_modules()
    import_modules_from_strings(**w.template("a").custom_imports)
    install_nms_cpu_fallback()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    prior_spec = loader(initial, "prior", members)
    extra_spec = loader(extra, "extra", members)
    original = read(FULL / "scores.json")
    controls = read(OUT / "scores.json")
    assert original["lock"] == controls["val_lock"] == w.sha(lock)
    scores, checks = {}, {}
    for seed in (0, 1):
        done = endpoint(seed, labels)
        name = done["name"]
        model = MODELS.build(Config.fromfile(done["config"], import_custom_modules=False).model)
        model.load_state_dict(torch.load(done["weights"], map_location="cpu", weights_only=True)["state_dict"])
        model.cuda().eval()
        prior = read(EXP / "evidence" / name / "predictions.json")
        assert w.predict(model, prior_spec, initial, "sonar") == prior
        preds = prior + w.predict(model, extra_spec, extra, "sonar")
        path = OUT / "predictions" / f"{name}.json"
        w.save(path, preds)
        del model
        scores[name] = {key: measure(truth, boxes, preds) for key, (truth, boxes) in references.items()}
        for arm in ("a", "c"):
            control = f"mixed-{arm}-{seed}"
            scores[control] = {key: original["scores"][key]["full"][control] for key in references}
        corrected_a = f"pseudo-box-a-{seed}"
        scores[corrected_a] = controls["scores"][corrected_a]
        checks[name] = {key: done[key] for key in ("weight_sha256", "orders_sha256", "initial", "teacher_sha256", "steps", "seed")}
        checks[name]["predictions_sha256"] = w.sha(path)
        print("Verified", name, scores[name], flush=True)
    w.save(OUT / "corrected-c-scores.json", dict(scores=scores, checks=checks, val_lock=w.sha(lock),
           train_labels=w.sha(labels_path), original_scores=w.sha(FULL / "scores.json"),
           a_scores=w.sha(OUT / "scores.json")))


if __name__ == "__main__":
    main()
