import argparse
from pathlib import Path
import shutil
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from prepare import DATA, ROOT, REVIEW, read, write

SPLIT = ROOT / "runs/sonar-teacher-cmold-2655/ap50-followup/flyby/freeze.json"
CORE = REVIEW / "core96/assistant-review-v1/train2091-core86.coco.json"


def main(horizontal_mirror=False):
    import local_worker as worker

    core = read(CORE)
    assert worker.sha(CORE) == "468ca594352844bd347495e4360d36089f4855445b75788620355947401131e3"
    assert worker.sha(SPLIT) == core["train2091_freeze_sha256"]
    split = read(SPLIT)
    train = split["membership"]["train"]
    core_ids = [i["sample"] for i in core["images"]]
    assert len(set(train)) == len(train) == 2091 and len(set(core_ids)) == len(core_ids) == 86
    assert set(core_ids) <= set(train) and not set(train).intersection(split["membership"]["val"])
    core_by_id = {a["image_id"]: a for a in core["annotations"]}
    labels = {i["sample"]: [core_by_id[i["id"]]["bbox"], core_by_id[i["id"]]["category_id"]]
              for i in core["images"]}
    rows = {}
    for item in split["modalities"]["sonar"]["train"]:
        i = item["image"]
        s = i["sample"]
        assert worker.sha(DATA / i["file_name"]) == item["bytes"]
        rows[s] = dict(rec=i["recording"], scene="sonar", image_id=i["id"],
                       sonar=dict(size=[i["width"], i["height"]], path=i["file_name"], sha256=item["bytes"]))
    assert set(rows) == set(train) and len({r["image_id"] for r in rows.values()}) == 2091
    freeze = dict(core=core_ids, train=train, rows=rows, split_sha256=worker.sha(SPLIT),
                  core_sha256=worker.sha(CORE), protocol_sha256=worker.sha(OUT/"protocol.md"))
    if horizontal_mirror:
        assert read(OUT / 'freeze.json') == freeze
    else:
        write(OUT / 'freeze.json', freeze)
    # The common core trainer stages only the supplied labels, then infers on the complement.
    worker.HERE, worker.F, worker.WORK = OUT, freeze, worker.WORK / "train2091-core86"
    name = 'initial-horizontal-mirror' if horizontal_mirror else 'initial'
    worker.train(name, 'core', 0, core_ids, labels, horizontal_mirror=horizontal_mirror)
    release = OUT / 'evidence' / name
    done = read(release/"complete.json")
    weight = Path(done["weights"])
    attempt = weight.parent
    assert done["steps"] == 550 and read(attempt/"progress.json") == dict(epoch=50, step=550)
    if horizontal_mirror:
        baseline = read(OUT / 'evidence/initial/complete.json')
        for key in ('freeze_sha256', 'membership', 'eval_members', 'seed', 'steps', 'initial', 'orders_sha256'):
            assert done[key] == baseline[key], key
        assert all(0 < read(attempt / f'sonar-mirror-{epoch:02d}.json')['flips'] < 86
                   for epoch in range(1, 51))
    staged = read(attempt/"data/sonar-train-dataset.json")
    assert [r["sample_id"] for r in staged] == core_ids
    assert all([r["boxes_sonar"][0],r["labels_sonar"][0]+1] == labels[r["sample_id"]] for r in staged)
    inference = read(attempt/"infer/sonar-inference-dataset.json")
    assert [r["sample_id"] for r in inference] == sorted(set(train)-set(core_ids)) == done["eval_members"]
    assert all(r["boxes_sonar"] == [[0,0,1,1]] and r["labels_sonar"] == [0] and r["scene_id"] == "sonar" for r in inference)
    assert worker.sha(release/"predictions.json") == done["predictions_sha256"]
    for source, dest in [(weight, release/"raw.pth"), (Path(done["config"]), release/"config.py")]:
        if not dest.exists():
            tmp = dest.with_suffix(".tmp")
            shutil.copyfile(source,tmp)
            tmp.replace(dest)
        assert worker.sha(dest) == worker.sha(source)
    assert worker.sha(release/"raw.pth") == done["weight_sha256"]
    print("Verified core=86 inference=2005 epochs=50 steps=550", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train the frozen Core86 initial detector.')
    parser.add_argument('--horizontal-mirror', action='store_true')
    args = parser.parse_args()
    main(args.horizontal_mirror)
