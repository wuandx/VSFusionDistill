"""Build the sonar-regime candidate split from the frozen 6:2:2 UXO paired release.

Read-only on recording-pairs-6-2-2. Writes a new candidate directory only.
Criterion and per-recording evidence: experiment/archive/uxo-sonar-regime-split/
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
SRC = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
DST = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212"

BOMB, MORTAR, GRENADE = "100lbs_aircraft_bomb", "mortar_shell", "incindiary_grenade"

# Sonar regime per recording, from the contact-sheet review plus per-recording statistics.
REGIME = {
    BOMB: {
        "clean_arc": ["2023-09-20_171105", "2023-09-20_172513", "2023-09-20_173615", "2023-09-20_174200",
                      "2023-09-20_174439", "2023-09-20_175000", "2023-09-20_175506", "2023-09-20_175703",
                      "2023-09-20_180126", "2023-09-20_180506", "2023-09-20_180722", "2023-09-20_181139",
                      "2023-09-20_182317"],
        "multipath_stripe": ["2023-09-20_172851", "2023-09-20_174711", "2023-09-20_175905"],
        "floor_ellipse": ["2023-09-21_155609", "2023-09-21_160146", "2023-09-21_160551"],
        "floor_flyby": ["2023-09-21_161916", "2023-09-21_162055"],
    },
    MORTAR: {
        "bright_large": ["2023-09-21_101416", "2023-09-21_101622", "2023-09-21_102106", "2023-09-21_102909",
                         "2023-09-21_103140", "2023-09-21_104749", "2023-09-21_105017"],
        "gray_fog": ["2023-09-21_101840", "2023-09-21_102500", "2023-09-21_102700", "2023-09-21_103407",
                     "2023-09-21_103728", "2023-09-21_103927", "2023-09-21_105230", "2023-09-21_110049"],
        "fence_stripe": ["2023-09-21_105856"],
    },
    GRENADE: {
        "clean_bright": ["2023-09-21_121327", "2023-09-21_122608", "2023-09-21_122855", "2023-09-21_123841",
                         "2023-09-21_124039", "2023-09-21_124241"],
        "gray_fog": ["2023-09-21_120653", "2023-09-21_120912", "2023-09-21_122337", "2023-09-21_123500",
                     "2023-09-21_124440", "2023-09-21_124735", "2023-09-21_125236", "2023-09-21_125545",
                     "2023-09-21_125924"],
        "heavy_stripe": ["2023-09-21_121124", "2023-09-21_121539", "2023-09-21_124915", "2023-09-21_125048"],
    },
}

# Train keeps only the clear-target regime of each class; the rest leaves train.
KEEP_TRAIN = {
    BOMB: REGIME[BOMB]["clean_arc"],
    MORTAR: REGIME[MORTAR]["bright_large"],
    GRENADE: REGIME[GRENADE]["clean_bright"],
}
MOVE_TO_VAL = ["2023-09-20_175905", "2023-09-21_160551",
               "2023-09-21_103407", "2023-09-21_103728", "2023-09-21_105856",
               "2023-09-21_122337", "2023-09-21_123500", "2023-09-21_121539"]
MOVE_TO_TEST = ["2023-09-21_161916",
                "2023-09-21_103927", "2023-09-21_105230", "2023-09-21_110049",
                "2023-09-21_124440", "2023-09-21_124735", "2023-09-21_124915"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    regime_of = {r: g for groups in REGIME.values() for g, rs in groups.items() for r in rs}
    keep = {r for rs in KEEP_TRAIN.values() for r in rs}

    rows = list(csv.DictReader(open(SRC / "recordings.csv", encoding="utf-8-sig")))
    src_role = {r["recording"]: r["role"] for r in rows}

    new_role = dict(src_role)
    for r in src_role:
        if src_role[r] != "train" or int(next(x["selected_pairs"] for x in rows if x["recording"] == r)) == 0:
            continue
        if r in keep:
            continue
        if r in MOVE_TO_VAL:
            new_role[r] = "val"
        elif r in MOVE_TO_TEST:
            new_role[r] = "test"
        else:
            raise SystemExit(f"train recording {r} is neither kept nor reassigned")

    sample_rec = {}
    for line in (SRC / "pairs.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            sample_rec[d["sample"]] = d["recording"]

    buckets = {"train": [], "val": [], "test": []}
    for role in ("train", "val", "test"):
        for s in (SRC / f"{role}.txt").read_text(encoding="utf-8").split():
            buckets[new_role[sample_rec[s]]].append(s)

    if sum(len(v) for v in buckets.values()) != 4425:
        raise SystemExit("pair total changed")

    DST.mkdir(parents=True, exist_ok=True)
    for role, samples in buckets.items():
        (DST / f"{role}.txt").write_text("\n".join(sorted(samples)) + "\n", encoding="utf-8")

    fields = list(rows[0].keys()) + ["sonar_regime", "role_change"]
    with open(DST / "recordings.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            rec = r["recording"]
            out = dict(r)
            out["role"] = new_role[rec]
            out["sonar_regime"] = regime_of.get(rec, "")
            out["role_change"] = "" if new_role[rec] == src_role[rec] else f"{src_role[rec]}->{new_role[rec]}"
            w.writerow(out)

    counts = {}
    for role, samples in buckets.items():
        by_class = {}
        for s in samples:
            c = next(r["scene"].split("|")[0] for r in rows if r["recording"] == sample_rec[s])
            by_class[c] = by_class.get(c, 0) + 1
        counts[role] = {"pairs": len(samples),
                        "recordings": len({sample_rec[s] for s in samples}),
                        "by_class": by_class}

    manifest = {
        "built_from": str(SRC.relative_to(ROOT)),
        "source_sha256": {n: sha256(SRC / n) for n in
                          ("train.txt", "val.txt", "test.txt", "recordings.csv", "pairs.jsonl", "freeze.json")},
        "criterion": "train keeps only the clear-target sonar regime of each class; every other train "
                     "recording moves to val or test",
        "keep_train_regime": {"100lbs_aircraft_bomb": "clean_arc", "mortar_shell": "bright_large",
                              "incindiary_grenade": "clean_bright"},
        "moved_to_val": MOVE_TO_VAL,
        "moved_to_test": MOVE_TO_TEST,
        "counts": counts,
        "images": "shared with the source release; no image is copied or modified",
        "coco": "not regenerated; derive from the source COCO files by filtering on these sample lists",
    }
    (DST / "split-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    print(json.dumps(counts, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
