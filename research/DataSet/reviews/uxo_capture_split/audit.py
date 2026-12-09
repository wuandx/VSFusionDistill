"""Audit coverage after joining GoPro chapters and registered capture groups."""
import csv
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INDEX = ROOT / "DataSet/paired_scene_coverage_compact/bomb-val-test-swap-4787/pairs"
MATCHES = ROOT / "related_work/uxo/sd-fhd-trace/matches.csv"
ROLES = ("train", "val", "test")
AUTHORIZED = {
    "2023-09-20_173329": "pairing_review",
    "2023-09-20_173615": "12_reviewed_pairs",
    "2023-09-21_100927": "pairing_review",
    "2023-09-21_101131": "pairing_review",
    "2023-09-21_110229": "pairing_and_box_review",
    "2023-09-21_110411": "pairing_review",
    **dict.fromkeys((
        "2023-09-20_172513", "2023-09-20_172851", "2023-09-20_175703",
        "2023-09-21_102106", "2023-09-21_102700", "2023-09-21_102909", "2023-09-21_103407",
        "2023-09-21_122337", "2023-09-21_125236", "2023-09-21_125545",
    ), "previously_held_out_pairing_and_box_review"),
}


def read_index(path):
    return json.loads(path.read_text(encoding="utf-8-sig").split("=", 1)[1].strip().removesuffix(";"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(chapter):
    match = re.fullmatch(r"(\d{8})_G[XH]\d{2}(\d{4})\.mp4", chapter)
    assert match is not None, chapter
    return "-".join(match.groups())


def audit_authorized_candidates(published, existing, recordings):
    video_root = INDEX / "unused-videos"
    frame_map_path = video_root / "published-frame-map.json"
    frame_map = json.loads(frame_map_path.read_text(encoding="utf-8"))
    repeat = "2023-09-20_173615"
    previous = "2023-09-20_173329"
    assert "repeat of previous recording" in published[repeat]["notes"].lower()
    assert int(published[repeat]["aris_idx"]) == int(published[previous]["aris_idx"]) + 1
    candidates = {}
    for rec, status in AUTHORIZED.items():
        assert rec not in recordings
        item = published[rec]
        clip = Path(item["gopro_file"])
        source = capture(clip.stem.rsplit("_", 1)[0] + clip.suffix)
        group = "20230920-0010" if rec == previous else source
        assert group in existing
        mapping = frame_map["recordings"][rec]
        assert mapping["arisOnset"] == int(item["aris_onset"])
        assert mapping["goProOffset"] == int(item["gopro_offset"])
        frames = mapping["pairs"]
        assert len(frames) == len({pair[0] for pair in frames})
        video = video_root / f"{rec}-paired.mp4"
        assert video.stat().st_size > 0
        candidates[rec] = dict(
            published_clip=item["gopro_file"], capture=source, source_group=group,
            status=status, mapped_preview_frames=len(frames),
        )
    export = dict(frame_map_sha256=digest(frame_map_path), source_groups_added=0,
                  original_recordings_added_to_frozen_splits=0,
                  candidate_recordings_by_source=dict(Counter(v["source_group"] for v in candidates.values())),
                  recordings=candidates)
    (HERE / "authorized-candidates.json").write_text(
        json.dumps(export, indent=2) + "\n", encoding="utf-8")


def main():
    pairs_path, old_path = INDEX / "pairs.js", INDEX / "source-split.js"
    old = read_index(old_path)
    assert digest(pairs_path) == old["pairsIndexSha256"]
    frozen = read_index(pairs_path)
    assert {role: len(rows) for role, rows in frozen.items()} == dict(zip(ROLES, (4787, 445, 608)))
    with MATCHES.open(encoding="utf-8-sig", newline="") as file:
        published = {Path(row["aris_file"]).name: row for row in csv.DictReader(file)}

    by_recording = defaultdict(list)
    for role, rows in frozen.items():
        for sample, rec, category, scene, *_ in rows:
            by_recording[rec].append((sample, role, category, scene))
    assert len({row[0] for rows in by_recording.values() for row in rows}) == 5840
    assert by_recording.keys() == old["recordings"].keys()

    provenance = {}
    components = {}
    held = {}
    for rec, history in old["recordings"].items():
        rows = by_recording[rec]
        if history["role"] == "hold":
            held[rec] = dict(pairs=len(rows), reason=history["reason"])
            continue
        clip = published[rec]["gopro_file"]
        path = Path(clip)
        chapter = path.stem.rsplit("_", 1)[0] + path.suffix
        assert chapter == history["mother"], rec
        linked = {capture(name) for name in history["group"]} | {capture(chapter)}
        provenance[rec] = dict(chapter=chapter, capture=capture(chapter),
                               registered_capture_ids=sorted(linked), pairs=len(rows),
                               published_clip=clip)
        for member in sorted(linked):
            linked |= components.get(member, set())
        for member in linked:
            components[member] = linked

    groups = {}
    for rec, entry in provenance.items():
        component = "+".join(sorted(components[entry["capture"]]))
        groups.setdefault(component, []).append(rec)
    summaries = {}
    categories = {}
    for key, recordings in sorted(groups.items()):
        rows = [row for rec in recordings for row in by_recording[rec]]
        categories[key] = {scene.split("|")[0] for _, _, _, scene in rows}
        summaries[key] = dict(
            recordings=sorted(recordings), pairs=len(rows),
            chapters=sorted({provenance[rec]["chapter"] for rec in recordings}),
            old_draft_recordings_by_role=dict(Counter(old["recordings"][rec]["role"] for rec in recordings)),
            frozen_pairs_by_role=dict(Counter(role for _, role, _, _ in rows)),
            scenes=dict(sorted(Counter(scene for _, _, _, scene in rows).items())),
        )

    class_totals = Counter(category for classes in categories.values() for category in classes)
    counts = Counter()
    for assignment in itertools.product(ROLES, repeat=len(groups)):
        counts["all_assignments"] += 1
        coverage = {role: Counter() for role in ROLES}
        for key, role in zip(groups, assignment):
            coverage[role].update(categories[key])
        for minimums, name in (
            ((1, 1, 1), "all_classes_each_role"),
            ((1, 2, 2), "all_classes_two_sources_in_val_and_test"),
        ):
            counts[name] += all(coverage[role][category] >= minimum
                                for role, minimum in zip(ROLES, minimums) for category in class_totals)
    assert sum(entry["pairs"] for entry in summaries.values()) == 5723
    assert sum(entry["pairs"] for entry in held.values()) == 117
    output = dict(
        status="infeasible", input_sha256={p.name: digest(p) for p in (pairs_path, old_path, MATCHES)},
        admitted_recordings=len(provenance), admitted_pairs=5723, held=held,
        source_groups=summaries, recordings=provenance, source_groups_per_category=dict(class_totals),
        exhaustive_assignment_counts=dict(counts),
        additional_source_groups_per_category_for_1_2_2={c: max(0, 5 - n) for c, n in class_totals.items()},
    )
    assert counts["all_classes_each_role"] == counts["all_classes_two_sources_in_val_and_test"] == 0
    (HERE / "audit.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    audit_authorized_candidates(published, summaries, by_recording)


if __name__ == "__main__":
    main()
