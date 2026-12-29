"""Freeze Core315 IDs first; project only those review rows, then stage native sonar pixels."""
import argparse
import hashlib
import json
import mmap
import os
from collections import Counter, defaultdict
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ROOT = BASE.parents[1]
INPUTS = HERE / "inputs"
LOADER = HERE / "loader"
SALT = "sonar-budget/mechanisms/core315/v1"


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def frozen(path, value):
    if path.exists():
        assert read(path) == value, f"frozen artifact differs: {path}"
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def rank(key):
    return hashlib.sha256((SALT + "/" + key).encode()).digest()


def project_allowed(ids):
    """Seek each authorized sample ID and decode just its JSON object."""
    selected = {}
    with (BASE / "inputs/core420.json").open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as m:
        for sid in ids:
            needle = ('"sample_id": ' + json.dumps(sid)).encode()
            loc = m.find(needle)
            assert loc >= 0
            start, stop = m.rfind(b"{", 0, loc), m.find(b"}", loc)
            assert 0 <= start < loc < stop
            row = json.loads(m[start:stop+1])
            assert row["sample_id"] == sid
            selected[sid] = row
    return selected


def choose_ids(train, small):
    by_id = {r["image_id"]: r for r in train}
    rec_class = {}
    for r in small:
        rec = by_id[r["image_id"]]["recording"]
        assert rec_class.setdefault(rec, r["category_id"]) == r["category_id"]
    assert len(rec_class) == 25
    groups = defaultdict(lambda: defaultdict(list))
    u = {}
    for n in (210, 420):
        p = BASE / f"shared/seed-0/budget-{n}/stage1/unlabelled-ids.json"
        u[n] = set(read(p))
        assert len(u[n]) == 2091-n and u[n] <= by_id.keys()
    assert u[420] < u[210] and {r["image_id"] for r in small} == by_id.keys()-u[210]
    for i in sorted(u[210]-u[420]):
        rec = by_id[i]["recording"]
        groups[rec_class[rec]][rec].append(by_id[i]["sample_id"])
    picks, bins = [], {}
    for cat in (1, 2, 3):
        members = groups[cat]
        total = sum(map(len,members.values()))
        assert total == 70
        quota = {rec: 35*len(vals)//total for rec, vals in members.items()}
        residual = sorted(members, key=lambda rec: (-(35*len(members[rec])%total), rank("recording/"+rec)))
        for rec in residual[:35-sum(quota.values())]:
            quota[rec] += 1
        assert sum(quota.values()) == 35 and min(quota.values()) >= 1
        for rec in sorted(members):
            ids = sorted(members[rec], key=lambda sid: rank("sample/"+sid))[:quota[rec]]
            bins[rec] = dict(category_from_core210=cat, candidates=len(members[rec]), quota=quota[rec], selected=ids)
            picks.extend(ids)
    assert len(set(picks)) == 105 and len(bins) == 25
    return picks, bins


def prepare():
    owner = read(BASE/"inputs/freeze.json")
    for name in ("core210","core420","train2091","val725"):
        assert sha(BASE/f"inputs/{name}.json") == owner["files"][name]
    small = read(BASE/"inputs/core210.json")
    train, val = (read(BASE/f"inputs/{k}.json") for k in ("train2091","val725"))
    train_by_sid = {r["sample_id"]:r for r in train}
    picks, bins = choose_ids(train,small)
    frozen(INPUTS/"selection.json", dict(salt=SALT, stratification="per-class proportionate largest remainder by recording",
           rounding_tie="SHA256(salt + /recording/ + recording)", within_recording="ascending SHA256(salt + /sample/ + sample_id)",
           candidate_ids_source="mother Core210 unlabelled IDs minus Core420 unlabelled IDs",
           class_source="recording classes recovered from the 210 already allowed labels",
           new_ids=picks, by_recording=bins))
    selected = project_allowed([r["sample_id"] for r in small]+picks)
    assert all(row == selected[row["sample_id"]] for row in small)
    core = small+[selected[k] for k in picks]
    assert len(core) == len({r["sample_id"] for r in core}) == 315
    assert Counter(r["category_id"] for r in core) == {1:105,2:105,3:105}
    assert all(selected[k]["category_id"] == bins[train_by_sid[k]["recording"]]["category_from_core210"] for k in picks)
    for r in core:
        i = train_by_sid[r["sample_id"]]
        x,y,w,h = r["bbox"]
        assert i["image_id"] == r["image_id"] and 0 <= x < x+w <= i["width"] and 0 <= y < y+h <= i["height"]
    frozen(INPUTS/"core315.json",core)
    for name in ("train2091","val725"):
        dest = INPUTS / (name+".json")
        if not dest.exists():
            shutil.copyfile(BASE/"inputs"/dest.name,dest)
        assert sha(dest) == owner["files"][name]
    frozen(INPUTS/"freeze.json",dict(recordings=owner["recordings"], val_gt_sha256=owner["val_gt_sha256"],
           files={k:sha(INPUTS/(k+".json")) for k in ("core315","train2091","val725")},
           selection_sha256=sha(INPUTS/"selection.json"), source_core420_sha256=owner["files"]["core420"],
           n_core=315, n_unlabelled=1776, n_val=725, unselected_training_annotations_decoded=0,
           added_labels_projected=105, original_labels_verified=210, test_content_read=False))
    run_info = read(BASE/"manifest.json")
    frozen(HERE/"manifest.json",dict(experiment="sonar-budget-mid315",budget=315,
           teacher_sha256=run_info["teacher_sha256"], validation_receipt_sha256=owner["val_gt_sha256"],
           source_protocol_sha256=sha(ROOT/"experiment/plans/sonar-budget-mechanisms.md"),
           parent_recipe_sha256={k:sha(BASE/k) for k in ("stage1.py","stage2.py","verify_pair.py")},
           runs=[dict(seed=s,budget=315,arm=arm,folder=f"shared/seed-{s}/budget-315/stage1" if arm=="supervised" else f"seed-{s}/budget-315/{arm.lower()}")
                 for s in range(3) for arm in ("supervised","A","C")]))
    allowed = {r["sample_id"]: r for r in core}
    hardlinks = LOADER/"sonar"
    hardlinks.mkdir(parents=True,exist_ok=True)
    scopes = dict(core315=[train_by_sid[s] for s in allowed],
                  unlabelled315=[train_by_sid[s] for s in sorted(train_by_sid.keys()-allowed.keys())],val725=val)
    for role, records in scopes.items():
        payload = []
        for r in records:
            sid = r["sample_id"]
            im = ROOT/r["fp_sonar"]
            local = hardlinks / im.name
            if not local.exists():
                os.link(im,local)
            assert os.path.samefile(im,local) and sha(local) == r["sonar_sha256"]
            assert sha(ROOT/r["fp_camera"]) == r["camera_sha256"]
            target = allowed[sid] if role == "core315" else None
            payload.append(dict(sample_id=sid,recording=r["recording"],role="train" if target else "val",
                   scene_id="sonar",width=r["width"],height=r["height"],fp_camera=None,fp_sonar="sonar/"+im.name,
                   boxes_camera=[],boxes_sonar=[target["bbox"]] if target else [[0,0,1,1]],
                   labels_camera=[],labels_sonar=[target["category_id"]-1] if target else [0],
                   deg_level="d0",deg_seed=0,coco_sonar_image_id=r["image_id"]))
        frozen(LOADER/(role+".json"),payload)
    print("Core315 frozen; 25 train and 9 val recordings; 105 new archived labels, 1776 unlabelled.")


def release_pixel_links():
    """Remove only this run's proven extra hard links, after all nine endpoints pass."""
    assert read(HERE/"queue-complete.json")["second_stage_endpoints"] == 6
    dest = (LOADER/"sonar").resolve()
    assert dest.is_relative_to(HERE.resolve())
    originals = [*read(INPUTS/"train2091.json"), *read(INPUTS/"val725.json")]
    expected = {Path(row["fp_sonar"]).name:(ROOT/row["fp_sonar"],row["sonar_sha256"]) for row in originals}
    assert len(expected) == 2816
    for link in dest.iterdir() if dest.is_dir() else ():
        assert link.is_file() and not link.is_symlink() and link.resolve().parent == dest
        src, fingerprint = expected[link.name]
        assert not src.resolve().is_relative_to(dest) and os.path.samefile(link,src) and sha(src)==fingerprint
        link.unlink()
    if dest.is_dir():
        dest.rmdir()
    assert all(src.is_file() and sha(src)==fingerprint for src,fingerprint in expected.values())


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release-pixel-links",action="store_true")
    if ap.parse_args().release_pixel_links:
        release_pixel_links()
    else:
        prepare()
