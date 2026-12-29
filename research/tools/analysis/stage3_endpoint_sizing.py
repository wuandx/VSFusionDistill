# -*- coding: utf-8 -*-
"""Stage-3 sizing for the sonar-regime KD arms.

Reads the 24 finished stage-2 arms (b0 / c1-orig / c1-zs x seed 0-7) and reports,
per endpoint and per paired contrast: mean, sd, 95% CI half-width, MDE at n=8 and
the n needed for a 1 / 2 / 3 point effect (80% power, two-sided 95%).  Also prints
the across-seed correlation between arms, which decides whether pairing on seed
actually reduces variance.

Also prints three data facts used to decide which of the five schemes the
recording-pairs-sonar-regime-20261212 split can support.
"""
import csv
import glob
import json
import math
import os
import re
import statistics
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S2 = os.path.join(ROOT, "runs", "uxo-sonar-regime-kd-stage2")
FA = os.path.join(S2, "final-analysis.json")
REGIME = os.path.join(ROOT, "DataSet", "paired_scene_coverage_compact", "recording-repartition",
                      "recording-pairs-sonar-regime-20261212")
SPLIT622 = os.path.join(ROOT, "DataSet", "paired_scene_coverage_compact", "recording-repartition",
                        "recording-pairs-6-2-2")

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074,
        23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045,
        30: 2.042, 40: 2.021, 50: 2.009, 60: 2.000, 80: 1.990, 100: 1.984, 120: 1.980}
T80 = {1: 1.376, 2: 1.061, 3: 0.978, 4: 0.941, 5: 0.920, 6: 0.906, 7: 0.896, 8: 0.889,
       9: 0.883, 10: 0.879, 11: 0.876, 12: 0.873, 13: 0.870, 14: 0.868, 15: 0.866,
       16: 0.865, 17: 0.863, 18: 0.862, 19: 0.861, 20: 0.860, 21: 0.859, 22: 0.858,
       23: 0.858, 24: 0.857, 25: 0.856, 26: 0.856, 27: 0.855, 28: 0.855, 29: 0.854,
       30: 0.854, 40: 0.851, 50: 0.849, 60: 0.848, 80: 0.846, 100: 0.845, 120: 0.844}


def tval(tbl, df):
    if df in tbl:
        return tbl[df]
    keys = sorted(tbl)
    if df > keys[-1]:
        return tbl[keys[-1]]
    for k in keys:
        if k >= df:
            return tbl[k]
    return tbl[keys[-1]]


def mde_per_sd(n):
    return (tval(T975, n - 1) + tval(T80, n - 1)) / math.sqrt(n)


def n_for(sd, effect, cap=400):
    for n in range(3, cap + 1):
        if mde_per_sd(n) * sd <= effect:
            return n
    return None


def corr(a, b):
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((x - mb) ** 2 for x in b))
    if sa == 0 or sb == 0:
        return float("nan")
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


# ---------------------------------------------------------------- load arms
arms = {}
for d in sorted(glob.glob(os.path.join(S2, "*-seed*"))):
    name = os.path.basename(d)
    sp = os.path.join(d, "status.json")
    if not os.path.exists(sp):
        continue
    st = json.load(open(sp, encoding="utf-8"))
    kind, seed = name.rsplit("-seed", 1)
    arms[(kind, int(seed))] = st

print("arms loaded:", len(arms))
if arms:
    any_st = next(iter(arms.values()))
    print("status keys:", sorted(any_st.keys()))
    vh = any_st.get("val_history") or {}
    print("val_history epochs:", sorted(vh.keys(), key=lambda x: int(x)))
    if vh:
        k0 = sorted(vh.keys(), key=lambda x: int(x))[0]
        print("  epoch", k0, "keys:", sorted(vh[k0].keys()) if isinstance(vh[k0], dict) else type(vh[k0]))

fa = json.load(open(FA, encoding="utf-8"))
per_arm = fa.get("per_arm", {})
if per_arm:
    k0 = sorted(per_arm.keys())[0]
    print("final-analysis per_arm keys for", k0, ":", sorted(per_arm[k0].keys()))

kinds = ["b0-sonar", "c1-orig", "c1-zs"]
seeds = sorted({s for (_, s) in arms})


def endpoint(kind, seed, name):
    st = arms[(kind, seed)]
    fp = st.get("final_pooled") or {}
    if name in ("pooled_mAP", "pooled_AP50", "pooled_AP75"):
        return fp.get(name.split("_")[1])
    m = re.match(r"last(\d+)_(mAP|AP50|AP75)$", name)
    if m:
        k, key = int(m.group(1)), m.group(2)
        vh = st.get("val_history") or {}
        eps = sorted(vh.keys(), key=lambda x: int(x))[-k:]
        vals = []
        for e in eps:
            v = vh[e]
            if isinstance(v, dict) and "d0" in v:
                v = v["d0"]
            if isinstance(v, dict) and key in v:
                vals.append(v[key])
        return statistics.fmean(vals) if len(vals) == k else None
    m = re.match(r"cls_(mAP|AP50|AP75)$", name)
    if m:
        key = m.group(1)
        pc = st.get("final_per_class") or {}
        vals = [v[key] for v in pc.values() if isinstance(v, dict) and key in v]
        return statistics.fmean(vals) if vals else None
    m = re.match(r"op_(r50_hit|wrong_top1|wrong_top1_iou50|miss|unmatched_fp|R50)$", name)
    if m:
        ov = (st.get("final_fixed_op") or {}).get("overall") or {}
        return ov.get(m.group(1))
    pa = per_arm.get(f"{kind}-seed{seed}", {})
    if name in ("unseen_AP50", "unseen_R50", "per_recording_mean_AP50"):
        return pa.get(name)
    return None


def scale(name):
    return 100.0 if not name.startswith("op_") or name == "op_R50" else 1.0


print("\n=== per-arm pooled readings (percent) ===")
print(f"{'arm':16s} " + " ".join(f"seed{s}" for s in seeds))
for kind in kinds:
    row = []
    for s in seeds:
        v = endpoint(kind, s, "pooled_mAP")
        row.append(f"{v*100:6.2f}" if v else "   n/a")
    print(f"{kind:16s} " + " ".join(row))

print("\n=== paired contrasts ===")
hdr = (f"{'endpoint':22s} {'contrast':10s} {'n':>2s} {'mean':>7s} {'sd':>6s} {'ciHalf':>6s} "
       f"{'MDE@8':>6s} {'n@1.0':>5s} {'n@2.0':>5s} {'n@3.0':>5s} {'neg':>3s}")
print(hdr)
for name in ["pooled_mAP", "pooled_AP50", "pooled_AP75", "last2_mAP", "last3_mAP",
             "last2_AP50", "last3_AP50", "cls_mAP", "cls_AP50",
             "unseen_AP50", "unseen_R50", "per_recording_mean_AP50",
             "op_R50", "op_r50_hit", "op_wrong_top1", "op_wrong_top1_iou50", "op_miss",
             "op_unmatched_fp"]:
    for a, b in [("c1-orig", "b0-sonar"), ("c1-zs", "b0-sonar"), ("c1-zs", "c1-orig")]:
        deltas = []
        for s in seeds:
            va, vb = endpoint(a, s, name), endpoint(b, s, name)
            if va is None or vb is None:
                deltas = None
                break
            deltas.append((va - vb) * scale(name))
        if not deltas:
            continue
        n = len(deltas)
        mean = statistics.fmean(deltas)
        sd = statistics.stdev(deltas) if n > 1 else float("nan")
        ci = tval(T975, n - 1) * sd / math.sqrt(n)
        neg = sum(1 for x in deltas if x < 0)
        print(f"{name:22s} {a[3:] + '-' + b[3:]:10s} {n:2d} {mean:7.2f} {sd:6.2f} {ci:6.2f} "
              f"{mde_per_sd(8) * sd:6.2f} {str(n_for(sd, 1.0)):>5s} {str(n_for(sd, 2.0)):>5s} "
              f"{str(n_for(sd, 3.0)):>5s} {neg:3d}")

print("\n=== across-seed correlation on pooled mAP (does pairing help?) ===")
series = {k: [endpoint(k, s, "pooled_mAP") for s in seeds] for k in kinds}
for k in kinds:
    print(f"  sd({k}) = {statistics.stdev(series[k]) * 100:.2f}")
for a, b in [("b0-sonar", "c1-orig"), ("b0-sonar", "c1-zs"), ("c1-orig", "c1-zs")]:
    print(f"  corr({a}, {b}) = {corr(series[a], series[b]):.3f}")

# ------------------------------------------------- data facts for schemes
print("\n=== fact 1: aris_frame <-> sd_frame mapping (scheme 4 feasibility) ===")
rec = defaultdict(list)
for line in open(os.path.join(SPLIT622, "pairs.jsonl"), encoding="utf-8"):
    r = json.loads(line)
    if r.get("sd_frame") is not None:
        rec[r["recording"]].append((r["aris_frame"], r["sd_frame"]))
mono, slopes, resid = 0, [], []
for k, v in rec.items():
    v.sort()
    if len(v) < 5:
        continue
    if all(v[i + 1][1] >= v[i][1] for i in range(len(v) - 1)):
        mono += 1
    ar = [x[0] for x in v]
    sd = [x[1] for x in v]
    if ar[-1] > ar[0]:
        sl = (sd[-1] - sd[0]) / (ar[-1] - ar[0])
        slopes.append(sl)
        # residual of a straight-line fit through the endpoints
        for a, s in v:
            resid.append(abs(s - (sd[0] + sl * (a - ar[0]))))
print(f"  recordings with sd_frame: {len(rec)}; sd_frame monotonic in aris_frame: {mono}")
if slopes:
    print(f"  sd_frame per aris_frame slope: min {min(slopes):.3f} / median "
          f"{statistics.median(slopes):.3f} / max {max(slopes):.3f}")
    resid.sort()
    print(f"  |residual| from straight line: median {resid[len(resid)//2]:.1f} "
          f"p90 {resid[int(len(resid)*0.9)]:.1f} max {resid[-1]:.1f} (sd_frame units)")

print("\n=== fact 2: 6-2-2 train regime x category (is regime a class shortcut?) ===")
reg_csv = os.path.join(REGIME, "records.csv")
reg_csv = os.path.join(REGIME, "recordings.csv")
regime_of, cat_of = {}, {}
with open(reg_csv, encoding="utf-8-sig", newline="") as f:
    rd = csv.DictReader(f)
    print("  regime csv columns:", rd.fieldnames)
    for row in rd:
        key = row.get("recording") or row.get("recording_id")
        regime_of[key] = row.get("sonar_regime") or ""
        cat_of[key] = row.get("category") or row.get("class") or ""
role622 = {}
with open(os.path.join(SPLIT622, "recordings.csv"), encoding="utf-8-sig", newline="") as f:
    rd = csv.DictReader(f)
    for row in rd:
        key = row.get("recording") or row.get("recording_id")
        role622[key] = row.get("role") or ""
cnt = defaultdict(int)
for line in open(os.path.join(SPLIT622, "pairs.jsonl"), encoding="utf-8"):
    r = json.loads(line)
    cnt[(role622.get(r["recording"], "?"), cat_of.get(r["recording"], "?"),
         regime_of.get(r["recording"], "?"))] += 1
tab = defaultdict(lambda: defaultdict(int))
for (role, cat, reg), c in cnt.items():
    tab[role][(cat, reg)] += c
for role in ("train", "val", "test"):
    if role not in tab:
        continue
    tot = sum(tab[role].values())
    print(f"  -- {role} ({tot} pairs)")
    for (cat, reg), c in sorted(tab[role].items(), key=lambda x: (-x[1], x[0])):
        print(f"     {cat:24s} {reg:20s} {c:5d}  ({100*c/tot:4.1f}%)")

print("\n=== fact 3: disk and checkpoints ===")
try:
    du = os.statvfs(ROOT) if hasattr(os, "statvfs") else None
except Exception:
    du = None
import shutil
u = shutil.disk_usage(ROOT)
print(f"  free {u.free/2**30:.1f} GiB of {u.total/2**30:.1f} GiB on the workspace volume")
for pat in [os.path.join(S2, "*", "*.pth"), os.path.join(ROOT, "runs", "uxo-sonar-regime-kd", "*", "*.pth"),
            os.path.join(ROOT, "runs", "uxo-sonar-regime-shift", "tcam", "*.pth")]:
    hits = sorted(glob.glob(pat))
    print(f"  {os.path.relpath(pat, ROOT)}: {len(hits)} files")
    for h in hits[:6]:
        print(f"     {os.path.basename(h):34s} {os.path.getsize(h)/2**20:8.1f} MiB  {os.path.basename(os.path.dirname(h))}")

print("\n=== fact 4: doc line counts ===")
for rel in ["handoff.md", "experiment/evaluation.md", "experiment/results.md",
            "experiment/plans/uxo-sonar-regime-kd-stage2.md", "experiment/plans/uxo-sonar-regime-kd.md",
            "experiment/plans/uxo-sonar-regime-shift.md"]:
    p = os.path.join(ROOT, rel)
    if os.path.exists(p):
        with open(p, encoding="utf-8", errors="replace") as f:
            n = sum(1 for _ in f)
        print(f"  {rel}: {n} lines")
    else:
        print(f"  {rel}: MISSING")
