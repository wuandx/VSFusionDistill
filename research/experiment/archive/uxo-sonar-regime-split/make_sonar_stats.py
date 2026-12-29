"""Per-recording sonar appearance statistics (read-only) to back the visual grouping."""
import json, csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow/DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2")
CN = {1: "航弹", 2: "迫击炮", 3: "燃烧弹"}

recs = {r["recording"]: r for r in csv.DictReader(open(ROOT / "recordings.csv", encoding="utf-8-sig"))}
imgs, anns = {}, {}
for role in ("train", "val", "test"):
    d = json.load(open(ROOT / f"sonar_{role}_coco.json"))
    for im in d["images"]:
        im["role"] = role; imgs[im["sample"]] = im
    for a in d["annotations"]:
        anns[(role, a["image_id"])] = a

by_rec = defaultdict(list)
for s, im in imgs.items():
    by_rec[im["recording"]].append(im)

rows = []
for rec, frames in sorted(by_rec.items()):
    frames = sorted(frames, key=lambda x: x["sample"])
    step = max(1, len(frames) // 20)
    pick = frames[::step][:20]
    bg_mean, bg_std, stripe, fg_mean, frac, asp = [], [], [], [], [], []
    for fr in pick:
        a = np.asarray(Image.open(ROOT / fr["file_name"]).convert("L"), dtype=np.float32)
        H, W = a.shape
        x, y, w, h = anns[(fr["role"], fr["id"])]["bbox"]
        x0, y0 = int(max(0, x)), int(max(0, y))
        x1, y1 = int(min(W, x + w)), int(min(H, y + h))
        mask = np.ones_like(a, dtype=bool)
        mask[y0:y1, x0:x1] = False
        bg = a[mask]
        bg_mean.append(bg.mean()); bg_std.append(bg.std())
        fg_mean.append(a[y0:y1, x0:x1].mean())
        rowm = np.where(mask, a, np.nan)
        with np.errstate(invalid="ignore"):
            rm = np.nanmean(rowm, axis=1)
        rm = rm[~np.isnan(rm)]
        stripe.append(rm.std())
        frac.append(w * h / (W * H)); asp.append(w / h)
    rows.append(dict(
        cat=anns[(frames[0]["role"], frames[0]["id"])]["category_id"],
        rec=rec, role=recs[rec]["role"], scene=recs[rec]["scene"].split("|", 1)[1],
        n=len(frames), H=frames[0]["height"],
        bg_mean=float(np.mean(bg_mean)), bg_std=float(np.mean(bg_std)),
        stripe=float(np.mean(stripe)), fg_mean=float(np.mean(fg_mean)),
        contrast=float((np.mean(fg_mean) - np.mean(bg_mean)) / max(np.mean(bg_std), 1e-3)),
        frac=float(np.mean(frac)), asp=float(np.mean(asp)),
        gt_w=float(np.median([anns[(f["role"], f["id"])]["bbox"][2] for f in frames])),
        gt_h=float(np.median([anns[(f["role"], f["id"])]["bbox"][3] for f in frames])),
    ))

FEATS = ["bg_mean", "bg_std", "stripe", "contrast", "frac", "asp"]
for cat in (1, 2, 3):
    sub = [r for r in rows if r["cat"] == cat]
    mat = np.array([[r[f] for f in FEATS] for r in sub])
    med = np.median(mat, axis=0)
    mad = np.median(np.abs(mat - med), axis=0) + 1e-6
    z = (mat - med) / (1.4826 * mad)
    dist = np.sqrt((z ** 2).sum(axis=1))
    print(f"\n=== {CN[cat]}  (n={len(sub)} 录音) ===")
    print(f"{'录音':<22}{'role':<7}{'H':>5}{'bg_mean':>9}{'bg_std':>8}{'stripe':>8}{'contrast':>10}{'gt_w':>6}{'gt_h':>6}{'偏离':>7}  场景")
    order = np.argsort(-dist)
    for i in order:
        r = sub[i]
        flag = "  <<<" if dist[i] > 3.0 else ""
        print(f"{r['rec']:<22}{r['role']:<7}{r['H']:>5}{r['bg_mean']:>9.2f}{r['bg_std']:>8.2f}"
              f"{r['stripe']:>8.2f}{r['contrast']:>10.2f}{r['gt_w']:>6.0f}{r['gt_h']:>6.0f}{dist[i]:>7.2f}  {r['scene']}{flag}")

json.dump(rows, open("/tmp/sonar_rec_stats.json", "w"), ensure_ascii=False, indent=1)
