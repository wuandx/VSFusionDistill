"""Per-recording sonar contact sheets for visual divergence review (read-only)."""
import json, csv, sys
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow/DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2")
OUT = Path("/tmp/sonar_sheets"); OUT.mkdir(exist_ok=True)

CAT = {1: "100lbs_aircraft_bomb", 2: "mortar_shell", 3: "incindiary_grenade"}
CN = {1: "航弹", 2: "迫击炮", 3: "燃烧弹"}

recs = {}
with open(ROOT / "recordings.csv", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        recs[r["recording"]] = r

imgs, anns = {}, {}
for role in ("train", "val", "test"):
    d = json.load(open(ROOT / f"sonar_{role}_coco.json"))
    for im in d["images"]:
        im["role"] = role
        imgs[im["sample"]] = im
    for a in d["annotations"]:
        anns[(role, a["image_id"])] = a

by_rec = defaultdict(list)
for s, im in imgs.items():
    by_rec[im["recording"]].append(im)

CELL_W, CELL_H, NFR, LABEL_W, ROW_H = 96, 220, 7, 168, 226
ROWS_PER_SHEET = 11

def build(cat_id):
    rows = sorted(r for r in by_rec if anns[(by_rec[r][0]["role"], by_rec[r][0]["id"])]["category_id"] == cat_id)
    sheets = [rows[i:i + ROWS_PER_SHEET] for i in range(0, len(rows), ROWS_PER_SHEET)]
    stats = []
    for si, chunk in enumerate(sheets):
        W = LABEL_W + NFR * CELL_W + 8
        H = len(chunk) * ROW_H + 26
        sheet = Image.new("RGB", (W, H), (24, 24, 24))
        dr = ImageDraw.Draw(sheet)
        dr.text((6, 6), f"{CN[cat_id]}  sheet {si+1}/{len(sheets)}   (红框=声呐端GT)", fill=(255, 255, 0))
        for ri, rec in enumerate(chunk):
            y0 = 26 + ri * ROW_H
            frames = sorted(by_rec[rec], key=lambda x: x["sample"])
            step = max(1, len(frames) // NFR)
            pick = frames[::step][:NFR]
            hs = [f["height"] for f in frames]
            ws = [anns[(f["role"], f["id"])]["bbox"][2] for f in frames]
            hh = [anns[(f["role"], f["id"])]["bbox"][3] for f in frames]
            role = recs[rec]["role"]
            col = {"train": (120, 220, 120), "val": (120, 180, 255), "test": (255, 150, 120)}[role]
            dr.text((6, y0 + 4), f"{rec}", fill=col)
            dr.text((6, y0 + 20), f"{role}  n={len(frames)}", fill=col)
            dr.text((6, y0 + 36), f"H={hs[0]}", fill=(230, 230, 230))
            dr.text((6, y0 + 52), f"gt_w~{sorted(ws)[len(ws)//2]:.0f}", fill=(230, 230, 230))
            dr.text((6, y0 + 68), f"gt_h~{sorted(hh)[len(hh)//2]:.0f}", fill=(230, 230, 230))
            sc = recs[rec]["scene"].split("|", 1)[1]
            dr.text((6, y0 + 88), sc, fill=(170, 170, 170))
            stats.append((cat_id, rec, role, len(frames), hs[0], sorted(ws)[len(ws)//2], sorted(hh)[len(hh)//2], sc))
            for ci, fr in enumerate(pick):
                p = ROOT / fr["file_name"]
                im = Image.open(p).convert("RGB")
                d2 = ImageDraw.Draw(im)
                a = anns[(fr["role"], fr["id"])]
                x, y, w, h = a["bbox"]
                d2.rectangle([x, y, x + w, y + h], outline=(255, 40, 40), width=2)
                s = CELL_H / im.height
                im = im.resize((max(1, int(im.width * s)), CELL_H), Image.LANCZOS)
                cx = LABEL_W + ci * CELL_W + (CELL_W - im.width) // 2
                sheet.paste(im, (cx, y0 + 2))
        sheet.save(OUT / f"{cat_id}_{CN[cat_id]}_{si+1}.png")
    return stats

allstats = []
for cid in (1, 2, 3):
    allstats += build(cid)

print(f"{'类别':<8}{'录音':<22}{'role':<7}{'n':>5}{'H':>6}{'gt_w':>7}{'gt_h':>7}  场景")
for cid, rec, role, n, H, gw, gh, sc in allstats:
    print(f"{CN[cid]:<8}{rec:<22}{role:<7}{n:>5}{H:>6}{gw:>7.0f}{gh:>7.0f}  {sc}")
print("\n产物:", sorted(p.name for p in OUT.glob("*.png")))
