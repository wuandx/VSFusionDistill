import json
import os
from members import OUT, DATA, read

def main():
    gt = read(OUT/"old-725.coco.json")
    images = {i["id"]:i for i in gt["images"]}
    rows = read(OUT/"changes.json")
    by_id = {r["image_id"]:r for r in rows}
    for r in rows:
        im = images[r["image_id"]]
        r.update(src=os.path.relpath(DATA/im["file_name"],OUT).replace(os.sep,"/"),pred={})
        assert (OUT/r["src"]).is_file()
    for path in sorted((OUT/"predictions").glob("*.json")):
        for p in read(path):
            predictions = by_id[p["image_id"]]["pred"]
            k = path.stem
            if k not in predictions or p["score"] > predictions[k]["score"]:
                predictions[k] = p
    page = (OUT/"viewer-template.html").read_text(encoding="utf8")
    data = json.dumps(rows,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    (OUT/"index.html").write_text(page.replace("__DATA__",data),encoding="utf8")

if __name__ == "__main__":
    main()

