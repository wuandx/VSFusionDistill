import os,json
from collections import Counter
from statistics import median
from audit import OUT,DATA,EXP,read,write
from hashlib import sha256

def overview(rows):
    return dict(n=len(rows),class_disagreement=sum(r["old_cat"]!=r["pseudo_cat"] for r in rows),
                below50=sum(r["iou"]<.50 for r in rows),below75=sum(r["iou"]<.75 for r in rows),
                below90=sum(r["iou"]<.9 for r in rows),median_iou=median(r["iou"] for r in rows),
                median_center_px=median(r["center_px"] for r in rows),median_area_ratio=median(r["area_ratio"] for r in rows),
                area_larger=sum(r["area_ratio"]>1 for r in rows),
                median_width_ratio=median(r["width_ratio"] for r in rows),
                median_height_ratio=median(r["height_ratio"] for r in rows),visual=Counter(r["visual"] for r in rows))

def main():
    rows=read(OUT/"pairs.json"); votes=read(OUT/"visual-review.json")
    assert len(votes)==24
    for r in rows:
        idx=r["n"]-1
        row,reason=votes[str(idx//12+1)]
        assert len(row)==min(12,286-idx//12*12)
        r.update(visual=row[idx%12],page_observation=reason)
    splits={"all":rows,"wrong_class":[r for r in rows if r["old_cat"]!=r["pseudo_cat"]],
            "same_class":[r for r in rows if r["old_cat"]==r["pseudo_cat"]],
            "iou_below75":[r for r in rows if r["iou"]<.75]}
    summary={k:overview(v) for k,v in splits.items()}
    prior=read(EXP/"train-label-agreement.json")["all"]
    for k in ("n","median_iou","below50","below75","below90","class_disagreement"):
        assert abs(prior[k]-summary["all"][k])<1e-12
    write(OUT/"audit-summary.json",summary)
    write(OUT/"reviewed-pairs.json",rows)
    write(OUT/"audit-lock.json",{k:sha256((OUT/k).read_bytes()).hexdigest() for k in
          ["protocol.md","pairs.json","visual-review.json","reviewed-pairs.json","audit-summary.json"]})
    for r in rows:
        r["src"]=os.path.relpath(DATA/r["src"],OUT).replace(os.sep,"/")
        assert (OUT/r["src"]).is_file()
    template=(OUT/"viewer-template.html").read_text("utf8")
    (OUT/"index.html").write_text(template.replace("__DATA__",json.dumps(rows,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")),"utf8")

if __name__=="__main__":main()

