"""Check whether dropping a single development recording changes the larger mAP loss."""
from audit import OUT, EXP, read, write
from effects import decompose
from score import measure
from hashlib import sha256

def main():
    full=EXP/"full-dev-725"
    scores=read(OUT/"scores.json"); output={}
    for key,name in [("old","old-725.coco.json"),("v1","continuous-echo-725-v1.coco.json")]:
        data=read(full/name)
        anns={a["image_id"]:a for a in data["annotations"]}
        rows={i["sample"]:dict(rec=i["recording"],image_id=i["id"],cat=anns[i["id"]]["category_id"],
                               sonar=dict(size=[i["width"],i["height"]])) for i in data["images"]}
        recs=sorted({r["rec"] for r in rows.values()})
        assert len(recs)==9
        output[key]={}
        for seed in (0,1):
            values={rec:[] for rec in recs}
            for kind in ("existing","pseudo-class","pseudo-box","mixed"):
                run=f"{kind}-a-{seed}"
                predfile=(full if kind in ("existing","mixed") else OUT)/"predictions"/(run+".json")
                assert sha256(predfile.read_bytes()).hexdigest()==scores["checks"][run]["prediction_sha256"]
                pred=read(predfile)
                for rec in recs:
                    boxes={s:anns[r["image_id"]]["bbox"] for s,r in rows.items() if r["rec"]!=rec}
                    score=measure(dict(rows=rows),boxes,pred)
                    values[rec].append(100*score["mAP"])
            output[key][seed]={r:decompose(v) for r,v in values.items()}
    write(OUT/"leave-one-recording-out.json",output)

if __name__=="__main__":main()

