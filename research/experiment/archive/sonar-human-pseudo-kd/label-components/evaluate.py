from copy import deepcopy
from pathlib import Path
import sys
OUT = Path(__file__).resolve().parent
EXP = OUT.parent
FULL = EXP / "full-dev-725"
sys.path.insert(0,str(EXP))
from prepare import read,write
import local_worker as w
from settle import verify_labels
from score import measure
from mmengine.config import Config
from mmengine.utils import import_modules_from_strings
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
from aodet.cuda_compat import install_nms_cpu_fallback
import torch

def loader(samples,group,member_hashes):
    folder = w.WORK/"full-dev-725"/group
    ann = folder/"sonar-inference-dataset.json"
    staged = read(ann)
    assert [r["sample_id"] for r in staged]==samples
    for r in staged:
        s = r["sample_id"]
        assert r["boxes_sonar"]==[[0,0,1,1]] and r["labels_sonar"]==[0]
        assert r["coco_sonar_image_id"]==w.F["rows"][s]["image_id"]
        assert w.sha(folder/r["fp_sonar"])==member_hashes[s]
    cfg = deepcopy(w.template("a").train_dataloader)
    cfg.dataset.ann_file=str(ann)
    cfg.update(num_workers=0,persistent_workers=False,drop_last=False,sampler=dict(type="DefaultSampler",shuffle=False))
    return cfg

def check_training(run,kind,seed,selected):
    done=read(EXP/"evidence"/run/"complete.json")
    control=read(EXP/"evidence"/f"existing-a-{seed}"/"complete.json")
    for field in ("membership","eval_members","steps","orders_sha256","initial","freeze_sha256","teacher_sha256","seed"):
        assert done[field]==control[field],(run,field)
    assert done["steps"]==2400 and done["membership"]==selected["members"] and done["teacher_sha256"] is None
    path=Path(done["weights"]);refp=Path(control["weights"])
    assert w.sha(path)==done["weight_sha256"] and w.sha(path.parent/"orders.txt")==done["orders_sha256"]
    cfg=Path(done["config"]).read_text().replace(str(path.parent),"{RUN}")
    cfg_ref=Path(control["config"]).read_text().replace(str(refp.parent),"{RUN}")
    assert cfg==cfg_ref,(run,"resolved config differs")
    labels={}
    for s in selected["members"]:
        box,cat=selected["labels"][s]
        row=w.F["rows"][s]
        labels[s]=[box if kind in ("mixed","pseudo-box") else row["sonar"]["box"],
                   cat if kind in ("mixed","pseudo-class") else row["cat"]]
    actual=verify_labels(path.parent/"data/sonar-train-dataset.json","sonar",selected["members"],w.F,labels)
    return done,actual

def main():
    lock=read(FULL/"lock.json")
    for name,sha in lock["files"].items():
        assert w.sha(FULL/name)==sha
    old=read(FULL/"old-725.coco.json")
    members=read(FULL/"members.json")["hashes"]
    initial=w.F["val"]
    extra=sorted(set(members)-set(initial))
    assert len(initial)==54 and len(extra)==671
    for i in old["images"]:
        s=i["sample"]
        if s not in initial:w.F["rows"][s]=dict(image_id=i["id"])
    register_all_modules()
    import_modules_from_strings(**w.template("a").custom_imports)
    install_nms_cpu_fallback()
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    prior_spec=loader(initial,"prior",members)
    extra_spec=loader(extra,"extra",members)
    selected=read(EXP/"pseudo-final.json")
    old_scores=read(FULL/"scores.json")
    assert old_scores["lock"]==w.sha(FULL/"lock.json")
    results={}; checks={}
    for seed in (0,1):
        for kind in ("existing","pseudo-class","pseudo-box","mixed"):
            run=f"{kind}-a-{seed}"
            done,actual=check_training(run,kind,seed,selected)
            ref=EXP/"evidence"/run/"predictions.json"
            assert w.sha(ref)==done["predictions_sha256"]
            if kind in ("existing","mixed"):
                path=FULL/"predictions"/(run+".json")
                assert w.sha(path)==old_scores["inputs"][run]["predictions"]
                preds=read(path)
            else:
                cfg=Config.fromfile(done["config"],import_custom_modules=False)
                model=MODELS.build(cfg.model)
                state=torch.load(done["weights"],map_location="cpu",weights_only=True)["state_dict"]
                model.load_state_dict(state,strict=True);model.cuda().eval()
                replay=w.predict(model,prior_spec,initial,"sonar")
                original=read(ref)
                assert replay==original,(run,"54-frame replay")
                preds=original+w.predict(model,extra_spec,extra,"sonar")
                path=OUT/"predictions"/(run+".json")
                write(path,preds)
                del model,state
            results[run]={}
            for key,name in [("old","old-725.coco.json"),("v1","continuous-echo-725-v1.coco.json")]:
                data=read(FULL/name)
                anns={a["image_id"]:a for a in data["annotations"]}
                rows={i["sample"]:dict(image_id=i["id"],cat=anns[i["id"]]["category_id"],sonar=dict(size=[i["width"],i["height"]])) for i in data["images"]}
                boxes={s:anns[r["image_id"]]["bbox"] for s,r in rows.items()}
                assert set(rows)==set(members)
                results[run][key]=measure(dict(rows=rows),boxes,preds)
                if kind in ("existing","mixed"):
                    for metric,v in results[run][key].items():
                        assert abs(v-old_scores["scores"][key]["full"][run][metric])<1e-12
            checks[run]={k:done[k] for k in ("weight_sha256","steps","orders_sha256","seed","initial","weights","config")}
            checks[run].update(staged_labels_sha256=actual,prediction_sha256=w.sha(path))
            print("Verified",run,flush=True)
    write(OUT/"scores.json",dict(scores=results,checks=checks,val_lock=w.sha(FULL/"lock.json"),
                                  train_labels=w.sha(EXP/"pseudo-final.json"),protocol=w.sha(OUT/"protocol.md")))

if __name__=="__main__":main()

