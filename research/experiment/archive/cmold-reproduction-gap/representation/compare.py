"""Paired fixed-weight Val diagnostic on native beam arrays and official polar2 rendering."""
import contextlib
import csv
import hashlib
import io
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
from statistics import median
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from mmdet.registry import DATASETS, MODELS
from mmdet.utils import register_all_modules
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.utils import import_modules_from_strings
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
RUN = ROOT/"runs/cmold-topk-4787"
DATA = Path.home()/"kd-clear-4787-inputs/sonar"
SOURCE = Path("/mnt/d/pby/uxo-full/extracted/recordings")
FOLDERS = ["100lbs_bomb","15cm_mortar","20lbs_incendiary"]
sys.path.insert(0, str(ROOT/"tools/annotation"))
from check_official_sonar_coordinates import Geometry, MetadataShim, load_beam_tables, official_reference
sys.path.remove(str(ROOT/"tools/dependencies/_sonar_audit_deps"))
from aodet.cuda_compat import install_nms_cpu_fallback


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def scaled_geometry(shape, box, support):
    h, w = shape
    scale = 640 / max(h, w)
    nh, nw = int(h*scale+.5), int(w*scale+.5)
    x, y, bw, bh = np.asarray(box)*[nw/w,nh/h,nw/w,nh/h]
    record = dict(resized_hw=[nh,nw], resized_box_wh=[bw,bh], resized_box_area=bw*bh,
                  capture_area_fraction=float(support.mean())*nh*nw/640**2,
                  image_area_fraction=nh*nw/640**2, grids={})
    for step in (8,16,32):
        ys, xs = np.meshgrid(np.arange(step/2,640,step),np.arange(step/2,640,step),indexing="ij")
        valid = (ys<nh)&(xs<nw)
        center_x, center_y = xs[valid], ys[valid]
        sector = support[np.floor(center_y*h/nh).astype(int),np.floor(center_x*w/nw).astype(int)]
        inside=(center_x>=x)&(center_x<x+bw)&(center_y>=y)&(center_y<y+bh)
        record["grids"][str(step)]=dict(image=int(valid.sum()),capture=int(sector.sum()),
                                          reference_box=int(inside.sum()))
    return record


def lookup(geom):
    # Render three 8-bit planes of a source-cell ID. This preserves overwrite order
    # even for black (zero-intensity) samples, and yields both pixels and box masks.
    indices = np.arange(1,geom.h*geom.w+1,dtype=np.int32).reshape(geom.h,geom.w)
    ids=np.zeros((geom.H,geom.W),dtype=np.int32)
    for shift in (0,8,16):
        ids += geom.render(((indices>>shift)&255).astype(np.uint8)).astype(np.int32)<<shift
    return ids


def prepare(tmp):
    table = load_beam_tables()
    reference = official_reference(table)
    registry=read(ROOT/"DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/recordings.json")
    items = read(DATA/"sonar-val-dataset.json")
    coco = read(DATA/"sonar-val-coco.json")
    assert len(items)==445 and len(coco["annotations"])==445
    records = sorted({r["recording"] for r in items})
    assert len(records)==4 and all(registry[r]["original_research_held_out"] is False for r in records)
    selected = [row for rec in records for row in sorted(
        (r for r in items if r["recording"]==rec),
        key=lambda r:hashlib.sha256(r["sample_id"].encode()).digest())[:8]]
    ids={r["coco_sonar_image_id"] for r in selected}
    assert len(ids)==32
    co={mode:deepcopy(coco) for mode in ("raw","fan")}
    for data in co.values():
        data["images"]=[r for r in data["images"] if r["id"] in ids]
        data["annotations"]=[r for r in data["annotations"] if r["image_id"] in ids]
    fan_images={r["id"]:r for r in co["fan"]["images"]}
    fan_annotations={r["image_id"]:r for r in co["fan"]["annotations"]}
    manifests={"raw":[],"fan":[]}
    details=[]
    metas={}
    cache={}
    evidence={}
    for row in selected:
        label=row["labels_sonar"][0]
        rec,sid=row["recording"],row["sample_id"]
        frame=int(sid.rsplit("_",1)[1])
        src=SOURCE/FOLDERS[label]/rec
        if rec not in metas:
            with (src/"aris_frame_meta.csv").open(newline="") as fh:
                metas[rec]={int(r["FrameIndex"]):r for r in csv.DictReader(fh)}
        meta=metas[rec][frame]
        params={k:(int(meta[k]) if k in ("PingMode","SamplesPerBeam") else float(meta[k]))
                for k in ("PingMode","SamplesPerBeam","SoundSpeed","SampleStartDelay","SamplePeriod")}
        geom=Geometry(params,table[128],1000)
        key=tuple(params.values())
        first=key not in cache
        if first:
            cache[key]=lookup(geom)
        lookup_ids=cache[key]
        raw=cv2.imread(str(DATA/row["fp_sonar"]), cv2.IMREAD_GRAYSCALE)
        original=src/"aris_raw"/f"{frame:04d}.pgm"
        expected=cv2.imread(str(original),cv2.IMREAD_GRAYSCALE)
        assert sha(DATA/row["fp_sonar"])==row["source_image_sha256"]
        assert np.array_equal(raw,expected) and raw.shape==(geom.h,geom.w)
        fan=np.r_[0,raw.ravel()].astype(np.uint8)[lookup_ids]
        box=row["boxes_sonar"][0]
        x,y,bw,bh=box
        yy,xx=np.indices(raw.shape)
        mask=(xx+.5>=x)&(xx+.5<x+bw)&(yy+.5>=y)&(yy+.5<y+bh)
        fan_mask=np.r_[False,mask.ravel()][lookup_ids]
        if first:
            official_img=reference(raw,0,MetadataShim(params),1000)
            official_mask=reference(mask.astype(np.uint8),0,MetadataShim(params),1000)
            assert np.array_equal(fan,official_img) and np.array_equal(fan_mask,official_mask)
            evidence[str(key)]=dict(frame=sid,official_pixels_equal=True,official_box_mask_equal=True)
        fy,fx=np.where(fan_mask)
        bbox=[int(fx.min()),int(fy.min()),int(fx.max()-fx.min()+1),int(fy.max()-fy.min()+1)]
        iid=row["coco_sonar_image_id"]
        fan_images[iid].update(width=geom.W,height=geom.H)
        assert fan_annotations[iid]["bbox"]==box
        fan_annotations[iid].update(bbox=bbox,area=bbox[2]*bbox[3])
        sizes={}
        for mode,pixels,target,support in (("raw",raw,box,np.ones_like(raw,bool)),
                                          ("fan",fan,bbox,lookup_ids>0)):
            rel=f"{mode}-{sid}.png"
            assert cv2.imwrite(str(tmp/rel),pixels)
            item=deepcopy(row)
            item.update(fp_sonar=rel,boxes_sonar=[target],width=pixels.shape[1],height=pixels.shape[0])
            manifests[mode].append(item)
            sizes[mode]=scaled_geometry(pixels.shape,target,support)
            sizes[mode].update(native_hw=list(pixels.shape),box_xywh=target,
                               gray_pixels_sha256=digest_array(pixels))
        details.append(dict(id=iid,sample=sid,recording=rec,metadata=params,
                            pgm_sha256=sha(original),pgm_equals_frozen_png=True,
                            mask_sha256=digest_array(fan_mask),**sizes))
    for mode,rows in manifests.items():
        (tmp/f"{mode}.json").write_text(json.dumps(rows))
    return co,details,evidence


def score(data, predictions):
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO()
        gt.dataset=data
        gt.createIndex()
        if predictions:
            dt=gt.loadRes(deepcopy(predictions))
        else:
            dt=COCO()
            dt.dataset={**data,"annotations":[]}
            dt.createIndex()
        ev=COCOeval(gt,dt,"bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return dict(mAP=float(ev.stats[0]),AP50=float(ev.stats[1]),AP75=float(ev.stats[2]),
                AR1=float(ev.stats[6]),AR100=float(ev.stats[8]))


@torch.no_grad()
def evaluate(cfg,model,manifest):
    spec=deepcopy(cfg.train_dataloader.dataset)
    spec.pop("camera_dataset",None)
    spec.update(type="SceneSingleModalDataset",ann_file=str(manifest))
    dataset=DATASETS.build(spec)
    pred=[]
    for offset in range(0,len(dataset),8):
        batch=pseudo_collate([dataset[i] for i in range(offset,offset+8)])
        result=model.test_step(batch)["sonar_uncoupled"]
        for sample in result:
            p=sample.pred_instances.cpu()
            for b,l,s in zip(p.bboxes.tolist(),p.labels.tolist(),p.scores.tolist()):
                pred.append(dict(image_id=sample.coco_image_id,category_id=l+1,score=s,
                    bbox=[b[0],b[1],b[2]-b[0],b[3]-b[1]]))
    return pred


def main():
    register_all_modules()
    install_nms_cpu_fallback()
    metrics={}
    predictions={}
    with TemporaryDirectory(prefix="cmold-fan-") as td:
        tmp=Path(td)
        data,rows,verified=prepare(tmp)
        for name,folder in (("A","a-sonar"),("CMOLD","b-cmold")):
            training=RUN/folder/"train"
            cfg=Config.fromfile(str(training/"resolved_config.py"))
            import_modules_from_strings(**cfg.custom_imports)
            raw=training/"raw_epoch_50.pth"
            assert sha(raw)==read(OUT.parent/"hard-loss/results.json")["weights"][name]
            model=MODELS.build(cfg.model)
            model.load_state_dict(torch.load(raw,map_location="cpu",weights_only=True)["state_dict"],strict=True)
            model.cuda().eval().requires_grad_(False)
            metrics[name]={}
            predictions[name]={}
            for mode in ("raw","fan"):
                p=evaluate(cfg,model,tmp/f"{mode}.json")
                predictions[name][mode]=p
                metrics[name][mode]=score(data[mode],p)
            ids={r["id"] for r in rows}
            archived=read(training/"monitor_val_actual_raw_epoch050/predictions.json")
            old=score(data["raw"],[p for p in archived if p["image_id"] in ids])
            metrics[name]["archived_raw"]=old
            assert all(abs(metrics[name]["raw"][key]-old[key])<.001 for key in ("mAP","AP50","AP75"))
            del model
    summary={}
    for mode in ("raw","fan"):
        summary[mode]=dict(
            image_area_fraction=median(r[mode]["image_area_fraction"] for r in rows),
            capture_area_fraction=median(r[mode]["capture_area_fraction"] for r in rows),
            resized_box_area=median(r[mode]["resized_box_area"] for r in rows),
            grids={key:median(sum(f[key] for f in r[mode]["grids"].values()) for r in rows)
                   for key in ("image","capture","reference_box")})
    results=dict(protocol_sha256=sha(OUT/"protocol.md"),script_sha256=sha(__file__),
                 official_geometry_checks=verified,recordings=dict(Counter(r["recording"] for r in rows)),
                 geometry_medians=summary,metrics=metrics,rows=rows,predictions=predictions)
    (OUT/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(json.dumps(dict(geometry=summary,metrics=metrics),indent=2))


if __name__ == "__main__":
    main()
