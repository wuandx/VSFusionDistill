"""Run the registered score, NMS, class-selection factorial on the same two YOLOX outputs."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import inspect
from itertools import product
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from rescore import HERE, ROOT, score


BASE = ROOT / "runs/cmold-topk-4787"
DATA = (Path.home() / "kd-clear-4787-inputs/sonar").resolve()
ORIGINAL = ROOT.parent / "声呐目标检测/code/VSFusionDistill"
sys.path[:0] = [str(ROOT / "tools/baselines"), str(ORIGINAL)]

import torch
from aodet.cuda_compat import install_nms_cpu_fallback
from mmdet.models.dense_heads.yolox_head import YOLOXHead
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner
from mmengine.structures import InstanceData
from mmengine.utils import import_modules_from_strings
from scene_baseline_runtime import equal_state, identified_state


ARMS = list(product((.01, .0001), (True, False), (False, True)))
NATIVE = (.01, True, False)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def arm_name(setting):
    threshold, nms, multiclass = setting
    return f"score-{threshold:g}-nms-{'065' if nms else 'off'}-{'all' if multiclass else 'argmax'}"


def validate_data():
    ref = read(DATA/"dataset-freeze.json")
    ledger = read(DATA/"files-sha256.json")
    assert digest(DATA/"files-sha256.json") == ref["dataset_sha256"]
    entries = read(DATA/"sonar-val-dataset.json")
    assert len(entries) == 445
    sources = [r["fp_sonar"] for r in entries]
    assert len(set(sources)) == 445 and all(r["role"] == "val" for r in entries)
    for relative in [*sources, "sonar-val-coco.json", "sonar-val-dataset.json"]:
        path = (DATA / relative).resolve()
        assert path.is_relative_to(DATA) and digest(path) == ledger[relative], path
    return dict(ledger_sha256=ref["dataset_sha256"], images_checked=len(sources),
                index_sha256=ledger["sonar-val-dataset.json"], gt_sha256=ledger["sonar-val-coco.json"])


def model_and_loader(node):
    cfg = Config.fromfile(str(node/"resolved_config.py"), import_custom_modules=False)
    register_all_modules()
    import_modules_from_strings(**cfg.custom_imports)
    init_default_scope(cfg.default_scope)
    raw_path, parent_path = node/"raw_epoch_50.pth", node/"epoch_50.pth"
    raw = torch.load(raw_path, map_location="cpu", weights_only=True)
    saved = torch.load(parent_path, map_location="cpu", weights_only=False)
    assert saved["meta"]["iter"] == 29950 and saved["meta"]["epoch"] == 50
    assert equal_state(raw["state_dict"], identified_state(saved, "raw"))
    assert raw["workflow_weight_identity"]["kind"] == "raw"
    hashes = {p.name: digest(p) for p in (raw_path, parent_path, node/"resolved_config.py")}
    assert raw["workflow_weight_identity"]["parent_sha256"] == hashes[parent_path.name]
    model = MODELS.build(cfg.model)
    model.load_state_dict(raw["state_dict"], strict=True)
    model.cuda().eval()
    spec = deepcopy(next((hook.val_spec for hook in cfg.custom_hooks if hook.type=="RankKDSonarValHook"),
                         cfg.train_dataloader))
    spec.dataset.ann_file = str(DATA/"sonar-val-dataset.json")
    assert spec.dataset.type == "SceneSingleModalDataset" and spec.batch_size == 8
    spec.sampler.shuffle = False
    spec.num_workers = 0
    spec.persistent_workers = False
    return model, Runner.build_dataloader(spec, seed=0), hashes


def decode(head, raw):
    classes, deltas, objectness = raw
    priors = head.prior_generator.grid_priors([x.shape[2:] for x in classes], dtype=classes[0].dtype,
                                              device=classes[0].device, with_stride=True)
    def flatten(levels):
        return torch.cat([x.permute(0, 2, 3, 1).reshape(x.shape[0], -1, x.shape[1]) for x in levels], dim=1)
    return (head._bbox_decode(torch.cat(priors), flatten(deltas)),
            flatten(classes).sigmoid(), flatten(objectness).sigmoid().squeeze(-1))


def postprocess(head, arrays, idx, meta, setting):
    threshold, nms, all_classes = setting
    boxes, logits, obj = (x[idx] for x in arrays)
    if all_classes:
        scores = logits * obj[:, None]
        positions, labels = torch.where(scores >= threshold)
        inst = InstanceData(bboxes=boxes[positions], scores=scores[positions, labels], labels=labels)
    else:
        best, labels = logits.max(dim=1)
        scores = best * obj
        selected = scores >= threshold
        inst = InstanceData(bboxes=boxes[selected], scores=scores[selected], labels=labels[selected])
    passed = len(inst)
    result = head._bbox_post_process(inst, head.test_cfg, rescale=True, with_nms=nms, img_meta=meta)
    before_cap = len(result)
    if not nms:
        result = result[torch.argsort(result.scores, descending=True, stable=True)]
    return result[:100].cpu(), (passed, before_cap)


def run_model(node, role, gt_inputs, archive):
    model, loader, hashes = model_and_loader(node)
    install_nms_cpu_fallback()
    head = model.uncoupled_sonar_head
    assert isinstance(head, YOLOXHead) and head.test_cfg.score_thr == .01 and head.test_cfg.nms.iou_threshold == .65
    current = []
    def capture(module, args, output):
        current.append(output)
    hook = head.register_forward_hook(capture)
    totals = {s: Counter() for s in ARMS}
    rows = {s: [] for s in ARMS}
    seen = set()
    with torch.no_grad():
        for batch in loader:
            samples = model.test_step(batch)["sonar_uncoupled"]
            assert len(current) == 1
            arrays = decode(head, current.pop())
            assert arrays[0].shape[1] == 8400
            for idx, sample in enumerate(samples):
                img_id = int(sample.coco_image_id)
                assert img_id not in seen
                seen.add(img_id)
                for setting in ARMS:
                    detections, (passed, before_cap) = postprocess(head, arrays, idx, sample.metainfo, setting)
                    stat = totals[setting]
                    stat["score_passing_total"] += passed
                    stat["before_cap_total"] += before_cap
                    stat["images_clipped_to_100"] += int(before_cap > 100)
                    if setting == NATIVE:
                        native = sample.pred_instances.cpu()
                        assert len(native) == len(detections)
                        for name in ("bboxes","scores","labels"):
                            assert torch.equal(getattr(native,name), getattr(detections,name)), (img_id,name)
                    for box, confidence, label in zip(detections.bboxes.tolist(), detections.scores.tolist(),
                                                      detections.labels.tolist(), strict=True):
                        x, y, xx, yy = box
                        rows[setting].append(dict(image_id=img_id, category_id=label+1,
                            bbox=[x,y,xx-x,yy-y],score=confidence))
    hook.remove()
    assert seen == {img["id"] for img in gt_inputs[0]["images"]}
    archived = node / "monitor_val_actual_raw_epoch050"
    hist = archived / "metrics.json"
    reference = read(hist), dict(path=hist.relative_to(ROOT).as_posix(),sha256=digest(hist))
    results = {}
    for setting in ARMS:
        name = arm_name(setting)
        zip_name = f"{role}/{name}.json"
        encoded = json.dumps(rows[setting], separators=(",",":")).encode()
        archive.writestr(zip_name, encoded)
        source = dict(path=f"postprocess-predictions.zip!{zip_name}",sha256=sha256(encoded).hexdigest())
        outcome = score(gt_inputs, (rows[setting],source), reference if setting == NATIVE else None, 445)
        outcome.update(totals[setting])
        if setting == NATIVE:
            archive_predictions = read(archived/"predictions.json")
            outcome["reference_prediction_sha256"] = digest(archived/"predictions.json")
            outcome["all_archived_prediction_rows_exactly_equal"] = archive_predictions == rows[setting]
        results[name] = outcome
    return dict(inputs=hashes, results=results)


def main():
    torch.set_num_threads(4)
    assert "5060 Ti" in torch.cuda.get_device_name()
    data = validate_data()
    gt_path = DATA/"sonar-val-coco.json"
    gt_inputs = read(gt_path), dict(path=str(gt_path),sha256=digest(gt_path))
    output = dict(dataset=data, device=torch.cuda.get_device_name(), mmdet=version("mmdet"),
                  torch=torch.__version__, pycocotools=version("pycocotools"),
                  grids_per_image=8400, global_output_cap=100, coco_limits=[1,10,100],
                  hashes={p.name:digest(p) for p in (HERE/"postprocess-plan.md", Path(__file__),
                            HERE/"rescore.py", Path(inspect.getfile(YOLOXHead)))}, arms={})
    with ZipFile(HERE/"postprocess-predictions.zip","w",ZIP_DEFLATED) as archive:
        for label, branch in (("A","a-sonar"),("C","b-cmold")):
            output["arms"][label] = run_model(BASE/branch/"train",label,gt_inputs,archive)
            print(label,"completed",flush=True)
    output["predictions_zip_sha256"] = digest(HERE/"postprocess-predictions.zip")
    (HERE/"postprocess-results.json").write_text(json.dumps(output, indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
