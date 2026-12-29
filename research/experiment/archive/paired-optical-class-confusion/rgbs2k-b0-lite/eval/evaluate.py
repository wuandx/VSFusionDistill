"""Score paired RGBS2K detections against the same sonar ground truth. See README.md."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.optimize import linear_sum_assignment


RAW = {"raw-yolox-v1", "raw-yolox-npz-v1"}
AP_THRESHOLD, OPERATING_THRESHOLD, NMS_IOU = 0.01, 0.25, 0.65
MAX_BOXES = 100
QUADRANTS = ("both_correct", "wrong_to_correct", "correct_to_wrong", "both_wrong",
             "baseline_only", "comparison_only", "both_missed")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def index_rows(rows, key):
    by_id = {}
    for row in rows:
        value = row[key]
        if type(value) is not int or value in by_id:
            raise ValueError(f"Invalid or duplicate integer {key}: {value}")
        by_id[value] = row
    return by_id


def ratio(num, den):
    return float(num / den) if den else None


def load_manifest(path, gt, gt_hash):
    item = read(path)
    if "rows" in item:
        return item
    if (item.get("source_doi") != "10.5281/zenodo.19114162"
            or item.get("annotation_sha256", {}).get("sonar-val.json") != gt_hash):
        raise ValueError("Expected an explicit frame manifest or a freeze.json matching its sonar-val GT SHA-256")
    if item.get("recording_mapping_available") is not False:
        raise ValueError("Verified recording splits need an explicit per-frame recording manifest")
    if sorted(item["membership"]["val"]) != sorted(im["sample"] for im in gt["images"]):
        raise ValueError("Frozen development sample membership differs from GT")
    return {"recording_splits_verified": False,
            "rows": [{"image_id": im["id"], "sample_id": im["sample"],
                      "complex_shared_multiclass": im["shared_multiclass"], "recording_id": None}
                     for im in gt["images"]]}


def validated_gt(gt, manifest):
    images = index_rows(gt["images"], "id")
    frames = index_rows(manifest["rows"], "image_id")
    categories = list(index_rows(gt["categories"], "id"))
    if not images or not categories or images.keys() != frames.keys():
        raise ValueError("GT and frame manifest must enumerate the same nonempty image set")
    samples = set()
    for iid, frame in frames.items():
        sample = frame["sample_id"]
        if not isinstance(sample, str) or not sample or sample in samples:
            raise ValueError(f"Missing or repeated sample ID at image {iid}")
        samples.add(sample)
        if any(images[iid].get(field, sample) != sample for field in ("sample_id", "sample")):
            raise ValueError(f"Sample ID disagrees between GT and manifest at {iid}")
        if "shared_multiclass" in images[iid] and images[iid]["shared_multiclass"] != frame["complex_shared_multiclass"]:
            raise ValueError(f"Complex subgroup disagrees between GT and manifest at {iid}")
        if type(frame["complex_shared_multiclass"]) is not bool:
            raise ValueError(f"Complex-subgroup flag must be boolean at {iid}")
        rec = frame.get("recording_id")
        if rec is not None and (not isinstance(rec, str) or not rec.strip()):
            raise ValueError(f"Invalid recording_id at {iid}")
    objects = {iid: [] for iid in images}
    for aid, ann in sorted(index_rows(gt["annotations"], "id").items()):
        if aid <= 0 or ann.get("iscrowd", 0) or ann.get("ignore", 0):
            raise ValueError("Requires positive annotation IDs and frozen non-crowd, non-ignored instance GT")
        if ann["image_id"] not in images or ann["category_id"] not in categories:
            raise ValueError(f"Unknown image or category in annotation {aid}")
        box = np.asarray(ann["bbox"], dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all() or min(box[2:]) <= 0:
            raise ValueError(f"Invalid GT box on annotation {aid}")
        if "area" not in ann:
            ann["area"] = float(box[2] * box[3])
        ann.setdefault("iscrowd", 0)
        objects[ann["image_id"]].append(ann)
    return frames, categories, objects


class Prediction:
    def __init__(self, path, frames, category_ids, stack):
        path = Path(path)
        spec = read(path)
        self.mode = spec["format"]
        self.declared_seed = spec.get("seed")
        self.absent_hashes = spec.get("independent_no_rgb_sha256_by_image_id")
        self.categories = np.asarray(spec["category_ids"])
        if (not np.issubdtype(self.categories.dtype, np.integer)
                or sorted(self.categories.tolist()) != sorted(category_ids)):
            raise ValueError(f"Different or invalid category axis in {path}")
        self.rows = index_rows(spec["frames"], "image_id")
        if self.rows.keys() != frames.keys():
            raise ValueError(f"Prediction frames differ from GT in {path} (include empty frames)")
        self.source = {"file": str(path), "sha256": digest(path), "format": self.mode}
        self.archive = None
        if self.mode == "raw-yolox-npz-v1":
            companion = path.parent / spec["npz_file"]
            self.archive = stack.enter_context(np.load(companion, allow_pickle=False))
            if set(self.archive.files) != {str(iid) for iid in frames} or len(self.archive.files) != len(frames):
                raise ValueError(f"NPZ frame keys do not match the manifest: {companion}")
            self.source.update(npz_file=str(companion.resolve()), npz_sha256=digest(companion))
        elif self.mode not in {"raw-yolox-v1", "postprocessed-coco-v1"}:
            raise ValueError(f"Unsupported prediction format {self.mode}")

    def raw(self, iid):
        if self.archive is not None:
            values = self.archive[str(iid)]
            candidate_ids = np.arange(len(values), dtype=np.int64)
        else:
            rows = index_rows(self.rows[iid]["candidates"], "candidate_id")
            candidate_ids = np.array(sorted(rows), dtype=np.int64)
            values = np.array([[*rows[k]["bbox"], rows[k]["objectness"], *rows[k]["class_scores"]]
                               for k in sorted(rows)], dtype=float).reshape(len(rows), len(self.categories) + 5)
        if (values.ndim != 2 or values.shape[1] != len(self.categories) + 5
                or not np.issubdtype(values.dtype, np.floating)
                or not np.isfinite(values).all()
                or np.any(values[:, 5:] < 0) or np.any(values[:, 5:] > 1)
                or np.any(values[:, 4] < 0) or np.any(values[:, 4] > 1)
                or np.any(values[:, 2:4] < 0)):
            raise ValueError(f"Malformed xywh / probabilities at image {iid}")
        return candidate_ids, values

    def saved(self, iid):
        rows = index_rows(self.rows[iid]["candidates"], "candidate_id")
        result = []
        for k, r in sorted(rows.items()):
            box = np.asarray(r["bbox"], float)
            if (r["category_id"] not in self.categories or not 0 <= r["score"] <= 1
                    or box.shape != (4,) or not np.isfinite(box).all() or min(box[2:]) <= 0):
                raise ValueError(f"Invalid postprocessed prediction at {iid}/{k}")
            result.append((k, r["category_id"], r["score"], box.tolist()))
        return sorted(result, key=lambda row: (-row[2], row[0]))


def box_iou(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    wh = np.maximum(0, np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
                    - np.maximum(a[:, None, :2], b[None, :, :2]))
    inter = wh[..., 0] * wh[..., 1]
    total = np.prod(a[:, 2:], axis=1)[:, None] + np.prod(b[:, 2:], axis=1) - inter
    return np.divide(inter, total, out=np.zeros_like(inter), where=total > 0)


def reduce_raw(candidate_ids, values, categories, *, diagnostic):
    if not len(values):
        return []
    cls = np.argmax(values[:, 5:], axis=1)
    scores = values[:, 4] * values[np.arange(len(values)), cls + 5]
    eligible = np.flatnonzero((scores >= (OPERATING_THRESHOLD if diagnostic else AP_THRESHOLD))
                              & (values[:, 2] > 0) & (values[:, 3] > 0))
    order = eligible[np.lexsort((candidate_ids[eligible], -scores[eligible]))]
    kept = []
    class_count = Counter()
    while len(order):
        selected = order[0]
        kept.append((int(candidate_ids[selected]), int(categories[cls[selected]]),
                     float(scores[selected]), values[selected, :4].tolist()))
        if diagnostic and len(kept) == MAX_BOXES:
            break
        rest = order[1:]
        class_count[cls[selected]] += 1
        if not diagnostic and class_count[cls[selected]] == MAX_BOXES:
            # COCOeval limits each (image, category) to maxDets=100.
            order = rest[cls[rest] != cls[selected]]
            continue
        suppress = box_iou(values[selected:selected + 1, :4], values[rest, :4])[0] > NMS_IOU
        if not diagnostic:
            suppress &= cls[rest] == cls[selected]
        order = rest[~suppress]
    return kept


def match(anns, boxes):
    if not anns or not boxes:
        return {}
    anns = sorted(anns, key=lambda x: x["id"])
    boxes = sorted(boxes, key=lambda x: x[0])
    iou = box_iou([a["bbox"] for a in anns], [b[3] for b in boxes])
    eligible = iou >= 0.5
    # Losing one valid match can never be offset by improving the sum of IoUs.
    utility = np.where(eligible, min(iou.shape) + 1 + iou, 0)
    rows, cols = linear_sum_assignment(utility, maximize=True)
    return {anns[r]["id"]: {"candidate_id": boxes[c][0], "category_id": boxes[c][1],
                            "score": boxes[c][2], "iou": float(iou[r, c])}
            for r, c in zip(rows, cols) if eligible[r, c]}


def transition(a, b, truth):
    if a is None:
        return "both_missed" if b is None else "comparison_only"
    if b is None:
        return "baseline_only"
    if a["category_id"] == truth:
        return "both_correct" if b["category_id"] == truth else "correct_to_wrong"
    return "wrong_to_correct" if b["category_id"] == truth else "both_wrong"


def frame_counts(anns, matches, n_boxes):
    correct = sum(a["id"] in matches and matches[a["id"]]["category_id"] == a["category_id"] for a in anns)
    return Counter(frames=1, gt=len(anns), localized=len(matches), correct=correct,
                   predictions=n_boxes, unmatched_predictions=n_boxes - len(matches),
                   class_false_positives=n_boxes - correct, empty_frames=int(not anns),
                   empty_predictions=n_boxes if not anns else 0, empty_alarm_frames=int(not anns and n_boxes > 0))


def arm_rates(counts):
    out = dict(counts)
    for name, n, d in (("localization_recall", "localized", "gt"),
                       ("correct_class_recall", "correct", "gt"),
                       ("unmatched_predictions_per_frame", "unmatched_predictions", "frames"),
                       ("class_false_positives_per_frame", "class_false_positives", "frames"),
                       ("false_alarms_per_empty_frame", "empty_predictions", "empty_frames"),
                       ("fraction_empty_frames_with_alarms", "empty_alarm_frames", "empty_frames")):
        out[name] = ratio(counts[n], counts[d])
    return out


def total(rows, ids, keys):
    totals = Counter({key: 0 for key in keys})
    for i in ids:
        totals.update(rows[i])
    return totals


class PooledAP:
    """Official per-image COCO matches, with compact sufficient statistics for paired recording resampling."""

    def __init__(self, gt, predictions):
        with redirect_stdout(io.StringIO()):
            truth = COCO()
            truth.dataset = gt
            truth.createIndex()
            if predictions:
                detections = truth.loadRes(predictions)
            else:
                detections = COCO()
                detections.dataset = dict(images=gt["images"], categories=gt["categories"], annotations=[])
                detections.createIndex()
            ev = COCOeval(truth, detections, "bbox")
            ev.params.iouThrs = np.array([0.5])
            ev.params.areaRng, ev.params.areaRngLbl = [[0, 1e10]], ["all"]
            ev.evaluate()
            ev.accumulate()
        ids = list(map(int, ev.params.imgIds))
        self.ids = ids
        self.classes = list(map(int, ev.params.catIds))
        self.class_data = {}
        for k, cid in enumerate(self.classes):
            gt_per_image = np.zeros(len(ids), dtype=int)
            scores, frame_indices, hits = [], [], []
            for pos, item in enumerate(ev.evalImgs[k * len(ids):(k + 1) * len(ids)]):
                if item is None:
                    continue
                gt_per_image[pos] = np.count_nonzero(~np.asarray(item["gtIgnore"], dtype=bool))
                valid = ~item["dtIgnore"][0]
                hits.extend((item["dtMatches"][0, valid] > 0).tolist())
                scores.extend(np.asarray(item["dtScores"])[valid].tolist())
                frame_indices.extend([pos] * int(np.count_nonzero(valid)))
            order = np.argsort(-np.array(scores), kind="stable")
            self.class_data[cid] = (gt_per_image, np.array(frame_indices, int)[order],
                                    np.array(hits, dtype=bool)[order], np.array(scores)[order])
        official = ev.eval["precision"][0, :, :, 0, -1]
        _, calc = self.score(np.ones(len(ids), dtype=int))
        for k, cid in enumerate(self.classes):
            valid = official[:, k] >= 0
            value = float(official[valid, k].mean()) if valid.any() else None
            if value is None and calc[cid] is None:
                continue
            if value is None or calc[cid] is None or abs(value - calc[cid]) > 1e-10:
                raise ValueError(f"AP50 does not reproduce official COCOeval for category {cid}")

    def score(self, weights, required=None):
        result = {}
        for cid, (g, f, hit, score) in self.class_data.items():
            ngt = int(g @ weights)
            if not ngt:
                result[cid] = None
                continue
            # For duplicate draws, each copied image keeps its own COCO tie ordering.
            # Position within a same-image/same-score run is preserved on every copy.
            live = np.flatnonzero(weights[f] > 0)
            if not len(live):
                result[cid] = 0.0
                continue
            ii = f[live]
            ss = score[live]
            hh = hit[live]
            if np.max(weights[ii]) == 1:
                repeated = hh
            else:
                breaks = np.r_[0, np.flatnonzero((ii[1:] != ii[:-1]) | (ss[1:] != ss[:-1])) + 1, len(ii)]
                # The usual case has distinct scores. Only interleaved TP/FP ties
                # require repeating whole runs, rather than individual detections.
                repeated = np.repeat(hh, weights[ii])
                mixed_runs = np.flatnonzero((np.diff(breaks) > 1) & (weights[ii[breaks[:-1]]] > 1))
                if len(mixed_runs):
                    prefix = np.r_[0, np.cumsum(weights[ii])]
                    for run in mixed_runs:
                        a, b = breaks[run:run + 2]
                        repeated[prefix[a]:prefix[b]] = np.tile(hh[a:b], weights[ii[a]])
            tp = np.cumsum(repeated)
            recall = tp / ngt
            precision = np.maximum.accumulate((tp / np.arange(1, len(tp) + 1))[::-1])[::-1]
            ranks = np.searchsorted(recall, np.linspace(0, 1, 101))
            result[cid] = float(precision[ranks[ranks < len(tp)]].sum() / 101)
        observed = [v for v in result.values() if v is not None]
        if required and any(result[c] is None for c in required):
            return None, result
        return (float(np.mean(observed)) if observed else None), result


def score_seed(paths, frames, gt, categories, objects, seed_number):
    names = ("baseline", "fusion", "no_rgb", "shuffled")[:len(paths)]
    arm = {n: {} for n in names}
    ap_rows = {n: [] for n in names if n != "no_rgb"}
    crossings = {n: {} for n in ap_rows if n != "baseline"}
    true_vs_shuffle = {}
    ledger = []
    with ExitStack() as stack:
        inputs = {n: Prediction(p, frames, categories, stack) for n, p in zip(names, paths)}
        baseline = inputs["baseline"]
        raw = baseline.mode in RAW
        if any(s.declared_seed is not None and s.declared_seed != seed_number for s in inputs.values()):
            raise ValueError(f"Prediction seed disagrees with requested seed {seed_number}")
        if any((s.mode in RAW) != raw or not np.array_equal(s.categories, baseline.categories)
               for s in inputs.values()):
            raise ValueError("Paired arms require the same category order and raw/postprocessed evidence type")
        absent = inputs["no_rgb"]
        aliases_baseline = (absent.source["file"] == baseline.source["file"] or
                            (absent.archive is not None and baseline.archive is not None and
                             absent.source["npz_file"] == baseline.source["npz_file"]))
        if aliases_baseline and (not raw or not isinstance(absent.absent_hashes, dict)
                                 or set(absent.absent_hashes) != {str(i) for i in frames}):
            raise ValueError("Aliased no-RGB input requires independent per-frame absent-forward raw hashes")
        for iid in sorted(frames):
            matches = {}
            reference = None
            for n, src in inputs.items():
                if raw:
                    keys, array = src.raw(iid)
                    if n == "baseline":
                        reference = (keys, array)
                    elif (not np.array_equal(keys, reference[0])
                          or not np.array_equal(array[:, :5], reference[1][:, :5])):
                        raise ValueError(f"Frozen B0 boxes/objectness mismatch: {n} image {iid}")
                    if n == "no_rgb":
                        if not np.array_equal(array, reference[1]):
                            raise ValueError(f"Missing-RGB output differs from baseline on image {iid}")
                        if src.absent_hashes is not None and (
                                hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
                                != src.absent_hashes.get(str(iid))):
                            raise ValueError(f"Independent missing-RGB raw SHA-256 mismatch at image {iid}")
                        continue
                    operating = reduce_raw(keys, array, src.categories, diagnostic=True)
                    ap = reduce_raw(keys, array, src.categories, diagnostic=False)
                else:
                    ap = src.saved(iid)
                    if n == "baseline":
                        reference = ap
                    if n == "no_rgb":
                        if ap != reference:
                            raise ValueError(f"Missing-RGB saved detections differ on image {iid}")
                        continue
                    operating = [b for b in ap if b[2] >= OPERATING_THRESHOLD][:MAX_BOXES]
                ap_rows[n].extend({"image_id": iid, "category_id": c, "score": s, "bbox": b}
                                  for _, c, s, b in ap)
                matches[n] = match(objects[iid], operating)
                arm[n][iid] = frame_counts(objects[iid], matches[n], len(operating))
            for n in crossings:
                crossings[n][iid] = Counter(transition(matches["baseline"].get(a["id"]),
                                                        matches[n].get(a["id"]), a["category_id"])
                                            for a in objects[iid])
            if "shuffled" in matches:
                true_vs_shuffle[iid] = Counter(transition(matches["shuffled"].get(a["id"]),
                                                          matches["fusion"].get(a["id"]), a["category_id"])
                                               for a in objects[iid])
            ledger.append({"image_id": iid, "sample_id": frames[iid]["sample_id"],
                           "gt": [{"annotation_id": a["id"], "category_id": a["category_id"],
                                   **{n: m.get(a["id"]) for n, m in matches.items()}}
                                  for a in objects[iid]]})
        sources = {n: s.source for n, s in inputs.items()}
    return {"arm": arm, "ap": {n: PooledAP(gt, rows) for n, rows in ap_rows.items()},
            "cross": crossings, "true_vs_shuffle": true_vs_shuffle, "raw": raw, "ledger": ledger, "sources": sources}


def describe(seed, selected):
    ids = seed["ap"]["baseline"].ids
    weights = np.asarray([i in selected for i in ids], dtype=int)
    arm_stats = {}
    for n, ap in seed["ap"].items():
        pooled, per_class = ap.score(weights)
        counts = total(seed["arm"][n], selected, next(iter(seed["arm"][n].values())).keys())
        arm_stats[n] = dict(arm_rates(counts), AP50=pooled, AP50_by_category_id=per_class)
    pair_stats = {}
    for n, frame_pairs in seed["cross"].items():
        counts = total(frame_pairs, selected, QUADRANTS)
        m = sum(counts[q] for q in QUADRANTS[:4])
        delta = ratio(counts["wrong_to_correct"] - counts["correct_to_wrong"], m)
        a, b = arm_stats["baseline"]["AP50"], arm_stats[n]["AP50"]
        pair_stats[n] = dict(counts, common_localized=m, net_correction_rate=delta,
                             delta_AP50=None if a is None or b is None else b - a)
    result = {"arms": arm_stats, "comparisons_to_baseline": pair_stats}
    if seed["true_vs_shuffle"]:
        counts = total(seed["true_vs_shuffle"], selected, QUADRANTS)
        m = sum(counts[q] for q in QUADRANTS[:4])
        f, p = arm_stats["fusion"]["AP50"], arm_stats["shuffled"]["AP50"]
        result["true_vs_shuffled"] = dict(counts, common_localized=m,
                                          net_correction_rate=ratio(counts["wrong_to_correct"]-counts["correct_to_wrong"], m),
                                          delta_AP50=f-p if f is not None and p is not None else None)
    return result


def bootstrap(seeds, ids, frames, selected, verified):
    if not selected:
        return {"status": "no eligible frames"}
    if not verified or any(not frames[i].get("recording_id") for i in selected):
        return {"status": "unavailable: independent recording split not verified"}
    recordings = sorted({frames[i]["recording_id"] for i in selected})
    if len(recordings) < 2:
        return {"status": "unavailable: fewer than two independent recordings", "recordings": len(recordings)}
    if len(seeds) != 3 or set(seeds) != {0, 1, 2}:
        return {"status": "unavailable: requires all three registered seeds 0, 1, 2"}
    if not all(s["raw"] for s in seeds.values()):
        return {"status": "unavailable: postprocessed historical diagnostic"}
    rec_index = {r: j for j, r in enumerate(recordings)}
    valid = np.array([i in selected for i in ids])
    rec = np.array([rec_index[frames[i]["recording_id"]] if i in selected else 0 for i in ids])
    required = {c for c, (g, *_) in seeds[0]["ap"]["baseline"].class_data.items() if g @ valid}
    arrays = []
    for seed in seeds.values():
        crossing = seed["cross"]["fusion"]
        net = np.array([crossing[i]["wrong_to_correct"] - crossing[i]["correct_to_wrong"] for i in ids])
        common = np.array([sum(crossing[i][q] for q in QUADRANTS[:4]) for i in ids])
        arrays.append((net, common, seed["ap"]["baseline"], seed["ap"]["fusion"]))
    deltas = defaultdict(list)
    rng = np.random.default_rng(20261210)
    for _ in range(2000):
        sample = rng.integers(len(recordings), size=len(recordings))
        weights = np.bincount(sample, minlength=len(recordings))[rec] * valid
        sample_d, sample_ap = [], []
        for net, common, a, b in arrays:
            d = ratio(net @ weights, common @ weights)
            if d is not None:
                sample_d.append(d)
            ap_a, _ = a.score(weights, required)
            ap_b, _ = b.score(weights, required)
            if ap_a is not None and ap_b is not None:
                sample_ap.append(ap_b - ap_a)
        for name, values in (("net_correction_rate", sample_d), ("delta_AP50", sample_ap)):
            if len(values) == len(seeds):
                deltas[name].append(float(np.mean(values)))
    return {"status": "paired recording cluster, seeds equally weighted", "recordings": len(recordings),
            "draws": 2000, "rng_seed": 20261210, "AP50_required_category_ids": sorted(required),
            "metrics": {name: {"valid_draws": len(deltas[name]),
                               "percentile_95": np.quantile(deltas[name], [.025, .975]).tolist()
                               if deltas[name] else None} for name in ("delta_AP50", "net_correction_rate")}}


def write_result(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as temp:
        tmp = Path(temp.name)
        try:
            json.dump(result, temp, ensure_ascii=False, indent=2, allow_nan=False)
            temp.write("\n")
        except BaseException:
            temp.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def run(args):
    gt_hash = digest(args.gt)
    gt = read(args.gt)
    manifest = load_manifest(args.frames, gt, gt_hash)
    frames, categories, objects = validated_gt(gt, manifest)
    selected = {"all": set(frames), "complex_shared_multiclass": {
        i for i, f in frames.items() if f["complex_shared_multiclass"]}}
    seeds = args.seed or [0]
    lists = [args.baseline, args.fusion, args.no_rgb] + ([args.shuffled] if args.shuffled else [])
    if len(set(seeds)) != len(seeds) or any(len(files) != len(seeds) for files in lists):
        raise ValueError("Require one file for every arm of every unique seed")
    dest = Path(args.out).resolve()
    for src in [args.gt, args.frames, *(p for files in lists for p in files)]:
        if Path(src).resolve() == dest:
            raise ValueError("Output must not replace an input")
    scored = {s: score_seed(paths, frames, gt, categories, objects, s) for s, paths in zip(seeds, zip(*lists))}
    if len({s["raw"] for s in scored.values()}) != 1:
        raise ValueError("All seeds must use the same evidence type")
    is_raw = all(s["raw"] for s in scored.values())
    groups = {}
    for label, selected_ids in selected.items():
        by_seed = {s: describe(seed, selected_ids) for s, seed in scored.items()}
        means = {}
        for comparison in next(iter(by_seed.values()))["comparisons_to_baseline"]:
            means[comparison] = {}
            for key in ("net_correction_rate", "delta_AP50"):
                per_seed = [v["comparisons_to_baseline"][comparison][key] for v in by_seed.values()]
                means[comparison][key] = float(np.mean(per_seed)) if all(v is not None for v in per_seed) else None
        groups[label] = {"frames": len(selected_ids),
                         "gt_by_category_id": {cid: sum(a["category_id"] == cid for i in selected_ids for a in objects[i])
                                               for cid in categories},
                         "seedwise": by_seed, "equal_seed_mean": means,
                         "fusion_vs_baseline_intervals": bootstrap(scored, sorted(frames), frames, selected_ids,
                                                                  manifest.get("recording_splits_verified") is True)}
    write_result(args.out, {
        "protocol": "rgbs2k-b0-lite-v1", "units": "AP50, differences and rates are fractions",
        "mode": "raw" if is_raw else "historical diagnostic: upstream pruning/NMS cannot be reversed",
        "model_contract": "A = frozen sonar B0, B = frozen B0 plus paired RGB gate, no_rgb = B without camera",
        "checks": {"no_rgb_identity": "exact raw decoded candidates" if is_raw else "saved detections only",
                   "frozen_sonar_boxes_objectness": "exact" if is_raw else "not verifiable"},
        "gt_sha256": gt_hash, "manifest_sha256": digest(args.frames),
        "recording_splits_verified": manifest.get("recording_splits_verified") is True,
        "shuffle_description": manifest.get("shuffle_description") if args.shuffled else None,
        "groups": groups, "inputs": {s: v["sources"] for s, v in scored.items()},
        "matched_gt_by_seed": {s: v["ledger"] for s, v in scored.items()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gt", "frames", "out"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, action="append", help="Repeat in matching input order (default 0)")
    for name in ("baseline", "fusion", "no-rgb", "shuffled"):
        parser.add_argument("--" + name, action="append", required=name != "shuffled")
    run(parser.parse_args())
