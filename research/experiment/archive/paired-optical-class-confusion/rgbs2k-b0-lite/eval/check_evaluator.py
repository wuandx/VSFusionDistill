"""Small deterministic regression cases for the scorer; all geometry is synthetic."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from evaluate import PooledAP, match, reduce_raw, run, validated_gt


def gtbox(i, rect, cls=1, image=1):
    return dict(id=i, image_id=image, category_id=cls, bbox=rect,
                area=rect[2] * rect[3], iscrowd=0)


def det(i, rect, cls=1, score=.9):
    return i, cls, score, rect


def basic_data():
    images = [dict(id=i, width=64, height=64) for i in (1, 2, 3, 4)]
    cats = [dict(id=i, name=str(i)) for i in (1, 2, 3)]
    anns = [gtbox(11, [0, 0, 8, 8]), gtbox(12, [8, 0, 8, 8], 2),
            gtbox(21, [3, 3, 5, 5], 1, 2), gtbox(41, [1, 1, 5, 5], 1, 4)]
    manifest = {"rows": [dict(image_id=i, sample_id=f"unit-{i}",
                              complex_shared_multiclass=i == 1, recording_id=None)
                         for i in (1, 2, 3, 4)]}
    return dict(images=images, categories=cats, annotations=anns), manifest


def write(path, content):
    path.write_text(json.dumps(content), encoding="utf-8")
    return str(path)


def write_raw(folder, name, values):
    np.savez_compressed(folder / (name + ".npz"), **{
        str(i): np.asarray(rows, dtype=np.float32).reshape(-1, 8) for i, rows in values.items()})
    return write(folder / (name + ".json"), dict(format="raw-yolox-npz-v1", category_ids=[1, 2, 3],
                 npz_file=name + ".npz", frames=[{"image_id": i} for i in values]))


class EvaluatorTests(unittest.TestCase):
    def test_two_objects_one_candidate_and_class_blind(self):
        an = [gtbox(1, [0, 0, 10, 10]), gtbox(2, [3, 0, 10, 10], 2)]
        d = [det(10, [2, 0, 10, 10])]
        self.assertEqual(set(match(an, d)), {2})
        d.append(det(11, [6, 0, 10, 10]))
        m = match(an, d)
        self.assertEqual({k: v["candidate_id"] for k, v in m.items()}, {1: 10, 2: 11})
        self.assertEqual(m, match(an[::-1], d[::-1]))

    def test_touching_same_class_objects(self):
        boxes = np.array([[0, 0, 10, 8, 1, .9, .1], [10, 0, 10, 8, 1, .8, .2]])
        kept = reduce_raw(np.arange(2), boxes, np.array([1, 2]), diagnostic=True)
        m = match([gtbox(4, [0, 0, 10, 8]), gtbox(5, [10, 0, 10, 8])], kept)
        self.assertEqual(set(m), {4, 5})

    def test_ap_and_class_blind_nms_have_distinct_operating_points(self):
        boxes = np.array([[0, 0, 4, 4, 1, .9, .1], [0, 0, 4, 4, 1, .1, .9],
                          [10, 10, 4, 4, 1, .1, .05]])
        ap = reduce_raw(np.arange(3), boxes, np.array([1, 2]), diagnostic=False)
        op = reduce_raw(np.arange(3), boxes, np.array([1, 2]), diagnostic=True)
        self.assertEqual(len(ap), 3)
        self.assertEqual([d[0] for d in op], [0])

    def test_zero_gt_and_weighted_coco_ties(self):
        gt, _ = basic_data()
        preds = [dict(image_id=i, bbox=b, category_id=1, score=.75)
                 for i, b in [(1, [30, 30, 8, 8]), (1, [0, 0, 8, 8]),
                              (2, [3, 3, 5, 5]), (3, [0, 0, 3, 3])]]
        src = PooledAP(gt, deepcopy(preds))
        weights = [2, 0, 1, 2]
        out = dict(images=[], categories=gt["categories"], annotations=[])
        copied = []
        for iid, count in zip(src.ids, weights):
            for _ in range(count):
                j = len(out["images"]) + 1
                out["images"].append(dict(id=j))
                for ann in gt["annotations"]:
                    if ann["image_id"] == iid:
                        out["annotations"].append(dict(ann, image_id=j, id=len(out["annotations"]) + 1))
                copied.extend(dict(r, image_id=j) for r in preds if r["image_id"] == iid)
        expected = PooledAP(out, copied).score(np.ones(len(out["images"]), int))[0]
        got = src.score(np.array(weights))[0]
        self.assertAlmostEqual(expected, got)
        pooled, classes = src.score(np.zeros(4, int))
        self.assertIsNone(pooled)
        self.assertTrue(all(c is None for c in classes.values()))
        self.assertEqual(PooledAP(gt, []).score(np.ones(4, int))[0], 0)

    def test_coco_limit_is_per_category_diagnostic_limit_is_global(self):
        boxes = np.asarray([[2*j, 0, 1, 1, 1, .8, .1] for j in range(105)] + [[0, 2, 1, 1, 1, .1, .6]])
        args = (np.arange(len(boxes)), boxes, np.asarray([1, 2]))
        self.assertEqual(len(reduce_raw(*args, diagnostic=False)), 101)
        self.assertEqual(len(reduce_raw(*args, diagnostic=True)), 100)

    def test_raw_cli_contract_and_failed_identity(self):
        gt, manifest = basic_data()
        # 1 correction, 1 harm, 1 preserved correct, 1 miss and a false alarm on an empty frame.
        av = {1: [[0, 0, 8, 8, 1, .1, .95, 0], [8, 0, 8, 8, 1, .1, .85, 0]],
              2: [[3, 3, 5, 5, 1, .8, .1, 0]], 3: [[1, 1, 3, 3, 1, .6, .2, 0]], 4: []}
        bv = deepcopy(av)
        bv[1][0][5:7], bv[1][1][5:7] = [.95, .1], [.85, .1]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = write_raw(root, "a", av)
            b = write_raw(root, "b", bv)
            no = write_raw(root, "no", av)
            out = root / "result.json"
            args = SimpleNamespace(gt=write(root / "gt.json", gt), frames=write(root / "frames.json", manifest),
                                   baseline=[a], fusion=[b], no_rgb=[no], seed=[0], shuffled=[a], out=str(out))
            run(args)
            doc = json.loads(out.read_bytes())
            seed = doc["groups"]["all"]["seedwise"]["0"]
            c = seed["comparisons_to_baseline"]["fusion"]
            self.assertEqual((c["wrong_to_correct"], c["correct_to_wrong"], c["both_correct"], c["both_missed"]),
                             (1, 1, 1, 1))
            arms = seed["arms"]["baseline"]
            self.assertEqual(arms["empty_frames"], 1)
            self.assertEqual(arms["false_alarms_per_empty_frame"], 1.)
            self.assertEqual(arms["localization_recall"], .75)
            self.assertEqual(arms["class_false_positives"], 2)
            self.assertEqual(doc["groups"]["complex_shared_multiclass"]["frames"], 1)
            self.assertNotIn("metrics", doc["groups"]["all"]["fusion_vs_baseline_intervals"])
            alias = json.loads(Path(a).read_bytes())
            alias_file = root / "alias.json"
            args.no_rgb = [write(alias_file, alias)]
            with self.assertRaisesRegex(ValueError, "Aliased"):
                run(args)
            with np.load(root / alias["npz_file"]) as archive:
                alias["independent_no_rgb_sha256_by_image_id"] = {
                    k: hashlib.sha256(np.ascontiguousarray(archive[k]).tobytes()).hexdigest()
                    for k in archive.files}
            args.no_rgb = [write(alias_file, alias)]
            run(args)
            alias["independent_no_rgb_sha256_by_image_id"]["1"] = "incorrect"
            args.no_rgb = [write(alias_file, alias)]
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                run(args)
            args.no_rgb = [b]
            with self.assertRaisesRegex(ValueError, "Missing-RGB"):
                run(args)
            args.no_rgb = [no]
            bv[1][0][0] += 1
            args.fusion = [write_raw(root, "drift", bv)]
            with self.assertRaisesRegex(ValueError, "Frozen B0"):
                run(args)

    def test_manifest_must_cover_all_images_and_correct_sample_ids(self):
        gt, manifest = basic_data()
        alternate = deepcopy(manifest)
        alternate["rows"].pop()
        with self.assertRaisesRegex(ValueError, "image set"):
            validated_gt(gt, alternate)
        gt["images"][0]["sample_id"] = "unrelated"
        with self.assertRaisesRegex(ValueError, "Sample ID"):
            validated_gt(gt, manifest)


if __name__ == "__main__":
    unittest.main()
