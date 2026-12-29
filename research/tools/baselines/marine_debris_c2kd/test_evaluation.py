"""Metric and partition tests independent of trained predictions."""
import errno
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from .data import LitterPairs
from .demo import generate
from .evaluation import original_boxes, coco_metrics, replace_output
from .smoke import CLASSES
from .train import audit_splits


class ArtifactTests(unittest.TestCase):
    @patch("marine_debris_c2kd.evaluation.time.sleep")
    def test_replace_retries_sharing_violation(self, sleep):
        temporary = Mock()
        temporary.replace.side_effect = [PermissionError(errno.EACCES, "locked"), None]
        destination = Path("progress.json")
        replace_output(temporary, destination)
        self.assertEqual(temporary.replace.call_count, 2)
        temporary.replace.assert_called_with(destination)
        sleep.assert_called_once()

    @patch("marine_debris_c2kd.evaluation.time.sleep")
    def test_replace_surfaces_storage_errors(self, sleep):
        temporary = Mock()
        temporary.replace.side_effect = OSError(errno.ENOSPC, "out of space")
        with self.assertRaises(OSError) as error:
            replace_output(temporary, Path("last.pt"))
        self.assertEqual(error.exception.errno, errno.ENOSPC)
        sleep.assert_not_called()


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.gt = dict(images=[dict(id=1), dict(id=2)],
                       annotations=[dict(id=1, image_id=1, category_id=1, bbox=[0,0,10,10],
                                         area=100, iscrowd=0)],
                       categories=[dict(id=1, name="can"), dict(id=2, name="bag")])
        self.hit = dict(image_id=1, category_id=1, bbox=[0,0,10,10], score=.8)

    def test_precision_and_empty_frame(self):
        fp = dict(self.hit, image_id=2, score=.9)
        result = coco_metrics(self.gt, [self.hit, fp])
        self.assertAlmostEqual(result["mAP"], .5)
        self.assertIsNone(result["per_class_mAP"]["bag"])
        self.assertAlmostEqual(coco_metrics(self.gt, [self.hit])["mAP"], 1.)
        self.assertEqual(coco_metrics(self.gt, [])["mAP"], 0.)
        with self.assertRaises(ValueError):
            coco_metrics(dict(self.gt, annotations=[]), [])

    def test_iou_thresholds(self):
        result = coco_metrics(self.gt, [dict(self.hit, bbox=[0,0,10,6.2])])
        self.assertAlmostEqual(result["AP50"], 1.)
        self.assertEqual(result["AP75"], 0.)
        self.assertAlmostEqual(result["mAP"], .3)  # 0.50, 0.55 and 0.60

    def test_inverse_resize_and_clip(self):
        view = SimpleNamespace(original_wh=(101,139), resized_wh=(93,128))
        box = torch.tensor([[0.,0.,93.,128.], [-1.,64.,121.,132.]])
        mapped = original_boxes(box, view)
        torch.testing.assert_close(torch.tensor(mapped),
                                   torch.tensor([[0.,0.,101.,139.],[0.,69.5,101.,69.5]]))

    def test_split_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = LitterPairs(generate(root, "train", 2, 4), CLASSES, 128)
            v = LitterPairs(generate(root, "val", 2, 5), CLASSES, 128, sonar_only=True)
            audit_splits(t, v)
            for k in ("recording", "sample_id"):
                old = v.rows[0][k]
                v.rows[0][k] = t.rows[0][k]
                with self.assertRaisesRegex(ValueError, k):
                    audit_splits(t, v)
                v.rows[0][k] = old
            v.rows[0]["sonar"]["image"] = t.rows[0]["sonar"]["image"]
            with self.assertRaisesRegex(ValueError, "identical"):
                audit_splits(t, v)


if __name__ == "__main__":
    unittest.main()
