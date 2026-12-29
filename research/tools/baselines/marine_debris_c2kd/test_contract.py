"""Synthetic regression tests for matching, losses and invalid annotations."""
import unittest
import tempfile
from pathlib import Path

import torch
from mmengine.structures import InstanceData

from .data import LitterPairs
from .model import (average_instances, cross_loss, kendall, LitterDetector, objective,
                    make_optimizer, schedule_lr)
from .smoke import CLASSES, fixtures


class LossTests(unittest.TestCase):
    def test_lr_schedule(self):
        opt = make_optimizer(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2), lr=.01)
        for step, expected in [(0, .002), (4, .01), (99, .0005)]:
            schedule_lr(opt, step, 100)
            self.assertAlmostEqual(opt.param_groups[0]["lr"], expected)
            self.assertAlmostEqual(opt.param_groups[2]["lr"], expected*.1)

    def test_full_kl_one_way_and_denominator(self):
        s = torch.tensor([[1., 0., 2.]], requires_grad=True)
        v = torch.tensor([[4., 1., 2.]], requires_grad=True)
        y = torch.tensor([0])
        kd, count = cross_loss("M1", s, v, y, 3)
        expected = (v.softmax(1) * (v.log_softmax(1)-s.log_softmax(1))).sum()/3
        torch.testing.assert_close(kd, expected)
        kd.backward()
        self.assertEqual(count, 1)
        self.assertIsNone(v.grad)
        self.assertNotEqual(float(s.grad[0, 0]), 0)

    def test_gate_and_non_target_gradients(self):
        s = torch.tensor([[4., 2., 1.]]*3, requires_grad=True)
        v = torch.tensor([[4., 1., 2.], [1., 2., 4.], [2., 2., 2.]], requires_grad=True)
        y = torch.zeros(3, dtype=torch.long)
        torch.testing.assert_close(kendall(s, v), torch.tensor([1/3, -1., 0.]))
        kd, count = cross_loss("M3", s, v, y, 4)
        self.assertEqual(count, 1)
        self.assertAlmostEqual(float(kd.detach()), float(torch.tanh(torch.tensor(.5)))/4, places=6)
        kd.backward()
        for z in (s, v):
            self.assertEqual(float(z.grad[:, 0].abs().sum()), 0)
            self.assertEqual(float(z.grad[1:].abs().sum()), 0)
            self.assertGreater(float(z.grad[0, 1:].abs().sum()), 0)

    def test_empty_and_rejected(self):
        for n in (0, 1):
            s = torch.tensor([[2., 1., 0.]]*n).reshape(n, 3).requires_grad_()
            kd, count = cross_loss("M3", s, s.flip(1), torch.zeros(n, dtype=torch.long), n)
            kd.backward()
            self.assertEqual((count, kd.item(), s.grad.abs().sum().item()), (0, 0., 0.))

    def test_binary_guard(self):
        z = torch.ones(1, 2)
        with self.assertRaises(ValueError):
            cross_loss("M3", z, z, torch.tensor([0]), 1)

    def test_positive_average(self):
        z = torch.arange(12.).reshape(4, 3).requires_grad_()
        gt = InstanceData(labels=torch.tensor([0, 0, 1]))
        gt.set_metainfo(dict(assignment=(torch.tensor([0, 1, 3]), torch.tensor([1, 0, 1]))))
        items = average_instances(z, gt, ("left", "right", "unassigned"))
        self.assertEqual(set(items), {"left", "right"})
        torch.testing.assert_close(items["right"][0], (z[0] + z[3])/2)
        items["right"][0].sum().backward()
        torch.testing.assert_close(z.grad[:, 0], torch.tensor([.5, 0., 0., .5]))


class DataTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.manifest = fixtures(Path(folder.name))
        self.data = LitterPairs(self.manifest, CLASSES, 128)

    def test_duplicate_pair(self):
        self.data.rows[0]["sonar"]["objects"][1]["pair_id"] = "0"
        with self.assertRaisesRegex(ValueError, "pair_id"):
            self.data[0]

    def test_bad_annotation(self):
        self.data.rows[0]["optical"]["objects"][0]["category"] = "net"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.data[0]
        self.data.rows[0]["sonar"]["objects"][0]["xyxy"][0] = -1
        with self.assertRaisesRegex(ValueError, "xyxy"):
            self.data[0]

    def test_sonar_only_skips_optical(self):
        data = LitterPairs(self.manifest, CLASSES, 64, sonar_only=True)
        data.rows[0]["optical"]["image"] = "missing.png"
        self.assertIsNone(data[0].optical)
        torch.testing.assert_close(data[0].sonar.boxes[0], torch.tensor([3., 4., 20., 23.]))

    def test_all_empty_or_optical_missing(self):
        from mmengine.logging import MMLogger
        import logging
        MMLogger.get_current_instance().setLevel(logging.WARNING)
        s, v = LitterDetector(CLASSES), LitterDetector(CLASSES)
        for index in (4, 5):
            s.zero_grad(set_to_none=True)
            v.zero_grad(set_to_none=True)
            total, kd, info = objective("M3", s, v, [self.data[index]], .5)
            self.assertTrue(torch.isfinite(total))
            self.assertEqual((kd.item(), info["paired"], info["passed"]), (0., 0, 0))
            total.backward()
            self.assertTrue(any(p.grad is not None for p in s.parameters()))
            self.assertEqual(any(p.grad is not None for p in v.parameters()), index == 5)


if __name__ == "__main__":
    unittest.main()
