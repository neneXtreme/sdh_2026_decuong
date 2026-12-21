"""Kiem thu nhanh cong thuc metrics va ten run."""
from __future__ import annotations

import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import torch

from local_eval.config import METRIC_KEYS
from local_eval.metrics import compute_metrics
from local_eval.reporting import make_run_tag


class TestMetrics(unittest.TestCase):
    def test_perfect_prediction(self):
        target = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        probs = torch.tensor([[0.1, 0.9], [0.8, 0.2]])
        res = compute_metrics(probs, target)
        for k in ("dice", "iou", "precision", "recall", "specificity"):
            self.assertAlmostEqual(res[k], 1.0, places=5, msg=k)
        self.assertAlmostEqual(res["mae"], 0.15, places=5)
        self.assertEqual((res["tp"], res["fp"], res["fn"], res["tn"]), (2, 0, 0, 2))
        self.assertEqual(set(METRIC_KEYS), {"dice", "iou", "precision", "recall", "specificity", "mae"})

    def test_known_confusion(self):
        # 4 pixel: TP=1 (gt=1, pred=1), FN=1 (gt=1,pred=0), FP=1 (gt=0,pred=1), TN=1 (gt=0,pred=0)
        target = torch.tensor([1.0, 1.0, 0.0, 0.0])
        probs = torch.tensor([0.9, 0.2, 0.7, 0.1])
        res = compute_metrics(probs, target, smooth=0.0)
        self.assertEqual((res["tp"], res["fp"], res["fn"], res["tn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(res["dice"], 0.5, places=6)
        self.assertAlmostEqual(res["iou"], 1 / 3, places=6)
        self.assertAlmostEqual(res["precision"], 0.5, places=6)
        self.assertAlmostEqual(res["recall"], 0.5, places=6)
        self.assertAlmostEqual(res["specificity"], 0.5, places=6)
        self.assertAlmostEqual(res["mae"], (0.1 + 0.8 + 0.7 + 0.1) / 4, places=6)

    def test_specificity_high_when_no_false_positive(self):
        target = torch.zeros(10)
        probs = torch.full((10,), 0.1)
        res = compute_metrics(probs, target)
        self.assertAlmostEqual(res["specificity"], 1.0, places=5)
        self.assertEqual((res["tp"], res["fp"], res["fn"], res["tn"]), (0, 0, 0, 10))


class TestRunTag(unittest.TestCase):
    def test_increment_and_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n1, tag1, d1 = make_run_tag(root, datetime(2026, 12, 21, 20, 30, 45))
            self.assertEqual((n1, tag1), (1, "run001_20261221_203045"))
            self.assertTrue(d1.is_dir())
            n2, tag2, d2 = make_run_tag(root, datetime(2026, 12, 21, 20, 31, 0))
            self.assertEqual((n2, tag2), (2, "run002_20261221_203100"))
            self.assertTrue(d2.is_dir())


if __name__ == "__main__":
    unittest.main()
