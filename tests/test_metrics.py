import csv
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, TensorDataset

from rrclip.metrics import binary_auc, evaluate, format_metrics


class FixedModel(torch.nn.Module):
    def forward(self, video):
        if self.training or torch.is_grad_enabled():
            raise AssertionError("expected evaluation mode with gradients disabled")
        return SimpleNamespace(logits=video)


class MetricTests(unittest.TestCase):
    def test_auc(self):
        labels = torch.tensor([1, 0, 0, 1])
        self.assertEqual(binary_auc(labels, labels), 1.0)
        self.assertEqual(binary_auc(labels, 1 - labels), 0.0)
        self.assertEqual(binary_auc(labels, torch.ones(4)), 0.5)
        # One tie and three wins among four positive-negative pairs.
        scores = torch.tensor([0.5, 0.5, 0.1, 0.8])
        self.assertEqual(binary_auc(labels, scores), 0.875)
        self.assertEqual(binary_auc(labels.flip(0), scores.flip(0)), 0.875)
        self.assertTrue(math.isnan(binary_auc(torch.zeros(4), scores)))

    def test_invalid_scores(self):
        with self.assertRaises(ValueError):
            binary_auc(torch.tensor([0, 1]), torch.tensor([0.2, float("nan")]))

    def test_uneven_batches_and_csv(self):
        logits = torch.tensor([[0., 1.], [2., 0.], [1., 1.]])
        labels = torch.tensor([1, 0, 1])
        loader = DataLoader(TensorDataset(logits, labels, labels, labels), batch_size=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "output" / "predictions.csv"
            metrics = evaluate(FixedModel(), loader, "cpu", path)
            with path.open(newline="") as stream:
                rows = list(csv.reader(stream))
        self.assertEqual(metrics["windows"], 3)
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        self.assertEqual(metrics["auc"], 1.0)
        ce = (math.log1p(math.exp(-1)) + math.log1p(math.exp(-2)) + math.log(2)) / 3
        self.assertAlmostEqual(metrics["ce"], ce, places=6)
        self.assertIn("66.67%", format_metrics(metrics))
        self.assertEqual(rows[0], ["window", "label", "prediction", "score"])
        self.assertEqual([row[:3] for row in rows[1:]], [
            ["0", "1", "1"], ["1", "0", "0"], ["2", "1", "0"],
        ])
        self.assertAlmostEqual(float(rows[1][3]), 1 / (1 + math.exp(-1)))
        self.assertEqual(float(rows[-1][3]), 0.5)

    def test_single_class_and_empty_loader(self):
        loader = [(torch.tensor([[0., 1.]]), torch.ones(1, dtype=torch.long), None, None)]
        metrics = evaluate(FixedModel(), loader, "cpu")
        self.assertIn("N/A", format_metrics(metrics))
        with self.assertRaises(ValueError):
            evaluate(FixedModel(), [], "cpu")


if __name__ == "__main__":
    unittest.main()
