"""CPU checks for the detector and the portable checkpoint format."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from rrclip.backbone import Transformer
from rrclip.checkpoint import load_detector, save_checkpoint
from rrclip.data import split_by_video
from rrclip.model import ModelConfig, RRCLIP


class SmallBackbone(nn.Module):
    """Use deterministic input features to test RRCLIP without a CLIP download."""

    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(nn.Flatten(), nn.Linear(3 * 2 * 2, 512))
        self.transformer = Transformer(512, 4)
        self.positional_embedding = nn.Parameter(torch.randn(77, 512))
        self.logit_scale = nn.Parameter(torch.tensor(1.))
        self.token_embedding = nn.Embedding(8, 512)

    def encode_text(self, embeddings, eot):
        # Simulate context-dependent text features for the gradient check.
        return embeddings[:, :eot + 1].sum(dim=1)


class ModelTests(unittest.TestCase):
    def test_video_split_is_disjoint_and_repeatable(self):
        data = SimpleNamespace(groups=["a", "a", "b", "b", "a", "c", "b", "c"])
        train, val = split_by_video(data, 0.3, 42)
        self.assertEqual(val.indices, split_by_video(data, 0.3, 42)[1].indices)
        self.assertEqual(sorted(train.indices + val.indices), list(range(len(data.groups))))
        train_groups = {data.groups[i] for i in train.indices}
        val_groups = {data.groups[i] for i in val.indices}
        self.assertFalse(train_groups.intersection(val_groups))
        self.assertEqual(split_by_video(data, 0, 42), (data, None))
        with self.assertRaises(ValueError):
            split_by_video(SimpleNamespace(groups=["one"]), 0.2, 42)

    def test_model_and_checkpoint(self):
        torch.manual_seed(42)
        config = ModelConfig(hidden=16)
        backbone = SmallBackbone()
        model = RRCLIP(backbone, config).eval()
        # Remap special token IDs into the small stand-in vocabulary.
        model.prompts.ids.remainder_(8)
        model.temporal.requires_grad_(False)
        video = torch.randn(2, 6, 3, 2, 2)
        output = model(video)
        self.assertEqual(output.logits.shape, (2, 2))
        self.assertEqual(output.tokens.shape, (2, 6, 512))
        (output.logits.sum() + output.auxiliary_logits.sum()).backward()
        self.assertTrue(all(p.grad is None for p in backbone.parameters()))
        for p in (model.prompts.context, model.encoder.temporal_conv1.weight, model.classifier.weight):
            self.assertGreater(p.grad.norm().item(), 0)
            self.assertTrue(torch.isfinite(p.grad).all())
        with self.assertRaises(ValueError):
            model(video[:, :-1])

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "detector.pt"
            save_checkpoint(path, model, 1, {}, {})
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.assertNotIn("clip", state["state"])
            with patch("rrclip.checkpoint.load_clip", return_value=backbone):
                restored = load_detector(path, "cpu")
            restored.prompts.ids.remainder_(8)
            with torch.no_grad():
                torch.testing.assert_close(restored(video).logits, output.logits)

    def test_invalid_configuration(self):
        for values in ({"frames": 1}, {"frames": 79}, {"context_tokens": 75}, {"hidden": 0}):
            with self.subTest(**values), self.assertRaises(ValueError):
                ModelConfig(**values)


if __name__ == "__main__":
    unittest.main()
