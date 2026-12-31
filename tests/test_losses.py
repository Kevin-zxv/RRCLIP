import math
import unittest

import torch
from torch.nn import functional as F

from rrclip.losses import DomainAdversary, frame_contrastive_loss, video_text_loss


class LossTests(unittest.TestCase):
    def test_frame_loss_excludes_self_and_anchors_without_positives(self):
        tokens = torch.tensor([[[1., 0.], [1., 0.], [0., 1.]]], requires_grad=True)
        labels = torch.tensor([[0, 0, 1]])
        loss = frame_contrastive_loss(tokens, labels, temperature=1, push_weight=0)
        self.assertAlmostEqual(loss.item(), math.log1p(math.exp(-1)), places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(tokens.grad).all())
        self.assertGreater(tokens.grad.norm().item(), 0)

    def test_singleton_and_no_positive_pairs(self):
        for count in (1, 2):
            tokens = torch.ones(1, count, 3, requires_grad=True)
            labels = torch.arange(count).unsqueeze(0)
            loss = frame_contrastive_loss(tokens, labels, push_weight=0)
            self.assertEqual(loss.item(), 0)
            loss.backward()
            self.assertEqual(tokens.grad.norm().item(), 0)

    def test_negative_penalty_across_windows(self):
        tokens = torch.tensor([[[1., 0.]], [[3., 4.]]], requires_grad=True)
        loss = frame_contrastive_loss(tokens, torch.tensor([[0], [1]]))
        self.assertAlmostEqual(loss.item(), 0.6 + 0.1 * math.log1p(math.exp(0.6)), places=6)
        loss.backward()
        self.assertGreater(tokens.grad.norm().item(), 0)

    def test_video_text_pairs_repeat_labels(self):
        logits = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], requires_grad=True)
        loss = video_text_loss(logits, torch.tensor([1, 0, 1]))
        pairs = torch.tensor([[2., 1., 2.], [4., 3., 4.], [6., 5., 6.]])
        expected = -(pairs.log_softmax(0) + pairs.log_softmax(1)).diag().mean() / 2
        self.assertTrue(torch.allclose(loss, expected))
        loss.backward()
        self.assertGreater(logits.grad.norm().item(), 0)

    def test_domain_gradients_reverse_only_for_features(self):
        model = DomainAdversary(3, 2, weights=(2., 1.), strengths=(0.5, 2.)).eval()
        tokens = torch.randn(3, 2, 3, requires_grad=True)
        labels = torch.tensor([0, 0, 1])
        domains = torch.tensor([1, 0, 0])
        loss = model(tokens, labels, domains)

        features = F.normalize(tokens.mean(1), dim=-1)
        real, fake = model.discriminators
        expected = 2 * F.binary_cross_entropy_with_logits(
            real(features[:2]), torch.tensor([[1., 0.], [0., 1.]])
        ) + F.binary_cross_entropy_with_logits(fake(features[2:]), torch.tensor([[0., 1.]]))
        self.assertTrue(torch.allclose(loss, expected))
        params = (tokens, real[0].weight, fake[0].weight)
        gradients = torch.autograd.grad(expected, params)
        loss.backward()
        scales = torch.tensor([-0.5, -0.5, -2.]).view(-1, 1, 1)
        self.assertTrue(torch.allclose(tokens.grad, gradients[0] * scales))
        for p, g in zip(params[1:], gradients[1:]):
            self.assertTrue(torch.allclose(p.grad, g))

    def test_missing_window_class(self):
        model = DomainAdversary(3, 2)
        loss = model(torch.randn(1, 2, 3), torch.tensor([1]), torch.tensor([0]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNone(model.discriminators[0][0].weight.grad)


if __name__ == "__main__":
    unittest.main()
