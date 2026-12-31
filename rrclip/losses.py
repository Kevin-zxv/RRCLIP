"""Contrastive and class-conditional domain losses for RRCLIP."""

import torch
from torch import nn
from torch.nn import functional as F


def frame_contrastive_loss(
    tokens, frame_labels, temperature=0.1, margin=0.0,
    push_margin=1.0, push_weight=1.0, soft_scale=0.1,
):
    """Contrast all frames in a batch and penalize similar opposite-label pairs."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    frames = F.normalize(tokens.float().flatten(0, 1), dim=-1, eps=1e-6)
    if frames.size(0) <= 1:
        return frames.sum() * 0

    labels = frame_labels.flatten()
    similarity = frames @ frames.T
    diagonal = torch.eye(len(frames), dtype=torch.bool, device=frames.device)
    negative = labels[:, None] != labels[None, :]
    positive = ~(negative | diagonal)
    logits = similarity / temperature - margin * negative
    log_prob = F.log_softmax(logits.masked_fill(diagonal, float("-inf")), dim=1)

    # Replace excluded entries before summing to avoid multiplying -inf by zero.
    counts = positive.sum(dim=1)
    sums = log_prob.masked_fill(~positive, 0).sum(dim=1)
    contrast = -(sums / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)

    excess = similarity - (1.0 - push_margin)
    penalty = F.relu(excess) + soft_scale * F.softplus(excess)
    push = (penalty * negative).sum(dim=1) / negative.sum(dim=1).clamp_min(1)
    return contrast + push_weight * push.mean()


def video_text_loss(logits, labels):
    """Build one text column per video label and match the diagonal both ways."""
    pairs = logits.index_select(1, labels)
    targets = torch.arange(len(labels), device=logits.device)
    return (F.cross_entropy(pairs, targets) + F.cross_entropy(pairs.T, targets)) / 2


class _ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, strength):
        ctx.strength = strength
        return features.view_as(features)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.strength * gradient, None


class DomainAdversary(nn.Module):
    """Predict the source domain separately for real and interpolated windows."""

    def __init__(self, dim, num_domains, weights=(1.0, 1.0), strengths=(1.0, 1.0)):
        super().__init__()
        if len(weights) != 2 or len(strengths) != 2:
            raise ValueError("provide one weight and one reversal strength per class")
        self.num_domains = num_domains
        self.weights = weights
        self.strengths = strengths
        hidden = max(dim // 2, 64)
        self.discriminators = nn.ModuleList(
            nn.Sequential(
                nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(hidden, num_domains),
            )
            for _ in range(2)
        )

    def forward(self, tokens, labels, domains):
        features = F.normalize(tokens.mean(dim=1), dim=-1, eps=1e-6)
        # The original objective assigns zero to the source and one elsewhere.
        targets = 1 - F.one_hot(domains, self.num_domains)
        loss = features.new_zeros(())
        for label, discriminator in enumerate(self.discriminators):
            selected = labels == label
            if selected.any():
                x = _ReverseGradient.apply(features[selected], self.strengths[label])
                scores = discriminator(x)
                bce = F.binary_cross_entropy_with_logits(scores, targets[selected].to(scores))
                loss = loss + self.weights[label] * bce
        return loss
