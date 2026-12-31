"""Frame tokens, temporal residuals and text-based window classification."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from .backbone import Transformer


@dataclass(frozen=True)
class ModelConfig:
    frames: int = 6
    hidden: int = 256
    context_tokens: int = 8

    def __post_init__(self):
        if not 2 <= self.frames <= 78:
            raise ValueError("frames must be in [2, 78] for the CLIP positional table")
        if self.hidden < 1 or not 0 <= self.context_tokens <= 74:
            raise ValueError("hidden must be positive and context_tokens must be in [0, 74]")


def normalize(x):
    return F.normalize(x, dim=-1, eps=1e-6)


class FrameEncoder(nn.Module):
    """Map [batch, frames, 512] CLIP features to position-aware frame tokens."""

    def __init__(self, config):
        super().__init__()
        h = config.hidden
        self.temporal_conv1 = nn.Conv1d(512, h, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(h)
        self.pool1 = nn.MaxPool1d(3, stride=1, padding=1)
        self.dropout = nn.Dropout(0.1)
        self.temporal_conv2 = nn.Conv1d(h, h, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(h)
        self.pool2 = nn.AvgPool1d(3, stride=1, padding=1)
        self.proj_conv = nn.Conv1d(h, 512, 1)
        self.temporal_embedding = nn.Embedding(config.frames, 512)
        self.layer_norm = nn.LayerNorm(512)

    def forward(self, features):
        x = features.float().transpose(1, 2)
        x = self.dropout(self.pool1(F.relu(self.bn1(self.temporal_conv1(x)))))
        x = self.pool2(F.relu(self.bn2(self.temporal_conv2(x))))
        x = self.proj_conv(x).transpose(1, 2)
        return self.layer_norm(x + self.temporal_embedding.weight)


class TemporalEncoder(nn.Module):
    """CLIP4Clip seqTransf initialized from the first four CLIP text blocks."""

    def __init__(self, clip):
        super().__init__()
        self.positions = nn.Parameter(clip.positional_embedding.detach().float().clone())
        self.transformer = Transformer(512, 4, eps=1e-12)
        self.transformer.resblocks.load_state_dict(clip.transformer.resblocks[:4].state_dict())

    def forward(self, tokens):
        changes = normalize(tokens[:, 1:] - tokens[:, :-1])
        x = self.transformer(changes + self.positions[:changes.size(1)])
        return normalize(normalize(x + changes).mean(dim=1))


class TextPrompts(nn.Module):
    """Shared learnable tokens between the class name and end-of-text token."""

    def __init__(self, context_tokens):
        super().__init__()
        # OpenAI CLIP BPE for "real" and "fake", including SOT and EOT.
        ids = torch.tensor([[49406, 1532, 49407], [49406, 5777, 49407]])
        self.register_buffer("ids", ids, persistent=False)
        self.context = nn.Parameter(torch.empty(context_tokens, 512))
        nn.init.normal_(self.context, std=0.02)

    def forward(self, clip):
        fixed = clip.token_embedding(self.ids)
        context = self.context.expand(2, -1, -1)
        embeddings = torch.cat((fixed[:, :2], context, fixed[:, 2:]), dim=1)
        return normalize(clip.encode_text(embeddings, embeddings.size(1) - 1).float())


class Output(NamedTuple):
    logits: torch.Tensor
    tokens: torch.Tensor
    auxiliary_logits: torch.Tensor


class RRCLIP(nn.Module):
    """Score a fixed-length window. Column 1 corresponds to interpolation."""

    def __init__(self, clip, config):
        super().__init__()
        self.config = config
        self.clip = clip.requires_grad_(False)
        self.encoder = FrameEncoder(config)
        self.temporal = TemporalEncoder(clip)
        self.prompts = TextPrompts(config.context_tokens)
        self.classifier = nn.Linear(512, 2)

    def forward(self, video):
        if video.ndim != 5 or video.shape[1] != self.config.frames:
            raise ValueError(f"expected [batch, {self.config.frames}, 3, 224, 224] input")
        with torch.no_grad():
            features = self.clip.visual(video.flatten(0, 1))
        tokens = self.encoder(features.view(*video.shape[:2], -1))
        window = self.temporal(tokens)
        text = self.prompts(self.clip)
        scale = self.clip.logit_scale.exp().clamp(max=100)
        logits = scale * (window @ text.T)
        return Output(logits, tokens, self.classifier(window))
