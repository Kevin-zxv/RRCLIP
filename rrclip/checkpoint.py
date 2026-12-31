"""Compact inference checkpoints and a reader for original seqTransf runs."""

from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from .backbone import CLIP, load_clip
from .model import ModelConfig, RRCLIP, normalize

FORMAT = "rrclip-v1"
COMPONENTS = ("encoder", "temporal", "prompts", "classifier")


def save_checkpoint(path, model, epoch, metrics, settings):
    """Keep the trained detector without the frozen CLIP or data paths."""
    state = {name: getattr(model, name).state_dict() for name in COMPONENTS}
    checkpoint = {
        "format": FORMAT,
        "config": asdict(model.config),
        "state": state,
        "epoch": epoch,
        "metrics": metrics,
        "settings": settings,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_detector(path, device, clip_path=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") == FORMAT:
        config = ModelConfig(**checkpoint["config"])
        model = RRCLIP(load_clip(clip_path, device), config)
        for name in COMPONENTS:
            getattr(model, name).load_state_dict(checkpoint["state"][name])
    elif "clip_model_state" in checkpoint and "frame_encoder_state" in checkpoint:
        model = _load_original(checkpoint, device)
    else:
        raise ValueError(f"{path} is not an RRCLIP checkpoint")
    return model.to(device).eval()


def _substate(state, prefix):
    return {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}


class _CachedText(nn.Module):
    """Original runs cached token embeddings before loading pretrained weights."""

    @torch.no_grad()
    def __init__(self, clip, state, position):
        super().__init__()
        device = clip.logit_scale.device
        if state:
            prefix, suffix = state["token_prefix"], state["token_suffix"]
            eot = state["tokenized_prompts"].argmax(dim=1).to(device)
            if position == "front":
                ctx = state["ctx"].expand(2, -1, -1)
                prefix = torch.cat((prefix, ctx), dim=1)
                eot += ctx.size(1)
            elif position != "end":
                raise ValueError(f"Unknown original prompt position {position}")
            # In the original 'end' mode, appended context fell outside the 77 tokens.
            embeddings = torch.cat((prefix, suffix), dim=1)[:, :77].to(device)
        else:
            # CLIP BPE for "a video of a {real,fake} event."
            ids = torch.zeros((2, 77), dtype=torch.long, device=device)
            for row, word in enumerate((1532, 5777)):
                ids[row, :9] = ids.new_tensor([49406, 320, 1455, 539, 320, word, 1655, 269, 49407])
            embeddings = clip.token_embedding(ids)
            eot = 8
        self.register_buffer("text", normalize(clip.encode_text(embeddings, eot)).float())

    def forward(self, clip):
        return self.text


class _ProjectionEncoder(nn.Module):
    """The earlier triplet checkpoint used an MLP instead of temporal convolution."""

    def __init__(self, config):
        super().__init__()
        self.frame_projection = nn.Sequential(
            nn.Linear(512, config.hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(config.hidden, 512)
        )
        self.temporal_embedding = nn.Embedding(config.frames, 512)
        self.layer_norm = nn.LayerNorm(512)

    def forward(self, x):
        return self.layer_norm(self.frame_projection(x.float()) + self.temporal_embedding.weight)


def _load_original(checkpoint, device):
    args = checkpoint["args"]
    if args["sim_header"] != "seqTransf" or args["pretrained_clip_name"] != "ViT-B/32":
        raise ValueError("Original checkpoints require ViT-B/32 and seqTransf")
    config = ModelConfig(args["frames_per_video"], args["token_hidden_dim"], 0)
    state = checkpoint["clip_model_state"]
    clip = CLIP.from_state(_substate(state, "clip."), device)
    model = RRCLIP(clip, config)
    encoder = checkpoint["frame_encoder_state"]
    if "temporal_conv1.weight" in encoder:
        # Some CNN runs also saved an unused MLP.
        encoder = {k: v for k, v in encoder.items() if not k.startswith("frame_projection.")}
    else:
        model.encoder = _ProjectionEncoder(config)
    model.encoder.load_state_dict(encoder)
    model.temporal.transformer.load_state_dict(_substate(state, "transformerClip."))
    with torch.no_grad():
        model.temporal.positions.copy_(state["frame_position_embeddings.weight"])
    model.classifier.load_state_dict(_substate(state, "classification_head."))
    model.prompts = _CachedText(clip, _substate(state, "prompt_learner."), args.get("text_prompt_pos"))
    return model
