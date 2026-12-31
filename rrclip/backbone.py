"""CLIP ViT-B/32 layers used by RRCLIP. Adapted from OpenAI CLIP and CLIP4Clip."""

import hashlib
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn

CLIP_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
CLIP_URL = f"https://openaipublic.azureedge.net/clip/models/{CLIP_SHA256}/ViT-B-32.pt"


class LayerNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.float()).to(x.dtype)


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class AttentionBlock(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, width // 64)
        self.ln_1 = LayerNorm(width, eps=eps)
        self.ln_2 = LayerNorm(width, eps=eps)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(width, width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(width * 4, width)),
        ]))

    def forward(self, x, mask):
        q = self.ln_1(x)
        x = x + self.attn(q, q, q, need_weights=False, attn_mask=mask)[0]
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self, width, layers, eps=1e-5):
        super().__init__()
        self.resblocks = nn.ModuleList(AttentionBlock(width, eps) for _ in range(layers))

    def forward(self, x, mask=None):
        x = x.transpose(0, 1)
        for block in self.resblocks:
            x = block(x, mask)
        return x.transpose(0, 1)


class VisionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 768, kernel_size=32, stride=32, bias=False)
        self.class_embedding = nn.Parameter(torch.empty(768))
        self.positional_embedding = nn.Parameter(torch.empty(50, 768))
        self.ln_pre = LayerNorm(768)
        self.transformer = Transformer(768, 12)
        self.ln_post = LayerNorm(768)
        self.proj = nn.Parameter(torch.empty(768, 512))

    def forward(self, images):
        x = self.conv1(images.to(self.conv1.weight.dtype)).flatten(2).transpose(1, 2)
        cls = self.class_embedding.to(x.dtype).expand(x.size(0), 1, -1)
        x = torch.cat((cls, x), dim=1) + self.positional_embedding.to(x.dtype)
        x = self.transformer(self.ln_pre(x))
        # Project before selecting CLS to preserve the original fp16 computation.
        return (self.ln_post(x) @ self.proj)[:, 0]


class CLIP(nn.Module):
    """Frozen image and text towers with the original checkpoint's parameter names."""

    def __init__(self):
        super().__init__()
        self.visual = VisionTransformer()
        self.transformer = Transformer(512, 12)
        self.token_embedding = nn.Embedding(49408, 512)
        self.positional_embedding = nn.Parameter(torch.empty(77, 512))
        self.ln_final = LayerNorm(512)
        self.text_projection = nn.Parameter(torch.empty(512, 512))
        self.logit_scale = nn.Parameter(torch.empty(()))

    def encode_text(self, embeddings, eot):
        dtype = self.text_projection.dtype
        length = embeddings.size(1)
        x = embeddings.to(dtype) + self.positional_embedding[:length].to(dtype)
        mask = x.new_full((length, length), float("-inf")).triu_(1)
        x = self.transformer(x, mask)
        projected = self.ln_final(x) @ self.text_projection
        return projected[torch.arange(x.size(0), device=x.device), eot]

    @classmethod
    def from_state(cls, state, device):
        # Keep the original mixed precision on CUDA and use float32 on CPU.
        with torch.device("meta"):
            model = cls()
        model.load_state_dict(state, strict=True, assign=True)
        if torch.device(device).type == "cpu":
            model.float()
        return model.to(device).requires_grad_(False).eval()


def load_clip(path, device):
    """Read a verified OpenAI TorchScript archive. An explicit path works offline."""
    if path is None:
        path = Path(torch.hub.get_dir()) / "checkpoints" / "ViT-B-32.pt"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(CLIP_URL, str(path), hash_prefix=CLIP_SHA256)

    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != CLIP_SHA256:
        raise ValueError(f"{path} does not match the official CLIP ViT-B/32 archive")
    state = torch.jit.load(str(path), map_location="cpu").state_dict()
    for name in ("input_resolution", "context_length", "vocab_size"):
        state.pop(name, None)
    return CLIP.from_state(state, device)
