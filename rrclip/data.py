"""Fixed-length windows of real and interpolated video frames."""

import os
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
    ),
])


def read_window(paths):
    """Load ordered RGB frames with the same preprocessing for every entry point."""
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(_transform(image.convert("RGB")))
    return torch.stack(frames)


def _parse_window(fields, frames, base):
    if len(fields) != frames + 1:
        raise ValueError(f"expected {frames} path:label pairs and one window label")

    paths, labels = [], []
    for pair in fields[:-1]:
        path, _, label = pair.rpartition(":")
        if not path or label not in ("0", "1"):
            raise ValueError(f"expected path:0 or path:1, got {pair!r}")
        paths.append(os.path.normpath(os.path.join(base, path)))
        labels.append(int(label))

    if fields[-1] != str(max(labels)):
        raise ValueError("window label must be 1 if any frame is interpolated, 0 otherwise")
    parents = {os.path.dirname(path) for path in paths}
    if len(parents) != 1:
        raise ValueError("all frames in a window must share a video directory")
    return paths, labels, os.path.basename(parents.pop())


class WindowDataset(Dataset):
    """Each index is one domain. Relative paths use root or the index directory.

    Each sample contains a [T, 3, 224, 224] tensor, its binary window label,
    a [T] tensor of frame labels, and the zero-based index of the domain.
    """

    def __init__(self, indices, frames=6, root=None):
        if frames < 1:
            raise ValueError("frames must be positive")
        if isinstance(indices, (str, os.PathLike)):
            indices = [indices]
        self.indices = [Path(index).absolute() for index in indices]
        if not self.indices:
            raise ValueError("provide at least one index file")
        self.labels = []
        self.domains = []
        self.groups = []
        self._windows = []


        for domain, index in enumerate(self.indices):
            base = os.path.abspath(root) if root is not None else str(index.parent)
            start = len(self._windows)
            with index.open(encoding="utf-8") as stream:
                for number, line in enumerate(stream, 1):
                    fields = line.split()
                    if not fields:
                        continue
                    try:
                        paths, labels, group = _parse_window(fields, frames, base)
                    except ValueError as exc:
                        raise ValueError(f"{index}:{number}: {exc}") from exc
                    self._windows.append((paths, labels, number))
                    self.domains.append(domain)
                    self.groups.append(group)
                    self.labels.append(int(fields[-1]))
            if len(self._windows) == start:
                raise ValueError(f"{index}: empty index")

    def __len__(self):
        return len(self._windows)

    def __getitem__(self, item):
        paths, labels, number = self._windows[item]
        domain = self.domains[item]
        try:
            video = read_window(paths)
        except OSError as exc:
            raise OSError(f"{self.indices[domain]}:{number}: cannot read frame: {exc}") from exc
        return video, self.labels[item], torch.tensor(labels), domain


def split_by_video(dataset, ratio, seed):
    """Hold out whole videos, grouping matching directory names across domains."""
    if not 0 <= ratio < 1:
        raise ValueError("validation ratio must be in [0, 1)")
    if ratio == 0:
        return dataset, None
    groups = sorted(set(dataset.groups))
    if len(groups) < 2:
        raise ValueError("validation requires two videos or more, or set --val-ratio 0")
    count = min(len(groups) - 1, max(1, round(len(groups) * ratio)))
    order = torch.randperm(len(groups), generator=torch.Generator().manual_seed(seed))
    held_out = {groups[i] for i in order[:count].tolist()}
    train, val = [], []
    for i, group in enumerate(dataset.groups):
        (val if group in held_out else train).append(i)
    return torch.utils.data.Subset(dataset, train), torch.utils.data.Subset(dataset, val)
