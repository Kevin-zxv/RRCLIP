"""Predict one unlabeled window of images in chronological order."""

import argparse
from pathlib import Path

import torch

from rrclip.checkpoint import load_detector
from rrclip.data import read_window


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clip", type=Path, help="Official ViT-B-32.pt for compact checkpoints")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("images", type=Path, nargs="+", help="Ordered frame paths")
    args = parser.parse_args()
    model = load_detector(args.checkpoint, args.device, args.clip)
    if len(args.images) != model.config.frames:
        parser.error(f"this checkpoint requires exactly {model.config.frames} images")
    video = read_window(args.images).unsqueeze(0).to(args.device)
    scores = model(video).logits[0].softmax(dim=0)
    label = ("real", "interpolated")[scores.argmax().item()]
    print(f"Prediction {label} | Interpolation score {scores[1].item():.6f}")


if __name__ == "__main__":
    main()
