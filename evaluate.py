"""Evaluate RRCLIP on labeled windows, optionally saving scores to CSV."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from rrclip.checkpoint import load_detector
from rrclip.data import WindowDataset
from rrclip.metrics import evaluate, format_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-index", nargs="+", type=Path, required=True, help="One or more window indices")
    parser.add_argument("--root", type=Path, help="Base for relative frame paths")
    parser.add_argument("--clip", type=Path, help="Official ViT-B-32.pt for compact checkpoints")
    parser.add_argument("--predictions", type=Path, help="Optional output CSV")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.predictions:
        inputs = [args.checkpoint, args.clip, *args.test_index]
        if any(path and args.predictions.resolve() == path.resolve() for path in inputs):
            parser.error("the predictions file must differ from the input files")
    model = load_detector(args.checkpoint, args.device, args.clip)
    dataset = WindowDataset(args.test_index, model.config.frames, args.root)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)
    print(format_metrics(evaluate(model, loader, args.device, args.predictions)))


if __name__ == "__main__":
    main()
