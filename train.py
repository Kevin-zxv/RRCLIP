"""Train RRCLIP on fixed-length windows from one or more frame indices."""

import argparse
import warnings
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from rrclip.backbone import load_clip
from rrclip.checkpoint import save_checkpoint
from rrclip.data import WindowDataset, split_by_video
from rrclip.losses import DomainAdversary, frame_contrastive_loss, video_text_loss
from rrclip.metrics import evaluate, format_metrics
from rrclip.model import ModelConfig, RRCLIP


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--train-index", nargs="+", required=True, type=Path, help="One index per domain")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--val-index", nargs="+", type=Path, help="Explicit validation indices")
    split.add_argument("--val-ratio", type=float, default=0.2, help="Fraction of videos to hold out, 0 disables validation")
    parser.add_argument("--root", type=Path, help="Base for relative frame paths")
    parser.add_argument("--clip", type=Path, help="Official ViT-B-32.pt archive (default uses Torch Hub cache)")
    parser.add_argument("--output", type=Path, default=Path("runs/rrclip"), help="Checkpoint directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--context-tokens", type=int, default=8, help="Set to 0 to use just the class names")
    parser.add_argument("--temporal-lr-factor", type=float, default=0, help="LR multiplier for seqTransf, 0 freezes it")
    parser.add_argument("--contrastive-weight", type=float, default=0.2, help="Video-text loss weight")
    parser.add_argument("--frame-weight", type=float, default=0.5, help="Supervised frame loss weight")
    parser.add_argument("--temperature", type=float, default=0.1, help="Frame contrastive temperature")
    parser.add_argument("--push-weight", type=float, default=1, help="Negative-pair penalty inside the frame loss")
    parser.add_argument("--domain-adversarial", action="store_true", help="Use one domain discriminator per class")
    parser.add_argument("--domain-weights", nargs=2, type=float, default=[1., 1.], metavar=("REAL", "FAKE"))
    parser.add_argument("--grl", nargs=2, type=float, default=[1., 1.], metavar=("REAL", "FAKE"),
                        help="Gradient reversal coefficients")
    args = parser.parse_args()
    if len({path.resolve() for path in args.train_index}) != len(args.train_index):
        parser.error("each training index should be listed once")
    if args.domain_adversarial and len(args.train_index) < 2:
        parser.error("--domain-adversarial requires at least two distinct training indices")
    if args.batch_size <= 0 or args.epochs <= 0 or args.lr <= 0 or args.temperature <= 0:
        parser.error("batch size, epochs, learning rate and temperature must be positive")
    if min(args.workers, args.temporal_lr_factor, args.weight_decay, args.contrastive_weight,
           args.frame_weight, args.push_weight, *args.domain_weights, *args.grl) < 0:
        parser.error("worker count, weights and multipliers must be non-negative")
    return args


def make_loaders(args):
    dataset = WindowDataset(args.train_index, args.frames, args.root)
    if args.val_index:
        train = dataset
        val = WindowDataset(args.val_index, args.frames, args.root)
        common = set(train.groups).intersection(val.groups)
        if common:
            warnings.warn(f"{len(common)} video directory names occur in both splits. Check for overlap.")
    else:
        train, val = split_by_video(dataset, args.val_ratio, args.seed)
    indices = range(len(dataset)) if train is dataset else train.indices
    counts = [0, 0]
    sources = [set(), set()]
    for i in indices:
        label = dataset.labels[i]
        counts[label] += 1
        sources[label].add(dataset.domains[i])
    print(f"Training windows: {counts[0]} real, {counts[1]} interpolated. Validation: {len(val) if val else 0}.")
    if min(len(train), args.batch_size) == 1:
        warnings.warn("Video-text contrast needs at least two windows per batch to produce a gradient.")
    if min(counts) == 0:
        warnings.warn("The training split contains only one class. Check the indices and split.")
    if args.domain_adversarial and any(len(s) < 2 for s in sources):
        warnings.warn("At least one class has fewer than two domains. Its discriminator has no within-class diversity.")
    options = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=args.device.startswith("cuda"))
    return DataLoader(train, shuffle=True, **options), DataLoader(val, **options) if val else None


def build_optimizer(model, adversary, args):
    # The CLIP towers stay frozen. Gradients still pass through the text encoder
    # to the learned tokens, and through seqTransf to the frame encoder.
    model.temporal.requires_grad_(args.temporal_lr_factor > 0)
    params = list(model.encoder.parameters()) + list(model.classifier.parameters())
    model.prompts.requires_grad_(args.context_tokens > 0 and args.contrastive_weight > 0)
    if model.prompts.context.requires_grad:
        params.extend(model.prompts.parameters())
    if adversary is not None:
        params.extend(adversary.parameters())
    groups = [{"params": params}]
    if args.temporal_lr_factor:
        groups.append({"params": model.temporal.parameters(), "lr": args.lr * args.temporal_lr_factor})
    return torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)


def train_epoch(model, loader, optimizer, adversary, args):
    model.train()
    model.clip.eval()
    totals = torch.zeros(5, device=args.device)
    for batch in tqdm(loader, desc="Train", leave=False):
        video, labels, frame_labels, domains = [x.to(args.device, non_blocking=True) for x in batch]
        optimizer.zero_grad(set_to_none=True)
        output = model(video)
        ce = F.cross_entropy(output.auxiliary_logits, labels)
        alignment = video_text_loss(output.logits, labels)
        frames = ce.new_zeros(())
        if args.frame_weight:
            frames = frame_contrastive_loss(
                output.tokens, frame_labels, temperature=args.temperature, push_weight=args.push_weight
            )
        domain = ce.new_zeros(())
        if adversary is not None:
            domain = adversary(output.tokens, labels, domains)
        loss = ce + args.contrastive_weight * alignment + args.frame_weight * frames + domain
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        totals += torch.stack((loss, ce, alignment, frames, domain)).detach() * len(labels)
    return (totals / len(loader.dataset)).tolist()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    config = ModelConfig(frames=args.frames, context_tokens=args.context_tokens)
    train, val = make_loaders(args)
    model = RRCLIP(load_clip(args.clip, args.device), config).to(args.device)
    adversary = None
    if args.domain_adversarial:
        adversary = DomainAdversary(512, len(args.train_index), args.domain_weights, args.grl).to(args.device)
    optimizer = build_optimizer(model, adversary, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    settings = {k: v for k, v in vars(args).items()
                if k not in {"train_index", "val_index", "clip", "root", "output", "device"}}
    settings["num_domains"] = len(args.train_index)
    if args.val_index:
        settings["val_ratio"] = None
    best = -1.
    for epoch in range(1, args.epochs + 1):
        loss, ce, alignment, frames, domain = train_epoch(model, train, optimizer, adversary, args)
        print(f"Epoch {epoch}/{args.epochs} | Loss {loss:.4f} | CE {ce:.4f} | "
              f"Video-text {alignment:.4f} | Frame {frames:.4f} | Domain {domain:.4f}")
        scheduler.step()
        metrics = {}
        if val is not None:
            metrics = evaluate(model, val, args.device)
            print(format_metrics(metrics))
            if metrics["accuracy"] > best:
                best = metrics["accuracy"]
                save_checkpoint(args.output / "best.pt", model, epoch, metrics, settings)
        save_checkpoint(args.output / "last.pt", model, epoch, metrics, settings)
    print(f"Saved checkpoints in {args.output}")


if __name__ == "__main__":
    main()
