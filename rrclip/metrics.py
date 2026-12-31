"""Window-level metrics for binary interpolation detection."""

import csv
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm


def binary_auc(labels, scores):
    """ROC AUC from average ranks, giving half credit to tied pairs."""
    if labels.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("labels and scores must be vectors of the same length")
    if not ((labels == 0) | (labels == 1)).all():
        raise ValueError("expected binary labels")
    if not torch.isfinite(scores).all():
        raise ValueError("non-finite prediction scores")
    positive = labels == 1
    n_pos = int(positive.sum())
    n_neg = len(labels) - n_pos
    if not n_pos or not n_neg:
        return float("nan")

    sorted_scores, order = scores.sort()
    _, counts = sorted_scores.unique_consecutive(return_counts=True)
    # Each cumulative count is the last one-based rank of a group of ties.
    ranks = counts.cumsum(0) - (counts.double() - 1) / 2
    rank_sum = ranks.repeat_interleave(counts)[positive[order]].sum().item()
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


@torch.inference_mode()
def evaluate(model, loader, device, predictions=None):
    """Evaluate all windows in loader order, optionally exporting a CSV."""
    model.eval()
    logits, labels = [], []
    for video, label, _, _ in tqdm(loader, desc="Eval", leave=False, disable=None):
        logits.append(model(video.to(device)).logits.float().cpu())
        # Release shared DataLoader storage after each batch.
        labels.append(label.to("cpu", copy=True))
    if not labels:
        raise ValueError("evaluation requires at least one window")

    logits = torch.cat(logits)
    labels = torch.cat(labels)
    predicted = logits.argmax(dim=1)
    scores = logits.softmax(dim=1)[:, 1]
    metrics = {
        "windows": len(labels),
        "accuracy": (predicted == labels).sum().item() / len(labels),
        "auc": binary_auc(labels, scores),
        "ce": F.cross_entropy(logits, labels).item(),
    }

    if predictions is not None:
        path = Path(predictions)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("window", "label", "prediction", "score"))
            rows = zip(range(len(labels)), labels.tolist(), predicted.tolist(), scores.tolist())
            writer.writerows(rows)
    return metrics


def format_metrics(metrics):
    auc = "N/A" if math.isnan(metrics["auc"]) else f"{metrics['auc']:.4f}"
    return (
        f"Windows {metrics['windows']} | Accuracy {metrics['accuracy']:.2%} | "
        f"AUC {auc} | CE {metrics['ce']:.4f}"
    )
