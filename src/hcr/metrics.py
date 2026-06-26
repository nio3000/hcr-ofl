"""Metrics used by HCR-OFL.

Includes hard-decision metrics, ranking metric, NLL, ECE, hard_score, and
All public metric functions return serializable Python floats where possible.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def safe_float(x) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def hard_score(acc: float, macro_f1: float, balanced_acc: float) -> float:
    values = np.asarray([acc, macro_f1, balanced_acc], dtype=np.float64)
    return float(np.nanmean(values))


def compute_metrics_from_logits(
    logits,
    labels,
    num_classes: Optional[int] = None,
    ece_bins: int = 15,
) -> Dict[str, float]:
    """Compute HCR-OFL classification metrics from logits and labels.

    Args:
        logits: Array-like or tensor with shape [N, C].
        labels: Array-like or tensor with shape [N] or [N, 1].
        num_classes: Optional class count. Defaults to logits.shape[1].
        ece_bins: Number of bins for ECE.
    """
    logits_t = torch.as_tensor(logits).detach().cpu().float()
    labels_np = torch.as_tensor(labels).detach().cpu().reshape(-1).long().numpy()
    if logits_t.ndim != 2:
        raise ValueError(f"logits must be [N,C], got shape {tuple(logits_t.shape)}")
    if logits_t.shape[0] != labels_np.shape[0]:
        raise ValueError(f"logits/labels length mismatch: {logits_t.shape[0]} vs {labels_np.shape[0]}")

    probs_t = torch.softmax(logits_t, dim=1)
    probs = probs_t.numpy()
    preds = probs.argmax(axis=1)
    if num_classes is None:
        num_classes = int(probs.shape[1])

    acc = accuracy_score(labels_np, preds)
    macro_precision = precision_score(labels_np, preds, average="macro", zero_division=0)
    weighted_precision = precision_score(labels_np, preds, average="weighted", zero_division=0)
    macro_recall = recall_score(labels_np, preds, average="macro", zero_division=0)
    weighted_recall = recall_score(labels_np, preds, average="weighted", zero_division=0)
    macro_f1 = f1_score(labels_np, preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(labels_np, preds, average="weighted", zero_division=0)
    balanced_acc = balanced_accuracy_score(labels_np, preds)
    auc = _safe_auc(labels_np, probs, num_classes=int(num_classes))
    nll = torch.nn.functional.cross_entropy(
        logits_t,
        torch.as_tensor(labels_np, dtype=torch.long),
        reduction="mean",
    ).item()
    ece = expected_calibration_error(probs, labels_np, n_bins=ece_bins)
    hard = hard_score(acc, macro_f1, balanced_acc)

    return {
        "accuracy": safe_float(acc),
        "acc": safe_float(acc),
        "macro_precision": safe_float(macro_precision),
        "weighted_precision": safe_float(weighted_precision),
        "macro_recall": safe_float(macro_recall),
        "weighted_recall": safe_float(weighted_recall),
        "macro_f1": safe_float(macro_f1),
        "weighted_f1": safe_float(weighted_f1),
        "balanced_acc": safe_float(balanced_acc),
        "auc": safe_float(auc),
        "nll": safe_float(nll),
        "ece": safe_float(ece),
        "hard_score": safe_float(hard),
    }


def classification_metrics_from_logits(
    logits,
    labels,
    num_classes: Optional[int] = None,
    ece_bins: int = 15,
) -> Dict[str, float]:
    return compute_metrics_from_logits(logits, labels, num_classes=num_classes, ece_bins=ece_bins)


def compute_classification_metrics(
    labels,
    logits,
    num_classes: Optional[int] = None,
    ece_bins: int = 15,
) -> Dict[str, float]:
    """Compatibility wrapper with the alternate argument order: labels, logits."""
    return compute_metrics_from_logits(logits, labels, num_classes=num_classes, ece_bins=ece_bins)


def expected_calibration_error(probs, labels, n_bins: int = 15) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels).reshape(-1).astype(int)
    if probs.size == 0:
        return float("nan")
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        if hi == 1.0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if not np.any(mask):
            continue
        ece += float(mask.mean()) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return float(ece)


def _safe_auc(labels, probs, num_classes: int) -> float:
    labels = np.asarray(labels).reshape(-1)
    probs = np.asarray(probs)
    try:
        present = np.unique(labels)
        if len(present) < 2:
            return float("nan")
        if int(num_classes) == 2:
            return float(roc_auc_score(labels, probs[:, 1]))
        return float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
    except Exception:
        return float("nan")


@torch.no_grad()
def collect_logits(model, dataset_or_loader, device=None, batch_size: int = 256):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    loader = dataset_or_loader if isinstance(dataset_or_loader, DataLoader) else DataLoader(
        dataset_or_loader,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    model = model.to(device)
    model.eval()
    logits_all, labels_all = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = torch.as_tensor(y, dtype=torch.long, device=device).reshape(-1)
        logits = model(x)
        logits_all.append(logits.detach().cpu())
        labels_all.append(y.detach().cpu())
    if not logits_all:
        raise ValueError("Empty dataset/loader")
    return torch.cat(logits_all, dim=0), torch.cat(labels_all, dim=0)


@torch.no_grad()
def evaluate_model(
    model,
    dataset_or_loader,
    device=None,
    batch_size: int = 256,
    num_classes: Optional[int] = None,
    ece_bins: int = 15,
) -> Dict[str, float]:
    logits, labels = collect_logits(model, dataset_or_loader, device=device, batch_size=batch_size)
    return compute_metrics_from_logits(logits, labels, num_classes=num_classes, ece_bins=ece_bins)


def evaluate(model, dataset, device=None, batch_size: int = 256, num_classes: Optional[int] = None):
    return evaluate_model(model, dataset, device=device, batch_size=batch_size, num_classes=num_classes)
