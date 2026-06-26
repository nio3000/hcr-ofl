"""Shrinkage classifier boundary reconstruction for HCR-OFL."""

from __future__ import annotations

import copy
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler


def _is_head_name(name: str) -> bool:
    low = name.lower()
    return low.startswith("backbone.fc") or ".fc." in low or "classifier" in low or "head" in low


def _head_parameters(model: nn.Module):
    for name, param in model.named_parameters():
        if _is_head_name(name):
            yield name, param


def _freeze_backbone(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        param.requires_grad_(_is_head_name(name))


def _l2_to_initial(head_params, initial_params, device) -> torch.Tensor:
    penalty = torch.zeros((), device=device)
    for name, param in head_params:
        init = initial_params[name].to(device=device, dtype=param.dtype)
        penalty = penalty + torch.mean((param - init) ** 2)
    return penalty


def _dataset_labels(dataset) -> np.ndarray | None:
    """Best-effort label extraction for class-balanced head reconstruction."""
    if isinstance(dataset, Subset):
        base_labels = _dataset_labels(dataset.dataset)
        if base_labels is None:
            return None
        return np.asarray(base_labels)[np.asarray(dataset.indices, dtype=int)]
    for attr in ("labels", "targets", "y"):
        if hasattr(dataset, attr):
            labels = getattr(dataset, attr)
            try:
                return np.asarray(labels).reshape(-1).astype(int)
            except Exception:
                return None
    return None


def _make_loader(dataset_or_loader, batch_size: int, class_balanced_sampling: bool) -> DataLoader:
    if isinstance(dataset_or_loader, DataLoader):
        return dataset_or_loader
    if not class_balanced_sampling:
        return DataLoader(dataset_or_loader, batch_size=int(batch_size), shuffle=True, num_workers=0)

    labels = _dataset_labels(dataset_or_loader)
    if labels is None or labels.size == 0:
        return DataLoader(dataset_or_loader, batch_size=int(batch_size), shuffle=True, num_workers=0)
    classes, counts = np.unique(labels, return_counts=True)
    count_map = {int(c): max(int(n), 1) for c, n in zip(classes, counts)}
    weights = np.asarray([1.0 / count_map[int(y)] for y in labels], dtype=np.float64)
    if not np.isfinite(weights).all() or float(weights.sum()) <= 0:
        return DataLoader(dataset_or_loader, batch_size=int(batch_size), shuffle=True, num_workers=0)
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=int(len(weights)),
        replacement=True,
    )
    return DataLoader(dataset_or_loader, batch_size=int(batch_size), sampler=sampler, num_workers=0)


def train_shrinkage_head(
    model: nn.Module,
    train_dataset_or_loader,
    *,
    device=None,
    batch_size: int = 128,
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    shrinkage_alpha: float = 1e-3,
    label_smoothing: float = 0.0,
    class_balanced_sampling: bool = False,
) -> nn.Module:
    """Freeze the backbone and train only the classifier head with L2-to-h0."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    recovered = copy.deepcopy(model).to(device)
    if not hasattr(recovered, "forward_features") or not hasattr(recovered, "forward_head"):
        raise AttributeError("model must implement forward_features and forward_head")

    loader = _make_loader(train_dataset_or_loader, int(batch_size), bool(class_balanced_sampling))
    _freeze_backbone(recovered)
    named_head_params = list(_head_parameters(recovered))
    if not named_head_params:
        raise ValueError("No classifier/head parameters found")
    initial = {name: p.detach().clone() for name, p in named_head_params}
    optimizer = torch.optim.AdamW([p for _, p in named_head_params], lr=float(lr), weight_decay=float(weight_decay))
    criterion = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))

    recovered.train()
    for _ in range(int(epochs)):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = torch.as_tensor(y, dtype=torch.long, device=device).reshape(-1)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                features = recovered.forward_features(x, apply_dropout=False)
            logits = recovered.forward_head(features)
            loss = criterion(logits, y) + float(shrinkage_alpha) * _l2_to_initial(named_head_params, initial, device)
            loss.backward()
            optimizer.step()
    recovered.eval()
    return recovered


def head_state_keys(model: nn.Module) -> Iterable[str]:
    return [name for name, _ in _head_parameters(model)]
