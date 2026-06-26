"""Server-side calibration utilities for HCR-OFL.

These actions are candidates. HCR-OFL's validation-selection layer decides whether a
recovered model should actually be adopted.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class RecoveryResult:
    model: nn.Module
    action: str
    accepted: bool = False
    notes: str = ""


class TemperatureScaledModel(nn.Module):
    def __init__(self, base_model: nn.Module, temperature: float = 1.0):
        super().__init__()
        self.base_model = base_model
        self.log_temperature = nn.Parameter(torch.log(torch.tensor(float(temperature))))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temperature).clamp(min=1e-3, max=100.0)

    def forward(self, x):
        return self.base_model(x) / self.temperature


def _fit_temperature_loader(model: nn.Module, cal_loader, device=None, lr: float = 0.01, max_iter: int = 100) -> TemperatureScaledModel:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    scaled = TemperatureScaledModel(copy.deepcopy(model).to(device), temperature=1.0).to(device)
    for p in scaled.base_model.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.LBFGS([scaled.log_temperature], lr=lr, max_iter=max_iter)
    criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for x, y in cal_loader:
            x = x.to(device)
            y = torch.as_tensor(y, dtype=torch.long, device=device).reshape(-1)
            losses.append(criterion(scaled(x), y))
        loss = torch.stack(losses).mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    return scaled


def train_head_recovery(model: nn.Module, train_loader, device=None, epochs: int = 20, lr: float = 1e-3, weight_decay: float = 1e-4, num_classes: Optional[int] = None) -> nn.Module:
    """Freeze representation and train only the classifier head."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    recovered = copy.deepcopy(model).to(device)
    if not hasattr(recovered, "forward_features") or not hasattr(recovered, "forward_head"):
        raise AttributeError("model must implement forward_features and forward_head for HCR head calibration")
    _freeze_encoder(recovered)
    head_params = list(_head_parameters(recovered))
    if not head_params:
        raise ValueError("No classifier/head parameters found")
    optimizer = torch.optim.AdamW(head_params, lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    recovered.train()
    for _ in range(int(epochs)):
        for x, y in train_loader:
            x = x.to(device)
            y = torch.as_tensor(y, dtype=torch.long, device=device).reshape(-1)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                features = recovered.forward_features(x, apply_dropout=False)
            logits = recovered.forward_head(features)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
    return recovered


def _freeze_encoder(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        if _is_head_name(name):
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)


def _head_parameters(model: nn.Module):
    for name, param in model.named_parameters():
        if _is_head_name(name):
            yield param


def _is_head_name(name: str) -> bool:
    low = name.lower()
    return low.startswith("backbone.fc") or ".fc." in low or "classifier" in low or "head" in low


def fit_temperature(model: nn.Module, cal_dataset_or_loader, device=None, batch_size: int = 256, lr: float = 0.01, max_iter: int = 100) -> TemperatureScaledModel:
    """Fit a scalar temperature on a dataset or a DataLoader."""
    if isinstance(cal_dataset_or_loader, DataLoader):
        loader = cal_dataset_or_loader
    else:
        loader = DataLoader(cal_dataset_or_loader, batch_size=int(batch_size), shuffle=False, num_workers=0)
    return _fit_temperature_loader(model, loader, device=device, lr=lr, max_iter=max_iter)


def train_linear_head_recovery(model: nn.Module, train_dataset_or_loader, device=None, num_classes: Optional[int] = None, batch_size: int = 128, epochs: int = 20, lr: float = 1e-3, weight_decay: float = 1e-4) -> nn.Module:
    """Compatibility wrapper around train_head_recovery."""
    if isinstance(train_dataset_or_loader, DataLoader):
        loader = train_dataset_or_loader
    else:
        loader = DataLoader(train_dataset_or_loader, batch_size=int(batch_size), shuffle=True, num_workers=0)
    return train_head_recovery(model, loader, device=device, epochs=epochs, lr=lr, weight_decay=weight_decay, num_classes=num_classes)
