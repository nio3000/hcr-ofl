"""ResNet backbones for the clean HCR-OFL environment.

This module keeps the old MedMNIST ResNet18 state-dict layout
(`backbone.*`) while exposing explicit representation/head methods
needed by HCR-OFL boundary reconstruction diagnostics.
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet34


class ResNetForMedMNIST(nn.Module):
    """ResNet adapted for MedMNIST/CIFAR-style inputs.

    Key HCR-OFL requirement:
    - `forward_features(x)` returns the frozen representation.
    - `forward_head(z)` maps representation to logits.
    - `classifier` exposes the trainable head used by probe/recovery.
    """

    def __init__(self, num_classes: int = 9, in_channels: int = 3, dropout: float = 0.4, backbone_name: str = "resnet18"):
        super().__init__()
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.dropout_p = float(dropout)
        self.backbone_name = str(backbone_name)

        if self.backbone_name == "resnet18":
            self.backbone = resnet18(weights=None)
        elif self.backbone_name == "resnet34":
            self.backbone = resnet34(weights=None)
        else:
            raise ValueError(f"unsupported backbone_name={self.backbone_name}")
        self.backbone.conv1 = nn.Conv2d(
            self.in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.backbone.maxpool = nn.Identity()
        feature_dim = self.backbone.fc.in_features
        self.dropout = nn.Dropout(self.dropout_p)
        self.backbone.fc = nn.Linear(feature_dim, self.num_classes)

    @property
    def feature_dim(self) -> int:
        return int(self.backbone.fc.in_features)

    @property
    def classifier(self) -> nn.Linear:
        return self.backbone.fc

    def set_classifier(self, head: nn.Module) -> None:
        self.backbone.fc = head

    def forward_features(self, x: torch.Tensor, apply_dropout: bool = False) -> torch.Tensor:
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        if apply_dropout:
            x = self.dropout(x)
        return x

    def forward_head(self, features: torch.Tensor) -> torch.Tensor:
        return self.backbone.fc(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x, apply_dropout=self.training)
        return self.forward_head(features)

    def freeze_encoder(self) -> None:
        for name, param in self.named_parameters():
            if not _is_classifier_parameter(name):
                param.requires_grad_(False)

    def unfreeze_all(self) -> None:
        for param in self.parameters():
            param.requires_grad_(True)

    def classifier_parameters(self) -> Iterable[nn.Parameter]:
        return self.backbone.fc.parameters()

    def encoder_parameters(self) -> Iterable[nn.Parameter]:
        for name, param in self.named_parameters():
            if not _is_classifier_parameter(name):
                yield param


class ResNet18ForMedMNIST(ResNetForMedMNIST):
    def __init__(self, num_classes: int = 9, in_channels: int = 3, dropout: float = 0.4):
        super().__init__(num_classes=num_classes, in_channels=in_channels, dropout=dropout, backbone_name="resnet18")


class ResNet34ForMedMNIST(ResNetForMedMNIST):
    def __init__(self, num_classes: int = 9, in_channels: int = 3, dropout: float = 0.4):
        super().__init__(num_classes=num_classes, in_channels=in_channels, dropout=dropout, backbone_name="resnet34")


def _is_classifier_parameter(name: str) -> bool:
    low = name.lower()
    return low.startswith("backbone.fc") or ".fc." in low or "classifier" in low or "head" in low


def build_resnet18(num_classes: int, in_channels: int = 3, dropout: float = 0.4) -> ResNet18ForMedMNIST:
    return ResNet18ForMedMNIST(num_classes=num_classes, in_channels=in_channels, dropout=dropout)


def build_resnet34(num_classes: int, in_channels: int = 3, dropout: float = 0.4) -> ResNet34ForMedMNIST:
    return ResNet34ForMedMNIST(num_classes=num_classes, in_channels=in_channels, dropout=dropout)
