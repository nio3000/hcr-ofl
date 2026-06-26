"""Federated client for clean HCR-OFL experiments.

The client returns one-shot client states and simple metadata consumed by
HCR-OFL reconstruction and generic baseline fusion candidates.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class FLClient:
    def __init__(
        self,
        cid: int,
        model_fn,
        train_dataset,
        indices,
        device,
        batch_size: int = 128,
        augmentation_config: Optional[dict] = None,
        num_workers: int = 0,
    ):
        self.cid = int(cid)
        self.device = torch.device(device)
        self.model_fn = model_fn
        self.batch_size = int(batch_size)
        self.indices = np.asarray(indices, dtype=int)

        if not hasattr(train_dataset, "imgs") or not hasattr(train_dataset, "labels"):
            raise AttributeError("train_dataset must expose `.imgs` and `.labels` arrays")

        self.raw_images = np.asarray(train_dataset.imgs)[self.indices]
        self.raw_labels = np.asarray(train_dataset.labels).reshape(-1)[self.indices].astype(np.int64)
        self.transform = self._build_transform(train_dataset, augmentation_config)
        self.client_dataset = ClientArrayDataset(self.raw_images, self.raw_labels, self.transform)
        self.train_loader = DataLoader(
            self.client_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(self.device.type == "cuda"),
        )
        self.model = model_fn().to(self.device)
        self.client_stats = self._build_client_stats()

    def _build_transform(self, train_dataset, augmentation_config: Optional[dict]):
        ops = []
        if augmentation_config and augmentation_config.get("enabled", False):
            if augmentation_config.get("random_horizontal_flip", 0) > 0:
                ops.append(transforms.RandomHorizontalFlip(p=float(augmentation_config["random_horizontal_flip"])))
            if augmentation_config.get("random_rotation", 0) > 0:
                ops.append(transforms.RandomRotation(degrees=float(augmentation_config["random_rotation"])))
            if augmentation_config.get("color_jitter", 0) > 0:
                ops.append(transforms.ColorJitter(brightness=float(augmentation_config["color_jitter"])))
            if augmentation_config.get("random_affine", 0) > 0:
                translate = float(augmentation_config["random_affine"])
                ops.append(transforms.RandomAffine(degrees=0, translate=(translate, translate)))
        ops.append(transforms.ToTensor())
        mean, std = _extract_normalize(train_dataset)
        ops.append(transforms.Normalize(mean=mean, std=std))
        return transforms.Compose(ops)

    def _build_client_stats(self) -> dict:
        labels = self.raw_labels.reshape(-1)
        unique, counts = np.unique(labels, return_counts=True)
        probs = counts / max(int(counts.sum()), 1)
        entropy = float(-(probs * np.log(probs + 1e-12)).sum()) if len(probs) else 0.0
        return {
            "cid": self.cid,
            "num_samples": int(len(labels)),
            "class_coverage": int(len(unique)),
            "label_entropy": entropy,
        }

    def local_train(
        self,
        initial_state,
        epochs: int = 5,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        prox_mu: float = 0.003,
        proximal_enabled: bool = True,
        optimizer_type: str = "adamw",
        momentum: float = 0.9,
        label_smoothing: float = 0.0,
        max_grad_norm: float = 5.0,
    ):
        self.model.load_state_dict(_to_device_state(initial_state, self.device), strict=True)
        self.model.train()
        initial_params = {
            name: param.detach().clone()
            for name, param in self.model.named_parameters()
            if param.dtype.is_floating_point
        }

        if optimizer_type.lower() == "sgd":
            optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        else:
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(epochs), 1))
        criterion = torch.nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))

        for _ in range(int(epochs)):
            for x, y in self.train_loader:
                x = x.to(self.device, non_blocking=True)
                y = torch.as_tensor(y, dtype=torch.long, device=self.device).reshape(-1)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(x)
                ce_loss = criterion(logits, y)
                if proximal_enabled and prox_mu > 0:
                    prox_loss = torch.zeros((), dtype=ce_loss.dtype, device=self.device)
                    for name, param in self.model.named_parameters():
                        if param.dtype.is_floating_point and name in initial_params:
                            prox_loss = prox_loss + torch.sum((param - initial_params[name]) ** 2)
                    loss = ce_loss + 0.5 * float(prox_mu) * prox_loss
                else:
                    loss = ce_loss
                loss.backward()
                if max_grad_norm and max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=float(max_grad_norm))
                optimizer.step()
            scheduler.step()

        cpu_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        return cpu_state, dict(self.client_stats)


class ClientArrayDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = np.asarray(images)
        self.labels = np.asarray(labels).reshape(-1).astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int):
        img = self.images[idx]
        if img.ndim == 2:
            img = Image.fromarray(img.astype(np.uint8), mode="L")
        elif img.ndim == 3 and img.shape[-1] == 1:
            img = Image.fromarray(img[..., 0].astype(np.uint8), mode="L")
        elif img.ndim == 3 and img.shape[-1] == 3:
            img = Image.fromarray(img.astype(np.uint8), mode="RGB")
        else:
            raise ValueError(f"Unexpected image shape: {img.shape}")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


def _extract_normalize(dataset):
    tfm = getattr(dataset, "transform", None)
    if tfm is not None and hasattr(tfm, "transforms"):
        for op in tfm.transforms:
            if isinstance(op, transforms.Normalize):
                return tuple(op.mean), tuple(op.std)
    # Infer channel count from data.
    imgs = getattr(dataset, "imgs", None)
    if imgs is not None:
        arr = np.asarray(imgs)
        if arr.ndim == 4 and arr.shape[-1] == 3:
            return (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    return (0.5,), (0.5,)


def _to_device_state(state, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in state.items()}
