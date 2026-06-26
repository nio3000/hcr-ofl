"""Dataset utilities for the clean HCR-OFL environment.

Supports local MedMNIST `.npz` files first, with optional medmnist package
fallback. Every split exposes `.imgs`, `.labels`, and `.transform`, matching the
generic one-shot FL client contract while remaining method-neutral.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tarfile
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    num_classes: int
    in_channels: int
    mean: Tuple[float, ...]
    std: Tuple[float, ...]


DATASET_INFO: Dict[str, DatasetInfo] = {
    "pathmnist": DatasetInfo("pathmnist", num_classes=9, in_channels=3, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    "dermamnist": DatasetInfo("dermamnist", num_classes=7, in_channels=3, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    "organamnist": DatasetInfo("organamnist", num_classes=11, in_channels=1, mean=(0.5,), std=(0.5,)),
    "cifar10": DatasetInfo("cifar10", num_classes=10, in_channels=3, mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)),
}


def get_dataset_info(dataset_name: str) -> DatasetInfo:
    key = dataset_name.lower()
    if key not in DATASET_INFO:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    return DATASET_INFO[key]


def get_transform(dataset_name: str, train: bool = False, augmentation_config: Optional[dict] = None, image_size: Optional[int] = None):
    info = get_dataset_info(dataset_name)
    ops = []
    if image_size:
        size = int(image_size)
        if train and augmentation_config and isinstance(augmentation_config.get("random_resized_crop"), dict) and augmentation_config["random_resized_crop"].get("enabled", False):
            crop = augmentation_config["random_resized_crop"]
            ops.append(transforms.RandomResizedCrop(
                size,
                scale=tuple(float(x) for x in crop.get("scale", [0.8, 1.0])),
                ratio=tuple(float(x) for x in crop.get("ratio", [0.9, 1.1])),
            ))
        else:
            ops.append(transforms.Resize((size, size)))
    if train and augmentation_config and augmentation_config.get("enabled", False):
        if augmentation_config.get("random_horizontal_flip", 0) > 0:
            ops.append(transforms.RandomHorizontalFlip(p=float(augmentation_config["random_horizontal_flip"])))
        if augmentation_config.get("random_vertical_flip", 0) > 0:
            ops.append(transforms.RandomVerticalFlip(p=float(augmentation_config["random_vertical_flip"])))
        if augmentation_config.get("random_rotation", 0) > 0:
            ops.append(transforms.RandomRotation(degrees=float(augmentation_config["random_rotation"])))
        jitter = augmentation_config.get("color_jitter", 0)
        if isinstance(jitter, dict):
            ops.append(transforms.ColorJitter(
                brightness=float(jitter.get("brightness", 0.0)),
                contrast=float(jitter.get("contrast", 0.0)),
                saturation=float(jitter.get("saturation", 0.0)),
                hue=float(jitter.get("hue", 0.0)),
            ))
        elif float(jitter) > 0:
            ops.append(transforms.ColorJitter(brightness=float(jitter)))
        if augmentation_config.get("random_affine", 0) > 0:
            translate = float(augmentation_config["random_affine"])
            ops.append(transforms.RandomAffine(degrees=0, translate=(translate, translate)))
        if augmentation_config.get("random_crop_padding", 0) > 0:
            ops.append(transforms.RandomCrop(32, padding=int(augmentation_config["random_crop_padding"])))
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=info.mean, std=info.std)])
    return transforms.Compose(ops)


class NpzMedMNISTDataset(Dataset):
    """Dataset split loaded from standard MedMNIST `.npz` archives.

    Expected keys include `<split>_images` and `<split>_labels`, e.g.
    `train_images`, `train_labels`, `val_images`, `val_labels`, `test_images`,
    `test_labels`.
    """

    def __init__(self, npz_path: str | Path, split: str, dataset_name: str, transform=None, image_size: Optional[int] = None):
        self.npz_path = Path(npz_path)
        self.split = split
        self.dataset_name = dataset_name.lower()
        self.transform = transform or get_transform(dataset_name, train=(split == "train"), image_size=image_size)
        if not self.npz_path.exists():
            raise FileNotFoundError(f"NPZ dataset not found: {self.npz_path}")
        data = np.load(self.npz_path)
        image_key = f"{split}_images"
        label_key = f"{split}_labels"
        if image_key not in data or label_key not in data:
            raise KeyError(f"{self.npz_path} must contain {image_key!r} and {label_key!r}")
        self.imgs = data[image_key]
        self.labels = np.asarray(data[label_key]).reshape(-1).astype(np.int64)

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, index: int):
        img = self.imgs[index]
        y = int(self.labels[index])
        pil = _to_pil_image(img)
        if self.transform is not None:
            pil = self.transform(pil)
        return pil, y


def _to_pil_image(img: np.ndarray) -> Image.Image:
    if img.ndim == 2:
        return Image.fromarray(img.astype(np.uint8), mode="L")
    if img.ndim == 3:
        if img.shape[-1] == 1:
            return Image.fromarray(img[..., 0].astype(np.uint8), mode="L")
        if img.shape[-1] == 3:
            return Image.fromarray(img.astype(np.uint8), mode="RGB")
    raise ValueError(f"Unexpected image shape: {img.shape}")


def load_npz_splits(dataset_name: str, data_path: str | Path, augmentation_config: Optional[dict] = None, image_size: Optional[int] = None):
    train = NpzMedMNISTDataset(data_path, "train", dataset_name, transform=get_transform(dataset_name, train=True, augmentation_config=augmentation_config, image_size=image_size))
    val = NpzMedMNISTDataset(data_path, "val", dataset_name, transform=get_transform(dataset_name, train=False, image_size=image_size))
    test = NpzMedMNISTDataset(data_path, "test", dataset_name, transform=get_transform(dataset_name, train=False, image_size=image_size))
    return train, val, test


def load_medmnist_package_splits(dataset_name: str, data_root: str | Path, download: bool = True, augmentation_config: Optional[dict] = None, image_size: Optional[int] = None):
    """Optional fallback using the `medmnist` package."""
    import medmnist  # imported lazily so clean npz use does not require it immediately

    cls_name = {
        "pathmnist": "PathMNIST",
        "dermamnist": "DermaMNIST",
        "organamnist": "OrganAMNIST",
    }.get(dataset_name.lower())
    if cls_name is None:
        raise ValueError(f"medmnist package fallback does not support {dataset_name}")
    dataset_cls = getattr(medmnist, cls_name)
    train = dataset_cls(split="train", root=str(data_root), transform=get_transform(dataset_name, train=True, augmentation_config=augmentation_config, image_size=image_size), download=download)
    val = dataset_cls(split="val", root=str(data_root), transform=get_transform(dataset_name, train=False, image_size=image_size), download=download)
    test = dataset_cls(split="test", root=str(data_root), transform=get_transform(dataset_name, train=False, image_size=image_size), download=download)
    # Normalize label attribute shape for legacy FLClient.
    for ds in (train, val, test):
        if hasattr(ds, "labels"):
            ds.labels = np.asarray(ds.labels).reshape(-1).astype(np.int64)
    return train, val, test


class Cifar10SplitDataset(Dataset):
    """Deterministic CIFAR-10 train/val/test wrapper with `.imgs` and `.labels`."""

    def __init__(self, base_dataset, indices, split: str, transform=None):
        self.base_dataset = base_dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.split = split
        self.transform = transform
        self.imgs = np.asarray(base_dataset.data)[self.indices]
        targets = np.asarray(base_dataset.targets, dtype=np.int64)
        self.labels = targets[self.indices]

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, index: int):
        img = self.imgs[index]
        y = int(self.labels[index])
        pil = Image.fromarray(img.astype(np.uint8), mode="RGB")
        if self.transform is not None:
            pil = self.transform(pil)
        return pil, y


def _ensure_cifar10_extracted(archive_path: str | Path, extract_root: str | Path) -> Path:
    archive = Path(archive_path)
    root = Path(extract_root)
    extracted = root / "cifar-10-batches-py"
    if extracted.exists():
        return root
    if not archive.exists():
        raise FileNotFoundError("CIFAR10 local archive or extracted directory not found")
    if archive.suffixes[-2:] != [".tar", ".gz"]:
        raise FileNotFoundError("CIFAR10 local archive or extracted directory not found")
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as handle:
        handle.extractall(root)
    if not extracted.exists():
        raise FileNotFoundError("CIFAR10 local archive or extracted directory not found")
    return root


def load_cifar10_splits(
    data_root: str | Path = "data",
    download: bool = False,
    augmentation_config: Optional[dict] = None,
    source: str = "torchvision",
    data_format: str = "cifar10_python",
    archive_path: Optional[str | Path] = None,
    extract_root: Optional[str | Path] = None,
    image_size: Optional[int] = None,
):
    from torchvision.datasets import CIFAR10

    if download:
        raise ValueError("CIFAR10 automatic download is disabled for this project")
    source = str(source or "torchvision")
    data_format = str(data_format or "cifar10_python")
    root = Path(data_root)
    if source == "local_archive" or data_format == "cifar10_tar_gz":
        if archive_path is None:
            archive_path = Path(data_root) / "cifar-10-python.tar.gz"
        root = _ensure_cifar10_extracted(archive_path, extract_root or data_root)

    try:
        train_base = CIFAR10(root=str(root), train=True, download=False)
        test_base = CIFAR10(root=str(root), train=False, download=False)
    except RuntimeError as exc:
        raise FileNotFoundError("CIFAR10 local archive or extracted directory not found") from exc

    val_size = 5000
    train_count = int(len(train_base.data))
    split_at = max(1, train_count - val_size)
    train_indices = np.arange(0, split_at)
    val_indices = np.arange(split_at, train_count)
    test_indices = np.arange(0, len(test_base.data))
    train = Cifar10SplitDataset(train_base, train_indices, "train", transform=get_transform("cifar10", train=True, augmentation_config=augmentation_config, image_size=image_size))
    val = Cifar10SplitDataset(train_base, val_indices, "val", transform=get_transform("cifar10", train=False, image_size=image_size))
    test = Cifar10SplitDataset(test_base, test_indices, "test", transform=get_transform("cifar10", train=False, image_size=image_size))
    return train, val, test


def load_dataset_splits(
    dataset_name: str,
    data_path: Optional[str] = None,
    data_root: str = "data",
    download: bool = False,
    augmentation_config: Optional[dict] = None,
    source: Optional[str] = None,
    data_format: Optional[str] = None,
    archive_path: Optional[str] = None,
    extract_root: Optional[str] = None,
    image_size: Optional[int] = None,
):
    """Load train/val/test splits.

    Priority:
    1. Explicit local `.npz` path.
    2. `data/<dataset>.npz` if it exists.
    3. Optional medmnist package fallback if `download=True`.
    """
    dataset_name = dataset_name.lower()
    if dataset_name == "cifar10":
        return load_cifar10_splits(
            data_root=data_root,
            download=download,
            augmentation_config=augmentation_config,
            source=source or "torchvision",
            data_format=data_format or "cifar10_python",
            archive_path=archive_path,
            extract_root=extract_root,
            image_size=image_size,
        )
    if data_path:
        return load_npz_splits(dataset_name, data_path, augmentation_config=augmentation_config, image_size=image_size)
    candidate = Path(data_root) / f"{dataset_name}.npz"
    if candidate.exists():
        return load_npz_splits(dataset_name, candidate, augmentation_config=augmentation_config, image_size=image_size)
    if download:
        return load_medmnist_package_splits(dataset_name, data_root, download=True, augmentation_config=augmentation_config, image_size=image_size)
    raise FileNotFoundError(
        f"No local npz found for {dataset_name}. Expected {candidate}. "
        "Set data_path or enable download fallback."
    )


# Backward-compatible aliases for old scripts.
def load_pathmnist(data_root: str = "data", data_path: Optional[str] = None, download: bool = False):
    return load_dataset_splits("pathmnist", data_path=data_path, data_root=data_root, download=download)


def load_dermamnist(data_root: str = "data", data_path: Optional[str] = None, download: bool = False):
    return load_dataset_splits("dermamnist", data_path=data_path, data_root=data_root, download=download)


def load_organamnist(data_root: str = "data", data_path: Optional[str] = None, download: bool = False):
    return load_dataset_splits("organamnist", data_path=data_path, data_root=data_root, download=download)


DATASET_LOADERS = {
    "pathmnist": load_pathmnist,
    "dermamnist": load_dermamnist,
    "organamnist": load_organamnist,
    "cifar10": load_cifar10_splits,
}
