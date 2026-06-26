"""Build a shared Reptile meta-initialization checkpoint for HCR-OFL.

This script creates the checkpoint used by:

    initialization:
      checkpoint_path: "checkpoints/pathmnist_resnet18_reptile_meta_init.pt"
      strict: false

It uses only the training split and the configured federated client partition.
It does not use validation/test labels for meta-training.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.datasets import get_dataset_info, load_dataset_splits
from src.data.partition import dirichlet_label_partition, quantity_skew_partition
from src.fl.client import FLClient
try:
    from src.fl.meta_init import reptile_meta_init
except Exception:  # pragma: no cover
    from src.fl.algorithms import reptile_meta_init
from src.models.resnet import ResNet18ForMedMNIST


def load_config(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config {path} must contain a YAML mapping")
    for section in ("dataset", "model", "client_training"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Config section '{section}' must be an indented YAML mapping")
    return config


def resolve_path(value: str | Path | None) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return str(path)


def set_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def augmentation_config(config: Dict[str, Any]) -> Dict[str, Any]:
    client_cfg = config.get("client_training", {})
    enabled = bool(client_cfg.get("augmentation", False))
    return {
        "enabled": enabled,
        "random_horizontal_flip": float(client_cfg.get("random_horizontal_flip", 0.5 if enabled else 0.0)),
        "random_rotation": float(client_cfg.get("random_rotation", 10 if enabled else 0.0)),
        "color_jitter": float(client_cfg.get("color_jitter", 0.0)),
        "random_affine": float(client_cfg.get("random_affine", 0.0)),
    }


def make_model_fn(config: Dict[str, Any], dataset_name: str):
    info = get_dataset_info(dataset_name)
    model_cfg = config.get("model", {})
    num_classes = int(model_cfg.get("num_classes", info.num_classes))
    in_channels = int(model_cfg.get("in_channels", info.in_channels))
    dropout = float(model_cfg.get("dropout", 0.4))

    def model_fn():
        return ResNet18ForMedMNIST(num_classes=num_classes, in_channels=in_channels, dropout=dropout)

    return model_fn, num_classes, in_channels, dropout


def partition_train_indices(labels: np.ndarray, config: Dict[str, Any], seed: int):
    dataset_cfg = config.get("dataset", {})
    split_type = str(dataset_cfg.get("split_type", "label_skew"))
    num_clients = int(dataset_cfg.get("num_clients", 20))
    if split_type == "label_skew":
        alpha = float(dataset_cfg.get("alpha", 0.1))
        return dirichlet_label_partition(
            labels,
            num_clients=num_clients,
            alpha=alpha,
            seed=int(seed),
            return_stats=True,
            verbose=True,
        )
    if split_type == "quantity_skew":
        alpha_q = float(dataset_cfg.get("alpha_q", dataset_cfg.get("alpha", 0.1)))
        return quantity_skew_partition(
            labels,
            num_clients=num_clients,
            alpha_q=alpha_q,
            seed=int(seed),
            return_stats=True,
            verbose=True,
        )
    raise ValueError(f"Unsupported split_type for meta-init: {split_type}")


def build_clients(config: Dict[str, Any], train_dataset, model_fn, device: torch.device, seed: int):
    labels = np.asarray(train_dataset.labels).reshape(-1)
    client_indices, stats = partition_train_indices(labels, config, seed)
    client_cfg = config.get("client_training", {})
    clients = []
    for cid, indices in enumerate(client_indices):
        if len(indices) == 0:
            print(f"[meta-init] skip empty client {cid}")
            continue
        clients.append(
            FLClient(
                cid=cid,
                model_fn=model_fn,
                train_dataset=train_dataset,
                indices=indices,
                device=device,
                batch_size=int(client_cfg.get("batch_size", 128)),
                augmentation_config=augmentation_config(config),
                num_workers=int(client_cfg.get("num_workers", 0)),
            )
        )
    if not clients:
        raise RuntimeError("No non-empty clients were created for meta-init")
    return clients, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Reptile meta-init checkpoint for HCR-OFL.")
    parser.add_argument("--config", default="configs/meta/pathmnist_reptile_meta_init.yaml")
    parser.add_argument("--output", default=None, help="Output checkpoint path. Overrides meta_init.output_path.")
    parser.add_argument("--seed", type=int, default=None, help="Meta-init seed. Overrides meta_init.seed.")
    parser.add_argument("--meta-steps", type=int, default=None)
    parser.add_argument("--meta-lr", type=float, default=None)
    parser.add_argument("--inner-steps", type=int, default=None)
    parser.add_argument("--inner-lr", type=float, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = load_config(config_path)
    meta_cfg = config.get("meta_init", {}) if isinstance(config.get("meta_init", {}), dict) else {}

    seed = int(args.seed if args.seed is not None else meta_cfg.get("seed", 2026))
    set_seed(seed)
    device = torch.device(args.device or meta_cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[meta-init] device={device}, seed={seed}")

    dataset_cfg = config.get("dataset", {})
    dataset_name = str(dataset_cfg.get("name", "pathmnist")).lower()
    train_dataset, _val_dataset, _test_dataset = load_dataset_splits(
        dataset_name,
        data_path=resolve_path(dataset_cfg.get("data_path")),
        data_root=str(ROOT / "data"),
        download=bool(dataset_cfg.get("download", False)),
        augmentation_config=augmentation_config(config),
    )
    print(f"[meta-init] loaded {dataset_name}: train={len(train_dataset)}")

    model_fn, num_classes, in_channels, dropout = make_model_fn(config, dataset_name)
    clients, _stats = build_clients(config, train_dataset, model_fn, device, seed)
    print(f"[meta-init] non-empty clients={len(clients)}")

    meta_steps = int(args.meta_steps if args.meta_steps is not None else meta_cfg.get("meta_steps", 1000))
    meta_lr = float(args.meta_lr if args.meta_lr is not None else meta_cfg.get("meta_lr", 0.001))
    inner_steps = int(args.inner_steps if args.inner_steps is not None else meta_cfg.get("inner_steps", 5))
    inner_lr = float(args.inner_lr if args.inner_lr is not None else meta_cfg.get("inner_lr", 0.001))

    state_dict = reptile_meta_init(
        model_fn=model_fn,
        clients=clients,
        device=device,
        meta_steps=meta_steps,
        meta_lr=meta_lr,
        inner_steps=inner_steps,
        inner_lr=inner_lr,
        verbose=True,
    )
    state_dict = {k: v.detach().cpu().clone() for k, v in state_dict.items()}

    output_value = args.output or meta_cfg.get("output_path", "checkpoints/pathmnist_resnet18_reptile_meta_init.pt")
    output_path = Path(output_value)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "state_dict": state_dict,
        "meta": {
            "kind": "reptile_meta_init",
            "dataset": dataset_name,
            "num_classes": int(num_classes),
            "in_channels": int(in_channels),
            "dropout": float(dropout),
            "split_type": dataset_cfg.get("split_type", ""),
            "alpha": dataset_cfg.get("alpha", dataset_cfg.get("alpha_q", "")),
            "num_clients": int(dataset_cfg.get("num_clients", 20)),
            "seed": int(seed),
            "meta_steps": int(meta_steps),
            "meta_lr": float(meta_lr),
            "inner_steps": int(inner_steps),
            "inner_lr": float(inner_lr),
            "uses_test_split": False,
            "source_config": str(config_path.relative_to(ROOT) if str(config_path).startswith(str(ROOT)) else config_path),
        },
    }
    torch.save(payload, str(output_path))
    print(f"[meta-init] saved: {output_path}")

    # Quick compatibility check with the current model definition.
    check_model = model_fn()
    missing, unexpected = check_model.load_state_dict(payload["state_dict"], strict=False)
    print(f"[meta-init] load check: missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print(f"[meta-init] first missing keys: {missing[:5]}")
    if unexpected:
        print(f"[meta-init] first unexpected keys: {unexpected[:5]}")


if __name__ == "__main__":
    main()
