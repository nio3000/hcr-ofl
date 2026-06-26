"""Train a train-only feature-separable encoder for HCR-OFL."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.datasets import load_dataset_splits  # noqa: E402
from src.hcr.feature_stats import ClientFeatureStats, aggregate_feature_stats, build_lda_head_from_stats, extract_features_and_labels  # noqa: E402
from src.hcr.metrics import compute_metrics_from_logits  # noqa: E402
from src.models.resnet import ResNet18ForMedMNIST, ResNet34ForMedMNIST  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


@dataclass
class EpochRecord:
    run_id: str
    timestamp: str
    epoch: int
    seed: int
    train_loss: float
    train_ce_loss: float
    train_supcon_loss: float
    train_center_loss: float
    train_head_acc: float
    val_head_acc: float
    val_linear_probe_acc: float
    val_ncm_acc: float
    val_o4_l2_acc: float
    val_balanced_acc: float
    val_between_within_ratio: float
    val_class_center_min_distance: float
    val_class_center_mean_distance: float
    val_intra_class_variance_mean: float
    is_best_checkpoint: bool


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def _resolve(path_value: str | Path | None) -> str | None:
    if not path_value:
        return None
    path = Path(path_value)
    if not path.is_absolute():
        path = ROOT / path
    return str(path)


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _augmentation_config(config: Dict[str, Any]) -> Dict[str, Any]:
    aug = config.get("training", {}).get("augment", {})
    return {
        "enabled": True,
        "random_horizontal_flip": float(aug.get("random_horizontal_flip", 0.5)),
        "random_vertical_flip": float(aug.get("random_vertical_flip", 0.0)),
        "random_rotation": float(aug.get("random_rotation_degrees", 10)),
        "random_crop_padding": int(aug.get("random_crop_padding", 0)),
        "random_resized_crop": aug.get("random_resized_crop", {}),
        "color_jitter": aug.get("color_jitter", 0.0),
        "random_affine": 0.0,
    }


def _make_model(config: Dict[str, Any]) -> nn.Module:
    model_cfg = config.get("model", {})
    backbone = str(model_cfg.get("backbone", config.get("encoder", {}).get("backbone", "resnet18"))).lower()
    model_cls = ResNet34ForMedMNIST if backbone == "resnet34" else ResNet18ForMedMNIST
    model = model_cls(num_classes=int(model_cfg.get("num_classes", 9)), in_channels=int(model_cfg.get("in_channels", 3)), dropout=float(model_cfg.get("dropout", 0.2)))
    init = str(config.get("training", {}).get("initialization", "random"))
    if init in {"imagenet_resnet18", "imagenet_resnet34"}:
        if init == "imagenet_resnet34":
            from torchvision.models import ResNet34_Weights, resnet34

            source = resnet34(weights=ResNet34_Weights.DEFAULT)
        else:
            from torchvision.models import ResNet18_Weights, resnet18

            source = resnet18(weights=ResNet18_Weights.DEFAULT)
        own = model.backbone.state_dict()
        src = source.state_dict()
        compatible = {
            k: v for k, v in src.items()
            if k in own and torch.is_tensor(v) and tuple(v.shape) == tuple(own[k].shape) and not k.startswith("fc.")
        }
        own.update(compatible)
        model.backbone.load_state_dict(own, strict=False)
    return model


def _center_separation_loss(features: torch.Tensor, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    centers = []
    intra_terms = []
    for c in range(num_classes):
        mask = labels == c
        if bool(mask.any()):
            zc = features[mask]
            center = zc.mean(dim=0)
            centers.append(center)
            intra_terms.append(torch.mean(torch.sum((zc - center.reshape(1, -1)) ** 2, dim=1)))
    if not centers:
        return torch.zeros((), device=features.device)
    intra = torch.stack(intra_terms).mean()
    if len(centers) < 2:
        return intra
    center_t = torch.stack(centers, dim=0)
    inter = torch.pdist(center_t, p=2).mean()
    return intra - inter


def _prototype_balance_loss(features: torch.Tensor, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    centers = []
    for c in range(num_classes):
        zc = features[labels == c]
        if int(zc.shape[0]) > 0:
            centers.append(zc.mean(dim=0))
    if len(centers) < 2:
        return torch.zeros((), device=features.device)
    center_t = torch.stack(centers, dim=0)
    dists = torch.pdist(center_t, p=2)
    return torch.var(dists, unbiased=False)


def _cosface_logits(features: torch.Tensor, head: nn.Linear, labels: torch.Tensor, margin: float, scale: float) -> torch.Tensor:
    z = F.normalize(features.float(), p=2, dim=1, eps=1e-12)
    w = F.normalize(head.weight.float(), p=2, dim=1, eps=1e-12)
    logits = z @ w.T
    target = F.one_hot(labels.long(), num_classes=int(logits.shape[1])).float()
    return (logits - float(margin) * target) * float(scale)


def _supcon_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    features = _l2(features)
    labels = labels.reshape(-1)
    n = int(features.shape[0])
    if n <= 1:
        return torch.zeros((), device=features.device)
    sim = features @ features.T / max(float(temperature), 1e-12)
    logits_mask = ~torch.eye(n, dtype=torch.bool, device=features.device)
    positive_mask = labels.reshape(-1, 1).eq(labels.reshape(1, -1)) & logits_mask
    valid = positive_mask.sum(dim=1) > 0
    if not bool(valid.any()):
        return torch.zeros((), device=features.device)
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    exp_sim = torch.exp(sim) * logits_mask.float()
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp_min(1e-12))
    mean_log_prob_pos = (positive_mask.float() * log_prob).sum(dim=1) / positive_mask.sum(dim=1).clamp_min(1)
    return -mean_log_prob_pos[valid].mean()


def _class_weights_from_labels(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels).reshape(-1).astype(np.int64), minlength=num_classes).astype(np.float64)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / max(float(weights.mean()), 1e-12)
    return torch.tensor(weights, dtype=torch.float32)


def _balanced_sampler(dataset, num_classes: int) -> WeightedRandomSampler:
    labels = np.asarray(dataset.labels).reshape(-1).astype(np.int64)
    class_weights = _class_weights_from_labels(labels, num_classes).numpy()
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=int(labels.shape[0]),
        replacement=True,
    )


def _epoch_training_options(config: Dict[str, Any], epoch: int) -> Dict[str, Any]:
    train_cfg = config.get("training", {})
    loss_cfg = config.get("loss", {})
    opts = {
        "class_balanced_sampler": bool(train_cfg.get("class_balanced_sampler", False)),
        "weighted_ce": bool(train_cfg.get("weighted_ce", False) or loss_cfg.get("class_balanced_ce", False)),
        "supcon_weight": float(loss_cfg.get("supcon_weight", 0.0)),
        "center_separation_weight": float(loss_cfg.get("center_separation_weight", 0.05)),
    }
    drw_cfg = config.get("drw", {}) if isinstance(config.get("drw", {}), dict) else {}
    if not bool(drw_cfg.get("enabled", False)):
        return opts
    switch_epoch = int(drw_cfg.get("switch_epoch", 50))
    stage_cfg = drw_cfg.get("stage2" if int(epoch) > switch_epoch else "stage1", {})
    if not isinstance(stage_cfg, dict):
        return opts
    if "class_balanced_sampler" in stage_cfg:
        opts["class_balanced_sampler"] = bool(stage_cfg["class_balanced_sampler"])
    if "weighted_ce" in stage_cfg or "class_balanced_ce" in stage_cfg:
        opts["weighted_ce"] = bool(stage_cfg.get("weighted_ce", stage_cfg.get("class_balanced_ce", opts["weighted_ce"])))
    if "supcon_weight" in stage_cfg:
        opts["supcon_weight"] = float(stage_cfg["supcon_weight"])
    if "center_separation_weight" in stage_cfg:
        opts["center_separation_weight"] = float(stage_cfg["center_separation_weight"])
    return opts


def _metric_value(metrics: Dict[str, Any], key: str) -> float:
    try:
        return float(metrics.get(key, float("nan")))
    except Exception:
        return float("nan")


def _stats_from_features(features: torch.Tensor, labels: torch.Tensor, num_classes: int) -> ClientFeatureStats:
    z = features.double()
    y = labels.long().reshape(-1)
    dim = int(z.shape[1])
    counts = torch.zeros(num_classes, dtype=torch.float64)
    sums = torch.zeros(num_classes, dim, dtype=torch.float64)
    class_outer = torch.zeros(num_classes, dim, dim, dtype=torch.float64)
    for c in range(num_classes):
        mask = y == c
        if bool(mask.any()):
            zc = z[mask]
            counts[c] = float(zc.shape[0])
            sums[c] = zc.sum(dim=0)
            class_outer[c] = zc.T @ zc
    return ClientFeatureStats(
        cid=0,
        num_samples=int(z.shape[0]),
        counts=counts.float(),
        sums=sums.float(),
        outer_sum=(z.T @ z).float(),
        class_outer_sum=class_outer.float(),
    )


def _l2(features: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(features.float(), p=2, dim=1, eps=1e-12)


def _o4_metrics(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    eval_x: torch.Tensor,
    eval_y: torch.Tensor,
    num_classes: int,
    *,
    feature_mode: str,
) -> Dict[str, float]:
    if feature_mode == "l2":
        train_features = _l2(train_x)
        eval_features = _l2(eval_x)
    elif feature_mode == "raw":
        train_features = train_x.float()
        eval_features = eval_x.float()
    else:
        raise ValueError(f"unsupported feature_mode={feature_mode}")
    stats = aggregate_feature_stats(
        [_stats_from_features(train_features, train_y, num_classes)],
        num_classes=num_classes,
        covariance_shrinkage=0.3,
        ridge=1e-3,
    )
    weight, bias, _ = build_lda_head_from_stats(
        stats,
        covariance_mode="diag",
        ridge=1e-3,
        prior_temperature=1.0,
        prior_mode="empirical",
        max_condition=1e5,
    )
    logits = eval_features @ weight.float().T + bias.float()
    return compute_metrics_from_logits(logits, eval_y, num_classes=num_classes)


def _o4_l2_metrics(train_x: torch.Tensor, train_y: torch.Tensor, eval_x: torch.Tensor, eval_y: torch.Tensor, num_classes: int) -> Dict[str, float]:
    return _o4_metrics(train_x, train_y, eval_x, eval_y, num_classes, feature_mode="l2")


def _ncm_acc(train_x: torch.Tensor, train_y: torch.Tensor, eval_x: torch.Tensor, eval_y: torch.Tensor, num_classes: int) -> float:
    train_x = _l2(train_x)
    eval_x = _l2(eval_x)
    centers = []
    for c in range(num_classes):
        zc = train_x[train_y == c]
        centers.append(zc.mean(dim=0) if int(zc.shape[0]) else torch.zeros(int(train_x.shape[1])))
    logits = -torch.cdist(eval_x, torch.stack(centers), p=2)
    return _metric_value(compute_metrics_from_logits(logits, eval_y, num_classes=num_classes), "acc")


def _geometry(features: torch.Tensor, labels: torch.Tensor, num_classes: int) -> Dict[str, float]:
    features = _l2(features)
    centers = []
    variances = []
    for c in range(num_classes):
        zc = features[labels == c]
        if int(zc.shape[0]) == 0:
            continue
        center = zc.mean(dim=0)
        centers.append(center)
        variances.append(float(torch.mean(torch.sum((zc - center.reshape(1, -1)) ** 2, dim=1)).item()))
    center_t = torch.stack(centers, dim=0)
    dists = torch.pdist(center_t, p=2)
    intra = float(np.mean(variances))
    mean_dist = float(dists.mean().item())
    min_dist = float(dists.min().item())
    return {
        "between_within_ratio": float(mean_dist / max(intra, 1e-12)),
        "class_center_min_distance": min_dist,
        "class_center_mean_distance": mean_dist,
        "intra_class_variance_mean": intra,
    }


def _linear_probe_acc(train_x: torch.Tensor, train_y: torch.Tensor, eval_x: torch.Tensor, eval_y: torch.Tensor, num_classes: int, device: torch.device) -> float:
    head = nn.Linear(int(train_x.shape[1]), num_classes).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    train_x = train_x.float()
    batch_size = 4096
    for _ in range(8):
        perm = torch.randperm(int(train_y.numel()))
        for start in range(0, int(train_y.numel()), batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = criterion(head(train_x[idx].to(device)), train_y[idx].long().to(device))
            loss.backward()
            opt.step()
    with torch.no_grad():
        logits = head(eval_x.float().to(device)).detach().cpu()
    return _metric_value(compute_metrics_from_logits(logits, eval_y, num_classes=num_classes), "acc")


@torch.no_grad()
def _head_metrics(model: nn.Module, dataset, device: torch.device, num_classes: int, batch_size: int) -> Dict[str, float]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    logits_all, labels_all = [], []
    model.eval()
    for x, y in loader:
        logits_all.append(model(x.to(device)).detach().cpu())
        labels_all.append(torch.as_tensor(y).reshape(-1).long())
    return compute_metrics_from_logits(torch.cat(logits_all), torch.cat(labels_all), num_classes=num_classes)


def _validation_quality(model: nn.Module, train_dataset, val_dataset, device: torch.device, num_classes: int, batch_size: int) -> Dict[str, float]:
    train_x, train_y = extract_features_and_labels(model, train_dataset, device=device, batch_size=batch_size)
    val_x, val_y = extract_features_and_labels(model, val_dataset, device=device, batch_size=batch_size)
    o4 = _o4_l2_metrics(train_x, train_y, val_x, val_y, num_classes)
    geom = _geometry(val_x, val_y, num_classes)
    return {
        "val_linear_probe_acc": _linear_probe_acc(train_x, train_y, val_x, val_y, num_classes, device),
        "val_ncm_acc": _ncm_acc(train_x, train_y, val_x, val_y, num_classes),
        "val_o4_l2_acc": _metric_value(o4, "acc"),
        "val_balanced_acc": _metric_value(o4, "balanced_acc"),
        "val_between_within_ratio": geom["between_within_ratio"],
        "val_class_center_min_distance": geom["class_center_min_distance"],
        "val_class_center_mean_distance": geom["class_center_mean_distance"],
        "val_intra_class_variance_mean": geom["intra_class_variance_mean"],
    }


def _write_training_log(records: List[EpochRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(r) for r in records]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _save_checkpoint(path: Path, model: nn.Module, meta: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    payload = {
        "model_state_dict": state,
        "encoder_state_dict": {k: v for k, v in state.items() if not k.startswith("backbone.fc")},
        "temporary_head_state_dict": {k: v for k, v in state.items() if k.startswith("backbone.fc")},
        **meta,
    }
    torch.save(payload, str(path))


def _final_test_summary(model: nn.Module, train_dataset, test_dataset, device: torch.device, num_classes: int, batch_size: int) -> Dict[str, float]:
    train_x, train_y = extract_features_and_labels(model, train_dataset, device=device, batch_size=batch_size)
    test_x, test_y = extract_features_and_labels(model, test_dataset, device=device, batch_size=batch_size)
    raw_o4 = _o4_metrics(train_x, train_y, test_x, test_y, num_classes, feature_mode="raw")
    l2_o4 = _o4_l2_metrics(train_x, train_y, test_x, test_y, num_classes)
    geom = _geometry(test_x, test_y, num_classes)
    return {
        "test_linear_probe_acc": _linear_probe_acc(train_x, train_y, test_x, test_y, num_classes, device),
        "test_ncm_acc": _ncm_acc(train_x, train_y, test_x, test_y, num_classes),
        "test_o4_raw_acc": _metric_value(raw_o4, "acc"),
        "test_o4_l2_acc": _metric_value(l2_o4, "acc"),
        "test_between_within_ratio": geom["between_within_ratio"],
    }


def run_training(config: Dict[str, Any], config_path: Path) -> Tuple[Path, Path, Path]:
    train_cfg = config.get("training", {})
    output_cfg = config.get("output", {})
    seed = int(train_cfg.get("seed", 42))
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_cfg = config.get("dataset", {})
    train_dataset, val_dataset, test_dataset = load_dataset_splits(
        str(dataset_cfg.get("name", "pathmnist")),
        data_path=_resolve(dataset_cfg.get("data_path")),
        data_root=_resolve(dataset_cfg.get("data_root")) or str(ROOT / "data"),
        download=bool(dataset_cfg.get("download", False)),
        augmentation_config=_augmentation_config(config),
        source=dataset_cfg.get("source"),
        data_format=dataset_cfg.get("format"),
        archive_path=_resolve(dataset_cfg.get("archive_path")),
        extract_root=_resolve(dataset_cfg.get("extract_root")),
        image_size=dataset_cfg.get("image_size"),
    )
    plain_train_dataset, _, _ = load_dataset_splits(
        str(dataset_cfg.get("name", "pathmnist")),
        data_path=_resolve(dataset_cfg.get("data_path")),
        data_root=_resolve(dataset_cfg.get("data_root")) or str(ROOT / "data"),
        download=False,
        augmentation_config={"enabled": False},
        source=dataset_cfg.get("source"),
        data_format=dataset_cfg.get("format"),
        archive_path=_resolve(dataset_cfg.get("archive_path")),
        extract_root=_resolve(dataset_cfg.get("extract_root")),
        image_size=dataset_cfg.get("image_size"),
    )
    num_classes = int(config.get("model", {}).get("num_classes", 9))
    model = _make_model(config).to(device)
    batch_size = int(train_cfg.get("batch_size", 256))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_cfg.get("lr", 1e-4)), weight_decay=float(train_cfg.get("weight_decay", 1e-4)))
    ce_weight = float(config.get("loss", {}).get("ce_weight", 1.0))
    supcon_temperature = float(config.get("loss", {}).get("supcon_temperature", 0.07))
    proto_weight = float(config.get("loss", {}).get("prototype_balance_weight", 0.0))
    angular_enabled = bool(config.get("loss", {}).get("angular_margin_enabled", False))
    angular_type = str(config.get("loss", {}).get("angular_margin_type", "cosface")).lower()
    angular_m = float(config.get("loss", {}).get("angular_margin_m", 0.2))
    angular_s = float(config.get("loss", {}).get("angular_margin_s", 24.0))
    class_weights_all = _class_weights_from_labels(np.asarray(train_dataset.labels), num_classes).to(device)
    encoder_name = str(config.get("encoder", {}).get("name", "feature_separable_resnet18"))
    run_id = f"feature_separable_encoder_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    best_key = (-1.0, -1.0, -1.0)
    early_cfg = train_cfg.get("early_stopping", {}) if isinstance(train_cfg.get("early_stopping", {}), dict) else {}
    early_enabled = bool(early_cfg.get("enabled", False))
    early_monitor = str(early_cfg.get("monitor", "val_o4_l2_acc"))
    early_mode = str(early_cfg.get("mode", "max"))
    early_patience = int(early_cfg.get("patience", 20))
    early_best = -float("inf") if early_mode == "max" else float("inf")
    early_wait = 0
    drw_cfg = config.get("drw", {}) if isinstance(config.get("drw", {}), dict) else {}
    drw_enabled = bool(drw_cfg.get("enabled", False))
    drw_switch_epoch = int(drw_cfg.get("switch_epoch", 0)) if drw_enabled else 0
    drw_aware = bool(early_cfg.get("drw_aware", False))
    reset_patience_at_drw_switch = bool(early_cfg.get("reset_patience_at_drw_switch", False))
    min_epochs_after_drw_switch = int(early_cfg.get("min_epochs_after_drw_switch", 0) or 0)
    raw_no_stop_before = early_cfg.get("no_stop_before_epoch")
    no_stop_before_epoch = int(raw_no_stop_before) if raw_no_stop_before is not None else 0
    if early_enabled and drw_aware and drw_enabled:
        no_stop_before_epoch = max(no_stop_before_epoch, drw_switch_epoch + min_epochs_after_drw_switch)
    best_epoch = 0
    best_meta: Dict[str, Any] = {}
    records: List[EpochRecord] = []
    ckpt_path = ROOT / str(output_cfg.get("checkpoint_path", "checkpoints/pathmnist_resnet18_feature_separable_encoder.pt"))
    log_path = ROOT / str(output_cfg.get("training_log", "outputs/feature_separable_encoder_training_log.csv"))
    summary_path = ROOT / str(output_cfg.get("summary", "outputs/feature_separable_encoder_summary.csv"))

    for epoch in range(1, int(train_cfg.get("epochs", 12)) + 1):
        epoch_opts = _epoch_training_options(config, epoch)
        sampler = _balanced_sampler(train_dataset, num_classes) if bool(epoch_opts["class_balanced_sampler"]) else None
        loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        supcon_weight = float(epoch_opts["supcon_weight"])
        center_weight = float(epoch_opts["center_separation_weight"])
        ce_class_weights = class_weights_all if bool(epoch_opts["weighted_ce"]) else None
        model.train()
        losses: List[float] = []
        ce_losses: List[float] = []
        supcon_losses: List[float] = []
        center_losses: List[float] = []
        correct = 0
        total = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = torch.as_tensor(y, dtype=torch.long, device=device).reshape(-1)
            optimizer.zero_grad(set_to_none=True)
            features = model.forward_features(x, apply_dropout=True)
            metric_features = _l2(features) if bool(config.get("loss", {}).get("l2_feature_for_metric_loss", True)) else features
            logits = _cosface_logits(features, model.classifier, y, angular_m, angular_s) if angular_enabled and angular_type == "cosface" else model.forward_head(features)
            ce = F.cross_entropy(logits, y, weight=ce_class_weights)
            supcon = _supcon_loss(metric_features, y, temperature=supcon_temperature) if supcon_weight > 0 else torch.zeros((), device=device)
            center = _center_separation_loss(metric_features, y, num_classes)
            proto = _prototype_balance_loss(metric_features, y, num_classes) if proto_weight > 0 else torch.zeros((), device=device)
            loss = ce_weight * ce + supcon_weight * supcon + center_weight * center + proto_weight * proto
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
            ce_losses.append(float(ce.detach().cpu().item()))
            supcon_losses.append(float(supcon.detach().cpu().item()))
            center_losses.append(float(center.detach().cpu().item()))
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += int(y.numel())
        val_head = _head_metrics(model, val_dataset, device, num_classes, batch_size)
        quality = _validation_quality(model, plain_train_dataset, val_dataset, device, num_classes, batch_size)
        key = (quality["val_o4_l2_acc"], quality["val_balanced_acc"], quality["val_between_within_ratio"])
        is_best = key > best_key
        monitor_value = float(quality.get(early_monitor, float("nan")))
        if early_mode == "min":
            monitor_improved = monitor_value < early_best
        else:
            monitor_improved = monitor_value > early_best
        if monitor_improved:
            early_best = monitor_value
            early_wait = 0
        else:
            early_wait += 1
        if (
            early_enabled
            and drw_aware
            and reset_patience_at_drw_switch
            and drw_enabled
            and epoch == drw_switch_epoch
        ):
            early_wait = 0
        if is_best:
            best_key = key
            best_epoch = epoch
            best_meta = quality.copy()
            meta = {
                "feature_dim": int(model.feature_dim),
                "num_classes": num_classes,
                "dataset": dataset_cfg.get("name", "pathmnist"),
                "backbone": str(config.get("encoder", {}).get("backbone", config.get("model", {}).get("backbone", "resnet18"))),
                "encoder_name": encoder_name,
                "encoder_is_oracle": False,
                "uses_test_split": False,
                "encoder_train_data_scope": "train_only",
                "checkpoint_selection": "val_o4_l2_acc",
                "best_epoch": int(best_epoch),
                "best_val_o4_l2_acc": float(best_meta["val_o4_l2_acc"]),
                "best_val_balanced_acc": float(best_meta["val_balanced_acc"]),
                "best_val_linear_probe_acc": float(best_meta["val_linear_probe_acc"]),
                "best_val_between_within_ratio": float(best_meta["val_between_within_ratio"]),
                "training_config": config,
                "config_path": str(config_path),
                "code_version_or_git_head": _git_head(),
                "initialization": str(train_cfg.get("initialization", "random")),
                "image_size": dataset_cfg.get("image_size", ""),
            }
            _save_checkpoint(ckpt_path, model, meta)
        records.append(EpochRecord(
            run_id=run_id,
            timestamp=timestamp,
            epoch=epoch,
            seed=seed,
            train_loss=float(np.mean(losses)),
            train_ce_loss=float(np.mean(ce_losses)),
            train_supcon_loss=float(np.mean(supcon_losses)),
            train_center_loss=float(np.mean(center_losses)),
            train_head_acc=float(correct / max(total, 1)),
            val_head_acc=_metric_value(val_head, "acc"),
            is_best_checkpoint=bool(is_best),
            **quality,
        ))
        can_stop = (not drw_aware) or epoch >= no_stop_before_epoch
        if early_enabled and can_stop and early_wait >= early_patience:
            break

    _write_training_log(records, log_path)
    best_model = _make_model(config).to(device)
    payload = torch.load(str(ckpt_path), map_location="cpu")
    best_model.load_state_dict(payload["model_state_dict"], strict=True)
    best_model.eval()
    test_summary = _final_test_summary(best_model, plain_train_dataset, test_dataset, device, num_classes, batch_size)
    summary = {
        "run_id": run_id,
        "timestamp": timestamp,
        "checkpoint_path": str(ckpt_path.relative_to(ROOT)),
        "encoder_name": encoder_name,
        "encoder_is_oracle": False,
        "uses_test_split": False,
        "encoder_train_data_scope": "train_only",
        "checkpoint_selection": "val_o4_l2_acc",
        "best_epoch": best_epoch,
        "best_val_o4_l2_acc": best_meta.get("val_o4_l2_acc", ""),
        "best_val_balanced_acc": best_meta.get("val_balanced_acc", ""),
        "best_val_linear_probe_acc": best_meta.get("val_linear_probe_acc", ""),
        "best_val_between_within_ratio": best_meta.get("val_between_within_ratio", ""),
        "drw_aware_early_stopping": bool(drw_aware),
        "early_stop_no_stop_before_epoch": int(no_stop_before_epoch),
        "early_stop_min_epochs_after_drw_switch": int(min_epochs_after_drw_switch),
        **test_summary,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    return ckpt_path, log_path, summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train HCR-OFL feature-separable encoder.")
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    ckpt, log_path, summary_path = run_training(_load_yaml(config_path), config_path)
    print(f"Wrote feature-separable encoder checkpoint to {ckpt}")
    print(f"Wrote training log to {log_path}")
    print(f"Wrote training summary to {summary_path}")


if __name__ == "__main__":
    main()
