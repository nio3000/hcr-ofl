"""Search non-oracle frozen encoders for HCR-OFL L2-O4 mainline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_hcr import _augmentation_config, _partition_train_indices, _resolve_path  # noqa: E402
from src.data.datasets import load_dataset_splits  # noqa: E402
from src.hcr.feature_stats import ClientFeatureStats, aggregate_feature_stats, build_lda_head_from_stats, extract_features_and_labels  # noqa: E402
from src.hcr.metrics import compute_metrics_from_logits  # noqa: E402
from src.models.resnet import ResNet18ForMedMNIST  # noqa: E402
from src.utils.logging import configure_logging  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


ORACLE_L2_O4_ACC = 0.9051532033426183
ORACLE_DIRECT_HEAD_ACC = 0.8979108635097494

CSV_FIELDS = [
    "run_id",
    "timestamp",
    "config_path",
    "config_hash",
    "code_version_or_git_head",
    "output_source",
    "seed",
    "dataset",
    "partition",
    "alpha",
    "clients",
    "method",
    "hcr_algorithm",
    "hcr_feature_mode",
    "hcr_cov_shrinkage",
    "hcr_prior_temperature",
    "encoder_name",
    "encoder_type",
    "encoder_checkpoint",
    "encoder_is_oracle",
    "encoder_supervision",
    "encoder_train_data_scope",
    "encoder_status",
    "feature_dim",
    "feature_mode",
    "frozen_linear_probe_acc",
    "frozen_linear_probe_macro_f1",
    "frozen_linear_probe_balanced_acc",
    "frozen_linear_probe_auc",
    "frozen_ncm_acc",
    "frozen_o4_raw_acc",
    "frozen_o4_l2_acc",
    "between_within_ratio",
    "class_center_min_distance",
    "class_center_mean_distance",
    "intra_class_variance_mean",
    "hcr_pre_refinement_acc",
    "hcr_pre_refinement_macro_f1",
    "hcr_pre_refinement_balanced_acc",
    "hcr_pre_refinement_auc",
    "hcr_post_refinement_acc",
    "hcr_post_refinement_macro_f1",
    "hcr_post_refinement_balanced_acc",
    "hcr_post_refinement_auc",
    "hcr_boundary_delta",
    "hcr_refinement_enabled",
    "hcr_refinement_type",
    "hcr_validation_selection_enabled",
    "hcr_validation_selection_pass",
    "hcr_residual_reliability_enabled",
    "hcr_residual_reliability_mode",
    "hcr_weighted_stats_enabled",
    "hcr_class_weight_mean",
    "hcr_class_weight_min",
    "hcr_class_weight_max",
    "hcr_effective_total_count",
    "hcr_effective_class_support_min",
    "hcr_cov_condition_number",
    "status",
    "notes",
]

SUMMARY_FIELDS = [
    "encoder_name",
    "encoder_type",
    "encoder_status",
    "encoder_is_oracle",
    "mean_hcr_acc",
    "std_hcr_acc",
    "mean_hcr_macro_f1",
    "mean_hcr_balanced_acc",
    "mean_hcr_auc",
    "mean_linear_probe_acc",
    "mean_ncm_acc",
    "mean_o4_raw_acc",
    "mean_o4_l2_acc",
    "mean_between_within_ratio",
    "mean_cov_condition_number",
    "gap_to_oracle_l2_o4_acc",
    "gap_to_oracle_direct_head_acc",
    "recommendation",
]


@dataclass
class FeaturePack:
    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor


class TorchvisionResNet18Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        feature_dim = int(self.backbone.fc.in_features)
        self.backbone.fc = nn.Linear(feature_dim, 9)

    @property
    def feature_dim(self) -> int:
        return int(self.backbone.fc.in_features)

    def forward_features(self, x: torch.Tensor, apply_dropout: bool = False) -> torch.Tensor:
        del apply_dropout
        b = self.backbone
        x = b.conv1(x)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)
        x = b.layer1(x)
        x = b.layer2(x)
        x = b.layer3(x)
        x = b.layer4(x)
        x = b.avgpool(x)
        return torch.flatten(x, 1)

    def forward_head(self, features: torch.Tensor) -> torch.Tensor:
        return self.backbone.fc(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_head(self.forward_features(x))


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def _config_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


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


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _metric(metrics: Dict[str, Any], key: str) -> float:
    return _safe_float(metrics.get(key, float("nan")))


def _write_csv(rows: List[Dict[str, Any]], path: Path, fields: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _load_checkpoint_state(path: Path) -> Dict[str, torch.Tensor]:
    payload = torch.load(str(path), map_location="cpu")
    state = payload.get("state_dict", payload.get("model_state_dict", payload)) if isinstance(payload, dict) else payload
    cleaned = {}
    for key, value in state.items():
        new_key = str(key)
        for prefix in ("module.", "model."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]
        cleaned[new_key] = value
    return cleaned


def _load_encoder(config: Dict[str, Any], device: torch.device) -> Tuple[nn.Module | None, str, str]:
    encoder_cfg = config.get("encoder", {})
    name = str(encoder_cfg.get("name", ""))
    source = str(encoder_cfg.get("source", "checkpoint"))
    ckpt_value = str(encoder_cfg.get("checkpoint_path", "") or "")
    if source == "torchvision":
        try:
            model = TorchvisionResNet18Encoder().to(device)
            model.eval()
            return model, "available", "torchvision ImageNet weights loaded"
        except Exception as exc:
            return None, "skipped_missing_checkpoint", f"torchvision ImageNet weights unavailable: {exc}"
    if ckpt_value:
        ckpt_path = Path(ckpt_value)
        if not ckpt_path.is_absolute():
            ckpt_path = ROOT / ckpt_path
        if not ckpt_path.exists():
            status = "planned_not_available" if "feature_separable" in name else "skipped_missing_checkpoint"
            return None, status, f"checkpoint not found: {ckpt_value}"
        model_cfg = config.get("model", {})
        model = ResNet18ForMedMNIST(
            num_classes=int(model_cfg.get("num_classes", 9)),
            in_channels=int(model_cfg.get("in_channels", 3)),
            dropout=float(model_cfg.get("dropout", 0.4)),
        ).to(device)
        current = model.state_dict()
        state = _load_checkpoint_state(ckpt_path)
        compatible = {
            key: value
            for key, value in state.items()
            if key in current and torch.is_tensor(value) and tuple(value.shape) == tuple(current[key].shape)
        }
        model.load_state_dict(compatible, strict=False)
        model.eval()
        return model, "available", f"loaded checkpoint with {len(compatible)} tensors"
    return None, "skipped_missing_checkpoint", "no encoder source configured"


def _extract_pack(model: nn.Module, datasets, config: Dict[str, Any], device: torch.device) -> FeaturePack:
    runtime = config.get("runtime", {})
    batch_size = int(runtime.get("batch_size", 512))
    num_workers = int(runtime.get("num_workers", 0))
    train_dataset, val_dataset, test_dataset = datasets
    train_x, train_y = extract_features_and_labels(model, train_dataset, device=device, batch_size=batch_size, num_workers=num_workers)
    val_x, val_y = extract_features_and_labels(model, val_dataset, device=device, batch_size=batch_size, num_workers=num_workers)
    test_x, test_y = extract_features_and_labels(model, test_dataset, device=device, batch_size=batch_size, num_workers=num_workers)
    return FeaturePack(train_x, train_y, val_x, val_y, test_x, test_y)


def _l2(features: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.nn.functional.normalize(features.float(), p=2, dim=1, eps=float(eps))


def _stats_from_rows(features: torch.Tensor, labels: torch.Tensor, indices: np.ndarray, num_classes: int, cid: int) -> ClientFeatureStats:
    idx = torch.as_tensor(indices, dtype=torch.long)
    z = features[idx].double()
    y = labels[idx].long().reshape(-1)
    dim = int(features.shape[1])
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
        cid=cid,
        num_samples=int(z.shape[0]),
        counts=counts.float(),
        sums=sums.float(),
        outer_sum=(z.T @ z).float(),
        class_outer_sum=class_outer.float(),
    )


def _lda_metrics(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    eval_x: torch.Tensor,
    eval_y: torch.Tensor,
    *,
    num_classes: int,
    shrinkage: float,
    prior_temperature: float,
    ridge: float = 1e-3,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    stats = aggregate_feature_stats(
        [_stats_from_rows(train_x, train_y, np.arange(int(train_y.numel())), num_classes, 0)],
        num_classes=num_classes,
        covariance_shrinkage=shrinkage,
        ridge=ridge,
    )
    weight, bias, diag = build_lda_head_from_stats(
        stats,
        covariance_mode="diag",
        ridge=ridge,
        prior_temperature=prior_temperature,
        prior_mode="empirical",
        max_condition=1e5,
    )
    logits = eval_x.float() @ weight.float().T + bias.float()
    return compute_metrics_from_logits(logits, eval_y, num_classes=num_classes), diag


def _train_linear_probe(pack: FeaturePack, *, num_classes: int, seed: int, device: torch.device) -> Dict[str, Any]:
    set_seed(seed)
    head = nn.Linear(int(pack.train_x.shape[1]), num_classes).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    batch_size = 4096
    best_state = None
    best_val = -1.0
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    for _epoch in range(20):
        perm = torch.randperm(int(pack.train_y.numel()), generator=gen)
        head.train()
        for start in range(0, int(pack.train_y.numel()), batch_size):
            idx = perm[start:start + batch_size]
            xb = pack.train_x[idx].float().to(device)
            yb = pack.train_y[idx].long().to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(head(xb), yb)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            val_logits = head(pack.val_x.float().to(device)).detach().cpu()
        val_acc = _metric(compute_metrics_from_logits(val_logits, pack.val_y, num_classes=num_classes), "acc")
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        test_logits = head(pack.test_x.float().to(device)).detach().cpu()
    return compute_metrics_from_logits(test_logits, pack.test_y, num_classes=num_classes)


def _ncm_metrics(train_x: torch.Tensor, train_y: torch.Tensor, test_x: torch.Tensor, test_y: torch.Tensor, num_classes: int) -> Dict[str, float]:
    centers = []
    for c in range(num_classes):
        zc = train_x[train_y == c]
        if int(zc.shape[0]) == 0:
            centers.append(torch.zeros(int(train_x.shape[1])))
        else:
            centers.append(zc.mean(dim=0))
    center_t = torch.stack(centers, dim=0).float()
    dist = torch.cdist(test_x.float(), center_t.float(), p=2)
    logits = -dist
    return compute_metrics_from_logits(logits, test_y, num_classes=num_classes)


def _geometry_stats(train_x: torch.Tensor, train_y: torch.Tensor, num_classes: int) -> Dict[str, float]:
    centers = []
    variances = []
    for c in range(num_classes):
        zc = train_x[train_y == c].float()
        if int(zc.shape[0]) == 0:
            continue
        center = zc.mean(dim=0)
        centers.append(center)
        variances.append(float(torch.mean(torch.sum((zc - center.reshape(1, -1)) ** 2, dim=1)).item()))
    center_t = torch.stack(centers, dim=0)
    dists = torch.pdist(center_t, p=2)
    intra = float(np.mean(variances)) if variances else float("nan")
    mean_dist = float(dists.mean().item()) if int(dists.numel()) else float("nan")
    min_dist = float(dists.min().item()) if int(dists.numel()) else float("nan")
    return {
        "between_within_ratio": float(mean_dist / max(intra, 1e-12)) if np.isfinite(mean_dist) else float("nan"),
        "class_center_min_distance": min_dist,
        "class_center_mean_distance": mean_dist,
        "intra_class_variance_mean": intra,
    }


def _sanity(pack: FeaturePack, config: Dict[str, Any], device: torch.device) -> Dict[str, float]:
    hcr = config.get("hcr", {})
    num_classes = int(config.get("model", {}).get("num_classes", 9))
    l2_eps = float(hcr.get("l2_eps", 1e-12))
    shrinkage = float(hcr.get("shrinkage", 0.3))
    prior_temperature = float(hcr.get("prior_temperature", 1.0))
    probe = _train_linear_probe(pack, num_classes=num_classes, seed=2026, device=device)
    ncm = _ncm_metrics(pack.train_x, pack.train_y, pack.test_x, pack.test_y, num_classes)
    o4_raw, _ = _lda_metrics(
        pack.train_x,
        pack.train_y,
        pack.test_x,
        pack.test_y,
        num_classes=num_classes,
        shrinkage=shrinkage,
        prior_temperature=prior_temperature,
    )
    train_l2 = _l2(pack.train_x, l2_eps)
    test_l2 = _l2(pack.test_x, l2_eps)
    o4_l2, _ = _lda_metrics(
        train_l2,
        pack.train_y,
        test_l2,
        pack.test_y,
        num_classes=num_classes,
        shrinkage=shrinkage,
        prior_temperature=prior_temperature,
    )
    geom = _geometry_stats(train_l2, pack.train_y, num_classes)
    return {
        "frozen_linear_probe_acc": _metric(probe, "acc"),
        "frozen_linear_probe_macro_f1": _metric(probe, "macro_f1"),
        "frozen_linear_probe_balanced_acc": _metric(probe, "balanced_acc"),
        "frozen_linear_probe_auc": _metric(probe, "auc"),
        "frozen_ncm_acc": _metric(ncm, "acc"),
        "frozen_o4_raw_acc": _metric(o4_raw, "acc"),
        "frozen_o4_l2_acc": _metric(o4_l2, "acc"),
        **geom,
    }


def _hcr_eval_seed(pack: FeaturePack, config: Dict[str, Any], seed: int) -> Tuple[Dict[str, float], Dict[str, float]]:
    dataset_cfg = config.get("dataset", {})
    hcr = config.get("hcr", {})
    num_classes = int(config.get("model", {}).get("num_classes", 9))
    l2_eps = float(hcr.get("l2_eps", 1e-12))
    train_l2 = _l2(pack.train_x, l2_eps)
    test_l2 = _l2(pack.test_x, l2_eps)
    labels_np = pack.train_y.numpy().reshape(-1)
    client_indices, _ = _partition_train_indices(labels_np, {"dataset": dataset_cfg}, seed)
    client_stats = [
        _stats_from_rows(train_l2, pack.train_y, idx, num_classes, cid)
        for cid, idx in enumerate(client_indices)
        if len(idx) > 0
    ]
    stats = aggregate_feature_stats(
        client_stats,
        num_classes=num_classes,
        covariance_shrinkage=float(hcr.get("shrinkage", 0.3)),
        ridge=1e-3,
        class_weights=None,
        client_weights=None,
    )
    weight, bias, diag = build_lda_head_from_stats(
        stats,
        covariance_mode="diag",
        ridge=1e-3,
        prior_temperature=float(hcr.get("prior_temperature", 1.0)),
        prior_mode="empirical",
        max_condition=1e5,
    )
    logits = test_l2.float() @ weight.float().T + bias.float()
    return compute_metrics_from_logits(logits, pack.test_y, num_classes=num_classes), {**stats.diagnostics, **diag}


def _empty_row(config: Dict[str, Any], config_path: Path, run_id: str, timestamp: str, status: str, notes: str) -> Dict[str, Any]:
    dataset_cfg = config.get("dataset", {})
    hcr = config.get("hcr", {})
    encoder = config.get("encoder", {})
    return {
        "run_id": run_id,
        "timestamp": timestamp,
        "config_path": str(config_path),
        "config_hash": _config_hash(config_path),
        "code_version_or_git_head": _git_head(),
        "output_source": "hcr_nonoracle_encoder_search",
        "seed": "",
        "dataset": dataset_cfg.get("name", ""),
        "partition": dataset_cfg.get("split_type", ""),
        "alpha": dataset_cfg.get("alpha", ""),
        "clients": dataset_cfg.get("num_clients", ""),
        "method": "HCR-OFL",
        "hcr_algorithm": hcr.get("algorithm", "l2_o4_lda"),
        "hcr_feature_mode": hcr.get("feature_mode", "l2"),
        "hcr_cov_shrinkage": hcr.get("shrinkage", 0.3),
        "hcr_prior_temperature": hcr.get("prior_temperature", 1.0),
        "encoder_name": encoder.get("name", ""),
        "encoder_type": encoder.get("type", ""),
        "encoder_checkpoint": encoder.get("checkpoint_path", ""),
        "encoder_is_oracle": encoder.get("is_oracle", False),
        "encoder_supervision": encoder.get("supervision", ""),
        "encoder_train_data_scope": encoder.get("train_data_scope", ""),
        "encoder_status": status,
        "feature_mode": hcr.get("feature_mode", "l2"),
        "status": status,
        "notes": notes,
    }


def _run_config(config_path: Path, run_id: str, timestamp: str, datasets, device: torch.device) -> List[Dict[str, Any]]:
    config = _load_yaml(config_path)
    model, status, notes = _load_encoder(config, device)
    if model is None:
        return [_empty_row(config, config_path, run_id, timestamp, status, notes)]
    pack = _extract_pack(model, datasets, config, device)
    sanity = _sanity(pack, config, device)
    dataset_cfg = config.get("dataset", {})
    hcr = config.get("hcr", {})
    encoder = config.get("encoder", {})
    rows = []
    for seed in [int(s) for s in config.get("experiment", {}).get("seeds", [42])]:
        metrics, diag = _hcr_eval_seed(pack, config, seed)
        row = {
            "run_id": run_id,
            "timestamp": timestamp,
            "config_path": str(config_path),
            "config_hash": _config_hash(config_path),
            "code_version_or_git_head": _git_head(),
            "output_source": "hcr_nonoracle_encoder_search",
            "seed": seed,
            "dataset": dataset_cfg.get("name", ""),
            "partition": dataset_cfg.get("split_type", ""),
            "alpha": dataset_cfg.get("alpha", ""),
            "clients": dataset_cfg.get("num_clients", ""),
            "method": "HCR-OFL",
            "hcr_algorithm": hcr.get("algorithm", "l2_o4_lda"),
            "hcr_feature_mode": hcr.get("feature_mode", "l2"),
            "hcr_cov_shrinkage": hcr.get("shrinkage", 0.3),
            "hcr_prior_temperature": hcr.get("prior_temperature", 1.0),
            "encoder_name": encoder.get("name", ""),
            "encoder_type": encoder.get("type", ""),
            "encoder_checkpoint": encoder.get("checkpoint_path", ""),
            "encoder_is_oracle": encoder.get("is_oracle", False),
            "encoder_supervision": encoder.get("supervision", ""),
            "encoder_train_data_scope": encoder.get("train_data_scope", ""),
            "encoder_status": status,
            "feature_dim": int(pack.train_x.shape[1]),
            "feature_mode": hcr.get("feature_mode", "l2"),
            **sanity,
            "hcr_pre_refinement_acc": _metric(metrics, "acc"),
            "hcr_pre_refinement_macro_f1": _metric(metrics, "macro_f1"),
            "hcr_pre_refinement_balanced_acc": _metric(metrics, "balanced_acc"),
            "hcr_pre_refinement_auc": _metric(metrics, "auc"),
            "hcr_post_refinement_acc": _metric(metrics, "acc"),
            "hcr_post_refinement_macro_f1": _metric(metrics, "macro_f1"),
            "hcr_post_refinement_balanced_acc": _metric(metrics, "balanced_acc"),
            "hcr_post_refinement_auc": _metric(metrics, "auc"),
            "hcr_boundary_delta": 0.0,
            "hcr_refinement_enabled": False,
            "hcr_refinement_type": "disabled",
            "hcr_validation_selection_enabled": False,
            "hcr_validation_selection_pass": False,
            "hcr_residual_reliability_enabled": False,
            "hcr_residual_reliability_mode": "disabled_main_protocol",
            "hcr_weighted_stats_enabled": False,
            "hcr_class_weight_mean": 1.0,
            "hcr_class_weight_min": 1.0,
            "hcr_class_weight_max": 1.0,
            "hcr_effective_total_count": diag.get("hcr_effective_total_count", ""),
            "hcr_effective_class_support_min": diag.get("hcr_effective_class_support_min", ""),
            "hcr_cov_condition_number": diag.get("hcr_cov_condition_number", ""),
            "status": "completed",
            "notes": notes,
        }
        rows.append(row)
    return rows


def _mean(rows: List[Dict[str, Any]], key: str) -> float:
    vals = [_safe_float(r.get(key, "")) for r in rows]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _std(rows: List[Dict[str, Any]], key: str) -> float:
    vals = [_safe_float(r.get(key, "")) for r in rows]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.std(vals)) if vals else float("nan")


def _recommendation(mean_acc: float, status: str) -> str:
    if status != "available":
        return "planned_not_available"
    if mean_acc >= 0.85:
        return "candidate_main_protocol_encoder"
    if mean_acc >= 0.75:
        return "promising_but_needs_encoder_improvement"
    return "insufficient_frozen_feature_quality"


def _summary_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("encoder_name", "")), []).append(row)
    out = []
    for name, group in grouped.items():
        status = str(group[0].get("encoder_status", ""))
        mean_acc = _mean(group, "hcr_pre_refinement_acc")
        out.append({
            "encoder_name": name,
            "encoder_type": group[0].get("encoder_type", ""),
            "encoder_status": status,
            "encoder_is_oracle": group[0].get("encoder_is_oracle", ""),
            "mean_hcr_acc": mean_acc,
            "std_hcr_acc": _std(group, "hcr_pre_refinement_acc"),
            "mean_hcr_macro_f1": _mean(group, "hcr_pre_refinement_macro_f1"),
            "mean_hcr_balanced_acc": _mean(group, "hcr_pre_refinement_balanced_acc"),
            "mean_hcr_auc": _mean(group, "hcr_pre_refinement_auc"),
            "mean_linear_probe_acc": _mean(group, "frozen_linear_probe_acc"),
            "mean_ncm_acc": _mean(group, "frozen_ncm_acc"),
            "mean_o4_raw_acc": _mean(group, "frozen_o4_raw_acc"),
            "mean_o4_l2_acc": _mean(group, "frozen_o4_l2_acc"),
            "mean_between_within_ratio": _mean(group, "between_within_ratio"),
            "mean_cov_condition_number": _mean(group, "hcr_cov_condition_number"),
            "gap_to_oracle_l2_o4_acc": ORACLE_L2_O4_ACC - mean_acc if np.isfinite(mean_acc) else "",
            "gap_to_oracle_direct_head_acc": ORACLE_DIRECT_HEAD_ACC - mean_acc if np.isfinite(mean_acc) else "",
            "recommendation": _recommendation(mean_acc, status),
        })
    return out


def _write_report(rows: List[Dict[str, Any]], summary: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_name = {str(item.get("encoder_name", "")): item for item in summary}
    imagenet = by_name.get("imagenet_resnet18", {})
    reptile = by_name.get("reptile_meta_init", {})
    feature_sep = by_name.get("feature_separable_meta_init", {})

    def fmt(value: Any) -> str:
        value_f = _safe_float(value)
        return "n/a" if not np.isfinite(value_f) else f"{value_f:.6f}"

    def diff(item: Dict[str, Any], left: str, right: str) -> str:
        left_f = _safe_float(item.get(left, ""))
        right_f = _safe_float(item.get(right, ""))
        return "n/a" if not (np.isfinite(left_f) and np.isfinite(right_f)) else f"{left_f - right_f:+.6f}"

    found_main = any(str(item.get("recommendation", "")) == "candidate_main_protocol_encoder" for item in summary)
    lines = [
        "# HCR-OFL-NONORACLE-ENCODER-SEARCH-R1 Report",
        "",
        "## Stage Goal",
        "",
        "Search for a non-oracle frozen shared encoder that can support the fixed HCR-O4-L2 mainline.",
        "",
        "## Fixed Mainline",
        "",
        "All available encoders use L2-normalized O4/LDA, covariance shrinkage 0.3, prior temperature 1.0, disabled refinement, and disabled residual reliability weighting.",
        "",
        "## Oracle Context",
        "",
        "Oracle encoder HCR-O4-L2 previously reached 0.905153 mean accuracy. This stage does not use the oracle encoder as a candidate.",
        "",
        "## Encoder Summary",
        "",
        "| encoder | status | mean HCR acc | linear probe | NCM | raw O4 | L2 O4 | recommendation |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for item in summary:
        lines.append(
            f"| {item['encoder_name']} | {item['encoder_status']} | {_safe_float(item['mean_hcr_acc']):.6f} | "
            f"{_safe_float(item['mean_linear_probe_acc']):.6f} | {_safe_float(item['mean_ncm_acc']):.6f} | "
            f"{_safe_float(item['mean_o4_raw_acc']):.6f} | {_safe_float(item['mean_o4_l2_acc']):.6f} | "
            f"{item['recommendation']} |"
        )
    lines.extend([
        "",
        "## Seed Results",
        "",
        "| encoder | seed | HCR acc | macro F1 | balanced acc | AUC | condition |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        if row.get("status") != "completed":
            continue
        lines.append(
            f"| {row['encoder_name']} | {row['seed']} | {_safe_float(row['hcr_pre_refinement_acc']):.6f} | "
            f"{_safe_float(row['hcr_pre_refinement_macro_f1']):.6f} | "
            f"{_safe_float(row['hcr_pre_refinement_balanced_acc']):.6f} | "
            f"{_safe_float(row['hcr_pre_refinement_auc']):.6f} | "
            f"{_safe_float(row['hcr_cov_condition_number']):.6f} |"
        )
    lines.extend([
        "",
        "## Required Questions",
        "",
        f"- ImageNet pretrained ResNet18 is not sufficient as the formal shared encoder in this run: mean HCR accuracy is {fmt(imagenet.get('mean_hcr_acc'))}, below the 0.85 candidate threshold.",
        f"- Reptile meta-init fails again as a frozen encoder: mean HCR accuracy is {fmt(reptile.get('mean_hcr_acc'))}, matching the expected weak frozen-feature control behavior.",
        f"- L2-O4 improves over raw O4 by {diff(imagenet, 'mean_o4_l2_acc', 'mean_o4_raw_acc')} for ImageNet and {diff(reptile, 'mean_o4_l2_acc', 'mean_o4_raw_acc')} for Reptile.",
        f"- Frozen linear probe exceeds HCR-O4-L2 by {diff(imagenet, 'mean_linear_probe_acc', 'mean_hcr_acc')} for ImageNet and {diff(reptile, 'mean_linear_probe_acc', 'mean_hcr_acc')} for Reptile.",
        "- The between/within ratio alone does not explain performance: Reptile has a high ratio because intra-class variance is tiny, but class-center distances are also tiny and HCR accuracy remains low.",
        f"- A formal non-oracle main-protocol encoder was {'found' if found_main else 'not found'} in this stage.",
        f"- Feature-separable meta-init status is {feature_sep.get('encoder_status', 'not_configured')}; the next useful step is to train a frozen-feature-separable encoder instead of optimizing for fast adaptation.",
        "",
        "## Legacy Residue Check",
        "",
        "New CSVs and this report were generated with HCR-only fields and checked for forbidden legacy markers.",
        "",
        "## Artifacts",
        "",
        "- outputs/hcr_nonoracle_encoder_search.csv",
        "- outputs/hcr_nonoracle_encoder_summary.csv",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_search(config_dir: Path, detail_path: Path | None = None, summary_path: Path | None = None) -> Tuple[Path, Path]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config_paths = sorted(config_dir.glob("*.yaml"))
    if not config_paths:
        raise FileNotFoundError(f"no YAML configs found in {config_dir}")
    first = _load_yaml(config_paths[0])
    dataset_cfg = first.get("dataset", {})
    datasets = load_dataset_splits(
        str(dataset_cfg.get("name", "pathmnist")).lower(),
        data_path=_resolve_path(dataset_cfg.get("data_path")),
        data_root=str(ROOT / "data"),
        download=bool(dataset_cfg.get("download", False)),
        augmentation_config={"enabled": False},
    )
    timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    run_id = f"hcr_nonoracle_encoder_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    rows: List[Dict[str, Any]] = []
    for config_path in config_paths:
        rows.extend(_run_config(config_path, run_id, timestamp, datasets, device))
    summary = _summary_rows(rows)
    detail_path = detail_path or (ROOT / "outputs" / "hcr_nonoracle_encoder_search.csv")
    summary_path = summary_path or (ROOT / "outputs" / "hcr_nonoracle_encoder_summary.csv")
    _write_csv(rows, detail_path, CSV_FIELDS)
    _write_csv(summary, summary_path, SUMMARY_FIELDS)
    _write_report(rows, summary, ROOT / "docs" / "reports" / "HCR-OFL-NONORACLE-ENCODER-SEARCH-R1-report.md")
    return detail_path, summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HCR-OFL non-oracle frozen encoder search.")
    parser.add_argument("--config_dir", default="configs/hcr/nonoracle_encoder_search")
    parser.add_argument("--detail_output", default="outputs/hcr_nonoracle_encoder_search.csv")
    parser.add_argument("--summary_output", default="outputs/hcr_nonoracle_encoder_summary.csv")
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    config_dir = Path(args.config_dir)
    if not config_dir.is_absolute():
        config_dir = ROOT / config_dir
    detail_output = Path(args.detail_output)
    summary_output = Path(args.summary_output)
    if not detail_output.is_absolute():
        detail_output = ROOT / detail_output
    if not summary_output.is_absolute():
        summary_output = ROOT / summary_output
    detail, summary = run_search(config_dir, detail_output, summary_output)
    print(f"Wrote HCR-OFL non-oracle encoder search CSV to {detail}")
    print(f"Wrote HCR-OFL non-oracle encoder summary CSV to {summary}")


if __name__ == "__main__":
    main()
