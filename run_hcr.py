"""Primary HCR-OFL experiment entry point.

HCR-OFL means Hybrid Communication-object Reconstruction for One-Shot Federated
Learning. New outputs use HCR-OFL method names and HCR field semantics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data.datasets import get_dataset_info, load_dataset_splits
from src.data.partition import dirichlet_label_partition, quantity_skew_partition
from src.fl.client import FLClient
from src.fl.hcr_ofl import hcr_ofl_aggregate
from src.models.resnet import ResNet18ForMedMNIST, ResNet34ForMedMNIST
from src.hcr.metrics import evaluate_model
from src.utils.logging import configure_logging
from src.utils.seed import set_seed

RESULT_FIELDS: List[str] = [
    "run_id",
    "timestamp",
    "config_path",
    "config_hash",
    "code_version_or_git_head",
    "output_source",
    "encoder_checkpoint",
    "encoder_mode",
    "clients",
    "dataset",
    "partition",
    "split_type",
    "alpha",
    "seed",
    "method",
    "hcr_pre_refinement_acc",
    "hcr_pre_refinement_macro_f1",
    "hcr_pre_refinement_macro_precision",
    "hcr_pre_refinement_macro_recall",
    "hcr_pre_refinement_balanced_acc",
    "hcr_pre_refinement_auc",
    "hcr_pre_refinement_nll",
    "hcr_pre_refinement_ece",
    "hcr_pre_refinement_hard_score",
    "hcr_post_refinement_acc",
    "hcr_post_refinement_macro_f1",
    "hcr_post_refinement_macro_precision",
    "hcr_post_refinement_macro_recall",
    "hcr_post_refinement_balanced_acc",
    "hcr_post_refinement_auc",
    "hcr_post_refinement_nll",
    "hcr_post_refinement_ece",
    "hcr_post_refinement_hard_score",
    "hcr_boundary_delta",
    "hcr_refinement_type",
    "hcr_finalization",
    "hcr_refinement_enabled",
    "hcr_validation_selection_enabled",
    "hcr_validation_selection_pass",
    "hcr_encoder_source",
    "hcr_boundary_object",
    "hcr_selected_boundary",
    "hcr_selection_mode",
    "hcr_candidate_grid",
    "hcr_pre_refinement_val_acc",
    "hcr_pre_refinement_val_hard_score",
    "hcr_post_refinement_val_acc",
    "hcr_post_refinement_val_hard_score",
    "hcr_total_count",
    "hcr_present_classes",
    "hcr_feature_dim",
    "hcr_cov_trace",
    "hcr_cov_diag_mean",
    "hcr_cov_mode_full",
    "hcr_algorithm",
    "hcr_feature_mode",
    "hcr_l2_eps",
    "hcr_statistical_object",
    "hcr_covariance_type",
    "hcr_cov_shrinkage",
    "hcr_operator_1_residual_to_statistical_recoverability",
    "hcr_operator_2_recoverability_weighted_statistics",
    "hcr_operator_3_estimability_boundary_reconstruction",
    "hcr_boundary_stages",
    "hcr_virtual_refinement_pass",
    "hcr_calibration_refinement_pass",
    "hcr_residual_reliability_enabled",
    "hcr_residual_reliability_mode",
    "hcr_residual_reliability_mean",
    "hcr_residual_reliability_min",
    "hcr_residual_reliability_max",
    "hcr_residual_norm_mean",
    "hcr_residual_norm_median",
    "hcr_residual_direction_mean",
    "hcr_residual_direction_min",
    "hcr_residual_magnitude_stability_mean",
    "hcr_calibration_reliability_mean",
    "hcr_calibration_reliability_min",
    "hcr_calibration_reliability_max",
    "hcr_weighted_stats_enabled",
    "hcr_effective_total_count",
    "hcr_raw_total_count",
    "hcr_effective_class_support_min",
    "hcr_effective_class_support_mean",
    "hcr_class_outer_used",
    "hcr_class_weight_mean",
    "hcr_class_weight_min",
    "hcr_class_weight_max",
    "hcr_cov_condition_number",
    "hcr_prior_temperature",
    "hcr_prior_mode_balanced",
    "hcr_class_weights_shape",
]

def load_config(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config {path} must contain a YAML mapping")
    required_sections = ("experiment", "dataset", "model", "client_training", "calibration", "output")
    for section in required_sections:
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Config {path} section '{section}' must be an indented YAML mapping")
    return config


def write_results_csv(rows: List[Dict[str, Any]], path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    extra_fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in RESULT_FIELDS and key not in extra_fields:
                extra_fields.append(key)
    fieldnames = RESULT_FIELDS + extra_fields
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            _finalize_result_row(row)
            writer.writerow({field: row.get(field, "") for field in fieldnames})
    return output_path


def _config_hash(config_path: str | Path | None) -> str:
    if config_path is None:
        return "unknown"
    path = Path(config_path)
    if not path.exists():
        return "unknown"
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


def _finalize_result_row(row: Dict[str, Any]) -> None:
    try:
        pre = float(row.get("hcr_pre_refinement_acc", float("nan")))
        post = float(row.get("hcr_post_refinement_acc", float("nan")))
        row["hcr_boundary_delta"] = float(post - pre)
    except Exception:
        row["hcr_boundary_delta"] = ""


def _resolve_path(path_value: str | Path | None) -> str | None:
    if path_value is None:
        return None
    path = Path(path_value)
    if not path.is_absolute():
        path = ROOT / path
    return str(path)


def _augmentation_config(config: Dict[str, Any]) -> Dict[str, Any]:
    client_cfg = config.get("client_training", {})
    enabled = bool(client_cfg.get("augmentation", False))
    return {
        "enabled": enabled,
        "random_horizontal_flip": float(client_cfg.get("random_horizontal_flip", 0.5 if enabled else 0.0)),
        "random_rotation": float(client_cfg.get("random_rotation", 10 if enabled else 0.0)),
        "random_crop_padding": int(client_cfg.get("random_crop_padding", 0)),
        "color_jitter": float(client_cfg.get("color_jitter", 0.0)),
        "random_affine": float(client_cfg.get("random_affine", 0.0)),
    }


def _make_model_fn(config: Dict[str, Any], dataset_name: str):
    info = get_dataset_info(dataset_name)
    model_cfg = config.get("model", {})
    num_classes = int(model_cfg.get("num_classes", info.num_classes))
    in_channels = int(model_cfg.get("in_channels", info.in_channels))
    dropout = float(model_cfg.get("dropout", 0.4))
    backbone = str(model_cfg.get("backbone", config.get("encoder", {}).get("backbone", "resnet18"))).lower()
    model_cls = ResNet34ForMedMNIST if backbone == "resnet34" else ResNet18ForMedMNIST

    def model_fn():
        return model_cls(num_classes=num_classes, in_channels=in_channels, dropout=dropout)

    return model_fn, num_classes


def _load_initial_state_if_configured(model: torch.nn.Module, config: Dict[str, Any], device: torch.device) -> Dict[str, torch.Tensor]:

    init_cfg = config.get("initialization", {}) if isinstance(config.get("initialization", {}), dict) else {}
    ckpt_value = init_cfg.get("checkpoint_path") or init_cfg.get("path")
    if ckpt_value:
        ckpt_path = Path(ckpt_value)
        if not ckpt_path.is_absolute():
            ckpt_path = ROOT / ckpt_path
        if not ckpt_path.exists():
            raise FileNotFoundError(f"initialization checkpoint not found: {ckpt_path}")
        payload = torch.load(str(ckpt_path), map_location="cpu")
        state = payload.get("state_dict", payload.get("model_state_dict", payload)) if isinstance(payload, dict) else payload
        # Strip common DataParallel / Lightning prefixes.
        cleaned = {}
        for key, value in state.items():
            new_key = str(key)
            for prefix in ("module.", "model."):
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
            cleaned[new_key] = value
        load_backbone_only = bool(init_cfg.get("load_backbone_only", False))
        reset_classifier = bool(init_cfg.get("reset_classifier", False))
        current = model.state_dict()
        compatible = {}
        skipped_shape = []
        for key, value in cleaned.items():
            if key not in current:
                continue
            if load_backbone_only and (key.lower().startswith("backbone.fc") or ".fc." in key.lower() or "classifier" in key.lower() or "head" in key.lower()):
                continue
            if torch.is_tensor(value) and tuple(value.shape) != tuple(current[key].shape):
                skipped_shape.append(key)
                continue
            compatible[key] = value
        missing, unexpected = model.load_state_dict(compatible, strict=False)
        if reset_classifier:
            # Keep the model's freshly initialized classifier.  This is important
            # when loading ImageNet or cross-dataset encoders with mismatched heads.
            pass
        print(
            "[HCR-OFL] loaded initialization checkpoint "
            f"{ckpt_path} (loaded={len(compatible)}, missing={len(missing)}, "
            f"unexpected={len(unexpected)}, skipped_shape={len(skipped_shape)})"
        )
    else:
        if bool(config.get("hybrid", {}).get("enabled", False)):
            print("[HCR-OFL] WARNING: no initialization.checkpoint_path configured; using random encoder.")
    model.to(device)
    model.eval()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _partition_train_indices(labels: np.ndarray, config: Dict[str, Any], seed: int):
    dataset_cfg = config.get("dataset", {})
    split_type = str(dataset_cfg.get("split_type", "label_skew"))
    num_clients = int(dataset_cfg.get("num_clients", 20))
    if split_type == "label_skew":
        alpha = float(dataset_cfg.get("alpha", 0.1))
        return dirichlet_label_partition(labels, num_clients=num_clients, alpha=alpha, seed=seed, return_stats=True, verbose=True)
    if split_type == "quantity_skew":
        alpha_q = float(dataset_cfg.get("alpha_q", dataset_cfg.get("alpha", 0.1)))
        return quantity_skew_partition(labels, num_clients=num_clients, alpha_q=alpha_q, seed=seed, return_stats=True, verbose=True)
    raise ValueError(f"Unsupported split_type for HCR-OFL: {split_type}")


def _split_calibration_indices(
    n: int,
    total_size: int,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    total = min(int(total_size), int(n))
    if total < 4:
        raise ValueError("Calibration split is too small; need at least 4 samples")
    indices = rng.permutation(n)[:total]
    train_n = max(1, int(round(total * float(train_ratio))))
    val_n = max(1, int(round(total * float(val_ratio))))
    if train_n + val_n > total:
        val_n = total - train_n
    if val_n <= 0:
        val_n = max(1, total - train_n)
        train_n = total - val_n
    return indices[:train_n], indices[train_n:train_n + val_n]


def _metric(metrics: Dict[str, Any], key: str, fallback: str | None = None) -> float:
    if key in metrics:
        return float(metrics[key])
    if fallback and fallback in metrics:
        return float(metrics[fallback])
    return float("nan")


def _make_result_row(
    config: Dict[str, Any],
    seed: int,
    pre_test: Dict[str, Any],
    post_test: Dict[str, Any],
    diagnostics: Dict[str, Any],
    metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    pre_hard = _metric(pre_test, "hard_score")
    post_hard = _metric(post_test, "hard_score")
    row = {
        "encoder_checkpoint": config.get("initialization", {}).get("checkpoint_path", ""),
        "encoder_mode": config.get("initialization", {}).get("encoder_mode", config.get("hybrid", {}).get("encoder_mode", "")),
        "clients": config["dataset"].get("num_clients", ""),
        "dataset": config["dataset"]["name"],
        "partition": config["dataset"].get("split_type", ""),
        "split_type": config["dataset"].get("split_type", ""),
        "alpha": config["dataset"].get("alpha", config["dataset"].get("alpha_q", "")),
        "seed": int(seed),
        "method": "HCR-OFL",
        "hcr_pre_refinement_acc": _metric(pre_test, "acc", "accuracy"),
        "hcr_pre_refinement_macro_f1": _metric(pre_test, "macro_f1"),
        "hcr_pre_refinement_macro_precision": _metric(pre_test, "macro_precision"),
        "hcr_pre_refinement_macro_recall": _metric(pre_test, "macro_recall"),
        "hcr_pre_refinement_balanced_acc": _metric(pre_test, "balanced_acc"),
        "hcr_pre_refinement_auc": _metric(pre_test, "auc"),
        "hcr_pre_refinement_nll": _metric(pre_test, "nll"),
        "hcr_pre_refinement_ece": _metric(pre_test, "ece"),
        "hcr_pre_refinement_hard_score": pre_hard,
        "hcr_post_refinement_acc": _metric(post_test, "acc", "accuracy"),
        "hcr_post_refinement_macro_f1": _metric(post_test, "macro_f1"),
        "hcr_post_refinement_macro_precision": _metric(post_test, "macro_precision"),
        "hcr_post_refinement_macro_recall": _metric(post_test, "macro_recall"),
        "hcr_post_refinement_balanced_acc": _metric(post_test, "balanced_acc"),
        "hcr_post_refinement_auc": _metric(post_test, "auc"),
        "hcr_post_refinement_nll": _metric(post_test, "nll"),
        "hcr_post_refinement_ece": _metric(post_test, "ece"),
        "hcr_post_refinement_hard_score": post_hard,
        "hcr_boundary_delta": "",
        "hcr_refinement_type": diagnostics.get("hcr_refinement_type", ""),
        "hcr_finalization": diagnostics.get("hcr_finalization", ""),
        "hcr_refinement_enabled": diagnostics.get("hcr_refinement_enabled", ""),
        "hcr_validation_selection_enabled": diagnostics.get("hcr_validation_selection_enabled", ""),
        "hcr_validation_selection_pass": diagnostics.get("hcr_validation_selection_pass", ""),
        "hcr_encoder_source": diagnostics.get("hcr_encoder_source", diagnostics.get("hybrid_encoder_source", "")),
        "hcr_boundary_object": diagnostics.get("hcr_boundary_object", diagnostics.get("hybrid_boundary_object", "")),
        "hcr_selected_boundary": diagnostics.get("hcr_selected_boundary", diagnostics.get("hybrid_selected_head", "")),
        "hcr_selection_mode": diagnostics.get("hcr_selection_mode", diagnostics.get("hybrid_selection_mode", "")),
        "hcr_candidate_grid": diagnostics.get("hcr_candidate_grid", diagnostics.get("hybrid_candidate_grid", "")),
        "hcr_pre_refinement_val_acc": diagnostics.get("hcr_pre_refinement_val_acc", diagnostics.get("hybrid_o4_val_acc", "")),
        "hcr_pre_refinement_val_hard_score": diagnostics.get("hcr_pre_refinement_val_hard_score", diagnostics.get("hybrid_o4_val_hard_score", "")),
        "hcr_post_refinement_val_acc": diagnostics.get("hcr_post_refinement_val_acc", diagnostics.get("hybrid_final_val_acc", "")),
        "hcr_post_refinement_val_hard_score": diagnostics.get("hcr_post_refinement_val_hard_score", diagnostics.get("hybrid_final_val_hard_score", "")),
        "hcr_total_count": diagnostics.get("hcr_total_count", diagnostics.get("hybrid_total_count", "")),
        "hcr_present_classes": diagnostics.get("hcr_present_classes", diagnostics.get("hybrid_present_classes", "")),
        "hcr_feature_dim": diagnostics.get("hcr_feature_dim", diagnostics.get("hybrid_feature_dim", "")),
        "hcr_cov_trace": diagnostics.get("hcr_cov_trace", diagnostics.get("hybrid_cov_trace", "")),
        "hcr_cov_diag_mean": diagnostics.get("hcr_cov_diag_mean", diagnostics.get("hybrid_cov_diag_mean", "")),
        "hcr_cov_mode_full": diagnostics.get("hcr_cov_mode_full", diagnostics.get("hybrid_cov_mode_full", "")),
        "hcr_algorithm": diagnostics.get("hcr_algorithm", ""),
        "hcr_feature_mode": diagnostics.get("hcr_feature_mode", ""),
        "hcr_l2_eps": diagnostics.get("hcr_l2_eps", ""),
        "hcr_statistical_object": diagnostics.get("hcr_statistical_object", ""),
        "hcr_covariance_type": diagnostics.get("hcr_covariance_type", ""),
        "hcr_cov_shrinkage": diagnostics.get("hcr_cov_shrinkage", ""),
        "hcr_operator_1_residual_to_statistical_recoverability": diagnostics.get("hcr_operator_1_residual_to_statistical_recoverability", ""),
        "hcr_operator_2_recoverability_weighted_statistics": diagnostics.get("hcr_operator_2_recoverability_weighted_statistics", ""),
        "hcr_operator_3_estimability_boundary_reconstruction": diagnostics.get("hcr_operator_3_estimability_boundary_reconstruction", ""),
        "hcr_boundary_stages": diagnostics.get("hcr_boundary_stages", ""),
        "hcr_virtual_refinement_pass": diagnostics.get("hcr_virtual_refinement_pass", ""),
        "hcr_calibration_refinement_pass": diagnostics.get("hcr_calibration_refinement_pass", ""),
        "hcr_residual_reliability_enabled": diagnostics.get("hcr_residual_reliability_enabled", ""),
        "hcr_residual_reliability_mode": diagnostics.get("hcr_residual_reliability_mode", ""),
        "hcr_residual_reliability_mean": diagnostics.get("hcr_residual_reliability_mean", ""),
        "hcr_residual_reliability_min": diagnostics.get("hcr_residual_reliability_min", ""),
        "hcr_residual_reliability_max": diagnostics.get("hcr_residual_reliability_max", ""),
        "hcr_residual_norm_mean": diagnostics.get("hcr_residual_norm_mean", ""),
        "hcr_residual_norm_median": diagnostics.get("hcr_residual_norm_median", ""),
        "hcr_residual_direction_mean": diagnostics.get("hcr_residual_direction_mean", ""),
        "hcr_residual_direction_min": diagnostics.get("hcr_residual_direction_min", ""),
        "hcr_residual_magnitude_stability_mean": diagnostics.get("hcr_residual_magnitude_stability_mean", ""),
        "hcr_calibration_reliability_mean": diagnostics.get("hcr_calibration_reliability_mean", ""),
        "hcr_calibration_reliability_min": diagnostics.get("hcr_calibration_reliability_min", ""),
        "hcr_calibration_reliability_max": diagnostics.get("hcr_calibration_reliability_max", ""),
        "hcr_weighted_stats_enabled": diagnostics.get("hcr_weighted_stats_enabled", ""),
        "hcr_effective_total_count": diagnostics.get("hcr_effective_total_count", ""),
        "hcr_raw_total_count": diagnostics.get("hcr_raw_total_count", ""),
        "hcr_effective_class_support_min": diagnostics.get("hcr_effective_class_support_min", ""),
        "hcr_effective_class_support_mean": diagnostics.get("hcr_effective_class_support_mean", ""),
        "hcr_class_outer_used": diagnostics.get("hcr_class_outer_used", ""),
        "hcr_class_weight_mean": diagnostics.get("hcr_class_weight_mean", ""),
        "hcr_class_weight_min": diagnostics.get("hcr_class_weight_min", ""),
        "hcr_class_weight_max": diagnostics.get("hcr_class_weight_max", ""),
        "hcr_cov_condition_number": diagnostics.get("hcr_cov_condition_number", ""),
        "hcr_prior_temperature": diagnostics.get("hcr_prior_temperature", ""),
        "hcr_prior_mode_balanced": diagnostics.get("hcr_prior_mode_balanced", ""),
        "hcr_class_weights_shape": diagnostics.get("hcr_class_weights_shape", ""),
    }
    if metadata:
        row.update(metadata)
    _finalize_result_row(row)
    return row


def run_experiment(config: Dict[str, Any], config_path: str | Path | None = None) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[HCR-OFL] device={device}")
    timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    run_id = f"{config.get('experiment', {}).get('name', 'hcr_ofl')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    metadata = {
        "run_id": run_id,
        "timestamp": timestamp,
        "config_path": str(config_path or ""),
        "config_hash": _config_hash(config_path),
        "code_version_or_git_head": _git_head(),
        "output_source": "hcr_main_results",
    }

    dataset_cfg = config.get("dataset", {})
    dataset_name = str(dataset_cfg.get("name", "pathmnist")).lower()
    train_dataset, val_dataset, test_dataset = load_dataset_splits(
        dataset_name,
        data_path=_resolve_path(dataset_cfg.get("data_path")),
        data_root=_resolve_path(dataset_cfg.get("data_root")) or str(ROOT / "data"),
        download=bool(dataset_cfg.get("download", False)),
        augmentation_config=_augmentation_config(config),
        source=dataset_cfg.get("source"),
        data_format=dataset_cfg.get("format"),
        archive_path=_resolve_path(dataset_cfg.get("archive_path")),
        extract_root=_resolve_path(dataset_cfg.get("extract_root")),
        image_size=dataset_cfg.get("image_size"),
    )
    print(f"[HCR-OFL] loaded {dataset_name}: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")

    model_fn, num_classes = _make_model_fn(config, dataset_name)
    client_cfg = config.get("client_training", {})
    cal_cfg = config.get("calibration", {})
    rows: List[Dict[str, Any]] = []

    for raw_seed in config.get("experiment", {}).get("seeds", [42]):
        seed = int(raw_seed)
        set_seed(seed)
        print(f"[HCR-OFL] seed={seed}")
        labels = np.asarray(train_dataset.labels).reshape(-1)
        client_indices, _stats = _partition_train_indices(labels, config, seed)

        clients = []
        for cid, indices in enumerate(client_indices):
            if len(indices) == 0:
                print(f"[HCR-OFL] skip empty client {cid}")
                continue
            clients.append(
                FLClient(
                    cid=cid,
                    model_fn=model_fn,
                    train_dataset=train_dataset,
                    indices=indices,
                    device=device,
                    batch_size=int(client_cfg.get("batch_size", 128)),
                    augmentation_config=_augmentation_config(config),
                    num_workers=int(client_cfg.get("num_workers", 0)),
                )
            )
        if not clients:
            raise RuntimeError("No non-empty clients were created")

        reference_model = model_fn().to(device)
        reference_state = _load_initial_state_if_configured(reference_model, config, device)
        use_hybrid = bool(config.get("hybrid", {}).get("enabled", False))
        if not use_hybrid:
            raise ValueError("HCR-OFL runner requires config.hybrid.enabled=true")
        skip_local_training = bool(client_cfg.get("skip_local_training", False))
        if use_hybrid and not bool(config.get("hybrid", {}).get("residual_enabled", False)):
            skip_local_training = bool(config.get("hybrid", {}).get("skip_local_training", True))

        client_states, metas = [], []
        if skip_local_training:
            print("[HCR-OFL] skip local model training; clients upload feature statistics only")
            metas = [dict(client.client_stats) for client in clients]
        else:
            for pos, client in enumerate(clients, start=1):
                print(f"[HCR-OFL] local train client {client.cid} ({pos}/{len(clients)}), n={client.client_stats['num_samples']}")
                state, meta = client.local_train(
                    reference_state,
                    epochs=int(client_cfg.get("local_epochs", 1)),
                    lr=float(client_cfg.get("lr", 1e-4)),
                    weight_decay=float(client_cfg.get("weight_decay", 1e-4)),
                    prox_mu=float(client_cfg.get("proximal_mu", 0.003)),
                    proximal_enabled=bool(client_cfg.get("proximal_enabled", True)),
                    optimizer_type=str(client_cfg.get("optimizer", "adamw")),
                    momentum=float(client_cfg.get("momentum", 0.9)),
                    label_smoothing=float(client_cfg.get("label_smoothing", 0.0)),
                )
                client_states.append(state)
                metas.append(meta)

        train_ratio = float(cal_cfg.get("train_ratio", cal_cfg.get("probe_train_ratio", 0.6)))
        val_ratio = float(cal_cfg.get("val_ratio", cal_cfg.get("probe_val_ratio", 0.4)))
        cal_train_idx, cal_val_idx = _split_calibration_indices(
            len(val_dataset),
            total_size=int(cal_cfg.get("total_size", 500)),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )
        calibration_train_dataset = Subset(val_dataset, cal_train_idx.tolist())
        calibration_val_dataset = Subset(val_dataset, cal_val_idx.tolist())
        print(
            "[HCR-OFL] calibration split: "
            f"train={len(calibration_train_dataset)}, val={len(calibration_val_dataset)}"
        )

        result = hcr_ofl_aggregate(
            model_fn=model_fn,
            reference_state=reference_state,
            clients=clients,
            client_states=client_states,
            metas=metas,
            calibration_train_dataset=calibration_train_dataset,
            calibration_val_dataset=calibration_val_dataset,
            eval_dataset=test_dataset,
            config=config,
            device=device,
            num_classes=num_classes,
        )

        pre_test = result.pre_eval_metrics
        post_test = result.final_eval_metrics
        if pre_test is None or post_test is None:
            pre_test = evaluate_model(
                result.pre_model,
                test_dataset,
                device=device,
                batch_size=int(cal_cfg.get("eval_batch_size", 256)),
                num_classes=num_classes,
            )
            post_test = evaluate_model(
                result.final_model,
                test_dataset,
                device=device,
                batch_size=int(cal_cfg.get("eval_batch_size", 256)),
                num_classes=num_classes,
            )
        rows.append(_make_result_row(config, seed, pre_test, post_test, result.diagnostics, metadata))

    output_cfg = config.get("output", {})
    if output_cfg.get("path"):
        output_path = ROOT / str(output_cfg["path"])
    elif bool(output_cfg.get("flat", False)):
        output_path = ROOT / output_cfg.get("dir", "outputs") / output_cfg.get("filename", "results_hcr.csv")
    else:
        output_root = ROOT / output_cfg.get("dir", "outputs/hcr")
        output_path = output_root / run_id / output_cfg.get("filename", "results_hcr.csv")
    return write_results_csv(rows, output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HCR-OFL one-shot aggregation runner.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    results_path = run_experiment(load_config(config_path), config_path)
    print(f"Wrote HCR-OFL results to {results_path}")


if __name__ == "__main__":
    main()
