"""HCR-OFL: Hybrid Communication-object Reconstruction for One-Shot FL.

This is the full HCR-OFL experimental framework, not a component portfolio.
It implements one unified algorithm with three operators:

1. Residual-to-statistical recoverability:
   client model residuals are not directly averaged into the global encoder;
   they estimate the trustworthiness of the client's statistical boundary object.
2. Recoverability-weighted statistical boundary object:
   class-conditional feature statistics are aggregated with residual-derived
   reliability weights rather than naive summation.
3. Estimability-aware boundary reconstruction:
   a shrinkage shared-covariance discriminant head is reconstructed, then
   refined sequentially by virtual representations and optional calibration
   under validation-based selection.

The method outputs one model, ``method = HCR-OFL``. It does not restore the old
parameter-fusion selector path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from src.hcr.feature_stats import (
    ClientFeatureStats,
    aggregate_feature_stats,
    build_lda_head_from_stats,
    compute_client_feature_stats,
    sample_synthetic_features,
    train_linear_head_on_features,
)
from src.hcr.metrics import evaluate_model
from src.hcr.selection import validation_selection_pass

StateDict = Dict[str, torch.Tensor]


@dataclass
class HCROFLResult:
    pre_model: torch.nn.Module
    final_model: torch.nn.Module
    pre_val_metrics: Dict[str, Any]
    final_val_metrics: Dict[str, Any]
    diagnostics: Dict[str, Any]
    pre_state: StateDict
    final_state: StateDict
    pre_eval_metrics: Optional[Dict[str, Any]] = None
    final_eval_metrics: Optional[Dict[str, Any]] = None
    metrics_row: Optional[Dict[str, Any]] = None


def _metric_value(metrics: Dict[str, Any], key: str) -> float:
    if key == "accuracy":
        key = "acc"
    try:
        return float(metrics.get(key, float("nan")))
    except Exception:
        return float("nan")


def _finite_tensor(value: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
    return torch.where(torch.isfinite(value), value, torch.full_like(value, float(fill)))


def _is_head_key(name: str) -> bool:
    low = name.lower()
    return low.startswith("backbone.fc") or ".fc." in low or "classifier" in low or "head" in low


def _load_model(model_fn, state: StateDict, device) -> torch.nn.Module:
    model = model_fn().to(device)
    model.load_state_dict({k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in state.items()}, strict=True)
    model.eval()
    return model


def _head_keys_from_model(model: torch.nn.Module) -> Tuple[str, str]:
    state = model.state_dict()
    candidates = [
        ("backbone.fc.weight", "backbone.fc.bias"),
        ("classifier.weight", "classifier.bias"),
        ("head.weight", "head.bias"),
    ]
    for weight_key, bias_key in candidates:
        if weight_key in state and bias_key in state:
            return weight_key, bias_key
    linear_names = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            linear_names.append(name)
    if not linear_names:
        raise ValueError("No Linear classifier head found for HCR-OFL")
    name = linear_names[-1]
    return f"{name}.weight", f"{name}.bias"


def _state_with_head(state: StateDict, weight_key: str, bias_key: str, weight: torch.Tensor, bias: torch.Tensor) -> StateDict:
    out: StateDict = {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in state.items()}
    out[weight_key] = weight.detach().cpu().clone().to(dtype=out[weight_key].dtype)
    out[bias_key] = bias.detach().cpu().clone().to(dtype=out[bias_key].dtype)
    return out


def _safe_client_sample_counts(metas: Optional[List[Dict[str, Any]]], n_clients: int) -> torch.Tensor:
    vals: List[float] = []
    for idx in range(n_clients):
        meta = metas[idx] if metas is not None and idx < len(metas) and isinstance(metas[idx], dict) else {}
        vals.append(float(meta.get("num_samples", meta.get("n", 1.0))))
    out = torch.as_tensor(vals, dtype=torch.float64)
    out = torch.where(torch.isfinite(out), out, torch.ones_like(out)).clamp_min(1.0)
    return out


def _client_calibration_scores(
    *,
    model_fn,
    client_states: List[StateDict],
    calibration_dataset,
    device,
    batch_size: int,
    num_classes: int,
) -> torch.Tensor:
    scores: List[float] = []
    for state in client_states:
        try:
            model = _load_model(model_fn, state, device)
            metrics = evaluate_model(model, calibration_dataset, device=device, batch_size=batch_size, num_classes=num_classes)
            scores.append(max(float(metrics.get("hard_score", metrics.get("acc", 0.0))), 1e-6))
        except Exception:
            scores.append(1e-6)
    out = torch.as_tensor(scores, dtype=torch.float64)
    out = torch.where(torch.isfinite(out), out, torch.full_like(out, 1e-6)).clamp_min(1e-6)
    return out


def _compute_residual_recoverability(
    *,
    model_fn,
    reference_state: StateDict,
    client_states: Optional[List[StateDict]],
    metas: Optional[List[Dict[str, Any]]],
    client_stats: List[ClientFeatureStats],
    calibration_val_dataset,
    config: Dict[str, Any],
    device,
    num_classes: int,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Operator 1: map client residual object to statistical reliability."""
    hybrid_cfg = config.get("hybrid", {})
    eps = float(hybrid_cfg.get("recoverability_eps", 1e-12))
    n_clients = len(client_stats)
    counts = torch.stack([item.counts.double() for item in client_stats], dim=0)
    samples = _safe_client_sample_counts(metas, n_clients)

    # If no residuals are available, the method degrades to sample/support
    # weighting but reports that residual recoverability is inactive.
    if not client_states or len(client_states) != n_clients:
        client_rel = torch.ones(n_clients, dtype=torch.float64)
        class_weights = client_rel.reshape(n_clients, 1).repeat(1, int(num_classes))
        diag = {
            "hcr_residual_reliability_enabled": False,
            "hcr_residual_reliability_mode": "missing_residual_fallback",
            "hcr_residual_reliability_mean": 1.0,
            "hcr_residual_reliability_min": 1.0,
            "hcr_residual_reliability_max": 1.0,
            "hcr_residual_direction_mean": 1.0,
            "hcr_residual_magnitude_stability_mean": 1.0,
            "hcr_calibration_reliability_mean": "",
        }
        return client_rel, class_weights, diag

    scope = str(hybrid_cfg.get("residual_scope", "backbone")).lower()
    keys: List[str] = []
    for key, ref in reference_state.items():
        if not torch.is_tensor(ref) or not ref.dtype.is_floating_point:
            continue
        if scope in {"backbone", "encoder"} and _is_head_key(key):
            continue
        if all(key in st and torch.is_tensor(st[key]) and st[key].shape == ref.shape for st in client_states):
            keys.append(key)
    if not keys:
        client_rel = torch.ones(n_clients, dtype=torch.float64)
        class_weights = client_rel.reshape(n_clients, 1).repeat(1, int(num_classes))
        return client_rel, class_weights, {"hcr_residual_reliability_enabled": False, "hcr_residual_reliability_mode": "no_valid_residual_keys"}

    mean_delta: Dict[str, torch.Tensor] = {}
    for key in keys:
        ref = reference_state[key].detach().cpu().double()
        acc = torch.zeros_like(ref)
        for st in client_states:
            acc += st[key].detach().cpu().double() - ref
        mean_delta[key] = acc / float(n_clients)

    mean_norm_sq = torch.zeros((), dtype=torch.float64)
    for delta in mean_delta.values():
        mean_norm_sq += torch.sum(delta * delta)
    mean_norm = torch.sqrt(mean_norm_sq.clamp_min(eps))

    norms, dots = [], []
    for st in client_states:
        norm_sq = torch.zeros((), dtype=torch.float64)
        dot = torch.zeros((), dtype=torch.float64)
        for key in keys:
            ref = reference_state[key].detach().cpu().double()
            delta = st[key].detach().cpu().double() - ref
            norm_sq += torch.sum(delta * delta)
            dot += torch.sum(delta * mean_delta[key])
        norm = torch.sqrt(norm_sq.clamp_min(eps))
        norms.append(norm)
        dots.append(dot)
    norms_t = torch.stack(norms).clamp_min(eps)
    dots_t = torch.stack(dots)
    direction = (dots_t / (norms_t * mean_norm.clamp_min(eps))).clamp(min=0.0, max=1.0)
    median_norm = torch.median(norms_t).clamp_min(eps)
    magnitude = torch.exp(-torch.abs(torch.log((norms_t + eps) / (median_norm + eps))))

    sample_component = (samples / samples.double().mean().clamp_min(eps)).clamp_min(eps)
    raw = torch.ones(n_clients, dtype=torch.float64)
    raw = raw * sample_component.pow(float(hybrid_cfg.get("recoverability_sample_power", 0.5)))
    raw = raw * (direction + eps).pow(float(hybrid_cfg.get("recoverability_direction_power", 1.0)))
    raw = raw * (magnitude + eps).pow(float(hybrid_cfg.get("recoverability_magnitude_power", 1.0)))

    cal_scores = None
    if bool(hybrid_cfg.get("recoverability_use_calibration", True)) and calibration_val_dataset is not None:
        cal_scores = _client_calibration_scores(
            model_fn=model_fn,
            client_states=client_states,
            calibration_dataset=calibration_val_dataset,
            device=device,
            batch_size=int(config.get("calibration", {}).get("eval_batch_size", 256)),
            num_classes=int(num_classes),
        )
        cal_component = (cal_scores / cal_scores.mean().clamp_min(eps)).clamp_min(eps)
        raw = raw * cal_component.pow(float(hybrid_cfg.get("recoverability_calibration_power", 0.5)))

    raw = _finite_tensor(raw.double(), fill=eps).clamp_min(eps)
    rel = raw / raw.mean().clamp_min(eps)
    rel = rel.clamp(
        min=float(hybrid_cfg.get("recoverability_min", 0.05)),
        max=float(hybrid_cfg.get("recoverability_max", 5.0)),
    )
    rel = rel / rel.mean().clamp_min(eps)

    class_support_power = float(hybrid_cfg.get("class_support_power", 0.25))
    if abs(class_support_power) > 0:
        positive = torch.where(counts > 0, counts, torch.full_like(counts, float("nan")))
        class_ref = torch.nanmean(positive, dim=0)
        class_ref = torch.where(torch.isfinite(class_ref), class_ref, torch.ones_like(class_ref)).clamp_min(1.0)
        support = ((counts + eps) / class_ref.reshape(1, -1)).clamp_min(eps).pow(class_support_power)
        support = support.clamp(
            min=float(hybrid_cfg.get("class_support_min", 0.25)),
            max=float(hybrid_cfg.get("class_support_max", 4.0)),
        )
    else:
        support = torch.ones_like(counts)
    class_weights = rel.reshape(n_clients, 1) * support
    class_weights = _finite_tensor(class_weights.double(), fill=0.0).clamp_min(0.0)

    diag = {
        "hcr_residual_reliability_enabled": True,
        "hcr_residual_reliability_mode": "residual_to_statistical_trust",
        "hcr_residual_scope_backbone": 1.0 if scope in {"backbone", "encoder"} else 0.0,
        "hcr_residual_keys": float(len(keys)),
        "hcr_residual_reliability_mean": float(rel.mean().item()),
        "hcr_residual_reliability_min": float(rel.min().item()),
        "hcr_residual_reliability_max": float(rel.max().item()),
        "hcr_residual_norm_mean": float(norms_t.mean().item()),
        "hcr_residual_norm_median": float(median_norm.item()),
        "hcr_residual_direction_mean": float(direction.mean().item()),
        "hcr_residual_direction_min": float(direction.min().item()),
        "hcr_residual_magnitude_stability_mean": float(magnitude.mean().item()),
        "hcr_class_support_power": float(class_support_power),
    }
    if cal_scores is not None:
        diag.update({
            "hcr_calibration_reliability_mean": float(cal_scores.mean().item()),
            "hcr_calibration_reliability_min": float(cal_scores.min().item()),
            "hcr_calibration_reliability_max": float(cal_scores.max().item()),
        })
    else:
        diag["hcr_calibration_reliability_mean"] = ""
    return rel.float(), class_weights.float(), diag


def _stage_validation_selection(pre: Dict[str, Any], post: Dict[str, Any], cfg: Dict[str, Any]) -> bool:
    if not bool(cfg.get("refinement_validation_selection_enabled", True)):
        return True
    return validation_selection_pass(
        pre,
        post,
        tau=float(cfg.get("validation_tau", 0.0)),
        acc_tau=float(cfg.get("validation_acc_tau", 0.0)),
        macro_f1_tau=float(cfg.get("validation_macro_f1_tau", 0.0)),
        balanced_acc_tau=float(cfg.get("validation_balanced_acc_tau", 0.0)),
        nll_epsilon=float(cfg.get("validation_nll_epsilon", 0.05)),
        ece_zeta=float(cfg.get("validation_ece_zeta", 0.05)),
        use_ece=bool(cfg.get("use_ece_gate", False)),
    )


def hcr_ofl_aggregate(
    *,
    model_fn,
    reference_state: StateDict,
    clients: Optional[List[Any]] = None,
    client_datasets: Optional[List[Any]] = None,
    client_states: Optional[List[StateDict]] = None,
    metas: Optional[List[Dict[str, Any]]] = None,
    calibration_train_dataset=None,
    calibration_val_dataset=None,
    eval_dataset=None,
    config: Dict[str, Any],
    device=None,
    num_classes: int | None = None,
) -> HCROFLResult:
    """Run full HCR-OFL with the three-operator construction."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    hybrid_cfg = config.get("hybrid", {})
    cal_cfg = config.get("calibration", {})
    if num_classes is None:
        num_classes = int(config.get("model", {}).get("num_classes", 0))
    if int(num_classes) <= 1:
        raise ValueError("num_classes must be provided for HCR-OFL")
    if calibration_train_dataset is None or calibration_val_dataset is None:
        raise ValueError("calibration_train_dataset and calibration_val_dataset are required")

    if client_datasets is None:
        if clients is None:
            raise ValueError("HCR-OFL requires clients or client_datasets")
        client_datasets = [client.client_dataset for client in clients]
    if not client_datasets:
        raise ValueError("HCR-OFL requires at least one client dataset")

    eval_batch_size = int(cal_cfg.get("eval_batch_size", 256))
    stats_batch_size = int(hybrid_cfg.get("stats_batch_size", eval_batch_size))
    num_workers = int(hybrid_cfg.get("num_workers", 0))
    feature_mode = str(hybrid_cfg.get("feature_mode", config.get("hcr", {}).get("feature_mode", "raw"))).lower()
    l2_eps = float(hybrid_cfg.get("l2_eps", config.get("hcr", {}).get("l2_eps", 1e-12)))
    refinement_enabled = bool(hybrid_cfg.get("refinement_enabled", True))
    validation_selection_enabled = bool(hybrid_cfg.get("refinement_validation_selection_enabled", True))
    weighted_stats_enabled = bool(hybrid_cfg.get("weighted_stats_enabled", hybrid_cfg.get("residual_enabled", True)))
    encoder_state = {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in reference_state.items()}
    encoder_model = _load_model(model_fn, encoder_state, device)
    weight_key, bias_key = _head_keys_from_model(encoder_model)

    # Operator 2 upload simulation: each client computes canonical feature stats.
    compute_class_outer = bool(hybrid_cfg.get("compute_class_outer", True))
    client_stats: List[ClientFeatureStats] = []
    for cid, dataset in enumerate(client_datasets):
        item = compute_client_feature_stats(
            model=encoder_model,
            dataset_or_loader=dataset,
            cid=cid,
            num_classes=int(num_classes),
            device=device,
            batch_size=stats_batch_size,
            num_workers=num_workers,
            compute_class_outer=compute_class_outer,
            feature_mode=feature_mode,
            l2_eps=l2_eps,
        )
        client_stats.append(item)

    # Operator 1: residual object -> statistical recoverability weights.
    if weighted_stats_enabled:
        client_rel, class_weights, rel_diag = _compute_residual_recoverability(
            model_fn=model_fn,
            reference_state=reference_state,
            client_states=client_states,
            metas=metas,
            client_stats=client_stats,
            calibration_val_dataset=calibration_val_dataset,
            config=config,
            device=device,
            num_classes=int(num_classes),
        )
        class_weights_for_stats = class_weights
        client_weights_for_stats = client_rel
    else:
        n_clients = len(client_stats)
        client_rel = torch.ones(n_clients, dtype=torch.float32)
        class_weights = torch.ones(n_clients, int(num_classes), dtype=torch.float32)
        class_weights_for_stats = None
        client_weights_for_stats = None
        disabled_mode = str(hybrid_cfg.get("residual_reliability_mode", "disabled_main_protocol"))
        rel_diag = {
            "hcr_residual_reliability_enabled": False,
            "hcr_residual_reliability_mode": disabled_mode,
            "hcr_residual_reliability_mean": 1.0,
            "hcr_residual_reliability_min": 1.0,
            "hcr_residual_reliability_max": 1.0,
            "hcr_residual_direction_mean": "",
            "hcr_residual_magnitude_stability_mean": "",
            "hcr_calibration_reliability_mean": "",
        }

    # Operator 2: recoverability-weighted communication-object aggregation.
    stats = aggregate_feature_stats(
        client_stats,
        num_classes=int(num_classes),
        covariance_shrinkage=float(hybrid_cfg.get("covariance_shrinkage", 0.1)),
        ridge=float(hybrid_cfg.get("covariance_ridge", 1e-3)),
        class_weights=class_weights_for_stats,
        client_weights=client_weights_for_stats,
    )

    # Operator 3: estimability-aware shared-covariance boundary reconstruction.
    lda_w, lda_b, stat_diag = build_lda_head_from_stats(
        stats,
        covariance_mode=str(hybrid_cfg.get("covariance_mode", "diag")),
        ridge=float(hybrid_cfg.get("covariance_ridge", 1e-3)),
        prior_temperature=float(hybrid_cfg.get("prior_temperature", 1.0)),
        prior_mode=str(hybrid_cfg.get("prior_mode", "empirical")),
        max_condition=float(hybrid_cfg.get("covariance_max_condition", 1e5)),
    )
    lda_state = _state_with_head(encoder_state, weight_key, bias_key, lda_w, lda_b)
    lda_model = _load_model(model_fn, lda_state, device)
    lda_val = evaluate_model(lda_model, calibration_val_dataset, device=device, batch_size=eval_batch_size, num_classes=int(num_classes))

    current_state = lda_state
    current_model = lda_model
    current_val = lda_val
    current_weight, current_bias = lda_w, lda_b
    base_stage = "l2_o4_lda" if feature_mode == "l2" else "o4_lda"
    stages: List[str] = [base_stage]
    virtual_pass = ""
    calibration_pass = ""

    if refinement_enabled and bool(hybrid_cfg.get("virtual_head_enabled", True)):
        synth = sample_synthetic_features(
            stats,
            per_class=int(hybrid_cfg.get("synthetic_per_class", 256)),
            covariance_mode=str(hybrid_cfg.get("synthetic_covariance_mode", hybrid_cfg.get("covariance_mode", "diag"))),
            seed=int(config.get("experiment", {}).get("synthetic_seed", 42)),
            ridge=float(hybrid_cfg.get("covariance_ridge", 1e-3)),
            covariance_scale=float(hybrid_cfg.get("synthetic_covariance_scale", 1.0)),
        )
        virt_w, virt_b = train_linear_head_on_features(
            initial_weight=current_weight,
            initial_bias=current_bias,
            feature_dataset=synth,
            epochs=int(hybrid_cfg.get("virtual_head_epochs", 100)),
            batch_size=int(hybrid_cfg.get("virtual_batch_size", 256)),
            lr=float(hybrid_cfg.get("virtual_lr", 1e-3)),
            weight_decay=float(hybrid_cfg.get("virtual_weight_decay", 1e-4)),
            l2_to_init=float(hybrid_cfg.get("virtual_l2_to_boundary", hybrid_cfg.get("virtual_l2_to_lda", 1e-3))),
            label_smoothing=float(hybrid_cfg.get("virtual_label_smoothing", 0.0)),
            device=device,
        )
        virt_state = _state_with_head(encoder_state, weight_key, bias_key, virt_w, virt_b)
        virt_model = _load_model(model_fn, virt_state, device)
        virt_val = evaluate_model(virt_model, calibration_val_dataset, device=device, batch_size=eval_batch_size, num_classes=int(num_classes))
        passed = _stage_validation_selection(current_val, virt_val, hybrid_cfg)
        virtual_pass = bool(passed)
        if passed:
            current_state, current_model, current_val = virt_state, virt_model, virt_val
            current_weight, current_bias = virt_w, virt_b
            stages.append("virtual_representation_refinement")
        else:
            stages.append("virtual_refinement_rejected")

    if refinement_enabled and bool(hybrid_cfg.get("calibration_head_enabled", True)):
        from src.hcr.boundary_reconstruction import train_shrinkage_head

        cal_head_model = train_shrinkage_head(
            current_model,
            calibration_train_dataset,
            device=device,
            batch_size=int(cal_cfg.get("batch_size", 128)),
            epochs=int(hybrid_cfg.get("calibration_head_epochs", cal_cfg.get("head_recovery_epochs", 20))),
            lr=float(hybrid_cfg.get("calibration_head_lr", cal_cfg.get("lr", 1e-3))),
            weight_decay=float(hybrid_cfg.get("calibration_head_weight_decay", cal_cfg.get("weight_decay", 1e-4))),
            shrinkage_alpha=float(hybrid_cfg.get("calibration_l2_to_boundary", hybrid_cfg.get("calibration_l2_to_lda", 1e-3))),
            label_smoothing=float(cal_cfg.get("label_smoothing", 0.0)),
            class_balanced_sampling=bool(cal_cfg.get("class_balanced_sampling", True)),
        )
        cal_state = {k: v.detach().cpu().clone() for k, v in cal_head_model.state_dict().items()}
        cal_val = evaluate_model(cal_head_model, calibration_val_dataset, device=device, batch_size=eval_batch_size, num_classes=int(num_classes))
        passed = _stage_validation_selection(current_val, cal_val, hybrid_cfg)
        calibration_pass = bool(passed)
        if passed:
            current_state, current_model, current_val = cal_state, cal_head_model, cal_val
            stages.append("calibration_shrinkage_refinement")
        else:
            stages.append("calibration_refinement_rejected")

    pre_eval = final_eval = None
    if eval_dataset is not None:
        pre_eval = evaluate_model(lda_model, eval_dataset, device=device, batch_size=eval_batch_size, num_classes=int(num_classes))
        final_eval = evaluate_model(current_model, eval_dataset, device=device, batch_size=eval_batch_size, num_classes=int(num_classes))

    diagnostics: Dict[str, Any] = {
        "method": "HCR-OFL",
        "hybrid_enabled": True,
        "hybrid_encoder_source": str(hybrid_cfg.get("encoder_source", "reference")),
        "hybrid_boundary_object": "O4_shared_covariance",
        "hybrid_selected_head": stages[-1],
        "hybrid_selection_mode": "disabled" if not refinement_enabled else "validation_based_sequential_refinement",
        "hybrid_candidate_grid": ">".join(stages),
        "hybrid_o4_val_acc": _metric_value(lda_val, "acc"),
        "hybrid_o4_val_hard_score": _metric_value(lda_val, "hard_score"),
        "hybrid_final_val_acc": _metric_value(current_val, "acc"),
        "hybrid_final_val_hard_score": _metric_value(current_val, "hard_score"),
        "hcr_encoder_source": str(hybrid_cfg.get("encoder_source", "reference")),
        "hcr_boundary_object": "O4_shared_covariance",
        "hcr_selected_boundary": stages[-1],
        "hcr_selection_mode": "disabled" if not refinement_enabled else "validation_based_sequential_refinement",
        "hcr_candidate_grid": ">".join(stages),
        "hcr_pre_refinement_val_acc": _metric_value(lda_val, "acc"),
        "hcr_pre_refinement_val_hard_score": _metric_value(lda_val, "hard_score"),
        "hcr_post_refinement_val_acc": _metric_value(current_val, "acc"),
        "hcr_post_refinement_val_hard_score": _metric_value(current_val, "hard_score"),
        "hcr_refinement_enabled": bool(refinement_enabled),
        "hcr_refinement_type": "disabled" if not refinement_enabled else stages[-1],
        "hcr_finalization": "l2_o4_pre_refinement" if (not refinement_enabled and feature_mode == "l2") else ("hcr_" + stages[-1]),
        "hcr_validation_selection_enabled": bool(validation_selection_enabled and refinement_enabled),
        "hcr_validation_selection_pass": False if not refinement_enabled else (True if stages[-1] == base_stage else not stages[-1].endswith("rejected")),
        "hcr_algorithm": str(hybrid_cfg.get("algorithm", "l2_o4_lda" if feature_mode == "l2" else "o4_lda")),
        "hcr_feature_mode": feature_mode,
        "hcr_l2_eps": float(l2_eps),
        "hcr_statistical_object": str(hybrid_cfg.get("statistical_object", "O4")),
        "hcr_covariance_type": str(hybrid_cfg.get("covariance_type", "shared")),
        "hcr_cov_shrinkage": float(hybrid_cfg.get("covariance_shrinkage", 0.1)),
        "hcr_prior_temperature": float(hybrid_cfg.get("prior_temperature", 1.0)),
        "hcr_operator_1_residual_to_statistical_recoverability": bool(weighted_stats_enabled),
        "hcr_operator_2_recoverability_weighted_statistics": bool(weighted_stats_enabled),
        "hcr_operator_3_estimability_boundary_reconstruction": True,
        "hcr_boundary_stages": ">".join(stages),
        "hcr_virtual_refinement_pass": virtual_pass,
        "hcr_calibration_refinement_pass": calibration_pass,
        "hcr_class_weights_shape": f"{tuple(class_weights.shape)}",
    }
    diagnostics.update(rel_diag)
    diagnostics.update(stat_diag)

    return HCROFLResult(
        pre_model=lda_model,
        final_model=current_model,
        pre_val_metrics=lda_val,
        final_val_metrics=current_val,
        diagnostics=diagnostics,
        pre_state=lda_state,
        final_state=current_state,
        pre_eval_metrics=pre_eval,
        final_eval_metrics=final_eval,
        metrics_row=None,
    )
