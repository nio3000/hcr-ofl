"""Communication-object statistics for HCR-OFL.

HCR-OFL uses two uploaded objects in a strict one-shot simulation:

1. model residual object, used on the server to estimate client/statistical
   recoverability;
2. class-conditional feature-statistics object, used to reconstruct a stable
   decision boundary.

This module implements the second object and its recoverability-weighted
aggregation.  Each client computes features with the shared canonical encoder
and uploads class counts, class sums and class-wise second moments.  The server
can then construct an O4-style shared covariance boundary, but with weights
provided by the residual recoverability operator rather than naive summation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class ClientFeatureStats:
    """Per-client class-conditional feature statistics.

    counts/sums/class_outer_sum form the statistical boundary object.  The
    pooled outer_sum field is retained for backward compatibility and as a
    fallback when class-wise outer moments are disabled.
    """

    cid: int
    num_samples: int
    counts: torch.Tensor  # [C]
    sums: torch.Tensor  # [C, D]
    outer_sum: torch.Tensor  # [D, D]
    class_outer_sum: Optional[torch.Tensor] = None  # [C, D, D]


@dataclass
class AggregatedFeatureStats:
    """Recoverability-weighted O4 statistics on the server."""

    counts: torch.Tensor  # [C], effective weighted support
    means: torch.Tensor  # [C, D]
    pooled_cov: torch.Tensor  # [D, D]
    diag_var: torch.Tensor  # [D]
    priors: torch.Tensor  # [C]
    total_count: int
    feature_dim: int
    present_classes: int
    raw_total_count: int = 0
    diagnostics: Dict[str, float] = field(default_factory=dict)


@torch.no_grad()
def extract_features_and_labels(
    model: nn.Module,
    dataset_or_loader,
    *,
    device=None,
    batch_size: int = 256,
    num_workers: int = 0,
    feature_mode: str = "raw",
    l2_eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen canonical encoder features and labels."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    loader = dataset_or_loader if isinstance(dataset_or_loader, DataLoader) else DataLoader(
        dataset_or_loader,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=(device.type == "cuda"),
    )
    model = model.to(device)
    model.eval()
    if not hasattr(model, "forward_features"):
        raise AttributeError("HCR-OFL requires model.forward_features(x)")
    feats: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        z = model.forward_features(x, apply_dropout=False)
        if str(feature_mode).lower() == "l2":
            z = torch.nn.functional.normalize(z, p=2, dim=1, eps=float(l2_eps))
        feats.append(z.detach().cpu().float())
        labels.append(torch.as_tensor(y).reshape(-1).detach().cpu().long())
    if not feats:
        raise ValueError("empty dataset/loader while extracting features")
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def compute_client_feature_stats(
    *,
    model: nn.Module,
    dataset_or_loader,
    cid: int,
    num_classes: int,
    device=None,
    batch_size: int = 256,
    num_workers: int = 0,
    compute_class_outer: bool = True,
    feature_mode: str = "raw",
    l2_eps: float = 1e-12,
) -> ClientFeatureStats:
    """Compute one client's statistical boundary object.

    The complete HCR-OFL object contains class-wise second moments so that
    recoverability weights may be applied per class when estimating the shared
    covariance.  For memory-constrained runs, ``compute_class_outer=False``
    falls back to a pooled second moment with client-level weighting.
    """
    features, labels = extract_features_and_labels(
        model,
        dataset_or_loader,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        feature_mode=feature_mode,
        l2_eps=float(l2_eps),
    )
    if features.ndim != 2:
        raise ValueError(f"features must be [N,D], got {tuple(features.shape)}")
    n, dim = int(features.shape[0]), int(features.shape[1])
    cnum = int(num_classes)
    counts = torch.zeros(cnum, dtype=torch.float64)
    sums = torch.zeros(cnum, dim, dtype=torch.float64)
    outer = torch.zeros(dim, dim, dtype=torch.float64)
    class_outer = torch.zeros(cnum, dim, dim, dtype=torch.float64) if bool(compute_class_outer) else None
    features64 = features.double()
    labels = labels.reshape(-1).long()
    outer += features64.T @ features64
    for c in range(cnum):
        mask = labels == c
        if bool(mask.any()):
            zc = features64[mask]
            counts[c] = float(zc.shape[0])
            sums[c] = zc.sum(dim=0)
            if class_outer is not None:
                class_outer[c] = zc.T @ zc
    return ClientFeatureStats(
        cid=int(cid),
        num_samples=n,
        counts=counts.float(),
        sums=sums.float(),
        outer_sum=outer.float(),
        class_outer_sum=class_outer.float() if class_outer is not None else None,
    )


def _safe_weight_tensor(value: Optional[torch.Tensor], shape: Tuple[int, ...], *, fill: float = 1.0) -> torch.Tensor:
    if value is None:
        return torch.full(shape, float(fill), dtype=torch.float64)
    out = torch.as_tensor(value, dtype=torch.float64).clone()
    if tuple(out.shape) != tuple(shape):
        raise ValueError(f"weight shape mismatch: got {tuple(out.shape)}, expected {tuple(shape)}")
    out = torch.where(torch.isfinite(out), out, torch.zeros_like(out))
    return out.clamp_min(0.0)


def aggregate_feature_stats(
    client_stats: Iterable[ClientFeatureStats],
    *,
    num_classes: int,
    covariance_shrinkage: float = 0.1,
    ridge: float = 1e-3,
    class_weights: Optional[torch.Tensor] = None,
    client_weights: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> AggregatedFeatureStats:
    """Aggregate client statistics into recoverability-weighted O4 geometry.

    Args:
        class_weights: Optional [K,C] recoverability weights.  These are not a
            selector; they implement the HCR-OFL residual-to-statistical trust
            operator by weighting each client's class-conditional object.
        client_weights: Optional [K] fallback weights for pooled outer moments.
    """
    stats = list(client_stats)
    if not stats:
        raise ValueError("client_stats must be non-empty")
    k_num = len(stats)
    c_num = int(num_classes)
    dim = int(stats[0].sums.shape[1])
    cw = _safe_weight_tensor(class_weights, (k_num, c_num), fill=1.0)
    gw = _safe_weight_tensor(client_weights, (k_num,), fill=1.0)
    if float(gw.sum().item()) <= 0:
        gw = torch.ones_like(gw)
    raw_counts = torch.zeros(c_num, dtype=torch.float64)
    counts = torch.zeros(c_num, dtype=torch.float64)
    sums = torch.zeros(c_num, dim, dtype=torch.float64)
    outer_by_class = torch.zeros(c_num, dim, dim, dtype=torch.float64)
    pooled_outer = torch.zeros(dim, dim, dtype=torch.float64)
    has_class_outer = True

    for idx, item in enumerate(stats):
        item_counts = item.counts.double()
        item_sums = item.sums.double()
        raw_counts += item_counts
        counts += cw[idx] * item_counts
        sums += cw[idx].reshape(c_num, 1) * item_sums
        if item.class_outer_sum is None:
            has_class_outer = False
            pooled_outer += gw[idx] * item.outer_sum.double()
        else:
            outer_by_class += cw[idx].reshape(c_num, 1, 1) * item.class_outer_sum.double()
            pooled_outer += gw[idx] * item.outer_sum.double()

    total_eff = float(counts.sum().item())
    if total_eff <= 0:
        raise ValueError("aggregated feature stats have zero effective total count")
    means = torch.zeros_like(sums)
    for c in range(c_num):
        if float(counts[c].item()) > 0:
            means[c] = sums[c] / counts[c].clamp_min(eps)

    present_classes = int((counts > 0).sum().item())
    scatter = torch.zeros(dim, dim, dtype=torch.float64)
    if has_class_outer:
        for c in range(c_num):
            if float(counts[c].item()) > 0:
                mu = means[c].reshape(dim, 1)
                scatter += outer_by_class[c] - counts[c] * (mu @ mu.T)
    else:
        # Backward-compatible fallback: only client-level reliability can be
        # applied to the pooled second moment.  Class-wise counts/sums remain
        # weighted, so diagnostics mark this as an approximate covariance path.
        scatter = pooled_outer.clone()
        for c in range(c_num):
            if float(counts[c].item()) > 0:
                mu = means[c].reshape(dim, 1)
                scatter -= counts[c] * (mu @ mu.T)

    denom = max(total_eff - float(present_classes), 1.0)
    cov = scatter / denom
    cov = 0.5 * (cov + cov.T)
    diag_vals = torch.diag(cov).clamp_min(float(ridge))
    diag = torch.diag(diag_vals)
    shrink = min(max(float(covariance_shrinkage), 0.0), 1.0)
    cov = (1.0 - shrink) * cov + shrink * diag
    cov = cov + float(ridge) * torch.eye(dim, dtype=cov.dtype)
    diag_var = torch.diag(cov).clamp_min(float(ridge))
    priors = (counts / counts.sum().clamp_min(eps)).clamp_min(eps)
    priors = priors / priors.sum().clamp_min(eps)
    diagnostics = {
        "hcr_weighted_stats_enabled": 1.0 if class_weights is not None else 0.0,
        "hcr_effective_total_count": float(total_eff),
        "hcr_raw_total_count": float(raw_counts.sum().item()),
        "hcr_effective_class_support_min": float(counts[counts > 0].min().item()) if bool((counts > 0).any()) else 0.0,
        "hcr_effective_class_support_mean": float(counts[counts > 0].mean().item()) if bool((counts > 0).any()) else 0.0,
        "hcr_class_outer_used": 1.0 if has_class_outer else 0.0,
        "hcr_class_weight_mean": float(cw.mean().item()),
        "hcr_class_weight_min": float(cw.min().item()),
        "hcr_class_weight_max": float(cw.max().item()),
    }
    return AggregatedFeatureStats(
        counts=counts.float(),
        means=means.float(),
        pooled_cov=cov.float(),
        diag_var=diag_var.float(),
        priors=priors.float(),
        total_count=int(round(total_eff)),
        feature_dim=dim,
        present_classes=present_classes,
        raw_total_count=int(raw_counts.sum().item()),
        diagnostics=diagnostics,
    )


def _condition_clamp_full(cov: torch.Tensor, *, ridge: float, max_condition: float) -> torch.Tensor:
    cov = 0.5 * (cov + cov.T)
    try:
        evals, evecs = torch.linalg.eigh(cov)
        evals = torch.where(torch.isfinite(evals), evals, torch.full_like(evals, float(ridge)))
        lo = max(float(ridge), float(evals.max().item()) / max(float(max_condition), 1.0))
        evals = evals.clamp_min(lo)
        return (evecs * evals.reshape(1, -1)) @ evecs.T
    except Exception:
        return cov + float(ridge) * torch.eye(cov.shape[0], dtype=cov.dtype)


def build_lda_head_from_stats(
    stats: AggregatedFeatureStats,
    *,
    covariance_mode: str = "diag",
    ridge: float = 1e-3,
    prior_temperature: float = 1.0,
    prior_mode: str = "empirical",
    max_condition: float = 1e5,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Return a linear discriminant head from HCR-OFL weighted statistics."""
    means = stats.means.double()
    mode = str(covariance_mode).lower()
    prior_mode_l = str(prior_mode).lower()
    if prior_mode_l == "balanced":
        priors = torch.ones_like(stats.priors.double()) / max(int(stats.priors.numel()), 1)
    else:
        priors = stats.priors.double().clamp_min(1e-12)
    temp = max(float(prior_temperature), 1e-6)
    priors = priors.pow(1.0 / temp)
    priors = priors / priors.sum().clamp_min(1e-12)

    if mode == "full":
        cov = stats.pooled_cov.double() + float(ridge) * torch.eye(stats.feature_dim, dtype=torch.float64)
        cov = _condition_clamp_full(cov, ridge=float(ridge), max_condition=float(max_condition))
        try:
            solved = torch.linalg.solve(cov, means.T).T
        except Exception:
            solved = (torch.linalg.pinv(cov) @ means.T).T
        weights = solved
        quad = torch.sum(means * solved, dim=1)
        eigvals = torch.linalg.eigvalsh(cov)
        cond = float((eigvals.max() / eigvals.clamp_min(float(ridge)).min()).item())
    else:
        var = stats.diag_var.double().clamp_min(float(ridge))
        vmax = float(var.max().item())
        vmin_allowed = max(float(ridge), vmax / max(float(max_condition), 1.0))
        var = var.clamp_min(vmin_allowed)
        weights = means / var.reshape(1, -1)
        quad = torch.sum(means * weights, dim=1)
        cond = float(var.max().item() / max(float(var.min().item()), float(ridge)))
    bias = -0.5 * quad + torch.log(priors.clamp_min(1e-12))
    diagnostics = {
        "hybrid_total_count": float(stats.total_count),
        "hybrid_present_classes": float(stats.present_classes),
        "hybrid_feature_dim": float(stats.feature_dim),
        "hybrid_cov_trace": float(torch.trace(stats.pooled_cov.double()).item()),
        "hybrid_cov_diag_mean": float(stats.diag_var.double().mean().item()),
        "hybrid_cov_mode_full": 1.0 if mode == "full" else 0.0,
        "hcr_cov_condition_number": float(cond),
        "hcr_prior_temperature": float(temp),
        "hcr_prior_mode_balanced": 1.0 if prior_mode_l == "balanced" else 0.0,
    }
    diagnostics.update(stats.diagnostics)
    return weights.float(), bias.float(), diagnostics


class SyntheticFeatureDataset(torch.utils.data.Dataset):
    """Balanced synthetic feature dataset sampled from weighted Gaussian stats."""

    def __init__(self, features: torch.Tensor, labels: torch.Tensor):
        self.features = features.float()
        self.labels = labels.long().reshape(-1)

    def __len__(self) -> int:
        return int(self.labels.numel())

    def __getitem__(self, idx: int):
        return self.features[idx], self.labels[idx]


def sample_synthetic_features(
    stats: AggregatedFeatureStats,
    *,
    per_class: int = 256,
    covariance_mode: str = "diag",
    seed: int = 42,
    ridge: float = 1e-3,
    covariance_scale: float = 1.0,
) -> SyntheticFeatureDataset:
    """Sample balanced virtual representations from weighted O4 geometry."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    feats: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    mode = str(covariance_mode).lower()
    means = stats.means.float()
    present = stats.counts > 0
    scale = max(float(covariance_scale), 0.0) ** 0.5
    if mode == "full":
        cov = stats.pooled_cov.float() + float(ridge) * torch.eye(stats.feature_dim)
        try:
            chol = torch.linalg.cholesky(cov)
        except Exception:
            eigvals, eigvecs = torch.linalg.eigh(0.5 * (cov + cov.T))
            chol = eigvecs @ torch.diag(eigvals.clamp_min(float(ridge)).sqrt())
        for c in range(means.shape[0]):
            if not bool(present[c]):
                continue
            noise = torch.randn(int(per_class), stats.feature_dim, generator=gen) @ chol.T
            feats.append(means[c].reshape(1, -1) + scale * noise)
            labels.append(torch.full((int(per_class),), int(c), dtype=torch.long))
    else:
        std = stats.diag_var.float().clamp_min(float(ridge)).sqrt() * scale
        for c in range(means.shape[0]):
            if not bool(present[c]):
                continue
            noise = torch.randn(int(per_class), stats.feature_dim, generator=gen) * std.reshape(1, -1)
            feats.append(means[c].reshape(1, -1) + noise)
            labels.append(torch.full((int(per_class),), int(c), dtype=torch.long))
    if not feats:
        raise ValueError("cannot sample synthetic features because no classes are present")
    return SyntheticFeatureDataset(torch.cat(feats, dim=0), torch.cat(labels, dim=0))


def train_linear_head_on_features(
    *,
    initial_weight: torch.Tensor,
    initial_bias: torch.Tensor,
    feature_dataset: SyntheticFeatureDataset,
    val_features: Optional[torch.Tensor] = None,
    val_labels: Optional[torch.Tensor] = None,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    l2_to_init: float = 1e-3,
    label_smoothing: float = 0.0,
    device=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Train a linear head on virtual features with L2-to-boundary init."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    num_classes, feature_dim = int(initial_weight.shape[0]), int(initial_weight.shape[1])
    head = nn.Linear(feature_dim, num_classes).to(device)
    with torch.no_grad():
        head.weight.copy_(initial_weight.to(device=device, dtype=head.weight.dtype))
        head.bias.copy_(initial_bias.to(device=device, dtype=head.bias.dtype))
    init_w = head.weight.detach().clone()
    init_b = head.bias.detach().clone()
    loader = DataLoader(feature_dataset, batch_size=int(batch_size), shuffle=True, num_workers=0)
    opt = torch.optim.AdamW(head.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    criterion = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))
    head.train()
    for _ in range(int(epochs)):
        for z, y in loader:
            z = z.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).long().reshape(-1)
            opt.zero_grad(set_to_none=True)
            logits = head(z)
            penalty = torch.mean((head.weight - init_w) ** 2) + torch.mean((head.bias - init_b) ** 2)
            loss = criterion(logits, y) + float(l2_to_init) * penalty
            loss.backward()
            opt.step()
    head.eval()
    return head.weight.detach().cpu().clone(), head.bias.detach().cpu().clone()
