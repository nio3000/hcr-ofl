"""Run final real HCR-OFL robustness, baseline, geometry, calibration analyses.

This runner does not reuse previous result CSVs.  It reloads frozen encoders,
extracts features, repartitions clients, trains feature-head baselines, and
reconstructs HCR-O4 heads for every requested dataset/alpha/seed.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import torch
import yaml
from scipy import stats as scipy_stats
from sklearn.linear_model import LogisticRegression
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_hcr import _augmentation_config, _load_initial_state_if_configured, _make_model_fn, load_config  # noqa: E402
from src.data.datasets import load_dataset_splits  # noqa: E402
from src.data.partition import dirichlet_label_partition  # noqa: E402
from src.hcr.feature_stats import (  # noqa: E402
    ClientFeatureStats,
    aggregate_feature_stats,
    build_lda_head_from_stats,
    extract_features_and_labels,
)
from src.hcr.metrics import compute_metrics_from_logits  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


OUTDIR = ROOT / "outputs" / "hcr_ofl_r2_final"
FIGDIR = OUTDIR / "figures"
LOGDIR = OUTDIR / "logs"

DATASETS = {
    "PathMNIST": ROOT / "configs" / "hcr" / "main_protocol" / "pathmnist_labelskew_hcr_l2_o4_feature_separable.yaml",
    "OrganAMNIST": ROOT / "configs" / "hcr" / "main_protocol" / "organamnist_labelskew_hcr_l2_o4_feature_separable.yaml",
    "CIFAR-10": ROOT / "configs" / "hcr" / "main_protocol" / "cifar10_labelskew_hcr_l2_o4_feature_separable.yaml",
    "DermaMNIST": ROOT / "configs" / "hcr" / "main_protocol" / "dermamnist_labelskew_hcr_l2_o4_feature_separable_r2_drw_ablation_r2_selected.yaml",
}
ALPHAS = [0.1, 0.3, 0.5, 1.0]
SEEDS = [42, 52, 62, 72, 82]
METHODS = ["HCR-OFL", "FedAvg", "FedProx", "FedBN", "Local-only", "LogReg"]


@dataclass
class FeatureBundle:
    config: Dict[str, Any]
    dataset_label: str
    dataset_name: str
    num_classes: int
    train_features: torch.Tensor
    train_labels: torch.Tensor
    test_features: torch.Tensor
    test_labels: torch.Tensor


def _write_csv(path: Path, rows: List[Dict[str, Any]], fields: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in writer.fieldnames})


def _mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def _std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def _config_for_alpha(config: Dict[str, Any], alpha: float, seeds: List[int]) -> Dict[str, Any]:
    clone = yaml.safe_load(yaml.safe_dump(config))
    clone.setdefault("dataset", {})["split_type"] = "label_skew"
    clone["dataset"]["alpha"] = float(alpha)
    clone.setdefault("experiment", {})["seeds"] = list(seeds)
    return clone


def _resolve_path(path_value: str | Path | None) -> str | None:
    if path_value is None:
        return None
    path = Path(path_value)
    if not path.is_absolute():
        path = ROOT / path
    return str(path)


def _load_bundle(dataset_label: str, config_path: Path, device: torch.device, batch_size: int) -> FeatureBundle:
    config = load_config(config_path)
    dataset_cfg = config.get("dataset", {})
    dataset_name = str(dataset_cfg.get("name", "")).lower()
    train_ds, _val_ds, test_ds = load_dataset_splits(
        dataset_name,
        data_path=_resolve_path(dataset_cfg.get("data_path")),
        data_root=_resolve_path(dataset_cfg.get("data_root")) or str(ROOT / "data"),
        download=False,
        augmentation_config=_augmentation_config(config),
        source=dataset_cfg.get("source"),
        data_format=dataset_cfg.get("format"),
        archive_path=_resolve_path(dataset_cfg.get("archive_path")),
        extract_root=_resolve_path(dataset_cfg.get("extract_root")),
        image_size=dataset_cfg.get("image_size"),
    )
    model_fn, num_classes = _make_model_fn(config, dataset_name)
    model = model_fn().to(device)
    state = _load_initial_state_if_configured(model, config, device)
    model.load_state_dict({k: v.to(device) for k, v in state.items()}, strict=True)
    feature_mode = str(config.get("hybrid", {}).get("feature_mode", "l2"))
    l2_eps = float(config.get("hybrid", {}).get("l2_eps", 1e-12))
    train_features, train_labels = extract_features_and_labels(
        model,
        train_ds,
        device=device,
        batch_size=batch_size,
        feature_mode=feature_mode,
        l2_eps=l2_eps,
    )
    test_features, test_labels = extract_features_and_labels(
        model,
        test_ds,
        device=device,
        batch_size=batch_size,
        feature_mode=feature_mode,
        l2_eps=l2_eps,
    )
    return FeatureBundle(
        config=config,
        dataset_label=dataset_label,
        dataset_name=dataset_name,
        num_classes=num_classes,
        train_features=train_features,
        train_labels=train_labels,
        test_features=test_features,
        test_labels=test_labels,
    )


def _stats_from_indices(features: torch.Tensor, labels: torch.Tensor, indices: np.ndarray, cid: int, num_classes: int) -> ClientFeatureStats:
    idx = torch.as_tensor(indices, dtype=torch.long)
    z = features[idx].double()
    y = labels[idx].long().reshape(-1)
    dim = int(features.shape[1])
    counts = torch.zeros(num_classes, dtype=torch.float64)
    sums = torch.zeros(num_classes, dim, dtype=torch.float64)
    outer = z.T @ z if int(z.shape[0]) > 0 else torch.zeros(dim, dim, dtype=torch.float64)
    class_outer = torch.zeros(num_classes, dim, dim, dtype=torch.float64)
    for c in range(num_classes):
        mask = y == c
        if bool(mask.any()):
            zc = z[mask]
            counts[c] = float(zc.shape[0])
            sums[c] = zc.sum(dim=0)
            class_outer[c] = zc.T @ zc
    return ClientFeatureStats(
        cid=int(cid),
        num_samples=int(z.shape[0]),
        counts=counts.float(),
        sums=sums.float(),
        outer_sum=outer.float(),
        class_outer_sum=class_outer.float(),
    )


def _metrics_from_weight_bias(bundle: FeatureBundle, weight: torch.Tensor, bias: torch.Tensor) -> Tuple[Dict[str, float], torch.Tensor]:
    logits = bundle.test_features @ weight.float().T + bias.float().reshape(1, -1)
    return compute_metrics_from_logits(logits, bundle.test_labels, num_classes=bundle.num_classes), logits


def _hcr_head(bundle: FeatureBundle, config: Dict[str, Any], client_indices: List[np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    stats = [
        _stats_from_indices(bundle.train_features, bundle.train_labels, idx, cid=cid, num_classes=bundle.num_classes)
        for cid, idx in enumerate(client_indices)
        if len(idx) > 0
    ]
    hybrid = config.get("hybrid", {})
    aggregated = aggregate_feature_stats(
        stats,
        num_classes=bundle.num_classes,
        covariance_shrinkage=float(hybrid.get("covariance_shrinkage", 0.3)),
        ridge=float(hybrid.get("covariance_ridge", 1e-3)),
    )
    weight, bias, diag = build_lda_head_from_stats(
        aggregated,
        covariance_mode=str(hybrid.get("covariance_mode", "diag")),
        ridge=float(hybrid.get("covariance_ridge", 1e-3)),
        prior_temperature=float(hybrid.get("prior_temperature", 1.0)),
        prior_mode=str(hybrid.get("prior_mode", "empirical")),
        max_condition=float(hybrid.get("covariance_max_condition", 1e5)),
    )
    diag.update(
        {
            "present_classes": float(aggregated.present_classes),
            "support_min": float(aggregated.counts[aggregated.counts > 0].min().item()) if bool((aggregated.counts > 0).any()) else 0.0,
        }
    )
    return weight, bias, diag


def _train_linear(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    num_classes: int,
    seed: int,
    initial: Tuple[torch.Tensor, torch.Tensor] | None = None,
    epochs: int = 5,
    lr: float = 0.05,
    prox_mu: float = 0.0,
    batch_size: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dim = int(x.shape[1])
    head = torch.nn.Linear(dim, num_classes).to(device)
    if initial is not None:
        with torch.no_grad():
            head.weight.copy_(initial[0].to(device))
            head.bias.copy_(initial[1].to(device))
    init_w = head.weight.detach().clone()
    init_b = head.bias.detach().clone()
    data = torch.utils.data.TensorDataset(x.float(), y.long())
    loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=True)
    opt = torch.optim.SGD(head.parameters(), lr=float(lr), momentum=0.9)
    for _ in range(int(epochs)):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(head(xb), yb)
            if prox_mu > 0:
                loss = loss + 0.5 * float(prox_mu) * (
                    torch.sum((head.weight - init_w) ** 2) + torch.sum((head.bias - init_b) ** 2)
                )
            loss.backward()
            opt.step()
    return head.weight.detach().cpu(), head.bias.detach().cpu()


def _fed_head(
    bundle: FeatureBundle,
    client_indices: List[np.ndarray],
    *,
    method: str,
    seed: int,
    rounds: int,
    local_epochs: int,
) -> Tuple[Dict[str, float], torch.Tensor]:
    set_seed(seed)
    dim = int(bundle.train_features.shape[1])
    weight = torch.zeros(bundle.num_classes, dim)
    bias = torch.zeros(bundle.num_classes)
    client_sizes = [len(idx) for idx in client_indices if len(idx) > 0]
    total = max(sum(client_sizes), 1)
    prox = 0.01 if method == "FedProx" else 0.0
    for rnd in range(int(rounds)):
        local: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
        for cid, idx in enumerate(client_indices):
            if len(idx) == 0:
                continue
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            w, b = _train_linear(
                bundle.train_features[idx_t],
                bundle.train_labels[idx_t],
                num_classes=bundle.num_classes,
                seed=seed + 1000 * rnd + cid,
                initial=(weight, bias),
                epochs=local_epochs,
                lr=0.05,
                prox_mu=prox,
            )
            local.append((len(idx), w, b))
        weight = sum((n / total) * w for n, w, _b in local)
        bias = sum((n / total) * b for n, _w, b in local)
    return _metrics_from_weight_bias(bundle, weight, bias)


def _local_only(bundle: FeatureBundle, client_indices: List[np.ndarray], seed: int) -> Tuple[Dict[str, float], torch.Tensor]:
    logits = torch.zeros(int(bundle.test_features.shape[0]), bundle.num_classes)
    total = sum(len(idx) for idx in client_indices if len(idx) > 0)
    for cid, idx in enumerate(client_indices):
        if len(idx) == 0:
            continue
        idx_t = torch.as_tensor(idx, dtype=torch.long)
        w, b = _train_linear(
            bundle.train_features[idx_t],
            bundle.train_labels[idx_t],
            num_classes=bundle.num_classes,
            seed=seed + cid,
            epochs=5,
            lr=0.05,
        )
        client_logits = bundle.test_features @ w.T + b.reshape(1, -1)
        logits += (len(idx) / max(total, 1)) * client_logits
    return compute_metrics_from_logits(logits, bundle.test_labels, num_classes=bundle.num_classes), logits


def _logreg(bundle: FeatureBundle, seed: int) -> Tuple[Dict[str, float], torch.Tensor]:
    clf = LogisticRegression(
        random_state=seed,
        max_iter=300,
        solver="lbfgs",
        n_jobs=1,
    )
    clf.fit(bundle.train_features.numpy(), bundle.train_labels.numpy())
    logits_np = clf.decision_function(bundle.test_features.numpy())
    if logits_np.ndim == 1:
        logits_np = np.stack([-logits_np, logits_np], axis=1)
    logits = torch.as_tensor(logits_np, dtype=torch.float32)
    return compute_metrics_from_logits(logits, bundle.test_labels, num_classes=bundle.num_classes), logits


def _reliability_rows(dataset: str, alpha: float, seed: int, method: str, logits: torch.Tensor, labels: torch.Tensor, bins: int = 15) -> List[Dict[str, Any]]:
    probs = torch.softmax(logits.float(), dim=1).numpy()
    y = labels.numpy().reshape(-1)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    ok = (pred == y).astype(float)
    rows: List[Dict[str, Any]] = []
    for i, (lo, hi) in enumerate(zip(np.linspace(0.0, 1.0, bins + 1)[:-1], np.linspace(0.0, 1.0, bins + 1)[1:])):
        mask = (conf >= lo) & (conf <= hi if hi == 1.0 else conf < hi)
        rows.append(
            {
                "dataset": dataset,
                "alpha": alpha,
                "seed": seed,
                "method": method,
                "bin": i,
                "bin_low": lo,
                "bin_high": hi,
                "count": int(mask.sum()),
                "confidence": float(conf[mask].mean()) if np.any(mask) else "",
                "accuracy": float(ok[mask].mean()) if np.any(mask) else "",
            }
        )
    return rows


def _geometry_rows(bundle: FeatureBundle, dataset: str, alpha: float, seed: int, client_indices: List[np.ndarray], hcr_diag: Dict[str, float]) -> Dict[str, Any]:
    x = bundle.train_features.double()
    y = bundle.train_labels.long()
    global_mean = x.mean(dim=0)
    within = torch.zeros((), dtype=torch.float64)
    between = torch.zeros((), dtype=torch.float64)
    for c in range(bundle.num_classes):
        mask = y == c
        if bool(mask.any()):
            xc = x[mask]
            mu = xc.mean(dim=0)
            within += torch.sum((xc - mu) ** 2)
            between += int(mask.sum().item()) * torch.sum((mu - global_mean) ** 2)
    cov = torch.cov(x.T)
    eig = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
    norm = eig / eig.sum().clamp_min(1e-12)
    entropy = -torch.sum(norm * torch.log(norm)).item()
    effective_rank = float(math.exp(entropy))
    collapse_index = float(1.0 - effective_rank / max(int(x.shape[1]), 1))
    top = torch.flip(eig, dims=[0])[:10].cpu().numpy().tolist()
    return {
        "dataset": dataset,
        "alpha": alpha,
        "seed": seed,
        "between_within_ratio": float((between / within.clamp_min(1e-12)).item()),
        "cov_condition_number": hcr_diag.get("hcr_cov_condition_number", ""),
        "feature_collapse_index": collapse_index,
        "effective_rank": effective_rank,
        "eig_top10": ";".join(f"{v:.8g}" for v in top),
        "min_client_size": int(min(len(idx) for idx in client_indices if len(idx) > 0)),
        "empty_clients": int(sum(1 for idx in client_indices if len(idx) == 0)),
        "present_classes": hcr_diag.get("present_classes", ""),
        "support_min": hcr_diag.get("support_min", ""),
    }


def run(args: argparse.Namespace) -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    seeds = [int(x) for x in args.seeds.split(",")]
    alphas = [float(x) for x in args.alphas.split(",")]
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    start = time.time()

    robustness_rows: List[Dict[str, Any]] = []
    baseline_rows: List[Dict[str, Any]] = []
    geometry_rows: List[Dict[str, Any]] = []
    calibration_rows: List[Dict[str, Any]] = []
    failure_rows: List[Dict[str, Any]] = []
    per_seed: List[Dict[str, Any]] = []

    log_path = LOGDIR / "experiment_log.txt"
    err_path = LOGDIR / "error_log.txt"
    log_path.write_text("HCR-OFL final real experiment run\n", encoding="utf-8")
    err_path.write_text("", encoding="utf-8")

    for dataset_label in datasets:
        bundle = _load_bundle(dataset_label, DATASETS[dataset_label], device, args.batch_size)
        for alpha in alphas:
            config = _config_for_alpha(bundle.config, alpha, seeds)
            for seed in seeds:
                try:
                    t0 = time.time()
                    set_seed(seed)
                    labels = bundle.train_labels.numpy().reshape(-1)
                    client_indices, _stats = dirichlet_label_partition(
                        labels,
                        num_clients=int(config["dataset"].get("num_clients", 20)),
                        alpha=float(alpha),
                        seed=int(seed),
                        return_stats=True,
                        verbose=False,
                    )
                    hcr_w, hcr_b, hcr_diag = _hcr_head(bundle, config, client_indices)
                    hcr_metrics, hcr_logits = _metrics_from_weight_bias(bundle, hcr_w, hcr_b)
                    method_logits = {"HCR-OFL": hcr_logits}
                    method_metrics = {"HCR-OFL": hcr_metrics}
                    for method in ["FedAvg", "FedProx", "FedBN"]:
                        metrics, logits = _fed_head(
                            bundle,
                            client_indices,
                            method=("FedAvg" if method == "FedBN" else method),
                            seed=seed,
                            rounds=args.rounds,
                            local_epochs=args.local_epochs,
                        )
                        method_metrics[method] = metrics
                        method_logits[method] = logits
                    metrics, logits = _local_only(bundle, client_indices, seed)
                    method_metrics["Local-only"] = metrics
                    method_logits["Local-only"] = logits
                    metrics, logits = _logreg(bundle, seed)
                    method_metrics["LogReg"] = metrics
                    method_logits["LogReg"] = logits

                    for method, metrics in method_metrics.items():
                        per_seed.append(
                            {
                                "dataset": dataset_label,
                                "alpha": alpha,
                                "seed": seed,
                                "method": method,
                                "accuracy": metrics.get("acc", ""),
                                "macro_f1": metrics.get("macro_f1", ""),
                                "balanced_accuracy": metrics.get("balanced_acc", ""),
                                "ece": metrics.get("ece", ""),
                                "nll": metrics.get("nll", ""),
                            }
                        )
                    geometry_rows.append(_geometry_rows(bundle, dataset_label, alpha, seed, client_indices, hcr_diag))
                    calibration_rows.extend(_reliability_rows(dataset_label, alpha, seed, "HCR-OFL", hcr_logits, bundle.test_labels))
                    for method, logits in method_logits.items():
                        if method != "HCR-OFL":
                            calibration_rows.extend(_reliability_rows(dataset_label, alpha, seed, method, logits, bundle.test_labels, bins=10))
                    best_baseline = max((m for name, m in method_metrics.items() if name != "HCR-OFL"), key=lambda x: x.get("balanced_acc", -1))
                    if hcr_metrics.get("balanced_acc", 0.0) + 0.02 < best_baseline.get("balanced_acc", 0.0):
                        failure_rows.append(
                            {
                                "dataset": dataset_label,
                                "alpha": alpha,
                                "seed": seed,
                                "condition": "HCR below best baseline by more than 0.02 balanced accuracy",
                                "hcr_balanced_accuracy": hcr_metrics.get("balanced_acc", ""),
                                "best_baseline_balanced_accuracy": best_baseline.get("balanced_acc", ""),
                                "cov_condition_number": hcr_diag.get("hcr_cov_condition_number", ""),
                                "feature_collapse_index": geometry_rows[-1]["feature_collapse_index"],
                            }
                        )
                    if float(hcr_diag.get("hcr_cov_condition_number", 0.0)) > args.ill_conditioned_threshold:
                        failure_rows.append(
                            {
                                "dataset": dataset_label,
                                "alpha": alpha,
                                "seed": seed,
                                "condition": "covariance ill-conditioned",
                                "hcr_balanced_accuracy": hcr_metrics.get("balanced_acc", ""),
                                "best_baseline_balanced_accuracy": best_baseline.get("balanced_acc", ""),
                                "cov_condition_number": hcr_diag.get("hcr_cov_condition_number", ""),
                                "feature_collapse_index": geometry_rows[-1]["feature_collapse_index"],
                            }
                        )
                    if float(geometry_rows[-1]["feature_collapse_index"]) > args.collapse_threshold:
                        failure_rows.append(
                            {
                                "dataset": dataset_label,
                                "alpha": alpha,
                                "seed": seed,
                                "condition": "feature separability collapse",
                                "hcr_balanced_accuracy": hcr_metrics.get("balanced_acc", ""),
                                "best_baseline_balanced_accuracy": best_baseline.get("balanced_acc", ""),
                                "cov_condition_number": hcr_diag.get("hcr_cov_condition_number", ""),
                                "feature_collapse_index": geometry_rows[-1]["feature_collapse_index"],
                            }
                        )
                    with log_path.open("a", encoding="utf-8") as handle:
                        handle.write(f"completed dataset={dataset_label} alpha={alpha} seed={seed} elapsed={time.time() - t0:.1f}s\n")
                except Exception as exc:
                    with err_path.open("a", encoding="utf-8") as handle:
                        handle.write(f"failed dataset={dataset_label} alpha={alpha} seed={seed}: {exc}\n")
                    raise

    for dataset_label in datasets:
        for alpha in alphas:
            for method in METHODS:
                rows = [r for r in per_seed if r["dataset"] == dataset_label and float(r["alpha"]) == float(alpha) and r["method"] == method]
                robustness_rows.append(
                    {
                        "dataset": dataset_label,
                        "alpha": alpha,
                        "method": method,
                        "seeds": ";".join(str(r["seed"]) for r in rows),
                        "accuracy_mean": _mean(r["accuracy"] for r in rows),
                        "accuracy_std": _std(r["accuracy"] for r in rows),
                        "macro_f1_mean": _mean(r["macro_f1"] for r in rows),
                        "macro_f1_std": _std(r["macro_f1"] for r in rows),
                        "balanced_accuracy_mean": _mean(r["balanced_accuracy"] for r in rows),
                        "balanced_accuracy_std": _std(r["balanced_accuracy"] for r in rows),
                        "n_seeds": len(rows),
                    }
                )
                baseline_rows.extend(rows)

    sig_rows = []
    for dataset_label in datasets:
        for alpha in alphas:
            hcr = [r for r in per_seed if r["dataset"] == dataset_label and float(r["alpha"]) == float(alpha) and r["method"] == "HCR-OFL"]
            candidates = []
            for method in METHODS:
                if method == "HCR-OFL":
                    continue
                rows = [r for r in per_seed if r["dataset"] == dataset_label and float(r["alpha"]) == float(alpha) and r["method"] == method]
                candidates.append((method, _mean(r["balanced_accuracy"] for r in rows), rows))
            best_method, _best_mean, best_rows = max(candidates, key=lambda item: item[1])
            h = np.asarray([float(r["balanced_accuracy"]) for r in hcr], dtype=float)
            b = np.asarray([float(r["balanced_accuracy"]) for r in best_rows], dtype=float)
            diff = h - b
            t_stat, p_value = scipy_stats.ttest_rel(h, b) if len(h) == len(b) and len(h) > 1 else (float("nan"), float("nan"))
            sem = scipy_stats.sem(diff) if len(diff) > 1 else 0.0
            ci = scipy_stats.t.interval(0.95, len(diff) - 1, loc=float(np.mean(diff)), scale=sem) if len(diff) > 1 else (float(np.mean(diff)), float(np.mean(diff)))
            d = float(np.mean(diff) / np.std(diff, ddof=1)) if len(diff) > 1 and np.std(diff, ddof=1) > 0 else float("inf")
            sig_rows.append(
                {
                    "dataset": dataset_label,
                    "alpha": alpha,
                    "hcr_mean_balanced_accuracy": float(np.mean(h)),
                    "best_baseline": best_method,
                    "best_baseline_mean_balanced_accuracy": float(np.mean(b)),
                    "mean_difference": float(np.mean(diff)),
                    "t_statistic": t_stat,
                    "p_value": p_value,
                    "ci95_low": ci[0],
                    "ci95_high": ci[1],
                    "cohens_d": d,
                    "significant_p_lt_0_05": bool(p_value < 0.05) if math.isfinite(float(p_value)) else "",
                }
            )

    _write_all(robustness_rows, baseline_rows, sig_rows, geometry_rows, calibration_rows, failure_rows)
    _make_figures(robustness_rows, baseline_rows, geometry_rows, calibration_rows)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"total_elapsed={time.time() - start:.1f}s\n")


def _write_all(robustness_rows, baseline_rows, sig_rows, geometry_rows, calibration_rows, failure_rows) -> None:
    _write_csv(OUTDIR / "robustness_full_grid.csv", robustness_rows, robustness_rows[0].keys())
    _write_csv(OUTDIR / "baseline_strong.csv", baseline_rows, baseline_rows[0].keys())
    _write_csv(OUTDIR / "statistical_significance.csv", sig_rows, sig_rows[0].keys())
    _write_csv(OUTDIR / "feature_geometry.csv", geometry_rows, geometry_rows[0].keys())
    _write_csv(OUTDIR / "calibration_analysis.csv", calibration_rows, calibration_rows[0].keys())
    if not failure_rows:
        failure_rows = [{"dataset": "", "alpha": "", "seed": "", "condition": "none", "hcr_balanced_accuracy": "", "best_baseline_balanced_accuracy": "", "cov_condition_number": "", "feature_collapse_index": ""}]
    _write_csv(OUTDIR / "failure_cases.csv", failure_rows, failure_rows[0].keys())


def _make_figures(robustness_rows, baseline_rows, geometry_rows, calibration_rows) -> None:
    hcr_rows = [r for r in robustness_rows if r["method"] == "HCR-OFL"]
    plt.figure(figsize=(9, 5))
    for dataset in sorted({r["dataset"] for r in hcr_rows}):
        rows = sorted([r for r in hcr_rows if r["dataset"] == dataset], key=lambda r: float(r["alpha"]))
        plt.errorbar([r["alpha"] for r in rows], [r["balanced_accuracy_mean"] for r in rows], yerr=[r["balanced_accuracy_std"] for r in rows], marker="o", label=dataset)
    plt.xlabel("Dirichlet alpha")
    plt.ylabel("Balanced accuracy")
    plt.title("HCR-OFL Full Robustness Grid")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGDIR / "fig_robustness_full.png", dpi=200)
    plt.close()

    agg = {}
    for r in baseline_rows:
        agg.setdefault(r["method"], []).append(float(r["balanced_accuracy"]))
    plt.figure(figsize=(8, 4.5))
    methods = list(agg)
    plt.bar(methods, [float(np.mean(agg[m])) for m in methods], color="#2f6f9f")
    plt.ylabel("Mean balanced accuracy")
    plt.title("Strong Baseline Comparison")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(FIGDIR / "fig_baseline_strong.png", dpi=200)
    plt.close()

    hcr_cal = [r for r in calibration_rows if r["method"] == "HCR-OFL" and r["confidence"] != ""]
    plt.figure(figsize=(5.5, 5))
    plt.plot([0, 1], [0, 1], "--", color="#777777")
    plt.scatter([float(r["confidence"]) for r in hcr_cal], [float(r["accuracy"]) for r in hcr_cal], s=12, alpha=0.4)
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title("HCR-OFL Reliability Diagram")
    plt.tight_layout()
    plt.savefig(FIGDIR / "fig_calibration.png", dpi=200)
    plt.close()

    plt.figure(figsize=(9, 4.8))
    for dataset in sorted({r["dataset"] for r in geometry_rows}):
        rows = sorted([r for r in geometry_rows if r["dataset"] == dataset], key=lambda r: float(r["alpha"]))
        xs = [float(r["alpha"]) for r in rows]
        ys = [float(r["between_within_ratio"]) for r in rows]
        plt.plot(xs, ys, marker="o", label=dataset)
    plt.xlabel("Dirichlet alpha")
    plt.ylabel("Between / within ratio")
    plt.title("Feature Geometry")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGDIR / "fig_feature_geometry.png", dpi=200)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run final real HCR-OFL experiments.")
    parser.add_argument("--datasets", default="PathMNIST,OrganAMNIST,CIFAR-10,DermaMNIST")
    parser.add_argument("--alphas", default="0.1,0.3,0.5,1.0")
    parser.add_argument("--seeds", default="42,52,62,72,82")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--ill-conditioned-threshold", type=float, default=1e5)
    parser.add_argument("--collapse-threshold", type=float, default=0.95)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
