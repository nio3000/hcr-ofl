"""Encoder sanity checks for HCR-OFL.

Purpose
-------
Before running the full HCR-OFL pipeline, verify whether the shared checkpoint
actually provides a class-separable frozen representation.  HCR-OFL relies on a
shared encoder plus statistical boundary reconstruction; if this script reports
low frozen-feature performance, tuning virtual heads or validation gates is unlikely
to recover high accuracy.

Checks
------
1. Direct checkpoint head: evaluate the checkpoint classifier as-is.
2. Frozen linear probe: train only a linear classifier on frozen train features.
3. Nearest class mean (NCM): classify by class prototypes in feature space.
4. O4-LDA: shared-covariance Gaussian discriminant head from train features.

The script uses train features to fit probes/statistical heads, validation/test
only for evaluation.  It does not train on the test split.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset, TensorDataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.datasets import get_dataset_info, load_dataset_splits
from src.models.resnet import ResNet18ForMedMNIST
from src.hcr.metrics import compute_metrics_from_logits, evaluate_model


@dataclass
class FeaturePack:
    features: torch.Tensor
    labels: torch.Tensor


def load_config(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config {path} must contain a YAML mapping")
    for section in ("experiment", "initialization", "dataset", "model", "sanity", "output"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Config section '{section}' must be an indented YAML mapping")
    return config


def resolve_path(value: str | Path | None) -> Optional[str]:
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
    torch.backends.cudnn.benchmark = True


def make_model(config: Dict[str, Any], dataset_name: str) -> nn.Module:
    info = get_dataset_info(dataset_name)
    model_cfg = config.get("model", {})
    return ResNet18ForMedMNIST(
        num_classes=int(model_cfg.get("num_classes", info.num_classes)),
        in_channels=int(model_cfg.get("in_channels", info.in_channels)),
        dropout=float(model_cfg.get("dropout", 0.4)),
    )


def _strip_prefixes(state: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for key, value in state.items():
        new_key = str(key)
        for prefix in ("module.", "model."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]
        out[new_key] = value
    return out


def _is_classifier_key(key: str) -> bool:
    low = key.lower()
    return low.startswith("backbone.fc") or ".fc." in low or "classifier" in low or "head" in low


def load_checkpoint(model: nn.Module, config: Dict[str, Any]) -> Dict[str, Any]:
    init_cfg = config.get("initialization", {})
    ckpt_path = resolve_path(init_cfg.get("checkpoint_path") or init_cfg.get("path"))
    meta: Dict[str, Any] = {}
    if not ckpt_path:
        print("[sanity] no checkpoint_path configured; using random initialization")
        return {"loaded": False, "path": "", "meta": meta, "missing": [], "unexpected": []}
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(str(path), map_location="cpu")
    if isinstance(payload, dict):
        meta = dict(payload.get("meta", {})) if isinstance(payload.get("meta", {}), dict) else {}
        state = payload.get("state_dict", payload.get("model_state_dict", payload))
    else:
        state = payload
    if not isinstance(state, dict):
        raise ValueError(f"checkpoint {path} does not contain a state_dict-like mapping")
    cleaned = _strip_prefixes(state)
    own_state = model.state_dict()
    load_backbone_only = bool(init_cfg.get("load_backbone_only", False))
    reset_classifier = bool(init_cfg.get("reset_classifier", False))
    strict = bool(init_cfg.get("strict", False))

    filtered = {}
    skipped_shape = []
    for key, value in cleaned.items():
        if key not in own_state:
            continue
        if load_backbone_only and _is_classifier_key(key):
            continue
        if reset_classifier and _is_classifier_key(key):
            continue
        if torch.is_tensor(value) and tuple(value.shape) != tuple(own_state[key].shape):
            skipped_shape.append(key)
            continue
        filtered[key] = value
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if strict and (missing or unexpected or skipped_shape):
        raise RuntimeError(
            f"strict checkpoint load failed: missing={missing[:5]}, unexpected={unexpected[:5]}, skipped_shape={skipped_shape[:5]}"
        )
    print(f"[sanity] loaded checkpoint: {path}")
    print(f"[sanity] checkpoint meta: {meta}")
    print(f"[sanity] load check: filtered={len(filtered)}, missing={len(missing)}, unexpected={len(unexpected)}, skipped_shape={len(skipped_shape)}")
    return {
        "loaded": True,
        "path": str(path),
        "meta": meta,
        "missing": list(missing),
        "unexpected": list(unexpected),
        "skipped_shape": skipped_shape,
    }


def subset_if_needed(dataset, max_samples: Optional[int], seed: int):
    if max_samples is None or str(max_samples).lower() == "none":
        return dataset
    max_samples = int(max_samples)
    if max_samples <= 0 or max_samples >= len(dataset):
        return dataset
    rng = np.random.default_rng(int(seed))
    indices = rng.choice(len(dataset), size=max_samples, replace=False)
    return Subset(dataset, indices.tolist())


@torch.no_grad()
def extract_features(
    model: nn.Module,
    dataset,
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    normalize: bool,
) -> FeaturePack:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=int(num_workers), pin_memory=(device.type == "cuda"))
    model.eval().to(device)
    feats, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = torch.as_tensor(y, dtype=torch.long).reshape(-1)
        z = model.forward_features(x, apply_dropout=False).detach().cpu().float()
        if normalize:
            z = torch.nn.functional.normalize(z, p=2, dim=1, eps=1e-12)
        feats.append(z)
        labels.append(y.cpu())
    if not feats:
        raise ValueError("empty dataset for feature extraction")
    return FeaturePack(features=torch.cat(feats, dim=0), labels=torch.cat(labels, dim=0).long())


def feature_diagnostics(pack: FeaturePack, num_classes: int) -> Dict[str, float]:
    z = pack.features.double()
    y = pack.labels.long()
    norms = torch.linalg.vector_norm(z, dim=1)
    global_mean = z.mean(dim=0)
    means = []
    within_vals = []
    counts = []
    for c in range(int(num_classes)):
        mask = y == c
        counts.append(int(mask.sum().item()))
        if bool(mask.any()):
            cls = z[mask]
            mu = cls.mean(dim=0)
            means.append(mu)
            within_vals.append(torch.mean(torch.sum((cls - mu) ** 2, dim=1)))
    if means:
        means_t = torch.stack(means, dim=0)
        between = torch.mean(torch.sum((means_t - global_mean) ** 2, dim=1))
        within = torch.stack(within_vals).mean() if within_vals else torch.tensor(float("nan"), dtype=torch.float64)
        # mean pairwise class-center distance
        if means_t.shape[0] > 1:
            dists = torch.pdist(means_t.float(), p=2)
            sep = dists.mean().double()
        else:
            sep = torch.tensor(float("nan"), dtype=torch.float64)
        ratio = between / within.clamp_min(1e-12)
    else:
        between = within = sep = ratio = torch.tensor(float("nan"), dtype=torch.float64)
    return {
        "feature_dim": int(z.shape[1]),
        "feature_norm_mean": float(norms.mean().item()),
        "feature_norm_std": float(norms.std(unbiased=False).item()),
        "class_mean_separation": float(sep.item()),
        "within_class_var": float(within.item()),
        "between_class_var": float(between.item()),
        "between_within_ratio": float(ratio.item()),
        "class_count_min": int(min(counts)) if counts else 0,
        "class_count_max": int(max(counts)) if counts else 0,
    }


def append_metrics_row(
    rows: List[Dict[str, Any]],
    *,
    base: Dict[str, Any],
    method: str,
    eval_split: str,
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    metrics = compute_metrics_from_logits(logits, labels, num_classes=num_classes)
    row = dict(base)
    row.update({
        "method": method,
        "eval_split": eval_split,
        "acc": metrics.get("acc"),
        "macro_f1": metrics.get("macro_f1"),
        "balanced_acc": metrics.get("balanced_acc"),
        "macro_precision": metrics.get("macro_precision"),
        "macro_recall": metrics.get("macro_recall"),
        "auc": metrics.get("auc"),
        "nll": metrics.get("nll"),
        "ece": metrics.get("ece"),
        "hard_score": metrics.get("hard_score"),
    })
    if extra:
        row.update(extra)
    rows.append(row)


@torch.no_grad()
def direct_head_logits(model: nn.Module, dataset, device: torch.device, batch_size: int, num_workers: int) -> Tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=int(num_workers), pin_memory=(device.type == "cuda"))
    model.eval().to(device)
    logits_all, labels_all = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x).detach().cpu().float()
        logits_all.append(logits)
        labels_all.append(torch.as_tensor(y, dtype=torch.long).reshape(-1))
    return torch.cat(logits_all, dim=0), torch.cat(labels_all, dim=0).long()


def make_balanced_sampler(labels: torch.Tensor) -> WeightedRandomSampler:
    labels_np = labels.detach().cpu().numpy().astype(int)
    counts = np.bincount(labels_np, minlength=int(labels_np.max()) + 1)
    weights = np.asarray([1.0 / max(counts[y], 1) for y in labels_np], dtype=np.float64)
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=len(weights), replacement=True)


def train_linear_probe(train: FeaturePack, val: Optional[FeaturePack], config: Dict[str, Any], num_classes: int, device: torch.device) -> nn.Linear:
    lp_cfg = config.get("sanity", {}).get("linear_probe", {})
    epochs = int(lp_cfg.get("epochs", 30))
    batch_size = int(lp_cfg.get("batch_size", 1024))
    lr = float(lp_cfg.get("lr", 1e-3))
    weight_decay = float(lp_cfg.get("weight_decay", 1e-4))
    class_balanced = bool(lp_cfg.get("class_balanced", True))
    z = train.features.float()
    y = train.labels.long()
    ds = TensorDataset(z, y)
    sampler = make_balanced_sampler(y) if class_balanced else None
    loader = DataLoader(ds, batch_size=batch_size, shuffle=(sampler is None), sampler=sampler, num_workers=0)
    head = nn.Linear(int(z.shape[1]), int(num_classes)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    ce = nn.CrossEntropyLoss()
    best_state = None
    best_score = -float("inf")
    for epoch in range(max(1, epochs)):
        head.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            loss = ce(head(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if val is not None:
            head.eval()
            with torch.no_grad():
                logits = head(val.features.to(device)).detach().cpu()
            metrics = compute_metrics_from_logits(logits, val.labels, num_classes=num_classes)
            score = float(metrics.get("hard_score", metrics.get("acc", 0.0)))
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    if best_state is not None:
        head.load_state_dict(best_state)
    return head.cpu().eval()


@torch.no_grad()
def head_logits_on_features(head: nn.Module, pack: FeaturePack, device: torch.device) -> torch.Tensor:
    head = head.to(device).eval()
    logits = []
    loader = DataLoader(TensorDataset(pack.features.float(), pack.labels.long()), batch_size=4096, shuffle=False)
    for xb, _ in loader:
        logits.append(head(xb.to(device)).detach().cpu())
    return torch.cat(logits, dim=0)


def fit_prototypes(train: FeaturePack, num_classes: int) -> torch.Tensor:
    z = train.features.double()
    y = train.labels.long()
    d = z.shape[1]
    proto = torch.zeros(int(num_classes), d, dtype=torch.float64)
    global_mean = z.mean(dim=0)
    for c in range(int(num_classes)):
        mask = y == c
        proto[c] = z[mask].mean(dim=0) if bool(mask.any()) else global_mean
    return proto.float()


def ncm_logits(pack: FeaturePack, prototypes: torch.Tensor, normalize: bool) -> torch.Tensor:
    z = pack.features.float()
    p = prototypes.float()
    if normalize:
        z = torch.nn.functional.normalize(z, dim=1, eps=1e-12)
        p = torch.nn.functional.normalize(p, dim=1, eps=1e-12)
        return z @ p.T
    # Negative squared Euclidean distance as logits.
    z2 = (z * z).sum(dim=1, keepdim=True)
    p2 = (p * p).sum(dim=1).reshape(1, -1)
    return -(z2 - 2.0 * z @ p.T + p2)


def fit_o4_lda(train: FeaturePack, config: Dict[str, Any], num_classes: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    cfg = config.get("sanity", {}).get("o4_lda", {})
    mode = str(cfg.get("covariance_mode", "diag")).lower()
    shrink = float(cfg.get("covariance_shrinkage", 0.1))
    ridge = float(cfg.get("covariance_ridge", 1e-3))
    prior_mode = str(cfg.get("prior_mode", "empirical")).lower()
    prior_temperature = float(cfg.get("prior_temperature", 1.0))
    z = train.features.double()
    y = train.labels.long()
    n, d = z.shape
    c_num = int(num_classes)
    counts = torch.bincount(y, minlength=c_num).double()
    global_mean = z.mean(dim=0)
    means = torch.zeros(c_num, d, dtype=torch.float64)
    scatter = torch.zeros(d, d, dtype=torch.float64) if mode == "full" else torch.zeros(d, dtype=torch.float64)
    for c in range(c_num):
        mask = y == c
        if bool(mask.any()):
            cls = z[mask]
            mu = cls.mean(dim=0)
            means[c] = mu
            centered = cls - mu
            if mode == "full":
                scatter += centered.T @ centered
            else:
                scatter += torch.sum(centered * centered, dim=0)
        else:
            means[c] = global_mean
    denom = max(float(n - max(int((counts > 0).sum().item()), 1)), 1.0)
    if mode == "full":
        cov = scatter / denom
        cov = 0.5 * (cov + cov.T)
        diag_cov = torch.diag(torch.diag(cov).clamp_min(ridge))
        cov = (1.0 - shrink) * cov + shrink * diag_cov
        cov = cov + ridge * torch.eye(d, dtype=torch.float64)
        eig = torch.linalg.eigvalsh(cov).clamp_min(ridge)
        cond = float((eig.max() / eig.min()).item())
        precision = torch.linalg.pinv(cov)
        w = means @ precision.T
        quad = torch.sum((means @ precision) * means, dim=1)
        cov_trace = float(torch.trace(cov).item())
        cov_diag_mean = float(torch.diag(cov).mean().item())
    else:
        var = (scatter / denom).clamp_min(ridge)
        diag_target = var.mean().expand_as(var)
        var = (1.0 - shrink) * var + shrink * diag_target
        var = var.clamp_min(ridge)
        precision_diag = 1.0 / var
        w = means * precision_diag.reshape(1, -1)
        quad = torch.sum(means * means * precision_diag.reshape(1, -1), dim=1)
        cond = float((var.max() / var.min().clamp_min(ridge)).item())
        cov_trace = float(var.sum().item())
        cov_diag_mean = float(var.mean().item())
    if prior_mode == "balanced":
        priors = torch.ones(c_num, dtype=torch.float64) / float(c_num)
    else:
        priors = counts.clamp_min(1.0)
        priors = priors / priors.sum().clamp_min(1e-12)
    log_prior = torch.log(priors.clamp_min(1e-12)) / max(prior_temperature, 1e-12)
    b = -0.5 * quad + log_prior
    diag = {
        "o4_covariance_mode": mode,
        "o4_covariance_shrinkage": shrink,
        "o4_covariance_ridge": ridge,
        "o4_cov_condition_number": cond,
        "o4_cov_trace": cov_trace,
        "o4_cov_diag_mean": cov_diag_mean,
        "o4_class_count_min": int(counts[counts > 0].min().item()) if bool((counts > 0).any()) else 0,
        "o4_class_count_max": int(counts.max().item()) if counts.numel() else 0,
    }
    return w.float(), b.float(), diag


def lda_logits(pack: FeaturePack, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return pack.features.float() @ weight.float().T + bias.float().reshape(1, -1)


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def write_markdown(rows: List[Dict[str, Any]], path: Path, checkpoint_info: Dict[str, Any], train_diag: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # compact table for test split first, then val.
    def fmt(x):
        try:
            return f"{float(x) * 100:.2f}%"
        except Exception:
            return str(x)
    lines = []
    lines.append("# HCR-OFL Encoder Sanity Check Report")
    lines.append("")
    lines.append("## Checkpoint")
    lines.append("")
    lines.append(f"- loaded: `{checkpoint_info.get('loaded')}`")
    lines.append(f"- path: `{checkpoint_info.get('path', '')}`")
    meta = checkpoint_info.get("meta", {}) or {}
    if meta:
        lines.append(f"- meta: `{json.dumps(meta, ensure_ascii=False)}`")
    lines.append("")
    lines.append("## Feature diagnostics on train split")
    lines.append("")
    for k, v in train_diag.items():
        lines.append(f"- {k}: `{v}`")
    lines.append("")
    lines.append("## Performance summary")
    lines.append("")
    lines.append("| method | split | acc | macro-F1 | balanced acc | AUC | NLL |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        if row.get("eval_split") in {"val", "test"}:
            lines.append(
                f"| {row.get('method')} | {row.get('eval_split')} | {fmt(row.get('acc'))} | {fmt(row.get('macro_f1'))} | {fmt(row.get('balanced_acc'))} | {fmt(row.get('auc'))} | {row.get('nll')} |"
            )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("- If frozen linear probe / O4-LDA test accuracy is below 70%, the shared encoder is not strong enough for HCR-OFL high-accuracy runs.")
    lines.append("- If O4-LDA reaches 85%–90%+, HCR-OFL has a plausible path to strong results; otherwise, tune or replace the shared encoder before adjusting refinement modules.")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen-encoder sanity checks for HCR-OFL shared checkpoints.")
    parser.add_argument("--config", default="configs/sanity/pathmnist_encoder_sanity.yaml")
    parser.add_argument("--checkpoint", default=None, help="Override initialization.checkpoint_path")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--linear-epochs", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = load_config(config_path)
    if args.checkpoint:
        config.setdefault("initialization", {})["checkpoint_path"] = args.checkpoint
    if args.max_train_samples is not None:
        config.setdefault("sanity", {})["max_train_samples"] = int(args.max_train_samples)
    if args.linear_epochs is not None:
        config.setdefault("sanity", {}).setdefault("linear_probe", {})["epochs"] = int(args.linear_epochs)

    exp_cfg = config.get("experiment", {})
    seed = int(exp_cfg.get("seed", 42))
    set_seed(seed)
    device = torch.device(args.device or config.get("sanity", {}).get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[sanity] device={device}, seed={seed}")

    dataset_cfg = config.get("dataset", {})
    dataset_name = str(dataset_cfg.get("name", "pathmnist")).lower()
    info = get_dataset_info(dataset_name)
    train_ds, val_ds, test_ds = load_dataset_splits(
        dataset_name,
        data_path=resolve_path(dataset_cfg.get("data_path")),
        data_root=str(ROOT / "data"),
        download=bool(dataset_cfg.get("download", False)),
        augmentation_config={"enabled": False},
    )
    sanity_cfg = config.get("sanity", {})
    train_ds = subset_if_needed(train_ds, sanity_cfg.get("max_train_samples"), seed)
    val_ds = subset_if_needed(val_ds, sanity_cfg.get("max_val_samples"), seed + 1)
    test_ds = subset_if_needed(test_ds, sanity_cfg.get("max_test_samples"), seed + 2)
    print(f"[sanity] loaded {dataset_name}: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    model = make_model(config, dataset_name)
    ckpt_info = load_checkpoint(model, config)
    model = model.to(device).eval()

    batch_size = int(sanity_cfg.get("batch_size", 512))
    eval_batch_size = int(sanity_cfg.get("eval_batch_size", batch_size))
    num_workers = int(sanity_cfg.get("num_workers", 0))
    normalize = bool(sanity_cfg.get("normalize_features", True))

    print("[sanity] extracting frozen features...")
    train_pack = extract_features(model, train_ds, device=device, batch_size=batch_size, num_workers=num_workers, normalize=normalize)
    val_pack = extract_features(model, val_ds, device=device, batch_size=eval_batch_size, num_workers=num_workers, normalize=normalize)
    test_pack = extract_features(model, test_ds, device=device, batch_size=eval_batch_size, num_workers=num_workers, normalize=normalize)
    train_diag = feature_diagnostics(train_pack, info.num_classes)
    print(f"[sanity] train feature diagnostics: {train_diag}")

    base = {
        "dataset": dataset_name,
        "checkpoint_path": ckpt_info.get("path", ""),
        "checkpoint_kind": (ckpt_info.get("meta", {}) or {}).get("kind", ""),
        "checkpoint_meta_steps": (ckpt_info.get("meta", {}) or {}).get("meta_steps", ""),
        "seed": seed,
        "train_samples": len(train_pack.labels),
        "val_samples": len(val_pack.labels),
        "test_samples": len(test_pack.labels),
        **train_diag,
    }
    rows: List[Dict[str, Any]] = []

    if bool(sanity_cfg.get("run_direct_head", True)):
        print("[sanity] evaluating direct checkpoint head...")
        for split_name, ds in (("val", val_ds), ("test", test_ds)):
            logits, labels = direct_head_logits(model, ds, device, eval_batch_size, num_workers)
            append_metrics_row(rows, base=base, method="direct_checkpoint_head", eval_split=split_name, logits=logits, labels=labels, num_classes=info.num_classes)

    if bool(sanity_cfg.get("run_linear_probe", True)):
        print("[sanity] training frozen linear probe...")
        head = train_linear_probe(train_pack, val_pack, config, info.num_classes, device)
        for split_name, pack in (("val", val_pack), ("test", test_pack)):
            logits = head_logits_on_features(head, pack, device)
            append_metrics_row(rows, base=base, method="frozen_linear_probe", eval_split=split_name, logits=logits, labels=pack.labels, num_classes=info.num_classes)

    if bool(sanity_cfg.get("run_ncm", True)):
        print("[sanity] evaluating nearest class mean...")
        prototypes = fit_prototypes(train_pack, info.num_classes)
        for split_name, pack in (("val", val_pack), ("test", test_pack)):
            logits = ncm_logits(pack, prototypes, normalize=normalize)
            append_metrics_row(rows, base=base, method="frozen_ncm", eval_split=split_name, logits=logits, labels=pack.labels, num_classes=info.num_classes)

    if bool(sanity_cfg.get("run_o4_lda", True)):
        print("[sanity] fitting O4-LDA shared covariance head...")
        weight, bias, lda_diag = fit_o4_lda(train_pack, config, info.num_classes)
        for split_name, pack in (("val", val_pack), ("test", test_pack)):
            logits = lda_logits(pack, weight, bias)
            append_metrics_row(rows, base=base, method="frozen_o4_lda", eval_split=split_name, logits=logits, labels=pack.labels, num_classes=info.num_classes, extra=lda_diag)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_cfg = config.get("output", {})
    out_dir = Path(resolve_path(out_cfg.get("dir", "outputs/sanity")) or (ROOT / "outputs/sanity")) / f"{exp_cfg.get('name', 'encoder_sanity')}_{timestamp}"
    csv_path = out_dir / str(out_cfg.get("filename", "encoder_sanity_results.csv"))
    md_path = out_dir / "encoder_sanity_report.md"
    write_csv(rows, csv_path)
    write_markdown(rows, md_path, ckpt_info, train_diag)
    print(f"[sanity] saved csv: {csv_path}")
    print(f"[sanity] saved report: {md_path}")

    # Compact console summary.
    for row in rows:
        if row.get("eval_split") == "test":
            print(
                f"[sanity:test] {row.get('method')}: acc={float(row.get('acc')):.4f}, "
                f"macro_f1={float(row.get('macro_f1')):.4f}, bal_acc={float(row.get('balanced_acc')):.4f}, auc={float(row.get('auc')):.4f}"
            )


if __name__ == "__main__":
    main()
