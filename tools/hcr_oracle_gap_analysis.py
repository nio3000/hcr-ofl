"""Oracle encoder head/boundary gap analysis for HCR-OFL."""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_hcr import _augmentation_config, _load_initial_state_if_configured, _make_model_fn, _resolve_path, load_config  # noqa: E402
from src.data.datasets import load_dataset_splits  # noqa: E402
from src.hcr.feature_stats import ClientFeatureStats, aggregate_feature_stats, build_lda_head_from_stats, extract_features_and_labels  # noqa: E402
from src.hcr.metrics import compute_metrics_from_logits  # noqa: E402
from src.utils.logging import configure_logging  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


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
    "encoder_checkpoint",
    "feature_dim",
    "num_classes",
    "feature_extraction_mode",
    "oracle_direct_head_acc",
    "oracle_direct_head_macro_f1",
    "oracle_direct_head_balanced_acc",
    "oracle_direct_head_auc",
    "linear_probe_acc",
    "linear_probe_macro_f1",
    "linear_probe_balanced_acc",
    "linear_probe_auc",
    "linear_probe_best_val_acc",
    "linear_probe_best_epoch",
    "linear_probe_optimizer",
    "linear_probe_lr",
    "linear_probe_weight_decay",
    "logistic_l2_best_acc",
    "logistic_l2_best_macro_f1",
    "logistic_l2_best_balanced_acc",
    "logistic_l2_best_auc",
    "logistic_l2_best_val_acc",
    "logistic_l2_best_weight_decay",
    "lda_raw_acc",
    "lda_raw_macro_f1",
    "lda_raw_balanced_acc",
    "lda_raw_auc",
    "lda_raw_cov_condition_number",
    "lda_raw_shrinkage",
    "lda_standardized_acc",
    "lda_standardized_macro_f1",
    "lda_standardized_balanced_acc",
    "lda_standardized_auc",
    "lda_standardized_cov_condition_number",
    "lda_l2_acc",
    "lda_l2_macro_f1",
    "lda_l2_balanced_acc",
    "lda_l2_auc",
    "lda_l2_cov_condition_number",
    "lda_best_feature_mode",
    "lda_best_shrinkage",
    "lda_best_prior_temperature",
    "lda_best_acc",
    "lda_best_macro_f1",
    "lda_best_balanced_acc",
    "lda_best_auc",
    "lda_best_val_acc",
    "lda_best_cov_condition_number",
    "gap_oracle_direct_minus_lda_raw",
    "gap_oracle_direct_minus_lda_best",
    "gap_linear_probe_minus_lda_raw",
    "gap_linear_probe_minus_lda_best",
    "gap_logistic_l2_minus_lda_best",
    "gap_oracle_direct_minus_linear_probe",
]


def _config_hash(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except Exception:
        return "unknown"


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


def _metric(metrics: Dict[str, Any], key: str) -> float:
    try:
        return float(metrics.get(key, float("nan")))
    except Exception:
        return float("nan")


def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})


def _stats_from_features(features: torch.Tensor, labels: torch.Tensor, num_classes: int) -> ClientFeatureStats:
    z = features.double()
    y = labels.long().reshape(-1)
    dim = int(z.shape[1])
    counts = torch.zeros(int(num_classes), dtype=torch.float64)
    sums = torch.zeros(int(num_classes), dim, dtype=torch.float64)
    class_outer = torch.zeros(int(num_classes), dim, dim, dtype=torch.float64)
    for c in range(int(num_classes)):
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


def _feature_modes(train_x: torch.Tensor, val_x: torch.Tensor, test_x: torch.Tensor) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, keepdim=True).clamp_min(1e-6)
    return {
        "raw": (train_x, val_x, test_x),
        "standardized": ((train_x - mean) / std, (val_x - mean) / std, (test_x - mean) / std),
        "l2": (
            torch.nn.functional.normalize(train_x, p=2, dim=1),
            torch.nn.functional.normalize(val_x, p=2, dim=1),
            torch.nn.functional.normalize(test_x, p=2, dim=1),
        ),
    }


def _linear_logits(features: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return features.float() @ weight.float().T + bias.float()


def _lda_eval(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    eval_x: torch.Tensor,
    eval_y: torch.Tensor,
    *,
    num_classes: int,
    shrinkage: float,
    prior_temperature: float,
    covariance_mode: str,
    ridge: float,
    prior_mode: str,
    max_condition: float,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    stats = aggregate_feature_stats(
        [_stats_from_features(train_x, train_y, num_classes)],
        num_classes=num_classes,
        covariance_shrinkage=float(shrinkage),
        ridge=float(ridge),
    )
    weight, bias, diag = build_lda_head_from_stats(
        stats,
        covariance_mode=covariance_mode,
        ridge=float(ridge),
        prior_temperature=float(prior_temperature),
        prior_mode=prior_mode,
        max_condition=float(max_condition),
    )
    logits = _linear_logits(eval_x, weight, bias)
    return compute_metrics_from_logits(logits, eval_y, num_classes=num_classes), diag


def _train_feature_head(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    *,
    num_classes: int,
    seed: int,
    lr: float,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(seed)
    head = nn.Linear(int(train_x.shape[1]), int(num_classes)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    criterion = nn.CrossEntropyLoss()
    tx = train_x.float()
    ty = train_y.long()
    best_state = None
    best_val = -1.0
    best_epoch = 0
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    for epoch in range(1, int(epochs) + 1):
        perm = torch.randperm(int(tx.shape[0]), generator=gen)
        head.train()
        for start in range(0, int(tx.shape[0]), int(batch_size)):
            idx = perm[start:start + int(batch_size)]
            xb = tx[idx].to(device, non_blocking=True)
            yb = ty[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = criterion(head(xb), yb)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            val_logits = head(val_x.float().to(device)).detach().cpu()
        val_metrics = compute_metrics_from_logits(val_logits, val_y, num_classes=num_classes)
        val_acc = _metric(val_metrics, "acc")
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        test_logits = head(test_x.float().to(device)).detach().cpu()
    test_metrics = compute_metrics_from_logits(test_logits, test_y, num_classes=num_classes)
    return {
        "metrics": test_metrics,
        "best_val_acc": float(best_val),
        "best_epoch": int(best_epoch),
        "weight_decay": float(weight_decay),
        "lr": float(lr),
        "optimizer": "AdamW",
    }


def _add_metric_row(row: Dict[str, Any], prefix: str, metrics: Dict[str, Any]) -> None:
    row[f"{prefix}_acc"] = _metric(metrics, "acc")
    row[f"{prefix}_macro_f1"] = _metric(metrics, "macro_f1")
    row[f"{prefix}_balanced_acc"] = _metric(metrics, "balanced_acc")
    row[f"{prefix}_auc"] = _metric(metrics, "auc")


def _write_report(rows: List[Dict[str, Any]], path: Path, csv_path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = rows[0] if rows else {}

    def mean(key: str) -> float:
        vals = []
        for item in rows:
            try:
                vals.append(float(item[key]))
            except Exception:
                pass
        return float(np.nanmean(vals)) if vals else float("nan")

    direct = mean("oracle_direct_head_acc")
    probe = mean("linear_probe_acc")
    logistic = mean("logistic_l2_best_acc")
    raw = mean("lda_raw_acc")
    best = mean("lda_best_acc")
    if best >= direct - 0.01:
        judgment = "normalization / shrinkage / prior bottleneck"
        next_step = "fold the selected LDA feature mode and shrinkage into the HCR-OFL main diagnostic path before changing the boundary family."
    elif probe < direct - 0.03:
        judgment = "checkpoint direct evaluation vs frozen feature evaluation mismatch"
        next_step = "audit direct checkpoint evaluation against frozen-feature head evaluation."
    else:
        judgment = "O4/LDA assumption bottleneck"
        next_step = "enter HCR-OFL-DISCRIMINATIVE-HEAD-R1 for server-side discriminative head reconstruction."
    lines = [
        "# HCR-OFL-ORACLE-GAP-R1 Report",
        "",
        "## Stage Goal",
        "",
        "Analyze the oracle-encoder gap between the trained checkpoint classifier and closed-form O4/LDA statistical boundaries.",
        "",
        "## Alignment Context",
        "",
        "Previous alignment showed centralized O4 and federated HCR-O4 match closely, so the main gap is not treated as a federated aggregation bug.",
        "",
        "## CSV Consistency",
        "",
        "New CSV outputs include run_id, timestamp, config path/hash, code version, and output_source. Main HCR result writing now computes hcr_boundary_delta as hcr_post_refinement_acc minus hcr_pre_refinement_acc immediately before CSV serialization.",
        "Existing seed52 differences between main results and alignment CSV are different-run artifacts and must not be mixed as one experiment result.",
        "",
        "## Head And Boundary Results",
        "",
        "| mean direct head | mean linear probe | mean logistic L2 | mean LDA raw | mean LDA best | best mode | shrinkage | prior temp |",
        "|---:|---:|---:|---:|---:|---|---:|---:|",
        f"| {direct:.6f} | {probe:.6f} | {logistic:.6f} | {raw:.6f} | {best:.6f} | {row.get('lda_best_feature_mode', '')} | {float(row.get('lda_best_shrinkage', float('nan'))):.2f} | {float(row.get('lda_best_prior_temperature', float('nan'))):.2f} |",
        "",
        "| seed | direct head | linear probe | logistic L2 | LDA raw | LDA best |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for item in rows:
        lines.append(
            f"| {item.get('seed', '')} | {float(item.get('oracle_direct_head_acc', float('nan'))):.6f} | "
            f"{float(item.get('linear_probe_acc', float('nan'))):.6f} | "
            f"{float(item.get('logistic_l2_best_acc', float('nan'))):.6f} | "
            f"{float(item.get('lda_raw_acc', float('nan'))):.6f} | "
            f"{float(item.get('lda_best_acc', float('nan'))):.6f} |"
        )
    lines.extend([
        "",
        "## Gap Decomposition",
        "",
        "| gap | value |",
        "|---|---:|",
    ])
    for key in [
        "gap_oracle_direct_minus_lda_raw",
        "gap_oracle_direct_minus_lda_best",
        "gap_linear_probe_minus_lda_raw",
        "gap_linear_probe_minus_lda_best",
        "gap_logistic_l2_minus_lda_best",
        "gap_oracle_direct_minus_linear_probe",
    ]:
        lines.append(f"| {key} | {mean(key):.6f} |")
    lines.extend([
        "",
        "## Judgment",
        "",
        f"Gap judgment: {judgment}.",
        f"Recommended next step: {next_step}",
        "Refinement selection remains diagnostic-only; HCR default result should stay pre-refinement O4/LDA when validation-selected refinement harms test accuracy.",
        "Recoverability weighting remains disabled for this gap analysis.",
        "",
        f"CSV artifact: {csv_path.as_posix()}",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_gap_analysis(config: Dict[str, Any], config_path: Path, args: argparse.Namespace) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_cfg = config.get("dataset", {})
    hybrid_cfg = config.get("hybrid", {})
    cal_cfg = config.get("calibration", {})
    dataset_name = str(dataset_cfg.get("name", "pathmnist")).lower()
    train_dataset, val_dataset, test_dataset = load_dataset_splits(
        dataset_name,
        data_path=_resolve_path(dataset_cfg.get("data_path")),
        data_root=str(ROOT / "data"),
        download=bool(dataset_cfg.get("download", False)),
        augmentation_config=_augmentation_config(config),
    )
    model_fn, num_classes = _make_model_fn(config, dataset_name)
    model = model_fn().to(device)
    state = _load_initial_state_if_configured(model, config, device)
    model.load_state_dict(state, strict=True)
    model.eval()
    batch_size = int(hybrid_cfg.get("stats_batch_size", cal_cfg.get("eval_batch_size", 512)))
    train_x, train_y = extract_features_and_labels(model, train_dataset, device=device, batch_size=batch_size)
    val_x, val_y = extract_features_and_labels(model, val_dataset, device=device, batch_size=batch_size)
    test_x, test_y = extract_features_and_labels(model, test_dataset, device=device, batch_size=batch_size)
    head_w = state["backbone.fc.weight"].detach().cpu().float()
    head_b = state["backbone.fc.bias"].detach().cpu().float()
    direct_metrics = compute_metrics_from_logits(_linear_logits(test_x, head_w, head_b), test_y, num_classes=num_classes)

    timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    run_id = f"hcr_oracle_gap_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    base = {
        "run_id": run_id,
        "timestamp": timestamp,
        "config_path": str(config_path),
        "config_hash": _config_hash(config_path),
        "code_version_or_git_head": _git_head(),
        "output_source": "hcr_oracle_gap_analysis",
        "dataset": dataset_name,
        "partition": dataset_cfg.get("split_type", ""),
        "alpha": dataset_cfg.get("alpha", dataset_cfg.get("alpha_q", "")),
        "encoder_checkpoint": str(config.get("initialization", {}).get("checkpoint_path", "")),
        "feature_dim": int(train_x.shape[1]),
        "num_classes": int(num_classes),
        "feature_extraction_mode": "frozen_oracle_encoder",
    }

    rows: List[Dict[str, Any]] = []
    modes = _feature_modes(train_x, val_x, test_x)
    shrinkages = [float(x) for x in args.shrinkages.split(",")]
    priors = [float(x) for x in args.prior_temperatures.split(",")]
    cov_mode = str(hybrid_cfg.get("covariance_mode", "diag"))
    ridge = float(hybrid_cfg.get("covariance_ridge", 1e-3))
    prior_mode = str(hybrid_cfg.get("prior_mode", "empirical"))
    max_cond = float(hybrid_cfg.get("covariance_max_condition", 1e5))

    for seed in [int(s) for s in config.get("experiment", {}).get("seeds", [42])]:
        row = dict(base)
        row["seed"] = int(seed)
        _add_metric_row(row, "oracle_direct_head", direct_metrics)

        probe = _train_feature_head(
            train_x,
            train_y,
            val_x,
            val_y,
            test_x,
            test_y,
            num_classes=num_classes,
            seed=seed,
            lr=float(args.linear_lr),
            weight_decay=float(args.linear_weight_decay),
            epochs=int(args.linear_epochs),
            batch_size=int(args.batch_size),
            device=device,
        )
        _add_metric_row(row, "linear_probe", probe["metrics"])
        row["linear_probe_best_val_acc"] = probe["best_val_acc"]
        row["linear_probe_best_epoch"] = probe["best_epoch"]
        row["linear_probe_optimizer"] = probe["optimizer"]
        row["linear_probe_lr"] = probe["lr"]
        row["linear_probe_weight_decay"] = probe["weight_decay"]

        logistic_best = None
        for wd in [float(x) for x in args.weight_decays.split(",")]:
            candidate = _train_feature_head(
                train_x,
                train_y,
                val_x,
                val_y,
                test_x,
                test_y,
                num_classes=num_classes,
                seed=seed,
                lr=float(args.linear_lr),
                weight_decay=wd,
                epochs=int(args.linear_epochs),
                batch_size=int(args.batch_size),
                device=device,
            )
            if logistic_best is None or candidate["best_val_acc"] > logistic_best["best_val_acc"]:
                logistic_best = candidate
        assert logistic_best is not None
        _add_metric_row(row, "logistic_l2_best", logistic_best["metrics"])
        row["logistic_l2_best_val_acc"] = logistic_best["best_val_acc"]
        row["logistic_l2_best_weight_decay"] = logistic_best["weight_decay"]

        lda_candidates = []
        for mode_name, (tr, va, te) in modes.items():
            raw_metrics, raw_diag = _lda_eval(
                tr,
                train_y,
                te,
                test_y,
                num_classes=num_classes,
                shrinkage=float(hybrid_cfg.get("covariance_shrinkage", 0.1)),
                prior_temperature=1.0,
                covariance_mode=cov_mode,
                ridge=ridge,
                prior_mode=prior_mode,
                max_condition=max_cond,
            )
            prefix = {"raw": "lda_raw", "standardized": "lda_standardized", "l2": "lda_l2"}[mode_name]
            _add_metric_row(row, prefix, raw_metrics)
            row[f"{prefix}_cov_condition_number"] = raw_diag.get("hcr_cov_condition_number", "")
            if mode_name == "raw":
                row["lda_raw_shrinkage"] = float(hybrid_cfg.get("covariance_shrinkage", 0.1))
            for shrink in shrinkages:
                val_metrics, val_diag = _lda_eval(
                    tr,
                    train_y,
                    va,
                    val_y,
                    num_classes=num_classes,
                    shrinkage=shrink,
                    prior_temperature=1.0,
                    covariance_mode=cov_mode,
                    ridge=ridge,
                    prior_mode=prior_mode,
                    max_condition=max_cond,
                )
                test_metrics, test_diag = _lda_eval(
                    tr,
                    train_y,
                    te,
                    test_y,
                    num_classes=num_classes,
                    shrinkage=shrink,
                    prior_temperature=1.0,
                    covariance_mode=cov_mode,
                    ridge=ridge,
                    prior_mode=prior_mode,
                    max_condition=max_cond,
                )
                lda_candidates.append({
                    "mode": mode_name,
                    "shrinkage": shrink,
                    "prior": 1.0,
                    "val_acc": _metric(val_metrics, "acc"),
                    "metrics": test_metrics,
                    "diag": test_diag or val_diag,
                    "train": tr,
                    "val": va,
                    "test": te,
                })
        def lda_candidate_sort_key(item: Dict[str, Any]) -> tuple:
            return (-float(item["val_acc"]), str(item["mode"]), float(item["shrinkage"]))

        best = sorted(lda_candidates, key=lda_candidate_sort_key)[0]
        prior_candidates = []
        for prior in priors:
            val_metrics, _ = _lda_eval(
                best["train"],
                train_y,
                best["val"],
                val_y,
                num_classes=num_classes,
                shrinkage=float(best["shrinkage"]),
                prior_temperature=prior,
                covariance_mode=cov_mode,
                ridge=ridge,
                prior_mode=prior_mode,
                max_condition=max_cond,
            )
            test_metrics, test_diag = _lda_eval(
                best["train"],
                train_y,
                best["test"],
                test_y,
                num_classes=num_classes,
                shrinkage=float(best["shrinkage"]),
                prior_temperature=prior,
                covariance_mode=cov_mode,
                ridge=ridge,
                prior_mode=prior_mode,
                max_condition=max_cond,
            )
            prior_candidates.append({
                "prior": prior,
                "val_acc": _metric(val_metrics, "acc"),
                "metrics": test_metrics,
                "diag": test_diag,
            })
        def prior_candidate_sort_key(item: Dict[str, Any]) -> tuple:
            return (-float(item["val_acc"]), float(item["prior"]))

        best_prior = sorted(prior_candidates, key=prior_candidate_sort_key)[0]
        row["lda_best_feature_mode"] = best["mode"]
        row["lda_best_shrinkage"] = best["shrinkage"]
        row["lda_best_prior_temperature"] = best_prior["prior"]
        _add_metric_row(row, "lda_best", best_prior["metrics"])
        row["lda_best_val_acc"] = best_prior["val_acc"]
        row["lda_best_cov_condition_number"] = best_prior["diag"].get("hcr_cov_condition_number", "")

        row["gap_oracle_direct_minus_lda_raw"] = row["oracle_direct_head_acc"] - row["lda_raw_acc"]
        row["gap_oracle_direct_minus_lda_best"] = row["oracle_direct_head_acc"] - row["lda_best_acc"]
        row["gap_linear_probe_minus_lda_raw"] = row["linear_probe_acc"] - row["lda_raw_acc"]
        row["gap_linear_probe_minus_lda_best"] = row["linear_probe_acc"] - row["lda_best_acc"]
        row["gap_logistic_l2_minus_lda_best"] = row["logistic_l2_best_acc"] - row["lda_best_acc"]
        row["gap_oracle_direct_minus_linear_probe"] = row["oracle_direct_head_acc"] - row["linear_probe_acc"]
        rows.append(row)

    csv_path = ROOT / "outputs" / "hcr_oracle_gap_analysis.csv"
    _write_csv(rows, csv_path)
    _write_report(rows, ROOT / "docs" / "reports" / "HCR-OFL-ORACLE-GAP-R1-report.md", csv_path)
    return csv_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HCR-OFL oracle head/boundary gap analysis.")
    parser.add_argument("--config", default="configs/hcr/pathmnist_labelskew_hcr_oracle_upper_bound.yaml")
    parser.add_argument("--linear-epochs", type=int, default=40)
    parser.add_argument("--linear-lr", type=float, default=1e-3)
    parser.add_argument("--linear-weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--weight-decays", default="0.0,1e-5,1e-4,1e-3,1e-2")
    parser.add_argument("--shrinkages", default="0.0,0.05,0.10,0.15,0.30,0.50,0.70,0.90")
    parser.add_argument("--prior-temperatures", default="0.5,0.75,1.0,1.25,1.5,2.0,2.5,3.0")
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    csv_path = run_gap_analysis(load_config(config_path), config_path, args)
    print(f"Wrote HCR-OFL oracle gap analysis CSV to {csv_path}")


if __name__ == "__main__":
    main()
