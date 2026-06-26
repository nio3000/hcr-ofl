"""Oracle encoder boundary alignment audit for HCR-OFL."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_hcr import (  # noqa: E402
    _augmentation_config,
    _load_initial_state_if_configured,
    _make_model_fn,
    _partition_train_indices,
    _resolve_path,
    _split_calibration_indices,
    load_config,
)
from src.data.datasets import load_dataset_splits  # noqa: E402
from src.fl.hcr_ofl import hcr_ofl_aggregate  # noqa: E402
from src.hcr.feature_stats import (  # noqa: E402
    ClientFeatureStats,
    aggregate_feature_stats,
    build_lda_head_from_stats,
    extract_features_and_labels,
)
from src.hcr.metrics import collect_logits, compute_metrics_from_logits, evaluate_model  # noqa: E402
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
    "feature_mode",
    "oracle_direct_head_acc",
    "centralized_o4_acc",
    "federated_o4_unweighted_acc",
    "hcr_pre_refinement_acc",
    "hcr_post_refinement_acc",
    "hcr_boundary_delta",
    "oracle_direct_head_macro_f1",
    "centralized_o4_macro_f1",
    "federated_o4_unweighted_macro_f1",
    "hcr_pre_refinement_macro_f1",
    "hcr_post_refinement_macro_f1",
    "oracle_direct_head_balanced_acc",
    "centralized_o4_balanced_acc",
    "federated_o4_unweighted_balanced_acc",
    "hcr_pre_refinement_balanced_acc",
    "hcr_post_refinement_balanced_acc",
    "oracle_direct_head_auc",
    "centralized_o4_auc",
    "federated_o4_unweighted_auc",
    "hcr_pre_refinement_auc",
    "hcr_post_refinement_auc",
    "centralized_o4_cov_condition_number",
    "federated_o4_cov_condition_number",
    "centralized_o4_shrinkage",
    "federated_o4_shrinkage",
    "prior_temperature",
    "diff_N_max_abs",
    "diff_A_max_abs",
    "diff_B_max_abs",
    "diff_mu_max_abs",
    "diff_cov_max_abs",
    "diff_lda_weight_max_abs",
    "diff_lda_bias_max_abs",
    "diff_test_logits_max_abs",
    "diff_test_logits_mean_abs",
    "hcr_refinement_selected",
    "hcr_refinement_type",
    "hcr_validation_selection_pass",
    "hcr_finalization",
]


def _metric(metrics: Dict[str, Any], key: str) -> float:
    try:
        return float(metrics.get(key, float("nan")))
    except Exception:
        return float("nan")


def _state_with_head(state: Dict[str, torch.Tensor], weight: torch.Tensor, bias: torch.Tensor) -> Dict[str, torch.Tensor]:
    out = {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in state.items()}
    out["backbone.fc.weight"] = weight.detach().cpu().to(dtype=out["backbone.fc.weight"].dtype).clone()
    out["backbone.fc.bias"] = bias.detach().cpu().to(dtype=out["backbone.fc.bias"].dtype).clone()
    return out


def _load_model(model_fn, state: Dict[str, torch.Tensor], device: torch.device) -> torch.nn.Module:
    model = model_fn().to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _raw_sufficient_stats(stats: Iterable[ClientFeatureStats]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    items = list(stats)
    if not items:
        raise ValueError("empty stats")
    counts = torch.stack([item.counts.double() for item in items], dim=0).sum(dim=0)
    sums = torch.stack([item.sums.double() for item in items], dim=0).sum(dim=0)
    if any(item.class_outer_sum is None for item in items):
        dim = int(items[0].outer_sum.shape[0])
        class_outer = torch.zeros(int(counts.numel()), dim, dim, dtype=torch.float64)
    else:
        class_outer = torch.stack([item.class_outer_sum.double() for item in items], dim=0).sum(dim=0)
    return counts, sums, class_outer


def _stats_from_feature_rows(
    features: torch.Tensor,
    labels: torch.Tensor,
    indices: np.ndarray,
    *,
    cid: int,
    num_classes: int,
) -> ClientFeatureStats:
    idx = torch.as_tensor(indices, dtype=torch.long)
    z = features[idx].double()
    y = labels[idx].long().reshape(-1)
    dim = int(features.shape[1])
    counts = torch.zeros(int(num_classes), dtype=torch.float64)
    sums = torch.zeros(int(num_classes), dim, dtype=torch.float64)
    outer = z.T @ z if int(z.shape[0]) > 0 else torch.zeros(dim, dim, dtype=torch.float64)
    class_outer = torch.zeros(int(num_classes), dim, dim, dtype=torch.float64)
    for c in range(int(num_classes)):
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


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    if tuple(a.shape) != tuple(b.shape):
        return float("inf")
    return float((a.double() - b.double()).abs().max().item())


def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            _finalize_row(row)
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})


def _config_hash(config_path: Path) -> str:
    try:
        return hashlib.sha256(config_path.read_bytes()).hexdigest()[:16]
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


def _finalize_row(row: Dict[str, Any]) -> None:
    try:
        row["hcr_boundary_delta"] = float(row["hcr_post_refinement_acc"]) - float(row["hcr_pre_refinement_acc"])
    except Exception:
        row["hcr_boundary_delta"] = ""


def _write_report(rows: List[Dict[str, Any]], report_path: Path, csv_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        mean_direct = np.nanmean([float(r["oracle_direct_head_acc"]) for r in rows])
        mean_cent = np.nanmean([float(r["centralized_o4_acc"]) for r in rows])
        mean_fed = np.nanmean([float(r["federated_o4_unweighted_acc"]) for r in rows])
        mean_pre = np.nanmean([float(r["hcr_pre_refinement_acc"]) for r in rows])
        mean_post = np.nanmean([float(r["hcr_post_refinement_acc"]) for r in rows])
        max_logit_diff = np.nanmax([float(r["diff_test_logits_max_abs"]) for r in rows])
        mismatch = any(
            str(r["hcr_validation_selection_pass"]).lower() == "true"
            and float(r["hcr_post_refinement_acc"]) < float(r["hcr_pre_refinement_acc"])
            for r in rows
        )
    else:
        mean_direct = mean_cent = mean_fed = mean_pre = mean_post = max_logit_diff = float("nan")
        mismatch = False

    if math.isfinite(max_logit_diff) and max_logit_diff <= 1e-4:
        conclusion = "centralized O4 ~= federated HCR-O4; implementation is numerically aligned, so the remaining gap is mainly from the O4/LDA boundary assumption."
    elif mean_cent > mean_fed + 0.01:
        conclusion = "centralized O4 is clearly above federated HCR-O4; inspect statistical aggregation or the feature pipeline."
    elif mismatch:
        conclusion = "refinement improves validation selection but harms test; validation-based refinement selection is unreliable and should be diagnostic-only or disabled."
    else:
        conclusion = "centralized O4 and federated HCR-O4 need closer review; no single dominant failure mode crossed the configured thresholds."

    lines = [
        "# HCR-OFL-ORACLE-ALIGN-R1-CLEANUP Report",
        "",
        "## Part A: Oracle Boundary Alignment",
        "",
        "Centralized O4 is diagnostic only, not part of the strict federated protocol.",
        "",
        "| mean oracle direct | mean centralized O4 | mean federated O4 | mean HCR pre | mean HCR post |",
        "|---:|---:|---:|---:|---:|",
        f"| {mean_direct:.6f} | {mean_cent:.6f} | {mean_fed:.6f} | {mean_pre:.6f} | {mean_post:.6f} |",
        "",
        "| seed | direct | centralized | federated | pre | post | max logit diff |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['seed']} | {float(row['oracle_direct_head_acc']):.6f} | "
            f"{float(row['centralized_o4_acc']):.6f} | {float(row['federated_o4_unweighted_acc']):.6f} | "
            f"{float(row['hcr_pre_refinement_acc']):.6f} | {float(row['hcr_post_refinement_acc']):.6f} | "
            f"{float(row['diff_test_logits_max_abs']):.6g} |"
        )
    lines.extend([
        "",
        f"Validation-test mismatch observed: {bool(mismatch)}.",
        f"89.79% oracle direct head gap judgment: direct-head mean {mean_direct:.6f} vs HCR-O4 pre mean {mean_pre:.6f}; if centralized/federated diffs are near zero, this gap is attributed to the O4/LDA boundary assumption rather than federated aggregation.",
        f"Alignment conclusion: {conclusion}",
        "Next stage recommendation: enter O4 normalization / shrinkage / logistic-head gap analysis when centralized/federated diffs are near zero and direct-head gap remains.",
        "",
        "## Part B: Legacy Residue Cleanup Audit",
        "",
        "Scanned scope: entry points, src/, configs/, tools/, experiments/, outputs/, docs/, README, reports, logging/schema code.",
        "Legacy parameter-residual aggregation is deprecated and not used as the current mainline.",
        "HCR-OFL uses residuals only for statistical reliability estimation, not for direct parameter fusion.",
        "",
        "Cleanup actions:",
        "- Main result schema now writes HCR-OFL fields such as hcr_boundary_delta and hcr_validation_selection_pass.",
        "- The active entry point is run_hcr.py.",
        "- run_hcr.py and configs/hcr/pathmnist_labelskew_hcr_oracle_upper_bound.yaml were added as the preferred entry/config.",
        "- New oracle alignment CSV is written to outputs/hcr_oracle_boundary_alignment.csv without legacy route fields.",
        "",
        "| Old field | New HCR field |",
        "|---|---|",
        "| recovery gain | hcr_boundary_delta |",
        "| validation gate pass | hcr_validation_selection_pass |",
        "| finalization mode | hcr_finalization |",
        "| selected candidate | hcr_selected_boundary |",
        "| refinement policy | hcr_refinement_policy / hcr_refinement_type |",
        "",
        f"CSV artifact: {csv_path.as_posix()}",
    ])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_alignment(config: Dict[str, Any], config_path: Path) -> Path:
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
    reference_model = model_fn().to(device)
    reference_state = _load_initial_state_if_configured(reference_model, config, device)
    oracle_model = _load_model(model_fn, reference_state, device)
    oracle_metrics = evaluate_model(
        oracle_model,
        test_dataset,
        device=device,
        batch_size=int(cal_cfg.get("eval_batch_size", 512)),
        num_classes=num_classes,
    )

    run_id = f"hcr_oracle_boundary_alignment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    metadata = {
        "run_id": run_id,
        "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "config_path": str(config_path),
        "config_hash": _config_hash(config_path),
        "code_version_or_git_head": _git_head(),
        "output_source": "hcr_oracle_boundary_alignment",
    }
    rows: List[Dict[str, Any]] = []
    for raw_seed in config.get("experiment", {}).get("seeds", [42]):
        seed = int(raw_seed)
        set_seed(seed)
        labels = np.asarray(train_dataset.labels).reshape(-1)
        client_indices, _ = _partition_train_indices(labels, config, seed)
        client_datasets = [Subset(train_dataset, idx.tolist()) for idx in client_indices if len(idx) > 0]
        metas = [{"num_samples": len(ds), "n": len(ds)} for ds in client_datasets]

        encoder_model = _load_model(model_fn, reference_state, device)
        stats_batch = int(hybrid_cfg.get("stats_batch_size", cal_cfg.get("eval_batch_size", 512)))
        train_features, train_labels = extract_features_and_labels(
            encoder_model,
            train_dataset,
            device=device,
            batch_size=stats_batch,
            num_workers=int(hybrid_cfg.get("num_workers", 0)),
        )
        all_indices = np.arange(len(train_dataset), dtype=np.int64)
        centered = _stats_from_feature_rows(
            train_features,
            train_labels,
            all_indices,
            cid=0,
            num_classes=num_classes,
        )
        fed_stats = [
            _stats_from_feature_rows(train_features, train_labels, idx, cid=cid, num_classes=num_classes)
            for cid, idx in enumerate(client_indices)
            if len(idx) > 0
        ]
        shrinkage = float(hybrid_cfg.get("covariance_shrinkage", 0.1))
        ridge = float(hybrid_cfg.get("covariance_ridge", 1e-3))
        prior_temp = float(hybrid_cfg.get("prior_temperature", 1.0))
        prior_mode = str(hybrid_cfg.get("prior_mode", "empirical"))
        cov_mode = str(hybrid_cfg.get("covariance_mode", "diag"))
        max_cond = float(hybrid_cfg.get("covariance_max_condition", 1e5))
        centralized = aggregate_feature_stats([centered], num_classes=num_classes, covariance_shrinkage=shrinkage, ridge=ridge)
        federated = aggregate_feature_stats(
            fed_stats,
            num_classes=num_classes,
            covariance_shrinkage=shrinkage,
            ridge=ridge,
            class_weights=torch.ones(len(fed_stats), num_classes),
            client_weights=torch.ones(len(fed_stats)),
        )
        cent_w, cent_b, cent_diag = build_lda_head_from_stats(
            centralized,
            covariance_mode=cov_mode,
            ridge=ridge,
            prior_temperature=prior_temp,
            prior_mode=prior_mode,
            max_condition=max_cond,
        )
        fed_w, fed_b, fed_diag = build_lda_head_from_stats(
            federated,
            covariance_mode=cov_mode,
            ridge=ridge,
            prior_temperature=prior_temp,
            prior_mode=prior_mode,
            max_condition=max_cond,
        )
        cent_model = _load_model(model_fn, _state_with_head(reference_state, cent_w, cent_b), device)
        fed_model = _load_model(model_fn, _state_with_head(reference_state, fed_w, fed_b), device)
        cent_metrics = evaluate_model(cent_model, test_dataset, device=device, batch_size=int(cal_cfg.get("eval_batch_size", 512)), num_classes=num_classes)
        fed_metrics = evaluate_model(fed_model, test_dataset, device=device, batch_size=int(cal_cfg.get("eval_batch_size", 512)), num_classes=num_classes)
        cent_logits, test_labels = collect_logits(cent_model, test_dataset, device=device, batch_size=int(cal_cfg.get("eval_batch_size", 512)))
        fed_logits, _ = collect_logits(fed_model, test_dataset, device=device, batch_size=int(cal_cfg.get("eval_batch_size", 512)))
        cent_n, cent_a, cent_b_raw = _raw_sufficient_stats([centered])
        fed_n, fed_a, fed_b_raw = _raw_sufficient_stats(fed_stats)

        train_ratio = float(cal_cfg.get("train_ratio", 0.6))
        val_ratio = float(cal_cfg.get("val_ratio", 0.4))
        cal_train_idx, cal_val_idx = _split_calibration_indices(
            len(val_dataset),
            total_size=int(cal_cfg.get("total_size", 500)),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )
        result = hcr_ofl_aggregate(
            model_fn=model_fn,
            reference_state=reference_state,
            clients=None,
            client_datasets=client_datasets,
            client_states=[],
            metas=metas,
            calibration_train_dataset=Subset(val_dataset, cal_train_idx.tolist()),
            calibration_val_dataset=Subset(val_dataset, cal_val_idx.tolist()),
            eval_dataset=test_dataset,
            config=config,
            device=device,
            num_classes=num_classes,
        )
        pre = result.pre_eval_metrics or compute_metrics_from_logits(cent_logits, test_labels, num_classes=num_classes)
        post = result.final_eval_metrics or pre
        diag = result.diagnostics
        row = {
            **metadata,
            "seed": seed,
            "dataset": dataset_name,
            "partition": dataset_cfg.get("split_type", ""),
            "alpha": dataset_cfg.get("alpha", dataset_cfg.get("alpha_q", "")),
            "encoder_checkpoint": str(config.get("initialization", {}).get("checkpoint_path", "")),
            "feature_mode": str(hybrid_cfg.get("feature_mode", "raw")),
            "centralized_o4_cov_condition_number": cent_diag.get("hcr_cov_condition_number", ""),
            "federated_o4_cov_condition_number": fed_diag.get("hcr_cov_condition_number", ""),
            "centralized_o4_shrinkage": shrinkage,
            "federated_o4_shrinkage": shrinkage,
            "prior_temperature": prior_temp,
            "diff_N_max_abs": _max_abs(cent_n, fed_n),
            "diff_A_max_abs": _max_abs(cent_a, fed_a),
            "diff_B_max_abs": _max_abs(cent_b_raw, fed_b_raw),
            "diff_mu_max_abs": _max_abs(centralized.means, federated.means),
            "diff_cov_max_abs": _max_abs(centralized.pooled_cov, federated.pooled_cov),
            "diff_lda_weight_max_abs": _max_abs(cent_w, fed_w),
            "diff_lda_bias_max_abs": _max_abs(cent_b, fed_b),
            "diff_test_logits_max_abs": _max_abs(cent_logits, fed_logits),
            "diff_test_logits_mean_abs": float((cent_logits.double() - fed_logits.double()).abs().mean().item()),
            "hcr_refinement_selected": bool(diag.get("hcr_refinement_type", "").endswith("refinement")),
            "hcr_refinement_type": diag.get("hcr_refinement_type", ""),
            "hcr_validation_selection_pass": diag.get("hcr_validation_selection_pass", ""),
            "hcr_finalization": diag.get("hcr_finalization", ""),
        }
        for prefix, metrics in [
            ("oracle_direct_head", oracle_metrics),
            ("centralized_o4", cent_metrics),
            ("federated_o4_unweighted", fed_metrics),
            ("hcr_pre_refinement", pre),
            ("hcr_post_refinement", post),
        ]:
            row[f"{prefix}_acc"] = _metric(metrics, "acc")
            row[f"{prefix}_macro_f1"] = _metric(metrics, "macro_f1")
            row[f"{prefix}_balanced_acc"] = _metric(metrics, "balanced_acc")
            row[f"{prefix}_auc"] = _metric(metrics, "auc")
        rows.append(row)

    csv_path = ROOT / "outputs" / "hcr_oracle_boundary_alignment.csv"
    _write_csv(rows, csv_path)
    _write_report(rows, ROOT / "docs" / "reports" / "HCR-OFL-ORACLE-ALIGN-R1-CLEANUP-report.md", csv_path)
    return csv_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HCR-OFL oracle boundary alignment audit.")
    parser.add_argument("--config", default="configs/hcr/pathmnist_labelskew_hcr_oracle_upper_bound.yaml")
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    csv_path = run_alignment(load_config(config_path), config_path)
    print(f"Wrote HCR-OFL oracle boundary alignment CSV to {csv_path}")


if __name__ == "__main__":
    main()
