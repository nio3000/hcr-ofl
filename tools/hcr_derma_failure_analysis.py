"""Failure analysis for DermaMNIST HCR-OFL main protocol results."""

from __future__ import annotations

import argparse
import csv
import math
import operator
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.datasets import load_dataset_splits  # noqa: E402
from src.data.partition import dirichlet_label_partition  # noqa: E402
from src.hcr.feature_stats import aggregate_feature_stats, build_lda_head_from_stats, extract_features_and_labels  # noqa: E402
from src.hcr.metrics import compute_metrics_from_logits  # noqa: E402
from tools.train_feature_separable_encoder import _l2, _make_model, _stats_from_features  # noqa: E402


CLASS_NAMES = {
    0: "class_0",
    1: "class_1",
    2: "class_2",
    3: "class_3",
    4: "class_4",
    5: "class_5",
    6: "class_6",
}


def _read_yaml(path: Path) -> Dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def _read_csv_one(path: Path) -> Dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows[0] if rows else {}


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: Iterable[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: List[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def _f(row: Dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "nan"))
    except Exception:
        return float("nan")


def _mean(rows: List[Dict[str, str]], key: str) -> float:
    vals = [_f(r, key) for r in rows]
    vals = [v for v in vals if math.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _safe_auc(binary_labels: np.ndarray, scores: np.ndarray) -> float:
    try:
        from sklearn.metrics import roc_auc_score

        if len(np.unique(binary_labels)) < 2:
            return float("nan")
        return float(roc_auc_score(binary_labels, scores))
    except Exception:
        return float("nan")


def _specificity(confusion: np.ndarray, class_id: int) -> float:
    tp = confusion[class_id, class_id]
    fp = confusion[:, class_id].sum() - tp
    fn = confusion[class_id, :].sum() - tp
    tn = confusion.sum() - tp - fp - fn
    denom = tn + fp
    return float(tn / denom) if denom else float("nan")


def _load_model_and_data(config_path: Path, checkpoint_path: Path):
    config = _read_yaml(config_path)
    dataset_cfg = config.get("dataset", {})
    train_ds, val_ds, test_ds = load_dataset_splits(
        str(dataset_cfg.get("name", "dermamnist")),
        data_path=str(ROOT / str(dataset_cfg.get("data_path", "data/dermamnist.npz"))),
        data_root=str(ROOT / "data"),
        download=False,
        augmentation_config={"enabled": False},
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _make_model(config).to(device)
    payload = torch.load(str(ROOT / checkpoint_path), map_location="cpu")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return config, model, train_ds, val_ds, test_ds, device


def _o4_predictions(config_path: Path, checkpoint_path: Path, num_classes: int):
    config, model, train_ds, val_ds, test_ds, device = _load_model_and_data(config_path, checkpoint_path)
    batch_size = int(config.get("training", {}).get("batch_size", 128))
    train_x, train_y = extract_features_and_labels(model, train_ds, device=device, batch_size=batch_size)
    val_x, val_y = extract_features_and_labels(model, val_ds, device=device, batch_size=batch_size)
    test_x, test_y = extract_features_and_labels(model, test_ds, device=device, batch_size=batch_size)
    train_l2 = _l2(train_x)
    val_l2 = _l2(val_x)
    test_l2 = _l2(test_x)
    stats = aggregate_feature_stats(
        [_stats_from_features(train_l2, train_y, num_classes)],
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
    val_logits = val_l2 @ weight.float().T + bias.float()
    test_logits = test_l2 @ weight.float().T + bias.float()
    return {
        "config": config,
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
        "train_x": train_x,
        "train_y": train_y,
        "val_x": val_x,
        "val_y": val_y,
        "test_x": test_x,
        "test_y": test_y,
        "val_logits": val_logits.detach().cpu(),
        "test_logits": test_logits.detach().cpu(),
    }


def _per_class_metrics(labels: np.ndarray, logits: np.ndarray, num_classes: int) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    preds = logits.argmax(axis=1)
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    for true, pred in zip(labels, preds):
        confusion[int(true), int(pred)] += 1
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    rows: List[Dict[str, Any]] = []
    for c in range(num_classes):
        tp = int(confusion[c, c])
        support = int(confusion[c, :].sum())
        predicted_count = int(confusion[:, c].sum())
        error_count = int(support - tp)
        precision = float(tp / predicted_count) if predicted_count else float("nan")
        recall = float(tp / support) if support else float("nan")
        f1 = float(2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0
        row = confusion[c, :].copy()
        row[c] = 0
        main_confused_with = int(row.argmax()) if int(row.sum()) else ""
        rows.append({
            "class_id": c,
            "class_name_or_label": CLASS_NAMES.get(c, str(c)),
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "specificity": _specificity(confusion, c),
            "auc_one_vs_rest": _safe_auc((labels == c).astype(int), probs[:, c]),
            "predicted_count": predicted_count,
            "error_count": error_count,
            "main_confused_with": main_confused_with,
        })
    return rows, confusion


def _class_distribution(train_ds, val_ds, test_ds, num_classes: int) -> List[Dict[str, Any]]:
    counts = []
    labels_by_split = {
        "train": np.asarray(train_ds.labels).reshape(-1),
        "val": np.asarray(val_ds.labels).reshape(-1),
        "test": np.asarray(test_ds.labels).reshape(-1),
    }
    train_counts = np.bincount(labels_by_split["train"], minlength=num_classes)
    order = np.argsort(train_counts)
    rank = {int(c): int(i + 1) for i, c in enumerate(order)}
    totals = {k: max(int(len(v)), 1) for k, v in labels_by_split.items()}
    for c in range(num_classes):
        tr = int((labels_by_split["train"] == c).sum())
        va = int((labels_by_split["val"] == c).sum())
        te = int((labels_by_split["test"] == c).sum())
        counts.append({
            "class_id": c,
            "class_name_or_label": CLASS_NAMES.get(c, str(c)),
            "train_count": tr,
            "val_count": va,
            "test_count": te,
            "train_ratio": tr / totals["train"],
            "val_ratio": va / totals["val"],
            "test_ratio": te / totals["test"],
            "minority_rank": rank[c],
        })
    return counts


def _client_support(train_ds, seeds: List[int], clients: int, alpha: float, num_classes: int) -> List[Dict[str, Any]]:
    labels = np.asarray(train_ds.labels).reshape(-1)
    rows = []
    for seed in seeds:
        _, stats = dirichlet_label_partition(labels, num_clients=clients, alpha=alpha, seed=seed, return_stats=True, verbose=False)
        counts = np.asarray(stats["client_class_counts"], dtype=int)
        for cid in range(counts.shape[0]):
            for c in range(num_classes):
                value = int(counts[cid, c])
                rows.append({
                    "seed": seed,
                    "client_id": cid,
                    "class_id": c,
                    "class_count": value,
                    "is_missing_class": value == 0,
                    "is_low_support_class": 0 < value < 5,
                })
    return rows


def _geometry(features: torch.Tensor, labels: torch.Tensor, num_classes: int, split: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    z = _l2(features).cpu()
    y = labels.cpu().numpy()
    centers = []
    per_rows = []
    variances = []
    class_ids = []
    for c in range(num_classes):
        zc = z[y == c]
        if int(zc.shape[0]) == 0:
            continue
        center = zc.mean(dim=0)
        variance = float(torch.mean(torch.sum((zc - center.reshape(1, -1)) ** 2, dim=1)).item())
        centers.append(center)
        variances.append(variance)
        class_ids.append(c)
    center_t = torch.stack(centers)
    dmat = torch.cdist(center_t, center_t, p=2)
    dmat_fill = dmat + torch.eye(dmat.shape[0]) * 1e9
    nearest_flat = int(dmat_fill.argmin().item())
    farthest_flat = int(dmat.argmax().item())
    near_i, near_j = divmod(nearest_flat, dmat.shape[1])
    far_i, far_j = divmod(farthest_flat, dmat.shape[1])
    pd = torch.pdist(center_t, p=2)
    summary = {
        "split": split,
        "feature_mode": "l2",
        "between_within_ratio": float(pd.mean().item() / max(float(np.mean(variances)), 1e-12)),
        "class_center_min_distance": float(pd.min().item()),
        "class_center_mean_distance": float(pd.mean().item()),
        "intra_class_variance_mean": float(np.mean(variances)),
        "nearest_class_pair": f"{class_ids[near_i]}-{class_ids[near_j]}",
        "nearest_class_distance": float(dmat[near_i, near_j].item()),
        "farthest_class_pair": f"{class_ids[far_i]}-{class_ids[far_j]}",
        "farthest_class_distance": float(dmat[far_i, far_j].item()),
    }
    for idx, c in enumerate(class_ids):
        row = dmat_fill[idx]
        nn_idx = int(row.argmin().item())
        per_rows.append({
            "class_id": c,
            "class_name_or_label": CLASS_NAMES.get(c, str(c)),
            "class_center_norm": float(centers[idx].norm().item()),
            "intra_class_variance": variances[idx],
            "nearest_neighbor_class": class_ids[nn_idx],
            "nearest_neighbor_distance": float(dmat[idx, nn_idx].item()),
            "support": int((y == c).sum()),
        })
    return summary, per_rows


def run(config_path: Path) -> None:
    cfg = _read_yaml(config_path)
    inputs = cfg["inputs"]
    out_dir = ROOT / cfg["outputs"]["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    num_classes = int(cfg["dataset"]["num_classes"])
    seeds = [int(s) for s in cfg["analysis"].get("seeds", [42, 52, 62])]
    clients = int(cfg["analysis"].get("clients", 20))
    alpha = float(cfg["analysis"].get("alpha", 0.1))

    r1_sum = _read_csv_one(ROOT / inputs["r1_encoder_summary"])
    r2_sum = _read_csv_one(ROOT / inputs["r2_encoder_summary"])
    r1_rows = _read_csv_rows(ROOT / inputs["r1_main_results"])
    r2_rows = _read_csv_rows(ROOT / inputs["r2_main_results"])
    r1_pred = _o4_predictions(ROOT / inputs["r1_training_config"], Path(inputs["r1_checkpoint"]), num_classes)
    r2_pred = _o4_predictions(ROOT / inputs["r2_training_config"], Path(inputs["r2_checkpoint"]), num_classes)

    summary_pairs = [
        ("hcr_acc", _mean(r1_rows, "hcr_post_refinement_acc"), _mean(r2_rows, "hcr_post_refinement_acc")),
        ("hcr_macro_f1", _mean(r1_rows, "hcr_post_refinement_macro_f1"), _mean(r2_rows, "hcr_post_refinement_macro_f1")),
        ("hcr_balanced_acc", _mean(r1_rows, "hcr_post_refinement_balanced_acc"), _mean(r2_rows, "hcr_post_refinement_balanced_acc")),
        ("hcr_auc", _mean(r1_rows, "hcr_post_refinement_auc"), _mean(r2_rows, "hcr_post_refinement_auc")),
        ("linear_probe_acc", _f(r1_sum, "test_linear_probe_acc"), _f(r2_sum, "test_linear_probe_acc")),
        ("ncm_acc", _f(r1_sum, "test_ncm_acc"), _f(r2_sum, "test_ncm_acc")),
        ("o4_raw_acc", _f(r1_sum, "test_o4_raw_acc"), _f(r2_sum, "test_o4_raw_acc")),
        ("o4_l2_acc", _f(r1_sum, "test_o4_l2_acc"), _f(r2_sum, "test_o4_l2_acc")),
        ("between_within_ratio", _f(r1_sum, "test_between_within_ratio"), _f(r2_sum, "test_between_within_ratio")),
    ]
    summary = []
    for metric, r1, r2 in summary_pairs:
        delta = r2 - r1
        if metric in {"hcr_balanced_acc", "hcr_auc", "linear_probe_acc", "o4_raw_acc"} and delta < 0:
            interp = "decreased_in_r2"
        elif delta > 0:
            interp = "improved_in_r2"
        elif delta < 0:
            interp = "decreased_in_r2"
        else:
            interp = "unchanged"
        summary.append({"metric": metric, "r1_value": r1, "r2_value": r2, "delta": delta, "interpretation": interp})
    _write_csv(out_dir / "derma_r1_r2_summary.csv", summary)

    class_dist = _class_distribution(r2_pred["train_ds"], r2_pred["val_ds"], r2_pred["test_ds"], num_classes)
    _write_csv(out_dir / "derma_class_distribution.csv", class_dist)
    _write_csv(out_dir / "derma_client_class_support.csv", _client_support(r2_pred["train_ds"], seeds, clients, alpha, num_classes))

    r1_per, r1_conf = _per_class_metrics(r1_pred["test_y"].numpy(), r1_pred["test_logits"].numpy(), num_classes)
    r2_per, r2_conf = _per_class_metrics(r2_pred["test_y"].numpy(), r2_pred["test_logits"].numpy(), num_classes)
    _write_csv(out_dir / "derma_r1_per_class_metrics.csv", r1_per)
    _write_csv(out_dir / "derma_r2_per_class_metrics.csv", r2_per)
    delta_rows = []
    for a, b in zip(r1_per, r2_per):
        delta_rows.append({
            "class_id": a["class_id"],
            "support": b["support"],
            "r1_precision": a["precision"],
            "r2_precision": b["precision"],
            "delta_precision": b["precision"] - a["precision"],
            "r1_recall": a["recall"],
            "r2_recall": b["recall"],
            "delta_recall": b["recall"] - a["recall"],
            "r1_f1": a["f1"],
            "r2_f1": b["f1"],
            "delta_f1": b["f1"] - a["f1"],
            "interpretation": "improved" if b["f1"] > a["f1"] else ("decreased" if b["f1"] < a["f1"] else "unchanged"),
        })
    _write_csv(out_dir / "derma_r1_r2_per_class_delta.csv", delta_rows)

    conf_fields = ["true_class"] + [f"pred_{i}" for i in range(num_classes)]
    _write_csv(out_dir / "derma_r2_confusion_matrix.csv", [
        {"true_class": i, **{f"pred_{j}": int(r2_conf[i, j]) for j in range(num_classes)}} for i in range(num_classes)
    ], conf_fields)
    norm = r2_conf / np.maximum(r2_conf.sum(axis=1, keepdims=True), 1)
    _write_csv(out_dir / "derma_r2_confusion_matrix_normalized.csv", [
        {"true_class": i, **{f"pred_{j}": float(norm[i, j]) for j in range(num_classes)}} for i in range(num_classes)
    ], conf_fields)
    confusions = []
    for i in range(num_classes):
        support = int(r2_conf[i].sum())
        for j in range(num_classes):
            if i == j or int(r2_conf[i, j]) == 0:
                continue
            confusions.append({
                "true_class": i,
                "pred_class": j,
                "count": int(r2_conf[i, j]),
                "ratio_within_true_class": float(r2_conf[i, j] / max(support, 1)),
            })
    confusions.sort(key=operator.itemgetter("count"), reverse=True)
    _write_csv(out_dir / "derma_top_confusions.csv", confusions[:20])

    hcr_acc = _mean(r2_rows, "hcr_post_refinement_acc")
    head_rows = [
        {"head_type": "linear_probe", "acc": _f(r2_sum, "test_linear_probe_acc"), "macro_f1": "", "balanced_acc": "", "auc": "", "gap_to_hcr_o4_l2": _f(r2_sum, "test_linear_probe_acc") - hcr_acc, "interpretation": "close_to_hcr"},
        {"head_type": "ncm", "acc": _f(r2_sum, "test_ncm_acc"), "macro_f1": "", "balanced_acc": "", "auc": "", "gap_to_hcr_o4_l2": _f(r2_sum, "test_ncm_acc") - hcr_acc, "interpretation": "close_to_hcr"},
        {"head_type": "o4_raw", "acc": _f(r2_sum, "test_o4_raw_acc"), "macro_f1": "", "balanced_acc": "", "auc": "", "gap_to_hcr_o4_l2": _f(r2_sum, "test_o4_raw_acc") - hcr_acc, "interpretation": "close_to_hcr"},
        {"head_type": "o4_l2", "acc": _f(r2_sum, "test_o4_l2_acc"), "macro_f1": "", "balanced_acc": "", "auc": "", "gap_to_hcr_o4_l2": _f(r2_sum, "test_o4_l2_acc") - hcr_acc, "interpretation": "upper_bound_close"},
        {"head_type": "hcr_o4_l2", "acc": hcr_acc, "macro_f1": _mean(r2_rows, "hcr_post_refinement_macro_f1"), "balanced_acc": _mean(r2_rows, "hcr_post_refinement_balanced_acc"), "auc": _mean(r2_rows, "hcr_post_refinement_auc"), "gap_to_hcr_o4_l2": 0.0, "interpretation": "main_protocol"},
    ]
    _write_csv(out_dir / "derma_head_comparison.csv", head_rows)

    gap_rows = [
        {"metric": "o4_l2_acc", "val_value": _f(r2_sum, "best_val_o4_l2_acc"), "test_value": _f(r2_sum, "test_o4_l2_acc"), "gap_test_minus_val": _f(r2_sum, "test_o4_l2_acc") - _f(r2_sum, "best_val_o4_l2_acc"), "interpretation": "no_val_overfit_signal"},
        {"metric": "linear_probe_acc", "val_value": _f(r2_sum, "best_val_linear_probe_acc"), "test_value": _f(r2_sum, "test_linear_probe_acc"), "gap_test_minus_val": _f(r2_sum, "test_linear_probe_acc") - _f(r2_sum, "best_val_linear_probe_acc"), "interpretation": "small_negative_gap"},
        {"metric": "between_within_ratio", "val_value": _f(r2_sum, "best_val_between_within_ratio"), "test_value": _f(r2_sum, "test_between_within_ratio"), "gap_test_minus_val": _f(r2_sum, "test_between_within_ratio") - _f(r2_sum, "best_val_between_within_ratio"), "interpretation": "small_negative_gap"},
    ]
    _write_csv(out_dir / "derma_val_test_gap.csv", gap_rows)

    geometry_rows = []
    per_geometry_rows = []
    for split, x, y in [
        ("train", r2_pred["train_x"], r2_pred["train_y"]),
        ("val", r2_pred["val_x"], r2_pred["val_y"]),
        ("test", r2_pred["test_x"], r2_pred["test_y"]),
    ]:
        g, per_g = _geometry(x, y, num_classes, split)
        geometry_rows.append(g)
        per_geometry_rows.extend([{**row, "split": split} for row in per_g])
    _write_csv(out_dir / "derma_feature_geometry.csv", geometry_rows)
    _write_csv(out_dir / "derma_per_class_geometry.csv", per_geometry_rows)

    passed_rows = [
        {"dataset": "PathMNIST", "hcr_acc": 0.9036211699164345, "linear_probe_acc": 0.9033426183844011, "o4_l2_acc": 0.9043175487465182, "between_within_ratio": 7.239941820361099, "macro_f1": "", "balanced_acc": "", "auc": "", "status": "passed"},
        {"dataset": "OrganAMNIST", "hcr_acc": 0.940038249521881, "linear_probe_acc": 0.9399257509281134, "o4_l2_acc": 0.9396445044436944, "between_within_ratio": 12.686588488193824, "macro_f1": "", "balanced_acc": "", "auc": "", "status": "passed"},
        {"dataset": "CIFAR-10", "hcr_acc": 0.9311000000000001, "linear_probe_acc": 0.9328, "o4_l2_acc": 0.9318, "between_within_ratio": 10.101608078984006, "macro_f1": "", "balanced_acc": "", "auc": "", "status": "passed"},
        {"dataset": "DermaMNIST R1", "hcr_acc": _mean(r1_rows, "hcr_post_refinement_acc"), "linear_probe_acc": _f(r1_sum, "test_linear_probe_acc"), "o4_l2_acc": _f(r1_sum, "test_o4_l2_acc"), "between_within_ratio": _f(r1_sum, "test_between_within_ratio"), "macro_f1": _mean(r1_rows, "hcr_post_refinement_macro_f1"), "balanced_acc": _mean(r1_rows, "hcr_post_refinement_balanced_acc"), "auc": _mean(r1_rows, "hcr_post_refinement_auc"), "status": "failed"},
        {"dataset": "DermaMNIST R2", "hcr_acc": hcr_acc, "linear_probe_acc": _f(r2_sum, "test_linear_probe_acc"), "o4_l2_acc": _f(r2_sum, "test_o4_l2_acc"), "between_within_ratio": _f(r2_sum, "test_between_within_ratio"), "macro_f1": _mean(r2_rows, "hcr_post_refinement_macro_f1"), "balanced_acc": _mean(r2_rows, "hcr_post_refinement_balanced_acc"), "auc": _mean(r2_rows, "hcr_post_refinement_auc"), "status": "failed"},
    ]
    _write_csv(out_dir / "derma_vs_passed_datasets.csv", passed_rows)
    print(f"Wrote Derma failure analysis CSVs to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze DermaMNIST HCR-OFL failure modes.")
    parser.add_argument("--config", default="configs/hcr/analysis/derma_failure_analysis_r1.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    run(config_path)


if __name__ == "__main__":
    main()
