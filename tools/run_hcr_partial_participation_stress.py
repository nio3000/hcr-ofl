from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import run_hcr
from src.data.datasets import DATASET_LOADERS, get_dataset_info
from src.hcr.feature_stats import aggregate_feature_stats, build_lda_head_from_stats, compute_client_feature_stats
from src.models.resnet import ResNet18ForMedMNIST, ResNet34ForMedMNIST


CONFIGS = [
    ROOT / "configs/hcr/stress_tests/partial_participation/pathmnist_labelskew_partial_participation.yaml",
    ROOT / "configs/hcr/stress_tests/partial_participation/dermamnist_labelskew_partial_participation.yaml",
]
FIELDS = [
    "dataset",
    "skew_type",
    "alpha",
    "participation_rate",
    "partition_seed",
    "participation_seed",
    "num_clients_total",
    "num_clients_participated",
    "balanced_acc",
    "macro_f1",
    "source",
    "status",
    "notes",
]


class IndexSubset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices: list[int]):
        self.dataset = dataset
        self.indices = [int(i) for i in np.asarray(indices).reshape(-1).tolist()]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        return self.dataset[self.indices[int(index)]]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def first_value(row: dict[str, str], names: list[str]) -> str:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return str(value)
    return ""


def main_rows_for_seed(config: dict[str, Any], seed: int) -> tuple[str, str, str]:
    rows = read_csv(ROOT / config["main_protocol_result"])
    dataset = str(config["dataset"]).lower()
    selected = None
    for row in rows:
        haystack = " ".join(str(v) for v in row.values()).lower()
        row_seed = first_value(row, ["partition_seed", "seed", "data_seed"])
        if row_seed and row_seed != str(seed):
            continue
        if dataset.replace("-", "") in haystack.replace("-", "") or selected is None:
            selected = row
            if dataset.replace("-", "") in haystack.replace("-", ""):
                break
    if selected is None:
        return "", "", "main_protocol_missing"
    bal = first_value(
        selected,
        [
            "balanced_acc",
            "hcr_pre_refinement_balanced_acc",
            "hcr_post_refinement_balanced_acc",
            "mean_balanced_acc",
            "accuracy",
        ],
    )
    f1 = first_value(selected, ["macro_f1", "hcr_pre_refinement_macro_f1", "hcr_post_refinement_macro_f1"])
    return bal, f1, "frozen_main_protocol"


def format_float(value: float | str) -> str:
    if value == "":
        return ""
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return value
    try:
        arr = np.asarray(value)
        if arr.shape != ():
            value = float(np.nanmean(arr))
        else:
            value = float(arr)
    except Exception:
        pass
    return f"{value:.6g}"


def result_rows(config: dict[str, Any]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    total = int(config.get("num_clients_total", 20))
    for rate in config["participation_rates"]:
        for partition_seed in config["partition_seeds"]:
            for participation_seed in config["participation_sampling_seeds"]:
                participated = max(1, math.ceil(float(rate) * total))
                if float(rate) == 1.0:
                    bal, f1, source = main_rows_for_seed(config, int(partition_seed))
                    status = "completed" if bal else "missing_baseline"
                    notes = "Full participation reproduces the frozen main-protocol row."
                else:
                    bal, f1, source = "", "", "not_run"
                    status = "not_run"
                    notes = "Real partial-participation execution is still required; no surrogate value is written."
                out.append(
                    {
                        "dataset": str(config["dataset"]),
                        "skew_type": str(config["skew_type"]),
                        "alpha": str(config["alpha"]),
                        "participation_rate": str(rate),
                        "partition_seed": str(partition_seed),
                        "participation_seed": str(participation_seed),
                        "num_clients_total": str(total),
                        "num_clients_participated": str(participated),
                        "balanced_acc": bal,
                        "macro_f1": f1,
                        "source": source,
                        "status": status,
                        "notes": notes,
                    }
                )
    return out


def _base_config_path(dataset: str) -> Path:
    if dataset.lower() == "pathmnist":
        return ROOT / "configs/hcr/main_protocol/pathmnist_labelskew_hcr_l2_o4_feature_separable.yaml"
    if dataset.lower() == "dermamnist":
        return ROOT / "configs/hcr/main_protocol/dermamnist_labelskew_hcr_l2_o4_feature_separable_r2_drw_ablation_r2_selected.yaml"
    raise ValueError(f"Unsupported dataset for partial stress: {dataset}")


def _load_splits(dataset: str, data_root: str):
    loader = DATASET_LOADERS[dataset.lower()]
    return loader(data_root)


def _labels(dataset) -> np.ndarray:
    labels = getattr(dataset, "labels", None)
    if labels is None:
        labels = getattr(dataset, "targets", None)
    if labels is None:
        raise ValueError("Dataset has neither labels nor targets.")
    return np.asarray(labels).reshape(-1)


def _checkpoint_path(base: dict[str, Any]) -> Path:
    init = base.get("initialization", {})
    path = init.get("checkpoint_path") or init.get("path")
    if not path:
        raise ValueError("Base config lacks initialization.checkpoint_path.")
    return ROOT / path


def _load_model(base: dict[str, Any], dataset: str, device: torch.device) -> torch.nn.Module:
    info = get_dataset_info(dataset)
    model_cfg = base.get("model", {})
    backbone = str(model_cfg.get("backbone", model_cfg.get("architecture", "resnet18"))).lower()
    cls = ResNet34ForMedMNIST if backbone == "resnet34" else ResNet18ForMedMNIST
    model = cls(
        num_classes=int(model_cfg.get("num_classes", info.num_classes)),
        in_channels=int(model_cfg.get("in_channels", info.in_channels)),
        dropout=float(model_cfg.get("dropout", 0.4)),
    )
    ckpt = torch.load(_checkpoint_path(base), map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


def _set_linear_head(model: torch.nn.Module, weight: torch.Tensor, bias: torch.Tensor) -> None:
    linear = None
    for module in model.modules():
        if isinstance(module, torch.nn.Linear) and module.out_features == weight.shape[0]:
            linear = module
    if linear is None:
        raise ValueError("Could not locate classifier Linear layer for LDA head replacement.")
    linear.weight.data.copy_(weight.to(dtype=linear.weight.dtype, device=linear.weight.device))
    linear.bias.data.copy_(bias.to(dtype=linear.bias.dtype, device=linear.bias.device))


def _lda_weight_bias(head: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(head, tuple):
        return head[0], head[1]
    if isinstance(head, dict):
        for wk in ["weight", "classifier.weight", "fc.weight"]:
            for bk in ["bias", "classifier.bias", "fc.bias"]:
                if wk in head and bk in head:
                    return head[wk], head[bk]
    weight = getattr(head, "weight", None)
    bias = getattr(head, "bias", None)
    if weight is not None and bias is not None:
        return weight, bias
    raise ValueError(f"Unsupported LDA head return type: {type(head)!r}")


def _run_real_partial(config: dict[str, Any]) -> list[dict[str, str]]:
    dataset_name = str(config["dataset"]).lower()
    base = run_hcr.load_config(_base_config_path(dataset_name))
    data_root = base.get("dataset", {}).get("data_root", "data")
    train_dataset, _val_dataset, test_dataset = _load_splits(dataset_name, data_root)
    labels = _labels(train_dataset)
    info = get_dataset_info(dataset_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(base.get("evaluation", {}).get("batch_size", 256))
    num_workers = int(base.get("evaluation", {}).get("num_workers", 0))
    feature_mode = str(config.get("feature_mode", "l2")).lower()
    hcr_cfg = base.get("hcr", {})
    ridge = float(hcr_cfg.get("ridge", hcr_cfg.get("covariance_ridge", 1e-3)))
    cov_shrinkage = float(hcr_cfg.get("cov_shrinkage", hcr_cfg.get("shrinkage", 0.3)))
    prior_temperature = float(hcr_cfg.get("prior_temperature", 1.0))

    out: list[dict[str, str]] = []
    total = int(config.get("num_clients_total", base.get("federated", {}).get("num_clients", 20)))
    for partition_seed in config["partition_seeds"]:
        partition_result = run_hcr._partition_train_indices(labels, base, int(partition_seed))
        client_indices = partition_result[0] if isinstance(partition_result, tuple) else partition_result
        if len(client_indices) != total:
            total = len(client_indices)
        base_model = _load_model(base, dataset_name, device)
        client_stats_by_id = {}
        for cid, indices in enumerate(client_indices):
            if len(indices) == 0:
                continue
            subset = IndexSubset(train_dataset, list(indices))
            client_stats_by_id[int(cid)] = compute_client_feature_stats(
                model=base_model,
                dataset_or_loader=subset,
                cid=cid,
                num_classes=info.num_classes,
                device=device,
                batch_size=batch_size,
                num_workers=num_workers,
                compute_class_outer=True,
                feature_mode=feature_mode,
            )
        for rate in config["participation_rates"]:
            participated = max(1, math.ceil(float(rate) * total))
            for participation_seed in config["participation_sampling_seeds"]:
                rng = random.Random(int(participation_seed))
                selected = list(range(total))
                if participated < total:
                    selected = sorted(rng.sample(selected, participated))
                selected_stats = [client_stats_by_id[i] for i in selected if i in client_stats_by_id]
                if not selected_stats:
                    raise ValueError("No non-empty participating clients were selected.")
                stats = aggregate_feature_stats(
                    selected_stats,
                    num_classes=info.num_classes,
                    covariance_shrinkage=cov_shrinkage,
                    ridge=ridge,
                )
                head = build_lda_head_from_stats(
                    stats,
                    covariance_mode="diag",
                    ridge=ridge,
                    prior_temperature=prior_temperature,
                    prior_mode="empirical",
                    max_condition=1e5,
                )
                weight, bias = _lda_weight_bias(head)
                model = _load_model(base, dataset_name, device)
                _set_linear_head(model, weight, bias)
                metrics = run_hcr.evaluate_model(
                    model,
                    test_dataset,
                    device=device,
                    batch_size=batch_size,
                    num_classes=info.num_classes,
                )
                out.append(
                    {
                        "dataset": str(config["dataset"]),
                        "skew_type": str(config["skew_type"]),
                        "alpha": str(config["alpha"]),
                        "participation_rate": str(rate),
                        "partition_seed": str(partition_seed),
                        "participation_seed": str(participation_seed),
                        "num_clients_total": str(total),
                        "num_clients_participated": str(participated),
                        "balanced_acc": format_float(metrics.get("balanced_acc", "")),
                        "macro_f1": format_float(metrics.get("macro_f1", "")),
                        "source": "real_partial_o4_l2_aggregation",
                        "status": "completed",
                        "notes": "Only sampled client O4 statistics were aggregated; refinement and residual reliability were disabled.",
                    }
                )
    return out


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["participation_rate"])].append(row)
    summary = []
    for (dataset, rate), group in sorted(grouped.items()):
        vals = []
        for row in group:
            try:
                vals.append(float(row["balanced_acc"]))
            except ValueError:
                pass
        summary.append(
            {
                "dataset": dataset,
                "participation_rate": rate,
                "n_completed": str(sum(r["status"] == "completed" for r in group)),
                "n_not_run": str(sum(r["status"] == "not_run" for r in group)),
                "balanced_acc_mean": format_float(mean(vals)) if vals else "",
                "balanced_acc_std": format_float(pstdev(vals)) if len(vals) > 1 else ("0" if len(vals) == 1 else ""),
                "status": "completed" if vals and not any(r["status"] == "not_run" for r in group) else "incomplete",
            }
        )
    return summary


def write_summary(summary: list[dict[str, str]]) -> None:
    path = ROOT / "outputs/hcr_partial_participation_summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "participation_rate", "n_completed", "n_not_run", "balanced_acc_mean", "balanced_acc_std", "status"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)

    md = [
        "| dataset | participation rate | completed | not run | balanced acc mean | balanced acc std | status |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary:
        md.append(
            f"| {row['dataset']} | {row['participation_rate']} | {row['n_completed']} | {row['n_not_run']} | {row['balanced_acc_mean']} | {row['balanced_acc_std']} | {row['status']} |"
        )
    (ROOT / "tables").mkdir(exist_ok=True)
    (ROOT / "tables/hcr_partial_participation_stress_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    tex = [
        "\\begin{tabular}{lrrrrl}",
        "\\toprule",
        "Dataset & Rate & Completed & Not run & Balanced acc & Status \\\\",
        "\\midrule",
    ]
    for row in summary:
        tex.append(
            f"{row['dataset']} & {row['participation_rate']} & {row['n_completed']} & {row['n_not_run']} & {row['balanced_acc_mean']} & {row['status']} \\\\"
        )
    tex += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "tables/hcr_partial_participation_stress_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="*", default=[str(p) for p in CONFIGS])
    parser.add_argument("--real", action="store_true", help="run real partial-participation O4-L2 aggregation")
    args = parser.parse_args()

    all_rows: list[dict[str, str]] = []
    for config_path in args.configs:
        config = load_config(Path(config_path))
        rows = _run_real_partial(config) if args.real else result_rows(config)
        write_csv(ROOT / config["output_csv"], rows)
        all_rows.extend(rows)
    write_summary(summarize(all_rows))


if __name__ == "__main__":
    main()
