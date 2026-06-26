"""Strict Figure 4 / Figure 6 experiment runner.

This script intentionally does not read any previous result CSVs.  Every row is
computed by loading data, constructing a fresh partition, training/evaluating
the requested methods, and aggregating over seeds.
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import torch
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.datasets import get_dataset_info, load_dataset_splits
from src.data.partition import dirichlet_label_partition, quantity_skew_partition
from src.fl.client import FLClient
from src.fl.fusion import param_fedavg
from src.fl.hcr_ofl import hcr_ofl_aggregate
from src.hcr.metrics import evaluate_model
from src.models.resnet import ResNet18ForMedMNIST
from src.utils.seed import set_seed


SEEDS = [42, 52, 62]
DIRICHLET_ALPHAS = [0.1, 0.3, 0.5, 1.0]
SEVERITY_TO_ALPHA = {
    "low": {"label": 1.0, "quantity": 10.0},
    "mid": {"label": 0.3, "quantity": 1.0},
    "high": {"label": 0.1, "quantity": 0.1},
}
DATASET_NAMES = ["pathmnist", "dermamnist", "cifar10", "organamnist"]


@dataclass(frozen=True)
class RunMetrics:
    acc: float
    balanced_acc: float
    macro_f1: float
    auc: float


def _dataset_label(name: str) -> str:
    mapping = {
        "pathmnist": "PathMNIST",
        "dermamnist": "DermaMNIST",
        "cifar10": "CIFAR10",
        "organamnist": "OrganAMNIST",
    }
    return mapping.get(name.lower(), name)


def _augmentation_config() -> Dict[str, Any]:
    return {
        "enabled": False,
        "random_horizontal_flip": 0.0,
        "random_rotation": 0.0,
        "random_crop_padding": 0,
        "color_jitter": 0.0,
        "random_affine": 0.0,
    }


def _model_fn(dataset_name: str, dropout: float):
    info = get_dataset_info(dataset_name)

    def build():
        # ResNet18ForMedMNIST uses torchvision resnet18(weights=None).
        return ResNet18ForMedMNIST(
            num_classes=info.num_classes,
            in_channels=info.in_channels,
            dropout=dropout,
        )

    return build


def _load_splits(dataset_name: str, image_size: int | None):
    data_path = ROOT / "data" / f"{dataset_name}.npz"
    kwargs: Dict[str, Any] = {
        "dataset_name": dataset_name,
        "data_root": str(ROOT / "data"),
        "download": False,
        "augmentation_config": _augmentation_config(),
        "image_size": image_size,
    }
    if dataset_name != "cifar10" and data_path.exists():
        kwargs["data_path"] = str(data_path)
    if dataset_name == "cifar10":
        kwargs.update(
            {
                "source": "local_archive",
                "data_format": "cifar10_tar_gz",
                "archive_path": str(ROOT / "data" / "cifar-10-python.tar.gz"),
                "extract_root": str(ROOT / "data"),
            }
        )
    return load_dataset_splits(**kwargs)


def _subset(dataset, indices: Sequence[int]):
    return Subset(dataset, np.asarray(indices, dtype=int).tolist())


def _calibration_split(val_dataset, seed: int, total_size: int) -> tuple[Subset, Subset]:
    rng = np.random.default_rng(seed + 9173)
    total = min(int(total_size), len(val_dataset))
    if total < 4:
        raise ValueError("calibration split requires at least 4 validation samples")
    idx = rng.permutation(len(val_dataset))[:total]
    train_n = max(1, int(round(total * 0.6)))
    val_n = max(1, total - train_n)
    return _subset(val_dataset, idx[:train_n]), _subset(val_dataset, idx[train_n : train_n + val_n])


def _to_metrics(metrics: Dict[str, Any]) -> RunMetrics:
    return RunMetrics(
        acc=float(metrics.get("acc", metrics.get("accuracy", float("nan")))),
        balanced_acc=float(metrics.get("balanced_acc", float("nan"))),
        macro_f1=float(metrics.get("macro_f1", float("nan"))),
        auc=float(metrics.get("auc", float("nan"))),
    )


def _mean_metric(items: Sequence[RunMetrics]) -> RunMetrics:
    return RunMetrics(
        acc=float(np.nanmean([x.acc for x in items])),
        balanced_acc=float(np.nanmean([x.balanced_acc for x in items])),
        macro_f1=float(np.nanmean([x.macro_f1 for x in items])),
        auc=float(np.nanmean([x.auc for x in items])),
    )


def _summarize(items: Sequence[RunMetrics]) -> Dict[str, float]:
    return {
        "mean_acc": float(np.nanmean([x.acc for x in items])),
        "mean_balanced_acc": float(np.nanmean([x.balanced_acc for x in items])),
        "mean_macro_f1": float(np.nanmean([x.macro_f1 for x in items])),
        "mean_auc": float(np.nanmean([x.auc for x in items])),
        "std_acc": float(np.nanstd([x.acc for x in items], ddof=1)) if len(items) > 1 else 0.0,
        "std_balanced_acc": float(np.nanstd([x.balanced_acc for x in items], ddof=1)) if len(items) > 1 else 0.0,
    }


def _make_clients(
    *,
    dataset_name: str,
    train_dataset,
    client_indices: Sequence[Sequence[int]],
    model_fn,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> List[FLClient]:
    clients: List[FLClient] = []
    for cid, indices in enumerate(client_indices):
        if len(indices) == 0:
            continue
        clients.append(
            FLClient(
                cid=cid,
                model_fn=model_fn,
                train_dataset=train_dataset,
                indices=indices,
                device=device,
                batch_size=batch_size,
                augmentation_config=_augmentation_config(),
                num_workers=num_workers,
            )
        )
    if not clients:
        raise RuntimeError(f"{dataset_name}: partition produced no non-empty clients")
    return clients


def _strict_hcr_config(dataset_name: str, num_classes: int, batch_size: int, eval_batch_size: int) -> Dict[str, Any]:
    return {
        "experiment": {"name": "strict_hcr_ofl", "synthetic_seed": 42},
        "model": {"num_classes": int(num_classes), "backbone": "resnet18"},
        "calibration": {
            "batch_size": int(batch_size),
            "eval_batch_size": int(eval_batch_size),
            "head_recovery_epochs": 0,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "label_smoothing": 0.0,
            "class_balanced_sampling": True,
        },
        "hcr": {
            "enabled": True,
            "algorithm": "l2_o4_lda",
            "feature_mode": "l2",
            "l2_eps": 1e-12,
            "statistical_object": "O4",
            "covariance": "shared",
        },
        "hybrid": {
            "enabled": True,
            "method_name": "HCR-OFL",
            "algorithm": "l2_o4_lda",
            "encoder_source": "resnet18_weights_none",
            "encoder_mode": "frozen",
            "feature_mode": "l2",
            "l2_eps": 1e-12,
            "statistical_object": "O4",
            "covariance_type": "shared",
            "residual_enabled": False,
            "residual_reliability_mode": "disabled_strict_one_shot",
            "weighted_stats_enabled": False,
            "skip_local_training": True,
            "compute_class_outer": True,
            "covariance_mode": "diag",
            "covariance_shrinkage": 0.3,
            "covariance_ridge": 1e-3,
            "covariance_max_condition": 1e5,
            "prior_mode": "empirical",
            "prior_temperature": 1.0,
            "stats_batch_size": int(eval_batch_size),
            "num_workers": 0,
            "refinement_enabled": False,
            "virtual_head_enabled": False,
            "calibration_head_enabled": False,
            "refinement_validation_selection_enabled": False,
        },
        "dataset": {"name": dataset_name, "num_clients": 20},
    }


def _train_client_states(
    *,
    clients: Sequence[FLClient],
    initial_state: Dict[str, torch.Tensor],
    epochs: int,
    lr: float,
    weight_decay: float,
    proximal_enabled: bool,
    prox_mu: float,
    method: str,
) -> tuple[List[Dict[str, torch.Tensor]], List[Dict[str, Any]]]:
    states: List[Dict[str, torch.Tensor]] = []
    metas: List[Dict[str, Any]] = []
    for pos, client in enumerate(clients, start=1):
        print(
            f"[strict] {method}: local train client {client.cid} "
            f"({pos}/{len(clients)}), n={client.client_stats['num_samples']}",
            flush=True,
        )
        state, meta = client.local_train(
            initial_state,
            epochs=int(epochs),
            lr=float(lr),
            weight_decay=float(weight_decay),
            prox_mu=float(prox_mu),
            proximal_enabled=bool(proximal_enabled),
            optimizer_type="adamw",
            label_smoothing=0.0,
        )
        states.append(state)
        metas.append(meta)
    return states, metas


def _evaluate_state(model_fn, state: Dict[str, torch.Tensor], test_dataset, device, batch_size: int, num_classes: int) -> RunMetrics:
    model = model_fn().to(device)
    model.load_state_dict({k: (v.to(device) if torch.is_tensor(v) else v) for k, v in state.items()}, strict=True)
    metrics = evaluate_model(model, test_dataset, device=device, batch_size=batch_size, num_classes=num_classes)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return _to_metrics(metrics)


def _run_methods_for_seed(
    *,
    dataset_name: str,
    train_dataset,
    val_dataset,
    test_dataset,
    client_indices: Sequence[Sequence[int]],
    seed: int,
    methods: Sequence[str],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, RunMetrics]:
    info = get_dataset_info(dataset_name)
    model_fn = _model_fn(dataset_name, dropout=float(args.dropout))
    clients = _make_clients(
        dataset_name=dataset_name,
        train_dataset=train_dataset,
        client_indices=client_indices,
        model_fn=model_fn,
        device=device,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
    )
    set_seed(seed)
    reference_model = model_fn().to(device)
    reference_state = {k: v.detach().cpu().clone() for k, v in reference_model.state_dict().items()}
    del reference_model
    out: Dict[str, RunMetrics] = {}

    if "HCR-OFL" in methods:
        cal_train, cal_val = _calibration_split(val_dataset, seed, total_size=int(args.calibration_size))
        config = _strict_hcr_config(dataset_name, info.num_classes, int(args.batch_size), int(args.eval_batch_size))
        result = hcr_ofl_aggregate(
            model_fn=model_fn,
            reference_state=copy.deepcopy(reference_state),
            clients=clients,
            client_states=[],
            metas=[dict(client.client_stats) for client in clients],
            calibration_train_dataset=cal_train,
            calibration_val_dataset=cal_val,
            eval_dataset=test_dataset,
            config=config,
            device=device,
            num_classes=info.num_classes,
        )
        out["HCR-OFL"] = _to_metrics(result.final_eval_metrics or {})

    needs_nonprox = "Local-only" in methods or "FedAvg" in methods
    if needs_nonprox:
        states, metas = _train_client_states(
            clients=clients,
            initial_state=copy.deepcopy(reference_state),
            epochs=int(args.local_epochs),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            proximal_enabled=False,
            prox_mu=0.0,
            method="Local-only/FedAvg",
        )
    else:
        states, metas = [], []

    if "Local-only" in methods:
        client_metrics = [
            _evaluate_state(model_fn, state, test_dataset, device, int(args.eval_batch_size), info.num_classes)
            for state in states
        ]
        out["Local-only"] = _mean_metric(client_metrics)
        del client_metrics

    if "FedAvg" in methods:
        fused = param_fedavg(copy.deepcopy(reference_state), states, metas, device="cpu")
        out["FedAvg"] = _evaluate_state(model_fn, fused, test_dataset, device, int(args.eval_batch_size), info.num_classes)
        del fused
    del states, metas

    if "FedProx" in methods:
        states, metas = _train_client_states(
            clients=clients,
            initial_state=copy.deepcopy(reference_state),
            epochs=int(args.local_epochs),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            proximal_enabled=True,
            prox_mu=float(args.prox_mu),
            method="FedProx",
        )
        fused = param_fedavg(copy.deepcopy(reference_state), states, metas, device="cpu")
        out["FedProx"] = _evaluate_state(model_fn, fused, test_dataset, device, int(args.eval_batch_size), info.num_classes)
        del states, metas, fused

    del clients, reference_state
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _combined_label_quantity_partition(
    labels: np.ndarray,
    *,
    num_clients: int,
    label_alpha: float,
    quantity_alpha: float,
    seed: int,
) -> List[np.ndarray]:
    """Partition with simultaneous label and quantity skew.

    Quantity skew sets client target capacities. Label skew then allocates each
    class with probabilities tilted by those capacities, preserving all samples.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels).reshape(-1)
    num_classes = int(labels.max() + 1)
    capacities = rng.dirichlet(float(quantity_alpha) * np.ones(int(num_clients)))
    capacities = np.clip(capacities, 1e-12, None)
    client_indices: List[list[int]] = [[] for _ in range(int(num_clients))]
    for c in range(num_classes):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        probs = rng.dirichlet(float(label_alpha) * np.ones(int(num_clients)))
        probs = probs * capacities
        probs = probs / probs.sum()
        counts = rng.multinomial(len(idx), probs)
        start = 0
        for cid, count in enumerate(counts):
            if count > 0:
                client_indices[cid].extend(idx[start : start + int(count)].tolist())
            start += int(count)
    out = []
    for indices in client_indices:
        arr = np.asarray(indices, dtype=int)
        rng.shuffle(arr)
        out.append(arr)
    return out


def _write_rows(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _parse_csv_values(value: str | None, cast):
    if value is None or str(value).strip() == "":
        return None
    return [cast(item.strip()) for item in str(value).split(",") if item.strip()]


def run_dirichlet_sweep(args: argparse.Namespace, device: torch.device) -> List[Dict[str, Any]]:
    dataset_name = str(args.dirichlet_dataset).lower()
    train_dataset, val_dataset, test_dataset = _load_splits(dataset_name, args.image_size)
    labels = np.asarray(train_dataset.labels).reshape(-1)
    rows: List[Dict[str, Any]] = []
    methods = ["Local-only", "FedAvg", "FedProx", "HCR-OFL"]
    selected_alphas = _parse_csv_values(args.alphas, float) or DIRICHLET_ALPHAS
    selected_seeds = _parse_csv_values(args.seeds, int) or SEEDS
    for alpha in selected_alphas:
        per_method: Dict[str, List[RunMetrics]] = {method: [] for method in methods}
        for seed in selected_seeds:
            print(f"[strict] Dirichlet alpha={alpha} seed={seed}", flush=True)
            set_seed(seed)
            client_indices, _ = dirichlet_label_partition(
                labels,
                num_clients=int(args.num_clients),
                alpha=float(alpha),
                seed=seed,
                return_stats=True,
                verbose=False,
            )
            metrics = _run_methods_for_seed(
                dataset_name=dataset_name,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                test_dataset=test_dataset,
                client_indices=client_indices,
                seed=seed,
                methods=methods,
                args=args,
                device=device,
            )
            for method, item in metrics.items():
                per_method[method].append(item)
        for method in methods:
            summary = _summarize(per_method[method])
            rows.append({"alpha": alpha, "method": method, **summary})
    return rows


def run_partition_scan(args: argparse.Namespace, device: torch.device) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    methods = ["Local-only", "FedAvg", "HCR-OFL"]
    selected_datasets = _parse_csv_values(args.datasets, str) or DATASET_NAMES
    selected_levels = _parse_csv_values(args.skew_levels, str) or list(SEVERITY_TO_ALPHA.keys())
    selected_seeds = _parse_csv_values(args.seeds, int) or SEEDS
    for dataset_name in [str(x).lower() for x in selected_datasets]:
        train_dataset, val_dataset, test_dataset = _load_splits(dataset_name, args.image_size)
        labels = np.asarray(train_dataset.labels).reshape(-1)
        for skew_level in selected_levels:
            spec = SEVERITY_TO_ALPHA[str(skew_level).lower()]
            per_method: Dict[str, List[RunMetrics]] = {method: [] for method in methods}
            label_alpha = float(spec["label"])
            quantity_alpha = float(spec["quantity"])
            for seed in selected_seeds:
                print(
                    f"[strict] Partition scan dataset={dataset_name} level={skew_level} seed={seed} "
                    f"label_alpha={label_alpha} quantity_alpha={quantity_alpha}",
                    flush=True,
                )
                set_seed(seed)
                client_indices = _combined_label_quantity_partition(
                    labels,
                    num_clients=int(args.num_clients),
                    label_alpha=label_alpha,
                    quantity_alpha=quantity_alpha,
                    seed=seed,
                )
                metrics = _run_methods_for_seed(
                    dataset_name=dataset_name,
                    train_dataset=train_dataset,
                    val_dataset=val_dataset,
                    test_dataset=test_dataset,
                    client_indices=client_indices,
                    seed=seed,
                    methods=methods,
                    args=args,
                    device=device,
                )
                for method, item in metrics.items():
                    per_method[method].append(item)
            summaries = {method: _summarize(per_method[method]) for method in methods}
            fedavg_bacc = summaries["FedAvg"]["mean_balanced_acc"]
            local_bacc = summaries["Local-only"]["mean_balanced_acc"]
            for method in methods:
                summary = summaries[method]
                rows.append(
                    {
                        "dataset": _dataset_label(dataset_name),
                        "skew_level": skew_level,
                        "label_skew": label_alpha,
                        "quantity_skew": quantity_alpha,
                        "method": method,
                        "mean_acc": summary["mean_acc"],
                        "mean_balanced_acc": summary["mean_balanced_acc"],
                        "mean_macro_f1": summary["mean_macro_f1"],
                        "mean_auc": summary["mean_auc"],
                        "gap_to_fedavg": summary["mean_balanced_acc"] - fedavg_bacc,
                        "gap_to_local": summary["mean_balanced_acc"] - local_bacc,
                        "std_acc": summary["std_acc"],
                        "std_balanced_acc": summary["std_balanced_acc"],
                    }
                )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run strict HCR-OFL heterogeneity experiments.")
    parser.add_argument("--which", choices=["all", "dirichlet", "partition"], default="all")
    parser.add_argument("--dirichlet-dataset", default="pathmnist")
    parser.add_argument("--seeds", default=None, help="Comma-separated seed override, e.g. 42,52,62.")
    parser.add_argument("--alphas", default=None, help="Comma-separated Dirichlet alpha override.")
    parser.add_argument("--datasets", default=None, help="Comma-separated partition-scan datasets.")
    parser.add_argument("--skew-levels", default=None, help="Comma-separated partition-scan levels.")
    parser.add_argument("--num-clients", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--calibration-size", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--prox-mu", type=float, default=0.003)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--output-dir", default=str(ROOT / "outputs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[strict] device={device}", flush=True)
    start = time.time()
    out_dir = Path(args.output_dir)

    if args.which in {"all", "dirichlet"}:
        rows = run_dirichlet_sweep(args, device)
        _write_rows(
            out_dir / "dirichlet_sweep.csv",
            rows,
            [
                "alpha",
                "method",
                "mean_acc",
                "mean_balanced_acc",
                "mean_macro_f1",
                "mean_auc",
                "std_acc",
                "std_balanced_acc",
            ],
        )
        print(f"[strict] wrote {out_dir / 'dirichlet_sweep.csv'}", flush=True)

    if args.which in {"all", "partition"}:
        rows = run_partition_scan(args, device)
        _write_rows(
            out_dir / "partition_severity_scan.csv",
            rows,
            [
                "dataset",
                "skew_level",
                "label_skew",
                "quantity_skew",
                "method",
                "mean_acc",
                "mean_balanced_acc",
                "mean_macro_f1",
                "mean_auc",
                "gap_to_fedavg",
                "gap_to_local",
                "std_acc",
                "std_balanced_acc",
            ],
        )
        print(f"[strict] wrote {out_dir / 'partition_severity_scan.csv'}", flush=True)

    print(f"[strict] complete in {(time.time() - start) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
