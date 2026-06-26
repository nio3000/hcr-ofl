"""Build a supervised oracle encoder upper-bound checkpoint for HCR-OFL.

This script is intentionally NOT a main-method training protocol.  It trains a
centralized supervised ResNet18 on the target training split and uses the
validation split only for checkpoint selection.  The test split is used only for
final reporting.  The resulting checkpoint should be used as an *oracle encoder
upper bound* to answer whether HCR-OFL's statistical boundary reconstruction can
reach high accuracy when the shared encoder is strong enough.

Typical use:

    python scripts/build_oracle_encoder_upper_bound.py \
        --config configs/oracle/pathmnist_oracle_encoder.yaml

Then run HCR-OFL with:

    initialization:
      checkpoint_path: "checkpoints/pathmnist_resnet18_oracle_encoder.pt"
      strict: false
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.datasets import get_dataset_info, load_dataset_splits
from src.models.resnet import ResNet18ForMedMNIST
from src.hcr.metrics import evaluate_model


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    val_acc: float
    val_macro_f1: float
    val_balanced_acc: float
    val_auc: float
    val_nll: float
    val_hard_score: float
    lr: float
    best: bool


def load_config(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config {path} must contain a YAML mapping")
    for section in ("experiment", "dataset", "model", "oracle", "output"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Config section '{section}' must be an indented YAML mapping")
    return config


def resolve_path(value: str | Path | None) -> str | None:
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
    torch.backends.cudnn.benchmark = bool(torch.cuda.is_available())


def augmentation_config(config: Dict[str, Any]) -> Dict[str, Any]:
    oracle_cfg = config.get("oracle", {})
    enabled = bool(oracle_cfg.get("augmentation", True))
    return {
        "enabled": enabled,
        "random_horizontal_flip": float(oracle_cfg.get("random_horizontal_flip", 0.5 if enabled else 0.0)),
        "random_rotation": float(oracle_cfg.get("random_rotation", 10 if enabled else 0.0)),
        "color_jitter": float(oracle_cfg.get("color_jitter", 0.0)),
        "random_affine": float(oracle_cfg.get("random_affine", 0.0)),
    }


def make_model(config: Dict[str, Any], dataset_name: str) -> Tuple[nn.Module, int]:
    info = get_dataset_info(dataset_name)
    model_cfg = config.get("model", {})
    num_classes = int(model_cfg.get("num_classes", info.num_classes))
    in_channels = int(model_cfg.get("in_channels", info.in_channels))
    dropout = float(model_cfg.get("dropout", 0.4))
    model = ResNet18ForMedMNIST(num_classes=num_classes, in_channels=in_channels, dropout=dropout)
    return model, num_classes


def maybe_subset(dataset, max_samples: int | None, seed: int):
    if max_samples is None or int(max_samples) <= 0 or int(max_samples) >= len(dataset):
        return dataset
    rng = np.random.default_rng(int(seed))
    indices = rng.permutation(len(dataset))[: int(max_samples)]
    return Subset(dataset, indices.tolist())


def unwrap_metric(metrics: Dict[str, Any], key: str) -> float:
    if key == "acc":
        return float(metrics.get("acc", metrics.get("accuracy", float("nan"))))
    return float(metrics.get(key, float("nan")))


def current_lr(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0].get("lr", 0.0))


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    label_smoothing: float,
    scaler: GradScaler | None,
    use_amp: bool,
    grad_clip: float,
) -> float:
    model.train()
    losses = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = torch.as_tensor(y, dtype=torch.long, device=device).reshape(-1)
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None and use_amp:
            with autocast(enabled=True):
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=float(label_smoothing))
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip))
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=float(label_smoothing))
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip))
            optimizer.step()
        losses.append(float(loss.detach().cpu().item()))
    return float(np.mean(losses)) if losses else float("nan")


def save_checkpoint(
    path: Path,
    model: nn.Module,
    *,
    config: Dict[str, Any],
    dataset_name: str,
    num_classes: int,
    epoch: int,
    val_metrics: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "meta": {
            "kind": "centralized_supervised_oracle_encoder_upper_bound",
            "dataset": dataset_name,
            "num_classes": int(num_classes),
            "seed": int(config.get("experiment", {}).get("seed", 2026)),
            "epoch": int(epoch),
            "uses_train_split": True,
            "uses_val_for_selection": True,
            "uses_test_split": False,
            "not_main_method": True,
            "intended_use": "HCR-OFL oracle encoder upper bound only",
            "source_config": str(config.get("_source_config", "")),
            "val_acc": unwrap_metric(val_metrics, "acc"),
            "val_hard_score": unwrap_metric(val_metrics, "hard_score"),
        },
    }
    torch.save(payload, str(path))


def write_epoch_log(records: Iterable[EpochRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(r) for r in records]
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# HCR-OFL Oracle Encoder Upper Bound Report",
        "",
        "## Purpose",
        "",
        "This checkpoint is an oracle / representation-upper-bound checkpoint. It is not a main-method HCR-OFL result.",
        "It uses the centralized training split for supervised encoder training and the validation split for checkpoint selection. The test split is only used for final reporting.",
        "",
        "## Checkpoint",
        "",
        f"- output_path: `{payload['output_path']}`",
        f"- best_epoch: `{payload['best_epoch']}`",
        f"- uses_test_split_for_training: `False`",
        f"- intended_use: `oracle encoder upper bound only`",
        "",
        "## Final metrics",
        "",
        "| split | acc | macro-F1 | balanced acc | AUC | NLL | hard score |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("val", "test"):
        m = payload[f"{split}_metrics"]
        lines.append(
            f"| {split} | {unwrap_metric(m,'acc'):.4f} | {unwrap_metric(m,'macro_f1'):.4f} | "
            f"{unwrap_metric(m,'balanced_acc'):.4f} | {unwrap_metric(m,'auc'):.4f} | "
            f"{unwrap_metric(m,'nll'):.4f} | {unwrap_metric(m,'hard_score'):.4f} |"
        )
    lines.extend([
        "",
        "## Next command",
        "",
        "```powershell",
        "python run_hcr.py --config configs\\hcr\\pathmnist_labelskew_hcr_oracle_upper_bound.yaml",
        "```",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build centralized supervised oracle encoder for HCR-OFL upper-bound testing.")
    parser.add_argument("--config", default="configs/oracle/pathmnist_oracle_encoder.yaml")
    parser.add_argument("--output", default=None, help="Override oracle.output_path")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = load_config(config_path)
    config["_source_config"] = str(config_path.relative_to(ROOT) if str(config_path).startswith(str(ROOT)) else config_path)

    exp_cfg = config.get("experiment", {})
    oracle_cfg = config.get("oracle", {})
    dataset_cfg = config.get("dataset", {})
    output_cfg = config.get("output", {})

    seed = int(exp_cfg.get("seed", 2026))
    set_seed(seed)
    device = torch.device(args.device or oracle_cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[oracle] device={device}, seed={seed}")

    dataset_name = str(dataset_cfg.get("name", "pathmnist")).lower()
    train_dataset, val_dataset, test_dataset = load_dataset_splits(
        dataset_name,
        data_path=resolve_path(dataset_cfg.get("data_path")),
        data_root=str(ROOT / "data"),
        download=bool(dataset_cfg.get("download", False)),
        augmentation_config=augmentation_config(config),
    )
    train_dataset = maybe_subset(train_dataset, args.max_train_samples or oracle_cfg.get("max_train_samples"), seed)
    val_dataset = maybe_subset(val_dataset, args.max_val_samples or oracle_cfg.get("max_val_samples"), seed)
    print(f"[oracle] loaded {dataset_name}: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")

    model, num_classes = make_model(config, dataset_name)
    model = model.to(device)

    batch_size = int(oracle_cfg.get("batch_size", 256))
    eval_batch_size = int(oracle_cfg.get("eval_batch_size", 512))
    num_workers = int(oracle_cfg.get("num_workers", 0))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=torch.cuda.is_available())

    optimizer_name = str(oracle_cfg.get("optimizer", "adamw")).lower()
    lr = float(oracle_cfg.get("lr", 1e-3))
    weight_decay = float(oracle_cfg.get("weight_decay", 1e-4))
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=float(oracle_cfg.get("momentum", 0.9)), weight_decay=weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    epochs = int(args.epochs if args.epochs is not None else oracle_cfg.get("epochs", 50))
    scheduler = None
    if bool(oracle_cfg.get("cosine_schedule", True)):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=float(oracle_cfg.get("min_lr", 1e-6)))

    use_amp = bool(oracle_cfg.get("amp", True)) and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp) if use_amp else None
    label_smoothing = float(oracle_cfg.get("label_smoothing", 0.0))
    grad_clip = float(oracle_cfg.get("grad_clip", 0.0))
    selection_metric = str(oracle_cfg.get("selection_metric", "acc"))

    output_path = Path(args.output or oracle_cfg.get("output_path", "checkpoints/pathmnist_resnet18_oracle_encoder.pt"))
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    output_dir = ROOT / str(output_cfg.get("dir", "outputs/oracle")) / str(exp_cfg.get("name", "pathmnist_oracle_encoder"))
    output_dir.mkdir(parents=True, exist_ok=True)

    best_score = -float("inf")
    best_epoch = -1
    best_val = {}
    records: list[EpochRecord] = []
    patience = int(oracle_cfg.get("early_stop_patience", 0))
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            label_smoothing=label_smoothing,
            scaler=scaler,
            use_amp=use_amp,
            grad_clip=grad_clip,
        )
        val_metrics = evaluate_model(model, val_dataset, device=device, batch_size=eval_batch_size, num_classes=num_classes)
        score = unwrap_metric(val_metrics, selection_metric)
        is_best = bool(score > best_score)
        if is_best:
            best_score = float(score)
            best_epoch = int(epoch)
            best_val = dict(val_metrics)
            save_checkpoint(output_path, model, config=config, dataset_name=dataset_name, num_classes=num_classes, epoch=epoch, val_metrics=val_metrics)
            bad_epochs = 0
        else:
            bad_epochs += 1
        records.append(EpochRecord(
            epoch=epoch,
            train_loss=float(train_loss),
            val_acc=unwrap_metric(val_metrics, "acc"),
            val_macro_f1=unwrap_metric(val_metrics, "macro_f1"),
            val_balanced_acc=unwrap_metric(val_metrics, "balanced_acc"),
            val_auc=unwrap_metric(val_metrics, "auc"),
            val_nll=unwrap_metric(val_metrics, "nll"),
            val_hard_score=unwrap_metric(val_metrics, "hard_score"),
            lr=current_lr(optimizer),
            best=is_best,
        ))
        print(
            f"[oracle] epoch={epoch:03d}/{epochs} loss={train_loss:.4f} "
            f"val_acc={unwrap_metric(val_metrics,'acc'):.4f} val_hard={unwrap_metric(val_metrics,'hard_score'):.4f} "
            f"best={best_epoch}"
        )
        if scheduler is not None:
            scheduler.step()
        if patience > 0 and bad_epochs >= patience:
            print(f"[oracle] early stop at epoch {epoch} (patience={patience})")
            break

    if not output_path.exists():
        raise RuntimeError("Oracle checkpoint was not saved")

    # Reload the best checkpoint for final reporting.
    payload = torch.load(str(output_path), map_location="cpu")
    best_state = payload.get("state_dict", payload)
    model.load_state_dict(best_state, strict=False)
    model.to(device).eval()
    val_metrics = evaluate_model(model, val_dataset, device=device, batch_size=eval_batch_size, num_classes=num_classes)
    test_metrics = evaluate_model(model, test_dataset, device=device, batch_size=eval_batch_size, num_classes=num_classes)

    epoch_log_path = output_dir / "oracle_training_log.csv"
    write_epoch_log(records, epoch_log_path)
    summary = {
        "output_path": str(output_path),
        "best_epoch": int(best_epoch),
        "best_val_metrics": best_val,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "epoch_log_path": str(epoch_log_path),
    }
    (output_dir / "oracle_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(output_dir / "oracle_report.md", summary)

    print(f"[oracle] saved checkpoint: {output_path}")
    print(f"[oracle] log: {epoch_log_path}")
    print(f"[oracle] report: {output_dir / 'oracle_report.md'}")
    print(
        f"[oracle] final test acc={unwrap_metric(test_metrics,'acc'):.4f}, "
        f"hard={unwrap_metric(test_metrics,'hard_score'):.4f}, auc={unwrap_metric(test_metrics,'auc'):.4f}"
    )


if __name__ == "__main__":
    main()
