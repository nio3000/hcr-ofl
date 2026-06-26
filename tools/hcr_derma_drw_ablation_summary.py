"""Summarize DermaMNIST R2-DRW ablation encoder validation metrics."""

from __future__ import annotations

import argparse
import csv
from operator import itemgetter
from pathlib import Path


FIELDNAMES = [
    "config_name",
    "config_path",
    "checkpoint_path",
    "best_epoch",
    "best_val_o4_l2_acc",
    "best_val_balanced_acc",
    "best_val_macro_f1",
    "best_val_linear_probe_acc",
    "best_val_between_within_ratio",
    "test_linear_probe_acc",
    "test_o4_l2_acc",
    "test_between_within_ratio",
    "selection_rank_by_val_o4_l2",
    "selection_rank_by_val_balanced_acc",
    "recommendation",
]

BASE_ENCODER = "dermamnist_feature_separable_resnet18_r2_drw"
BASE_CONFIG = "configs/hcr/encoder_training/dermamnist_feature_separable_resnet18_r2_drw.yaml"
ABLATION_CONFIG_DIR = "configs/hcr/encoder_training/derma_r2_drw_ablation"

VARIANT_CONFIGS = {
    "switch40": "dermamnist_resnet18_r2_drw_switch40.yaml",
    "switch60": "dermamnist_resnet18_r2_drw_switch60.yaml",
    "switch70": "dermamnist_resnet18_r2_drw_switch70.yaml",
    "weighted_only": "dermamnist_resnet18_r2_drw_weighted_only.yaml",
    "sampler_only": "dermamnist_resnet18_r2_drw_sampler_only.yaml",
}

FAIR_CONFIG_DIR = "configs/hcr/encoder_training/derma_r2_drw_ablation_r2"
FAIR_CONFIGS = {
    "switch60_fair": "dermamnist_resnet18_r2_drw_switch60_fair.yaml",
    "switch70_fair": "dermamnist_resnet18_r2_drw_switch70_fair.yaml",
    "sampler_only_fair": "dermamnist_resnet18_r2_drw_sampler_only_fair.yaml",
    "weighted_only_fair": "dermamnist_resnet18_r2_drw_weighted_only_fair.yaml",
}

LOCAL_R3_CONFIG_DIR = "configs/hcr/encoder_training/derma_r2_drw_local_r3"
LOCAL_R3_CONFIGS = {
    "switch55_fair": "dermamnist_resnet18_r2_drw_switch55_fair.yaml",
    "switch65_fair": "dermamnist_resnet18_r2_drw_switch65_fair.yaml",
    "switch60_fair_supcon003": "dermamnist_resnet18_r2_drw_switch60_fair_supcon003.yaml",
    "switch60_fair_center005": "dermamnist_resnet18_r2_drw_switch60_fair_center005.yaml",
}


def _as_float(value: str | None, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    return float(value)


def _read_first_row(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row["summary_path"] = str(path)
            return row
    raise ValueError(f"Summary CSV has no rows: {path}")


def _config_path_for_encoder(encoder_name: str) -> str:
    if encoder_name == BASE_ENCODER:
        return BASE_CONFIG
    prefix = f"{BASE_ENCODER}_"
    if encoder_name.startswith(prefix):
        variant = encoder_name.removeprefix(prefix)
        local_filename = LOCAL_R3_CONFIGS.get(variant)
        if local_filename:
            return str(Path(LOCAL_R3_CONFIG_DIR) / local_filename)
        fair_filename = FAIR_CONFIGS.get(variant)
        if fair_filename:
            return str(Path(FAIR_CONFIG_DIR) / fair_filename)
        filename = VARIANT_CONFIGS.get(variant)
        if filename:
            return str(Path(ABLATION_CONFIG_DIR) / filename)
    return ""


def _config_name(config_path: str, encoder_name: str) -> str:
    if config_path:
        return Path(config_path).stem
    return encoder_name


def _rank(rows: list[dict[str, str]], metric: str) -> dict[str, int]:
    ranked = sorted(rows, key=itemgetter(metric), reverse=True)
    return {row["config_name"]: index + 1 for index, row in enumerate(ranked)}


def _choose(rows: list[dict[str, str]], margin: float) -> dict[str, str]:
    ranked = sorted(rows, key=itemgetter("best_val_o4_l2_acc"), reverse=True)
    best_score = _as_float(ranked[0]["best_val_o4_l2_acc"])
    close = [
        row
        for row in ranked
        if best_score - _as_float(row["best_val_o4_l2_acc"]) <= margin
    ]
    return sorted(
        close,
        key=itemgetter("best_val_balanced_acc", "best_val_linear_probe_acc", "best_val_o4_l2_acc"),
        reverse=True,
    )[0]


def collect_rows(summary_dir: Path, pattern: str) -> list[dict[str, str]]:
    paths = sorted(summary_dir.glob(pattern))
    base_path = summary_dir / "dermamnist_feature_separable_encoder_r2_drw_summary.csv"
    if base_path.exists() and base_path not in paths:
        paths.insert(0, base_path)

    rows: list[dict[str, str]] = []
    for path in paths:
        source = _read_first_row(path)
        encoder_name = source.get("encoder_name", "")
        config_path = _config_path_for_encoder(encoder_name)
        row = {
            "config_name": _config_name(config_path, encoder_name),
            "config_path": config_path,
            "checkpoint_path": source.get("checkpoint_path", ""),
            "best_epoch": source.get("best_epoch", ""),
            "best_val_o4_l2_acc": source.get("best_val_o4_l2_acc", ""),
            "best_val_balanced_acc": source.get("best_val_balanced_acc", ""),
            "best_val_macro_f1": source.get("best_val_macro_f1", ""),
            "best_val_linear_probe_acc": source.get("best_val_linear_probe_acc", ""),
            "best_val_between_within_ratio": source.get("best_val_between_within_ratio", ""),
            "test_linear_probe_acc": source.get("test_linear_probe_acc", ""),
            "test_o4_l2_acc": source.get("test_o4_l2_acc", ""),
            "test_between_within_ratio": source.get("test_between_within_ratio", ""),
            "recommendation": "",
        }
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No summary CSVs found in {summary_dir} matching {pattern}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_dir", default="outputs")
    parser.add_argument("--pattern", default="dermamnist_feature_separable_encoder_r2_drw_*_summary.csv")
    parser.add_argument("--output", default="outputs/derma_r2_drw_ablation_validation_summary.csv")
    parser.add_argument("--selected_output", default=None)
    parser.add_argument("--tie_margin", type=float, default=0.005)
    args = parser.parse_args()

    rows = collect_rows(Path(args.summary_dir), args.pattern)
    rank_o4 = _rank(rows, "best_val_o4_l2_acc")
    rank_balanced = _rank(rows, "best_val_balanced_acc")
    selected = _choose(rows, args.tie_margin)

    for row in rows:
        row["selection_rank_by_val_o4_l2"] = str(rank_o4[row["config_name"]])
        row["selection_rank_by_val_balanced_acc"] = str(rank_balanced[row["config_name"]])
        if row["config_name"] == selected["config_name"]:
            row["recommendation"] = "selected_by_validation"

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    selected_path = Path(args.selected_output) if args.selected_output else Path(
        str(output_path).replace("validation_summary.csv", "selected_config.txt")
    )
    selected_path.parent.mkdir(parents=True, exist_ok=True)
    selected_path.write_text(
        "\n".join(
            [
                f"config_name={selected['config_name']}",
                f"config_path={selected['config_path']}",
                f"checkpoint_path={selected['checkpoint_path']}",
                f"best_val_o4_l2_acc={selected['best_val_o4_l2_acc']}",
                f"best_val_balanced_acc={selected['best_val_balanced_acc']}",
                f"best_val_linear_probe_acc={selected['best_val_linear_probe_acc']}",
                "selection_rule=validation_o4_l2_with_balanced_acc_tiebreak",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Wrote {output_path}")
    print(f"Wrote {selected_path}")
    print(f"Selected {selected['config_name']}")


if __name__ == "__main__":
    main()
