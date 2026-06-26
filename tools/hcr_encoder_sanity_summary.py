from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DATASETS = [
    {
        "dataset": "PathMNIST",
        "summary": "outputs/feature_separable_encoder_summary.csv",
        "adopted_encoder": "feature_separable_resnet18",
    },
    {
        "dataset": "OrganAMNIST",
        "summary": "outputs/organamnist_feature_separable_encoder_summary.csv",
        "adopted_encoder": "organamnist_feature_separable_resnet18",
    },
    {
        "dataset": "CIFAR-10",
        "summary": "outputs/cifar10_feature_separable_encoder_summary.csv",
        "adopted_encoder": "cifar10_feature_separable_resnet18",
    },
    {
        "dataset": "DermaMNIST",
        "summary": "outputs/dermamnist_feature_separable_encoder_r2_drw_switch60_fair_summary.csv",
        "adopted_encoder": "dermamnist_feature_separable_resnet18_r2_drw_switch60_fair",
    },
]

OUT_FIELDS = [
    "dataset",
    "adopted_encoder",
    "linear_probe_acc",
    "ncm_acc",
    "o4_raw_acc",
    "o4_l2_acc",
    "hcr_o4_l2_acc",
    "main_protocol_acc",
    "main_protocol_balanced_acc",
    "between_within_ratio",
    "source_file",
    "notes",
]


def read_first(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            return row
    return {}


def read_frozen_main() -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    path = ROOT / "outputs/hcr_main_protocol_frozen_summary.csv"
    if not path.exists():
        return rows
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            rows[str(row.get("dataset", ""))] = row
    return rows


def value(row: dict[str, str], *names: str) -> str:
    for name in names:
        found = row.get(name)
        if found not in (None, ""):
            return str(found)
    return "N/A"


def build_rows() -> list[dict[str, str]]:
    main = read_frozen_main()
    rows: list[dict[str, str]] = []
    for item in DATASETS:
        dataset = item["dataset"]
        source = item["summary"]
        encoder = read_first(ROOT / source)
        main_row = main.get(dataset, {})
        rows.append(
            {
                "dataset": dataset,
                "adopted_encoder": item["adopted_encoder"],
                "linear_probe_acc": value(encoder, "test_linear_probe_acc"),
                "ncm_acc": value(encoder, "test_ncm_acc"),
                "o4_raw_acc": value(encoder, "test_o4_raw_acc"),
                "o4_l2_acc": value(encoder, "test_o4_l2_acc"),
                "hcr_o4_l2_acc": value(main_row, "mean_acc"),
                "main_protocol_acc": value(main_row, "mean_acc"),
                "main_protocol_balanced_acc": value(main_row, "mean_balanced_acc"),
                "between_within_ratio": value(encoder, "test_between_within_ratio"),
                "source_file": source,
                "notes": "Adopted frozen non-oracle encoder; main_protocol_acc is accuracy, not balanced accuracy.",
            }
        )
    return rows


def write_tables(rows: list[dict[str, str]]) -> None:
    out_csv = ROOT / "outputs/hcr_encoder_sanity_frozen.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "| dataset | adopted encoder | linear probe | NCM | O4 raw | O4 L2 | HCR O4 L2 | main acc | main balanced acc | ratio | notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['dataset']} | {row['adopted_encoder']} | {row['linear_probe_acc']} | {row['ncm_acc']} | {row['o4_raw_acc']} | {row['o4_l2_acc']} | {row['hcr_o4_l2_acc']} | {row['main_protocol_acc']} | {row['main_protocol_balanced_acc']} | {row['between_within_ratio']} | {row['notes']} |"
        )
    (ROOT / "tables").mkdir(exist_ok=True)
    (ROOT / "tables/hcr_encoder_sanity_frozen_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    tex_lines = [
        "\\begin{tabular}{lllllllll}",
        "\\toprule",
        "Dataset & Encoder & Linear & NCM & O4 raw & O4 L2 & Main acc & Main bal. & Ratio \\\\",
        "\\midrule",
    ]
    for row in rows:
        encoder = row["adopted_encoder"].replace("_", "\\_")
        tex_lines.append(
            f"{row['dataset']} & {encoder} & {row['linear_probe_acc']} & {row['ncm_acc']} & {row['o4_raw_acc']} & {row['o4_l2_acc']} & {row['main_protocol_acc']} & {row['main_protocol_balanced_acc']} & {row['between_within_ratio']} \\\\"
        )
    tex_lines += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "tables/hcr_encoder_sanity_frozen_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def main() -> None:
    write_tables(build_rows())


if __name__ == "__main__":
    main()
