from __future__ import annotations

import csv
import argparse
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

INPUTS = [
    "outputs/hcr_main_protocol_frozen_summary.csv",
    "outputs/hcr_main_protocol_pathmnist_labelskew.csv",
    "outputs/hcr_main_protocol_pathmnist_quantityskew.csv",
    "outputs/hcr_main_protocol_organamnist_results.csv",
    "outputs/hcr_main_protocol_cifar10_results.csv",
    "outputs/hcr_main_protocol_dermamnist_r2_drw_ablation_r2_selected_results.csv",
]

FIXED_INPUTS = [
    "outputs/hcr_main_protocol_frozen_summary.csv",
    "outputs/hcr_main_protocol_pathmnist_labelskew_metadata_fixed.csv",
    "outputs/hcr_main_protocol_pathmnist_quantityskew_metadata_fixed.csv",
    "outputs/hcr_main_protocol_organamnist_results.csv",
    "outputs/hcr_main_protocol_cifar10_results.csv",
    "outputs/hcr_main_protocol_dermamnist_r2_drw_ablation_r2_selected_results.csv",
]

EXPECTED: dict[str, set[str]] = {
    "encoder_mode": {"frozen_nonoracle"},
    "encoder_is_oracle": {"false", "0", "no"},
    "hcr_algorithm": {"l2_o4_lda"},
    "hcr_feature_mode": {"l2"},
    "hcr_statistical_object": {"O4", "o4"},
    "checkpoint_selection": {"val_o4_l2_acc"},
    "hcr_refinement_enabled": {"false", "0", "no"},
    "hcr_residual_reliability_mode": {"disabled_main_protocol"},
    "hcr_weighted_stats_enabled": {"false", "0", "no"},
}

REQUIRED_FIELDS = list(EXPECTED)


def norm(value: Any) -> str:
    raw = str(value).strip()
    lowered = raw.lower()
    if lowered in {"false", "0", "0.0", "no"}:
        return "false"
    if lowered in {"true", "1", "1.0", "yes"}:
        return "true"
    return raw


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def audit_file(path: Path) -> list[dict[str, str]]:
    rel = path.relative_to(ROOT).as_posix()
    if not path.exists():
        return [
            {
                "source_file": rel,
                "row_index": "",
                "field": "",
                "observed": "",
                "expected": "",
                "status": "missing_file",
                "message": "Input CSV is absent.",
            }
        ]

    fields, rows = read_rows(path)
    out: list[dict[str, str]] = []
    for field in REQUIRED_FIELDS:
        if field not in fields:
            out.append(
                {
                    "source_file": rel,
                    "row_index": "",
                    "field": field,
                    "observed": "",
                    "expected": "|".join(sorted(EXPECTED[field])),
                    "status": "warning_missing_field",
                    "message": "CSV lacks this protocol-audit field; not treated as pass.",
                }
            )

    if not rows:
        out.append(
            {
                "source_file": rel,
                "row_index": "",
                "field": "",
                "observed": "",
                "expected": "",
                "status": "warning_empty_file",
                "message": "CSV has no data rows.",
            }
        )
        return out

    for idx, row in enumerate(rows, start=1):
        for field, allowed in EXPECTED.items():
            if field not in fields:
                continue
            observed = norm(row.get(field, ""))
            status = "pass" if observed in allowed else "fail"
            out.append(
                {
                    "source_file": rel,
                    "row_index": str(idx),
                    "field": field,
                    "observed": observed,
                    "expected": "|".join(sorted(allowed)),
                    "status": status,
                    "message": "",
                }
            )
    return out


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["source_file", "row_index", "field", "observed", "expected", "status", "message"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(rows: list[dict[str, str]], path: Path, *, fixed: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total = len(rows)
    failed = [r for r in rows if r["status"] == "fail"]
    warnings = [r for r in rows if r["status"].startswith("warning") or r["status"] == "missing_file"]
    passed = [r for r in rows if r["status"] == "pass"]
    files = sorted({r["source_file"] for r in rows})

    lines = [
        "# HCR-OFL No-Leakage / Protocol Consistency Audit R1-FIX" if fixed else "# HCR-OFL No-Leakage / Protocol Consistency Audit R1",
        "",
        "## Scope",
        "",
        "This audit checks the frozen HCR-OFL main-protocol CSV artifacts for non-oracle encoder use, O4-L2 statistical-object consistency, and disabled refinement/residual-reliability/weighted-statistics fields.",
        "",
        "## Summary",
        "",
        f"- Files checked: {len(files)}",
        f"- Field checks / warnings emitted: {total}",
        f"- Passed checks: {len(passed)}",
        f"- Failures: {len(failed)}",
        f"- Warnings: {len(warnings)}",
        "",
        "## Audit Criteria",
        "",
        "- encoder_mode: frozen_nonoracle",
        "- encoder_is_oracle: false",
        "- checkpoint_selection: val_o4_l2_acc",
        "- hcr_algorithm: l2_o4_lda",
        "- hcr_feature_mode: l2",
        "- hcr_statistical_object: O4",
        "- hcr_refinement_enabled: false",
        "- hcr_residual_reliability_mode: disabled_main_protocol",
        "- hcr_weighted_stats_enabled: false",
        "",
        "## Per-File Status",
        "",
        "| file | pass | fail | warning |",
        "|---|---:|---:|---:|",
    ]
    if fixed:
        lines += [
            "",
            "## Metadata Fix",
            "",
            "The PathMNIST label-skew and quantity-skew fixed audit inputs replace the residual metadata value `oracle_l2_o4_unweighted` with `disabled_main_protocol`. This is a metadata correction only: result metrics and method outputs are not recomputed or changed.",
        ]
    for file in files:
        subset = [r for r in rows if r["source_file"] == file]
        lines.append(
            f"| {file} | "
            f"{sum(r['status'] == 'pass' for r in subset)} | "
            f"{sum(r['status'] == 'fail' for r in subset)} | "
            f"{sum(r['status'].startswith('warning') or r['status'] == 'missing_file' for r in subset)} |"
        )

    lines += [
        "",
        "## Warnings And Failures",
        "",
    ]
    if failed or warnings:
        lines += ["| file | row | field | observed | expected | status |", "|---|---:|---|---|---|---|"]
        for r in failed + warnings:
            lines.append(
                f"| {r['source_file']} | {r['row_index']} | {r['field']} | {r['observed']} | {r['expected']} | {r['status']} |"
            )
    else:
        lines.append("No blocking failures or missing-field warnings were found.")

    lines += [
        "",
        "## Paper-Ready Statement",
        "",
        "All main-protocol results should be reported as frozen non-oracle O4-L2 statistics with refinement disabled. The audit explicitly treats missing protocol fields as warnings rather than silent passes, so the no-leakage claim is tied to visible CSV evidence.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", action="store_true", help="audit metadata-fixed PathMNIST inputs and write R1-FIX outputs")
    args = parser.parse_args()

    inputs = FIXED_INPUTS if args.fixed else INPUTS
    out_csv = ROOT / ("outputs/hcr_no_leakage_protocol_audit_fixed.csv" if args.fixed else "outputs/hcr_no_leakage_protocol_audit.csv")
    out_report = ROOT / (
        "docs/reports/HCR-OFL-NO-LEAKAGE-PROTOCOL-AUDIT-R1-FIX-report.md"
        if args.fixed
        else "docs/reports/HCR-OFL-NO-LEAKAGE-PROTOCOL-AUDIT-R1-report.md"
    )
    rows: list[dict[str, str]] = []
    for name in inputs:
        rows.extend(audit_file(ROOT / name))
    write_csv(rows, out_csv)
    write_report(rows, out_report, fixed=args.fixed)


if __name__ == "__main__":
    main()
