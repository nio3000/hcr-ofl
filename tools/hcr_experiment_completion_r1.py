"""Assemble HCR-OFL R1 completion evidence from frozen artifacts."""

from __future__ import annotations

import csv
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "outputs" / "hcr_ofl_r1_complete"
FIGDIR = OUTDIR / "figures"
LOGDIR = OUTDIR / "logs"
REPORT = ROOT / "docs" / "reports" / "HCR-OFL-EXPERIMENT-COMPLETION-R1-report.md"


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: List[Dict[str, object]], fields: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in writer.fieldnames})


def copy_csv(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def as_float(value: object, default: float = float("nan")) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def label(row: Dict[str, str]) -> str:
    return f"{row.get('dataset', '')}\n{row.get('partition', '')}"


def make_main_figure(rows: List[Dict[str, str]]) -> None:
    labels = [label(row) for row in rows]
    acc = [100.0 * as_float(row.get("mean_acc")) for row in rows]
    bal = [100.0 * as_float(row.get("mean_balanced_acc")) for row in rows]
    x = range(len(rows))
    plt.figure(figsize=(9, 4.5))
    plt.bar([i - 0.18 for i in x], acc, width=0.36, label="Accuracy", color="#2f6f9f")
    plt.bar([i + 0.18 for i in x], bal, width=0.36, label="Balanced accuracy", color="#d18f2f")
    plt.xticks(list(x), labels, fontsize=8)
    plt.ylim(0, 100)
    plt.ylabel("Percent")
    plt.title("Frozen HCR-OFL Main Results")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGDIR / "fig_main_results.png", dpi=200)
    plt.close()


def make_ablation_figure(rows: List[Dict[str, str]]) -> None:
    objects = [row["object"] for row in rows]
    datasets = [
        ("Path label", "pathmnist_label_skew"),
        ("Path quantity", "pathmnist_quantity_skew"),
        ("Derma", "dermamnist_label_skew"),
        ("Organ", "organamnist_label_skew"),
        ("CIFAR-10", "cifar10_label_skew"),
    ]
    plt.figure(figsize=(9, 4.8))
    for name, field in datasets:
        plt.plot(objects, [as_float(row.get(field)) for row in rows], marker="o", label=name)
    plt.ylabel("Accuracy (%)")
    plt.title("Statistical Object Ablation")
    plt.grid(axis="y", alpha=0.25)
    plt.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGDIR / "fig_ablation_o4.png", dpi=200)
    plt.close()


def make_robustness_figure(client_rows: List[Dict[str, str]], iid_rows: List[Dict[str, object]]) -> None:
    plt.figure(figsize=(9, 4.5))
    for dataset in sorted({row["dataset"] for row in client_rows}):
        rows = [row for row in client_rows if row["dataset"] == dataset]
        rows.sort(key=lambda row: as_float(row["participation_rate"]))
        plt.plot(
            [as_float(row["participation_rate"]) for row in rows],
            [100.0 * as_float(row["balanced_acc_mean"]) for row in rows],
            marker="o",
            label=f"{dataset} participation",
        )
    completed_iid = [row for row in iid_rows if row.get("status") == "completed"]
    for row in completed_iid:
        plt.scatter([1.03], [100.0 * as_float(row.get("balanced_acc"))], s=35, alpha=0.55)
    plt.xlabel("Participation rate")
    plt.ylabel("Balanced accuracy (%)")
    plt.title("Robustness Evidence")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGDIR / "fig_robustness.png", dpi=200)
    plt.close()


def make_comm_figure(rows: List[Dict[str, str]]) -> None:
    usable = [row for row in rows if row.get("example_scalars_c9_d512", "").replace(",", "").isdigit()]
    names = [row["method_or_object"] for row in usable]
    vals = [as_float(row["example_scalars_c9_d512"]) for row in usable]
    plt.figure(figsize=(8, 4.2))
    plt.bar(names, vals, color=["#606c76", "#5b8c5a", "#c17c3a", "#2f6f9f", "#8a5d9f"][: len(vals)])
    plt.yscale("log")
    plt.ylabel("Scalars for C=9, d=512 (log scale)")
    plt.title("Communication Object Size")
    plt.tight_layout()
    plt.savefig(FIGDIR / "fig_comm_efficiency.png", dpi=200)
    plt.close()


def make_fedavg_figure(rows: List[Dict[str, str]]) -> None:
    labels = [label(row) for row in rows]
    fedavg = [as_float(row["param_fedavg"]) for row in rows]
    hcr = [as_float(row["hcr_ofl"]) for row in rows]
    x = range(len(rows))
    plt.figure(figsize=(9, 4.5))
    plt.plot(list(x), fedavg, marker="o", label="Param-FedAvg", color="#606c76")
    plt.plot(list(x), hcr, marker="o", label="HCR-OFL", color="#2f6f9f")
    plt.xticks(list(x), labels, fontsize=8)
    plt.ylabel("Accuracy (%)")
    plt.title("Param-FedAvg vs HCR-OFL")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGDIR / "fig_fedavg_vs_hcr.png", dpi=200)
    plt.close()


def build_robustness_iid(main_rows: List[Dict[str, str]]) -> List[Dict[str, object]]:
    requested = [0.1, 0.3, 0.5, 1.0]
    datasets = ["PathMNIST", "OrganAMNIST", "CIFAR-10", "DermaMNIST"]
    by_dataset = {
        row["dataset"]: row
        for row in main_rows
        if row.get("partition") == "label skew" and row.get("dataset") in datasets
    }
    rows: List[Dict[str, object]] = []
    for dataset in datasets:
        for alpha in requested:
            source = by_dataset.get(dataset) if alpha == 0.1 else None
            if source:
                rows.append(
                    {
                        "dataset": dataset,
                        "partition": "label skew",
                        "alpha": alpha,
                        "seeds": source.get("seeds", ""),
                        "mean_acc": source.get("mean_acc", ""),
                        "mean_balanced_acc": source.get("mean_balanced_acc", ""),
                        "status": "completed",
                        "result_source": source.get("result_source", ""),
                        "notes": "Frozen main-protocol evidence.",
                    }
                )
            else:
                rows.append(
                    {
                        "dataset": dataset,
                        "partition": "label skew",
                        "alpha": alpha,
                        "seeds": "42;52;62",
                        "mean_acc": "",
                        "mean_balanced_acc": "",
                        "status": "not_run_in_current_workspace",
                        "result_source": "",
                        "notes": "Requested alpha-grid result is absent from frozen artifacts.",
                    }
                )
    return rows


def build_refinement_audit(main_rows: List[Dict[str, str]], align_rows: List[Dict[str, str]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for row in main_rows:
        rows.append(
            {
                "dataset": row.get("dataset", ""),
                "partition": row.get("partition", ""),
                "source": row.get("result_source", ""),
                "pre_acc": row.get("mean_acc", ""),
                "post_acc": row.get("mean_acc", ""),
                "delta_acc": 0.0,
                "refinement_enabled": row.get("refinement_enabled", ""),
                "selection_status": "main_protocol_refinement_disabled",
                "degradation_flag": "false",
            }
        )
    for row in align_rows:
        pre = as_float(row.get("hcr_pre_refinement_acc"))
        post = as_float(row.get("hcr_post_refinement_acc"))
        rows.append(
            {
                "dataset": row.get("dataset", ""),
                "partition": "oracle alignment diagnostic",
                "source": "outputs/hcr_oracle_boundary_alignment.csv",
                "pre_acc": pre,
                "post_acc": post,
                "delta_acc": post - pre,
                "refinement_enabled": row.get("hcr_refinement_selected", ""),
                "selection_status": row.get("hcr_refinement_type", ""),
                "degradation_flag": str(post < pre).lower(),
            }
        )
    return rows


def write_report(
    main_rows: List[Dict[str, str]],
    base_rows: List[Dict[str, str]],
    iid_rows: List[Dict[str, object]],
    client_rows: List[Dict[str, str]],
    align_rows: List[Dict[str, str]],
    audit_rows: List[Dict[str, object]],
) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    incomplete_iid = [row for row in iid_rows if row["status"] != "completed"]
    max_logit_diff = max((as_float(row.get("diff_test_logits_max_abs"), 0.0) for row in align_rows), default=0.0)
    degradations = [row for row in audit_rows if row.get("degradation_flag") == "true"]
    best_gains = [as_float(row.get("gain_over_best_reference", "0").replace("+", "")) for row in base_rows]
    min_gain = min(best_gains) if best_gains else float("nan")
    decision = "B. O4 hypothesis partially supported -> requires head refinement"
    if incomplete_iid:
        decision_reason = "The frozen alpha=0.1 evidence is strong, but the requested alpha grid is incomplete in this workspace."
    elif degradations:
        decision_reason = "A diagnostic refinement row reduced test accuracy after validation selection."
    elif max_logit_diff > 1e-3:
        decision = "C. implementation inconsistency detected -> fix required before paper"
        decision_reason = "Centralized and federated O4 logits differ above the configured tolerance."
    else:
        decision = "A. O4 hypothesis strongly supported -> ready for paper writing"
        decision_reason = "Main, baseline, ablation, communication, alignment, and robustness artifacts are complete."

    lines = [
        "# HCR-OFL-EXPERIMENT-COMPLETION-R1 Report",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Artifact Directory",
        "",
        f"- Completion root: `{OUTDIR.relative_to(ROOT).as_posix()}`",
        f"- Figures: `{FIGDIR.relative_to(ROOT).as_posix()}`",
        f"- Logs: `{LOGDIR.relative_to(ROOT).as_posix()}`",
        "",
        "## Evidence Summary",
        "",
        f"- Frozen main-protocol rows: {len(main_rows)}.",
        f"- Baseline comparison rows: {len(base_rows)}; minimum HCR gain over best reference baseline: {min_gain:.2f} percentage points.",
        f"- Client-participation robustness rows: {len(client_rows)}.",
        f"- Requested alpha-grid rows absent from frozen artifacts: {len(incomplete_iid)}.",
        f"- Oracle alignment max test-logit difference: {max_logit_diff:.6g}.",
        f"- Diagnostic refinement degradation rows: {len(degradations)}.",
        "",
        "## Generated Files",
        "",
        "- `main_results.csv`",
        "- `baseline_comparison.csv`",
        "- `ablation_oobject.csv`",
        "- `robustness_iid.csv`",
        "- `robustness_clients.csv`",
        "- `communication_cost.csv`",
        "- `oracle_alignment.csv`",
        "- `refinement_reliability_audit.csv`",
        "- `logs/experiment_log.txt`",
        "- `logs/error_log.txt`",
        "- `figures/fig_main_results.png`",
        "- `figures/fig_ablation_o4.png`",
        "- `figures/fig_robustness.png`",
        "- `figures/fig_comm_efficiency.png`",
        "- `figures/fig_fedavg_vs_hcr.png`",
        "",
        "## Scope Notes",
        "",
        "No new training or main-protocol experiment was launched by this assembler. It packages frozen evidence and flags missing requested evidence explicitly.",
        "The current workspace contains alpha=0.1 main-protocol evidence for PathMNIST, OrganAMNIST, CIFAR-10, and DermaMNIST. It does not contain completed alpha=0.3, 0.5, and 1.0 rows for all four datasets.",
        "The main protocol keeps refinement disabled; diagnostic oracle-alignment refinement rows are reported separately.",
        "",
        "## Final Decision",
        "",
        decision,
        "",
        decision_reason,
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)

    sources = {
        "main_results.csv": ROOT / "outputs" / "hcr_main_protocol_frozen_summary_fixed.csv",
        "baseline_comparison.csv": ROOT / "outputs" / "hcr_baseline_comparison_frozen.csv",
        "ablation_oobject.csv": ROOT / "outputs" / "hcr_object_hierarchy_reference_frozen.csv",
        "robustness_clients.csv": ROOT / "outputs" / "hcr_partial_participation_summary.csv",
        "communication_cost.csv": ROOT / "outputs" / "hcr_communication_complexity_frozen.csv",
        "oracle_alignment.csv": ROOT / "outputs" / "hcr_oracle_boundary_alignment.csv",
    }
    for name, src in sources.items():
        copy_csv(src, OUTDIR / name)

    main_rows = read_rows(OUTDIR / "main_results.csv")
    base_rows = read_rows(OUTDIR / "baseline_comparison.csv")
    ablation_rows = read_rows(OUTDIR / "ablation_oobject.csv")
    client_rows = read_rows(OUTDIR / "robustness_clients.csv")
    comm_rows = read_rows(OUTDIR / "communication_cost.csv")
    align_rows = read_rows(OUTDIR / "oracle_alignment.csv")

    iid_rows = build_robustness_iid(main_rows)
    write_rows(
        OUTDIR / "robustness_iid.csv",
        iid_rows,
        ["dataset", "partition", "alpha", "seeds", "mean_acc", "mean_balanced_acc", "status", "result_source", "notes"],
    )
    audit_rows = build_refinement_audit(main_rows, align_rows)
    write_rows(
        OUTDIR / "refinement_reliability_audit.csv",
        audit_rows,
        [
            "dataset",
            "partition",
            "source",
            "pre_acc",
            "post_acc",
            "delta_acc",
            "refinement_enabled",
            "selection_status",
            "degradation_flag",
        ],
    )

    make_main_figure(main_rows)
    make_ablation_figure(ablation_rows)
    make_robustness_figure(client_rows, iid_rows)
    make_comm_figure(comm_rows)
    make_fedavg_figure(base_rows)

    missing = [row for row in iid_rows if row["status"] != "completed"]
    (LOGDIR / "experiment_log.txt").write_text(
        "\n".join(
            [
                "HCR-OFL-R1 completion assembler",
                f"timestamp={datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}",
                "action=packaged frozen artifacts; no training launched",
                f"main_rows={len(main_rows)}",
                f"baseline_rows={len(base_rows)}",
                f"partial_participation_rows={len(client_rows)}",
                f"oracle_alignment_rows={len(align_rows)}",
                f"missing_requested_alpha_rows={len(missing)}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (LOGDIR / "error_log.txt").write_text(
        "\n".join(
            [
                "No runtime errors in assembler.",
                "Evidence gaps:",
                *[
                    f"- {row['dataset']} alpha={row['alpha']} {row['status']}"
                    for row in missing
                ],
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    write_report(main_rows, base_rows, iid_rows, client_rows, align_rows, audit_rows)
    print(f"Wrote completion artifacts to {OUTDIR}")
    print(f"Wrote report to {REPORT}")


if __name__ == "__main__":
    main()
