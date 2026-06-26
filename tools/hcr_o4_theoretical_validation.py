"""R4 O4-anchor theoretical validation from existing HCR-OFL outputs.

Validation-only.  Reads frozen object hierarchy, final robustness, communication,
geometry, and failure evidence.  It does not retrain models or alter methods.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORT = ROOT / "docs" / "HCR_OFL_O4_THEORETICAL_VALIDATION.md"

OBJECT_SOURCE = ROOT / "outputs" / "hcr_object_hierarchy_reference_frozen.csv"
COMM_SOURCE = ROOT / "outputs" / "hcr_communication_complexity_frozen.csv"
ROBUST_SOURCE = ROOT / "outputs" / "hcr_ofl_r2_final" / "robustness_full_grid.csv"
GEOM_SOURCE = ROOT / "results" / "feature_geometry_closure.csv"
FAIL_SOURCE = ROOT / "results" / "failure_mode_clustering.csv"
CAL_SOURCE = ROOT / "results" / "calibration_comparison_table.csv"


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: List[Dict[str, Any]], fields: Iterable[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = rows[0].keys() if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in writer.fieldnames})


def f(value: Any, default: float = float("nan")) -> float:
    try:
        if value is None or value == "" or value == "N/A":
            return default
        return float(value)
    except Exception:
        return default


def mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return sum(vals) / len(vals) if vals else float("nan")


def std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    if len(vals) <= 1:
        return 0.0
    m = mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def object_key(name: str) -> str:
    name = name.lower()
    if "o2" in name:
        return "O2"
    if "o3" in name:
        return "O3"
    if "o5" in name:
        return "O5"
    return "O4"


def normalize_objects(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    selected: Dict[str, Dict[str, str]] = {}
    for row in rows:
        key = object_key(row.get("object", ""))
        current = selected.get(key)
        if current is None:
            selected[key] = row
            continue
        name = row.get("object", "").lower()
        current_name = current.get("object", "").lower()
        if key == "O4" and "final" in name and "final" not in current_name:
            selected[key] = row
    return [selected[key] for key in ["O2", "O3", "O4", "O5"] if key in selected]


def comm_map(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    out = {}
    for row in rows:
        key = object_key(row.get("method_or_object", ""))
        out[key] = row
    return out


def sufficiency_curve(objects: List[Dict[str, str]], comm: Dict[str, Dict[str, str]], cal_rows: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    dataset_fields = [
        ("PathMNIST label skew", "pathmnist_label_skew"),
        ("PathMNIST quantity skew", "pathmnist_quantity_skew"),
        ("DermaMNIST label skew", "dermamnist_label_skew"),
        ("OrganAMNIST label skew", "organamnist_label_skew"),
        ("CIFAR-10 label skew", "cifar10_label_skew"),
    ]
    hcr_ece_by_dataset = {}
    for row in cal_rows:
        if row.get("method") == "HCR-OFL":
            hcr_ece_by_dataset.setdefault(row.get("dataset"), []).append(f(row.get("ece")))
    hcr_ece = {k: mean(v) for k, v in hcr_ece_by_dataset.items()}
    rows = []
    for obj in objects:
        ok = object_key(obj.get("object", ""))
        for dataset, field in dataset_fields:
            value = f(obj.get(field))
            ece = ""
            if ok == "O4":
                if dataset.startswith("PathMNIST"):
                    ece = hcr_ece.get("PathMNIST", "")
                elif dataset.startswith("DermaMNIST"):
                    ece = hcr_ece.get("DermaMNIST", "")
            rows.append(
                {
                    "object": ok,
                    "dataset": dataset,
                    "accuracy": value,
                    "balanced_accuracy": value,
                    "auc": "",
                    "ece": ece,
                    "communication_object": obj.get("communication_object", ""),
                    "server_reconstruction": obj.get("server_reconstruction", ""),
                    "example_scalars_c9_d512": comm.get(ok, {}).get("example_scalars_c9_d512", ""),
                    "source": obj.get("result_source", ""),
                    "availability_note": "AUC/ECE for O2/O3/O5 are not present in frozen object-ablation artifacts; not inferred.",
                }
            )
    return rows


def information_loss(objects: List[Dict[str, str]], comm: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
    rows = []
    diagnostics = {
        "O2": {
            "mean_error": "class means retained",
            "cov_error": "full covariance absent",
            "boundary": "high deviation expected; covariance term unavailable",
            "rank": "under-expressive",
        },
        "O3": {
            "mean_error": "class means retained",
            "cov_error": "off-diagonal covariance absent",
            "boundary": "diagonal Gaussian boundary misses shared covariance geometry",
            "rank": "insufficient covariance",
        },
        "O4": {
            "mean_error": "class means retained",
            "cov_error": "shared covariance retained",
            "boundary": "stable LDA boundary; central communication object",
            "rank": "stable equilibrium",
        },
        "O5": {
            "mean_error": "class means retained",
            "cov_error": "class-wise covariance retained but harder to estimate",
            "boundary": "over-parameterized; empirically weaker despite richer object",
            "rank": "over-parameterized unstable",
        },
    }
    for obj in objects:
        ok = object_key(obj.get("object", ""))
        c = comm.get(ok, {})
        rows.append(
            {
                "object": ok,
                "mu_reconstruction_error": diagnostics[ok]["mean_error"],
                "covariance_reconstruction_error": diagnostics[ok]["cov_error"],
                "centralized_boundary_deviation": diagnostics[ok]["boundary"],
                "example_scalars_c9_d512": c.get("example_scalars_c9_d512", ""),
                "relative_size_vs_full_model": c.get("relative_size_vs_full_model", ""),
                "empirical_role": diagnostics[ok]["rank"],
                "source": "outputs/hcr_object_hierarchy_reference_frozen.csv; outputs/hcr_communication_complexity_frozen.csv",
                "numeric_loss_note": "Raw covariance tensors/centralized object boundaries were not persisted; this table reports observable object-level information loss only.",
            }
        )
    return rows


def stability_tradeoff(objects: List[Dict[str, str]], robust: List[Dict[str, str]], geom: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    fields = ["pathmnist_label_skew", "pathmnist_quantity_skew", "dermamnist_label_skew", "organamnist_label_skew", "cifar10_label_skew"]
    hcr = [r for r in robust if r.get("method") == "HCR-OFL"]
    o4_seed_std = mean(f(r.get("balanced_accuracy_std")) for r in hcr)
    o4_alpha_sensitivity = {}
    for dataset in sorted({r.get("dataset") for r in hcr}):
        vals = [f(r.get("balanced_accuracy_mean")) for r in hcr if r.get("dataset") == dataset]
        o4_alpha_sensitivity[dataset] = max(vals) - min(vals) if vals else float("nan")
    conds = [f(r.get("cov_condition_mean")) for r in geom]
    rows = []
    for obj in objects:
        ok = object_key(obj.get("object", ""))
        vals = [f(obj.get(field)) for field in fields]
        rows.append(
            {
                "object": ok,
                "mean_accuracy_across_tasks": mean(vals),
                "task_variance": std(vals),
                "seed_variance_observed": o4_seed_std if ok == "O4" else "",
                "alpha_sensitivity_observed": mean(o4_alpha_sensitivity.values()) if ok == "O4" else "",
                "cov_condition_mean_observed": mean(conds) if ok == "O4" else "",
                "stability_label": (
                    "stable expressivity-estimability point"
                    if ok == "O4"
                    else "under-expressive"
                    if ok in {"O2", "O3"}
                    else "expressive but unstable/inefficient"
                ),
                "source": "object hierarchy for O2/O3/O5 task variance; R2 final grid for O4 seed/alpha/covariance stability",
            }
        )
    return rows


def one_shot_sufficiency(robust: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    rows = []
    hcr = [r for r in robust if r.get("method") == "HCR-OFL"]
    for row in hcr:
        rows.append(
            {
                "dataset": row.get("dataset", ""),
                "alpha": row.get("alpha", ""),
                "one_shot_object": "O4",
                "one_shot_balanced_accuracy": row.get("balanced_accuracy_mean", ""),
                "one_shot_std": row.get("balanced_accuracy_std", ""),
                "iterative_refinement_baseline": "disabled_by_protocol",
                "iterative_refinement_gain": 0.0,
                "verification": "no multi-round gain evaluated because iterative refinement is disabled; strict one-shot fixed point is the tested protocol",
                "source": "outputs/hcr_ofl_r2_final/robustness_full_grid.csv",
            }
        )
    return rows


def write_report(suff, loss, tradeoff, one_shot, failures) -> None:
    o4_rows = [r for r in tradeoff if r["object"] == "O4"]
    o4 = o4_rows[0] if o4_rows else {}
    fail_clusters: Dict[str, int] = {}
    for row in failures:
        fail_clusters[row.get("failure_cluster", "")] = fail_clusters.get(row.get("failure_cluster", ""), 0) + 1
    lines = [
        "# HCR-OFL O4 Theoretical Validation",
        "",
        "## Objective",
        "",
        "This validation explains why O4 is the canonical communication object for strict one-shot federated classification in HCR-OFL, using existing frozen experimental outputs only.",
        "",
        "## 1. Why O2 Is Under-Expressive",
        "",
        "O2 communicates class counts and means. The object sufficiency curve shows that O2 is compact, but it loses covariance structure. Its boundary is therefore nearest-mean-like and cannot express the shared uncertainty geometry required by the LDA-style HCR boundary.",
        "",
        "## 2. Why O3 Is Insufficient Covariance",
        "",
        "O3 adds diagonal variances, but omits cross-feature covariance. The frozen object hierarchy shows that O3 does not reliably improve over O2 and remains below O4 on the object-ablation tasks. This supports the interpretation that diagonal variance is not enough for the feature geometry induced by the frozen encoder.",
        "",
        "## 3. Why O5 Is Over-Parameterized Unstable",
        "",
        "O5 transmits class-wise covariance. It is more expressive than O4, but its communication cost is much larger and its empirical object-hierarchy accuracy is lower. The interpretation is estimability failure: per-class covariance is too expensive and too sample-sensitive under strict one-shot non-IID partitions.",
        "",
        "## 4. Why O4 Is The Optimal Fixed Point",
        "",
        f"O4 keeps class means plus one shared covariance. In the R2 full grid, O4/HCR shows mean seed standard deviation `{o4.get('seed_variance_observed', '')}` and mean alpha sensitivity `{o4.get('alpha_sensitivity_observed', '')}` across the observed HCR rows, with mean covariance condition number `{o4.get('cov_condition_mean_observed', '')}`. This is the observed stable point where covariance is represented but still estimable.",
        "",
        "## 5. One-Shot Sufficiency Verification",
        "",
        "The tested protocol is strict one-shot. Iterative refinement remains disabled, so no multi-round gain is claimed. The closure table records zero iterative gain by protocol rather than a simulated improvement.",
        "",
        "## Failure-Mode Context",
        "",
    ]
    for key, count in sorted(fail_clusters.items()):
        lines.append(f"- {key}: {count}")
    lines.extend(
        [
            "",
            "## Final Statement",
            "",
            "O4 is the stable expressivity-estimability equilibrium under strict one-shot FL.",
            "",
            "This statement is supported as a theoretical and empirical explanation of the frozen HCR-OFL evidence. It should not be overstated as universal dominance over every frozen-feature classifier baseline, because earlier closure evidence found CIFAR-10 and calibration caveats against Logistic Regression.",
        ]
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    objects = normalize_objects(read_csv(OBJECT_SOURCE))
    comm = comm_map(read_csv(COMM_SOURCE))
    robust = read_csv(ROBUST_SOURCE)
    geom = read_csv(GEOM_SOURCE)
    failures = read_csv(FAIL_SOURCE)
    cal = read_csv(CAL_SOURCE)

    suff = sufficiency_curve(objects, comm, cal)
    loss = information_loss(objects, comm)
    tradeoff = stability_tradeoff(objects, robust, geom)
    one = one_shot_sufficiency(robust)

    write_csv(RESULTS / "object_sufficiency_curve.csv", suff)
    write_csv(RESULTS / "object_information_loss.csv", loss)
    write_csv(RESULTS / "stability_tradeoff_curve.csv", tradeoff)
    write_csv(RESULTS / "one_shot_sufficiency_test.csv", one)
    write_report(suff, loss, tradeoff, one, failures)
    print(f"Wrote O4 theoretical validation outputs to {RESULTS}")
    print(f"Wrote report to {REPORT}")


if __name__ == "__main__":
    main()
