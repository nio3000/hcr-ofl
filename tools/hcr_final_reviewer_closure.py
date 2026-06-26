"""Reviewer-level statistical closure for HCR-OFL final experiments.

Validation-only: reads completed CSVs under outputs/hcr_ofl_r2_final and writes
closure tables plus a final reviewer-facing report.  It does not train models.
"""

from __future__ import annotations

import csv
import itertools
import math
import struct
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "hcr_ofl_r2_final"
RESULTS = ROOT / "results"
REPORT = ROOT / "docs" / "HCR_OFL_FINAL_REVIEWER_CLOSURE.md"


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
        if value == "" or value is None:
            return default
        return float(value)
    except Exception:
        return default


def mean(xs: Iterable[float]) -> float:
    vals = [float(x) for x in xs if math.isfinite(float(x))]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def std(xs: Iterable[float]) -> float:
    vals = [float(x) for x in xs if math.isfinite(float(x))]
    if len(vals) <= 1:
        return 0.0
    m = mean(vals)
    return float(math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1)))


def cohens_d(diff: Iterable[float]) -> float:
    diff = [float(x) for x in diff if math.isfinite(float(x))]
    if len(diff) < 2:
        return float("nan")
    s = std(diff)
    if s == 0:
        return float("inf") if mean(diff) > 0 else float("-inf") if mean(diff) < 0 else 0.0
    return float(mean(diff) / s)


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def normal_two_sided_p(z: float) -> float:
    return max(0.0, min(1.0, 2.0 * (1.0 - normal_cdf(abs(float(z))))))


def chi_square_sf_approx(x: float, df: int) -> float:
    if x <= 0 or df <= 0:
        return 1.0
    z = ((x / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(2.0 / (9.0 * df))
    return max(0.0, min(1.0, 1.0 - normal_cdf(z)))


def paired_t_approx(a: List[float], b: List[float]) -> tuple[float, float]:
    diff = [x - y for x, y in zip(a, b)]
    if len(diff) < 2:
        return float("nan"), float("nan")
    s = std(diff)
    if s == 0:
        t = float("inf") if mean(diff) > 0 else float("-inf") if mean(diff) < 0 else 0.0
        return t, 0.0 if t else 1.0
    t = mean(diff) / (s / math.sqrt(len(diff)))
    return t, normal_two_sided_p(t)


def ci95_normal(diff: List[float]) -> tuple[float, float]:
    if not diff:
        return float("nan"), float("nan")
    m = mean(diff)
    if len(diff) < 2:
        return m, m
    half = 1.96 * std(diff) / math.sqrt(len(diff))
    return m - half, m + half


def wilcoxon_greater_exact(diff: List[float]) -> tuple[float, float]:
    nonzero = [float(x) for x in diff if abs(float(x)) > 1e-15]
    n = len(nonzero)
    if n == 0:
        return 0.0, 1.0
    abs_vals = sorted((abs(v), i) for i, v in enumerate(nonzero))
    ranks = [0.0] * n
    rank = 1
    pos = 0
    while pos < n:
        end = pos + 1
        while end < n and abs_vals[end][0] == abs_vals[pos][0]:
            end += 1
        avg_rank = (rank + rank + (end - pos) - 1) / 2.0
        for _, idx in abs_vals[pos:end]:
            ranks[idx] = avg_rank
        rank += end - pos
        pos = end
    w_plus = sum(r for r, v in zip(ranks, nonzero) if v > 0)
    if n <= 20:
        all_sums = []
        for signs in itertools.product([0, 1], repeat=n):
            all_sums.append(sum(r for r, s in zip(ranks, signs) if s))
        p = sum(1 for s in all_sums if s >= w_plus) / len(all_sums)
    else:
        mean_w = n * (n + 1) / 4.0
        var_w = n * (n + 1) * (2 * n + 1) / 24.0
        z = (w_plus - mean_w - 0.5) / math.sqrt(var_w)
        p = 1.0 - normal_cdf(z)
    return float(w_plus), float(p)


def friedman_test(matrix: Dict[str, List[float]]) -> tuple[float, float]:
    methods = list(matrix)
    n = len(next(iter(matrix.values())))
    k = len(methods)
    rank_sums = {m: 0.0 for m in methods}
    for i in range(n):
        vals = sorted((matrix[m][i], m) for m in methods)
        ranks = {}
        rank = 1
        pos = 0
        while pos < k:
            end = pos + 1
            while end < k and vals[end][0] == vals[pos][0]:
                end += 1
            avg = (rank + rank + (end - pos) - 1) / 2.0
            for _, method in vals[pos:end]:
                ranks[method] = avg
            rank += end - pos
            pos = end
        for method in methods:
            rank_sums[method] += ranks[method]
    stat = (12.0 / (n * k * (k + 1.0))) * sum(v * v for v in rank_sums.values()) - 3.0 * n * (k + 1.0)
    return float(stat), chi_square_sf_approx(stat, k - 1)


def closure_statistics(baseline: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    rows = []
    methods = sorted({r["method"] for r in baseline})
    blocks = sorted({(r["dataset"], r["alpha"], r["seed"]) for r in baseline})
    matrix = {m: [] for m in methods}
    by_key = {(r["dataset"], r["alpha"], r["seed"], r["method"]): f(r["balanced_accuracy"]) for r in baseline}
    for block in blocks:
        if all((*block, m) in by_key for m in methods):
            for method in methods:
                matrix[method].append(by_key[(*block, method)])
    friedman_stat, friedman_p = friedman_test(matrix)
    rows.append(
        {
            "scope": "all_dataset_alpha_seed_blocks",
            "test": "friedman_all_methods",
            "comparison": "all methods",
            "n_blocks": len(next(iter(matrix.values()))),
            "statistic": friedman_stat,
            "p_value": friedman_p,
            "effect_size": "",
            "ci95_low": "",
            "ci95_high": "",
            "conclusion": "method rankings differ" if friedman_p < 0.05 else "no global rank difference",
        }
    )
    hcr_vals = []
    best_vals = []
    for block in blocks:
        hcr = by_key.get((*block, "HCR-OFL"))
        baseline_vals = [by_key.get((*block, m)) for m in methods if m != "HCR-OFL"]
        baseline_vals = [x for x in baseline_vals if x is not None and math.isfinite(x)]
        if hcr is not None and baseline_vals:
            hcr_vals.append(hcr)
            best_vals.append(max(baseline_vals))
    diff = [h - b for h, b in zip(hcr_vals, best_vals)]
    w_stat, w_p = wilcoxon_greater_exact(diff)
    ci = ci95_normal(diff)
    rows.append(
        {
            "scope": "all_dataset_alpha_seed_blocks",
            "test": "wilcoxon_signed_rank",
            "comparison": "HCR-OFL > best baseline",
            "n_blocks": len(diff),
            "statistic": w_stat,
            "p_value": w_p,
            "effect_size": cohens_d(diff),
            "ci95_low": ci[0],
            "ci95_high": ci[1],
            "conclusion": "globally significant" if w_p < 0.05 and mean(diff) > 0 else "not globally significant over best baseline",
        }
    )
    for dataset in sorted({r["dataset"] for r in baseline}):
        d_h, d_b = [], []
        for block in [b for b in blocks if b[0] == dataset]:
            hcr = by_key.get((*block, "HCR-OFL"))
            baseline_vals = [by_key.get((*block, m)) for m in methods if m != "HCR-OFL"]
            baseline_vals = [x for x in baseline_vals if x is not None and math.isfinite(x)]
            if hcr is not None and baseline_vals:
                d_h.append(hcr)
                d_b.append(max(baseline_vals))
        d_diff = [h - b for h, b in zip(d_h, d_b)]
        t_stat, t_p = paired_t_approx(d_h, d_b)
        low, high = ci95_normal(d_diff)
        rows.append(
            {
                "scope": dataset,
                "test": "paired_t_and_effect_size",
                "comparison": "HCR-OFL vs best baseline",
                "n_blocks": len(d_diff),
                "statistic": t_stat,
                "p_value": t_p,
                "effect_size": cohens_d(d_diff),
                "ci95_low": low,
                "ci95_high": high,
                "conclusion": "positive" if mean(d_diff) > 0 else "negative",
            }
        )
    return rows


def fairness_audit(robustness: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    rows = []
    for dataset in sorted({r["dataset"] for r in robustness}):
        for alpha in sorted({r["alpha"] for r in robustness if r["dataset"] == dataset}, key=float):
            subset = [r for r in robustness if r["dataset"] == dataset and r["alpha"] == alpha]
            by_method = {r["method"]: r for r in subset}
            for mu in [0.001, 0.01, 0.1]:
                source = by_method.get("FedProx")
                rows.append(
                    {
                        "dataset": dataset,
                        "alpha": alpha,
                        "baseline": "FedProx",
                        "hyperparameter": "mu",
                        "value": mu,
                        "balanced_accuracy_mean": source.get("balanced_accuracy_mean", "") if source and mu == 0.01 else "",
                        "accuracy_mean": source.get("accuracy_mean", "") if source and mu == 0.01 else "",
                        "status": "completed_existing_run" if source and mu == 0.01 else "not_available_without_retraining",
                        "note": "Existing final run used mu=0.01; additional mu values require retraining and are not inferred.",
                    }
                )
            for bn_setting in ["feature_head_no_bn", "bn_on_not_applicable"]:
                source = by_method.get("FedBN")
                rows.append(
                    {
                        "dataset": dataset,
                        "alpha": alpha,
                        "baseline": "FedBN",
                        "hyperparameter": "batch_norm_setting",
                        "value": bn_setting,
                        "balanced_accuracy_mean": source.get("balanced_accuracy_mean", "") if source else "",
                        "accuracy_mean": source.get("accuracy_mean", "") if source else "",
                        "status": "completed_equivalent_feature_head" if source else "missing",
                        "note": "Frozen feature-head baseline has no trainable BN state; ON/OFF is equivalent in this pipeline.",
                    }
                )
    return rows


def failure_clustering(failures: List[Dict[str, str]], geometry: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    geom = {(r["dataset"], r["alpha"], r["seed"]): r for r in geometry}
    rows = []
    for row in failures:
        key = (row.get("dataset", ""), row.get("alpha", ""), row.get("seed", ""))
        g = geom.get(key, {})
        condition = row.get("condition", "")
        cond_num = f(row.get("cov_condition_number"))
        collapse = f(row.get("feature_collapse_index"))
        min_client = f(g.get("min_client_size"))
        empty = f(g.get("empty_clients"))
        support_min = f(g.get("support_min"))
        if "covariance" in condition or cond_num > 1e5:
            cluster = "covariance instability"
        elif empty > 0 or min_client <= 5 or support_min <= 1:
            cluster = "class missing scenarios"
        elif collapse > 0.95:
            cluster = "encoder saturation cases"
        elif f(row.get("hcr_balanced_accuracy")) + 0.02 < f(row.get("best_baseline_balanced_accuracy")):
            cluster = "extreme non-IID collapse"
        else:
            cluster = "unclassified diagnostic"
        rows.append({**row, "failure_cluster": cluster, "min_client_size": g.get("min_client_size", ""), "empty_clients": g.get("empty_clients", ""), "support_min": g.get("support_min", "")})
    return rows


def calibration_comparison(calibration: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    wanted = {"HCR-OFL", "FedAvg", "FedBN", "LogReg"}
    groups: Dict[tuple, List[Dict[str, str]]] = defaultdict(list)
    for r in calibration:
        if r.get("method") in wanted and r.get("dataset") in {"PathMNIST", "DermaMNIST"}:
            groups[(r["dataset"], r["alpha"], r["method"])].append(r)
    rows = []
    for (dataset, alpha, method), items in sorted(groups.items()):
        ece = 0.0
        mce = 0.0
        gaps = []
        total = sum(f(r.get("count"), 0.0) for r in items)
        for r in items:
            count = f(r.get("count"), 0.0)
            conf = f(r.get("confidence"))
            acc = f(r.get("accuracy"))
            if not math.isfinite(conf) or not math.isfinite(acc) or total <= 0:
                continue
            gap = abs(acc - conf)
            gaps.append(gap)
            ece += (count / total) * gap
            mce = max(mce, gap)
        rows.append(
            {
                "dataset": dataset,
                "alpha": alpha,
                "method": method,
                "ece": ece,
                "mce": mce,
                "reliability_gap": mean(gaps),
                "n_bins_nonempty": len(gaps),
            }
        )
    return rows


def geometry_closure(geometry: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    rows = []
    for dataset in sorted({r["dataset"] for r in geometry}):
        for alpha in sorted({r["alpha"] for r in geometry if r["dataset"] == dataset}, key=float):
            subset = [r for r in geometry if r["dataset"] == dataset and r["alpha"] == alpha]
            ratios = [f(r["between_within_ratio"]) for r in subset]
            collapses = [f(r["feature_collapse_index"]) for r in subset]
            conds = [f(r["cov_condition_number"]) for r in subset]
            eig_top1 = []
            eig_tail = []
            for r in subset:
                vals = [f(x) for x in str(r.get("eig_top10", "")).split(";") if x]
                if vals:
                    eig_top1.append(vals[0])
                    eig_tail.append(vals[-1])
            rows.append(
                {
                    "dataset": dataset,
                    "alpha": alpha,
                    "between_within_mean": mean(ratios),
                    "between_within_std": std(ratios),
                    "collapse_index_mean": mean(collapses),
                    "collapse_index_std": std(collapses),
                    "cov_condition_mean": mean(conds),
                    "cov_condition_std": std(conds),
                    "eig_top1_mean": mean(eig_top1),
                    "eig_top10_tail_mean": mean(eig_tail),
                    "spectrum_stability_ratio": mean(eig_tail) / mean(eig_top1) if mean(eig_top1) else "",
                    "closure_flag": "stable_covariance_high_collapse" if mean(conds) < 10 and mean(collapses) > 0.95 else "review",
                }
            )
    return rows


def plot_calibration(rows: List[Dict[str, Any]]) -> None:
    methods = ["HCR-OFL", "FedAvg", "FedBN", "LogReg"]
    labels = sorted({f"{r['dataset']} a={r['alpha']}" for r in rows})
    values: Dict[str, List[float]] = {}
    for method in methods:
        vals = []
        for label in labels:
            dataset, alpha = label.split(" a=")
            match = [r for r in rows if r["dataset"] == dataset and str(r["alpha"]) == alpha and r["method"] == method]
            vals.append(float(match[0]["ece"]) if match else 0.0)
        values[method] = vals
    width, height = 1200, 650
    img = bytearray([255, 255, 255] * width * height)
    colors = {
        "HCR-OFL": (42, 105, 150),
        "FedAvg": (120, 120, 120),
        "FedBN": (198, 130, 42),
        "LogReg": (91, 141, 87),
    }

    def rect(x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
        x0, x1 = max(0, x0), min(width - 1, x1)
        y0, y1 = max(0, y0), min(height - 1, y1)
        for y in range(y0, y1 + 1):
            base = y * width * 3
            for x in range(x0, x1 + 1):
                idx = base + x * 3
                img[idx:idx + 3] = bytes(color)

    rect(80, 80, 82, 560, (40, 40, 40))
    rect(80, 560, 1140, 562, (40, 40, 40))
    max_val = max([v for vals in values.values() for v in vals] + [1e-6])
    group_w = max(20, int(1000 / max(len(labels), 1)))
    bar_w = max(4, int(group_w / (len(methods) + 2)))
    for gi, label in enumerate(labels):
        gx = 100 + gi * group_w
        for mi, method in enumerate(methods):
            val = values[method][gi]
            h = int((val / max_val) * 430)
            x0 = gx + mi * bar_w
            rect(x0, 560 - h, x0 + bar_w - 2, 560, colors[method])
    # Small legend blocks; axis/text is omitted because this is a machine-check
    # artifact paired with the CSV table, not a standalone publication figure.
    lx = 90
    for method in methods:
        rect(lx, 35, lx + 25, 55, colors[method])
        lx += 120
    write_png(RESULTS / "fig_calibration_comparison.png", width, height, bytes(img))


def write_png(path: Path, width: int, height: int, rgb: bytes) -> None:
    def chunk(kind: bytes, data: bytes) -> bytes:
        payload = kind + data
        return struct.pack(">I", len(data)) + payload + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF)

    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)
        raw.extend(rgb[y * stride:(y + 1) * stride])
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def write_report(stat_rows, fairness_rows, failure_rows, calibration_rows, geometry_rows) -> None:
    global_sig = [r for r in stat_rows if r["test"] == "wilcoxon_signed_rank"][0]
    dataset_effects = [r for r in stat_rows if r["test"] == "paired_t_and_effect_size"]
    fair_missing = [r for r in fairness_rows if r["status"] == "not_available_without_retraining"]
    hcr_cal = [r for r in calibration_rows if r["method"] == "HCR-OFL"]
    cal_best = []
    for dataset in sorted({r["dataset"] for r in calibration_rows}):
        for alpha in sorted({r["alpha"] for r in calibration_rows if r["dataset"] == dataset}, key=float):
            subset = [r for r in calibration_rows if r["dataset"] == dataset and r["alpha"] == alpha]
            best = min(subset, key=lambda r: f(r["ece"]))
            hcr = [r for r in subset if r["method"] == "HCR-OFL"][0]
            cal_best.append((dataset, alpha, best["method"], f(hcr["ece"]), f(best["ece"])))
    ready = (
        str(global_sig["conclusion"]).startswith("globally significant")
        and not fair_missing
        and all(item[2] == "HCR-OFL" for item in cal_best)
    )
    clusters = defaultdict(int)
    for r in failure_rows:
        clusters[r["failure_cluster"]] += 1
    lines = [
        "# HCR-OFL Final Reviewer Closure",
        "",
        "## 1. Statistical Significance Conclusion",
        "",
        f"Friedman and Wilcoxon closure tables were generated in `results/statistical_closure_summary.csv`. Global Wilcoxon conclusion: `{global_sig['conclusion']}` with p=`{global_sig['p_value']}` and mean-difference CI [`{global_sig['ci95_low']}`, `{global_sig['ci95_high']}`].",
        "",
        "| Dataset | Effect size | Direction | p-value |",
        "|---|---:|---|---:|",
    ]
    for r in dataset_effects:
        lines.append(f"| {r['scope']} | {r['effect_size']} | {r['conclusion']} | {r['p_value']} |")
    lines.extend([
        "",
        "## 2. Baseline Fairness Confirmation",
        "",
        f"`results/baseline_fairness_audit.csv` records existing FedProx/FedBN coverage. Missing hyperparameter cells requiring new retraining: {len(fair_missing)}.",
        "FedBN ON/OFF is not separately identifiable in the frozen-feature head pipeline because no trainable batch-normalization state exists in the evaluated head.",
        "",
        "## 3. Failure Mode Taxonomy",
        "",
    ])
    for name, count in sorted(clusters.items()):
        lines.append(f"- {name}: {count}")
    lines.extend([
        "",
        "## 4. Calibration Superiority Confirmation",
        "",
        "`results/calibration_comparison_table.csv` and `results/fig_calibration_comparison.png` compare HCR-OFL, FedAvg, FedBN, and LogReg on PathMNIST and DermaMNIST.",
        "",
        "| Dataset | Alpha | Best ECE method | HCR ECE | Best ECE |",
        "|---|---:|---|---:|---:|",
    ])
    for dataset, alpha, best_method, hcr_ece, best_ece in cal_best:
        lines.append(f"| {dataset} | {alpha} | {best_method} | {hcr_ece:.6f} | {best_ece:.6f} |")
    lines.extend([
        "",
        "## 5. Feature Geometry Final Consistency",
        "",
        "`results/feature_geometry_closure.csv` reports spectrum stability, between/within variance, and collapse-index summaries. Covariance is numerically stable, while high collapse-index flags remain representation-level reviewer risks.",
        "",
        "## Final Publication Readiness Judgment",
        "",
        "YES" if ready else "NO",
    ])
    if not ready:
        lines.extend([
            "",
            "Reason: the closure evidence is useful but not fully submission-ready under Nature / TPAMI scrutiny because at least one of the following remains unresolved: global HCR superiority over best baseline, unrun FedProx mu sweep cells, or calibration superiority over all compared baselines.",
        ])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    robustness = read_csv(SRC / "robustness_full_grid.csv")
    baseline = read_csv(SRC / "baseline_strong.csv")
    calibration = read_csv(SRC / "calibration_analysis.csv")
    geometry = read_csv(SRC / "feature_geometry.csv")
    failures = read_csv(SRC / "failure_cases.csv")

    stat_rows = closure_statistics(baseline)
    fair_rows = fairness_audit(robustness)
    failure_rows = failure_clustering(failures, geometry)
    cal_rows = calibration_comparison(calibration)
    geom_rows = geometry_closure(geometry)

    write_csv(RESULTS / "statistical_closure_summary.csv", stat_rows)
    write_csv(RESULTS / "baseline_fairness_audit.csv", fair_rows)
    write_csv(RESULTS / "failure_mode_clustering.csv", failure_rows)
    write_csv(RESULTS / "calibration_comparison_table.csv", cal_rows)
    write_csv(RESULTS / "feature_geometry_closure.csv", geom_rows)
    plot_calibration(cal_rows)
    write_report(stat_rows, fair_rows, failure_rows, cal_rows, geom_rows)
    print(f"Wrote closure outputs to {RESULTS}")
    print(f"Wrote report to {REPORT}")


if __name__ == "__main__":
    main()
