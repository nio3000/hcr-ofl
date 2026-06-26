import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = "./data1"
OUT_DIR = "./figures"
os.makedirs(OUT_DIR, exist_ok=True)

SEVERITY = os.path.join(DATA_DIR, "partition_severity_scan.csv")
ROBUST = os.path.join(DATA_DIR, "robustness_full_grid.csv")
STAT = os.path.join(DATA_DIR, "statistical_significance.csv")
FAIL = os.path.join(DATA_DIR, "failure_cases.csv")

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{OUT_DIR}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# =========================================================
# (a) Severity consistency check
# =========================================================
def fig6():

    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # -------------------------
    # A: partition severity
    # -------------------------
    df = pd.read_csv(SEVERITY)

    for m in df["method"].unique():
        sub = df[df["method"] == m].sort_values("skew_level")

        ax[0].plot(
            sub["skew_level"],
            sub["mean_balanced_acc"],
            marker="o",
            linewidth=2,
            label=m
        )

    ax[0].set_title("(a) Partition severity")
    ax[0].set_xlabel("Skew level")
    ax[0].set_ylabel("Balanced accuracy")
    ax[0].grid(alpha=0.25)

    # -------------------------
    # B: robustness consistency
    # -------------------------
    df2 = pd.read_csv(ROBUST)

    if "balanced_accuracy_mean" in df2.columns:
        ycol = "balanced_accuracy_mean"
    else:
        ycol = df2.columns[2]

    for m in df2["method"].unique():
        sub = df2[df2["method"] == m]

        ax[1].scatter(
            sub["accuracy_mean"],
            sub[ycol],
            alpha=0.7,
            label=m
        )

    ax[1].set_title("(b) Stability landscape")
    ax[1].set_xlabel("Accuracy")
    ax[1].set_ylabel("Balanced accuracy")
    ax[1].grid(alpha=0.25)

    # -------------------------
    # C: statistical significance
    # -------------------------
    try:
        df3 = pd.read_csv(STAT)

        if "p_value" in df3.columns:
            ax[2].bar(df3.index, -np.log10(df3["p_value"] + 1e-12))
            ax[2].set_title("(c) Statistical significance (-log p)")
            ax[2].set_ylabel("-log10(p)")
        else:
            ax[2].text(0.2, 0.5, "No p-value column", fontsize=10)

    except:
        ax[2].text(0.2, 0.5, "No statistical file", fontsize=10)

    ax[2].grid(alpha=0.25)

    # -------------------------
    # global title (optional but Nature style)
    # -------------------------

    save(fig, "Figure_6_Evidence_of_robustness,_stability,_and_statistical_validity")
    print("Figure 6 completed")


if __name__ == "__main__":
    fig6()