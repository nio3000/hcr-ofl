import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATA = "./data1"
OUT = "./figures"
os.makedirs(OUT, exist_ok=True)

# =========================
# Nature publication style
# =========================
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.linewidth": 0.8,
})

# =========================
# save utility
# =========================
def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)

# =========================
# safe column picker
# =========================
def pick(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Missing columns {candidates}\nAvailable: {list(df.columns)}")

# =========================
# Figure 2 (FINAL POLISHED)
# =========================
def fig2():

    df = pd.read_csv(f"{DATA}/main_results.csv")
    base = pd.read_csv(f"{DATA}/baseline_strong.csv")

    metric = pick(df, ["mean_balanced_acc", "balanced_acc", "mean_acc", "accuracy"])
    std_metric = pick(df, ["std_balanced_acc", "std_acc", "std", metric])

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # =========================================================
    # (a) Cross-dataset performance (with error bars)
    # =========================================================
    datasets = ["PathMNIST", "OrganAMNIST", "CIFAR-10", "DermaMNIST"]

    methods = df["method"].unique()

    for m in methods:
        sub = df[df["method"] == m]

        means = []
        stds = []

        for d in datasets:
            vals = sub[sub["dataset"] == d][metric]
            means.append(vals.mean())
            stds.append(vals.std() if len(vals) > 1 else 0)

        # highlight HCR-OFL
        if "HCR" in m.upper():
            ax[0].errorbar(
                datasets,
                means,
                yerr=stds,
                marker="o",
                linewidth=2.8,
                markersize=7,
                capsize=3,
                label=m,
                color="#1f77b4",
                zorder=3
            )
        else:
            ax[0].errorbar(
                datasets,
                means,
                yerr=stds,
                marker="o",
                linewidth=1.2,
                markersize=4,
                capsize=2,
                alpha=0.5,
                color="gray",
                zorder=1
            )

    ax[0].set_title("(a) Cross-dataset Performance")
    ax[0].set_ylabel("Balanced Accuracy")

    # =========================================================
    # (b) Baseline comparison (Nature-style emphasis)
    # =========================================================
    base_metric = "accuracy" if "accuracy" in base.columns else base.columns[-1]

    g = base.groupby("method")[base_metric].mean().sort_values()

    # color system (Nature standard)
    colors = []
    for m in g.index:
        if "HCR" in m.upper():
            colors.append("#1f77b4")  # main method
        elif "Local" in m:
            colors.append("#d95f02")  # secondary baseline
        else:
            colors.append("#9aa0a6")  # neutral baseline

    bars = ax[1].bar(
        g.index,
        g.values,
        color=colors,
        edgecolor="black",
        linewidth=0.4
    )

    # reference line (FedAvg baseline)
    if "FedAvg" in g.index:
        ax[1].axhline(
            g["FedAvg"],
            linestyle="--",
            linewidth=1.2,
            color="black",
            alpha=0.7
        )

    # emphasize HCR-OFL bar
    for i, m in enumerate(g.index):
        if "HCR" in m.upper():
            bars[i].set_linewidth(1.2)
            bars[i].set_edgecolor("#1f77b4")

    ax[1].set_title("(b) Baseline Comparison")
    ax[1].set_ylabel("Accuracy")
    ax[1].tick_params(axis="x", rotation=25)

    # =========================
    # save
    # =========================
    save(fig, "Figure_2_Nature_Final")


if __name__ == "__main__":
    fig2()
    print("Figure 2  DONE")