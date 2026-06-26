import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = "./data1"
OUT_DIR = "./figures"
os.makedirs(OUT_DIR, exist_ok=True)

DIR_FILE = os.path.join(DATA_DIR, "dirichlet_sweep.csv")
CLIENT_FILE = os.path.join(DATA_DIR, "robustness_clients.csv")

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
    fig.savefig(os.path.join(OUT_DIR, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def safe_band(y, err):
    y = np.array(y, dtype=float)
    err = np.array(err, dtype=float)
    return y - err, y + err


# =========================
# Figure 4 v4 (single unified figure)
# =========================
def fig4_v4():

    fig = plt.figure(figsize=(12.6, 4.6))
    gs = fig.add_gridspec(1, 2, wspace=0.28)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # =====================================================
    # (a) Dirichlet robustness
    # =====================================================
    df = pd.read_csv(DIR_FILE)

    methods = ["Local-only", "FedAvg", "FedProx", "HCR-OFL"]

    for m in methods:
        sub = df[df["method"] == m].sort_values("alpha")

        if sub.empty:
            continue

        x = sub["alpha"].values
        y = sub["mean_balanced_acc"].values
        e = sub["std_balanced_acc"].values

        ax1.plot(x, y, marker="o", linewidth=2, label=m)

        lo, hi = safe_band(y, e)
        ax1.fill_between(x, lo, hi, alpha=0.12)

    # robustness highlight region (critical insight)
    ax1.axvspan(0.3, 0.7, color="#f6d6ad", alpha=0.35)

    ax1.text(
        0.5, np.max(df["mean_balanced_acc"]) + 0.01,
        "High heterogeneity stress region",
        ha="center",
        fontsize=10,
        color="#8c510a"
    )

    ax1.set_xlabel("Dirichlet α (heterogeneity strength)")
    ax1.set_ylabel("Balanced accuracy")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False)
    ax1.set_title("(a) Distribution shift robustness")

    # =====================================================
    # (b) Participation robustness
    # =====================================================
    df2 = pd.read_csv(CLIENT_FILE)

    datasets = df2["dataset"].unique()

    for ds in datasets:
        sub = df2[df2["dataset"] == ds].sort_values("participation_rate")

        x = sub["participation_rate"].values
        y = sub["balanced_acc_mean"].values
        e = sub["balanced_acc_std"].values

        ax2.plot(x, y, marker="o", linewidth=2, label=ds)

        lo, hi = safe_band(y, e)
        ax2.fill_between(x, lo, hi, alpha=0.12)

    ax2.set_xlabel("Client participation rate")
    ax2.set_ylabel("Balanced accuracy")
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=False)
    ax2.set_title("(b) System participation robustness")

    # =====================================================
    # GLOBAL ROBUSTNESS CLAIM (NATURE KEY ELEMENT)
    # =====================================================

    save(fig, "Figure_4_HCR-OFL_maintains_stable_performance_under_distribution_and_system-level_stress")


if __name__ == "__main__":
    fig4_v4()
    print("Figure 4 completed.")