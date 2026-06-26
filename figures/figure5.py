import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = "./data1"
OUT_DIR = "./figures"
os.makedirs(OUT_DIR, exist_ok=True)

FILE = os.path.join(DATA_DIR, "robustness_full_grid.csv")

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


# =========================
# load REAL data only
# =========================
df = pd.read_csv(FILE)

required = [
    "dataset",
    "method",
    "accuracy_mean",
    "balanced_accuracy_mean",
    "macro_f1_mean"
]

for c in required:
    if c not in df.columns:
        raise ValueError(f"Missing column: {c}. Available: {list(df.columns)}")


# =========================
# Figure 5 v2 (FINAL)
# =========================
def fig5_v2():

    fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.6))

    methods = df["method"].unique()

    # =====================================================
    # (a) Representation consistency space (NO FAKE GEOMETRY)
    # =====================================================
    for m in methods:
        sub = df[df["method"] == m]

        if sub.empty:
            continue

        # projection space: balanced vs macro-f1
        ax[0].scatter(
            sub["balanced_accuracy_mean"],
            sub["macro_f1_mean"],
            alpha=0.85,
            label=m
        )

    ax[0].set_xlabel("Balanced Accuracy")
    ax[0].set_ylabel("Macro-F1")
    ax[0].grid(alpha=0.25)

    ax[0].set_title("(a) Representation consistency space")

    ax[0].legend(frameon=False)

    # =====================================================
    # (b) Calibration deviation landscape (REAL COMPUTATION ONLY)
    # =====================================================
    df["calibration_gap"] = np.abs(
        df["accuracy_mean"] - df["balanced_accuracy_mean"]
    )

    for m in methods:
        sub = df[df["method"] == m]

        if sub.empty:
            continue

        ax[1].scatter(
            sub["accuracy_mean"],
            sub["calibration_gap"],
            alpha=0.85,
            label=m
        )

    ax[1].set_xlabel("Accuracy")
    ax[1].set_ylabel("|Accuracy - Balanced Accuracy|")
    ax[1].grid(alpha=0.25)

    ax[1].set_title("(b) Calibration deviation landscape")

    # =====================================================
    # global scientific statement (Nature-style)
    # =====================================================


    save(fig, "Figure_5_Feature_consistency_and_calibration_behavior_of_HCR-OFL")


if __name__ == "__main__":
    fig5_v2()
    print("Figure 5  completed (Nature final)")


