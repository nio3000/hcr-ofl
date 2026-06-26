import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA = "./data1"
OUT = "./figures"
os.makedirs(OUT, exist_ok=True)

# =========================
# CAMERA READY STYLE
# =========================
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "axes.linewidth": 0.8,
    "lines.linewidth": 2.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 150
})


# =========================
# SAVE FUNCTION
# =========================
def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.pdf", dpi=600, bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.eps", bbox_inches="tight")
    plt.close(fig)


# =========================
# SAFE METRIC PICKER
# =========================
def metric(df):
    for c in [
        "mean_balanced_acc",
        "balanced_accuracy",
        "mean_acc",
        "accuracy",
        "macro_f1"
    ]:
        if c in df.columns:
            return c
    raise ValueError(f"No metric found: {list(df.columns)}")


# =========================
# FIGURE 2
# =========================
def fig2():
    df = pd.read_csv(f"{DATA}/main_results.csv")
    base = pd.read_csv(f"{DATA}/baseline_strong.csv")

    m = metric(df)

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.5))

    for method in df["method"].unique():
        sub = df[df["method"] == method]
        ax[0].plot(sub["dataset"], sub[m], marker="o", label=method)

    g = base.groupby("method")[base.columns[-1]].mean()
    ax[1].bar(g.index, g.values)

    save(fig, "Figure_2_MainResults")


# =========================
# FIGURE 3
# =========================
def fig3():
    df = pd.read_csv(f"{DATA}/ablation_oobject.csv")

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.5))

    if "object" in df.columns:
        num_cols = df.select_dtypes(include=np.number).columns
        y = df[num_cols].mean(axis=1) if len(num_cols) > 0 else range(len(df))
        ax[0].plot(df["object"], y, marker="o")

    cm = pd.read_csv(f"{DATA}/communication_cost.csv")
    ax[1].bar(cm.iloc[:,0], cm.iloc[:,1])

    save(fig, "Figure_3_O4")


# =========================
# FIGURE 4
# =========================
def fig4():
    df1 = pd.read_csv(f"{DATA}/partition_severity_scan.csv")
    df2 = pd.read_csv(f"{DATA}/robustness_clients.csv")

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.5))

    for m in df1["method"].unique():
        sub = df1[df1["method"] == m]
        ax[0].plot(sub.iloc[:,1], sub.iloc[:,2])

    for d in df2["dataset"].unique():
        sub = df2[df2["dataset"] == d]
        ax[1].plot(sub.iloc[:,1], sub.iloc[:,2])

    save(fig, "Figure_4_Robustness")


# =========================
# FIGURE 5
# =========================
def fig5():
    df = pd.read_csv(f"{DATA}/robustness_full_grid.csv")

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.5))

    num = df.select_dtypes(include=np.number).columns

    ax[0].scatter(df[num[0]], df[num[1]])

    gap = np.abs(df[num[0]] - df[num[1]])
    ax[1].scatter(df[num[0]], gap)

    save(fig, "Figure_5_Calibration")


# =========================
# FIGURE 6
# =========================
def fig6():
    df = pd.read_csv(f"{DATA}/partition_severity_scan.csv")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))

    ax[0].plot(df.iloc[:,1], df.iloc[:,2])

    ax[1].scatter(df.iloc[:,1], df.iloc[:,2])

    ax[2].text(0.3, 0.5, "Statistical Evidence")

    save(fig, "Figure_6_Evidence")


# =========================
# RUN ALL
# =========================
if __name__ == "__main__":
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    print("CAMERA READY FIGURES GENERATED")