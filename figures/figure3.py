import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = "./data1"
OUT_DIR = "./figures"
os.makedirs(OUT_DIR, exist_ok=True)

AB_FILE = os.path.join(DATA_DIR, "ablation_oobject.csv")
CM_FILE = os.path.join(DATA_DIR, "communication_cost.csv")

# =========================
# Nature final style
# =========================
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{OUT_DIR}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)

def safe_mean_std(df, cols):
    vals = df[cols].astype(float)
    return vals.mean(axis=1), vals.std(axis=1)

def human(v):
    if pd.isna(v):
        return "N/A"
    v = float(v)
    if v >= 1e6:
        return f"{v/1e6:.2f}M"
    if v >= 1e3:
        return f"{v/1e3:.1f}K"
    return f"{int(v)}"

# =========================
# load data
# =========================
df = pd.read_csv(AB_FILE)
cm = pd.read_csv(CM_FILE)

objects = ["O2 / NCM", "O3 / Diag-G", "O4-base", "O4-final", "O5 / QDA"]

acc_cols = [
    "pathmnist_label_skew",
    "pathmnist_quantity_skew",
    "dermamnist_label_skew",
    "organamnist_label_skew",
    "cifar10_label_skew"
]

df = df.set_index("object").loc[objects].reset_index()

# =========================
# compute mean/std across datasets
# =========================
mean_acc = df[acc_cols].astype(float).mean(axis=1)
std_acc = df[acc_cols].astype(float).std(axis=1)

# =========================
# figure
# =========================
fig = plt.figure(figsize=(12.6, 4.8))
gs = fig.add_gridspec(1, 2, width_ratios=[1.8, 1.0], wspace=0.25)

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])

# =========================================================
# (a) CLEAN ABATION CURVE (NO DATASET ENTANGLEMENT)
# =========================================================
x = np.arange(len(objects))

ax1.fill_between(
    x,
    mean_acc - std_acc,
    mean_acc + std_acc,
    color="#1f77b4",
    alpha=0.18,
    linewidth=0
)

ax1.plot(
    x,
    mean_acc,
    marker="o",
    linewidth=2.6,
    color="#1f77b4"
)

# highlight O4 region
ax1.axvspan(1.7, 3.3, color="#f6d6ad", alpha=0.35)

ax1.text(
    2.5,
    max(mean_acc) + 0.8,
    "O4 optimal trade-off region",
    ha="center",
    fontsize=10,
    color="#8c510a"
)

ax1.set_xticks(x)
ax1.set_xticklabels(objects)
ax1.set_ylabel("Accuracy (%)")
ax1.set_title("(a)")
ax1.set_ylim(min(mean_acc) - 5, max(mean_acc) + 5)
ax1.grid(alpha=0.25)

# =========================================================
# (b) COMMUNICATION COST (CLEAN + INSIGHTFUL)
# =========================================================
cm = cm[cm["method_or_object"].isin(["O2", "O3", "O4", "O5"])].copy()

cm = cm.set_index("method_or_object").loc[["O2", "O3", "O4", "O5"]].reset_index()

bars = ax2.bar(
    cm["method_or_object"],
    cm["example_scalars_c9_d512"].astype(float),
    color=["#9ecae1", "#6baed6", "#d95f02", "#bdbdbd"],
    edgecolor="black",
    linewidth=0.5
)

ax2.set_yscale("log")
ax2.set_ylabel("Message size (log scale)")
ax2.set_title("(b)")
ax2.grid(alpha=0.25)

# annotate values
for b, v in zip(bars, cm["example_scalars_c9_d512"]):
    ax2.text(
        b.get_x() + b.get_width()/2,
        float(v) * 1.12,
        human(v),
        ha="center",
        fontsize=9
    )

# efficiency insight (Nature-level)
o4 = float(cm[cm["method_or_object"] == "O4"]["example_scalars_c9_d512"])
o5 = float(cm[cm["method_or_object"] == "O5"]["example_scalars_c9_d512"])

ax2.text(
    0.5,
    0.02,
    f"O4 achieves ~{o5/o4:.1f}× communication reduction vs O5",
    transform=ax2.transAxes,
    ha="center",
    fontsize=9,
    bbox=dict(facecolor="white", edgecolor="0.85")
)

# =========================
# NO TITLE POLICY (Nature style)
# =========================

save(fig, "Figure_3_FINAL_POLISH")