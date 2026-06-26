# make_hcr_figures.py
# -*- coding: utf-8 -*-

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch


# =========================
# Global style
# =========================

OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.titlesize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
})

# Nature-like restrained palette
COLOR_MAIN = "#4C78A8"      # muted blue
COLOR_SECOND = "#72B7B2"    # teal
COLOR_STRESS = "#E45756"    # muted red
COLOR_GRAY = "#6B7280"
COLOR_LIGHT_GRAY = "#E5E7EB"
COLOR_DARK = "#111827"

# Heatmap colormap: light gray-blue to muted blue
HEAT_CMAP = LinearSegmentedColormap.from_list(
    "nature_blue",
    ["#F3F4F6", "#D8E5F0", "#9EC1DC", "#4C78A8", "#1F4E79"]
)


def save_figure(fig, basename):
    """Save figure as PDF, SVG, and high-resolution PNG."""
    fig.savefig(os.path.join(OUT_DIR, f"{basename}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, f"{basename}.svg"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, f"{basename}.png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def clean_axis(ax):
    """Nature-like clean axis styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(width=0.6, length=3)


# =========================
# Figure 2
# Main results overview
# =========================

def make_figure_2():
    datasets_short = [
        "PathMNIST\nlabel skew",
        "PathMNIST\nquantity skew",
        "OrganAMNIST",
        "CIFAR-10",
        "DermaMNIST"
    ]

    acc = np.array([90.36, 90.36, 94.00, 93.11, 78.40])

    metrics = np.array([
        [90.36, 86.87, 87.02, 93.04],
        [90.36, 86.87, 87.02, 93.04],
        [94.00, 93.48, 93.28, 96.40],
        [93.11, 93.10, 93.11, 96.26],
        [78.40, 62.97, 63.54, 79.24],
    ])

    metric_names = ["Acc.", "Macro-F1", "Bal. Acc.", "AUC"]

    fig = plt.figure(figsize=(7.2, 3.2))
    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.05, 1.25],
        wspace=0.35
    )

    # Panel A: accuracy bar chart
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(datasets_short))

    bar_colors = [COLOR_MAIN, COLOR_MAIN, COLOR_MAIN, COLOR_SECOND, COLOR_STRESS]
    bars = ax1.bar(
        x,
        acc,
        width=0.68,
        color=bar_colors,
        edgecolor="white",
        linewidth=0.5
    )

    ax1.set_ylim(70, 100)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets_short, rotation=35, ha="right")
    ax1.set_title("Main-protocol accuracy", pad=8)
    clean_axis(ax1)

    ax1.grid(axis="y", color=COLOR_LIGHT_GRAY, linewidth=0.5, alpha=0.8)
    ax1.set_axisbelow(True)

    for b, v in zip(bars, acc):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 0.7,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=7,
            color=COLOR_DARK
        )

    ax1.annotate(
        "Improved\nstress case",
        xy=(4, 78.40),
        xytext=(3.35, 84.5),
        arrowprops=dict(arrowstyle="-", color=COLOR_GRAY, lw=0.7),
        ha="left",
        va="center",
        fontsize=7,
        color=COLOR_DARK
    )

    ax1.text(
        -0.18, 1.08, "A",
        transform=ax1.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left"
    )

    # Panel B: metric heatmap
    ax2 = fig.add_subplot(gs[0, 1])

    im = ax2.imshow(
        metrics,
        cmap=HEAT_CMAP,
        vmin=60,
        vmax=100,
        aspect="auto"
    )

    ax2.set_xticks(np.arange(len(metric_names)))
    ax2.set_xticklabels(metric_names)
    ax2.set_yticks(np.arange(len(datasets_short)))
    ax2.set_yticklabels([
        "PathMNIST label",
        "PathMNIST quantity",
        "OrganAMNIST",
        "CIFAR-10",
        "DermaMNIST"
    ])

    ax2.set_title("Metric overview", pad=8)

    # Add value labels
    for i in range(metrics.shape[0]):
        for j in range(metrics.shape[1]):
            val = metrics[i, j]
            text_color = "white" if val >= 88 else COLOR_DARK
            ax2.text(
                j, i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color=text_color
            )

    # Grid lines between cells
    ax2.set_xticks(np.arange(-0.5, len(metric_names), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, len(datasets_short), 1), minor=True)
    ax2.grid(which="minor", color="white", linewidth=1.0)
    ax2.tick_params(which="minor", bottom=False, left=False)
    ax2.tick_params(axis="both", length=0)

    for spine in ax2.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(
        im,
        ax=ax2,
        fraction=0.046,
        pad=0.03
    )
    cbar.set_label("Score (%)", rotation=270, labelpad=10)
    cbar.outline.set_linewidth(0.5)
    cbar.ax.tick_params(width=0.5, length=2, labelsize=7)

    ax2.text(
        -0.18, 1.08, "B",
        transform=ax2.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left"
    )

    fig.suptitle(
        "HCR-OFL main-protocol results under strict one-shot reconstruction",
        y=1.04,
        fontsize=10,
        fontweight="bold"
    )

    save_figure(fig, "Figure_2_Main_results_overview")


# =========================
# Figure 3
# Reviewer-guard evidence
# =========================

def make_figure_3():
    datasets = ["PathMNIST", "OrganAMNIST", "CIFAR-10", "DermaMNIST"]

    sanity_metrics = ["Linear probe", "NCM", "O4 raw", "O4 L2", "HCR-O4-L2"]

    sanity_values = np.array([
        [90.33, 90.46, 89.39, 90.43, 90.36],
        [93.99, 93.96, 93.60, 93.96, 94.00],
        [93.28, 93.17, 92.81, 93.18, 93.11],
        [77.66, 78.65, 77.41, 78.60, 78.40],
    ])

    between_within = np.array([7.24, 12.69, 10.10, 2.37])

    participation_rates = np.array([100, 75, 50, 25])

    path_mean = np.array([87.02, 87.05, 87.04, 85.80])
    path_std = np.array([0.00, 0.03, 0.04, 3.35])

    derma_mean = np.array([63.54, 63.46, 63.43, 61.99])
    derma_std = np.array([0.00, 0.08, 0.13, 2.74])

    fig = plt.figure(figsize=(7.4, 3.45))

    outer = fig.add_gridspec(
        1, 2,
        width_ratios=[1.45, 1.00],
        wspace=0.38
    )

    left = outer[0, 0].subgridspec(
        1, 2,
        width_ratios=[1.35, 0.75],
        wspace=0.18
    )

    # =========================
    # Panel A1: encoder sanity horizontal dot plot
    # =========================
    ax1 = fig.add_subplot(left[0, 0])

    y = np.arange(len(datasets))
    offsets = np.linspace(-0.24, 0.24, len(sanity_metrics))

    metric_colors = [
        "#4C78A8",  # muted blue
        "#72B7B2",  # teal
        "#F2CF5B",  # muted yellow
        "#54A24B",  # green
        "#E45756",  # muted red
    ]

    handles = []
    for j, metric in enumerate(sanity_metrics):
        sc = ax1.scatter(
            sanity_values[:, j],
            y + offsets[j],
            s=34,
            color=metric_colors[j],
            edgecolor="white",
            linewidth=0.45,
            zorder=3,
            label=metric
        )
        handles.append(sc)

    ax1.set_xlim(74, 96.5)
    ax1.set_ylim(-0.6, len(datasets) - 0.4)
    ax1.set_yticks(y)
    ax1.set_yticklabels(datasets)
    ax1.tick_params(axis="y", labelleft=True, pad=4)
    ax1.invert_yaxis()

    ax1.set_xlabel("Accuracy / score (%)")
    ax1.set_title("Encoder sanity", pad=8)

    clean_axis(ax1)
    ax1.grid(axis="x", color=COLOR_LIGHT_GRAY, linewidth=0.5, alpha=0.85)
    ax1.set_axisbelow(True)

    # Mark Derma as lower-separability stress case
    ax1.text(
        79.4,
        3.42,
        "lower feature\nseparability",
        ha="left",
        va="center",
        fontsize=7,
        color=COLOR_DARK
    )

    ax1.text(
        -0.26,
        1.08,
        "A",
        transform=ax1.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left"
    )

    # =========================
    # Panel A2: feature geometry aligned barh
    # =========================
    ax1b = fig.add_subplot(left[0, 1], sharey=ax1)

    bw_colors = [COLOR_MAIN, COLOR_MAIN, COLOR_MAIN, COLOR_STRESS]

    ax1b.barh(
        y,
        between_within,
        height=0.56,
        color=bw_colors,
        edgecolor="white",
        linewidth=0.5
    )

    ax1b.set_xlim(0, 14)
    ax1b.set_ylim(-0.6, len(datasets) - 0.4)
    ax1b.invert_yaxis()

    ax1b.set_yticks(y)
    ax1b.tick_params(axis="y", labelleft=False, length=0)

    ax1b.set_xlabel("Between/within\nratio")
    ax1b.set_title("Feature geometry", pad=8)

    clean_axis(ax1b)
    ax1b.grid(axis="x", color=COLOR_LIGHT_GRAY, linewidth=0.5, alpha=0.85)
    ax1b.set_axisbelow(True)

    for i, v in enumerate(between_within):
        ax1b.text(
            v + 0.35,
            i,
            f"{v:.2f}",
            ha="left",
            va="center",
            fontsize=7,
            color=COLOR_DARK
        )

    ax1b.text(
        3.2,
        3.34,
        "weaker\ngeometry",
        ha="left",
        va="center",
        fontsize=6.8,
        color=COLOR_DARK
    )

    # =========================
    # Panel B: partial participation stress test
    # =========================
    ax2 = fig.add_subplot(outer[0, 1])

    ax2.errorbar(
        participation_rates,
        path_mean,
        yerr=path_std,
        marker="o",
        markersize=4.6,
        linewidth=1.5,
        capsize=2.8,
        capthick=0.8,
        color=COLOR_MAIN,
        label="PathMNIST",
        zorder=3
    )

    ax2.errorbar(
        participation_rates,
        derma_mean,
        yerr=derma_std,
        marker="o",
        markersize=4.6,
        linewidth=1.5,
        capsize=2.8,
        capthick=0.8,
        color=COLOR_STRESS,
        label="DermaMNIST",
        zorder=3
    )

    ax2.set_xlim(103, 22)
    ax2.set_ylim(55, 91)

    ax2.set_xticks([100, 75, 50, 25])
    ax2.set_xticklabels(["100%", "75%", "50%", "25%"])

    ax2.set_xlabel("Client participation rate")
    ax2.set_ylabel("Balanced accuracy (%)")
    ax2.set_title("Partial-participation stress test", pad=8)

    clean_axis(ax2)
    ax2.grid(axis="y", color=COLOR_LIGHT_GRAY, linewidth=0.5, alpha=0.85)
    ax2.set_axisbelow(True)

    ax2.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
        borderaxespad=0
    )

    # B annotations: cleaner placement
    ax2.text(
        60,
        89,
        "variance increases\nat 25%",
        ha="left",
        va="center",
        fontsize=7,
        color=COLOR_DARK
    )

    ax2.text(
        99,
        68.2,
        "full participation:\nexact additive statistics",
        ha="left",
        va="center",
        fontsize=7,
        color=COLOR_DARK
    )

    ax2.text(
        -0.22,
        1.08,
        "B",
        transform=ax2.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left"
    )

    # Shared legend at the bottom
    fig.legend(
        handles=handles,
        labels=sanity_metrics,
        loc="lower center",
        bbox_to_anchor=(0.35, 0.01),
        ncol=5,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.35,
        fontsize=7
    )

    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        top=0.92,
        bottom=0.20
    )

    save_figure(fig, "Figure_3_Reviewer_guard_evidence")

# =========================
# Main
# =========================

if __name__ == "__main__":
    make_figure_2()
    make_figure_3()
    print(f"Figures saved to: {os.path.abspath(OUT_DIR)}")