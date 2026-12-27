"""Redesign research figures for consistent presentation."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "plots" / "figures" / "refined"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Match existing TCG confusion matrix typography.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "text.color": "#111111",
    "axes.labelcolor": "#111111",
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
})

NAVY = "#082746"
BLUE = "#477DA9"
LIGHT_BLUE = "#9DBBD7"
GRAY = "#777777"

COMPONENTS = {
    "P": "#477DA9",
    "QRS": "#082746",
    "T": "#B16B32",
}

CLASSES = ["CD", "HYP", "MI", "NORM", "STTC", "MACRO"]


def read(experiment, filename):
    paths = sorted((RESULTS / experiment).rglob(filename))
    if len(paths) != 1:
        raise RuntimeError(f"{experiment}/{filename}: {len(paths)} matches")
    return pd.read_csv(paths[0])


def panel(ax, letter, title):
    ax.set_title(title, loc="left", pad=9)
    ax.text(
        -0.13, 1.045, letter,
        transform=ax.transAxes,
        fontsize=12, fontweight="bold",
        ha="left", va="bottom"
    )


def save(fig, name):
    for ext in ["svg", "pdf", "png"]:
        fig.savefig(
            OUTPUT / f"{name}.{ext}",
            bbox_inches="tight",
            pad_inches=0.08
        )
    plt.close(fig)
    print(f"SAVED | {name}")


# Figure 1: physiological component attribution.
def waveform_shapley():
    d = read("waveform_shapley_v1", "shapley_results.csv")
    d = d[d["family"].eq("shapley")]

    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 4.2),
        sharey=True
    )

    fig.subplots_adjust(
        left=0.13, right=0.98,
        bottom=0.13, top=0.84,
        wspace=0.22
    )

    y = np.arange(len(CLASSES))

    for j, (ax, metric) in enumerate(zip(axes, ["AUROC", "AP"])):
        for i, (component, color) in enumerate(COMPONENTS.items()):
            g = d[
                d["metric"].eq(metric)
                & d["component"].eq(component)
            ].set_index("class").loc[CLASSES]

            pos = y + (i - 1) * 0.23

            for k, (_, r) in enumerate(g.iterrows()):
                lo = 100 * r["adjusted_lower"]
                hi = 100 * r["adjusted_upper"]
                value = 100 * r["contribution"]
                significant = lo > 0 or hi < 0

                ax.hlines(
                    pos[k], lo, hi,
                    color=color, linewidth=1.1
                )

                ax.vlines(
                    [lo, hi],
                    pos[k] - 0.045,
                    pos[k] + 0.045,
                    color=color, linewidth=0.65
                )

                ax.scatter(
                    value, pos[k],
                    s=23,
                    facecolor=color if significant else "white",
                    edgecolor=color,
                    linewidth=0.9,
                    zorder=3
                )

        ax.axvline(0, color=GRAY, linewidth=0.7, linestyle="--")
        ax.axhline(4.5, color="#C3D5E8", linewidth=0.6)
        ax.set_yticks(y, CLASSES)
        ax.set_ylim(5.6, -0.6)
        ax.set_xlabel(f"Contribution to {metric} (pp)")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)

        panel(ax, "ab"[j], metric)

    handles = [
        Line2D(
            [0], [0], color=c,
            marker="o", markersize=4,
            linewidth=1.1, label=k
        )
        for k, c in COMPONENTS.items()
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.99),
        ncol=3,
        handlelength=1.6,
        columnspacing=1.8
    )

    save(fig, "waveform_shapley")


# Figure 2: information preservation and paired inference.
def information_preservation():
    d = read("information_preservation_v1", "overall_results.csv")
    paired = read(
        "information_preservation_v1",
        "paired_comparisons.csv"
    )

    names = {
        "A_measured": "Measured",
        "B_reconstructed": "Reconstructed",
        "C_residual": "Residual",
        "D_reconstructed_residual": "Reconstructed + residual",
        "E_measured_reconstructed": "Measured + reconstructed",
    }

    d = d.set_index("model").loc[list(names)].reset_index()

    fig = plt.figure(figsize=(7.2, 4.6))

    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1, 1.15],
        left=0.28, right=0.97,
        bottom=0.12, top=0.94,
        hspace=0.65, wspace=0.35
    )

    for j, metric in enumerate(["macro_AUROC", "macro_AP"]):
        ax = fig.add_subplot(gs[0, j])
        y = np.arange(len(d))

        values = d[metric].to_numpy()

        for k, value in enumerate(values):
            color = NAVY if k == 1 else BLUE if k != 2 else GRAY

            ax.scatter(
                value, k,
                color=color, s=25, zorder=3
            )

            ax.annotate(
                f"{value:.3f}", (value, k),
                xytext=(5, 0),
                textcoords="offset points",
                fontsize=8, va="center"
            )

        ax.set_yticks(
            y, list(names.values()) if j == 0 else [""] * len(y)
        )

        ax.set_ylim(len(y) - 0.4, -0.6)
        ax.set_xlim(values.min() - 0.025, values.max() + 0.08)
        ax.set_xlabel(metric.replace("_", "-"))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(4))

        panel(ax, "ab"[j], metric.split("_")[1])

    ax = fig.add_subplot(gs[1, :])

    g = paired[paired["metric"].eq("macro_AUROC")].copy()
    g = g.reset_index(drop=True)

    labels = [
        f"{names.get(r.candidate, r.candidate)}\n"
        f"vs. {names.get(r.comparator, r.comparator)}"
        for r in g.itertuples()
    ]

    for i, r in g.iterrows():
        lo = 100 * r["adjusted_lower"]
        hi = 100 * r["adjusted_upper"]
        effect = 100 * r["difference"]

        ax.hlines(i, lo, hi, color=BLUE, linewidth=1.2)
        ax.vlines(
            [lo, hi], i - 0.06, i + 0.06,
            color=BLUE, linewidth=0.7
        )

        ax.scatter(
            effect, i, s=25,
            facecolor=NAVY if lo > 0 or hi < 0 else "white",
            edgecolor=NAVY,
            linewidth=0.9, zorder=3
        )

    ax.axvline(0, color=GRAY, linestyle="--", linewidth=0.7)
    ax.set_yticks(range(len(g)), labels, fontsize=8)
    ax.set_ylim(len(g) - 0.45, -0.55)
    ax.set_xlabel("Paired difference in macro-AUROC (pp)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)

    panel(ax, "c", "Paired comparisons")

    save(fig, "information_preservation")


waveform_shapley()
information_preservation()

print(f"\nRefined figures: {OUTPUT}")
