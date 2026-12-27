"""Visualize Shapley attribution results."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "plots" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

d = pd.read_csv(
    ROOT / "results/waveform_shapley_v1/shapley_results.csv"
)

# Select component-level Shapley effects rather than interaction effects.
d = d[d["family"] == "shapley"]

classes = ["CD", "HYP", "MI", "NORM", "STTC", "MACRO"]

colors = {
    "P": "#0072B2",
    "QRS": "#D55E00",
    "T": "#009E73",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

fig, axes = plt.subplots(
    1, 2, figsize=(14, 6), sharey=True
)

y = np.arange(len(classes))

# Compare waveform contributions across discrimination and precision-recall metrics.
for ax, metric in zip(axes, ["AUROC", "AP"]):
    for i, component in enumerate(["P", "QRS", "T"]):
        g = d[
            (d["metric"] == metric)
            & (d["component"] == component)
        ].set_index("class").loc[classes]

        # Separate component estimates vertically within each diagnostic class.
        pos = y + (i - 1) * 0.22

        # Display confidence intervals adjusted for multiple comparisons.
        ax.hlines(
            pos,
            g["adjusted_lower"],
            g["adjusted_upper"],
            color=colors[component],
            linewidth=2,
        )

        # Plot the estimated marginal diagnostic contribution of each waveform component.
        ax.scatter(
            g["contribution"],
            pos,
            color=colors[component],
            s=55,
            label=component,
            zorder=3,
        )

    # Mark the reference corresponding to zero diagnostic contribution.
    ax.axvline(0, color="gray", linestyle="--")
    ax.axhline(4.5, color="gray", alpha=0.3)
    ax.set_yticks(y, classes)
    ax.set_xlabel(f"Shapley contribution to {metric}")
    ax.set_title(metric, fontweight="bold")
    ax.grid(axis="x", alpha=0.15)

axes[0].invert_yaxis()

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.91),
    ncol=3,
    frameon=False,
)

fig.suptitle(
    "Diagnostic contributions of ECG waveform components",
    fontsize=17,
    fontweight="bold",
)

fig.text(
    0.5, 0.015,
    "Points: Shapley estimates | Lines: multiplicity-adjusted confidence intervals",
    ha="center",
    fontsize=10,
)

fig.tight_layout(rect=[0, 0.05, 1, 0.83])

for ext in ["png", "svg", "pdf"]:
    fig.savefig(
        OUTPUT / f"waveform_shapley.{ext}",
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )

plt.close(fig)
print("SAVED | waveform_shapley")
