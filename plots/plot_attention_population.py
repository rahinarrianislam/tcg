"""Visualize population-level Transformer attention patterns."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path("results/attention_population_v1")
OUT = Path("plots")
OUT.mkdir(parents=True, exist_ok=True)

assert (ROOT / "DONE.txt").exists()

summary = pd.read_csv(ROOT / "seed_summary.csv")
matrices = pd.read_csv(ROOT / "class_attention_matrices.csv")

CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]
LEADS = ["II", "V1", "V5"]
SEEDS = [42, 43, 44, 45, 46]

assert sorted(summary.seed.unique()) == SEEDS
assert len(summary) == 25
assert len(matrices) == 225

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.linewidth": 0.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "#111111",
    "legend.frameon": False,
    "legend.fontsize": 8,
})

NAVY = "#082746"
BLUE = "#477DA9"
ORANGE = "#B16B32"
GRAY = "#777777"

CMAP = LinearSegmentedColormap.from_list(
    "academic_blues",
    ["#F7F9FC", "#E1EAF3", "#C3D5E8",
     "#9DBBD7", "#709BC2", "#477DA9",
     "#285D8B", "#153F68", "#082746"]
)

fig = plt.figure(figsize=(11, 7.2), layout="constrained")

outer = fig.add_gridspec(
    2, 1,
    height_ratios=[1, 1.25]
)

top = outer[0].subgridspec(
    1, 6,
    width_ratios=[1, 1, 1, 1, 1, 0.09],
    wspace=0.15
)

bottom = outer[1].subgridspec(
    1, 3,
    wspace=0.22
)


def title(ax, letter, label):
    ax.set_title(
        rf"$\bf{{{letter}}}$  {label}",
        loc="left",
        pad=12
    )


# Panel A: patient-weighted population attention matrices.
population = {}

for label in CLASSES:
    g = matrices[matrices["class"].eq(label)]

    m = (
        g.groupby(["query", "key"])["attention"]
        .mean()
        .unstack()
        .reindex(index=LEADS, columns=LEADS)
        .to_numpy()
    )

    np.testing.assert_allclose(
        m.sum(axis=1), 1, atol=1e-5
    )

    population[label] = m

# Shared scale includes the uniform baseline and zero.
vmax = max(
    0.5,
    np.ceil(
        max(m.max() for m in population.values()) * 10
    ) / 10
)

for i, label in enumerate(CLASSES):
    ax = fig.add_subplot(top[0, i])
    m = population[label]

    n = int(
        summary.loc[
            summary["class"].eq(label),
            "patients"
        ].iloc[0]
    )

    im = ax.imshow(
        m,
        cmap=CMAP,
        vmin=0,
        vmax=vmax
    )

    ax.set_title(
        f"{label}\n$n$ = {n} patients",
        pad=8
    )

    ax.set_xticks(range(3), LEADS)
    ax.set_yticks(range(3), LEADS)
    ax.tick_params(length=0)

    if i == 0:
        ax.set_ylabel("Query lead")
        ax.text(
            -0.22, 1.23, "a",
            transform=ax.transAxes,
            fontweight="bold",
            fontsize=12
        )
    else:
        ax.set_yticklabels([])

    if i == 2:
        ax.set_xlabel("Key lead")

    for r in range(3):
        for c in range(3):
            value = m[r, c]

            ax.text(
                c, r, f"{value:.3f}",
                ha="center", va="center",
                fontsize=9,
                color="white"
                if value > vmax * 0.65
                else "#111111"
            )

cax = fig.add_subplot(top[0, 5])

fig.colorbar(
    im,
    cax=cax,
    label="Mean attention probability"
)


# Panels B–D: individual seeds, mean and sample SD.
def seed_distribution(ax, metric, color, offset=0):

    for i, label in enumerate(CLASSES):
        g = (
            summary[summary["class"].eq(label)]
            .set_index("seed")
            .loc[SEEDS]
        )

        values = g[metric].to_numpy()
        x = i + offset

        jitter = np.linspace(-0.045, 0.045, len(values))

        ax.scatter(
            x + jitter,
            values,
            s=13,
            color=color,
            alpha=0.42,
            linewidth=0,
            zorder=2
        )

        ax.errorbar(
            x,
            values.mean(),
            yerr=values.std(ddof=1),
            fmt="o",
            color=color,
            markersize=4.5,
            linewidth=1.1,
            capsize=3,
            capthick=0.8,
            zorder=3
        )


def format_axis(ax, ylabel):
    ax.set_xticks(range(5), CLASSES)
    ax.set_xlim(-0.45, 4.45)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0)


# Panel B: cross-lead mixing and head diversity.
ax = fig.add_subplot(bottom[0, 0])

seed_distribution(
    ax, "cross_lead_attention", NAVY, -0.12
)

seed_distribution(
    ax, "head_specialization", BLUE, 0.12
)

ax.axhline(
    2/3,
    color=GRAY,
    linewidth=0.7,
    linestyle="--"
)

format_axis(ax, "Attention fraction / total variation")
ax.set_ylim(0, 0.82)

ax.legend(
    handles=[
        Line2D(
            [0], [0], color=NAVY,
            marker="o", label="Cross-lead mixing"
        ),
        Line2D(
            [0], [0], color=BLUE,
            marker="o", label="Head specialization"
        ),
        Line2D(
            [0], [0], color=GRAY,
            linestyle="--",
            label="Uniform mixing"
        ),
    ],
    loc="lower center"
)

title(ax, "b", "Cross-lead organization")


# Panel C: temporal concentration by transformer layer.
ax = fig.add_subplot(bottom[0, 1])

seed_distribution(
    ax,
    "temporal_layer1_concentration",
    NAVY,
    -0.12
)

seed_distribution(
    ax,
    "temporal_layer2_concentration",
    ORANGE,
    0.12
)

format_axis(ax, "Normalized entropy deficit")
ax.set_ylim(0, 0.43)

ax.legend(
    handles=[
        Line2D(
            [0], [0], color=NAVY,
            marker="o", label="Layer 1"
        ),
        Line2D(
            [0], [0], color=ORANGE,
            marker="o", label="Layer 2"
        ),
    ],
    loc="upper left"
)

title(ax, "c", "Temporal organization")


# Panel D: final beat-pooling concentration.
ax = fig.add_subplot(bottom[0, 2])

seed_distribution(
    ax,
    "pooling_concentration",
    NAVY
)

format_axis(ax, "Normalized entropy deficit")
ax.set_ylim(0, 0.30)

title(ax, "d", "Beat-pooling concentration")

fig.text(
    0.5, -0.035,
    "Small points: individual seeds; "
    "large points and error bars: mean ± SD across five seeds.",
    ha="center",
    fontsize=8,
    color="#555555"
)

for ext in ["pdf", "svg", "png"]:
    fig.savefig(
        OUT / f"transformer_population_attention.{ext}",
        bbox_inches="tight",
        pad_inches=0.12
    )

plt.close(fig)

print("SAVED | transformer_population_attention")

print("\n=== POPULATION ATTENTION MATRICES ===")

for label, matrix in population.items():
    print(f"\n{label}")
    print(
        pd.DataFrame(
            matrix,
            index=LEADS,
            columns=LEADS
        ).round(4)
    )

print("\n=== INFERENCE VERIFICATION ===")

for seed in SEEDS:
    with np.load(ROOT / f"seed{seed}.npz") as z:
        error = z["prediction_error"]

        print(
            f"Seed {seed} | "
            f"ECGs={len(error)} | "
            f"max error={error.max():.8f}"
        )

        assert error.max() <= 5e-4

print("\nPASS | All five seeds verified")
