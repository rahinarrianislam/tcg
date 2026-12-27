"""Refine visualizations of Transformer attention."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

OUT = Path("plots")
CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]
LEADS = ["II", "V1", "V5"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.linewidth": 0.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "#111111",
})

CMAP = LinearSegmentedColormap.from_list(
    "academic_blues",
    ["#F7F9FC", "#E1EAF3", "#C3D5E8",
     "#9DBBD7", "#709BC2", "#477DA9",
     "#285D8B", "#153F68", "#082746"]
)

RELATIVE = LinearSegmentedColormap.from_list(
    "relative_attention",
    ["#A45D27", "#E7C9AF", "#F7F9FC",
     "#9DBBD7", "#082746"]
)

examples = []

for label in CLASSES:
    with np.load(OUT / f"attention_{label}_seed42.npz") as z:
        examples.append({
            "class": label,
            "id": int(z["ecg_id"]),
            "lead": z["lead_attention"],
            "temporal": z["temporal_attention"],
            "pool": z["pooling_weights"],
        })


def save(fig, name):
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(
            OUT / f"{name}.{ext}",
            bbox_inches="tight",
            pad_inches=0.08
        )
    plt.close(fig)
    print(f"SAVED | {name}")


def panel(ax, letter):
    ax.text(
        -0.25, 1.10, letter,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=12,
        va="bottom"
    )


# Cross-lead attention: landscape presentation layout.
fig, axes = plt.subplots(
    4, 5,
    figsize=(10.5, 7),
    layout="constrained"
)

for col, example in enumerate(examples):
    attention = example["lead"].mean(axis=0)

    for head in range(4):
        ax = axes[head, col]
        matrix = attention[head]

        im = ax.imshow(
            matrix,
            cmap=CMAP,
            vmin=0, vmax=1
        )

        ax.set_xticks(range(3), LEADS)
        ax.set_yticks(range(3), LEADS)

        ax.tick_params(length=0)

        if head == 0:
            ax.set_title(
                f'{example["class"]}\n'
                f'ECG {example["id"]}'
            )

        if head != 3:
            ax.set_xticklabels([])

        if col != 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(f"Head {head+1}")
            panel(ax, "abcd"[head])

        for i in range(3):
            for j in range(3):
                v = matrix[i, j]

                ax.text(
                    j, i, f"{v:.2f}",
                    ha="center", va="center",
                    fontsize=9,
                    color="white" if v > 0.65
                    else "#111111"
                )

fig.supxlabel("Key lead", fontsize=10)
fig.supylabel("Query lead", fontsize=10)

fig.colorbar(
    im, ax=axes.ravel().tolist(),
    shrink=0.8,
    label="Attention probability"
)

save(fig, "transformer_cross_lead_refined")


# Temporal attention relative to uniform weighting.
fig, axes = plt.subplots(
    3, 5,
    figsize=(11, 6.5),
    gridspec_kw={"height_ratios": [1, 1, 0.65]},
    layout="constrained"
)

relative_values = []

for example in examples:
    n = len(example["pool"])

    attention = example["temporal"].mean(axis=1)

    relative_values.append(
        np.log2(np.maximum(attention * n, 1e-8))
    )

# Symmetric color limits shared by all temporal panels.
limit = max(
    1.0,
    np.ceil(max(
        np.abs(a).max()
        for a in relative_values
    ))
)

norm = TwoSlopeNorm(
    vmin=-limit,
    vcenter=0,
    vmax=limit
)

pool_max = max(
    (e["pool"] * len(e["pool"])).max()
    for e in examples
)

for col, example in enumerate(examples):
    n = len(example["pool"])

    ticks = np.unique(
        np.linspace(0, n-1, min(4, n), dtype=int)
    )

    for layer in range(2):
        ax = axes[layer, col]

        im = ax.imshow(
            relative_values[col][layer],
            cmap=RELATIVE,
            norm=norm,
            interpolation="nearest"
        )

        ax.set_xticks(ticks, ticks+1)
        ax.set_yticks(ticks, ticks+1)

        if layer == 0:
            ax.set_title(
                f'{example["class"]}\n'
                f'ECG {example["id"]}'
            )

        if col == 0:
            ax.set_ylabel(
                f"Layer {layer+1}\nQuery beat"
            )
            panel(ax, "ab"[layer])

        if layer == 1:
            ax.set_xlabel("Key beat")

    ax = axes[2, col]

    relative_pool = example["pool"] * n

    ax.bar(
        np.arange(1, n+1),
        relative_pool,
        width=0.75,
        color="#477DA9"
    )

    ax.axhline(
        1,
        color="#777777",
        linestyle="--",
        linewidth=0.7
    )

    ax.set_xlim(0.3, n+0.7)
    ax.set_ylim(0, pool_max*1.08)
    ax.set_xticks(ticks+1)
    ax.set_xlabel("Beat")

    ax.spines[["top", "right"]].set_visible(False)

    if col == 0:
        ax.set_ylabel("Relative pooling weight")
        panel(ax, "c")

ticks = np.arange(
    -int(limit), int(limit)+1,
    max(1, int(np.ceil(limit/3)))
)

bar = fig.colorbar(
    im,
    ax=axes[:2, :].ravel().tolist(),
    shrink=0.8,
    ticks=ticks
)

bar.set_ticklabels([
    f"{2.0**t:.3g}×" for t in ticks
])

bar.set_label("Attention relative to uniform")

save(fig, "transformer_temporal_refined")
