"""Visualize Transformer experiment results."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd

ROOT = Path("results/analytical_transformer_v1")
OUT = Path("plots")
OUT.mkdir(parents=True, exist_ok=True)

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

BLUE = "#477DA9"
NAVY = "#082746"

CMAP = LinearSegmentedColormap.from_list(
    "academic_blues",
    ["#F7F9FC", "#E1EAF3", "#C3D5E8",
     "#9DBBD7", "#709BC2", "#477DA9",
     "#285D8B", "#153F68", "#082746"]
)

DIVERGING = LinearSegmentedColormap.from_list(
    "signed_coefficients",
    [NAVY, "#F7F9FC", "#B16B32"]
)


def read(name):
    paths = list(ROOT.rglob(name))
    if len(paths) != 1:
        raise RuntimeError(f"{name}: {len(paths)} matches")
    return pd.read_csv(paths[0])


attention = read("attention_coefficients.csv")
widths = read("learned_widths.csv")
performance = read("ensemble_results.csv")
paired = read("paired_bootstrap.csv")

methods = ["AC5_A", "AC5_B", "AC5_C",
           "AC5_D", "AC6", "AC7"]

groups = ["P", "QRS", "T"]
scales = ["fine_ms", "medium_ms", "broad_ms"]

fig = plt.figure(figsize=(10, 7.2), layout="constrained")
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])


def title(ax, letter, label):
    ax.set_title(
        rf"$\bf{{{letter}}}$  {label}",
        loc="left", pad=10
    )


# A: learned morphology bias coefficients.
ax = fig.add_subplot(gs[0, 0])

matrix = (
    attention[attention.method.eq("AC7")]
    .pivot(index="seed", columns="head",
           values="morphology_coefficient")
    .sort_index()
)

values = matrix.to_numpy()
assert np.isfinite(values).all()

limit = max(np.abs(values).max(), 1e-6)

im = ax.imshow(
    values,
    cmap=DIVERGING,
    norm=TwoSlopeNorm(
        vmin=-limit, vcenter=0, vmax=limit
    ),
    aspect="auto"
)

ax.set_xticks(
    range(len(matrix.columns)),
    [f"H{h+1}" for h in matrix.columns]
)
ax.set_yticks(range(len(matrix.index)), matrix.index)
ax.set_ylabel("Random seed")

for i in range(values.shape[0]):
    for j in range(values.shape[1]):
        v = values[i, j]
        ax.text(
            j, i, f"{v:+.3f}",
            ha="center", va="center",
            fontsize=8,
            color="white" if abs(v) > limit * 0.65
            else "#111111"
        )

fig.colorbar(
    im, ax=ax, shrink=0.85,
    label="Morphology bias coefficient"
)

title(ax, "a", "AC7 morphology-aware attention")


# B: learned filter widths, averaged across seeds.
ax = fig.add_subplot(gs[0, 1])

width_methods = ["AC5_B", "AC5_D", "AC6", "AC7"]

w = (
    widths.groupby(["method", "group"])[scales]
    .mean()
    .reindex(pd.MultiIndex.from_product(
        [width_methods, groups],
        names=["method", "group"]
    ))
)

assert np.isfinite(w.to_numpy()).all()

im = ax.imshow(
    w.to_numpy(), cmap=CMAP,
    aspect="auto", vmin=0
)

ax.set_xticks(range(3), ["Fine", "Medium", "Broad"])
ax.set_yticks(
    range(len(w)),
    [f"{m}  {g}" for m, g in w.index],
    fontsize=7.5
)

for i, row in enumerate(w.to_numpy()):
    for j, v in enumerate(row):
        ax.text(
            j, i, f"{v:.1f}",
            ha="center", va="center",
            fontsize=7.5,
            color="white" if v > w.to_numpy().max()*0.65
            else "#111111"
        )

for y in [2.5, 5.5, 8.5]:
    ax.axhline(y, color="white", linewidth=2)

fig.colorbar(
    im, ax=ax, shrink=0.85,
    label="Filter width (ms)"
)

title(ax, "b", "Analytical filter scales")


# C: ensemble diagnostic performance.
ax = fig.add_subplot(gs[1, 0])

p = performance.set_index("method").loc[methods]
y = np.arange(len(methods))

for i, method in enumerate(methods):
    v = p.loc[method, "macro_AUROC"]
    ax.scatter(
        v, i, s=32,
        color=NAVY if method == "AC5_D" else BLUE,
        zorder=3
    )
    ax.annotate(
        f"{v:.4f}", (v, i),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=8, va="center"
    )

ax.set_yticks(y, methods)
ax.invert_yaxis()
ax.set_xlim(0.897, 0.924)
ax.set_xlabel("Macro-AUROC")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)

title(ax, "c", "Architecture comparison")


# D: incremental effect of morphology-aware attention.
ax = fig.add_subplot(gs[1, 1])

metrics = ["macro_AUROC", "macro_AP",
           "HYP_AUROC", "HYP_AP"]

g = paired[
    paired.candidate.eq("AC7")
    & paired.reference.eq("AC6")
].set_index("metric").loc[metrics]

for i, (_, r) in enumerate(g.iterrows()):
    lo = 100*r.adjusted_lower
    hi = 100*r.adjusted_upper
    v = 100*r.difference

    ax.hlines(i, lo, hi, color=BLUE, linewidth=1.2)
    ax.vlines(
        [lo, hi], i-0.06, i+0.06,
        color=BLUE, linewidth=0.8
    )
    ax.scatter(
        v, i, s=30,
        facecolor=NAVY if lo > 0 or hi < 0 else "white",
        edgecolor=NAVY, zorder=3
    )

ax.axvline(
    0, color="#777777",
    linestyle="--", linewidth=0.7
)

ax.set_yticks(
    range(4),
    ["Macro-AUROC", "Macro-AP",
     "HYP AUROC", "HYP AP"]
)
ax.set_ylim(3.6, -0.6)
ax.set_xlabel("AC7 − AC6 (percentage points)")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)

title(ax, "d", "Morphology bias ablation")

for ext in ["pdf", "svg", "png"]:
    fig.savefig(
        OUT / f"analytical_transformer.{ext}",
        bbox_inches="tight",
        pad_inches=0.08
    )

plt.close(fig)

print("Saved analytical_transformer")
print("\nAC7 morphology coefficients:")
print(matrix.round(5))
print("\nMean filter widths:")
print(w.round(3))
