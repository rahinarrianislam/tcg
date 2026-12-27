"""Visualize SHAP feature attributions using heatmaps."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import linkage, leaves_list
import numpy as np

CACHE = Path("results/shap_tcg_v1/verified_shap.npz")
OUT = Path("plots")

TARGET = "HYP"
TOP_K = 14

assert CACHE.exists(), f"Missing SHAP cache: {CACHE}"

data = np.load(CACHE, allow_pickle=True)

print("Available arrays:", data.files)

values = np.asarray(data["shap"], dtype=float)
bias = np.asarray(data["bias"], dtype=float)

classes = [
    str(c) for c in data["classes"]
]

name_key = (
    "names" if "names" in data.files
    else "feature_names"
)

names = np.asarray(
    data[name_key], dtype=str
)

actual = np.asarray(data["actual"])
eligible = np.asarray(data["eligible"])

assert values.ndim == 4
assert values.shape[:2] == (5, 5)
assert values.shape[-1] == len(names)

n = values.shape[2]

if actual.shape == (5, n):
    actual = actual.T

if eligible.shape == (5, n):
    eligible = eligible.T

assert actual.shape == (n, 5)
assert eligible.shape == (n, 5)

c = classes.index(TARGET)

mask = eligible[:, c].astype(bool)

# Average signed contributions across model seeds.
S = values[:, c, :, :].mean(axis=0)[mask]

# Global importance: average absolute contributions
# across seeds and eligible recordings.
importance = np.abs(
    values[:, c, :, :][:, mask, :]
).mean(axis=(0, 1))

y = actual[mask, c].astype(int)

assert np.isfinite(S).all()

# Recover the ensemble mean raw score.
if bias.shape == values.shape[:3]:

    base = bias[:, c, :].mean(axis=0)[mask]

elif bias.shape == values.shape[:2]:

    base = np.full(
        len(S),
        bias[:, c].mean()
    )

elif bias.shape == (*values.shape[:3], 1):

    base = bias[:, c, :, 0].mean(axis=0)[mask]

else:

    raise ValueError(
        f"Unexpected bias shape: {bias.shape}"
    )

raw_score = base + S.sum(axis=1)

# Cluster recordings using their full attribution vectors.
tree = linkage(
    S,
    method="ward",
    optimal_ordering=True
)

order = leaves_list(tree)

S = S[order]
y = y[order]
raw_score = raw_score[order]

# Retain the most influential features and aggregate
# the remaining signed contributions.
rank = np.argsort(importance)[::-1]

top = rank[:TOP_K]
remaining = rank[TOP_K:]

matrix = np.vstack([
    S[:, top].T,
    S[:, remaining].sum(axis=1)
])

labels = list(names[top])

labels.append(
    f"Sum of {len(remaining)} other features"
)

assert np.allclose(
    matrix.sum(axis=0),
    S.sum(axis=1)
)

# Marginal importance corresponds to the displayed rows.
# The aggregated row represents the net signed contribution.
row_importance = np.abs(matrix).mean(axis=1)

limit = np.quantile(
    np.abs(matrix[:-1]), 0.99
)

limit = max(float(limit), 1e-8)

CMAP = LinearSegmentedColormap.from_list(
    "shap_signed",
    [
        "#008FF5",
        "#A9D8FA",
        "#FFFFFF",
        "#F7A8C8",
        "#FF0051"
    ]
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial", "Helvetica", "DejaVu Sans"
    ],
    "font.size": 10,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "figure.facecolor": "white"
})

fig = plt.figure(figsize=(14, 8))

# All axes share the same recording order.
ax_output = fig.add_axes([
    0.265, 0.835, 0.595, 0.105
])

ax_heat = fig.add_axes([
    0.265, 0.155, 0.595, 0.660
])

ax_importance = fig.add_axes([
    0.865, 0.155, 0.065, 0.660
])

ax_label = fig.add_axes([
    0.265, 0.120, 0.595, 0.018
])

ax_color = fig.add_axes([
    0.950, 0.155, 0.010, 0.660
])

x = np.arange(len(S))

# Model output trace.
ax_output.plot(
    x,
    raw_score,
    color="#20252B",
    linewidth=0.65
)

ax_output.axhline(
    np.mean(raw_score),
    color="#A0A0A0",
    linestyle="--",
    linewidth=0.6
)

ax_output.set_xlim(
    -0.5, len(S)-0.5
)

ax_output.set_ylabel(
    r"$f(x)$",
    rotation=0,
    labelpad=20
)

ax_output.set_title(
    "Hypertrophy prediction",
    loc="left",
    fontsize=12,
    pad=8
)

ax_output.set_xticks([])

ax_output.spines[
    ["top", "right", "bottom"]
].set_visible(False)

# Signed attribution matrix.
im = ax_heat.imshow(
    matrix,
    cmap=CMAP,
    vmin=-limit,
    vmax=limit,
    aspect="auto",
    interpolation="nearest",
    rasterized=True
)

ax_heat.set_yticks(
    range(len(labels)),
    labels,
    fontsize=10
)

ax_heat.set_xticks([])

ax_heat.tick_params(
    axis="y",
    length=3,
    pad=6
)

ax_heat.spines[
    ["top", "right", "bottom"]
].set_visible(False)

# Marginal feature importance.
ax_importance.barh(
    np.arange(len(labels)),
    row_importance,
    height=0.72,
    color="#20252B"
)

ax_importance.set_ylim(
    ax_heat.get_ylim()
)

ax_importance.set_xticks([])
ax_importance.set_yticks([])

ax_importance.set_title(
    r"Mean $|\phi|$",
    fontsize=8,
    pad=7
)

for spine in ax_importance.spines.values():
    spine.set_visible(False)

# Ground-truth diagnostic strip.
label_cmap = LinearSegmentedColormap.from_list(
    "diagnosis",
    ["#E4E7EB", "#123653"],
    N=2
)

ax_label.imshow(
    y[None, :],
    cmap=label_cmap,
    vmin=0,
    vmax=1,
    aspect="auto",
    interpolation="nearest",
    rasterized=True
)

ax_label.set_yticks(
    [0],
    ["Actual HYP"],
    fontsize=8
)

ax_label.tick_params(
    axis="y",
    length=0
)

ax_label.set_xlabel(
    f"Hierarchically clustered ECGs "
    f"(n = {len(S):,})",
    labelpad=8
)

ax_label.set_xticks(
    np.arange(0, len(S), 400)
)

for spine in ax_label.spines.values():
    spine.set_visible(False)

# Symmetric signed SHAP scale.
cb = fig.colorbar(
    im,
    cax=ax_color,
    ticks=[-limit, 0, limit],
    extend="both"
)

cb.set_ticklabels([
    f"{-limit:.2f}",
    "0",
    f"{limit:.2f}"
])

cb.set_label(
    "SHAP value (raw log-odds)",
    labelpad=10
)

cb.outline.set_visible(False)

fig.text(
    0.265, 0.035,
    "Five-seed mean signed attributions; "
    "Color limits: 99th percentile of individual displayed features.",
    fontsize=8,
    color="#68727C"
)

for ext in ["pdf", "svg", "png"]:

    fig.savefig(
        OUT / f"tcg_shap_heatmap_hyp.{ext}",
        bbox_inches="tight",
        pad_inches=0.10
    )

plt.close(fig)

print("\n=== SHAP HEATMAP ===")
print("Target:", TARGET)
print("Eligible ECGs:", len(S))
print("HYP-positive ECGs:", int(y.sum()))
print("Attribution features:", S.shape[1])
print("Displayed rows:", len(labels))
print("Color limit:", limit)

print("\nTop features:")

for i in top:
    print(f"{names[i]:45s} {importance[i]:.6f}")

print("\nPASS | Attribution sums preserved")
print("SAVED | plots/tcg_shap_heatmap_hyp")
