"""Visualize complementary HYP classification performance."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path("results")
OUT = Path("plots")

COMP = ROOT / "hyp_complementarity/20261224_002620_569246"
MORPH = ROOT / "hyp_morphology_v1/ca50373382089ead686b"
VOLT = ROOT / "hyp_tensor_voltage_v1/7805ae7faf05071e1b15"
RECON = ROOT / "hyp_reconstruction/20261223_222810_941594"

metrics = pd.read_csv(COMP / "hyp_metrics.csv")
overlap = pd.read_csv(COMP / "error_overlap.csv")
subgroups = pd.read_csv(COMP / "hyp_subgroups.csv")

morph = pd.read_csv(MORPH / "overall_results.csv")
voltage = pd.read_csv(VOLT / "overall_results.csv")

morph_ci = pd.read_csv(MORPH / "paired_comparisons.csv")
voltage_ci = pd.read_csv(VOLT / "paired_comparisons.csv")

quality = pd.read_csv(RECON / "quality_by_outcome.csv")
quality_ci = pd.read_csv(RECON / "patient_cluster_bootstrap.csv")

NAVY = "#123653"
BLUE = "#5287B1"
ORANGE = "#BD7542"
TEAL = "#328B80"
GRAY = "#68727C"
INK = "#20252B"
RULE = "#D7DDE3"

CMAP = LinearSegmentedColormap.from_list(
    "hyp_blue",
    ["#F5F8FB", "#DCE8F2", "#9ABBD6",
     "#5486B0", "#285779", "#123653"]
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial", "Helvetica", "DejaVu Sans"
    ],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 11.5,
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "figure.facecolor": "white"
})

METHODS = [
    "TCG_QRS_T",
    "TCG_ALL_GROUPED",
    "TCG_ALL_HYBRID",
    "GE_12SL_3lead",
    "Glasgow_3lead",
    "ECGDeli_3lead"
]

NAMES = {
    "TCG_QRS_T": "TCG QRS–T",
    "TCG_ALL_GROUPED": "TCG grouped",
    "TCG_ALL_HYBRID": "TCG hybrid",
    "GE_12SL_3lead": "GE 12SL",
    "Glasgow_3lead": "Glasgow",
    "ECGDeli_3lead": "ECGDeli"
}

COLORS = {
    "TCG_QRS_T": BLUE,
    "TCG_ALL_GROUPED": BLUE,
    "TCG_ALL_HYBRID": NAVY,
    "GE_12SL_3lead": ORANGE,
    "Glasgow_3lead": TEAL,
    "ECGDeli_3lead": GRAY
}

metrics = metrics.set_index("model").loc[METHODS]

assert np.all(
    metrics.TP + metrics.FN == 268
)

assert np.all(
    metrics.TN + metrics.FP == 1877
)

fig = plt.figure(figsize=(14.5, 9.0))

POSITIONS = {
    "a": [0.145, 0.735, 0.325, 0.205],
    "b": [0.635, 0.735, 0.335, 0.205],
    "c": [0.145, 0.405, 0.325, 0.205],
    "d": [0.635, 0.405, 0.335, 0.205],
    "e": [0.145, 0.080, 0.325, 0.200],
    "f": [0.635, 0.080, 0.335, 0.200]
}

def panel(ax, letter, title):
    ax.set_title(
        rf"$\bf{{{letter}}}$  {title}",
        loc="left",
        pad=8
    )

def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)

def grid(ax):
    ax.grid(
        axis="x",
        color=RULE,
        linewidth=0.5
    )
    ax.set_axisbelow(True)

# A: baseline diagnostic discrimination.
ax = fig.add_axes(POSITIONS["a"])

for i, method in enumerate(METHODS):

    row = metrics.loc[method]
    color = COLORS[method]

    ax.scatter(
        row.AUROC, i,
        color=color,
        s=35,
        zorder=3
    )

    ax.scatter(
        row.AP, i,
        facecolor="white",
        edgecolor=color,
        marker="s",
        linewidth=1.2,
        s=30,
        zorder=3
    )

    for value in [row.AUROC, row.AP]:

        ax.annotate(
            f"{value:.3f}",
            (value, i),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5
        )

ax.set_yticks(
    range(len(METHODS)),
    [NAMES[m] for m in METHODS]
)

ax.set_ylim(5.6, -0.6)
ax.set_xlim(0.58, 0.99)
ax.set_xlabel("HYP diagnostic performance")

ax.legend(
    handles=[
        Line2D(
            [0], [0], marker="o",
            color=INK, linestyle="none",
            label="AUROC"
        ),
        Line2D(
            [0], [0], marker="s",
            color=INK, linestyle="none",
            markerfacecolor="white",
            label="AP"
        )
    ],
    loc="lower center",
    bbox_to_anchor=(0.5, -0.40),
    ncol=2
)

panel(ax, "a", "Three-lead HYP discrimination")
clean(ax)
grid(ax)

# B: overlap among correctly detected HYP recordings.
ax = fig.add_axes(POSITIONS["b"])

competitors = [
    "GE_12SL_3lead",
    "Glasgow_3lead",
    "ECGDeli_3lead"
]

ov = overlap.set_index("competitor").loc[competitors]

columns = [
    "both_correct",
    "TCG_only_correct",
    "competitor_only_correct",
    "both_missed"
]

counts = ov[columns].to_numpy(dtype=float)

assert np.all(counts.sum(axis=1) == 268)

percent = 100 * counts / counts.sum(
    axis=1, keepdims=True
)

colors = [NAVY, BLUE, ORANGE, "#E2E8EE"]

labels = [
    "Both detected",
    "TCG only",
    "Comparator only",
    "Both missed"
]

left = np.zeros(len(competitors))

for j, color in enumerate(colors):

    ax.barh(
        range(len(competitors)),
        percent[:, j],
        left=left,
        height=0.55,
        color=color,
        label=labels[j]
    )

    for i in range(len(competitors)):

        if percent[i, j] >= 4:

            ax.text(
                left[i] + percent[i, j]/2,
                i,
                f"{int(counts[i, j])}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if j < 3 else INK
            )

    left += percent[:, j]

ax.set_yticks(
    range(len(competitors)),
    [NAMES[m] for m in competitors]
)

ax.set_ylim(2.6, -0.6)
ax.set_xlim(0, 100)
ax.set_xlabel("HYP-positive recordings (%)")

ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, -0.40),
    ncol=2,
    fontsize=7.5
)

panel(ax, "b", "Complementary detection errors")
clean(ax)

# C: subgroup-specific detection.
ax = fig.add_axes(POSITIONS["c"])

groups = list(
    subgroups["group"].drop_duplicates()
)

selected = [
    "TCG_ALL_HYBRID",
    "GE_12SL_3lead",
    "Glasgow_3lead",
    "ECGDeli_3lead"
]

sub = subgroups[
    subgroups.model.isin(selected)
]

matrix = (
    sub.pivot(
        index="model",
        columns="group",
        values="recall"
    )
    .reindex(index=selected, columns=groups)
    .to_numpy(dtype=float)
) * 100

assert np.isfinite(matrix).all()

group_labels = [
    g.replace("HYP_only", "HYP only")
     .replace("_", " ")
    for g in groups
]

im = ax.imshow(
    matrix,
    cmap=CMAP,
    vmin=0,
    vmax=100,
    aspect="auto",
    interpolation="nearest"
)

ax.set_xticks(
    range(len(groups)),
    group_labels,
    rotation=25,
    ha="right",
    fontsize=8
)

ax.set_yticks(
    range(len(selected)),
    [NAMES[m] for m in selected]
)

ax.tick_params(length=0)

for spine in ax.spines.values():
    spine.set_visible(False)

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):

        value = matrix[i, j]

        rgb = CMAP(value/100)

        luminance = (
            0.2126*rgb[0]
            + 0.7152*rgb[1]
            + 0.0722*rgb[2]
        )

        ax.text(
            j, i,
            f"{value:.1f}",
            ha="center",
            va="center",
            fontsize=8.5,
            color=(
                "white"
                if luminance < 0.52
                else INK
            )
        )

ax.set_xticks(
    np.arange(-0.5, len(groups), 1),
    minor=True
)

ax.set_yticks(
    np.arange(-0.5, len(selected), 1),
    minor=True
)

ax.grid(
    which="minor",
    color="white",
    linewidth=1.2
)

ax.tick_params(which="minor", length=0)

cax = fig.add_axes([
    0.485, 0.405, 0.008, 0.205
])

cb = fig.colorbar(
    im,
    cax=cax,
    ticks=[0, 25, 50, 75, 100]
)

cb.set_label("Recall (%)", fontsize=8)
cb.ax.tick_params(labelsize=7)
cb.outline.set_visible(False)

panel(ax, "c", "Diagnostic subgroup sensitivity")

# D: augmentation experiments.
ax = fig.add_axes(POSITIONS["d"])

v = voltage.set_index("model")
m = morph.set_index("variant")

augmentation = [
    ("Hybrid baseline", v.loc["A_hybrid"]),
    ("Morphology", v.loc["H3_aug"]),
    ("Voltage", v.loc["H4_aug"]),
    ("Combined", v.loc["H34_combined"]),
    ("All morphology", m.loc["I_hybrid_all"]),
    ("GE 12SL", v.loc["GE3"]),
    ("Glasgow", v.loc["Glasgow3"])
]

for i, (label, row) in enumerate(augmentation):

    color = (
        NAVY if i == 0
        else TEAL if i < 5
        else GRAY
    )

    ax.scatter(
        row.AP, i,
        color=color,
        s=36,
        zorder=3
    )

    ax.annotate(
        f"{row.AP:.3f}",
        (row.AP, i),
        xytext=(7, 0),
        textcoords="offset points",
        va="center",
        fontsize=8
    )

ax.axvline(
    v.loc["A_hybrid", "AP"],
    color=GRAY,
    linestyle="--",
    linewidth=0.8
)

ax.axhline(
    4.5,
    color=RULE,
    linewidth=0.8
)

ax.set_yticks(
    range(len(augmentation)),
    [label for label, _ in augmentation]
)

ax.set_ylim(6.6, -0.6)
ax.set_xlim(0.615, 0.705)
ax.set_xlabel("HYP average precision")

panel(ax, "d", "Morphological and voltage augmentation")
clean(ax)
grid(ax)

# E: patient-level reconstruction-quality comparison.
ax = fig.add_axes(POSITIONS["e"])

q = quality_ci[
    quality_ci.metric.eq("median_rmse_uV")
].set_index("lead").loc[["II", "V1", "V5"]]

for i, (lead, row) in enumerate(q.iterrows()):

    delta = row.FN_minus_TP
    low = row.adjusted_lower
    high = row.adjusted_upper

    assert low <= delta <= high

    significant = low > 0 or high < 0
    color = ORANGE if significant else GRAY

    ax.hlines(
        i, low, high,
        color=color,
        linewidth=1.6
    )

    ax.scatter(
        delta, i,
        facecolor=color if significant else "white",
        edgecolor=color,
        linewidth=1.2,
        s=38,
        zorder=3
    )

    ax.annotate(
        f"{delta:+.2f}",
        (delta, i),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        fontsize=8
    )

ax.axvline(
    0,
    color=GRAY,
    linestyle="--",
    linewidth=0.8
)

ax.set_yticks(range(3), ["II", "V1", "V5"])
ax.set_ylim(2.6, -0.6)

low = min(q.adjusted_lower.min(), 0)
high = max(q.adjusted_upper.max(), 0)
margin = max((high-low)*0.12, 0.5)

ax.set_xlim(low-margin, high+margin)

ax.set_xlabel(
    "FN − TP median reconstruction RMSE (µV)"
)

panel(ax, "e", "Reconstruction error by detection outcome")
clean(ax)
grid(ax)

# F: adjusted AP differences.
ax = fig.add_axes(POSITIONS["f"])

comparisons = [
    (
        "All morphology",
        morph_ci,
        "I_hybrid_all",
        "A_hybrid"
    ),
    (
        "Morphology",
        voltage_ci,
        "H3_aug",
        "A_hybrid"
    ),
    (
        "Voltage",
        voltage_ci,
        "H4_aug",
        "A_hybrid"
    ),
    (
        "Combined",
        voltage_ci,
        "H34_combined",
        "A_hybrid"
    ),
    (
        "Combined vs all morphology",
        voltage_ci,
        "H34_combined",
        "H2_all"
    )
]

forest_rows = []

for label, df, candidate, reference in comparisons:

    row = df[
        df.candidate.eq(candidate)
        & df.reference.eq(reference)
        & df.metric.eq("AP")
    ]

    assert len(row) == 1, (
        f"Missing or duplicate comparison: "
        f"{candidate} vs {reference}"
    )

    row = row.iloc[0]

    forest_rows.append({
        "label": label,
        "delta": 100*row.difference,
        "low": 100*row.adjusted_lower,
        "high": 100*row.adjusted_upper
    })

forest = pd.DataFrame(forest_rows)

for i, row in forest.iterrows():

    significant = row.low > 0 or row.high < 0
    color = TEAL if significant else GRAY

    ax.hlines(
        i, row.low, row.high,
        color=color,
        linewidth=1.5
    )

    ax.scatter(
        row.delta, i,
        facecolor=color if significant else "white",
        edgecolor=color,
        linewidth=1.2,
        s=36,
        zorder=3
    )

    ax.annotate(
        f"{row.delta:+.2f}",
        (row.delta, i),
        xytext=(0, 7),
        textcoords="offset points",
        ha="center",
        fontsize=7.5
    )

ax.axvline(
    0,
    color=GRAY,
    linestyle="--",
    linewidth=0.8
)

ax.axhline(
    3.5,
    color=RULE,
    linewidth=0.8
)

ax.set_yticks(
    range(len(forest)),
    forest.label
)

ax.set_ylim(len(forest)-0.4, -0.7)

low = min(forest.low.min(), 0)
high = max(forest.high.max(), 0)
margin = (high-low)*0.12

ax.set_xlim(low-margin, high+margin)

ax.set_xlabel(
    "AP difference (percentage points)"
)

panel(ax, "f", "Adjusted paired AP comparisons")
clean(ax)
grid(ax)

# Save the definitive figure.
for ext in ["pdf", "svg", "png"]:

    fig.savefig(
        OUT / f"hyp_complementarity.{ext}",
        bbox_inches="tight",
        pad_inches=0.10
    )

plt.close(fig)

print("\n=== HYP BASELINE PERFORMANCE ===")
print(metrics[
    ["AUROC", "AP", "recall", "F1"]
].round(6).to_string())

print("\n=== AUGMENTATION ===")

for label, row in augmentation:
    print(
        f"{label:22s} "
        f"AUROC={row.AUROC:.6f} "
        f"AP={row.AP:.6f} "
        f"Recall={row.recall:.6f}"
    )

print("\n=== ADJUSTED AP COMPARISONS ===")
print(forest.round(4).to_string(index=False))

print("\n=== RECONSTRUCTION QUALITY ===")
print(q[
    [
        "TP_median",
        "FN_median",
        "FN_minus_TP",
        "adjusted_lower",
        "adjusted_upper"
    ]
].round(4).to_string())

print("\nPASS | Original experimental results preserved")
print("SAVED | plots/hyp_complementarity")
