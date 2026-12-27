"""Visualize commercial ECG benchmark results."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve
)

ROOT = Path(
    "results/matched_multilabel_v1/"
    "5447dcf584a2d1c821ac"
)

OUT = Path("plots")
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]

THREE = [
    "TCG_QRS_T",
    "GE_12SL_3lead",
    "Glasgow_3lead",
    "ECGDeli_3lead"
]

FULL = [
    "GE_12SL_all",
    "Glasgow_all",
    "ECGDeli_all"
]

METHODS = THREE + FULL

NAMES = {
    "TCG_QRS_T": "TCG QRS–T",
    "GE_12SL_3lead": "GE 12SL",
    "Glasgow_3lead": "Glasgow",
    "ECGDeli_3lead": "ECGDeli",
    "GE_12SL_all": "GE 12SL · full",
    "Glasgow_all": "Glasgow · full",
    "ECGDeli_all": "ECGDeli · full"
}

NAVY = "#123653"
BLUE = "#5287B1"
ORANGE = "#BD7542"
TEAL = "#328B80"
INK = "#20252B"
GRAY = "#68727C"
RULE = "#D7DDE3"

COLORS = {
    "TCG_QRS_T": NAVY,
    "GE_12SL_3lead": ORANGE,
    "Glasgow_3lead": TEAL,
    "ECGDeli_3lead": BLUE,
    "GE_12SL_all": ORANGE,
    "Glasgow_all": TEAL,
    "ECGDeli_all": BLUE
}

CMAP = LinearSegmentedColormap.from_list(
    "benchmark_blue",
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
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "figure.facecolor": "white"
})

# Load and verify the original ensemble predictions.
data = {}

for method in METHODS:

    files = list(ROOT.rglob(f"{method}_ensemble.npz"))

    assert len(files) == 1, (
        f"{method}: expected one ensemble file, "
        f"found {len(files)}"
    )

    with np.load(files[0], allow_pickle=False) as z:

        data[method] = {
            key: z[key].copy()
            for key in [
                "ecg_id",
                "patient_id",
                "actual",
                "eligible",
                "classes",
                "probabilities"
            ]
        }

reference = data["TCG_QRS_T"]

actual = reference["actual"]
ids = reference["ecg_id"]

assert actual.shape == (len(ids), 5)
assert len(np.unique(ids)) == len(ids)

common = np.ones(actual.shape, dtype=bool)

for method, d in data.items():

    np.testing.assert_array_equal(
        d["ecg_id"], ids
    )

    np.testing.assert_array_equal(
        d["patient_id"], reference["patient_id"]
    )

    np.testing.assert_array_equal(
        d["actual"], actual
    )

    np.testing.assert_array_equal(
        d["classes"], CLASSES
    )

    probabilities = d["probabilities"]

    assert probabilities.shape == actual.shape

    eligible = d["eligible"].astype(bool)

    if eligible.ndim == 1:
        eligible = eligible[:, None]

    eligible = np.broadcast_to(
        eligible, actual.shape
    )

    common &= eligible
    common &= np.isfinite(probabilities)

# Calculate every displayed metric on the same eligible
# observations for each diagnostic class.
rows = []
curves = {}

for method in METHODS:

    probabilities = data[method]["probabilities"]

    for j, label in enumerate(CLASSES):

        mask = common[:, j]

        y = actual[mask, j]
        p = probabilities[mask, j]

        assert set(np.unique(y)) == {0, 1}
        assert np.all((p >= 0) & (p <= 1))

        auc = roc_auc_score(y, p)
        ap = average_precision_score(y, p)

        rows.append({
            "method": method,
            "class": label,
            "n": int(mask.sum()),
            "positive": int(y.sum()),
            "AUROC": auc,
            "AP": ap
        })

        fpr, tpr, _ = roc_curve(y, p)

        curves[(method, label)] = (fpr, tpr)

results = pd.DataFrame(rows)

macro = (
    results.groupby("method")[["AUROC", "AP"]]
    .mean()
    .reindex(METHODS)
)

# Read the original adjusted paired comparisons.
paired = pd.read_csv(
    ROOT / "paired_comparisons.csv"
)

aliases = {
    "competitor": "comparator",
    "reference": "comparator",
    "delta": "difference",
    "adj_low": "adjusted_lower",
    "adj_high": "adjusted_upper"
}

for source, target in aliases.items():
    if source in paired and target not in paired:
        paired = paired.rename(
            columns={source: target}
        )

required = {
    "candidate",
    "comparator",
    "metric",
    "difference",
    "adjusted_lower",
    "adjusted_upper"
}

assert required.issubset(paired.columns), (
    f"Unexpected paired comparison schema: "
    f"{paired.columns.tolist()}"
)

# Orient the original comparisons as TCG minus comparator.
forest_rows = []

for _, row in paired.iterrows():

    candidate = str(row["candidate"]).strip()
    comparator = str(row["comparator"]).strip()
    metric = str(row["metric"]).strip().lower()

    if metric not in ("macro_auroc", "macro_ap"):
        continue

    if candidate == "TCG_QRS_T" and comparator in THREE[1:]:

        method = comparator
        delta = row["difference"]
        low = row["adjusted_lower"]
        high = row["adjusted_upper"]

    elif comparator == "TCG_QRS_T" and candidate in THREE[1:]:

        method = candidate
        delta = -row["difference"]
        low = -row["adjusted_upper"]
        high = -row["adjusted_lower"]

    else:
        continue

    forest_rows.append({
        "method": method,
        "metric": metric,
        "delta": 100*float(delta),
        "low": 100*float(low),
        "high": 100*float(high)
    })

forest = pd.DataFrame(forest_rows)

assert not forest.empty, (
    "No matching TCG commercial comparisons found"
)

assert not forest.duplicated(
    ["method", "metric"]
).any(), "Duplicate paired comparisons"

# Figure layout.
fig = plt.figure(figsize=(14, 8.2))

POSITIONS = {
    "a": [0.105, 0.735, 0.375, 0.190],
    "b": [0.595, 0.735, 0.375, 0.190],
    "c": [0.105, 0.410, 0.375, 0.230],
    "d": [0.595, 0.410, 0.375, 0.230],
    "e": [0.105, 0.075, 0.375, 0.220],
    "f": [0.595, 0.075, 0.375, 0.220]
}

def panel(ax, letter, label):
    ax.set_title(
        rf"$\bf{{{letter}}}$  {label}",
        loc="left",
        pad=7
    )

def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)

def benchmark(ax, methods, letter, label):

    for i, method in enumerate(methods):

        auc = macro.loc[method, "AUROC"]
        ap = macro.loc[method, "AP"]

        color = COLORS[method]


        ax.scatter(
            auc, i,
            color=color,
            s=40,
            zorder=3
        )

        ax.scatter(
            ap, i,
            facecolor="white",
            edgecolor=color,
            linewidth=1.3,
            marker="s",
            s=32,
            zorder=3
        )

        for value in [auc, ap]:
            ax.annotate(
                f"{value:.3f}",
                (value, i),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=7.5
            )

    ax.set_yticks(
        range(len(methods)),
        [NAMES[m] for m in methods]
    )

    ax.set_ylim(len(methods)-0.5, -0.9)

    values = macro.loc[
        METHODS, ["AUROC", "AP"]
    ].to_numpy()

    ax.set_xlim(
        max(0, values.min()-0.045),
        min(1.03, values.max()+0.045)
    )

    ax.set_xlabel("Macro performance")

    ax.grid(
        axis="x",
        color=RULE,
        linewidth=0.5
    )

    panel(ax, letter, label)
    clean(ax)

# A and B: matched benchmark comparisons.
ax = fig.add_axes(POSITIONS["a"])

benchmark(
    ax, THREE, "a",
    "Matched three-lead benchmark"
)

ax = fig.add_axes(POSITIONS["b"])

benchmark(
    ax, ["TCG_QRS_T"] + FULL, "b",
    "TCG versus full-feature commercial systems"
)

fig.legend(
    handles=[
        Line2D(
            [0], [0],
            marker="o",
            linestyle="none",
            color=INK,
            label="AUROC"
        ),
        Line2D(
            [0], [0],
            marker="s",
            linestyle="none",
            markerfacecolor="white",
            color=INK,
            label="Average precision"
        )
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.995),
    ncol=2,
    fontsize=9
)

# C and D: class-specific performance.
def heatmap(ax, metric, letter, label):

    matrix = (
        results.pivot(
            index="method",
            columns="class",
            values=metric
        )
        .reindex(index=METHODS, columns=CLASSES)
        .to_numpy()
    )

    assert np.isfinite(matrix).all()

    from matplotlib.colors import Normalize

    limits = {
        "AUROC": (0.85, 0.95),
        "AP": (0.60, 0.95)
    }

    vmin, vmax = limits[metric]

    assert matrix.min() >= vmin
    assert matrix.max() <= vmax

    norm = Normalize(vmin=vmin, vmax=vmax)

    im = ax.imshow(
        matrix,
        cmap=CMAP,
        norm=norm,
        aspect="auto",
        interpolation="nearest"
    )

    ax.set_xticks(range(5), CLASSES)

    ax.set_yticks(
        range(len(METHODS)),
        [
            NAMES[m] + " · 3L" if m in THREE
            else NAMES[m]
            for m in METHODS
        ]
    )

    ax.tick_params(length=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(len(METHODS)):
        for j in range(5):

            value = matrix[i, j]
            rgb = CMAP(norm(value))

            luminance = (
                0.2126*rgb[0] +
                0.7152*rgb[1] +
                0.0722*rgb[2]
            )

            ax.text(
                j, i, f"{value:.3f}",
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
        np.arange(-0.5, 5, 1),
        minor=True
    )

    ax.set_yticks(
        np.arange(-0.5, len(METHODS), 1),
        minor=True
    )

    ax.grid(
        which="minor",
        color="white",
        linewidth=1.2
    )

    ax.tick_params(which="minor", length=0)

    ax.axhline(
        3.5,
        color=INK,
        linewidth=1.0
    )

    ax.add_patch(plt.Rectangle(
        (-0.5, -0.5),
        5, 1,
        fill=False,
        edgecolor=ORANGE,
        linewidth=1.5
    ))

    panel(ax, letter, label)

    return im

ax_c = fig.add_axes(POSITIONS["c"])

im = heatmap(
    ax_c, "AUROC", "c",
    "Class-specific discrimination"
)

ax_d = fig.add_axes(POSITIONS["d"])

im_d = heatmap(
    ax_d, "AP", "d",
    "Class-specific average precision"
)

for axis, image, ticks, label in [
    (
        ax_c, im,
        [0.85, 0.875, 0.90, 0.925, 0.95],
        "AUROC"
    ),
    (
        ax_d, im_d,
        [0.60, 0.70, 0.80, 0.90, 0.95],
        "Average precision"
    )
]:
    pos = axis.get_position()

    cax = fig.add_axes([
        pos.x0 + pos.width * 0.10,
        pos.y0 - 0.043,
        pos.width * 0.80,
        0.008
    ])

    cb = fig.colorbar(
        image,
        cax=cax,
        orientation="horizontal",
        ticks=ticks
    )

    cb.set_label(label, fontsize=8, labelpad=2)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_visible(False)

# E: original paired statistical comparisons.
ax = fig.add_axes(POSITIONS["e"])

comparators = [
    m for m in THREE[1:]
    if m in forest.method.values
]

for i, method in enumerate(comparators):

    subset = forest[forest.method.eq(method)]

    for _, row in subset.iterrows():

        is_auc = row.metric == "macro_auroc"

        y = i + (-0.14 if is_auc else 0.14)
        color = NAVY if is_auc else ORANGE

        ax.hlines(
            y,
            row.low,
            row.high,
            color=color,
            linewidth=1.4
        )

        significant = row.low > 0 or row.high < 0

        ax.scatter(
            row.delta, y,
            color=color,
            facecolor=color if significant else "white",
            linewidth=1.1,
            s=32,
            zorder=3
        )

ax.axvline(
    0,
    color=GRAY,
    linestyle="--",
    linewidth=0.8
)

ax.set_yticks(
    range(len(comparators)),
    [NAMES[m] for m in comparators]
)

ax.set_ylim(len(comparators)-0.4, -0.6)

ax.set_xlabel(
    "TCG minus comparator (percentage points)"
)

ax.legend(
    handles=[
        Line2D(
            [0], [0],
            color=NAVY,
            marker="o",
            markerfacecolor="white",
            label="Macro-AUROC"
        ),
        Line2D(
            [0], [0],
            color=ORANGE,
            marker="o",
            markerfacecolor="white",
            label="Macro-AP"
        )
    ],
    loc="best"
)

panel(ax, "e", "Adjusted paired comparisons")
clean(ax)

# F: macro-average ROC on the common eligible cohort.
ax = fig.add_axes(POSITIONS["f"])

grid = np.linspace(0, 1, 1001)

for method in THREE:

    interpolated = []

    for label in CLASSES:

        fpr, tpr = curves[(method, label)]

        interpolated.append(
            np.interp(grid, fpr, tpr)
        )

    mean_tpr = np.mean(interpolated, axis=0)

    auc = macro.loc[method, "AUROC"]

    ax.plot(
        grid,
        mean_tpr,
        color=COLORS[method],
        linewidth=1.9 if method == "TCG_QRS_T" else 1.4,
        linestyle={
            "TCG_QRS_T": "-",
            "GE_12SL_3lead": "--",
            "Glasgow_3lead": "-.",
            "ECGDeli_3lead": ":"
        }[method],
        label=f"{NAMES[method]}  ({auc:.3f})"
    )

ax.plot(
    [0, 1], [0, 1],
    color=GRAY,
    linewidth=0.7,
    linestyle="--"
)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.015)

ax.set_xlabel("False positive rate")
ax.set_ylabel("Mean true positive rate")

ax.legend(loc="lower right")

panel(ax, "f", "Three-lead macro-average ROC")
clean(ax)

# Preserve the exact metrics used by the figure.
DEST = Path("results/commercial_benchmark_figure")
DEST.mkdir(parents=True, exist_ok=True)

results.to_csv(
    DEST / "common_cohort_class_metrics.csv",
    index=False
)

macro.to_csv(
    DEST / "common_cohort_macro_metrics.csv"
)

forest.to_csv(
    DEST / "original_paired_comparisons.csv",
    index=False
)

pd.DataFrame({
    "ecg_id": ids,
    **{
        f"{label}_eligible": common[:, j]
        for j, label in enumerate(CLASSES)
    }
}).to_csv(
    DEST / "common_eligibility.csv",
    index=False
)

for ext in ["pdf", "svg", "png"]:

    fig.savefig(
        OUT / f"matched_commercial_benchmark.{ext}",
        bbox_inches="tight",
        pad_inches=0.12
    )

plt.close(fig)

print("\n=== COMMON ELIGIBLE COHORT ===")

for j, label in enumerate(CLASSES):
    print(f"{label}: {common[:, j].sum()}")

print("\n=== MACRO PERFORMANCE ===")
print(macro.round(6).to_string())

print("\n=== CLASS-SPECIFIC AUROC ===")
print(results.pivot(
    index="method",
    columns="class",
    values="AUROC"
).round(4).to_string())

print("\n=== CLASS-SPECIFIC AP ===")
print(results.pivot(
    index="method",
    columns="class",
    values="AP"
).round(4).to_string())

print("\n=== ORIGINAL PAIRED COMPARISONS ===")
print(forest.to_string(index=False))

print("\nPASS | ECG and target alignment")
print("PASS | Common eligibility enforced")
print("SAVED | matched_commercial_benchmark")
