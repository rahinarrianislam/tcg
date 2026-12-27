"""Visualize physiological validation results from LUDB."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(
    "results/ludb_physiology_v1/"
    "af1221c0d3999b0d5ca6"
)

OUT = Path("plots")

landmarks = pd.read_csv(ROOT / "landmark_summary.csv")
intervals = pd.read_csv(ROOT / "interval_summary.csv")
leads = pd.read_csv(ROOT / "landmark_by_lead.csv")
control = pd.read_csv(ROOT / "timing_control_bootstrap.csv")
coverage = pd.read_csv(ROOT / "coverage_summary.csv")

WAVES = ["P", "QRS", "T"]
POINTS = ["onset", "peak", "offset"]
LEADS = ["II", "V1", "V5"]

ORDER = [
    (wave, point)
    for wave in WAVES
    for point in POINTS
]

LABELS = [
    f"{wave} {point}"
    for wave, point in ORDER
]

NAVY = "#123653"
BLUE = "#5287B1"
ORANGE = "#BD7542"
TEAL = "#328B80"
INK = "#20252B"
GRAY = "#68727C"
RULE = "#D7DDE3"

COLORS = {
    "P": BLUE,
    "QRS": NAVY,
    "T": TEAL
}

CMAP = LinearSegmentedColormap.from_list(
    "physiology",
    [
        "#F5F8FB",
        "#DCE8F2",
        "#9ABBD6",
        "#5486B0",
        "#285779",
        "#123653"
    ]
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

assert len(landmarks) == 9
assert len(intervals) == 5
assert len(leads) == 27
assert len(control) == 9

landmarks = (
    landmarks.set_index(["wave", "landmark"])
    .loc[ORDER]
    .reset_index()
)

control = (
    control.set_index(["wave", "landmark"])
    .loc[ORDER]
    .reset_index()
)

fig = plt.figure(figsize=(14.5, 8.3))

POSITIONS = {
    "a": [0.105, 0.575, 0.375, 0.345],
    "b": [0.595, 0.575, 0.375, 0.345],
    "c": [0.105, 0.090, 0.245, 0.345],
    "d": [0.405, 0.090, 0.200, 0.345],
    "e": [0.705, 0.090, 0.265, 0.345]
}

def panel(ax, letter, title):
    ax.set_title(
        rf"$\bf{{{letter}}}$  {title}",
        loc="left",
        pad=8
    )

def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)

def separators(ax):
    for y in [2.5, 5.5]:
        ax.axhline(
            y,
            color=RULE,
            linewidth=0.7,
            zorder=0
        )

# A: median and 95th percentile localization errors.
ax = fig.add_axes(POSITIONS["a"])

for i, row in landmarks.iterrows():

    color = COLORS[row.wave]
    median = row.median_absolute_ms
    p95 = row.p95_absolute_ms

    ax.hlines(
        i, median, p95,
        color=color,
        linewidth=1.4,
        alpha=0.75
    )

    ax.scatter(
        median, i,
        color=color,
        s=36,
        zorder=3
    )

    ax.scatter(
        p95, i,
        facecolor="white",
        edgecolor=color,
        marker="D",
        linewidth=1.1,
        s=28,
        zorder=3
    )

    ax.annotate(
        f"{median:.1f}",
        (median, i),
        xytext=(0, 7),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=7.5
    )

ax.set_yticks(range(9), LABELS)
ax.set_ylim(8.6, -0.6)
ax.set_xlim(-5, 215)
ax.set_xlabel("Absolute timing error (ms)")

ax.legend(
    handles=[
        Line2D(
            [0], [0],
            marker="o",
            color=INK,
            linestyle="none",
            label="Median"
        ),
        Line2D(
            [0], [0],
            marker="D",
            color=INK,
            markerfacecolor="white",
            linestyle="none",
            label="95th percentile"
        )
    ],
    loc="upper right",
    ncol=2
)

separators(ax)
panel(ax, "a", "Physiological landmark localization")
clean(ax)

# B: timing agreement at three tolerance thresholds.
ax = fig.add_axes(POSITIONS["b"])

matrix = landmarks[
    [
        "within_10ms_pct",
        "within_20ms_pct",
        "within_40ms_pct"
    ]
].to_numpy()

def heatmap(ax, matrix, rows, columns, vmax, fmt):

    assert np.isfinite(matrix).all()
    assert matrix.min() >= 0
    assert matrix.max() <= vmax

    im = ax.imshow(
        matrix,
        cmap=CMAP,
        vmin=0,
        vmax=vmax,
        aspect="auto",
        interpolation="nearest"
    )

    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xticks(
        np.arange(-0.5, len(columns), 1),
        minor=True
    )

    ax.set_yticks(
        np.arange(-0.5, len(rows), 1),
        minor=True
    )

    ax.grid(
        which="minor",
        color="white",
        linewidth=1.2
    )

    ax.tick_params(which="minor", length=0)

    for i in range(len(rows)):
        for j in range(len(columns)):

            value = matrix[i, j]
            rgb = CMAP(value / vmax)

            luminance = (
                0.2126*rgb[0] +
                0.7152*rgb[1] +
                0.0722*rgb[2]
            )

            ax.text(
                j, i, fmt.format(value),
                ha="center",
                va="center",
                fontsize=8.5,
                color=(
                    "white"
                    if luminance < 0.52
                    else INK
                )
            )

    for y in [2.5, 5.5]:
        ax.axhline(
            y,
            color=INK,
            linewidth=0.8
        )

    return im

im = heatmap(
    ax, matrix,
    LABELS,
    ["10 ms", "20 ms", "40 ms"],
    100,
    "{:.1f}"
)

panel(ax, "b", "Timing agreement (%)")

cax = fig.add_axes([0.645, 0.520, 0.275, 0.009])

cb = fig.colorbar(
    im,
    cax=cax,
    orientation="horizontal",
    ticks=[0, 25, 50, 75, 100]
)

cb.set_label("Estimates within tolerance (%)", fontsize=8)
cb.ax.tick_params(labelsize=7.5, length=2)
cb.outline.set_visible(False)

# C: interval errors and signed bias.
ax = fig.add_axes(POSITIONS["c"])

interval_order = [
    "PR",
    "P_duration",
    "QRS_duration",
    "QT",
    "T_duration"
]

interval_labels = [
    "PR",
    "P duration",
    "QRS duration",
    "QT",
    "T duration"
]

intervals = (
    intervals.set_index("interval")
    .loc[interval_order]
    .reset_index()
)

y = np.arange(len(intervals))

ax.barh(
    y-0.16,
    intervals.median_absolute_ms,
    height=0.27,
    color=BLUE,
    label="Median absolute error"
)

ax.barh(
    y+0.16,
    intervals.bias_ms,
    height=0.27,
    color=ORANGE,
    label="Mean signed error"
)

ax.axvline(
    0,
    color=GRAY,
    linewidth=0.8
)

ax.set_yticks(y, interval_labels)
ax.set_ylim(4.6, -0.6)
ax.set_xlim(-65, 90)
ax.set_xlabel("Interval error (ms)")

ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.01),
    fontsize=7,
    ncol=1
)

panel(ax, "c", "Physiological intervals")
clean(ax)

# Keep the interval legend inside its own panel.
ax.get_legend().remove()

ax.legend(
    loc="upper right",
    fontsize=7,
    handlelength=1.3
)

# D: lead-specific median localization errors.
ax = fig.add_axes(POSITIONS["d"])

matrix = (
    leads.pivot(
        index=["wave", "landmark"],
        columns="lead",
        values="median_absolute_ms"
    )
    .reindex(index=ORDER, columns=LEADS)
    .to_numpy()
)

vmax = max(
    60,
    int(np.ceil(matrix.max()/10)*10)
)

im = heatmap(
    ax, matrix,
    LABELS,
    LEADS,
    vmax,
    "{:.1f}"
)

panel(ax, "d", "Lead-specific errors")

cax = fig.add_axes([
    0.420, 0.044, 0.170, 0.008
])

cb = fig.colorbar(
    im,
    cax=cax,
    orientation="horizontal",
    ticks=np.linspace(0, vmax, 4)
)

cb.set_label("Median absolute error (ms)", fontsize=8)
cb.ax.tick_params(labelsize=7.5, length=2)
cb.outline.set_visible(False)

# E: paired improvement over the timing control.
ax = fig.add_axes(POSITIONS["e"])

for i, row in control.iterrows():

    delta = row.mean_improvement_ms
    low = row.adjusted_lower
    high = row.adjusted_upper

    significant = low > 0 or high < 0

    color = (
        TEAL if low > 0
        else ORANGE if high < 0
        else GRAY
    )

    ax.hlines(
        i, low, high,
        color=color,
        linewidth=1.5
    )

    ax.scatter(
        delta, i,
        facecolor=color if significant else "white",
        edgecolor=color,
        linewidth=1.1,
        s=31,
        zorder=3
    )

ax.axvline(
    0,
    color=GRAY,
    linewidth=0.8,
    linestyle="--"
)

ax.set_yticks(range(9), LABELS)
ax.set_ylim(8.6, -0.6)
ax.set_xlim(-38, 15)

ax.set_xlabel(
    "Control − TCG absolute error (ms)"
)

separators(ax)

panel(ax, "e", "Timing-control comparison")
clean(ax)

# Verify the original adjusted intervals.
assert np.all(
    control.adjusted_lower
    <= control.mean_improvement_ms
)

assert np.all(
    control.adjusted_upper
    >= control.mean_improvement_ms
)

# Save the definitive figure.
for ext in ["pdf", "svg", "png"]:

    fig.savefig(
        OUT / f"ludb_physiological_validation.{ext}",
        bbox_inches="tight",
        pad_inches=0.10
    )

plt.close(fig)

print("\n=== LANDMARK LOCALIZATION ===")
print(landmarks[
    [
        "wave",
        "landmark",
        "observations",
        "median_absolute_ms",
        "p95_absolute_ms",
        "within_20ms_pct"
    ]
].round(3).to_string(index=False))

print("\n=== PHYSIOLOGICAL INTERVALS ===")
print(intervals[
    [
        "interval",
        "median_absolute_ms",
        "bias_ms"
    ]
].round(3).to_string(index=False))

print("\n=== TIMING CONTROL ===")
print(control[
    [
        "wave",
        "landmark",
        "mean_improvement_ms",
        "adjusted_lower",
        "adjusted_upper"
    ]
].round(3).to_string(index=False))

print("\n=== REFERENCE COVERAGE ===")
print(coverage.round(3).to_string(index=False))

print("\nPASS | Original LUDB results preserved")
print("SAVED | plots/ludb_physiological_validation")
