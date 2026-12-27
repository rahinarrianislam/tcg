"""Visualize overlapping HYP predictions using UpSet plots."""

from pathlib import Path
from itertools import product

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(
    "results/hyp_complementarity/"
    "20261224_002620_569246"
)

OUT = Path("plots")

MODELS = [
    "TCG_ALL_HYBRID",
    "GE_12SL_3lead",
    "Glasgow_3lead",
    "ECGDeli_3lead"
]

LABELS = [
    "TCG hybrid",
    "GE 12SL",
    "Glasgow",
    "ECGDeli"
]

NAVY = "#123653"
BLUE = "#5287B1"
TEAL = "#328B80"
ORANGE = "#BD7542"
GRAY = "#68727C"
LIGHT = "#DCE3E9"
INK = "#20252B"

df = pd.read_csv(
    ROOT / "recording_predictions.csv"
)

metrics = pd.read_csv(
    ROOT / "hyp_metrics.csv"
).set_index("model")

assert len(df) == 2145
assert df.ecg_id.is_unique
assert df.HYP.sum() == 268

probabilities = df[MODELS].to_numpy(
    dtype=float
)

assert np.isfinite(probabilities).all()
assert (
    (probabilities >= 0)
    & (probabilities <= 1)
).all()

# Preserve the original experiment's threshold.
calls = probabilities >= 0.5

positive = df.HYP.to_numpy() == 1
negative = ~positive

detected = calls[positive]

N = len(detected)

# Verify detection totals against saved results.
np.testing.assert_array_equal(
    detected.sum(axis=0),
    metrics.loc[MODELS, "TP"].to_numpy()
)

np.testing.assert_array_equal(
    calls[negative].sum(axis=0),
    metrics.loc[MODELS, "FP"].to_numpy()
)

# Calculate exact, mutually exclusive intersections.
rows = []

for pattern in product([False, True], repeat=4):

    pattern = np.asarray(
        pattern,
        dtype=bool
    )

    mask = np.all(
        detected == pattern,
        axis=1
    )

    count = int(mask.sum())

    if count == 0:
        continue

    rows.append({
        "pattern": pattern,
        "count": count,
        "degree": int(pattern.sum())
    })

rows.sort(
    key=lambda r: (
        -r["count"],
        -r["degree"]
    )
)

patterns = np.stack([
    r["pattern"] for r in rows
])

counts = np.asarray([
    r["count"] for r in rows
])

degrees = patterns.sum(axis=1)

assert counts.sum() == N

np.testing.assert_array_equal(
    (patterns * counts[:, None]).sum(axis=0),
    detected.sum(axis=0)
)

missed = int(
    (~detected.any(axis=1)).sum()
)

all_detected = int(
    detected.all(axis=1).sum()
)

unique_tcg = int(
    (
        detected[:, 0]
        & ~detected[:, 1:].any(axis=1)
    ).sum()
)

union_detected = N - missed

union_fpr = calls[negative].any(
    axis=1
).mean()

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial", "Helvetica", "DejaVu Sans"
    ],
    "font.size": 10,
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.labelsize": 9,
    "ytick.labelsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "figure.facecolor": "white"
})

fig = plt.figure(figsize=(14, 7.5))

ax_bar = fig.add_axes([
    0.265, 0.375, 0.705, 0.455
])

ax_matrix = fig.add_axes([
    0.265, 0.135, 0.705, 0.205
])

ax_total = fig.add_axes([
    0.045, 0.135, 0.125, 0.205
])

x = np.arange(len(counts))

def intersection_color(pattern):

    degree = pattern.sum()

    if degree == 0:
        return ORANGE

    if degree == 4:
        return NAVY

    if degree == 1 and pattern[0]:
        return TEAL

    if pattern[0]:
        return BLUE

    return GRAY

colors = [
    intersection_color(p)
    for p in patterns
]

# Intersection sizes.
ax_bar.bar(
    x,
    counts,
    width=0.68,
    color=colors,
    linewidth=0
)

for i, count in enumerate(counts):

    ax_bar.annotate(
        str(count),
        (i, count),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="medium"
    )

ax_bar.set_xlim(
    -0.65, len(counts)-0.35
)

ax_bar.set_ylim(
    0, counts.max()*1.20
)

ax_bar.set_ylabel(
    "Intersection size (ECGs)"
)

ax_bar.set_xticks([])

ax_bar.spines[
    ["top", "right", "bottom"]
].set_visible(False)

# Membership matrix.
for j in range(len(MODELS)):

    if j % 2 == 0:

        ax_matrix.axhspan(
            j-0.5, j+0.5,
            color="#F3F5F7",
            zorder=0
        )

    ax_matrix.scatter(
        x,
        np.full(len(x), j),
        s=42,
        color=LIGHT,
        linewidth=0,
        zorder=2
    )

for i, pattern in enumerate(patterns):

    members = np.flatnonzero(pattern)

    if len(members) > 1:

        ax_matrix.plot(
            [i, i],
            [members.min(), members.max()],
            color=colors[i],
            linewidth=1.9,
            zorder=3
        )

    if len(members):

        ax_matrix.scatter(
            np.full(len(members), i),
            members,
            s=65,
            color=colors[i],
            linewidth=0,
            zorder=4
        )

    else:

        ax_matrix.scatter(
            [i],
            [1.5],
            marker="x",
            color=ORANGE,
            s=65,
            linewidth=1.8,
            zorder=4
        )

ax_matrix.set_xlim(
    ax_bar.get_xlim()
)

ax_matrix.set_ylim(3.5, -0.5)

ax_matrix.set_yticks(
    range(4),
    LABELS
)

ax_matrix.set_xticks([])

ax_matrix.tick_params(
    axis="y",
    length=0,
    pad=10
)

for spine in ax_matrix.spines.values():
    spine.set_visible(False)

# Individual classifier detection totals.
totals = detected.sum(axis=0)

ax_total.barh(
    np.arange(4),
    totals,
    height=0.48,
    color=[BLUE, GRAY, GRAY, GRAY]
)

ax_total.set_xlim(
    totals.max()*1.35, 0
)

ax_total.set_ylim(3.5, -0.5)

for j, count in enumerate(totals):

    ax_total.annotate(
        str(count),
        (count, j),
        xytext=(-5, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=9
    )

ax_total.set_yticks([])
ax_total.set_xticks([])

ax_total.set_title(
    "Total detected",
    fontsize=10,
    pad=10
)

for spine in ax_total.spines.values():
    spine.set_visible(False)

# Heading and legend.
fig.text(
    0.045, 0.955,
    "Hypertrophy detection intersections",
    fontsize=17,
    fontweight="medium"
)

fig.text(
    0.045, 0.915,
    f"{N} HYP-positive validation ECGs"
    "  |  Four matched three-lead classifiers"
    "  |  Threshold = 0.5",
    fontsize=10,
    color=GRAY
)

legend = [
    Patch(
        facecolor=ORANGE,
        label="Missed by all"
    ),
    Patch(
        facecolor=NAVY,
        label="Detected by all"
    ),
    Patch(
        facecolor=TEAL,
        label="TCG only"
    ),
    Patch(
        facecolor=BLUE,
        label="TCG + comparator(s)"
    ),
    Patch(
        facecolor=GRAY,
        label="Comparator(s) only"
    )
]

fig.legend(
    handles=legend,
    loc="lower center",
    bbox_to_anchor=(0.60, 0.055),
    ncol=5,
    frameon=False,
    fontsize=9,
    handlelength=1.2,
    columnspacing=1.5
)

fig.text(
    0.045, 0.018,
    "Filled dots indicate detection; "
    "each column is an exclusive intersection. "
    "Counts refer to ECG recordings, not unique patients.",
    fontsize=8,
    color=GRAY
)

for ext in ["pdf", "svg", "png"]:

    fig.savefig(
        OUT / f"hyp_detection_upset.{ext}",
        bbox_inches="tight",
        pad_inches=0.10
    )

plt.close(fig)

print("\n=== HYP DETECTION INTERSECTIONS ===")

for pattern, count in zip(patterns, counts):

    members = [
        label
        for label, present in zip(
            LABELS, pattern
        )
        if present
    ]

    label = (
        " + ".join(members)
        if members
        else "Missed by all"
    )

    print(
        f"{label:55s} "
        f"{count:3d} "
        f"({100*count/N:6.2f}%)"
    )

print("\n=== COMPLEMENTARITY SUMMARY ===")

print(f"HYP-positive ECGs: {N}")
print(f"Missed by all: {missed}")
print(f"Detected by all: {all_detected}")
print(f"Uniquely detected by TCG: {unique_tcg}")

print(
    f"Detected by at least one: "
    f"{union_detected}/{N} "
    f"({100*union_detected/N:.2f}%)"
)

print(
    f"Union false-positive rate: "
    f"{100*union_fpr:.2f}%"
)

print("\nPASS | All intersections verified")
print("PASS | Original detection totals reproduced")
print("SAVED | plots/hyp_detection_upset")
