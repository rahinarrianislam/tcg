"""Visualize HYP classification agreement using alluvial diagrams."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle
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

df = pd.read_csv(ROOT / "recording_predictions.csv")

metrics = pd.read_csv(
    ROOT / "hyp_metrics.csv"
).set_index("model")

assert len(df) == 2145
assert df.ecg_id.is_unique
assert df.HYP.sum() == 268

prob = df[MODELS].to_numpy(dtype=float)

assert np.isfinite(prob).all()
assert ((prob >= 0) & (prob <= 1)).all()

calls = prob >= 0.5
positive = df.HYP.to_numpy() == 1

np.testing.assert_array_equal(
    calls[positive].sum(axis=0),
    metrics.loc[MODELS, "TP"].to_numpy()
)

np.testing.assert_array_equal(
    calls[~positive].sum(axis=0),
    metrics.loc[MODELS, "FP"].to_numpy()
)

tcg = calls[positive, 0]
commercial = calls[positive, 1:].any(axis=1)

counts = {
    "shared": int((tcg & commercial).sum()),
    "tcg_only": int((tcg & ~commercial).sum()),
    "commercial_only": int((~tcg & commercial).sum()),
    "missed": int((~tcg & ~commercial).sum())
}

N = int(positive.sum())

assert sum(counts.values()) == N

COLORS = {
    "shared": "#27678D",
    "tcg_only": "#009E73",
    "commercial_only": "#8294B5",
    "missed": "#D18A49"
}

INK = "#20252B"
GRAY = "#68727C"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial", "Helvetica", "DejaVu Sans"
    ],
    "font.size": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "font.weight": "normal",
    "figure.facecolor": "white"
})

fig = plt.figure(figsize=(12, 5.5))

ax = fig.add_axes([
    0.035, 0.11, 0.93, 0.79
])

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

# A common scale preserves proportional ribbon widths.
SCALE = 0.73 / N
GAP = 0.055
TOP = 0.94

X = [0.19, 0.50, 0.81]
NODE_W = 0.018

stages = [
    [
        ("TCG detected", ["shared", "tcg_only"]),
        ("TCG missed", ["commercial_only", "missed"])
    ],
    [
        ("Any detected", ["shared", "commercial_only"]),
        ("None detected", ["tcg_only", "missed"])
    ],
    [
        ("TCG + ≥1 comparator", ["shared"]),
        ("Comparator only", ["commercial_only"]),
        ("TCG only", ["tcg_only"]),
        ("Missed by all", ["missed"])
    ]
]

positions = []
nodes = []

for stage in stages:

    cursor = TOP
    slots = {}
    stage_nodes = []

    for label, members in stage:

        upper = cursor
        total = sum(counts[k] for k in members)

        for key in members:

            height = counts[key] * SCALE

            slots[key] = (
                cursor - height,
                cursor
            )

            cursor -= height

        stage_nodes.append({
            "label": label,
            "members": members,
            "count": total,
            "bottom": cursor,
            "top": upper
        })

        cursor -= GAP

    positions.append(slots)
    nodes.append(stage_nodes)

def ribbon(x0, x1, source, target, color):

    lo0, hi0 = source
    lo1, hi1 = target

    d = (x1-x0)*0.46

    vertices = [
        (x0, hi0),
        (x0+d, hi0),
        (x1-d, hi1),
        (x1, hi1),

        (x1, lo1),

        (x1-d, lo1),
        (x0+d, lo0),
        (x0, lo0),

        (x0, hi0)
    ]

    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,

        MplPath.LINETO,

        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,

        MplPath.CLOSEPOLY
    ]

    ax.add_patch(
        PathPatch(
            MplPath(vertices, codes),
            facecolor=color,
            edgecolor="none",
            alpha=0.78,
            zorder=1
        )
    )

# Draw larger ribbons first, preserving thin intersections.
for i in range(2):

    for key in sorted(
        counts,
        key=counts.get,
        reverse=True
    ):

        if counts[key] == 0:
            continue

        ribbon(
            X[i]+NODE_W/2,
            X[i+1]-NODE_W/2,
            positions[i][key],
            positions[i+1][key],
            COLORS[key]
        )

# Nodes retain the colors of their constituent ribbons.
for i, x in enumerate(X):

    for key, (lo, hi) in positions[i].items():

        ax.add_patch(
            Rectangle(
                (x-NODE_W/2, lo),
                NODE_W,
                hi-lo,
                facecolor=COLORS[key],
                edgecolor="white",
                linewidth=0.5,
                zorder=3
            )
        )


# Publication-style typography.
for i in [0, 2]:

    for node in nodes[i]:

        y = (node["top"] + node["bottom"]) / 2
        count = node["count"]

        x = X[i] + (-0.018 if i == 0 else 0.018)
        align = "right" if i == 0 else "left"

        ax.text(
            x, y + 0.012,
            node["label"],
            ha=align,
            va="bottom",
            fontsize=10,
            fontweight="medium",
            color=INK
        )

        ax.text(
            x, y - 0.012,
            f"{count} ({count/N:.1%})",
            ha=align,
            va="top",
            fontsize=9,
            color=GRAY
        )

# Direct annotations above the central strata.
for node in nodes[1]:

    ax.text(
        X[1],
        node["top"] + 0.012,
        f'{node["label"]} · '
        f'{node["count"]} ({node["count"]/N:.1%})',
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="medium",
        color=INK,
        zorder=5
    )

headings = [
    "TCG hybrid",
    "Commercial-feature models",
    "Detection concordance"
]

for x, heading in zip(X, headings):

    ax.text(
        x, 1.015,
        heading,
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="medium",
        color=INK,
        clip_on=False
    )

fig.text(
    0.035, 0.045,
    "268 HYP-positive validation ECGs; "
    "matched three-lead representations; "
    "decision threshold = 0.5.",
    fontsize=8,
    color=GRAY
)

fig.text(
    0.035, 0.022,
    "Commercial detection: positive prediction "
    "by at least one of GE 12SL, Glasgow or ECGDeli "
    "feature-based classifiers.",
    fontsize=8,
    color=GRAY
)

for ext in ["pdf", "svg", "png"]:

    fig.savefig(
        OUT / f"hyp_detection_alluvial.{ext}",
        bbox_inches="tight",
        pad_inches=0.12
    )

plt.close(fig)

print("\n=== VERIFIED DETECTION CONCORDANCE ===")

for key, count in counts.items():

    print(
        f"{key:22s} "
        f"{count:3d} "
        f"({count/N:.2%})"
    )

union = calls.any(axis=1)

print(
    f"\nUnion sensitivity: "
    f"{union[positive].mean():.2%}"
)

print(
    f"Union false-positive rate: "
    f"{union[~positive].mean():.2%}"
)

print("\nPASS | Original detection totals reproduced")
print("PASS | All recording counts preserved")
print("SAVED | plots/hyp_detection_alluvial")
