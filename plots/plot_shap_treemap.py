"""Visualize SHAP feature importance using treemaps."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb

import numpy as np
import pandas as pd
import squarify

CACHE = Path("results/shap_tcg_v1/verified_shap.npz")
OUT = Path("plots")

data = np.load(CACHE, allow_pickle=True)

S = np.asarray(data["shap"], dtype=float)
eligible = np.asarray(data["eligible"], dtype=bool)

names = np.asarray(
    data["names"] if "names" in data.files
    else data["feature_names"],
    dtype=str
)

groups = np.asarray(data["groups"], dtype=str)
leads = np.asarray(data["leads"], dtype=str)

patients = np.asarray(data["patient_id"])
classes = np.asarray(data["classes"], dtype=str)

assert S.ndim == 4
assert S.shape[:2] == (5, 5)

n, p = S.shape[2:]

if eligible.shape == (5, n):
    eligible = eligible.T

assert eligible.shape == (n, 5)
assert len(names) == p
assert len(groups) == p
assert len(leads) == p
assert len(patients) == n
assert pd.notna(patients).all()

# Equal patient weighting within each diagnostic class.
class_importance = []

for c in range(len(classes)):

    mask = eligible[:, c]

    assert mask.any()

    patient_ids = patients[mask]

    _, inverse, counts = np.unique(
        patient_ids,
        return_inverse=True,
        return_counts=True
    )

    weights = 1.0 / counts[inverse]
    weights /= weights.sum()

    absolute = np.abs(
        S[:, c, :, :][:, mask, :]
    ).mean(axis=0)

    importance = np.average(
        absolute,
        axis=0,
        weights=weights
    )

    assert importance.sum() > 0

    importance /= importance.sum()

    class_importance.append(importance)

importance = np.mean(
    class_importance,
    axis=0
)

assert np.isclose(importance.sum(), 1)

def normalize_group(group):

    # Normalize waveform-group labels before visual aggregation.
    key = str(group).strip().upper()

    mapping = {
        "P": "P wave",
        "P WAVE": "P wave",
        "QRS": "QRS",
        "T": "T wave",
        "T WAVE": "T wave",
        "BASELINE": "Baseline",
        "RHYTHM": "Rhythm"
    }

    if key not in mapping:
        raise ValueError(
            f"Unknown physiological group: {group}"
        )

    return mapping[key]

df = pd.DataFrame({
    "feature": names,
    "component": [
        normalize_group(g) for g in groups
    ],
    "lead": leads,
    "importance": importance
})

df.loc[
    ~df.lead.isin(["II", "V1", "V5"]),
    "lead"
] = "Global"

df = df[df.importance > 0].copy()

PALETTE = {
    "QRS": "#285779",
    "T wave": "#BD7542",
    "P wave": "#328B80",
    "Baseline": "#68727C",
    "Rhythm": "#9690AD"
}

def blend(color, amount):

    # Adjust color intensity while retaining the assigned group hue.
    rgb = np.array(to_rgb(color))

    return tuple(
        rgb + (1-rgb)*amount
    )

def contrast(color):

    # Estimate luminance to select readable annotation colors.
    r, g, b = to_rgb(color)

    luminance = (
        0.2126*r
        + 0.7152*g
        + 0.0722*b
    )

    return "white" if luminance < 0.57 else "#20252B"

def layout(values, x, y, w, h):

    # Allocate rectangle areas according to attribution magnitudes.
    values = np.asarray(values, dtype=float)

    if w <= 0 or h <= 0:
        return []

    return squarify.squarify(
        squarify.normalize_sizes(
            values.tolist(), w, h
        ),
        x, y, w, h
    )

def rect(ax, r, color, lw=0.8):

    # Render individual attribution regions with consistent boundaries.
    ax.add_patch(
        Rectangle(
            (r["x"], r["y"]),
            r["dx"],
            r["dy"],
            facecolor=color,
            edgecolor="white",
            linewidth=lw
        )
    )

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
    "figure.facecolor": "white"
})

fig = plt.figure(figsize=(14, 8))

ax = fig.add_axes([
    0.025, 0.065, 0.95, 0.845
])

W, H = 140, 78

ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.invert_yaxis()
ax.set_aspect("equal")
ax.axis("off")

component_totals = (
    df.groupby("component").importance.sum()
    .sort_values(ascending=False)
)

component_rects = layout(
    component_totals.values,
    0, 0, W, H
)

for (component, total), outer in zip(
    component_totals.items(),
    component_rects
):

    color = PALETTE[component]

    rect(ax, outer, color, lw=2.2)

    x, y = outer["x"], outer["y"]
    w, h = outer["dx"], outer["dy"]

    if w < 8 or h < 7:

        ax.text(
            x+w/2, y+h/2,
            f"{total:.1%}",
            color=contrast(color),
            fontsize=9,
            fontweight="bold",
            ha="center",
            va="center"
        )

        continue

    header = min(5.0, h*0.20)
    pad = 0.6

    ax.text(
        x+1.1,
        y+header/2,
        f"{component}  {total:.1%}",
        color=contrast(color),
        fontsize=11,
        fontweight="bold",
        va="center"
    )

    component_df = df[
        df.component.eq(component)
    ]

    lead_totals = (
        component_df.groupby("lead").importance.sum()
        .sort_values(ascending=False)
    )

    lead_rects = layout(
        lead_totals.values,
        x+pad,
        y+header,
        w-2*pad,
        h-header-pad
    )

    for j, ((lead, lead_total), lr) in enumerate(
        zip(lead_totals.items(), lead_rects)
    ):

        lead_color = blend(
            color,
            0.12 + 0.10*(j % 3)
        )

        rect(ax, lr, lead_color, lw=1.4)

        lx, ly = lr["x"], lr["y"]
        lw, lh = lr["dx"], lr["dy"]

        if lw < 6 or lh < 5:
            continue

        lead_header = min(3.3, lh*0.22)

        ax.text(
            lx+0.6,
            ly+lead_header/2,
            f"{lead}  {lead_total:.1%}",
            color=contrast(lead_color),
            fontsize=8.5,
            fontweight="bold",
            va="center"
        )

        features = (
            component_df[
                component_df.lead.eq(lead)
            ]
            .sort_values(
                "importance",
                ascending=False
            )
        )

        feature_rects = layout(
            features.importance.values,
            lx+0.3,
            ly+lead_header,
            lw-0.6,
            lh-lead_header-0.3
        )

        max_importance = (
            features.importance.max()
        )

        for (_, feature), fr in zip(
            features.iterrows(),
            feature_rects
        ):

            relative = (
                feature.importance
                / max_importance
            )

            shade = blend(
                color,
                0.18 + 0.48*(1-relative)
            )

            rect(ax, fr, shade, lw=0.55)

            fw, fh = fr["dx"], fr["dy"]

            if fw < 10 or fh < 5:
                continue

            label = feature.feature

            if label.startswith(lead + " "):
                label = label[len(lead)+1:]

            label = (
                label
                .replace("_", " ")
            )

            if len(label) > fw*1.5:
                continue

            ax.text(
                fr["x"]+0.6,
                fr["y"]+fh/2,
                f"{label}\n{feature.importance:.2%}",
                fontsize=7.5,
                color=contrast(shade),
                va="center"
            )

fig.text(
    0.035, 0.95,
    "Hierarchical physiological attribution",
    fontsize=16,
    fontweight="medium"
)

fig.text(
    0.035, 0.918,
    "Component → lead → feature",
    fontsize=10,
    color="#68727C"
)

fig.text(
    0.035, 0.022,
    "Patient-weighted mean absolute SHAP; "
    "five seeds and five equally weighted diagnostic classes. "
    "Nested areas are approximate; small regions are unlabeled.",
    fontsize=8,
    color="#68727C"
)

for ext in ["pdf", "svg", "png"]:

    fig.savefig(
        OUT / f"tcg_shap_treemap.{ext}",
        bbox_inches="tight",
        pad_inches=0.10
    )

plt.close(fig)

print("\n=== PHYSIOLOGICAL ATTRIBUTION ===")

print(
    (100*component_totals)
    .round(3)
    .to_string()
)

print("\n=== COMPONENT / LEAD ATTRIBUTION ===")

print(
    (100*df.pivot_table(
        index="component",
        columns="lead",
        values="importance",
        aggfunc="sum",
        fill_value=0
    ))
    .round(3)
    .to_string()
)

print("\n=== TOP 15 FEATURES ===")

print(
    df.nlargest(15, "importance")
    .to_string(index=False)
)

print("\nTotal attribution:", df.importance.sum())
print("PASS | Normalized attribution preserved")
print("SAVED | plots/tcg_shap_treemap")
