"""Visualize computational efficiency of tensor extraction."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT / "results/extraction_compression_v1"
    / "624cdcd2e046e74e2799"
)
OUT = ROOT / "plots/extraction_efficiency"

d = pd.read_csv(SOURCE / "timing_results.csv")
summary = pd.read_csv(SOURCE / "speed_summary.csv")

MODES = ["base", "A1", "A2"]
NAMES = ["Baseline", "A1", "A2"]
COLORS = ["#9BA6B1", "#66A9CF", "#12558B"]
CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]
LEADS = ["II", "V1", "V5"]

# Verify original paired observations and reported results.
assert len(d) == 450
assert d.groupby("mode").size().eq(150).all()
assert set(d["mode"]) == set(MODES)
assert set(d["label"]) == set(CLASSES)
assert set(d["lead"]) == set(LEADS)
assert not d.duplicated(["ecg_id", "lead", "mode"]).any()

paired = d.pivot(
    index=["ecg_id", "lead"],
    columns="mode",
    values="runtime_ms",
)

assert paired.shape == (150, 3)
assert paired.notna().all().all()

for mode in MODES:
    rows = d[d["mode"] == mode]
    ref = summary[summary["mode"] == mode].iloc[0]

    np.testing.assert_allclose(
        rows.runtime_ms.median(),
        ref.median_ms,
        atol=1e-5,
    )

    np.testing.assert_allclose(
        rows.rmse_uV.median(),
        ref.median_rmse_uV,
        atol=1e-5,
    )

    np.testing.assert_allclose(
        (paired["base"] / paired[mode]).median(),
        ref.median_speedup,
        atol=1e-5,
    )

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial", "Helvetica", "DejaVu Sans"
    ],
    "font.size": 9,
    "axes.linewidth": 0.7,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

fig, axes = plt.subplots(
    2, 3,
    figsize=(11.5, 5.4),
    gridspec_kw={
        "width_ratios": [1.15, 2.15, 1.3]
    },
    layout="constrained",
)

for r, (key, unit) in enumerate([
    ("runtime_ms", "Runtime (ms)"),
    ("rmse_uV", "RMSE (µV)"),
]):
    a, b, c = axes[r]

    # Empirical cumulative distributions.
    for mode, color, name in zip(
        MODES, COLORS, NAMES
    ):
        v = np.sort(
            d.loc[d["mode"] == mode, key]
        )

        a.step(
            v,
            np.arange(1, len(v) + 1) / len(v),
            where="post",
            color=color,
            lw=1.6,
            linestyle=(
                "-" if r == 0 else
                {"base": "-", "A1": "--", "A2": ":"}[mode]
            ),
            zorder={"base": 2, "A1": 3, "A2": 4}[mode],
            label=name,
        )

    a.set(
        xscale="log",
        xlabel=unit,
        ylabel="CDF",
        ylim=(0, 1.025),
        yticks=np.linspace(0, 1, 6),
    )

    a.legend(
        frameon=False,
        fontsize=7,
        loc="lower right",
    )

    if r == 0:
        a.set_title(
            "Cumulative distributions",
            fontsize=10,
            fontweight="medium",
            pad=10,
        )

    # Diagnostic superclass comparisons.
    for j, (mode, color, name) in enumerate(
        zip(MODES, COLORS, NAMES)
    ):
        vals = [
            d.loc[
                (d["mode"] == mode)
                & (d["label"] == label),
                key,
            ].median()
            for label in CLASSES
        ]

        b.bar(
            np.arange(5) + (j - 1) * 0.24,
            vals,
            width=0.23,
            color=color,
            label=name,
        )

    b.set(
        xticks=np.arange(5),
        xticklabels=CLASSES,
        ylabel="Median " + unit,
    )

    if r == 0:
        b.set_title(
            "Diagnostic superclass",
            fontsize=10,
            fontweight="medium",
            pad=10,
        )

    if r == 0:
        b.legend(
            frameon=False,
            ncol=3,
            fontsize=7,
            loc="upper left",
        )

    b.set_ylim(0, b.get_ylim()[1] * 1.16)

    # Lead-specific distributions.
    for j, (mode, color) in enumerate(
        zip(MODES, COLORS)
    ):
        vals = [
            d.loc[
                (d["mode"] == mode)
                & (d["lead"] == lead),
                key,
            ].to_numpy()
            for lead in LEADS
        ]

        c.boxplot(
            vals,
            positions=(
                np.arange(3) + (j - 1) * 0.24
            ),
            widths=0.19,
            patch_artist=True,
            manage_ticks=False,
            showfliers=True,
            boxprops={
                "facecolor": color,
                "edgecolor": color,
                "linewidth": 0.8,
            },
            medianprops={
                "color": "#222222",
                "linewidth": 1,
            },
            whiskerprops={
                "color": color,
                "linewidth": 0.8,
            },
            capprops={
                "color": color,
                "linewidth": 0.8,
            },
            flierprops={
                "marker": ".",
                "markersize": 2,
                "markeredgecolor": color,
                "alpha": 0.6,
            },
        )

    c.set(
        xticks=np.arange(3),
        xticklabels=LEADS,
        ylabel=unit,
        yscale="log",
    )

    if r == 0:
        c.set_title(
            "ECG lead",
            fontsize=10,
            fontweight="medium",
            pad=10,
        )

    for j, panel in enumerate((a, b, c)):
        panel.text(
            -0.13, 1.07,
            chr(97 + r * 3 + j),
            transform=panel.transAxes,
            fontweight="bold",
            fontsize=12,
            va="bottom",
        )

        panel.tick_params(
            direction="out",
            length=3,
        )

    a.xaxis.set_minor_formatter(NullFormatter())
    c.yaxis.set_minor_formatter(NullFormatter())

# Report original fit-level median statistics.
speedup = summary.loc[
    summary["mode"] == "A2", "median_speedup"
].iloc[0]

base_rmse = summary.loc[
    summary["mode"] == "base", "median_rmse_uV"
].iloc[0]

a2_rmse = summary.loc[
    summary["mode"] == "A2", "median_rmse_uV"
].iloc[0]

axes[0, 0].text(
    0.97, 0.46,
    f"{speedup:.2f}×",
    transform=axes[0, 0].transAxes,
    ha="right",
    va="center",
    fontsize=17,
    fontweight="bold",
    color=COLORS[2],
)

axes[0, 0].text(
    0.97, 0.36,
    "Median paired speedup",
    transform=axes[0, 0].transAxes,
    ha="right",
    va="center",
    fontsize=7.5,
    color="#424B54",
)

axes[1, 1].text(
    0.98, 0.97,
    f"Overall median: {base_rmse:.3f} → {a2_rmse:.3f} µV",
    transform=axes[1, 1].transAxes,
    ha="right",
    va="top",
    fontsize=8,
    color=COLORS[2],
    fontweight="medium",
)

# Export the definitive figure.
for ext in ("pdf", "svg", "png"):
    path = OUT.with_suffix("." + ext)
    fig.savefig(
        path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.08,
    )
    print(f"Saved: {path}")

plt.close(fig)

print("\n=== VERIFIED ORIGINAL RESULTS ===")
print(
    summary[[
        "mode",
        "fits",
        "median_ms",
        "median_speedup",
        "median_rmse_uV",
    ]].to_string(index=False)
)

print("\nPASS: 150 matched fits per method.")
print("No fitting or training performed.")
