"""Generate advanced research figures from experimental results."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "plots" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

BLUE = "#0072B2"
TEAL = "#009E73"
ORANGE = "#D55E00"
GRAY = "#64748B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def read(experiment, filename):
    paths = sorted((RESULTS / experiment).rglob(filename))
    if len(paths) != 1:
        raise ValueError(f"{experiment}/{filename}: {len(paths)} matches")
    return pd.read_csv(paths[0])


def save(fig, name):
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(OUTPUT / f"{name}.{ext}", facecolor="white")
    plt.close(fig)
    print(f"SAVED | {name}")


# Paired statistical comparisons with adjusted confidence intervals.
def forest(experiment, filename, reference):
    d = read(experiment, filename)
    d = d[d["metric"].str.lower().eq("macro_auroc")].copy()

    d["label"] = (
        d["candidate"].astype(str)
        + " vs "
        + d[reference].astype(str)
    )

    d = d.dropna(subset=[
        "difference", "adjusted_lower", "adjusted_upper"
    ]).sort_values("difference")

    if d.empty:
        print(f"SKIPPED | {experiment}: no macro-AUROC comparisons")
        return

    fig, ax = plt.subplots(
        figsize=(11, max(4, len(d) * 0.45 + 1.5))
    )

    for i, (_, r) in enumerate(d.iterrows()):
        lo = r["adjusted_lower"]
        hi = r["adjusted_upper"]
        color = TEAL if lo > 0 else ORANGE if hi < 0 else GRAY

        ax.hlines(i, lo, hi, color=color, linewidth=2)
        ax.scatter(r["difference"], i, color=color, s=42, zorder=3)

    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(d)), d["label"])
    ax.set_xlabel("Paired difference in macro-AUROC")
    ax.set_title("Paired comparisons with adjusted confidence intervals")
    ax.grid(axis="x", alpha=0.15)

    save(fig, f"{experiment}_forest")


# Physiological landmark timing accuracy.
def physiology():
    d = read("ludb_physiology_v1", "landmark_summary.csv")

    labels = d["wave"] + " " + d["landmark"]
    y = np.arange(len(d))

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hlines(
        y, d["median_absolute_ms"],
        d["p95_absolute_ms"],
        color=GRAY, linewidth=2
    )

    ax.scatter(
        d["median_absolute_ms"], y,
        color=BLUE, s=55, label="Median absolute error"
    )

    ax.scatter(
        d["p95_absolute_ms"], y,
        color=ORANGE, marker="|", s=150,
        label="95th percentile"
    )

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Absolute timing error (ms)")
    ax.set_title("Physiological landmark validation — LUDB")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.15)

    save(fig, "physiological_landmark_validation")

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (col, label, color) in enumerate([
        ("within_10ms_pct", "Within 10 ms", BLUE),
        ("within_20ms_pct", "Within 20 ms", TEAL),
        ("within_40ms_pct", "Within 40 ms", GRAY),
    ]):
        ax.barh(
            y + (i - 1) * 0.23,
            d[col], height=0.22,
            label=label, color=color
        )

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Landmarks within tolerance (%)")
    ax.set_title("Physiological timing agreement")
    ax.legend(frameon=False)

    save(fig, "physiological_timing_agreement")


# Decoder conditioning and numerical rank.
def geometry():
    d = read("geometry_v1", "X34.csv")

    values = d["condition"].to_numpy(dtype=float)
    finite = values[np.isfinite(values) & (values > 0)]

    if len(finite):
        fig, ax = plt.subplots(figsize=(9, 5))

        ax.hist(
            np.log10(finite),
            bins=40, color=BLUE,
            edgecolor="white"
        )

        ax.axvline(
            np.median(np.log10(finite)),
            color=ORANGE, linestyle="--",
            label="Median"
        )

        ax.set_xlabel("log10 Jacobian condition number")
        ax.set_ylabel("Observations")
        ax.set_title("Decoder Jacobian conditioning")
        ax.legend(frameon=False)

        save(fig, "decoder_jacobian_conditioning")

    print(f"Conditioning: {len(finite)}/{len(values)} finite positive values")

    ranks = d["rank"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(ranks.index.astype(str), ranks.values, color=TEAL)
    ax.set_xlabel("Numerical Jacobian rank")
    ax.set_ylabel("Observations")
    ax.set_title("Decoder numerical rank distribution")

    save(fig, "decoder_rank_distribution")


# Learned morphology coefficients across transformer heads.
def attention():
    d = read(
        "analytical_transformer_v1",
        "attention_coefficients.csv"
    )

    for method, g in d.groupby("method"):
        matrix = g.pivot_table(
            index="seed",
            columns="head",
            values="morphology_coefficient",
            aggfunc="mean"
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        im = ax.imshow(
            matrix.values,
            cmap="viridis",
            aspect="auto"
        )

        ax.set_xticks(
            range(len(matrix.columns)), matrix.columns
        )

        ax.set_yticks(
            range(len(matrix.index)), matrix.index
        )

        ax.set_xlabel("Attention head")
        ax.set_ylabel("Training seed")
        ax.set_title(f"{method}: learned morphology coefficients")

        fig.colorbar(
            im, ax=ax,
            label="Morphology coefficient"
        )

        save(fig, f"transformer_morphology_{method}")


# Compare representation strategies without mixing decision rules.
def representation():
    d = read(
        "representation_multilabel_v1",
        "ensemble_results.csv"
    )

    for rule, g in d.groupby("rule"):
        matrix = g.pivot_table(
            index="view",
            columns="strategy",
            values="macro_AUROC",
            aggfunc="mean"
        )

        fig, ax = plt.subplots(figsize=(10, 6))

        im = ax.imshow(
            matrix.values,
            cmap="Blues",
            vmin=0.5, vmax=1,
            aspect="auto"
        )

        ax.set_xticks(
            range(len(matrix.columns)),
            matrix.columns,
            rotation=30, ha="right"
        )

        ax.set_yticks(
            range(len(matrix.index)), matrix.index
        )

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix.iloc[i, j]

                if np.isfinite(value):
                    ax.text(
                        j, i, f"{value:.3f}",
                        ha="center", va="center",
                        color="white" if value > 0.82 else "black"
                    )

        ax.set_title(f"Representation comparison — {rule}")
        fig.colorbar(im, ax=ax, label="Macro-AUROC")

        save(fig, f"representation_heatmap_{rule}")


tasks = [
    ("Information preservation statistics", lambda: forest(
        "information_preservation_v1",
        "paired_comparisons.csv", "comparator"
    )),
    ("Matched waveform statistics", lambda: forest(
        "matched_waveform_v1",
        "paired_comparisons.csv", "comparator"
    )),
    ("Matched commercial statistics", lambda: forest(
        "matched_multilabel_v1",
        "paired_comparisons.csv", "competitor"
    )),
    ("Physiological validation", physiology),
    ("Decoder geometry", geometry),
    ("Transformer coefficients", attention),
    ("Representation comparison", representation),
]

for name, task in tasks:
    try:
        task()
    except Exception as exc:
        print(f"FAILED | {name}: {exc}")

print("\n=== ADVANCED FIGURES COMPLETE ===")
print(f"Total unique figures: {len(list(OUTPUT.glob('*.svg')))}")
print(f"Output: {OUTPUT}")
