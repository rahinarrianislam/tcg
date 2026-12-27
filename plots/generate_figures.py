"""Generate figures summarizing TCG experiments."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "plots" / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 15,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

COLORS = ["#0072B2", "#009E73", "#E69F00",
          "#D55E00", "#64748B"]

def plot(experiment, filename, label, metric, title, unit):
    # Require an unambiguous experiment result before constructing a figure.
    paths = sorted((RESULTS / experiment).rglob(filename))

    if len(paths) != 1:
        print(f"SKIPPED | {experiment}/{filename}: "
              f"{len(paths)} matching files")
        return

    df = pd.read_csv(paths[0])

    if label not in df or metric not in df:
        print(f"SKIPPED | {experiment}/{metric}")
        print(f"Available columns: {list(df.columns)}")
        return

    df = df.dropna(subset=[metric])

    if df.empty:
        return

    fig, ax = plt.subplots(
        figsize=(10, max(4, len(df) * 0.45 + 1))
    )

    labels = df[label].astype(str).str.replace("_", " ")
    values = df[metric].astype(float)

    bars = ax.barh(
        labels, values,
        color=[COLORS[i % len(COLORS)] for i in range(len(df))],
        height=0.65
    )

    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontweight="bold", pad=18)
    ax.set_xlabel(unit)
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    ax.margins(x=0.18)
    ax.bar_label(bars, fmt="%.4g", padding=5)

    fig.tight_layout()

    name = f"{experiment}_{metric}"

    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUTPUT / f"{name}.{ext}", facecolor="white")

    plt.close(fig)
    print(f"SAVED | {name}")


tasks = [
    (
        "information_preservation_v1",
        "overall_results.csv", "model", "macro_AUROC",
        "Diagnostic Information Preservation", "Macro-AUROC"
    ),
    (
        "information_preservation_v1",
        "overall_results.csv", "model", "macro_AP",
        "Diagnostic Average Precision", "Macro-AP"
    ),
    (
        "information_preservation_v1",
        "overall_results.csv", "model", "macro_F1",
        "Diagnostic F1 Performance", "Macro-F1"
    ),
    (
        "extraction_compression_v1",
        "speed_summary.csv", "mode", "median_ms",
        "TCG Extraction Runtime", "Median runtime (ms)"
    ),
    (
        "extraction_compression_v1",
        "speed_summary.csv", "mode", "median_speedup",
        "TCG Extraction Speedup", "Speedup (×)"
    ),
    (
        "extraction_compression_v1",
        "speed_summary.csv", "mode", "median_rmse_uV",
        "Reconstruction Fidelity After Optimization", "RMSE (µV)"
    ),
    (
        "extraction_compression_v1",
        "compression_summary.csv", "dtype", "window_to_parameters",
        "TCG Parameter Compression", "Compression ratio (×)"
    ),
    (
        "extraction_compression_v1",
        "compression_summary.csv", "dtype", "median_quant_uV",
        "Parameter Quantization Error", "Error (µV)"
    ),
    (
        "extraction_compression_v1",
        "compression_summary.csv", "dtype", "archive_savings_pct",
        "Parameter Archive Savings", "Storage savings (%)"
    ),
    (
        "tcg12_pilot_v1",
        "lead_quality.csv", "lead", "median_rmse_uV",
        "Twelve-Lead Reconstruction Fidelity", "RMSE (µV)"
    ),
    (
        "tcg12_pilot_v1",
        "lead_quality.csv", "lead", "median_correlation",
        "Twelve-Lead Waveform Correlation", "Correlation"
    ),
]

for experiment in [
    "matched_waveform_v1",
    "analytical_replication_v1",
    "analytical_transformer_v1",
    "representation_multilabel_v1",
    "matched_multilabel_v1",
]:
    paths = sorted(
        (RESULTS / experiment).rglob("ensemble_results.csv")
    )

    if len(paths) != 1:
        continue

    columns = pd.read_csv(paths[0], nrows=0).columns

    label = next(
        (c for c in ["model", "method", "variant", "condition"]
         if c in columns),
        None
    )

    if label is None:
        print(f"SKIPPED | {experiment}: {list(columns)}")
        continue

    for metric in ["macro_AUROC", "macro_AP", "macro_F1"]:
        tasks.append((
            experiment, "ensemble_results.csv", label, metric,
            experiment.replace("_v1", "").replace("_", " ").title(),
            metric.replace("_", " ")
        ))

for task in tasks:
    try:
        plot(*task)
    except Exception as exc:
        print(f"FAILED | {task[0]}/{task[3]}: {exc}")

print("\n=== FIGURE GENERATION COMPLETE ===")
print(f"PNG figures: {len(list(OUTPUT.glob('*.png')))}")
print(f"SVG figures: {len(list(OUTPUT.glob('*.svg')))}")
print(f"PDF figures: {len(list(OUTPUT.glob('*.pdf')))}")
print(f"Output: {OUTPUT}")
