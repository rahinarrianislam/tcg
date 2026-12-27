"""Generate consolidated ECG classification figures."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "plots" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]

COLORS = {
    "CD": "#0072B2",
    "HYP": "#E69F00",
    "MI": "#D55E00",
    "NORM": "#64748B",
    "STTC": "#009E73",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def save(fig, name):
    for ext in ("png", "svg", "pdf"):
        fig.savefig(
            OUTPUT / f"{name}.{ext}",
            facecolor="white"
        )

    plt.close(fig)
    print(f"SAVED | {name}")


def load_model(name):
    paths = list(
        (RESULTS / "matched_multilabel_v1")
        .rglob(f"{name}_ensemble.npz")
    )

    if len(paths) != 1:
        raise ValueError(f"{name}: {len(paths)} matching archives")

    with np.load(paths[0], allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}

    assert list(data["classes"]) == CLASSES
    assert data["actual"].shape == data["probabilities"].shape
    assert data["eligible"].shape == data["actual"].shape
    assert len(np.unique(data["ecg_id"])) == len(data["ecg_id"])

    return data


# Class-specific ROC and precision-recall curves.
def diagnostic_curves():
    d = load_model("TCG_QRS_T")

    fig_roc, ax_roc = plt.subplots(figsize=(8, 7))
    fig_pr, ax_pr = plt.subplots(figsize=(8, 7))

    aucs = []
    aps = []

    for i, name in enumerate(CLASSES):
        mask = d["eligible"][:, i]

        y = d["actual"][mask, i]
        p = d["probabilities"][mask, i]

        assert np.isin(y, [0, 1]).all()
        assert np.isfinite(p).all()
        assert len(np.unique(y)) == 2

        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)

        auc = roc_auc_score(y, p)
        ap = average_precision_score(y, p)

        aucs.append(auc)
        aps.append(ap)

        ax_roc.plot(
            fpr, tpr,
            color=COLORS[name],
            linewidth=2.2,
            label=f"{name} (AUC = {auc:.3f})"
        )

        ax_pr.plot(
            recall, precision,
            color=COLORS[name],
            linewidth=2.2,
            label=f"{name} (AP = {ap:.3f})"
        )

        ax_pr.axhline(
            y.mean(),
            color=COLORS[name],
            linestyle=":",
            alpha=0.45
        )

        print(
            f"{name} | n={len(y)} | "
            f"AUROC={auc:.4f} | AP={ap:.4f}"
        )

    ax_roc.plot(
        [0, 1], [0, 1],
        "--", color="gray", alpha=0.6
    )

    ax_roc.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title=f"TCG QRS–T ROC curves\nMacro-AUROC = {np.mean(aucs):.4f}",
        xlim=(0, 1),
        ylim=(0, 1.02)
    )

    ax_pr.set(
        xlabel="Recall",
        ylabel="Precision",
        title=f"TCG QRS–T precision–recall\nMacro-AP = {np.mean(aps):.4f}",
        xlim=(0, 1),
        ylim=(0, 1.02)
    )

    for ax in (ax_roc, ax_pr):
        ax.grid(alpha=0.15)
        ax.legend(frameon=False, loc="lower right")

    save(fig_roc, "tcg_classwise_roc")
    save(fig_pr, "tcg_classwise_precision_recall")


# Matched macro-average ROC comparison.
def commercial_comparison():
    models = {
        "TCG_QRS_T": "TCG QRS–T",
        "ECGDeli_3lead": "ECGDeli (3 leads)",
        "GE_12SL_3lead": "GE 12SL (3 leads)",
        "Glasgow_3lead": "Glasgow (3 leads)",
    }

    datasets = {m: load_model(m) for m in models}
    ref = datasets["TCG_QRS_T"]

    common = ref["eligible"].copy()

    for name, d in datasets.items():
        assert np.array_equal(
            ref["ecg_id"], d["ecg_id"]
        ), f"ECG alignment mismatch: {name}"

        common &= d["eligible"]

    for name, d in datasets.items():
        assert np.array_equal(
            ref["actual"][common],
            d["actual"][common]
        ), f"Target mismatch: {name}"

    grid = np.linspace(0, 1, 1001)
    fig, ax = plt.subplots(figsize=(9, 7))

    for name, label in models.items():
        d = datasets[name]
        curves = []
        aucs = []

        for i in range(len(CLASSES)):
            mask = common[:, i]

            y = d["actual"][mask, i]
            p = d["probabilities"][mask, i]

            assert np.isin(y, [0, 1]).all()
            assert np.isfinite(p).all()
            assert len(np.unique(y)) == 2

            fpr, tpr, _ = roc_curve(y, p)

            curves.append(np.interp(grid, fpr, tpr))
            aucs.append(roc_auc_score(y, p))

        mean_tpr = np.mean(curves, axis=0)

        ax.plot(
            grid, mean_tpr,
            linewidth=3 if name == "TCG_QRS_T" else 1.8,
            label=f"{label} ({np.mean(aucs):.3f})"
        )

        print(f"{label} | Macro-AUROC={np.mean(aucs):.4f}")

    ax.plot([0, 1], [0, 1], "--", color="gray")

    ax.set(
        xlabel="False positive rate",
        ylabel="Macro-average true positive rate",
        title="Matched three-lead feature comparison",
        xlim=(0, 1),
        ylim=(0, 1.02)
    )

    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.15)

    save(fig, "matched_three_lead_roc")


# Select a representative validation ECG by median reconstruction RMSE.
def reconstruction():
    path = ROOT / "paired_median_ii_v1_v5_ids_v3.npz"

    with np.load(path, allow_pickle=False) as d:
        x = d["x"]
        ids = d["ecg_id"]
        train = d["train"]
        leads = d["leads"]

    assert x.shape[1:] == (2, 3, 288)
    assert list(leads) == ["II", "V1", "V5"]

    validation = np.flatnonzero(~train)

    rmse = np.sqrt(
        np.mean(
            (x[validation, 0] - x[validation, 1]) ** 2,
            axis=(1, 2)
        )
    )

    valid = np.isfinite(rmse)
    validation = validation[valid]
    rmse = rmse[valid]

    idx = validation[
        np.argmin(np.abs(rmse - np.median(rmse)))
    ]

    measured = x[idx, 0]
    reconstructed = x[idx, 1]
    residual = measured - reconstructed

    samples = np.arange(x.shape[-1])

    fig, axes = plt.subplots(
        3, 2,
        figsize=(13, 8),
        sharex=True,
        gridspec_kw={"width_ratios": [2, 1]}
    )

    for i, lead in enumerate(leads):
        ax = axes[i, 0]

        ax.plot(
            samples, measured[i],
            color="#263238",
            linewidth=1.8,
            label="Measured"
        )

        ax.plot(
            samples, reconstructed[i],
            color="#D55E00",
            linestyle="--",
            linewidth=1.6,
            label="TCG reconstruction"
        )

        ax.set_ylabel(f"{lead}\nAmplitude")
        ax.grid(alpha=0.15)

        error = np.sqrt(np.mean(residual[i] ** 2))

        ax = axes[i, 1]
        ax.plot(
            samples, residual[i],
            color="#0072B2",
            linewidth=1.3
        )

        ax.axhline(0, color="gray", linewidth=0.7)
        ax.set_title(f"RMSE = {error:.5f}", fontsize=11)
        ax.grid(alpha=0.15)

    axes[0, 0].legend(frameon=False)
    axes[-1, 0].set_xlabel("Sample index")
    axes[-1, 1].set_xlabel("Sample index")

    fig.suptitle(
        f"TCG reconstruction and residuals — ECG {ids[idx]}\n"
        "Validation example selected by median reconstruction RMSE",
        fontsize=15,
        fontweight="bold"
    )

    fig.tight_layout()
    save(fig, "tcg_waveform_reconstruction_residuals")

    print(f"Representative ECG: {ids[idx]}")


for task in [
    diagnostic_curves,
    commercial_comparison,
    reconstruction
]:
    try:
        task()
    except Exception as exc:
        print(f"FAILED | {task.__name__}: {exc}")

print("\n=== FINAL FIGURES COMPLETE ===")
print(f"Total unique figures: {len(list(OUTPUT.glob('*.svg')))}")
print(f"Output: {OUTPUT}")
