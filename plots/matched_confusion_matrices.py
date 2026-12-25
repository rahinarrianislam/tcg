"""Render verified confusion matrices for matched ECG models."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


ROOT = Path("results/matched_comparison")
ABLATION = Path("results/waveform_ablation")
STATISTICS = ROOT / "statistics"

OUTPUT = Path("plots/publication_confusion_matrices")
TABLES = STATISTICS / "confusion_matrices"

CLASSES = np.array(["CD", "HYP", "MI", "NORM", "STTC"])

MODELS = (
    "TCG_QRS_T",
    "GE_12SL_3lead",
    "Glasgow_3lead",
    "ECGDeli_3lead",
    "GE_12SL_all",
    "Glasgow_all",
    "ECGDeli_all",
)

DISPLAY_NAMES = {
    "TCG_QRS_T": "TCG (QRS + T)",
    "GE_12SL_3lead": "GE 12SL",
    "Glasgow_3lead": "Glasgow",
    "ECGDeli_3lead": "ECGDeli",
    "GE_12SL_all": "GE 12SL (all features)",
    "Glasgow_all": "Glasgow (all features)",
    "ECGDeli_all": "ECGDeli (all features)",
}

SEEDS = (42, 43, 44, 45, 46)

EXPECTED_ECGS = 2146
EXPECTED_PATIENTS = 1917
EXPECTED_SUPPORT = np.array([340, 139, 401, 928, 338])


# manuscript typography and vector font embedding
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial",
        "Helvetica",
        "DejaVu Sans",
    ],
    "mathtext.fontset": "dejavusans",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.linewidth": 0.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 600,
    "text.color": "#111111",
    "axes.labelcolor": "#111111",
    "xtick.color": "#111111",
    "ytick.color": "#111111",
})


# identical color mapping across all classifiers
CMAP = LinearSegmentedColormap.from_list(
    "academic_blues",
    [
        "#F7F9FC",
        "#E1EAF3",
        "#C3D5E8",
        "#9DBBD7",
        "#709BC2",
        "#477DA9",
        "#285D8B",
        "#153F68",
        "#082746",
    ],
    N=256,
)

NORM = Normalize(vmin=0, vmax=100)


def load_predictions():
    reference = None
    predictions = {}

    for model in MODELS:
        scores = []

        for seed in SEEDS:
            path = ROOT / f"{model}_seed{seed}.npz"

            # reuse QRS + T predictions if stored separately
            if model == "TCG_QRS_T" and not path.exists():
                path = ABLATION / f"qrs_t_seed{seed}.npz"

            if not path.is_file():
                raise FileNotFoundError(path)

            with np.load(path, allow_pickle=False) as z:
                key = "ecg_ids" if "ecg_ids" in z else "ecg_id"

                ids = z[key]
                patients = z["patient_id"]
                actual = z["actual"]
                classes = z["classes"]
                p = z["probabilities"]

            np.testing.assert_array_equal(classes, CLASSES)

            if ids.shape != (EXPECTED_ECGS,):
                raise ValueError(f"Unexpected ECG IDs in {path}")

            if patients.shape != ids.shape:
                raise ValueError(f"Unexpected patient IDs in {path}")

            if actual.shape != ids.shape:
                raise ValueError(f"Unexpected labels in {path}")

            if p.shape != (EXPECTED_ECGS, len(CLASSES)):
                raise ValueError(f"Unexpected scores in {path}")

            if np.unique(ids).size != len(ids):
                raise ValueError(f"Duplicate ECG IDs in {path}")

            if not np.isfinite(ids).all():
                raise ValueError(f"Invalid ECG IDs in {path}")

            if not np.isfinite(patients).all():
                raise ValueError(f"Invalid patient IDs in {path}")

            if not np.issubdtype(actual.dtype, np.integer):
                raise ValueError(f"Non-integer labels in {path}")

            if not np.isin(actual, np.arange(len(CLASSES))).all():
                raise ValueError(f"Invalid class index in {path}")

            if not np.isfinite(p).all():
                raise ValueError(f"Nonfinite probabilities in {path}")

            if not ((p >= 0) & (p <= 1)).all():
                raise ValueError(f"Invalid probabilities in {path}")

            np.testing.assert_allclose(
                p.sum(axis=1),
                1.0,
                atol=1e-6,
                rtol=0,
            )

            # align ECGs before averaging probabilities
            order = np.argsort(ids)

            ids = ids[order]
            patients = patients[order]
            actual = actual[order]
            p = p[order]

            if reference is None:
                reference = (ids, patients, actual)

            for observed, expected in zip(
                (ids, patients, actual),
                reference,
                strict=True,
            ):
                np.testing.assert_array_equal(
                    observed,
                    expected,
                )

            scores.append(p)

        predictions[model] = np.mean(scores, axis=0)

        print(
            f"Loaded {model} | {len(scores)} seeds",
            flush=True,
        )

    ids, patients, actual = reference

    np.testing.assert_equal(
        np.unique(patients).size,
        EXPECTED_PATIENTS,
    )

    np.testing.assert_array_equal(
        np.bincount(actual, minlength=len(CLASSES)),
        EXPECTED_SUPPORT,
    )

    return ids, patients, actual, predictions


def verify_cohort(ids, patients):
    metadata = pd.read_csv(
        "ptb-xl/1.0.3/ptbxl_database.csv",
        index_col="ecg_id",
        usecols=["ecg_id", "patient_id", "strat_fold"],
    )

    if not metadata.index.is_unique:
        raise ValueError("Duplicate ECG IDs in PTB-XL metadata.")

    subset = metadata.loc[ids]

    np.testing.assert_array_equal(
        subset.patient_id.to_numpy(),
        patients,
    )

    # Restrict these figures to the validation cohort used in the statistics tables.
    if not subset.strat_fold.eq(9).all():
        raise ValueError("Non-validation ECG found in predictions.")

    print(
        f"\nVerified Fold 9: {len(ids):,} ECGs | "
        f"{len(np.unique(patients)):,} patients"
    )


def calculate_matrix(y, p):
    pred = p.argmax(axis=1)
    labels = np.arange(len(CLASSES))

    cm = confusion_matrix(
        y,
        pred,
        labels=labels,
    )

    # normalize within each assigned reference class
    support = cm.sum(axis=1)

    np.testing.assert_array_equal(
        support,
        EXPECTED_SUPPORT,
    )

    percentages = 100 * cm / support[:, None]

    np.testing.assert_equal(
        cm.sum(),
        EXPECTED_ECGS,
    )

    np.testing.assert_allclose(
        percentages.sum(axis=1),
        100.0,
        atol=1e-10,
        rtol=0,
    )

    # independently verify normalization and diagonal metrics
    np.testing.assert_allclose(
        percentages / 100,
        confusion_matrix(
            y,
            pred,
            labels=labels,
            normalize="true",
        ),
        atol=1e-12,
        rtol=0,
    )

    np.testing.assert_allclose(
        np.trace(cm) / cm.sum(),
        accuracy_score(y, pred),
        atol=1e-12,
        rtol=0,
    )

    np.testing.assert_allclose(
        np.diag(percentages).mean() / 100,
        balanced_accuracy_score(y, pred),
        atol=1e-12,
        rtol=0,
    )

    return cm, percentages


def verify_metrics(y, predictions):
    path = STATISTICS / "ensemble_metrics.csv"

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing previous ensemble metrics: {path}"
        )

    # Treat the previous metrics as a cross-check on the plotted counts.
    previous = pd.read_csv(path, index_col="model")

    if not previous.index.is_unique:
        raise ValueError("Duplicate model names in ensemble metrics.")

    binary = np.eye(len(CLASSES))[y]

    for model, p in predictions.items():
        pred = p.argmax(axis=1)

        observed = {
            "macro_auroc": roc_auc_score(
                y,
                p,
                multi_class="ovr",
                average="macro",
            ),
            "macro_ap": average_precision_score(
                binary,
                p,
                average="macro",
            ),
            "macro_f1": f1_score(
                y,
                pred,
                average="macro",
                zero_division=0,
            ),
            "balanced_acc": balanced_accuracy_score(y, pred),
            "accuracy": accuracy_score(y, pred),
        }

        for metric, value in observed.items():
            np.testing.assert_allclose(
                value,
                previous.loc[model, metric],
                atol=1e-10,
                rtol=1e-10,
                err_msg=f"{model} | {metric} mismatch",
            )

    print("All ensemble metrics verified against previous results.")


def save_tables(model, cm, percentages):
    for name, values in (
        ("counts", cm),
        ("row_percent", percentages),
    ):
        table = pd.DataFrame(
            values,
            index=CLASSES,
            columns=CLASSES,
        )

        table.index.name = "reference_class"
        table.columns.name = "predicted_class"

        table.to_csv(
            TABLES / f"{model}_{name}.csv",
            float_format="%.8f",
        )


def annotation_color(value):
    # maximize contrast against each cell background
    rgb = np.asarray(CMAP(NORM(value))[:3])

    # Convert display colors to linear light before calculating text contrast.
    linear = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )

    luminance = linear @ np.array([
        0.2126,
        0.7152,
        0.0722,
    ])

    white = 1.05 / (luminance + 0.05)
    black = (luminance + 0.05) / 0.05

    return "white" if white > black else "black"


def draw_matrix(
    ax,
    model,
    cm,
    percentages,
    panel=None,
    show_reference=True,
    show_prediction=True,
    show_counts=False,
):
    n = len(CLASSES)

    # render cells as vector polygons
    edges = np.arange(n + 1)

    image = ax.pcolormesh(
        edges,
        edges,
        percentages,
        cmap=CMAP,
        norm=NORM,
        shading="flat",
        edgecolors="white",
        linewidth=0.65,
        rasterized=False,
    )

    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")

    # Place each class label at the center of its matrix cell.
    positions = np.arange(n) + 0.5

    ax.set_xticks(positions)
    ax.set_yticks(positions)

    if show_prediction:
        ax.set_xticklabels(CLASSES)
    else:
        ax.set_xticklabels([])

    if show_reference:
        ax.set_yticklabels(CLASSES)
    else:
        ax.set_yticklabels([])

    ax.tick_params(
        axis="both",
        which="both",
        length=0,
        pad=4,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title(
        DISPLAY_NAMES[model],
        fontsize=11,
        fontweight="normal",
        pad=8,
    )

    if panel is not None:
        ax.text(
            -0.015,
            1.045,
            f"({panel})",
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            ha="left",
            va="bottom",
            clip_on=False,
        )

    for i in range(n):
        for j in range(n):
            value = percentages[i, j]

            if show_counts:
                text = f"{cm[i, j]}\n({value:.1f}%)"
            else:
                text = f"{value:.1f}"

            ax.text(
                j + 0.5,
                i + 0.5,
                text,
                ha="center",
                va="center",
                fontsize=9 if not show_counts else 8,
                fontweight="bold" if i == j else "normal",
                color=annotation_color(value),
                linespacing=1.25,
            )

    return image


def add_colorbar(fig, image, bounds):
    cax = fig.add_axes(bounds)

    bar = fig.colorbar(
        image,
        cax=cax,
        orientation="horizontal",
    )

    bar.set_ticks([0, 20, 40, 60, 80, 100])

    bar.ax.xaxis.set_major_formatter(
        PercentFormatter(xmax=100, decimals=0)
    )

    bar.ax.tick_params(
        labelsize=8,
        length=2.5,
        width=0.5,
        pad=3,
    )

    bar.outline.set_visible(False)

    bar.set_label(
        "Percentage of reference class",
        fontsize=9,
        labelpad=4,
    )


def save_figure(fig, name):
    for extension in ("pdf", "svg", "png"):
        fig.savefig(
            OUTPUT / f"{name}.{extension}",
            dpi=600,
            facecolor="white",
            transparent=False,
        )

    plt.close(fig)

    print(f"Saved {name}", flush=True)


def individual(model, matrices):
    cm, percentages = matrices[model]

    fig = plt.figure(figsize=(4.4, 4.8))

    ax = fig.add_axes([
        0.20,
        0.24,
        0.74,
        0.68,
    ])

    image = draw_matrix(
        ax,
        model,
        cm,
        percentages,
        show_counts=True,
    )

    ax.set_xlabel(
        "Predicted class",
        fontsize=10,
        labelpad=7,
    )

    ax.set_ylabel(
        "Reference class",
        fontsize=10,
        labelpad=7,
    )

    add_colorbar(
        fig,
        image,
        [0.27, 0.105, 0.60, 0.018],
    )

    save_figure(fig, model)


def combined(models, matrices, name):
    if len(models) != 4:
        raise ValueError("Expected four models per figure.")

    # approximately 183 mm wide at manuscript scale
    fig = plt.figure(figsize=(7.2, 7.6))

    grid = fig.add_gridspec(
        nrows=2,
        ncols=2,
        left=0.135,
        right=0.975,
        top=0.945,
        bottom=0.185,
        wspace=0.105,
        hspace=0.17,
    )

    # Keep the panel order fixed across lead configurations.
    for i, model in enumerate(models):
        row, col = divmod(i, 2)

        ax = fig.add_subplot(grid[row, col])

        cm, percentages = matrices[model]

        image = draw_matrix(
            ax,
            model,
            cm,
            percentages,
            panel=chr(97 + i),
            show_reference=(col == 0),
            show_prediction=(row == 1),
        )

    # shared axis labels reduce repeated typography
    fig.text(
        0.032,
        0.565,
        "Reference class",
        rotation=90,
        ha="center",
        va="center",
        fontsize=11,
    )

    fig.text(
        0.555,
        0.133,
        "Predicted class",
        ha="center",
        va="center",
        fontsize=11,
    )

    add_colorbar(
        fig,
        image,
        [0.285, 0.078, 0.54, 0.012],
    )

    save_figure(fig, name)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    ids, patients, y, predictions = load_predictions()

    verify_cohort(ids, patients)
    verify_metrics(y, predictions)

    matrices = {}

    for model, p in predictions.items():
        cm, percentages = calculate_matrix(y, p)

        matrices[model] = (cm, percentages)

        print(f"\n=== {model} ===")

        print(
            pd.DataFrame(
                cm,
                index=CLASSES,
                columns=CLASSES,
            ).to_string()
        )

        print(
            f"Accuracy: {np.trace(cm) / cm.sum():.2%}"
        )

        print(
            f"Balanced accuracy: "
            f"{np.diag(percentages).mean():.2f}%"
        )

    print("\nAll seven confusion matrices verified.")

    for model in MODELS:
        cm, percentages = matrices[model]

        save_tables(model, cm, percentages)
        individual(model, matrices)

    combined(
        (
            "TCG_QRS_T",
            "GE_12SL_3lead",
            "Glasgow_3lead",
            "ECGDeli_3lead",
        ),
        matrices,
        "three_lead_comparison",
    )

    # retain TCG as the reference in both figures
    combined(
        (
            "TCG_QRS_T",
            "GE_12SL_all",
            "Glasgow_all",
            "ECGDeli_all",
        ),
        matrices,
        "full_feature_comparison",
    )

    print(f"\nFigures saved in {OUTPUT}")
    print(f"CSV matrices saved in {TABLES}")
    print("\nDONE")


if __name__ == "__main__":
    main()