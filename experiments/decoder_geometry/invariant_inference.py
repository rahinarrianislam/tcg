"""Evaluate symmetry-invariant TCG Transformer inference."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

from pathlib import Path
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd

from scipy.special import expit, ndtr

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)

from experiments.decoder_geometry.geometry import read, T
from experiments.decoder_geometry.model import (
    prepare,
    run,
    tokens,
)
from experiments.commercial.train_multilabel_tcg import (
    load_cohort,
    load_targets,
)


SOURCE = Path("results/geometry_v1/b276069d8419961c1845")

OUTPUT = (
    Path("results/invariant_inference_v1")
    / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")
MODELS = ("control", "AC8", "AC9")
SEEDS = tuple(range(42, 47))
GROUP = tuple(range(8))

TOL = 1e-10


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def transform(a, code):
    # Each bit selects one independently swappable lead.
    result = a.copy()
    wave = result[:, 6:9, :6]

    swapped = wave[:, :, [3, 4, 5, 0, 1, 2]].copy()
    swapped[:, :, [0, 3]] *= -1

    valid = (
        (np.abs(swapped[:, :, 0]) <= 6 + 1e-10)
        & (np.abs(swapped[:, :, 3]) <= 6 + 1e-10)
        & (swapped[:, :, 1] >= 110 - 1e-10)
        & (swapped[:, :, 1] <= 460 + 1e-10)
        & (swapped[:, :, 4] >= 110 - 1e-10)
        & (swapped[:, :, 4] <= 460 + 1e-10)
        & (swapped[:, :, 2] >= 5 - 1e-10)
        & (swapped[:, :, 2] <= 120 + 1e-10)
        & (swapped[:, :, 5] >= 5 - 1e-10)
        & (swapped[:, :, 5] <= 150 + 1e-10)
    )

    selected = (code & np.array([1, 2, 4])) != 0
    mask = valid & selected[None, :]

    wave[mask] = swapped[mask]

    return result


def decode_t(a):
    # Independently reconstruct both signed T-wave components.
    p = a[:, 6:9, :6]

    positive = (
        p[:, :, 0, None]
        * ndtr(
            (p[:, :, 1, None] - T)
            / p[:, :, 2, None]
        )
    )

    negative = (
        p[:, :, 3, None]
        * ndtr(
            (p[:, :, 4, None] - T)
            / p[:, :, 5, None]
        )
    )

    return positive - negative


def verify_symmetry(a):
    original = decode_t(a)
    maximum_error = 0.0

    for code in GROUP:
        transformed = transform(a, code)

        reconstructed = decode_t(transformed)
        error = np.max(np.abs(original - reconstructed))

        maximum_error = max(maximum_error, error)

        np.testing.assert_allclose(
            original,
            reconstructed,
            atol=1e-11,
            rtol=0,
        )

        # Every valid group operation must be reversible.
        np.testing.assert_array_equal(
            transform(transformed, code),
            a,
        )

        # Independent lead swaps compose by bitwise XOR.
        for other in GROUP:
            np.testing.assert_array_equal(
                transform(transformed, other),
                transform(a, code ^ other),
            )

    return maximum_error


def load_models(name):
    models = []

    for seed in SEEDS:
        path = SOURCE / f"{name}_{seed}.npz"

        with np.load(path, allow_pickle=False) as z:
            parameters = [
                z[f"arr_{j}"].copy()
                for j in range(8)
            ]

        require(
            all(np.isfinite(p).all() for p in parameters),
            f"Nonfinite parameters: {path}",
        )

        models.append(parameters)

    return models


def predict(a, models, encode, geometric):
    x, bias = encode(a, geometric)

    values = np.stack([
        expit(run(parameters, x, bias)[0])
        for parameters in models
    ])

    require(np.isfinite(values).all(), "Nonfinite prediction")

    return values.mean(axis=0)


def orbit_predictions(a, models, encode, geometric):
    return np.stack([
        predict(
            transform(a, code),
            models,
            encode,
            geometric,
        )
        for code in GROUP
    ])


def invariant_mean(predictions):
    # Sorting fixes floating-point summation order.
    return np.sort(predictions, axis=0).mean(axis=0)


def evaluate(y, eligible, probabilities):
    rows = []

    for j, label in enumerate(CLASSES):
        mask = eligible[:, j]

        actual = y[mask, j]
        score = probabilities[mask, j]

        require(
            np.unique(actual).size == 2,
            f"Missing class: {label}",
        )

        rows.append({
            "class": label,
            "eligible": int(mask.sum()),
            "positive": int(actual.sum()),
            "AUROC": roc_auc_score(actual, score),
            "AP": average_precision_score(actual, score),
            "Brier": brier_score_loss(actual, score),
            "F1": f1_score(
                actual,
                score >= 0.5,
                zero_division=0,
            ),
        })

    table = pd.DataFrame(rows)

    overall = {
        f"macro_{metric}": table[metric].mean()
        for metric in ("AUROC", "AP", "Brier", "F1")
    }

    return table, overall


def main():
    start = perf_counter()

    print("=== AC12 EXACT INVARIANT INFERENCE ===")

    require(
        (SOURCE / "DONE.txt").is_file(),
        "Geometry experiment incomplete.",
    )

    OUTPUT.mkdir(parents=True, exist_ok=False)

    cohort, folds = load_cohort()
    targets, eligible = load_targets(cohort, folds)

    validation = folds == 9

    ids = cohort.ecg_id.to_numpy()
    patients = cohort.patient_id.to_numpy()

    require(len(ids) == 19228, "Unexpected cohort")
    require(validation.sum() == 2146, "Unexpected validation")
    require((folds <= 9).all(), "Unexpected test fold")

    with np.load(
        SOURCE / "validation.npz",
        allow_pickle=False,
    ) as z:
        saved = z["predictions"].copy()

        np.testing.assert_array_equal(
            z["ecg_id"], ids[validation]
        )
        np.testing.assert_array_equal(
            z["patient_id"], patients[validation]
        )
        np.testing.assert_array_equal(
            z["classes"], CLASSES
        )
        np.testing.assert_array_equal(
            z["y"], targets[validation]
        )
        np.testing.assert_array_equal(
            z["eligible"], eligible[validation]
        )

    require(
        saved.shape == (3, 2146, 5),
        "Unexpected prediction shape",
    )

    print("PASS | Cohort and labels verified")

    # Reproduce the exact original Transformer tokenization.
    features = []

    for i, ecg_id in enumerate(ids):
        path = Path(f"tcg_tensor_{ecg_id}.npz")

        with np.load(path, allow_pickle=False) as z:
            require(
                int(z["ecg_id"].item()) == int(ecg_id),
                f"ECG mismatch: {path}",
            )

            features.append(tokens(read(z)))

        if (i + 1) % 2000 == 0:
            print(
                f"Prepared {i + 1}/{len(ids)}",
                flush=True,
            )

    features = np.asarray(features)

    require(
        features.shape == (19228, 9, 66),
        "Unexpected token dimensions",
    )

    require(
        np.isfinite(features).all(),
        "Nonfinite token values",
    )

    encode = prepare(features, folds <= 7)

    a = features[validation].copy()
    y = targets[validation]
    e = eligible[validation].astype(bool)

    del features

    print("\n=== MATHEMATICAL VERIFICATION ===")

    maximum_error = verify_symmetry(a)

    print("PASS | Waveform equivalence")
    print("PASS | Involution")
    print("PASS | Group composition")
    print("Maximum waveform error (mV):", maximum_error)

    changed = np.any(
        transform(a, 7)[:, 6:9, :6]
        != a[:, 6:9, :6],
        axis=2,
    )

    orbit_size = 2 ** changed.sum(axis=1)

    print("\n=== EQUIVALENT CONFIGURATIONS ===")

    for size in (1, 2, 4, 8):
        print(
            f"{size} configurations: "
            f"{int((orbit_size == size).sum())} ECGs"
        )

    overall_rows = []
    class_rows = []
    stability_rows = []
    arrays = {}

    for index, name in enumerate(MODELS):
        print(f"\n=== {name} ===", flush=True)

        models = load_models(name)
        geometric = index != 0

        orbit = orbit_predictions(
            a,
            models,
            encode,
            geometric,
        )

        original = orbit[0]
        corrected = invariant_mean(orbit)

        np.testing.assert_allclose(
            original,
            saved[index],
            rtol=1e-9,
            atol=1e-10,
        )

        print("PASS | Original predictions reproduced")

        # Recompute the full orbit from a transformed input.
        alternate = orbit_predictions(
            transform(a, 7),
            models,
            encode,
            geometric,
        )

        corrected_alternate = invariant_mean(alternate)

        invariant_error = float(
            np.max(np.abs(corrected - corrected_alternate))
        )

        require(
            invariant_error < TOL,
            f"Invariance failure: {invariant_error}",
        )

        before = (
            (original >= 0.5)
            != (orbit[7] >= 0.5)
        )

        after = (
            (corrected >= 0.5)
            != (corrected_alternate >= 0.5)
        )

        require(
            not after.any(),
            "Invariant decision changed",
        )

        full = orbit_size == 8

        spread = np.ptp(orbit, axis=0)

        stability_rows.append({
            "model": name,
            "full_orbit_ecgs": int(full.sum()),
            "original_flips_full_orbit": int(before[full].sum()),
            "corrected_flips_full_orbit": int(after[full].sum()),
            "original_flips_all": int(before.sum()),
            "corrected_flips_all": int(after.sum()),
            "maximum_invariance_error": invariant_error,
            "mean_orbit_range": float(spread.mean()),
            "maximum_orbit_range": float(spread.max()),
            "mean_correction": float(
                np.abs(corrected - original).mean()
            ),
            "decisions_changed_by_correction": int(
                ((corrected >= 0.5) != (original >= 0.5)).sum()
            ),
        })

        print("Original flips, full orbit:", before[full].sum())
        print("Corrected flips, full orbit:", after[full].sum())
        print("Maximum invariance error:", invariant_error)

        for method, p in (
            ("original", original),
            ("invariant", corrected),
        ):
            frame, metrics = evaluate(y, e, p)

            frame.insert(0, "method", method)
            frame.insert(0, "model", name)

            class_rows.append(frame)

            overall_rows.append({
                "model": name,
                "method": method,
                **metrics,
            })

        arrays[f"{name}_original"] = original
        arrays[f"{name}_invariant"] = corrected
        arrays[f"{name}_orbit"] = orbit

    overall = pd.DataFrame(overall_rows)
    per_class = pd.concat(class_rows, ignore_index=True)
    stability = pd.DataFrame(stability_rows)

    print("\n=== OVERALL PERFORMANCE ===")
    print(overall.round(7).to_string(index=False))

    print("\n=== INVARIANCE VERIFICATION ===")
    print(stability.round(9).to_string(index=False))

    print("\n=== INVARIANT MINUS ORIGINAL ===")

    metrics = [
        "macro_AUROC",
        "macro_AP",
        "macro_Brier",
        "macro_F1",
    ]

    differences = (
        overall.query("method == 'invariant'")
        .set_index("model")[metrics]
        - overall.query("method == 'original'")
        .set_index("model")[metrics]
    )

    print(differences.round(8).to_string())

    print("\n=== HYP PERFORMANCE ===")

    print(
        per_class.loc[per_class["class"] == "HYP"]
        .round(7)
        .to_string(index=False)
    )

    overall.to_csv(OUTPUT / "overall.csv", index=False)
    per_class.to_csv(OUTPUT / "per_class.csv", index=False)
    stability.to_csv(OUTPUT / "invariance.csv", index=False)
    differences.to_csv(OUTPUT / "differences.csv")

    np.savez_compressed(
        OUTPUT / "predictions.npz",
        ecg_id=ids[validation],
        patient_id=patients[validation],
        actual=y,
        eligible=e,
        classes=np.asarray(CLASSES),
        orbit_size=orbit_size,
        **arrays,
    )

    elapsed = perf_counter() - start

    (OUTPUT / "DONE.txt").write_text(
        f"Validation ECGs: {len(a)}\n"
        f"Maximum waveform error: {maximum_error}\n"
        f"Elapsed seconds: {elapsed:.3f}\n"
    )

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")
    print("DONE |", OUTPUT)


if __name__ == "__main__":
    main()
