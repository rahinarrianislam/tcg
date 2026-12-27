"""Measure waveform attribution stability and prediction faithfulness."""

from pathlib import Path
from math import comb
from time import perf_counter
from datetime import datetime
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from experiments.commercial import train_multilabel_tcg as ml


ROOT = Path("results/attribution_faithfulness_v1")
SOURCE = Path("results/multilabel_tcg_v1/fde6526b2f1c287abd14")
OUT = ROOT / "x2_reference_v1"

LEADS = ("II", "V1", "V5")
WAVES = ("P", "QRS", "T")
GROUPS = tuple(f"{lead}_{wave}" for lead in LEADS for wave in WAVES)

SEED = 20261226
BATCH = 32
THREADS = 2
DRAWS = 10000

N_GROUPS = len(GROUPS)
N_MASKS = 2 ** N_GROUPS
FULL = N_MASKS - 1


def save_npz(path, **arrays):
    temporary = path.with_suffix(".temporary.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def feature_groups():
    # Preserve both median and dispersion features for each waveform.
    grid = np.arange(180).reshape(2, 3, 30)
    sections = (slice(0, 6), slice(6, 24), slice(24, 30))

    groups = [
        grid[:, lead, section].ravel()
        for lead in range(3)
        for section in sections
    ]

    np.testing.assert_array_equal(
        np.sort(np.concatenate(groups)),
        np.arange(180),
    )

    return groups


def coalition_design(groups):
    # Enumerate all subsets and construct exact Shapley weights.
    masks = np.arange(N_MASKS)
    membership = (
        (masks[:, None] >> np.arange(N_GROUPS)) & 1
    ).astype(bool)

    design = np.zeros((N_MASKS, 180), dtype=bool)

    for j, columns in enumerate(groups):
        design[:, columns] = membership[:, j, None]

    weights = np.zeros((N_MASKS, N_GROUPS))

    for j in range(N_GROUPS):
        for mask in masks[~membership[:, j]]:
            size = int(membership[mask].sum())
            weight = 1.0 / (
                N_GROUPS * comb(N_GROUPS - 1, size)
            )
            weights[mask, j] -= weight
            weights[mask | (1 << j), j] += weight

    np.testing.assert_allclose(
        weights.sum(axis=0),
        0,
        atol=1e-12,
    )

    # Confirm exact attribution recovery on an additive game.
    coefficients = np.arange(1, N_GROUPS + 1, dtype=float)
    synthetic = membership @ coefficients

    np.testing.assert_allclose(
        synthetic @ weights,
        coefficients,
        atol=1e-10,
    )

    return design, weights


def load_models(label, ids, patients, actual, eligible, x):
    models = []
    predictions = []

    for seed in ml.SEEDS:
        stem = SOURCE / f"{label}_seed{seed}"

        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ecg_id"], ids)
            np.testing.assert_array_equal(z["patient_id"], patients)
            np.testing.assert_array_equal(z["actual"], actual)
            np.testing.assert_array_equal(z["eligible"], eligible)

            if str(z["label"].item()) != label:
                raise ValueError("Checkpoint class mismatch.")

            if int(z["seed"].item()) != seed:
                raise ValueError("Checkpoint seed mismatch.")

            keep = z["keep"].astype(bool)
            expected = z["probabilities"].copy()
            iteration = int(z["best_iteration"].item())

        if keep.shape != (191,):
            raise ValueError("Unexpected feature mask.")

        model = lgb.Booster(model_file=str(stem.with_suffix(".txt")))

        if model.num_feature() != keep.sum():
            raise ValueError("Model feature count mismatch.")

        observed = model.predict(
            x[:, keep],
            num_iteration=iteration,
            num_threads=THREADS,
        )

        np.testing.assert_allclose(
            observed,
            expected,
            atol=1e-9,
            rtol=1e-8,
        )

        models.append((model, keep, iteration))
        predictions.append(observed)

    return models, np.mean(predictions, axis=0)


def predict(models, x):
    total = np.zeros(len(x), dtype=np.float64)

    for model, keep, iteration in models:
        total += model.predict(
            x[:, keep],
            num_iteration=iteration,
            num_threads=THREADS,
        )

    return total / len(models)


def exact_shapley(models, x, reference, design, weights):
    # Only waveform groups vary. Baseline and RR remain observed.
    n = len(x)

    mixed = np.broadcast_to(
        x[:, None, :],
        (n, N_MASKS, 191),
    ).copy()

    mixed[:, :, :180] = np.where(
        design[None, :, :],
        x[:, None, :180],
        reference[:, None, :180],
    )

    values = predict(
        models,
        mixed.reshape(-1, 191),
    ).reshape(n, N_MASKS)

    phi = values @ weights

    # Shapley efficiency must hold for every ECG.
    np.testing.assert_allclose(
        phi.sum(axis=1),
        values[:, FULL] - values[:, 0],
        atol=1e-9,
    )

    return phi, values[:, FULL]


def deletion_effects(models, x, reference, groups, original):
    # Evaluate deletions using a reference unseen during attribution.
    mixed = np.repeat(x[:, None, :], N_GROUPS, axis=1)

    for j, columns in enumerate(groups):
        mixed[:, j, :][:, columns] = reference[:, columns]

    predictions = predict(
        models,
        mixed.reshape(-1, 191),
    ).reshape(len(x), N_GROUPS)

    return original[:, None] - predictions


def bootstrap(patient_ids, difference):
    # Cluster all recordings belonging to the same patient.
    rng = np.random.default_rng(SEED)
    _, index = np.unique(patient_ids, return_inverse=True)

    totals = np.bincount(index, weights=difference)
    counts = np.bincount(index)
    n = len(counts)

    draws = np.empty(DRAWS)

    for start in range(0, DRAWS, 100):
        size = min(100, DRAWS - start)
        sampled = rng.integers(0, n, size=(size, n))

        draws[start:start + size] = (
            totals[sampled].sum(axis=1)
            / counts[sampled].sum(axis=1)
        )

    # Simultaneous coverage for five diagnostic-class comparisons.
    alpha = 0.05 / len(ml.CLASSES)

    low, high = np.quantile(
        draws,
        [alpha / 2, 1 - alpha / 2],
    )

    return float(low), float(high)


def summarize(label, phi_a, phi_b, effects, patients, actual):
    importance = (np.abs(phi_a) + np.abs(phi_b)) / 2
    top = importance.argmax(axis=1)
    rows = np.arange(len(top))

    # The average over all nine deletions is the exact uniform baseline.
    strongest = np.abs(effects[rows, top])
    random_expected = np.abs(effects).mean(axis=1)
    difference = strongest - random_expected

    low, high = bootstrap(patients, difference)

    agreement = (
        np.abs(phi_a).argmax(axis=1)
        == np.abs(phi_b).argmax(axis=1)
    )

    denominator = (
        np.linalg.norm(phi_a, axis=1)
        * np.linalg.norm(phi_b, axis=1)
    )

    cosine = np.divide(
        (phi_a * phi_b).sum(axis=1),
        denominator,
        out=np.full(len(phi_a), np.nan),
        where=denominator > 1e-15,
    )

    summary = {
        "class": label,
        "ECGs": len(top),
        "patients": len(np.unique(patients)),
        "positive": int(actual.sum()),
        "top_agreement_pct": 100 * agreement.mean(),
        "median_cosine": np.nanmedian(cosine),
        "top_deletion": strongest.mean(),
        "random_deletion": random_expected.mean(),
        "faithfulness_gain": difference.mean(),
        "adjusted_lower": low,
        "adjusted_upper": high,
        "adjusted_favors_top": low > 0,
        "top_beats_random_pct": 100 * (difference > 0).mean(),
    }

    group_rows = []

    for j, group in enumerate(GROUPS):
        group_rows.append({
            "class": label,
            "group": group,
            "lead": LEADS[j // 3],
            "wave": WAVES[j % 3],
            "mean_abs_shapley": importance[:, j].mean(),
            "positive_mean_abs": importance[actual == 1, j].mean(),
            "negative_mean_abs": importance[actual == 0, j].mean(),
            "top_pct": 100 * (top == j).mean(),
            "mean_abs_deletion": np.abs(effects[:, j]).mean(),
        })

    return summary, group_rows


def main():
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    print("=== X2: ATTRIBUTION FAITHFULNESS ===")
    print("Output:", OUT)
    print("Groups:", GROUPS)
    print("Coalitions per reference:", N_MASKS)

    groups = feature_groups()
    design, weights = coalition_design(groups)

    print("PASS | Feature partition")
    print("PASS | Exact Shapley mathematics")

    cohort, folds = ml.load_cohort()
    targets, eligible = ml.load_targets(cohort, folds)

    folds = np.asarray(folds)
    ids = cohort.ecg_id.to_numpy()
    patients = cohort.patient_id.to_numpy()

    dev = folds <= 7
    val = folds == 9

    assert len(ids) == 19228
    assert dev.sum() == 14953
    assert val.sum() == 2146
    assert np.all((folds >= 1) & (folds <= 9))
    assert not set(patients[dev]) & set(patients[val])

    print("PASS | Patient separation")
    print("PASS | Fold 10 excluded")

    print("\nPreparing original classifier features...")

    x = ml.wa.prepare(cohort)["qrs_t"]

    assert x.shape == (19228, 191)
    assert not np.isinf(x).any()

    rng = np.random.default_rng(SEED)

    # Three distinct reference patients per validation ECG.
    development = np.flatnonzero(dev)
    references = np.empty((val.sum(), 3), dtype=int)

    for i in range(val.sum()):
        while True:
            candidates = rng.choice(development, 3, replace=False)

            if len(np.unique(patients[candidates])) == 3:
                references[i] = candidates
                break

    xv = x[val]
    summaries = []
    group_results = []

    for c, label in enumerate(ml.CLASSES):
        print(f"\n=== {label} ===")

        models, original = load_models(
            label,
            ids[val],
            patients[val],
            targets[val, c],
            eligible[val, c],
            xv,
        )

        print("PASS | All five original predictions reproduced")

        valid = eligible[val, c].astype(bool)
        indices = np.flatnonzero(valid)
        destination = OUT / f"{label}.npz"

        if destination.exists():
            with np.load(destination, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["ecg_id"], ids[val][valid])
                np.testing.assert_array_equal(
                    z["references"], ids[references[valid]]
                )
                np.testing.assert_allclose(
                    z["original"], original[valid], atol=1e-9
                )

                phi_a = z["phi_a"].copy()
                phi_b = z["phi_b"].copy()
                effects = z["effects"].copy()

            print("RESUMED | Verified saved class results")

        else:
            phi_a = np.empty((len(indices), N_GROUPS))
            phi_b = np.empty_like(phi_a)
            effects = np.empty_like(phi_a)

            for begin in range(0, len(indices), BATCH):
                end = min(begin + BATCH, len(indices))
                take = indices[begin:end]

                for ref, destination_array in (
                    (0, phi_a),
                    (1, phi_b),
                ):
                    phi, reproduced = exact_shapley(
                        models,
                        xv[take],
                        x[references[take, ref]],
                        design,
                        weights,
                    )

                    np.testing.assert_allclose(
                        reproduced,
                        original[take],
                        atol=1e-9,
                    )

                    destination_array[begin:end] = phi

                effects[begin:end] = deletion_effects(
                    models,
                    xv[take],
                    x[references[take, 2]],
                    groups,
                    original[take],
                )

                if begin % 256 == 0 or end == len(indices):
                    elapsed = (perf_counter() - start) / 60

                    print(
                        f"{label} | {end}/{len(indices)} ECGs "
                        f"| elapsed={elapsed:.2f} min",
                        flush=True,
                    )

            save_npz(
                destination,
                ecg_id=ids[val][valid],
                patient_id=patients[val][valid],
                actual=targets[val, c][valid],
                original=original[valid],
                groups=np.asarray(GROUPS),
                references=ids[references[valid]],
                phi_a=phi_a,
                phi_b=phi_b,
                effects=effects,
            )

        summary, details = summarize(
            label,
            phi_a,
            phi_b,
            effects,
            patients[val][valid],
            targets[val, c][valid],
        )

        summaries.append(summary)
        group_results.extend(details)

        print(pd.Series(summary).to_string())

        pd.DataFrame(summaries).to_csv(
            OUT / "faithfulness.csv",
            index=False,
        )

        pd.DataFrame(group_results).to_csv(
            OUT / "group_attributions.csv",
            index=False,
        )

    results = pd.DataFrame(group_results)
    final = pd.DataFrame(summaries)

    print("\n=== ATTRIBUTION FAITHFULNESS ===")
    print(final.round(6).to_string(index=False))

    print("\n=== WAVEFORM IMPORTANCE ===")
    print(
        results.groupby(["class", "wave"])
        .mean_abs_shapley.sum()
        .unstack()
        .round(6)
        .to_string()
    )

    print("\n=== LEAD IMPORTANCE ===")
    print(
        results.groupby(["class", "lead"])
        .mean_abs_shapley.sum()
        .unstack()
        .round(6)
        .to_string()
    )

    print("\n=== STRONGEST ATTRIBUTIONS ===")
    print(
        results.sort_values("mean_abs_shapley", ascending=False)
        .groupby("class")
        .head(3)
        .round(6)
        .to_string(index=False)
    )

    elapsed = (perf_counter() - start) / 60

    (OUT / "DONE.txt").write_text(
        f"Completed: {datetime.now().isoformat()}\n"
        f"Classes: {len(summaries)}\n"
        f"Elapsed minutes: {elapsed:.3f}\n"
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Original model checkpoints unchanged.")
    print("Patient bootstrap draws:", DRAWS)
    print("Fold 10 excluded.")
    print(f"Elapsed: {elapsed:.2f} minutes")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
