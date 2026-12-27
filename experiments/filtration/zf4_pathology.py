"""Evaluate diagnosis-dependent ECG filtration and fallback rates."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "2"

from pathlib import Path
from datetime import datetime
from time import perf_counter

import hashlib
import json
import numpy as np
import pandas as pd


ROOT = Path("results/zscore_diagnostic_v1")

OUTPUT = (
    Path("results/zscore_pathology_v1")
    / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

METRICS = (
    "rejection_rate",
    "fallback_rate",
)

FOCUS = (
    "B_3.5",
    "C_2.0",
    "H_2.0",
    "H_2.5",
    "H_3.5",
    "G_2.0_0.1",
)

N_BOOT = 10000
BATCH = 128
SEED = 42


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def load_data():
    print("\n=== INPUT VERIFICATION ===")

    require(
        (ROOT / "TRAINING_DONE").exists(),
        "ZF2 completion marker missing.",
    )

    with np.load(
        ROOT / "metadata.npz",
        allow_pickle=False,
    ) as z:
        variants = z["variants"].astype(str)
        ids = z["ecg_id"]
        patients = z["patient_id"]
        folds = z["folds"]
        actual = z["targets"]
        eligible = z["eligible"].astype(bool)

        retained = z["retained_lead_beats"]
        original = z["original_beats"]
        fallback = z["fallback"]
        restored = z["restored_features"]

    n = len(ids)
    k = len(variants)

    require(n == 19228, "Unexpected cohort size.")
    require(k == 122, "Unexpected configuration count.")
    require(len(set(variants)) == k, "Duplicate variants.")

    require(
        len(np.unique(ids)) == n,
        "Duplicate ECG IDs.",
    )

    require(
        np.isfinite(patients).all(),
        "Missing patient identities.",
    )

    require(
        np.isin(folds, np.arange(1, 10)).all(),
        "Unexpected folds.",
    )

    require(
        actual.shape == eligible.shape == (n, 5),
        "Label dimensions differ.",
    )

    require(
        np.isin(actual, [0, 1]).all(),
        "Invalid binary labels.",
    )

    require(
        retained.shape == fallback.shape
        == restored.shape == (k, n),
        "Filtration metadata dimensions differ.",
    )

    require(
        (original > 0).all(),
        "Invalid original beat counts.",
    )

    # Each recording contains three fitted lead-beats per beat.
    available = 3 * original

    require(
        (
            (retained >= 0)
            & (retained <= available[None, :])
        ).all(),
        "Invalid retained lead-beat counts.",
    )

    require(
        ((fallback >= 0) & (fallback <= 3)).all(),
        "Invalid fallback counts.",
    )

    patient_folds = pd.DataFrame({
        "patient": patients,
        "fold": folds,
    })

    require(
        patient_folds.groupby("patient").fold.nunique().max()
        == 1,
        "Patient overlap detected.",
    )

    validation = folds == 9

    require(
        validation.sum() == 2146,
        "Unexpected validation cohort.",
    )

    require(
        len(np.unique(patients[validation])) == 1917,
        "Unexpected validation patient count.",
    )

    np.testing.assert_array_equal(
        actual[validation].sum(axis=0),
        [495, 268, 540, 955, 515],
    )

    # Verify that the analysis matches the saved prediction cohort.
    with np.load(
        ROOT / "predictions.npz",
        allow_pickle=False,
    ) as z:
        np.testing.assert_array_equal(z["classes"], CLASSES)
        np.testing.assert_array_equal(z["variants"], variants)
        np.testing.assert_array_equal(
            z["ecg_id"], ids[validation]
        )
        np.testing.assert_array_equal(
            z["patient_id"], patients[validation]
        )
        np.testing.assert_array_equal(
            z["actual"], actual[validation]
        )
        np.testing.assert_array_equal(
            z["eligible"], eligible[validation]
        )

    retention_pct = (
        100
        * retained[:, validation].sum(axis=1)
        / available[validation].sum()
    )

    fallback_ecgs = (
        fallback[:, validation] > 0
    ).sum(axis=1)

    previous = pd.read_csv(
        ROOT / "fallback_summary.csv"
    ).set_index("variant")

    np.testing.assert_allclose(
        retention_pct,
        previous.loc[
            variants,
            "validation_lead_beat_retention_pct",
        ].to_numpy(),
        atol=1e-5,
        rtol=1e-8,
    )

    np.testing.assert_array_equal(
        fallback_ecgs,
        previous.loc[
            variants,
            "validation_fallback_ecgs",
        ].to_numpy(),
    )

    np.testing.assert_array_equal(
        restored[:, validation].sum(axis=1),
        previous.loc[
            variants,
            "validation_restored_features",
        ].to_numpy(),
    )

    print("PASS | Cohort alignment")
    print("PASS | Patient separation")
    print("PASS | Diagnostic labels")
    print("PASS | Retention and fallback reproduction")
    print("PASS | Fold 10 excluded")

    # Rejection is based on saved lead-beat retention counts.
    rejection = (
        1.0
        - retained[:, validation]
        / available[validation][None, :]
    ).T

    fallback_indicator = (
        fallback[:, validation] > 0
    ).T.astype(float)

    values = np.concatenate(
        [rejection, fallback_indicator],
        axis=1,
    )

    control = int(
        np.flatnonzero(variants == "A")[0]
    )

    np.testing.assert_array_equal(
        rejection[:, control], 0
    )

    np.testing.assert_array_equal(
        fallback_indicator[:, control], 0
    )

    return (
        variants,
        patients[validation],
        actual[validation],
        eligible[validation],
        values,
    )


def group_totals(values, group, mask, n):
    # Calculate one mean per patient within each diagnostic stratum.
    counts = np.bincount(
        group[mask],
        minlength=n,
    )

    sums = np.zeros(
        (n, values.shape[1]),
        dtype=np.float64,
    )

    np.add.at(
        sums,
        group[mask],
        values[mask],
    )

    means = sums / np.maximum(
        counts[:, None],
        1,
    )

    return means, (counts > 0).astype(float)


def group_mean(weights, plan):
    values, present = plan
    denominator = weights @ present

    require(
        (denominator > 0).all(),
        "Bootstrap draw contains an empty group.",
    )

    return (
        weights @ values
    ) / denominator[:, None]


def make_plans(values, actual, eligible, group, n):
    plans = []
    counts = []

    for j, label in enumerate(CLASSES):
        positive = eligible[:, j] & (actual[:, j] == 1)
        negative = eligible[:, j] & (actual[:, j] == 0)

        pos = group_totals(
            values, group, positive, n
        )

        neg = group_totals(
            values, group, negative, n
        )

        plans.append((pos, neg))

        counts.append({
            "class": label,
            "positive_ecgs": int(positive.sum()),
            "negative_ecgs": int(negative.sum()),
            "positive_patients": int(pos[1].sum()),
            "negative_patients": int(neg[1].sum()),
            "patients_in_both_groups": int(
                ((pos[1] > 0) & (neg[1] > 0)).sum()
            ),
        })

    return plans, pd.DataFrame(counts)


def verify_calculations(values, actual, eligible, group, plans):
    # Check the optimized calculation against explicit patient means.
    for j, label in enumerate(CLASSES):
        for status, plan in zip((1, 0), plans[j]):
            mask = eligible[:, j] & (actual[:, j] == status)

            frame = pd.DataFrame(values[mask])
            frame["patient"] = group[mask]

            expected = (
                frame.groupby("patient").mean()
                .mean(axis=0)
                .to_numpy()
            )

            observed = group_mean(
                np.ones((1, len(plan[1]))),
                plan,
            )[0]

            np.testing.assert_allclose(
                observed,
                expected,
                atol=1e-12,
                rtol=0,
            )

    print("PASS | Patient weighting verified")


def bootstrap(plans, n, k):
    print("\n=== PAIRED PATIENT BOOTSTRAP ===")

    weights = np.ones((1, n))

    positive = np.stack([
        group_mean(weights, pos)[0]
        for pos, neg in plans
    ])

    negative = np.stack([
        group_mean(weights, neg)[0]
        for pos, neg in plans
    ])

    base = positive - negative

    draws = np.empty(
        (N_BOOT, len(CLASSES), 2 * k),
        dtype=np.float64,
    )

    rng = np.random.default_rng(SEED)
    start = perf_counter()

    for first in range(0, N_BOOT, BATCH):
        last = min(first + BATCH, N_BOOT)
        size = last - first

        # Shared patient draws preserve correlations across
        # diagnostic classes and filtration configurations.
        sampled = rng.integers(
            n,
            size=(size, n),
        )

        w = np.stack([
            np.bincount(row, minlength=n)
            for row in sampled
        ]).astype(np.float64)

        for j, (pos, neg) in enumerate(plans):
            draws[first:last, j] = (
                group_mean(w, pos)
                - group_mean(w, neg)
            )

        if (
            first == 0
            or last % 1024 == 0
            or last == N_BOOT
        ):
            elapsed = perf_counter() - start
            remaining = elapsed * (N_BOOT - last) / last

            print(
                f"Bootstrap {last}/{N_BOOT} | "
                f"{elapsed / 60:.2f} min | "
                f"ETA {remaining / 60:.2f} min",
                flush=True,
            )

    return positive, negative, base, draws


def summarize(variants, positive, negative, base, draws):
    # Joint multiplicity adjustment includes both endpoints,
    # all diagnostic classes and every filtration configuration.
    se = draws.std(axis=0, ddof=1)
    active = se > 1e-12

    standardized = np.divide(
        draws - base[None, :, :],
        se[None, :, :],
        out=np.zeros_like(draws),
        where=active[None, :, :],
    )

    maximum = np.max(
        np.abs(standardized),
        axis=(1, 2),
    )

    critical = float(
        np.quantile(
            maximum,
            0.95,
            method="higher",
        )
    )

    lower, upper = np.quantile(
        draws,
        [0.025, 0.975],
        axis=0,
    )

    adjusted_lower = base - critical * se
    adjusted_upper = base + critical * se

    k = len(variants)
    rows = []

    for j, label in enumerate(CLASSES):
        for m, metric in enumerate(METRICS):
            for i, variant in enumerate(variants):
                index = m * k + i
                delta = base[j, index]

                if active[j, index]:
                    observed = abs(
                        delta / se[j, index]
                    )

                    adjusted_p = (
                        1 + (maximum >= observed).sum()
                    ) / (N_BOOT + 1)

                    lo = adjusted_lower[j, index]
                    hi = adjusted_upper[j, index]

                    significant = bool(
                        lo > 0 or hi < 0
                    )

                else:
                    adjusted_p = np.nan
                    lo = np.nan
                    hi = np.nan
                    significant = False

                rows.append({
                    "variant": variant,
                    "class": label,
                    "metric": metric,
                    "positive_pct": 100 * positive[j, index],
                    "negative_pct": 100 * negative[j, index],
                    "difference_pp": 100 * delta,
                    "lower_95_pp": 100 * lower[j, index],
                    "upper_95_pp": 100 * upper[j, index],
                    "adjusted_lower_pp": 100 * lo,
                    "adjusted_upper_pp": 100 * hi,
                    "adjusted_p": adjusted_p,
                    "adjusted_excludes_zero": significant,
                    "estimable_variance": bool(
                        active[j, index]
                    ),
                })

    table = pd.DataFrame(rows)

    print("\n=== SIMULTANEOUS INFERENCE ===")
    print("Confidence level: 95%")
    print("Total contrasts:", len(table))
    print("Nondegenerate contrasts:", int(active.sum()))
    print("Critical value:", critical)

    return table, critical


def report(table):
    columns = [
        "variant",
        "class",
        "metric",
        "positive_pct",
        "negative_pct",
        "difference_pp",
        "adjusted_lower_pp",
        "adjusted_upper_pp",
        "adjusted_excludes_zero",
    ]

    print("\n=== HYP PRIORITY CONFIGURATIONS ===")

    print(
        table.loc[
            table["class"].eq("HYP")
            & table.variant.isin(FOCUS),
            columns,
        ].round(5).to_string(index=False)
    )

    print("\n=== PATHOLOGY-DEPENDENT REJECTION ===")

    selected = table.loc[
        table.variant.isin(FOCUS)
        & table.metric.eq("rejection_rate")
    ]

    print(
        selected.pivot(
            index="variant",
            columns="class",
            values="difference_pp",
        ).round(4).to_string()
    )

    significant = table.loc[
        table.adjusted_excludes_zero
    ].copy()

    for metric in METRICS:
        subset = significant.loc[
            significant.metric.eq(metric)
        ]

        print(f"\n=== {metric.upper()} ===")
        print("Significant contrasts:", len(subset))

        print(
            subset.nlargest(10, "difference_pp")[
                columns
            ].round(5).to_string(index=False)
        )

        print("\nLargest negative differences:")

        print(
            subset.nsmallest(10, "difference_pp")[
                columns
            ].round(5).to_string(index=False)
        )

    significant.to_csv(
        OUTPUT / "significant_contrasts.csv",
        index=False,
    )


def main():
    start = perf_counter()

    OUTPUT.mkdir(parents=True, exist_ok=False)

    print("=== ZF4 PATHOLOGY-DEPENDENT FILTRATION ===")
    print("Output:", OUTPUT)

    variants, patients, actual, eligible, values = load_data()

    unique, group = np.unique(
        patients,
        return_inverse=True,
    )

    plans, counts = make_plans(
        values,
        actual,
        eligible,
        group,
        len(unique),
    )

    print("\n=== DIAGNOSTIC GROUPS ===")
    print(counts.to_string(index=False))

    counts.to_csv(
        OUTPUT / "diagnostic_groups.csv",
        index=False,
    )

    verify_calculations(
        values,
        actual,
        eligible,
        group,
        plans,
    )

    positive, negative, base, draws = bootstrap(
        plans,
        len(unique),
        len(variants),
    )

    table, critical = summarize(
        variants,
        positive,
        negative,
        base,
        draws,
    )

    table.to_csv(
        OUTPUT / "pathology_contrasts.csv",
        index=False,
    )

    np.savez_compressed(
        OUTPUT / "bootstrap_distributions.npz",
        differences=draws,
        classes=np.asarray(CLASSES),
        variants=variants,
        metrics=np.asarray(METRICS),
    )

    report(table)

    elapsed = perf_counter() - start

    configuration = {
        "experiment": "ZF4",
        "cohort": "fold 9",
        "ecgs": len(patients),
        "patients": len(unique),
        "configurations": len(variants),
        "bootstrap_draws": N_BOOT,
        "bootstrap_seed": SEED,
        "family_size": len(table),
        "critical_value": critical,
        "estimand": (
            "Equal-patient-weighted within-diagnosis "
            "positive-minus-negative difference"
        ),
        "metadata_sha256": digest(ROOT / "metadata.npz"),
        "source_sha256": digest(Path(__file__)),
    }

    (OUTPUT / "configuration.json").write_text(
        json.dumps(configuration, indent=2) + "\n"
    )

    (OUTPUT / "DONE.txt").write_text(
        f"Contrasts: {len(table)}\n"
        f"Bootstrap draws: {N_BOOT}\n"
        f"Elapsed seconds: {elapsed:.3f}\n"
    )

    print("\nOriginal archives unchanged.")
    print(f"Elapsed: {elapsed / 60:.2f} minutes")
    print("DONE |", OUTPUT)


if __name__ == "__main__":
    main()
