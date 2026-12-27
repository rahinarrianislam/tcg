"""Verify Z-score filtration using paired patient bootstrap."""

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

import json
import hashlib
import platform

import numpy as np
import pandas as pd
import sklearn

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)


ROOT = Path("results/zscore_diagnostic_v1")

OUTPUT = (
    Path("results/zscore_bootstrap_v1")
    / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

METRICS = (
    "macro_AUROC",
    "macro_AP",
    "HYP_AUROC",
    "HYP_AP",
)

N_BOOT = 10000
BATCH = 32
SEED = 42

REFERENCE = "A"

FOCUS = (
    "H_3.5",
    "H_2.5",
    "B_3.5",
    "C_2.0",
    "G_2.0_0.1",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def load_data():
    print("\n=== INPUT VERIFICATION ===")

    require(
        (ROOT / "TRAINING_DONE").exists(),
        "ZF2 training completion marker missing.",
    )

    with np.load(
        ROOT / "predictions.npz",
        allow_pickle=False,
    ) as z:
        variants = z["variants"].astype(str)
        canonical = z["canonical"].astype(str)
        seeds = z["seeds"]
        classes = z["classes"]

        ids = z["ecg_id"]
        patients = z["patient_id"]

        actual = z["actual"]
        eligible = z["eligible"]

        seed_p = z["seed_probabilities"]
        ensemble = z["probabilities"]

    with np.load(
        ROOT / "metadata.npz",
        allow_pickle=False,
    ) as z:
        meta_ids = z["ecg_id"]
        meta_patients = z["patient_id"]
        folds = z["folds"]
        targets = z["targets"]
        masks = z["eligible"]

        fallback = z["fallback"]
        retained = z["retained_lead_beats"]
        original = z["original_beats"]
        restored = z["restored_features"]

        np.testing.assert_array_equal(
            variants, z["variants"]
        )

    with np.load(
        ROOT / "development_statistics.npz",
        allow_pickle=False,
    ) as z:
        reference_ids = z["ecg_id"]

        np.testing.assert_array_equal(
            z["reference_folds"],
            np.arange(1, 8),
        )

    np.testing.assert_array_equal(classes, CLASSES)
    np.testing.assert_array_equal(
        seeds, np.arange(42, 47)
    )

    require(len(variants) == 122, "Variant count mismatch")
    require(len(set(variants)) == 122, "Duplicate variants")

    require(len(meta_ids) == 19228, "Unexpected cohort")
    require(len(np.unique(meta_ids)) == 19228, "Duplicate ECG")

    require(
        np.isin(folds, np.arange(1, 10)).all(),
        "Unexpected fold or test contamination.",
    )

    development = folds <= 7
    stopping = folds == 8
    validation = folds == 9

    require(development.sum() == 14953, "Development mismatch")
    require(stopping.sum() == 2129, "Stopping mismatch")
    require(validation.sum() == 2146, "Validation mismatch")

    np.testing.assert_array_equal(
        np.sort(reference_ids),
        np.sort(meta_ids[development]),
    )

    require(
        np.isfinite(meta_patients).all(),
        "Missing patient identities.",
    )

    patient_folds = pd.DataFrame({
        "patient": meta_patients,
        "fold": folds,
    })

    require(
        patient_folds.groupby("patient").fold.nunique().max()
        == 1,
        "Patient overlap detected.",
    )

    np.testing.assert_array_equal(
        ids, meta_ids[validation]
    )
    np.testing.assert_array_equal(
        patients, meta_patients[validation]
    )
    np.testing.assert_array_equal(
        actual, targets[validation]
    )
    np.testing.assert_array_equal(
        eligible, masks[validation]
    )

    require(
        len(np.unique(patients)) == 1917,
        "Validation patient count mismatch.",
    )

    np.testing.assert_array_equal(
        actual.sum(axis=0),
        [495, 268, 540, 955, 515],
    )

    np.testing.assert_array_equal(
        eligible.sum(axis=0),
        [2145, 2145, 2145, 2145, 2133],
    )

    require(
        ensemble.shape == (122, 2146, 5),
        "Unexpected ensemble shape.",
    )

    require(
        seed_p.shape == (122, 5, 2146, 5),
        "Unexpected seed prediction shape.",
    )

    for p in (ensemble, seed_p):
        require(
            np.isfinite(p).all(),
            "Nonfinite probabilities.",
        )

        require(
            ((p >= 0) & (p <= 1)).all(),
            "Probability outside [0, 1].",
        )

    np.testing.assert_allclose(
        seed_p.mean(axis=1),
        ensemble,
        rtol=1e-12,
        atol=1e-12,
    )

    lookup = {
        str(name): i
        for i, name in enumerate(variants)
    }

    # Confirm that aliases reuse the exact canonical predictions.
    for i, name in enumerate(canonical):
        require(
            name in lookup,
            f"Missing canonical variant: {name}",
        )

        j = lookup[name]

        require(
            canonical[j] == name,
            f"Invalid canonical mapping: {name}",
        )

        np.testing.assert_array_equal(
            ensemble[i],
            ensemble[j],
        )

        np.testing.assert_array_equal(
            seed_p[i],
            seed_p[j],
        )

    names = [REFERENCE] + [
        str(name)
        for name, parent in zip(variants, canonical)
        if name == parent and name != REFERENCE
    ]

    require(
        len(names) == 61,
        "Unexpected unique representation count.",
    )

    require(
        canonical[lookup[REFERENCE]] == REFERENCE,
        "Control is not canonical.",
    )

    selected = np.array(
        [lookup[name] for name in names]
    )

    quality = pd.DataFrame({
        "variant": names,
        "retention_pct": (
            100
            * retained[selected][:, validation].sum(axis=1)
            / (3 * original[validation].sum())
        ),
        "fallback_ecgs": (
            fallback[selected][:, validation] > 0
        ).sum(axis=1),
        "fallback_leads": (
            fallback[selected][:, validation]
        ).sum(axis=1),
        "restored_features": (
            restored[selected][:, validation]
        ).sum(axis=1),
    })

    quality["fallback_pct"] = (
        100 * quality.fallback_ecgs / len(ids)
    )

    quality.to_csv(
        OUTPUT / "filtration_quality.csv",
        index=False,
    )

    previous = pd.read_csv(
        ROOT / "unique_ensemble_results.csv"
    ).set_index("variant")

    require(
        set(previous.index) == set(names),
        "Stored ranking differs from canonical variants.",
    )

    np.testing.assert_allclose(
        quality.retention_pct.to_numpy(),
        previous.loc[names, "retention_pct"].to_numpy(),
        atol=1e-5,
        rtol=1e-8,
    )

    np.testing.assert_array_equal(
        quality.fallback_ecgs.to_numpy(),
        previous.loc[names, "fallback_ecgs"].to_numpy(),
    )

    print("PASS | Fold 10 excluded")
    print("PASS | Development statistics isolated")
    print("PASS | Patient separation")
    print("PASS | ECG identity and label alignment")
    print("PASS | Canonical representation equivalence")
    print("PASS | Ensemble reproduction")
    print("PASS | Retention and fallback counts")

    print("Validation ECGs:", len(ids))
    print("Validation patients:", len(np.unique(patients)))
    print("Original configurations:", len(variants))
    print("Distinct representations:", len(names))
    print("Comparisons:", len(names) - 1)
    print("Primary statistical contrasts:", 60 * len(METRICS))

    return (
        names,
        patients,
        actual,
        eligible,
        ensemble[selected],
        seed_p[selected],
        quality,
        previous,
    )


def sklearn_metrics(actual, eligible, p):
    values = []

    for j in range(len(CLASSES)):
        mask = eligible[:, j]

        y = actual[mask, j]
        score = p[mask, j]

        values.append([
            roc_auc_score(y, score),
            average_precision_score(y, score),
        ])

    values = np.asarray(values)

    return np.array([
        values[:, 0].mean(),
        values[:, 1].mean(),
        values[1, 0],
        values[1, 1],
    ])


def make_plans(actual, eligible, probabilities):
    plans = []

    for p in probabilities:
        model_plans = []

        for j in range(len(CLASSES)):
            rows = np.flatnonzero(eligible[:, j])

            order = rows[
                np.argsort(
                    -p[rows, j],
                    kind="stable",
                )
            ]

            scores = p[order, j]
            labels = actual[order, j].astype(np.int32)

            starts = np.r_[
                0,
                1 + np.flatnonzero(np.diff(scores)),
            ]

            model_plans.append(
                (order, labels, starts)
            )

        plans.append(model_plans)

    return plans


def weighted_scores(weights, plan):
    order, labels, starts = plan

    # Group equal scores before computing weighted ranks.
    w = weights[:, order]

    positive = np.add.reduceat(
        w * labels,
        starts,
        axis=1,
    )

    total = np.add.reduceat(
        w,
        starts,
        axis=1,
    )

    tp = np.cumsum(
        positive,
        axis=1,
        dtype=np.int32,
    )

    count = np.cumsum(
        total,
        axis=1,
        dtype=np.int32,
    )

    P = tp[:, -1].astype(float)
    N = count[:, -1] - P

    if np.any(P == 0) or np.any(N == 0):
        raise ValueError(
            "Bootstrap draw missing positive or negative class."
        )

    # Tied positive-negative pairs receive half credit.
    auc = (
        (total - positive) * (tp - 0.5 * positive)
    ).sum(axis=1) / (P * N)

    # Weighted average precision uses recall increments.
    ap = (
        positive * tp.astype(float)
        / np.maximum(count, 1)
    ).sum(axis=1) / P

    return np.column_stack([auc, ap])


def calculate(weights, plans):
    output = np.empty(
        (len(weights), len(plans), len(METRICS)),
        dtype=np.float64,
    )

    for i, model_plans in enumerate(plans):
        values = np.stack([
            weighted_scores(weights, plan)
            for plan in model_plans
        ], axis=1)

        output[:, i, :2] = values.mean(axis=1)
        output[:, i, 2:] = values[:, 1, :]

    return output


def verify(names, y, e, p, plans, previous):
    print("\n=== METRIC VERIFICATION ===")

    base = calculate(
        np.ones((1, len(y)), dtype=np.int32),
        plans,
    )[0]

    reference = np.stack([
        sklearn_metrics(y, e, prob)
        for prob in p
    ])

    np.testing.assert_allclose(
        base,
        reference,
        atol=1e-10,
        rtol=1e-10,
    )

    np.testing.assert_allclose(
        base,
        previous.loc[names, list(METRICS)].to_numpy(),
        atol=1e-6,
        rtol=1e-7,
    )

    print("PASS | All 61 representations match sklearn")
    print("PASS | ZF2 results reproduced")

    # Verify nonuniform sample weights against explicit replication.
    rng = np.random.default_rng(146)

    weights = rng.poisson(
        1,
        size=(3, len(y)),
    ).astype(np.int32)

    for i in (0, 1, len(names) - 1):
        calculated = calculate(
            weights, [plans[i]]
        )[:, 0, :]

        for k, w in enumerate(weights):
            indices = np.repeat(np.arange(len(y)), w)

            expected = sklearn_metrics(
                y[indices],
                e[indices],
                p[i, indices],
            )

            np.testing.assert_allclose(
                calculated[k],
                expected,
                atol=1e-10,
                rtol=1e-10,
            )

    print("PASS | Weighted bootstrap calculations verified")

    return base


def seed_analysis(names, y, e, seed_p):
    print("\n=== FIVE-SEED SENSITIVITY ===")

    values = np.empty(
        (len(names), 5, len(METRICS))
    )

    for i in range(len(names)):
        for j in range(5):
            values[i, j] = sklearn_metrics(
                y,
                e,
                seed_p[i, j],
            )

    delta = values - values[0:1]

    rows = []

    for i, name in enumerate(names):
        for j, metric in enumerate(METRICS):
            rows.append({
                "variant": name,
                "metric": metric,
                "mean": values[i, :, j].mean(),
                "std": values[i, :, j].std(ddof=1),
                "mean_delta": delta[i, :, j].mean(),
                "min_delta": delta[i, :, j].min(),
                "max_delta": delta[i, :, j].max(),
                "positive_seeds": int(
                    (delta[i, :, j] > 0).sum()
                ),
            })

    table = pd.DataFrame(rows)

    table.to_csv(
        OUTPUT / "seed_sensitivity.csv",
        index=False,
    )

    print(
        table.loc[
            table.variant.isin(FOCUS)
        ].round(7).to_string(index=False)
    )


def bootstrap(patients, plans, base):
    print("\n=== PAIRED PATIENT BOOTSTRAP ===")

    unique, group = np.unique(
        patients,
        return_inverse=True,
    )

    n = len(unique)
    rng = np.random.default_rng(SEED)

    draws = np.empty(
        (N_BOOT, len(plans) - 1, len(METRICS)),
        dtype=np.float64,
    )

    start = perf_counter()

    for first in range(0, N_BOOT, BATCH):
        last = min(first + BATCH, N_BOOT)
        size = last - first

        # Resample patients once per draw for every representation.
        sampled = rng.integers(
            n,
            size=(size, n),
        )

        counts = np.stack([
            np.bincount(row, minlength=n)
            for row in sampled
        ]).astype(np.int32)

        weights = counts[:, group]

        values = calculate(weights, plans)

        draws[first:last] = (
            values[:, 1:, :] - values[:, :1, :]
        )

        if (
            first == 0
            or last % 320 == 0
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

    require(
        np.isfinite(draws).all(),
        "Invalid bootstrap distribution.",
    )

    return draws


def simultaneous_intervals(names, base, draws, quality):
    print("\n=== MULTIPLICITY ADJUSTMENT ===")

    delta = base[1:] - base[:1]

    se = draws.std(axis=0, ddof=1)

    active = se > 1e-14

    # Standardize centered bootstrap deviations jointly across
    # all filtration alternatives and primary endpoints.
    standardized = np.divide(
        draws - delta[None, :, :],
        se[None, :, :],
        out=np.zeros_like(draws),
        where=active[None, :, :],
    )

    maxima = np.max(
        np.abs(standardized),
        axis=(1, 2),
    )

    critical = np.quantile(
        maxima,
        0.95,
        method="higher",
    )

    require(
        np.isfinite(critical),
        "Invalid maximum-deviation critical value.",
    )

    print("Confidence level: 95%")
    print("Family size:", delta.size)
    print("Bootstrap draws:", len(draws))
    print("Critical value:", round(float(critical), 6))

    lower, upper = np.quantile(
        draws,
        [0.025, 0.975],
        axis=0,
    )

    adjusted_lower = delta - critical * se
    adjusted_upper = delta + critical * se

    rows = []

    for i, name in enumerate(names[1:]):
        for j, metric in enumerate(METRICS):
            if active[i, j]:
                observed = abs(delta[i, j] / se[i, j])

                adjusted_p = (
                    1 + np.count_nonzero(maxima >= observed)
                ) / (len(maxima) + 1)

                lo = adjusted_lower[i, j]
                hi = adjusted_upper[i, j]

                significant = bool(lo > 0 or hi < 0)

            else:
                adjusted_p = np.nan
                lo = np.nan
                hi = np.nan
                significant = False

            rows.append({
                "variant": name,
                "reference": REFERENCE,
                "metric": metric,
                "candidate_score": base[i + 1, j],
                "control_score": base[0, j],
                "difference": delta[i, j],
                "bootstrap_se": se[i, j],
                "lower_95": lower[i, j],
                "upper_95": upper[i, j],
                "adjusted_lower": lo,
                "adjusted_upper": hi,
                "adjusted_p": adjusted_p,
                "adjusted_excludes_zero": significant,
                "family_size": delta.size,
                "bootstrap_draws": len(draws),
            })

    table = pd.DataFrame(rows).merge(
        quality,
        on="variant",
        how="left",
        validate="many_to_one",
    )

    table.to_csv(
        OUTPUT / "paired_bootstrap.csv",
        index=False,
    )

    return table, critical


def report(table):
    print("\n=== PRIORITY CONFIGURATIONS ===")

    columns = [
        "variant",
        "metric",
        "difference",
        "lower_95",
        "upper_95",
        "adjusted_lower",
        "adjusted_upper",
        "adjusted_p",
        "adjusted_excludes_zero",
    ]

    print(
        table.loc[
            table.variant.isin(FOCUS),
            columns,
        ].round(7).to_string(index=False)
    )

    print("\n=== TOP FIVE PER ENDPOINT ===")

    for metric in METRICS:
        print(f"\n=== {metric} ===")

        selected = table.loc[
            table.metric == metric
        ].nlargest(5, "difference")

        print(
            selected[[
                "variant",
                "candidate_score",
                "difference",
                "adjusted_lower",
                "adjusted_upper",
                "adjusted_p",
                "retention_pct",
                "fallback_ecgs",
            ]].round(7).to_string(index=False)
        )

    significant = table.loc[
        table.adjusted_excludes_zero
    ].copy()

    improved = significant.loc[
        significant.difference > 0
    ]

    degraded = significant.loc[
        significant.difference < 0
    ]

    print("\n=== SIGNIFICANT IMPROVEMENTS ===")

    if improved.empty:
        print("None after simultaneous adjustment.")
    else:
        print(
            improved[columns]
            .round(7)
            .to_string(index=False)
        )

    print("\n=== SIGNIFICANT DEGRADATIONS ===")

    if degraded.empty:
        print("None after simultaneous adjustment.")
    else:
        print(
            degraded[columns]
            .round(7)
            .to_string(index=False)
        )

    print("\n=== STATISTICAL SUMMARY ===")
    print("Total comparisons:", len(table))
    print("Significant improvements:", len(improved))
    print("Significant degradations:", len(degraded))
    print(
        "Intervals including zero:",
        len(table) - len(significant),
    )

    significant.to_csv(
        OUTPUT / "significant_comparisons.csv",
        index=False,
    )


def main():
    start = perf_counter()

    print("=== ZF3 FILTRATION STATISTICS ===")

    OUTPUT.mkdir(parents=True, exist_ok=False)

    print("Output:", OUTPUT)

    (
        names,
        patients,
        actual,
        eligible,
        probabilities,
        seed_p,
        quality,
        previous,
    ) = load_data()

    plans = make_plans(
        actual,
        eligible,
        probabilities,
    )

    base = verify(
        names,
        actual,
        eligible,
        probabilities,
        plans,
        previous,
    )

    baseline = pd.DataFrame(
        base,
        columns=METRICS,
        index=names,
    )

    baseline.index.name = "variant"

    baseline.to_csv(
        OUTPUT / "verified_metrics.csv"
    )

    seed_analysis(
        names,
        actual,
        eligible,
        seed_p,
    )

    draws = bootstrap(
        patients,
        plans,
        base,
    )

    np.savez_compressed(
        OUTPUT / "bootstrap_distributions.npz",
        differences=draws,
        variants=np.asarray(names[1:]),
        metrics=np.asarray(METRICS),
    )

    table, critical = simultaneous_intervals(
        names,
        base,
        draws,
        quality,
    )

    report(table)

    config = {
        "experiment": "ZF3",
        "reference": REFERENCE,
        "unique_representations": len(names),
        "primary_metrics": list(METRICS),
        "bootstrap_draws": N_BOOT,
        "bootstrap_seed": SEED,
        "family_size": len(table),
        "critical_value": float(critical),
        "multiplicity_method": (
            "paired patient bootstrap maximum "
            "standardized centered deviation"
        ),
        "validation_ecgs": len(actual),
        "validation_patients": len(np.unique(patients)),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "source_sha256": digest(Path(__file__)),
        "prediction_sha256": digest(
            ROOT / "predictions.npz"
        ),
        "metadata_sha256": digest(
            ROOT / "metadata.npz"
        ),
    }

    (OUTPUT / "configuration.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )

    elapsed = perf_counter() - start

    (OUTPUT / "DONE.txt").write_text(
        f"Representations: {len(names)}\n"
        f"Contrasts: {len(table)}\n"
        f"Bootstrap draws: {N_BOOT}\n"
        f"Elapsed seconds: {elapsed:.3f}\n"
    )

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")
    print("DONE |", OUTPUT)


if __name__ == "__main__":
    main()
