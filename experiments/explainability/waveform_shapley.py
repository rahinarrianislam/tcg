"""Evaluate waveform attribution using Shapley values."""

from itertools import combinations
from math import factorial
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)


ROOT = Path(
    "results/representation_multilabel_v1/"
    "44094890d0e4c99dae60"
)

OUTPUT = Path("results/waveform_shapley_v1")

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")
GROUPS = ("P", "QRS", "T")

VIEWS = {
    0: "original",
    1: "p",
    2: "qrs",
    3: "p_qrs",
    4: "t",
    5: "p_t",
    6: "qrs_t",
    7: "all_grouped",
}

STRATEGY = "binary_multilabel"

N_BOOT = 10000
SEED = 42

METRICS = ("AUROC", "AP")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_predictions():
    # Align predictions from every waveform-group coalition.
    reference = None
    predictions = []

    for mask, view in VIEWS.items():
        path = (
            ROOT / "predictions"
            / f"{view}_{STRATEGY}.npz"
        )

        with np.load(path, allow_pickle=False) as z:
            ids = z["ecg_id"]
            patients = z["patient_id"]
            y = z["actual"]
            valid = z["eligible"]
            p = z["probabilities"]
            classes = tuple(z["classes"])
            seeds = z["seeds"]
            individual = z["seed_probabilities"]

        require(classes == CLASSES, "Class mismatch")
        require(ids.shape == (2146,), "ECG count mismatch")
        require(patients.shape == ids.shape, "Patient mismatch")
        require(np.unique(ids).size == len(ids), "Duplicate ECG")
        require(np.isfinite(patients).all(), "Invalid patient IDs")
        require(p.shape == (2146, 5), "Probability shape")
        require(y.shape == p.shape, "Target shape")
        require(valid.shape == p.shape, "Eligibility shape")
        require(valid.dtype == np.bool_, "Eligibility dtype")
        require(np.isin(y[valid], [0, 1]).all(), "Invalid target")
        require(np.isfinite(p).all(), "Nonfinite probabilities")
        require(((p >= 0) & (p <= 1)).all(), "Invalid probability")

        np.testing.assert_array_equal(
            seeds, np.arange(42, 52)
        )

        require(
            individual.shape == (10, 2146, 5),
            "Seed prediction dimensions",
        )

        np.testing.assert_allclose(
            individual.mean(axis=0),
            p,
            atol=1e-10,
            rtol=1e-10,
        )

        order = np.argsort(ids)

        current = (
            ids[order],
            patients[order],
            y[order],
            valid[order],
        )

        if reference is None:
            reference = current

        for observed, expected in zip(
            current, reference, strict=True
        ):
            np.testing.assert_array_equal(
                observed, expected
            )

        predictions.append(p[order])

        print(f"PASS | {mask:03b} | {view}")

    ids, patients, y, valid = reference

    require(
        np.unique(patients).size == 1917,
        "Unexpected patient count",
    )

    np.testing.assert_array_equal(
        valid.sum(axis=0),
        [2145, 2145, 2145, 2145, 2133],
    )

    np.testing.assert_array_equal(
        ((y == 1) & valid).sum(axis=0),
        [495, 268, 540, 955, 515],
    )

    return patients, y, valid, np.stack(predictions)


def shapley_matrix():
    # Construct exact marginal-contribution weights for three waveform groups.
    matrix = np.zeros((3, 8))

    for i in range(3):
        bit = 1 << i

        for mask in range(8):
            # Consider coalitions that do not already contain the target waveform.
            if mask & bit:
                continue

            size = mask.bit_count()

            weight = (
                factorial(size)
                * factorial(2 - size)
                / factorial(3)
            )

            matrix[i, mask | bit] += weight
            matrix[i, mask] -= weight

    expected = np.zeros(8)
    expected[0] = -1
    expected[7] = 1

    np.testing.assert_allclose(
        matrix.sum(axis=0),
        expected,
        atol=1e-14,
    )

    return matrix


def interaction_matrix():
    # Construct pairwise interaction terms across waveform coalitions.
    rows = []
    names = []

    for i, j in combinations(range(3), 2):
        a = 1 << i
        b = 1 << j
        # Identify the remaining waveform group for the interaction calculation.
        other = 7 ^ (a | b)

        row = np.zeros(8)

        for base in (0, other):
            row[base | a | b] += 0.5
            row[base | a] -= 0.5
            row[base | b] -= 0.5
            row[base] += 0.5

        rows.append(row)
        names.append(f"{GROUPS[i]} x {GROUPS[j]}")

    return np.stack(rows), names


def ranking_plans(y, valid, predictions):
    # Precompute eligible score orderings for efficient repeated evaluation.
    plans = []

    for p in predictions:
        for c in range(5):
            eligible = np.flatnonzero(valid[:, c])

            order = eligible[
                np.argsort(
                    -p[eligible, c],
                    kind="stable",
                )
            ]

            scores = p[order, c]

            starts = np.r_[
                0,
                1 + np.flatnonzero(np.diff(scores)),
            ]

            plans.append((
                order,
                starts,
                y[order, c] == 1,
            ))

    return plans


def calculate(weights, plans):
    # Aggregate weighted positive and negative counts at score boundaries.
    result = np.empty((40, 2))

    for i, (order, starts, positive) in enumerate(plans):
        w = weights[order]

        pos = np.add.reduceat(
            w * positive, starts
        )

        neg = np.add.reduceat(
            w * ~positive, starts
        )

        P = pos.sum()
        N = neg.sum()

        require(
            P > 0 and N > 0,
            "Bootstrap sample missing a class",
        )

        cumulative_pos = np.cumsum(pos)
        cumulative_neg = np.cumsum(neg)

        # Descending scores with half credit for ties.
        auc = (
            pos @ (N - cumulative_neg + 0.5 * neg)
        ) / (P * N)

        total = cumulative_pos + cumulative_neg

        precision = np.divide(
            cumulative_pos,
            total,
            out=np.zeros_like(total, dtype=float),
            where=total > 0,
        )

        ap = (precision @ pos) / P

        result[i] = [auc, ap]

    result = result.reshape(8, 5, 2)

    return np.concatenate(
        [result, result.mean(axis=1, keepdims=True)],
        axis=1,
    )


def verify(y, valid, predictions, base):
    # Check optimized ranking calculations against standard reference metrics.
    for m, p in enumerate(predictions):
        for c in range(5):
            mask = valid[:, c]

            reference = [
                roc_auc_score(
                    y[mask, c], p[mask, c]
                ),
                average_precision_score(
                    y[mask, c], p[mask, c]
                ),
            ]

            np.testing.assert_allclose(
                base[m, c],
                reference,
                atol=1e-10,
                rtol=1e-10,
            )

    print("PASS | All 80 baseline metrics verified")


def decompose(matrix, values):
    # Apply coalition coefficients to class-specific performance measurements.
    return np.einsum(
        "gm,...mck->...gck",
        matrix,
        values,
    )


def summarize(point, draws, names, family):
    # Estimate uncertainty for waveform contributions and interactions.
    rows = []

    for g, name in enumerate(names):
        for c, label in enumerate((*CLASSES, "MACRO")):
            for k, metric in enumerate(METRICS):
                values = draws[:, g, c, k]

                lo, hi = np.quantile(
                    values, [0.025, 0.975]
                )

                # Separate macro and class-specific families.
                family_size = (
                    len(names) * len(METRICS)
                    if label == "MACRO"
                    else len(names) * len(METRICS) * 5
                )

                tail = 0.025 / family_size

                adj_lo, adj_hi = np.quantile(
                    values, [tail, 1 - tail]
                )

                rows.append({
                    "family": family,
                    "component": name,
                    "class": label,
                    "metric": metric,
                    "contribution": point[g, c, k],
                    "lower_95": lo,
                    "upper_95": hi,
                    "family_size": family_size,
                    "adjusted_lower": adj_lo,
                    "adjusted_upper": adj_hi,
                    "adjusted_excludes_zero": (
                        adj_lo > 0 or adj_hi < 0
                    ),
                    "bootstrap_se": values.std(ddof=1),
                })

    return pd.DataFrame(rows)


def main():
    # Recover matched predictions before decomposing diagnostic performance.
    start = perf_counter()

    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=== X1 WAVEFORM SHAPLEY DECOMPOSITION ===")

    patients, y, valid, predictions = load_predictions()

    matrix = shapley_matrix()
    interactions, interaction_names = interaction_matrix()

    plans = ranking_plans(y, valid, predictions)

    base = calculate(
        np.ones(len(patients), dtype=float),
        plans,
    )

    verify(y, valid, predictions, base)

    phi = decompose(matrix, base)
    pairwise = decompose(interactions, base)

    np.testing.assert_allclose(
        phi.sum(axis=0),
        base[7] - base[0],
        atol=1e-12,
    )

    print("PASS | Exact Shapley efficiency")

    for k, metric in enumerate(METRICS):
        print(f"\n=== {metric} CONTRIBUTIONS ===")

        table = pd.DataFrame(
            phi[:, :, k].T,
            index=[*CLASSES, "MACRO"],
            columns=GROUPS,
        )

        table["total_gain"] = (
            base[7, :, k] - base[0, :, k]
        )

        print(table.round(6).to_string())

        table.to_csv(
            OUTPUT / f"{metric.lower()}_decomposition.csv"
        )

    group, unique = pd.factorize(patients)

    n = len(unique)
    rng = np.random.default_rng(SEED)

    draws = np.empty((N_BOOT, 8, 6, 2))

    print("\n=== PAIRED PATIENT BOOTSTRAP ===")

    for i in range(N_BOOT):
        counts = np.bincount(
            rng.integers(n, size=n),
            minlength=n,
        )

        draws[i] = calculate(
            counts[group].astype(float),
            plans,
        )

        if (i + 1) % 500 == 0:
            elapsed = perf_counter() - start
            eta = elapsed / (i + 1) * (N_BOOT - i - 1)

            print(
                f"Bootstrap {i + 1}/{N_BOOT} | "
                f"{elapsed / 60:.2f} min | "
                f"ETA {eta / 60:.2f} min",
                flush=True,
            )

    phi_draws = decompose(matrix, draws)

    interaction_draws = decompose(
        interactions, draws
    )

    np.testing.assert_allclose(
        phi_draws.sum(axis=1),
        draws[:, 7] - draws[:, 0],
        atol=1e-12,
    )

    print("PASS | All bootstrap decompositions verified")

    results = summarize(
        phi,
        phi_draws,
        GROUPS,
        "shapley",
    )

    interaction_results = summarize(
        pairwise,
        interaction_draws,
        interaction_names,
        "interaction",
    )

    results.to_csv(
        OUTPUT / "shapley_results.csv",
        index=False,
    )

    interaction_results.to_csv(
        OUTPUT / "interaction_results.csv",
        index=False,
    )

    np.savez_compressed(
        OUTPUT / "bootstrap_distributions.npz",
        base=base,
        shapley=phi_draws,
        interactions=interaction_draws,
        components=np.asarray(GROUPS),
        classes=np.asarray((*CLASSES, "MACRO")),
        metrics=np.asarray(METRICS),
    )

    print("\n=== MACRO SHAPLEY RESULTS ===")

    print(
        results[results["class"] == "MACRO"]
        .round(6)
        .to_string(index=False)
    )

    print("\n=== CLASS-SPECIFIC SHAPLEY RESULTS ===")

    print(
        results[results["class"] != "MACRO"]
        .round(6)
        .to_string(index=False)
    )

    print("\n=== MACRO INTERACTIONS ===")

    print(
        interaction_results[
            interaction_results["class"] == "MACRO"
        ]
        .round(6)
        .to_string(index=False)
    )

    print("\n=== ADJUSTED SIGNIFICANT INTERACTIONS ===")

    print(
        interaction_results[
            interaction_results["adjusted_excludes_zero"]
        ]
        .round(6)
        .to_string(index=False)
    )

    elapsed = perf_counter() - start

    configuration = {
        "source": str(ROOT),
        "strategy": STRATEGY,
        "groups": GROUPS,
        "views": VIEWS,
        "bootstrap_draws": N_BOOT,
        "seed": SEED,
        "patients": n,
        "elapsed_seconds": elapsed,
    }

    (OUTPUT / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    (OUTPUT / "DONE.txt").write_text(
        f"Completed {N_BOOT} bootstrap draws\n"
    )

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")
    print(f"DONE | {OUTPUT}")


if __name__ == "__main__":
    main()