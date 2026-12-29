"""Evaluate invariant Transformer performance and prediction stability."""

import time
import fcntl
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    brier_score_loss,
)


SOURCE = Path(
    'results/invariant_transformer'
)

BASE = Path("results/ac13_statistics_v1")

DRAWS = 10000
BATCH = 64
SEED = 42015

MODELS = ("ordered", "invariant")
METRICS = ("AUROC", "AP", "F1", "Brier")


def load_model(name):
    path = SOURCE / f"{name}_ensemble.npz"

    with np.load(path, allow_pickle=False) as archive:
        data = {
            key: archive[key].copy()
            for key in archive.files
        }

    p = data["probabilities"]

    if p.shape != (2146, 5):
        raise ValueError(
            f"Unexpected prediction shape {p.shape}"
        )

    if not np.isfinite(p).all():
        raise ValueError("Nonfinite predictions.")

    if ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probability range.")

    np.testing.assert_allclose(
        p,
        data["seed_probabilities"].mean(
            axis=0, dtype=np.float64
        ),
        rtol=1e-7,
        atol=1e-8,
    )

    return data


def verify(a, b):
    for key in (
        "ecg_id",
        "patient_id",
        "actual",
        "eligible",
        "classes",
        "seeds",
        "exchanged",
    ):
        np.testing.assert_array_equal(a[key], b[key])

    if len(np.unique(a["ecg_id"])) != 2146:
        raise ValueError("Duplicate ECG identifiers.")

    if len(np.unique(a["patient_id"])) != 1917:
        raise ValueError("Unexpected patient count.")

    np.testing.assert_array_equal(
        a["eligible"].sum(axis=0),
        [2145, 2145, 2145, 2145, 2133],
    )

    np.testing.assert_array_equal(
        a["actual"].sum(axis=0),
        [495, 268, 540, 955, 515],
    )

    print("PASS | ECG identity")
    print("PASS | Patient alignment")
    print("PASS | Diagnostic targets")
    print("PASS | Eligibility masks")
    print("PASS | Five-seed ensembles")


def prepare(y, p, eligible, patient_index):
    # Precompute tied-score groups for weighted bootstrap metrics.
    idx = np.flatnonzero(eligible)

    idx = idx[
        np.argsort(-p[idx], kind="stable")
    ]

    scores = p[idx]
    target = y[idx].astype(np.float64)

    starts = np.r_[
        0,
        np.flatnonzero(np.diff(scores)) + 1,
    ]

    return {
        "target": target,
        "scores": scores,
        "patient": patient_index[idx],
        "starts": starts,
        "positive": (scores >= 0.5).astype(float),
        "squared_error": (scores - target) ** 2,
    }


def weighted(prepared, weights):
    y = prepared["target"]
    w = weights[:, prepared["patient"]]

    k = prepared["starts"]

    positives = np.add.reduceat(
        w * y, k, axis=1
    )

    negatives = (
        np.add.reduceat(w, k, axis=1)
        - positives
    )

    tp = positives.cumsum(axis=1)
    fp = negatives.cumsum(axis=1)

    total_pos = tp[:, -1]
    total_neg = fp[:, -1]

    if (total_pos <= 0).any() or (total_neg <= 0).any():
        raise ValueError("Degenerate bootstrap sample.")

    # Count tied positive-negative pairs with half credit.
    auc = (
        negatives * (tp - 0.5 * positives)
    ).sum(axis=1) / (total_pos * total_neg)

    ap = (
        positives * tp / np.maximum(tp + fp, 1.0)
    ).sum(axis=1) / total_pos

    called = prepared["positive"]

    true_positive = (w * y * called).sum(axis=1)
    predicted = (w * called).sum(axis=1)

    f1 = 2 * true_positive / np.maximum(
        total_pos + predicted, 1.0
    )

    brier = (
        w * prepared["squared_error"]
    ).sum(axis=1) / w.sum(axis=1)

    return np.column_stack([auc, ap, f1, brier])


def sklearn_scores(y, p, weights):
    return np.array([
        roc_auc_score(
            y, p, sample_weight=weights
        ),
        average_precision_score(
            y, p, sample_weight=weights
        ),
        f1_score(
            y, p >= 0.5,
            sample_weight=weights,
            zero_division=0,
        ),
        brier_score_loss(
            y, p, sample_weight=weights
        ),
    ])


def evaluate(prepared, weights):
    values = np.stack(
        [weighted(item, weights) for item in prepared],
        axis=1,
    )

    macro = values.mean(axis=1, keepdims=True)

    return np.concatenate(
        [macro, values], axis=1
    )


def validate_metrics(data, prepared, inverse, n_patients):
    rng = np.random.default_rng(SEED)

    for repeat in range(3):
        if repeat == 0:
            weights = np.ones(n_patients)
        else:
            weights = rng.multinomial(
                n_patients,
                np.full(n_patients, 1 / n_patients),
            ).astype(float)

        for j in range(5):
            mask = data["eligible"][:, j]

            expected = sklearn_scores(
                data["actual"][mask, j],
                data["probabilities"][mask, j],
                weights[inverse[mask]],
            )

            actual = weighted(
                prepared[j], weights[None, :]
            )[0]

            np.testing.assert_allclose(
                actual,
                expected,
                atol=1e-10,
                rtol=1e-10,
            )


def symmetry(data, name):
    p = data["probabilities"]
    q = data["transformed"]

    a = data["pooling"]
    b = data["transformed_pooling"]

    valid = data["exchanged"] > 0
    eligible = data["eligible"] & valid[:, None]

    if not np.isfinite(q).all():
        raise ValueError("Invalid transformed predictions.")

    delta = np.abs(p - q)

    flips = (p >= 0.5) != (q >= 0.5)
    flips &= eligible

    confident = flips & (
        np.abs(p - 0.5) >= 0.10
    )

    top_original = np.argmax(a, axis=1)
    top_changed = np.argmax(b, axis=1)

    row = {
        "model": name,
        "tested_ecgs": int(valid.sum()),
        "eligible_decisions": int(eligible.sum()),
        "mean_probability_change": delta[eligible].mean(),
        "median_probability_change": np.median(
            delta[eligible]
        ),
        "p95_probability_change": np.percentile(
            delta[eligible], 95
        ),
        "maximum_probability_change": delta[eligible].max(),
        "decision_flips": int(flips.sum()),
        "decision_flip_pct": 100 * flips.sum() / eligible.sum(),
        "changed_ECGs": int(flips.any(axis=1).sum()),
        "changed_ECG_pct": (
            100 * flips.any(axis=1).sum() / valid.sum()
        ),
        "confident_flips": int(confident.sum()),
        "mean_pooling_change": np.abs(
            a[valid] - b[valid]
        ).mean(),
        "maximum_pooling_change": np.abs(
            a[valid] - b[valid]
        ).max(),
        "top_lead_changed_pct": (
            100 * np.mean(
                top_original[valid] != top_changed[valid]
            )
        ),
    }

    if name == "invariant":
        if (
            row["decision_flips"] != 0
            or row["maximum_probability_change"] > 1e-6
            or row["maximum_pooling_change"] > 1e-6
        ):
            raise RuntimeError(
                "Invariant architecture verification failed."
            )

    return row


def main():
    start = time.perf_counter()

    BASE.mkdir(parents=True, exist_ok=True)

    lock = (BASE / ".lock").open("a")

    try:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError:
        raise RuntimeError("AC13-B is already running.")

    if not (SOURCE / "DONE.txt").exists():
        raise RuntimeError("AC13 has not completed.")

    output = Path("results/invariant_transformer_statistics")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Results already exist: {output}")

    output.mkdir()

    print("=== AC13-B STATISTICAL VERIFICATION ===")
    print("Output:", output)

    data = {
        name: load_model(name)
        for name in MODELS
    }

    a = data["ordered"]
    b = data["invariant"]

    verify(a, b)

    patients, inverse = np.unique(
        a["patient_id"], return_inverse=True
    )

    n = len(patients)

    classes = ["MACRO"] + list(a["classes"])

    print("Validation ECGs:", len(a["ecg_id"]))
    print("Validation patients:", n)

    prepared = {}

    for name in MODELS:
        model = data[name]

        prepared[name] = [
            prepare(
                model["actual"][:, j],
                model["probabilities"][:, j],
                model["eligible"][:, j],
                inverse,
            )
            for j in range(5)
        ]

        validate_metrics(
            model, prepared[name], inverse, n
        )

    print("PASS | Weighted metrics match sklearn")
    print("PASS | Patient-cluster resampling")

    print("\n=== SYMMETRY VERIFICATION ===")

    stability = pd.DataFrame([
        symmetry(data[name], name)
        for name in MODELS
    ])

    stability.to_csv(
        output / "symmetry.csv", index=False
    )

    print(
        stability.set_index("model")
        .T.round(9).to_string()
    )

    print("\n=== FIVE-SEED PAIRED COMPARISONS ===")

    seed_rows = []

    for s, seed in enumerate(a["seeds"]):
        values = {}

        for name in MODELS:
            model = data[name]
            scores = []

            for j in range(5):
                mask = model["eligible"][:, j]

                scores.append(
                    sklearn_scores(
                        model["actual"][mask, j],
                        model["seed_probabilities"][s, mask, j],
                        np.ones(mask.sum()),
                    )
                )

            values[name] = np.mean(scores, axis=0)

        difference = (
            values["invariant"] - values["ordered"]
        )

        seed_rows.append({
            "seed": int(seed),
            **{
                f"delta_{metric}": difference[j]
                for j, metric in enumerate(METRICS)
            },
        })

    seeds = pd.DataFrame(seed_rows)

    seeds.to_csv(
        output / "seed_differences.csv",
        index=False,
    )

    print(seeds.round(7).to_string(index=False))

    unit_weights = np.ones((1, n))

    ordered = evaluate(
        prepared["ordered"], unit_weights
    )[0]

    invariant = evaluate(
        prepared["invariant"], unit_weights
    )[0]

    difference = invariant - ordered

    print("\n=== ENSEMBLE PERFORMANCE ===")

    performance = []

    for i, label in enumerate(classes):
        for j, metric in enumerate(METRICS):
            performance.append({
                "class": label,
                "metric": metric,
                "ordered": ordered[i, j],
                "invariant": invariant[i, j],
                "difference": difference[i, j],
            })

    performance = pd.DataFrame(performance)

    performance.to_csv(
        output / "performance.csv", index=False
    )

    print(performance.round(7).to_string(index=False))

    print("\n=== PAIRED PATIENT BOOTSTRAP ===")

    rng = np.random.default_rng(SEED)

    draws = np.empty(
        (DRAWS, len(classes), len(METRICS)),
        dtype=np.float64,
    )

    probabilities = np.full(n, 1 / n)
    boot_start = time.perf_counter()

    for begin in range(0, DRAWS, BATCH):
        end = min(begin + BATCH, DRAWS)

        weights = rng.multinomial(
            n,
            probabilities,
            size=end - begin,
        ).astype(np.float64)

        draws[begin:end] = (
            evaluate(prepared["invariant"], weights)
            - evaluate(prepared["ordered"], weights)
        )

        if end // 500 != begin // 500 or end == DRAWS:
            elapsed = time.perf_counter() - boot_start
            eta = elapsed / end * (DRAWS - end)

            print(
                f"Bootstrap {end}/{DRAWS} | "
                f"{elapsed / 60:.2f} min | "
                f"ETA {eta / 60:.2f} min"
            )

    if not np.isfinite(draws).all():
        raise RuntimeError("Nonfinite bootstrap estimates.")

    np.savez_compressed(
        output / "bootstrap_distributions.npz",
        differences=draws,
        classes=np.asarray(classes),
        metrics=np.asarray(METRICS),
        observed=difference,
        seed=SEED,
    )

    # Simultaneous max-standardized-error intervals.
    standard_error = draws.std(axis=0, ddof=1)

    valid = standard_error > 1e-12

    standardized = np.zeros_like(draws)

    standardized[:, valid] = (
        draws[:, valid] - difference[valid]
    ) / standard_error[valid]

    maximum = np.max(
        np.abs(standardized), axis=(1, 2)
    )

    critical = np.quantile(maximum, 0.95)

    rows = []

    for i, label in enumerate(classes):
        for j, metric in enumerate(METRICS):
            delta = difference[i, j]
            se = standard_error[i, j]

            low, high = np.percentile(
                draws[:, i, j], [2.5, 97.5]
            )

            adjusted_low = delta - critical * se
            adjusted_high = delta + critical * se

            if se > 1e-12:
                adjusted_p = (
                    1 + np.sum(
                        maximum >= abs(delta / se)
                    )
                ) / (DRAWS + 1)
            else:
                adjusted_p = np.nan

            favorable = (
                adjusted_high < 0
                if metric == "Brier"
                else adjusted_low > 0
            )

            rows.append({
                "class": label,
                "metric": metric,
                "ordered": ordered[i, j],
                "invariant": invariant[i, j],
                "difference": delta,
                "lower_95": low,
                "upper_95": high,
                "bootstrap_se": se,
                "adjusted_lower": adjusted_low,
                "adjusted_upper": adjusted_high,
                "adjusted_p": adjusted_p,
                "adjusted_excludes_zero": bool(
                    adjusted_low > 0 or adjusted_high < 0
                ),
                "adjusted_favors_invariant": bool(favorable),
            })

    results = pd.DataFrame(rows)

    results.to_csv(
        output / "paired_bootstrap.csv",
        index=False,
    )

    print("\n=== MULTIPLICITY ADJUSTMENT ===")
    print("Family size:", len(results))
    print("Bootstrap draws:", DRAWS)
    print("Simultaneous critical value:", round(critical, 6))

    print("\n=== ADJUSTED CLASSIFICATION COMPARISONS ===")
    print("Differences are invariant minus ordered.")
    print("Negative Brier differences favor invariance.")

    columns = [
        "class",
        "metric",
        "difference",
        "adjusted_lower",
        "adjusted_upper",
        "adjusted_p",
        "adjusted_favors_invariant",
    ]

    print(
        results[columns].round(7).to_string(index=False)
    )

    print("\n=== SIGNIFICANT IMPROVEMENTS ===")

    significant = results[
        results.adjusted_favors_invariant
    ]

    if significant.empty:
        print("None after simultaneous adjustment.")
    else:
        print(
            significant[columns]
            .round(7)
            .to_string(index=False)
        )

    print("\n=== SIGNIFICANT DEGRADATIONS ===")

    degraded = results[
        results.adjusted_excludes_zero
        & ~results.adjusted_favors_invariant
    ]

    if degraded.empty:
        print("None after simultaneous adjustment.")
    else:
        print(
            degraded[columns]
            .round(7)
            .to_string(index=False)
        )

    elapsed = time.perf_counter() - start

    (output / "DONE.txt").write_text(
        f"Patients: {n}\n"
        f"Bootstrap draws: {DRAWS}\n"
        f"Contrasts: {len(results)}\n"
        f"Elapsed seconds: {elapsed:.3f}\n"
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Patient clusters:", n)
    print("Statistical contrasts:", len(results))
    print("Significant improvements:", len(significant))
    print("Significant degradations:", len(degraded))
    print("Original predictions unchanged.")
    print("Elapsed minutes:", round(elapsed / 60, 2))
    print("DONE |", output)


if __name__ == "__main__":
    main()
