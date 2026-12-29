"""Estimate patient-clustered uncertainty in compressed TCG predictions."""

import fcntl
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

SOURCE = Path(
    'results/raw_tensor_compression'
)

ROOT = Path("results/compression_statistics_v1")

BITS = (32, 16, 12, 10, 8, 6, 4)
DRAWS = 10000
BATCH = 32


def ranking_plan(y, p, eligible):
    """Prepare tied-score groups for weighted ranking metrics."""

    idx = np.flatnonzero(eligible)
    idx = idx[np.argsort(-p[idx], kind="stable")]

    starts = np.r_[0, np.flatnonzero(np.diff(p[idx])) + 1]

    return idx, starts, y[idx].astype(float)


def weighted_scores(weights, plan):
    """Compute weighted AUROC and AP with exact tie handling."""

    idx, starts, y = plan
    w = weights[:, idx]

    pos = np.add.reduceat(w * y, starts, axis=1)
    neg = np.add.reduceat(w * (1 - y), starts, axis=1)

    tp = np.cumsum(pos, axis=1)
    fp = np.cumsum(neg, axis=1)

    positives = tp[:, -1]
    negatives = fp[:, -1]

    if np.any(positives == 0) or np.any(negatives == 0):
        raise ValueError("Bootstrap sample lacks an outcome class.")

    # Award half credit for positive-negative score ties.
    auc = (
        neg * (tp - 0.5 * pos)
    ).sum(axis=1) / (positives * negatives)

    precision = np.divide(
        tp,
        tp + fp,
        out=np.zeros_like(tp),
        where=(tp + fp) > 0,
    )

    ap = (precision * pos).sum(axis=1) / positives

    return np.stack([auc, ap], axis=1)


def main():
    """Compare all compression precisions against frozen inference."""

    start = perf_counter()

    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / ".lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    out = Path("results/compression_statistics")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Results already exist: {out}")
    out.mkdir()

    print("=== C2-S COMPRESSION STATISTICS ===")
    print("Output:", out)

    predictions = {}

    # Verify identical ECGs, labels and eligibility across precisions.
    for bits in BITS:
        with np.load(SOURCE / f"predictions_{bits}bit.npz") as z:
            if bits == 32:
                ids = z["ecg_id"]
                patients = z["patient_id"]
                y = z["actual"]
                eligible = z["eligible"].astype(bool)
                classes = z["classes"]
            else:
                for key, expected in [
                    ("ecg_id", ids),
                    ("patient_id", patients),
                    ("actual", y),
                    ("eligible", eligible),
                    ("classes", classes),
                ]:
                    np.testing.assert_array_equal(z[key], expected)

            predictions[bits] = z["probabilities"].astype(float)

    assert len(np.unique(ids)) == len(ids)
    assert np.isfinite(patients).all()

    unique, inverse = np.unique(patients, return_inverse=True)

    print("ECGs:", len(ids))
    print("Patients:", len(unique))

    plans = {}

    for bits, p in predictions.items():
        assert np.isfinite(p).all()
        assert np.all((p >= 0) & (p <= 1))

        plans[bits] = [
            ranking_plan(y[:, c], p[:, c], eligible[:, c])
            for c in range(len(classes))
        ]

    def calculate(weights):
        # Apply identical patient weights to every model.
        result = []

        for bits in BITS:
            scores = np.stack([
                weighted_scores(weights, plan)
                for plan in plans[bits]
            ], axis=1)

            result.append(np.concatenate([
                scores,
                scores.mean(axis=1, keepdims=True),
            ], axis=1))

        return np.stack(result, axis=1)

    point = calculate(np.ones((1, len(ids))))[0]

    # Verify optimized computations against sklearn.
    for j, bits in enumerate(BITS):
        for c in range(len(classes)):
            mask = eligible[:, c]

            truth = y[mask, c]
            scores = predictions[bits][mask, c]

            expected = [
                roc_auc_score(truth, scores),
                average_precision_score(truth, scores),
            ]

            np.testing.assert_allclose(
                point[j, c], expected, atol=1e-10, rtol=0
            )

    print("PASS | All ranking metrics reproduced")

    rng = np.random.default_rng(42)

    draws = []

    # Resample patients rather than individual ECG recordings.
    for begin in range(0, DRAWS, BATCH):
        n = min(BATCH, DRAWS - begin)

        counts = rng.multinomial(
            len(unique),
            np.full(len(unique), 1 / len(unique)),
            size=n,
        )

        weights = counts[:, inverse].astype(float)
        scores = calculate(weights)

        draws.append(scores[:, 1:] - scores[:, :1])

        if begin // BATCH % 16 == 0 or begin + n == DRAWS:
            print(f"Bootstrap {begin+n}/{DRAWS}")

    draws = np.concatenate(draws)

    delta = point[1:] - point[:1]
    se = draws.std(axis=0, ddof=1)

    # Construct simultaneous intervals across all 72 contrasts.
    standardized = np.divide(
        draws - delta,
        se,
        out=np.zeros_like(draws),
        where=se > 0,
    )

    maximum = np.abs(standardized).reshape(DRAWS, -1).max(axis=1)
    critical = np.quantile(maximum, 0.95)

    rows = []

    for b, bits in enumerate(BITS[1:]):
        for c, label in enumerate([*classes, "MACRO"]):
            for m, metric in enumerate(["AUROC", "AP"]):
                effect = delta[b, c, m]

                low = effect - critical * se[b, c, m]
                high = effect + critical * se[b, c, m]

                rows.append({
                    "bits": bits,
                    "class": label,
                    "metric": metric,
                    "original": point[0, c, m],
                    "compressed": point[b+1, c, m],
                    "delta": effect,
                    "adjusted_lower": low,
                    "adjusted_upper": high,
                    "significant_loss": high < 0,
                    "significant_gain": low > 0,
                })

    results = pd.DataFrame(rows)

    results.to_csv(out / "paired_bootstrap.csv", index=False)

    np.savez_compressed(
        out / "bootstrap_distributions.npz",
        differences=draws,
        bits=np.array(BITS[1:]),
        classes=np.array([*classes, "MACRO"]),
    )

    print("\n=== MACRO PERFORMANCE ===")
    print(results[results["class"] == "MACRO"]
          .round(7).to_string(index=False))

    print("\n=== HYP PERFORMANCE ===")
    print(results[results["class"] == "HYP"]
          .round(7).to_string(index=False))

    print("\n=== SIGNIFICANT DEGRADATIONS ===")
    losses = results[results.significant_loss]

    if len(losses):
        print(losses.round(7).to_string(index=False))
    else:
        print("None after simultaneous adjustment.")

    print("\n=== FINAL VERIFICATION ===")
    print("Bootstrap draws:", DRAWS)
    print("Statistical contrasts:", len(results))
    print("Critical value:", round(critical, 6))
    print("Significant losses:", len(losses))
    print("Original predictions unchanged.")

    elapsed = (perf_counter() - start) / 60

    (out / "DONE.txt").write_text(
        f"Draws: {DRAWS}\nContrasts: {len(results)}\n"
    )

    print(f"Elapsed: {elapsed:.2f} minutes")
    print("DONE |", out)


if __name__ == "__main__":
    main()
