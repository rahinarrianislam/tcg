"""Evaluate Transformer attention reproducibility across training seeds."""

from datetime import datetime
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


ROOT = Path('results/ac15_hierarchical_v1/514dfbf2741ce8cd41a8')

OUT = (
    Path("results/x3_attention_stability_v1")
    / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

MODEL = "H_physiological"
CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]
SEEDS = [42, 43, 44, 45, 46]
DRAWS = 10000
BATCH = 100

PAIRS = list(combinations(range(5), 2))


def locate(filename):
    """Require exactly one matching prediction archive."""

    files = list(ROOT.rglob(filename))

    if len(files) != 1:
        raise RuntimeError(
            f"Expected one {filename}, found {len(files)}"
        )

    return files[0]


def pair_agreement(x):
    """Average dot products over all ten seed pairs."""

    # Expand the squared sum to avoid explicitly evaluating
    # every pair of seeds for every bootstrap sample.
    return (
        (x.sum(axis=1) ** 2 - (x * x).sum(axis=1))
        .sum(axis=-1)
        / 20
    )


def main():
    start = perf_counter()

    OUT.mkdir(parents=True, exist_ok=False)

    print("=== X3-A TRANSFORMER ATTENTION STABILITY ===")
    print("Output:", OUT)

    # Load the original validation ensemble.
    with np.load(locate(f"{MODEL}_ensemble.npz")) as z:
        ids = z["ecg_id"]
        patients = z["patient_id"]
        actual = z["actual"]
        eligible = z["eligible"].astype(bool)
        ensemble = z["probabilities"]
        expected = z["seed_probabilities"]
        expected_attention = z["attention"]

        assert z["classes"].tolist() == CLASSES
        assert z["seeds"].tolist() == SEEDS

    assert len(ids) == 2146
    assert len(np.unique(ids)) == len(ids)
    assert np.isfinite(patients).all()
    assert actual.shape == eligible.shape == (2146, 5)

    attention = []
    predictions = []

    # Verify each archived seed against the ensemble identities.
    for seed in SEEDS:
        with np.load(locate(f"{MODEL}_seed{seed}.npz")) as z:
            np.testing.assert_array_equal(z["ecg_id"], ids)

            attention.append(
                z["attention"].astype(np.float64)
            )

            predictions.append(
                z["probabilities"].astype(np.float64)
            )

    a = np.stack(attention)
    p = np.stack(predictions)

    assert a.shape == (5, 2146, 5, 12)
    assert p.shape == (5, 2146, 5)
    assert np.isfinite(a).all()
    assert np.isfinite(p).all()
    assert (a >= 0).all()
    assert ((p >= 0) & (p <= 1)).all()

    np.testing.assert_allclose(
        a.sum(axis=-1), 1, atol=2e-6
    )

    np.testing.assert_allclose(
        p, expected, atol=1e-7
    )

    np.testing.assert_allclose(
        p.mean(axis=0), ensemble, atol=1e-6
    )

    np.testing.assert_allclose(
        a.mean(axis=0), expected_attention, atol=1e-6
    )

    # Remove floating-point normalization error.
    a /= a.sum(axis=-1, keepdims=True)

    unique, ix, counts = np.unique(
        patients,
        return_inverse=True,
        return_counts=True,
    )

    P = len(unique)
    assert P == 1917

    print("\n=== DATA VERIFICATION ===")
    print("PASS | ECG identities")
    print("PASS | Individual seed predictions")
    print("PASS | Ensemble attention reproduction")
    print("PASS | Attention normalization")
    print("Attention shape:", a.shape)
    print("Patients:", P)
    print("Seed pairs:", len(PAIRS))

    def pool(x):
        """Give each patient equal weight across recordings."""

        result = np.zeros(
            (P, *x.shape[1:]),
            dtype=np.float64,
        )

        np.add.at(result, ix, x)

        return result / counts.reshape(
            (-1,) + (1,) * (x.ndim - 1)
        )

    # Split tied maximum attention uniformly across leads.
    maxima = np.isclose(
        a,
        a.max(axis=-1, keepdims=True),
        atol=1e-8,
        rtol=0,
    )

    top = maxima / maxima.sum(
        axis=-1, keepdims=True
    )

    agreement = np.zeros((len(ids), 5))
    tv = np.zeros_like(agreement)
    js = np.zeros_like(agreement)
    prediction_delta = np.zeros_like(agreement)

    pair_rows = []

    # Measure both discrete lead rankings and continuous
    # attention disagreement across independent training runs.
    for i, j in PAIRS:
        match = (top[i] * top[j]).sum(axis=-1)

        distance = (
            np.abs(a[i] - a[j]).sum(axis=-1) / 2
        )

        midpoint = (a[i] + a[j]) / 2

        divergence = np.zeros_like(match)

        for distribution in (a[i], a[j]):
            divergence += 0.5 * (
                distribution
                * np.log2(
                    np.maximum(distribution, 1e-15)
                    / np.maximum(midpoint, 1e-15)
                )
            ).sum(axis=-1)

        delta = np.abs(p[i] - p[j])

        agreement += match / 10
        tv += distance / 10
        js += divergence / 10
        prediction_delta += delta / 10

        for k, label in enumerate(CLASSES):
            pair_rows.append({
                "seed_a": SEEDS[i],
                "seed_b": SEEDS[j],
                "class": label,
                "agreement_pct": 100 * pool(match)[:, k].mean(),
                "total_variation": pool(distance)[:, k].mean(),
                "JS_bits": pool(divergence)[:, k].mean(),
                "probability_delta": pool(delta)[:, k].mean(),
            })

    pd.DataFrame(pair_rows).to_csv(
        OUT / "seed_pairs.csv", index=False
    )

    # Quantify concentration without assuming a single
    # dominant lead must exist for every diagnosis.
    entropy = -(
        a * np.log2(np.maximum(a, 1e-15))
    ).sum(axis=-1)

    effective = (2 ** entropy).mean(axis=0)

    sorted_attention = np.sort(a, axis=-1)

    margin = (
        sorted_attention[..., -1]
        - sorted_attention[..., -2]
    ).mean(axis=0)

    ties = (
        maxima.sum(axis=-1) > 1
    ).mean(axis=0)

    obs = pool(agreement)

    # Each patient contributes one distribution per seed
    # describing which lead ranks highest for each class.
    u = np.stack(
        [pool(t) for t in top], axis=1
    )

    within = pair_agreement(u)
    flat = u.reshape(P, -1)

    def estimate(w):
        """Subtract expected agreement between distinct patients."""

        total = w.sum(axis=1, keepdims=True)
        squared = w * w

        pooled = (w @ flat).reshape(-1, 5, 5, 12)

        # Remove all same-patient terms, including repeated
        # copies of a patient in each bootstrap sample.
        numerator = (
            pair_agreement(pooled)
            - squared @ within
        )

        denominator = (
            total ** 2
            - squared.sum(axis=1, keepdims=True)
        )

        background = numerator / denominator
        observed = w @ obs / total

        return observed - background

    point = estimate(np.ones((1, P)))[0]
    observed = obs.mean(axis=0)
    background = observed - point

    # Independently confirm the analytical background control.
    direct = sum(
        (
            u[:, i]
            * (
                u[:, j].sum(axis=0)
                - u[:, j]
            )
        ).sum(axis=(0, 2))
        for i, j in PAIRS
    ) / (10 * P * (P - 1))

    np.testing.assert_allclose(
        background, direct, atol=1e-10
    )

    print("PASS | Distinct-patient background control")

    summary = pd.DataFrame({
        "class": CLASSES,
        "agreement_pct": 100 * observed,
        "background_pct": 100 * background,
        "excess_pp": 100 * point,
        "mean_TV": pool(tv).mean(axis=0),
        "mean_JS_bits": pool(js).mean(axis=0),
        "effective_leads": pool(effective).mean(axis=0),
        "top_margin": pool(margin).mean(axis=0),
        "tie_pct": 100 * pool(ties).mean(axis=0),
        "probability_delta": pool(
            prediction_delta
        ).mean(axis=0),
    })

    print("\n=== ATTENTION REPRODUCIBILITY ===")
    print(summary.round(6).to_string(index=False))

    summary.to_csv(
        OUT / "attention_reproducibility.csv",
        index=False,
    )

    # Examine patients with positive diagnostic labels
    # separately as a descriptive subgroup analysis.
    positive_rows = []

    for k, label in enumerate(CLASSES):
        selected = eligible[:, k] & (actual[:, k] == 1)

        frame = pd.DataFrame({
            "patient": patients[selected],
            "agreement_pct": agreement[selected, k] * 100,
            "TV": tv[selected, k],
            "effective_leads": effective[selected, k],
            "probability_delta": prediction_delta[selected, k],
        })

        grouped = frame.groupby("patient").mean()

        positive_rows.append({
            "class": label,
            "ECGs": len(frame),
            "patients": len(grouped),
            **grouped.mean().to_dict(),
        })

    positive = pd.DataFrame(positive_rows)

    print("\n=== REFERENCE-POSITIVE ECGs ===")
    print(positive.round(6).to_string(index=False))

    positive.to_csv(
        OUT / "positive_subgroups.csv", index=False
    )

    # Resample entire patients and recompute both observed
    # and background agreement for every bootstrap draw.
    rng = np.random.default_rng(20261226)

    draws = np.empty((DRAWS, 5))
    probabilities = np.full(P, 1 / P)

    print("\n=== PATIENT-CLUSTERED BOOTSTRAP ===")

    for begin in range(0, DRAWS, BATCH):
        end = min(begin + BATCH, DRAWS)

        weights = rng.multinomial(
            P,
            probabilities,
            size=end - begin,
        ).astype(np.float64)

        draws[begin:end] = estimate(weights)

        if end % 1000 == 0:
            print(f"Bootstrap {end}/{DRAWS}", flush=True)

    assert np.isfinite(draws).all()

    # Simultaneous intervals across the five diagnostic queries.
    se = draws.std(axis=0, ddof=1)

    if np.any(se < 1e-12):
        raise RuntimeError("Degenerate bootstrap endpoint")

    standardized = np.abs(
        (draws - point) / se
    ).max(axis=1)

    critical = np.quantile(standardized, 0.95)

    lower = point - critical * se
    upper = point + critical * se

    adjusted_p = (
        1 + (
            standardized[:, None]
            >= np.abs(point / se)
        ).sum(axis=0)
    ) / (DRAWS + 1)

    results = pd.DataFrame({
        "class": CLASSES,
        "agreement_pct": 100 * observed,
        "background_pct": 100 * background,
        "excess_pp": 100 * point,
        "adjusted_lower_pp": 100 * lower,
        "adjusted_upper_pp": 100 * upper,
        "adjusted_p": adjusted_p,
        "above_background": lower > 0,
    })

    print("\n=== SIMULTANEOUS 95% INTERVALS ===")
    print("Critical value:", round(critical, 6))
    print(results.round(6).to_string(index=False))

    results.to_csv(
        OUT / "paired_bootstrap.csv", index=False
    )

    np.savez_compressed(
        OUT / "bootstrap_distributions.npz",
        excess_agreement=draws,
        classes=np.array(CLASSES),
    )

    elapsed = perf_counter() - start

    (OUT / "DONE.txt").write_text(
        f"ECGs: {len(ids)}\n"
        f"Patients: {P}\n"
        f"Bootstrap draws: {DRAWS}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Training runs evaluated:", len(SEEDS))
    print("Seed pairs:", len(PAIRS))
    print("Patient clusters:", P)
    print("Original predictions unchanged.")
    print("No model retraining performed.")
    print(f"Elapsed: {elapsed:.2f} seconds")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
