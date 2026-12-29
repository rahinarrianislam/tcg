"""Patient-clustered comparison of confirmed variable-lead SSL models."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from experiments.representation.compression_statistics import (
    ranking_plan, weighted_scores,
)

SOURCE = Path('results/variable_lead_transformer')
ORIGINAL = Path('results/self_supervised_learning/C_ssl_ensemble.npz')
ROOT = Path("results/u2_statistics_v1")

MODELS = ("frozen", "full_control", "variable")
CONFIGS = ("all12", "I", "II", "II_V1_V5", "limb6", "chest6")
CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

DRAWS = 10000
BATCH = 32


def main():
    with np.load(ORIGINAL, allow_pickle=False) as z:
        reference = {
            k: z[k] for k in (
                "ecg_id", "patient_id", "actual",
                "eligible", "classes", "seeds",
            )
        }
        original = z["probabilities"].astype(float)

    ids = reference["ecg_id"]
    patients = reference["patient_id"]
    y = reference["actual"]
    e = reference["eligible"].astype(bool)

    assert len(ids) == len(np.unique(ids)) == 2146

    unique, inverse = np.unique(patients, return_inverse=True)

    assert len(unique) == 1917
    assert np.isfinite(patients).all()
    assert y.shape == e.shape == (2146, 5)
    assert np.isin(y[e], [0, 1]).all()

    np.testing.assert_array_equal(reference["classes"], CLASSES)
    np.testing.assert_array_equal(reference["seeds"], np.arange(42, 47))

    # Enforce identical evaluation cohorts and lead configurations.
    predictions = {}

    for model in MODELS:
        path = SOURCE / f"{model}_confirm_ensemble.npz"

        with np.load(path, allow_pickle=False) as z:
            for k, expected in reference.items():
                np.testing.assert_array_equal(z[k], expected)

            configs = tuple(z["configs"].tolist())

            assert len(configs) == len(set(configs)) == 6
            assert set(configs) == set(CONFIGS)

            p = z["probabilities"].astype(float)

            assert p.shape == (6, 2146, 5)
            assert np.isfinite(p).all()
            assert ((p >= 0) & (p <= 1)).all()

            if "seed_probabilities" in z.files:
                sp = z["seed_probabilities"]

                # Locate the seed axis in either supported archive layout
                if sp.shape == (5, 6, 2146, 5):
                    mean = sp.mean(axis=0)
                elif sp.shape == (6, 5, 2146, 5):
                    mean = sp.mean(axis=1)
                else:
                    raise ValueError(f"Unexpected seed array: {sp.shape}")

                np.testing.assert_allclose(
                    p, mean, atol=1e-6, rtol=0,
                )

            for config in CONFIGS:
                predictions[(model, config)] = p[configs.index(config)]

    np.testing.assert_allclose(
        predictions[("frozen", "all12")],
        original,
        atol=1e-5,
        rtol=0,
    )

    print("PASS | Cohort, five seeds and frozen full-lead reproduction")

    keys = list(predictions)

    # Cache score ordering once per model, lead set and class
    plans = {
        k: [
            ranking_plan(y[:, j], p[:, j], e[:, j])
            for j in range(5)
        ]
        for k, p in predictions.items()
    }

    def calculate(w):
        values = []

        for k in keys:
            s = np.stack([
                weighted_scores(w, q) for q in plans[k]
            ], axis=1)

            values.append(np.concatenate([
                s, s.mean(axis=1, keepdims=True),
            ], axis=1))

        return np.stack(values, axis=1)

    # Unit weights recover the original ECG-level estimates
    point = calculate(np.ones((1, len(ids))))[0]

    # Verify optimized ranking metrics independently.
    for i, k in enumerate(keys):
        p = predictions[k]

        for j in range(5):
            mask = e[:, j]

            expected = [
                roc_auc_score(y[mask, j], p[mask, j]),
                average_precision_score(y[mask, j], p[mask, j]),
            ]

            np.testing.assert_allclose(
                point[i, j],
                expected,
                atol=1e-10,
                rtol=0,
            )

    print("PASS | All 180 classwise ranking scores reproduced")

    contrasts = [
        ((a, c), (b, c))
        for a, b in (
            ("variable", "frozen"),
            ("variable", "full_control"),
            ("full_control", "frozen"),
        )
        for c in CONFIGS
    ] + [
        (("variable", c), ("variable", "all12"))
        for c in CONFIGS[1:]
    ]

    left = [keys.index(a) for a, b in contrasts]
    right = [keys.index(b) for a, b in contrasts]

    delta = point[left] - point[right]

    rng = np.random.default_rng(42)
    chunks = []

    # Resample patients jointly across all models and lead sets.
    for i in range(0, DRAWS, BATCH):
        n = min(BATCH, DRAWS - i)

        w = rng.multinomial(
            len(unique),
            np.full(len(unique), 1 / len(unique)),
            size=n,
        )

        # Apply each patient's draw count to all their ECGs
        s = calculate(w[:, inverse].astype(float))
        chunks.append(s[:, left] - s[:, right])

        if i // BATCH % 32 == 0 or i + n == DRAWS:
            print(f"Bootstrap {i+n}/{DRAWS}")

    draws = np.concatenate(chunks)
    assert np.isfinite(draws).all()

    sd = draws.std(axis=0, ddof=1)

    z = np.divide(
        draws - delta,
        sd,
        out=np.zeros_like(draws),
        where=sd > 0,
    )

    # Take the maximum over model comparisons, classes and metrics per draw
    critical = np.quantile(
        np.abs(z).reshape(DRAWS, -1).max(axis=1),
        .95,
    )

    lo = delta - critical * sd
    hi = delta + critical * sd

    # Adjust simultaneously across all 276 contrasts.
    rows = []

    for t, (a, b) in enumerate(contrasts):
        for j, cls in enumerate((*CLASSES, "MACRO")):
            for m, metric in enumerate(("AUROC", "AP")):
                valid = sd[t, j, m] > 0

                rows.append({
                    "candidate": a[0],
                    "candidate_leads": a[1],
                    "reference": b[0],
                    "reference_leads": b[1],
                    "class": cls,
                    "metric": metric,
                    "candidate_score": point[left[t], j, m],
                    "reference_score": point[right[t], j, m],
                    "difference": delta[t, j, m],
                    "adjusted_lower": lo[t, j, m] if valid else np.nan,
                    "adjusted_upper": hi[t, j, m] if valid else np.nan,
                    "excludes_zero": bool(
                        valid and (
                            lo[t, j, m] > 0 or hi[t, j, m] < 0
                        )
                    ),
                })

    result = pd.DataFrame(rows)

    scores = pd.DataFrame([
        {
            "model": model,
            "leads": config,
            "class": cls,
            "AUROC": point[i, j, 0],
            "AP": point[i, j, 1],
        }
        for i, (model, config) in enumerate(keys)
        for j, cls in enumerate((*CLASSES, "MACRO"))
    ])

    out = Path("results/variable_lead_statistics")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Results already exist: {out}")
    out.mkdir(parents=True)

    scores.to_csv(out / "absolute_metrics.csv", index=False)
    result.to_csv(out / "paired_statistics.csv", index=False)

    np.savez_compressed(
        out / "bootstrap_distributions.npz",
        differences=draws,
        contrasts=np.array(contrasts),
        classes=np.array((*CLASSES, "MACRO")),
        metrics=np.array(("AUROC", "AP")),
    )

    print("=== U2 ABSOLUTE MACRO AND HYP ===")

    print(
        scores[scores["class"].isin(["HYP", "MACRO"])]
        .round(6).to_string(index=False)
    )

    print("=== VARIABLE VS FULL CONTROL | MACRO AND HYP ===")

    keep = (
        (result.candidate == "variable")
        & (result.reference == "full_control")
        & result["class"].isin(["MACRO", "HYP"])
    )

    cols = [
        "candidate_leads", "class", "metric", "difference",
        "adjusted_lower", "adjusted_upper", "excludes_zero",
    ]

    print(result.loc[keep, cols].round(6).to_string(index=False))

    print("=== ADJUSTED INTERVALS ===")

    print(
        result.groupby(["candidate", "reference"])
        .excludes_zero.agg(["sum", "count"]).to_string()
    )

    print(f"DONE | {out}")


if __name__ == "__main__":
    main()
