"""Paired patient bootstrap for frozen SSL compression and attribution."""

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from experiments.representation.compression_statistics import (
    ranking_plan, weighted_scores,
)

SOURCE = Path('results/ssl_compression_transfer')
ROOT = Path("results/ssl_compression_statistics_v1")

NAMES = ("raw", "uniform_8", "joint_8", "uniform_10", "joint_10")
CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

PAIRS = [(v, "raw") for v in NAMES[1:]] + [
    ("joint_8", "uniform_8"),
    ("joint_10", "uniform_10"),
]

DRAWS = 10000
BATCH = 32


def simultaneous(names, point, draws):
    """Construct simultaneous maximum-statistic confidence intervals."""
    assert draws.shape == (DRAWS, len(point))
    assert np.isfinite(draws).all()
    assert np.isfinite(point).all()

    sd = draws.std(axis=0, ddof=1)

    z = np.divide(
        draws - point,
        sd,
        out=np.zeros_like(draws),
        where=sd > 0,
    )

    critical = np.quantile(np.max(np.abs(z), axis=1), .95)
    lo = point - critical * sd
    hi = point + critical * sd

    return pd.DataFrame({
        "comparison": names,
        "difference": point,
        "adjusted_lower": np.where(sd > 0, lo, np.nan),
        "adjusted_upper": np.where(sd > 0, hi, np.nan),
        "excludes_zero": (sd > 0) & ((lo > 0) | (hi < 0)),
    })


def diagnostic(out):
    predictions = {}

    # Verify identical evaluation cohorts across compression variants.
    for name in NAMES:
        with np.load(SOURCE / f"{name}.npz", allow_pickle=False) as z:
            if name == "raw":
                ids, patients = z["ecg_id"], z["patient_id"]
                y = z["actual"]
                e = z["eligible"].astype(bool)
                sample = z["explanation_indices"]

            for key, expected in (
                ("ecg_id", ids),
                ("patient_id", patients),
                ("actual", y),
                ("eligible", e),
                ("classes", CLASSES),
                ("seeds", np.arange(42, 47)),
                ("explanation_indices", sample),
            ):
                np.testing.assert_array_equal(z[key], expected)

            p = z["probabilities"].astype(float)
            assert p.shape == y.shape
            assert np.isfinite(p).all()
            assert ((p >= 0) & (p <= 1)).all()
            predictions[name] = p

    assert len(ids) == len(np.unique(ids)) == 2146

    unique, inverse = np.unique(patients, return_inverse=True)

    assert len(unique) == 1917
    assert np.isfinite(patients).all()
    assert np.isin(y[e], [0, 1]).all()

    plans = {
        v: [
            ranking_plan(y[:, j], p[:, j], e[:, j])
            for j in range(5)
        ]
        for v, p in predictions.items()
    }

    # Independently verify ranking calculations against scikit-learn.
    for v, p in predictions.items():
        for j, plan in enumerate(plans[v]):
            mask = e[:, j]

            expected = [
                roc_auc_score(y[mask, j], p[mask, j]),
                average_precision_score(y[mask, j], p[mask, j]),
            ]

            np.testing.assert_allclose(
                weighted_scores(np.ones((1, len(ids))), plan)[0],
                expected,
                atol=1e-10,
                rtol=0,
            )

    print("PASS | Cohort, alignment and 25 ranking-metric pairs")

    ref = predictions["raw"]

    errors = {
        v: np.stack([
            (np.abs(p - ref) * e).sum(axis=1),
            (((p >= .5) != (ref >= .5)) & e).sum(axis=1),
        ], axis=1)
        for v, p in predictions.items()
    }

    denom = e.sum(axis=1)

    names = [
        f"{a}-{b} {task} {metric}"
        for a, b in PAIRS
        for task in (*CLASSES, "MACRO")
        for metric in ("AUROC", "AP")
    ]

    names += [
        f"{a}-{b} {metric}"
        for a, b in PAIRS[-2:]
        for metric in ("probability_MAE", "decision_flip_rate")
    ]

    def calc(w):
        scores = {}

        for v, plan in plans.items():
            s = np.stack(
                [weighted_scores(w, q) for q in plan],
                axis=1,
            )

            scores[v] = np.concatenate(
                [s, s.mean(axis=1, keepdims=True)],
                axis=1,
            )

        ranking = [
            (scores[a] - scores[b]).reshape(len(w), -1)
            for a, b in PAIRS
        ]

        drift = [
            (w @ (errors[a] - errors[b])) / (w @ denom)[:, None]
            for a, b in PAIRS[-2:]
        ]

        return np.concatenate(ranking + drift, axis=1)

    point = calc(np.ones((1, len(ids)), dtype=float))[0]

    rng = np.random.default_rng(42)
    chunks = []

    # Resample patients jointly across every model and precision.
    for i in range(0, DRAWS, BATCH):
        n = min(BATCH, DRAWS - i)

        w = rng.multinomial(
            len(unique),
            np.full(len(unique), 1 / len(unique)),
            size=n,
        )

        chunks.append(calc(w[:, inverse].astype(float)))

        if i // BATCH % 32 == 0 or i + n == DRAWS:
            print(f"Bootstrap {i+n}/{DRAWS}")

    draws = np.concatenate(chunks)
    result = simultaneous(names, point, draws)

    result.to_csv(out / "diagnostic_statistics.csv", index=False)

    np.savez_compressed(
        out / "diagnostic_bootstrap.npz",
        names=np.array(names),
        point=point,
        draws=draws,
    )

    print("=== DIAGNOSTIC | MACRO, HYP AND DRIFT ===")

    keep = result.comparison.str.contains("MACRO|HYP|MAE|flip_rate")

    print(result[keep].round(7).to_string(index=False))
    print(
        "Diagnostic contrasts:", len(result),
        "| Adjusted intervals excluding zero:",
        int(result.excludes_zero.sum()),
    )

    return ids, patients, e, sample


def attribution(out, ids, patients, e, sample):
    assert len(sample) == len(np.unique(patients[sample])) == 128

    phis = {}

    for name in NAMES:
        with np.load(
            SOURCE / f"shapley_{name}.npz",
            allow_pickle=False,
        ) as z:
            np.testing.assert_array_equal(z["ecg_id"], ids[sample])
            np.testing.assert_array_equal(z["patient_id"], patients[sample])
            np.testing.assert_array_equal(z["classes"], CLASSES)
            np.testing.assert_array_equal(z["seeds"], np.arange(42, 47))

            phi = z["shapley"].astype(float)

        assert phi.shape == (128, 5, 12)
        assert np.isfinite(phi).all()
        phis[name] = phi

    ref = phis["raw"]
    ref_l1 = np.abs(ref).sum(axis=-1)
    ref_norm = np.linalg.norm(ref, axis=-1)

    # Restrict comparisons to common, defined attribution directions.
    keep = e[sample] & (ref_l1 > 1e-12)

    for p in phis.values():
        keep &= ref_norm * np.linalg.norm(p, axis=-1) > 1e-15

    scores = {}

    for name, p in phis.items():
        cosine = (ref * p).sum(axis=-1) / np.maximum(
            ref_norm * np.linalg.norm(p, axis=-1),
            1e-15,
        )

        rel = np.abs(p - ref).sum(axis=-1) / np.maximum(
            ref_l1,
            1e-12,
        )

        change = (
            np.abs(p).argmax(axis=-1)
            != np.abs(ref).argmax(axis=-1)
        )

        d = np.stack([
            1 - np.clip(cosine, -1, 1),
            rel,
            change,
        ], axis=-1)

        scores[name] = np.where(keep[..., None], d, 0)

    counts = keep.sum(axis=1)
    valid = counts > 0

    values = np.concatenate([
        (scores[a] - scores[b]).sum(axis=1)[valid]
        / counts[valid, None]
        for a, b in PAIRS[-2:]
    ], axis=1)

    names = [
        f"{a}-{b} {metric}"
        for a, b in PAIRS[-2:]
        for metric in (
            "cosine_error",
            "relative_L1",
            "top_lead_disagreement",
        )
    ]

    n = len(values)
    rng = np.random.default_rng(42)
    chunks = []

    for i in range(0, DRAWS, 100):
        w = rng.multinomial(
            n,
            np.full(n, 1 / n),
            size=min(100, DRAWS - i),
        )

        chunks.append(w @ values / n)

    draws = np.concatenate(chunks)
    point = values.mean(axis=0)
    result = simultaneous(names, point, draws)

    result.to_csv(out / "attribution_statistics.csv", index=False)

    np.savez_compressed(
        out / "attribution_bootstrap.npz",
        names=np.array(names),
        point=point,
        draws=draws,
    )

    print("=== ATTRIBUTION | NEGATIVE FAVORS ADAPTIVE ===")
    print("Patients:", n, "| Eligible class/patient pairs:", int(keep.sum()))
    print(result.round(7).to_string(index=False))
    print(
        "Attribution contrasts:", len(result),
        "| Adjusted intervals excluding zero:",
        int(result.excludes_zero.sum()),
    )


def main():
    out = Path("results/ssl_compression_statistics")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Results already exist: {out}")
    out.mkdir(parents=True)

    attribution(out, *diagnostic(out))

    (out / "DONE.txt").write_text(
        f"Bootstrap draws: {DRAWS}\n"
    )

    print("DONE |", out)


if __name__ == "__main__":
    main()
