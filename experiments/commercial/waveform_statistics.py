"""Bootstrap AUROC differences between waveform encodings."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score



ROOT = Path("results/waveform_ablation")
VIEWS = (
    "original", "p", "qrs", "p_qrs", "t",
    "p_t", "qrs_t", "all_grouped", "all_hybrid"
)
SEEDS = (42, 43, 44, 45, 46)
N_BOOT = 10000

plans = []
scores = []
reference = None

for view in VIEWS:
    for seed in SEEDS:
        path = ROOT / f"{view}_seed{seed}.npz"

        with np.load(path, allow_pickle=False) as z:
            keys = ("ecg_id", "patient_id", "actual", "classes")

            if reference is None:
                reference = {k: z[k] for k in keys}

            for k in keys:
                np.testing.assert_array_equal(z[k], reference[k])

            p = z["probabilities"]

        y = reference["actual"]

        assert p.shape == (2146, 5)
        assert ((p >= 0) & (p <= 1)).all()
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)

        scores.append(
            roc_auc_score(y, p, multi_class="ovr")
        )

        # precompute ranking & tied-score boundaries
        for c in range(5):
            # Sort once because resampling changes the weights but preserves rank order.
            order = np.argsort(p[:, c])
            starts = np.r_[
                0, 1 + np.flatnonzero(np.diff(p[order, c]))
            ]
            plans.append((order, starts, y[order] == c))


group, patients = pd.factorize(reference["patient_id"])

assert len(patients) == 1917
assert group.min() >= 0
assert len(np.unique(reference["ecg_id"])) == 2146

np.testing.assert_array_equal(
    reference["classes"], ["CD", "HYP", "MI", "NORM", "STTC"]
)


def auc(weights):
    values = []

    for order, starts, positive in plans:
        w = weights[order]

        # Pool tied scores before counting positive-negative pairs.
        pos = np.add.reduceat(w * positive, starts)
        neg = np.add.reduceat(w * ~positive, starts)

        assert pos.sum() > 0 and neg.sum() > 0

        # allocate half credit to equal prediction scores
        wins = pos @ (np.cumsum(neg) - 0.5 * neg)
        values.append(wins / (pos.sum() * neg.sum()))

    return np.array(values).reshape(9, 5, 5).mean(axis=2)



def contrasts(s):
    o, p, q, pq, t, pt, qt, a, h = s

    return np.array([
        (p-o + pq-q + pt-t + a-qt) / 4,
        (q-o + pq-p + qt-t + a-pt) / 4,
        (t-o + pt-p + qt-q + a-pq) / 4,
        qt-o,
        qt-t,
        a-qt,
        h-qt,
    ])


base = auc(np.ones(len(y)))

# verify all 45 AUROCs against scikit-learn
np.testing.assert_allclose(
    base.ravel(), scores, atol=1e-10
)

print("All 45 AUROC calculations verified.")
print(pd.Series(base.mean(1), index=VIEWS).round(5))

rng = np.random.default_rng(42)
n = len(patients)
draws = []

for i in range(N_BOOT):
    # resample patients while retaining complete ECG histories
    # Use the same patient multiplicities for every waveform encoding.
    counts = np.bincount(
        rng.integers(n, size=n), minlength=n
    )

    s = auc(counts[group])
    draws.append(contrasts(s.mean(1)))

    if (i + 1) % 500 == 0:
        print(f"Bootstrap {i+1}/{N_BOOT}", flush=True)


labels = [
    "P effect",
    "QRS effect",
    "T effect",
    "QRS+T - original",
    "QRS+T - T",
    "All grouped - QRS+T",
    "Hybrid - QRS+T",
]

# Bonferroni adjustment across seven comparisons
tail = 0.025 / len(labels)

lo, hi = np.quantile(draws, [tail, 1-tail], axis=0)

result = pd.DataFrame({
    "delta": contrasts(base.mean(1)),
    "lower": lo,
    "upper": hi,
    "excludes_zero": (lo > 0) | (hi < 0),
}, index=labels)

print("\n=== MULTIPLICITY-ADJUSTED AUROC EFFECTS ===")
print(result.round(6).to_string())

result.to_csv(ROOT / "paired_waveform_effects.csv")

print("\nDONE")