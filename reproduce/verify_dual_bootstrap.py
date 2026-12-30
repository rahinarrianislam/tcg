"""Verify bootstrap results for the dual Transformer experiments."""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/dual_transformer"

DRAWS = 10000
SEED = 20261228
TOL = 2e-6

REFERENCES = (
    "frozen_ssl",
    "equal_fusion",
    "self_fusion",
)

METRICS = (
    "macro_AUROC",
    "macro_AP",
    "HYP_AUROC",
    "HYP_AP",
)

# Load predictions and diagnostic eligibility masks
with np.load(
    RUN / "predictions.npz",
    allow_pickle=False,
) as archive:
    data = {k: archive[k] for k in archive.files}

y = data["actual"]
eligible = data["eligible"]
patients = data["patient_id"]
classes = data["classes"].tolist()

assert classes == [
    "CD", "HYP", "MI", "NORM", "STTC"
]

# Map ECG recordings to independent patient clusters
_, inverse = np.unique(
    patients, return_inverse=True
)

n = len(np.unique(patients))

assert n == 1854
assert len(y) == 2129

names = ("dual",) + REFERENCES

prepared = {}

# Cache eligible targets and predictions for each model
for name in names:
    prepared[name] = []

    for j in range(len(classes)):
        mask = eligible[:, j]

        prepared[name].append((
            mask,
            y[mask, j],
            data[name][mask, j],
        ))

def scores(name, weights):
    values = []

    # Apply patient weights within each eligible diagnostic cohort
    for mask, target, prediction in prepared[name]:
        w = weights[mask]

        auc = roc_auc_score(
            target,
            prediction,
            sample_weight=w,
        )

        ap = average_precision_score(
            target,
            prediction,
            sample_weight=w,
        )

        values.append((auc, ap))

    values = np.asarray(values)

    # Macro and hypertrophy-specific performance
    return np.concatenate([
        values.mean(axis=0),
        values[classes.index("HYP")],
    ])

def contrasts(weights):
    # Evaluate all competing models using shared resampling weights
    dual = scores("dual", weights)

    return np.concatenate([
        dual - scores(reference, weights)
        for reference in REFERENCES
    ])

# Original cohort estimates without bootstrap reweighting
point = contrasts(np.ones(len(y)))

reported = pd.read_csv(
    RUN / "statistical_comparisons.csv"
).set_index(["reference", "metric"])

# Preserve the reference and metric ordering across contrasts
keys = [
    (reference, metric)
    for reference in REFERENCES
    for metric in METRICS
]

expected = reported.loc[keys]

np.testing.assert_allclose(
    point,
    expected["difference"].to_numpy(),
    atol=TOL,
    rtol=0,
)

print("PASS | Original paired point estimates")
print("Patient clusters:", n)
print("Bootstrap draws:", DRAWS)
print("Simultaneous contrasts:", len(keys))

rng = np.random.default_rng(SEED)
# [n_bootstrap_draws x n_contrasts]
draws = np.empty((DRAWS, len(keys)))
probabilities = np.full(n, 1 / n)

started = time.perf_counter()

for begin in range(0, DRAWS, 32):
    end = min(begin + 32, DRAWS)

    # Resample patient clusters with replacement
    cluster_weights = rng.multinomial(
        n,
        probabilities,
        size=end - begin,
    )

    for offset, counts in enumerate(cluster_weights):
        # Propagate patient multiplicities to all associated ECGs
        weights = counts[inverse].astype(float)

        draws[begin + offset] = contrasts(weights)

    if end % 512 == 0 or end == DRAWS:
        elapsed = time.perf_counter() - started
        remaining = elapsed / end * (DRAWS - end)

        print(
            f"Bootstrap {end}/{DRAWS} | "
            f"ETA {remaining / 60:.2f} min",
            flush=True,
        )

assert np.isfinite(draws).all()

# Bootstrap standard errors for each paired contrast
se = draws.std(axis=0, ddof=1)
active = se > 1e-12

# Simultaneous critical value from centered standardized
# maximum deviations across the contrast family
critical = (
    np.quantile(
        np.max(
            np.abs(
                (draws[:, active] - point[active])
                / se[active]
            ),
            axis=1,
        ),
        0.95,
    )
    if active.any() else 0.0
)

# Multiplicity-adjusted simultaneous confidence intervals
lower = point - critical * se
upper = point + critical * se

actual = np.column_stack([
    point, lower, upper
])

columns = [
    "difference",
    "adjusted_lower",
    "adjusted_upper",
]

reference_values = expected[columns].to_numpy()

frame = pd.DataFrame(
    actual,
    index=pd.MultiIndex.from_tuples(
        keys,
        names=["reference", "metric"],
    ),
    columns=columns,
)

print("\n=== INDEPENDENT BOOTSTRAP RESULTS ===")
print(frame.to_string(float_format=lambda x: f"{x:.9f}"))

# Compare independently reproduced statistical estimates
error = np.abs(actual - reference_values)

print("\nCritical value:", critical)
print("Maximum absolute discrepancy:", error.max())
print("Elapsed minutes:",
      (time.perf_counter() - started) / 60)

np.testing.assert_allclose(
    actual,
    reference_values,
    atol=TOL,
    rtol=0,
)

print("PASS | All 12 adjusted confidence intervals")
print("PASS | All 36 statistical values reproduced")
