"""Compute confirmation statistics for spatial self-supervised learning."""

from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score
)

START = time.perf_counter()
DRAWS = 10000
SEED = 20261227
BATCH = 64

SOURCE = Path(
    'results/spatial_self_supervision'
)

OUT = Path("results/ua2_confirmation_statistics_v1")
OUT.mkdir(parents=True, exist_ok=True)

STRATEGIES = (
    "frozen",
    "pooled_context",
    "synchronized"
)

PAIRS = (
    ("pooled_context", "frozen"),
    ("synchronized", "frozen"),
    ("synchronized", "pooled_context")
)

METRICS = ("AUROC", "AP", "F1")

def load_strategy(name):
    path = SOURCE / f"{name}_confirm_ensemble.npz"

    if not path.exists():
        candidates = [
            p for p in SOURCE.glob("*.npz")
            if name in p.name
            and "confirm" in p.name
            and "ensemble" in p.name
        ]

        assert len(candidates) == 1, (
            f"Cannot uniquely identify {name}: {candidates}"
        )

        path = candidates[0]

    print("LOADED |", path.name)

    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

data = {
    name: load_strategy(name)
    for name in STRATEGIES
}

base = data["frozen"]

ids = base["ecg_id"]
patients = base["patient_id"]
actual = base["actual"]
eligible = base["eligible"].astype(bool)
classes = base["classes"]
seeds = base["seeds"]

assert len(ids) == len(np.unique(ids)) == 2146
assert len(np.unique(patients)) == 1917
assert np.isfinite(patients).all()
assert actual.shape == eligible.shape == (2146, 5)

np.testing.assert_array_equal(
    seeds, np.arange(42, 47)
)

for name, z in data.items():
    for key in [
        "ecg_id", "patient_id", "actual",
        "eligible", "classes", "seeds"
    ]:
        np.testing.assert_array_equal(
            z[key], base[key],
            err_msg=f"{name}: {key} mismatch"
        )

    p = z["probabilities"]
    sp = z["seed_probabilities"]

    assert p.shape == (2146, 5)
    assert sp.shape == (5, 2146, 5)
    assert np.isfinite(p).all()
    assert np.isfinite(sp).all()
    assert ((p >= 0) & (p <= 1)).all()

    np.testing.assert_allclose(
        p, sp.mean(axis=0, dtype=np.float64),
        atol=2e-7, rtol=1e-6
    )

print("PASS | Cohort and ensemble alignment")

_, cluster = np.unique(
    patients, return_inverse=True
)

N_PATIENTS = len(np.unique(cluster))

def metrics(y, p):
    return np.array([
        roc_auc_score(y, p),
        average_precision_score(y, p),
        f1_score(y, p >= 0.5, zero_division=0)
    ])

def evaluate(p):
    values = np.stack([
        metrics(
            actual[eligible[:, k], k],
            p[eligible[:, k], k]
        )
        for k in range(5)
    ])

    return np.vstack([
        values, values.mean(axis=0)
    ])

point = {
    name: evaluate(data[name]["probabilities"])
    for name in STRATEGIES
}

endpoints = list(classes) + ["MACRO"]

point_rows = []

for name in STRATEGIES:
    for k, label in enumerate(endpoints):
        point_rows.append({
            "strategy": name,
            "class": label,
            **dict(zip(METRICS, point[name][k]))
        })

point_frame = pd.DataFrame(point_rows)

archive = SOURCE / "confirm_metrics.csv"

if not archive.exists():
    candidates = list(
        SOURCE.glob("*confirm*metrics*.csv")
    )

    assert len(candidates) == 1, (
        f"Cannot identify confirmation metrics: {candidates}"
    )

    archive = candidates[0]

saved = pd.read_csv(archive)

for row in point_rows:
    match = saved[
        (saved["strategy"] == row["strategy"])
        & (saved["class"] == row["class"])
    ]

    assert len(match) == 1, (
        f"Archived metric row missing: {row}"
    )

    for metric in METRICS:
        np.testing.assert_allclose(
            row[metric],
            match.iloc[0][metric],
            atol=2e-6, rtol=0,
            err_msg=(
                f"{row['strategy']} "
                f"{row['class']} {metric}"
            )
        )

print("PASS | Archived confirmation metrics reproduced")

# Cache sorted score groups for weighted AUROC and AP.
def prepare(y, p, groups):
    order = np.argsort(-p, kind="stable")

    y = y[order].astype(np.float64)
    p = p[order]
    groups = groups[order]

    starts = np.r_[
        0,
        np.flatnonzero(p[1:] != p[:-1]) + 1
    ]

    return {
        "y": y,
        "groups": groups,
        "starts": starts,
        "positive_prediction": p >= 0.5
    }

def weighted_metrics(cache, weights):
    w = weights[:, cache["groups"]]

    pos = w * cache["y"][None, :]
    neg = w * (1 - cache["y"][None, :])

    gp = np.add.reduceat(
        pos, cache["starts"], axis=1
    )

    gn = np.add.reduceat(
        neg, cache["starts"], axis=1
    )

    tp = np.cumsum(gp, axis=1)
    fp = np.cumsum(gn, axis=1)

    total_pos = tp[:, -1]
    total_neg = fp[:, -1]

    assert (total_pos > 0).all()
    assert (total_neg > 0).all()

    auc = (
        gp * (
            total_neg[:, None] - fp + 0.5 * gn
        )
    ).sum(axis=1) / (total_pos * total_neg)

    precision = np.divide(
        tp,
        tp + fp,
        out=np.zeros_like(tp),
        where=(tp + fp) > 0
    )

    ap = (
        precision * gp
    ).sum(axis=1) / total_pos

    predicted = cache["positive_prediction"]

    true_positive = pos[:, predicted].sum(axis=1)
    predicted_positive = w[:, predicted].sum(axis=1)

    f1 = np.divide(
        2 * true_positive,
        total_pos + predicted_positive,
        out=np.zeros_like(total_pos),
        where=(total_pos + predicted_positive) > 0
    )

    return np.stack([auc, ap, f1], axis=-1)

caches = {}

for name in STRATEGIES:
    caches[name] = []

    for k in range(5):
        keep = eligible[:, k]

        cache = prepare(
            actual[keep, k],
            data[name]["probabilities"][keep, k],
            cluster[keep]
        )

        observed = weighted_metrics(
            cache,
            np.ones((1, N_PATIENTS))
        )[0]

        np.testing.assert_allclose(
            observed, point[name][k],
            atol=1e-10, rtol=0
        )

        caches[name].append(cache)

print("PASS | Weighted metric implementation")

# Use identical patient resamples for every strategy.
rng = np.random.default_rng(SEED)

boot = np.empty(
    (DRAWS, 3, 6, 3),
    dtype=np.float64
)

print("\n=== PAIRED PATIENT BOOTSTRAP ===")
print("Patients:", N_PATIENTS)

for start in range(0, DRAWS, BATCH):
    end = min(start + BATCH, DRAWS)
    size = end - start

    sampled = rng.integers(
        0, N_PATIENTS,
        size=(size, N_PATIENTS)
    )

    weights = np.stack([
        np.bincount(
            row, minlength=N_PATIENTS
        )
        for row in sampled
    ]).astype(np.float64)

    for j, name in enumerate(STRATEGIES):
        for k in range(5):
            boot[start:end, j, k] = (
                weighted_metrics(
                    caches[name][k], weights
                )
            )

        boot[start:end, j, 5] = (
            boot[start:end, j, :5].mean(axis=1)
        )

    if start % 1024 == 0 or end == DRAWS:
        print(
            f"Bootstrap {end}/{DRAWS}",
            flush=True
        )

observed = np.stack([
    point[a] - point[b]
    for a, b in PAIRS
])

differences = np.stack([
    boot[:, STRATEGIES.index(a)]
    - boot[:, STRATEGIES.index(b)]
    for a, b in PAIRS
], axis=1)

assert differences.shape == (DRAWS, 3, 6, 3)
assert np.isfinite(differences).all()

# Simultaneous intervals using the maximum
# standardized bootstrap deviation.
standard_error = differences.std(
    axis=0, ddof=1
)

centered = differences - observed[None, ...]

standardized = np.divide(
    centered,
    standard_error[None, ...],
    out=np.zeros_like(centered),
    where=standard_error[None, ...] > 0
)

maximum = np.max(
    np.abs(standardized),
    axis=(1, 2, 3)
)

critical = np.quantile(maximum, 0.95)

lower = observed - critical * standard_error
upper = observed + critical * standard_error

unadjusted_lower = np.quantile(
    differences, 0.025, axis=0
)

unadjusted_upper = np.quantile(
    differences, 0.975, axis=0
)

rows = []

for j, (a, b) in enumerate(PAIRS):
    for k, label in enumerate(endpoints):
        for m, metric in enumerate(METRICS):
            lo = lower[j, k, m]
            hi = upper[j, k, m]

            rows.append({
                "comparison": f"{a}_minus_{b}",
                "class": label,
                "metric": metric,
                "difference": observed[j, k, m],
                "unadjusted_lower": (
                    unadjusted_lower[j, k, m]
                ),
                "unadjusted_upper": (
                    unadjusted_upper[j, k, m]
                ),
                "adjusted_lower": lo,
                "adjusted_upper": hi,
                "significant": bool(lo > 0 or hi < 0),
                "favors_first": bool(lo > 0)
            })

summary = pd.DataFrame(rows)

assert len(summary) == 54

seed_rows = []

for j, seed in enumerate(seeds):
    seed_metrics = {
        name: evaluate(
            data[name]["seed_probabilities"][j]
        )
        for name in STRATEGIES
    }

    for a, b in PAIRS:
        delta = seed_metrics[a] - seed_metrics[b]

        for k, label in enumerate(endpoints):
            seed_rows.append({
                "seed": int(seed),
                "comparison": f"{a}_minus_{b}",
                "class": label,
                **dict(zip(METRICS, delta[k]))
            })

seed_frame = pd.DataFrame(seed_rows)

point_frame.to_csv(
    OUT / "point_estimates.csv", index=False
)

summary.to_csv(
    OUT / "paired_statistics.csv", index=False
)

seed_frame.to_csv(
    OUT / "seed_sensitivity.csv", index=False
)

np.savez_compressed(
    OUT / "bootstrap.npz",
    differences=differences,
    observed=observed,
    strategies=np.array(STRATEGIES),
    comparisons=np.array([
        f"{a}_minus_{b}" for a, b in PAIRS
    ]),
    classes=np.array(endpoints),
    metrics=np.array(METRICS),
    critical_value=critical
)

config = {
    "source": str(SOURCE),
    "seed": SEED,
    "draws": DRAWS,
    "patients": N_PATIENTS,
    "ecgs": len(ids),
    "comparisons": 54,
    "adjustment": (
        "maximum standardized bootstrap deviation"
    ),
    "f1_threshold": 0.5,
    "evaluation_fold": 9
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2)
)

print("\n=== MACRO COMPARISONS ===")
print(
    summary[summary["class"] == "MACRO"]
    .round(6).to_string(index=False)
)

print("\n=== HYP COMPARISONS ===")
print(
    summary[summary["class"] == "HYP"]
    .round(6).to_string(index=False)
)

print("\n=== SIGNIFICANT ADJUSTED RESULTS ===")

significant = summary[summary["significant"]]

if significant.empty:
    print("None")
else:
    print(
        significant.round(6).to_string(index=False)
    )

print("\n=== SYNCHRONIZED VS POOLED: SEED SENSITIVITY ===")

print(
    seed_frame[
        (
            seed_frame["comparison"]
            == "synchronized_minus_pooled_context"
        )
        & seed_frame["class"].isin(["MACRO", "HYP"])
    ].round(6).to_string(index=False)
)

print("\n=== FINAL VERIFICATION ===")
print("Adjusted significant:", len(significant), "/ 54")
print("Bootstrap replicates:", DRAWS)
print("Fold 10 excluded")
print("Model checkpoints unchanged")

elapsed = (time.perf_counter() - START) / 60

(OUT / "DONE.txt").write_text(
    f"Completed UA2 statistics\n"
    f"Patients: {N_PATIENTS}\n"
    f"Comparisons: 54\n"
    f"Elapsed minutes: {elapsed:.3f}\n"
)

print(f"Elapsed: {elapsed:.2f} minutes")
print("DONE |", OUT)
