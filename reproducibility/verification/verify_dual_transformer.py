"""Verify dual Transformer research results."""

from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    brier_score_loss,
)

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/dual_transformer"

VARIANTS = (
    "frozen_ssl",
    "frozen_ac15",
    "equal_fusion",
    "self_fusion",
    "dual",
)

METRICS = ("AUROC", "AP", "F1", "Brier")
TOL = 2e-6

# Load saved predictions without deserializing Python objects
with np.load(
    RUN / "predictions.npz",
    allow_pickle=False,
) as archive:
    data = {k: archive[k] for k in archive.files}

y = data["actual"]
eligible = data["eligible"]
classes = data["classes"].tolist()
seeds = data["seeds"].tolist()
ids = data["ecg_id"]
patients = data["patient_id"]

# Validate cohort dimensions and diagnostic label encoding
assert y.shape == eligible.shape == (2129, 5)
assert eligible.dtype == np.bool_
assert len(np.unique(ids)) == len(ids)
assert np.isfinite(patients).all()
assert np.isin(y[eligible], [0, 1]).all()
assert classes == ["CD", "HYP", "MI", "NORM", "STTC"]
assert seeds == [42, 43, 44, 45, 46]

print("PASS | Cohort and label schema")
print("ECGs:", len(ids))
print("Patients:", len(np.unique(patients)))

# Diagnostic class support among eligible recordings
for j, name in enumerate(classes):
    labels = y[eligible[:, j], j]
    print(
        name,
        "eligible:", len(labels),
        "positive:", int(labels.sum()),
    )

def evaluate(p):
    assert p.shape == y.shape
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    result = {}

    # Restrict evaluation to eligible diagnostic annotations
    for j, name in enumerate(classes):
        mask = eligible[:, j]
        target = y[mask, j]
        score = p[mask, j]

        result[name] = {
            "AUROC": roc_auc_score(target, score),
            "AP": average_precision_score(target, score),
            "F1": f1_score(
                target, score >= 0.5,
                zero_division=0,
            ),
            "Brier": brier_score_loss(target, score),
        }

    # Unweighted average across diagnostic superclasses
    result["MACRO"] = {
        metric: np.mean([
            result[c][metric] for c in classes
        ])
        for metric in METRICS
    }

    return result

def check(actual, expected, context):
    # Absolute numerical reproduction tolerance
    error = abs(float(actual) - float(expected))

    if not np.isfinite(error) or error > TOL:
        raise AssertionError(
            f"{context}: calculated={actual}, "
            f"reported={expected}, error={error}"
        )

    return error

scores = pd.read_csv(
    RUN / "metrics.csv",
    dtype={"seed": str},
)

calculated = {}
errors = []

print("\n=== ENSEMBLE AGGREGATION ===")

for variant in VARIANTS:
    p = data[variant]
    individual = data[
        f"{variant}_seed_probabilities"
    ]

    # [n_seeds x n_recordings x n_classes]
    assert individual.shape == (5, 2129, 5)

    # Verify probability averaging across independent seeds
    np.testing.assert_allclose(
        individual.mean(axis=0),
        p,
        atol=1e-6,
        rtol=0,
    )

    print("PASS |", variant)

    calculated[("ensemble", variant)] = evaluate(p)

    # Evaluate individual models before ensemble aggregation
    for i, seed in enumerate(seeds):
        calculated[(str(seed), variant)] = evaluate(
            individual[i]
        )

print("\n=== REPORTED PERFORMANCE ===")

# Validate coverage of seed, variant and class combinations
assert len(scores) == 180
assert not scores.duplicated(
    ["seed", "variant", "class"]
).any()

# Compare independently calculated and reported metrics
for row in scores.to_dict("records"):
    key = (row["seed"], row["variant"])
    result = calculated[key][row["class"]]

    for metric in METRICS:
        errors.append(check(
            result[metric],
            row[metric],
            f"{key}/{row['class']}/{metric}",
        ))

print("PASS | Metric values:", len(errors))
print("Maximum absolute error:", max(errors))

print("\n=== BALANCED FIVE-MODEL MIXTURES ===")

mixtures = pd.read_csv(
    RUN / "ensemble_controls.csv",
    dtype={"ssl_seeds": str},
)

ssl = data["frozen_ssl_seed_probabilities"]
ac15 = data["frozen_ac15_seed_probabilities"]

assert len(mixtures) == 20

# Enumerate balanced mixtures of five constituent models
expected_groups = {
    group
    for count in (2, 3)
    for group in combinations(seeds, count)
}

observed_groups = set()

for row in mixtures.to_dict("records"):
    selected = tuple(
        sorted(map(int, row["ssl_seeds"].split(",")))
    )

    observed_groups.add(selected)

    # Assign complementary seeds to the two encoder families
    ssl_idx = [
        i for i, s in enumerate(seeds)
        if s in selected
    ]

    ac15_idx = [
        i for i, s in enumerate(seeds)
        if s not in selected
    ]

    assert len(ssl_idx) == row["ssl_models"]
    assert len(ac15_idx) == row["ac15_models"]

    # Aggregate equal-budget ensemble probabilities
    p = np.concatenate(
        [ssl[ssl_idx], ac15[ac15_idx]],
        axis=0,
    ).mean(axis=0)

    result = evaluate(p)

    for column, group, metric in (
        ("macro_AUROC", "MACRO", "AUROC"),
        ("macro_AP", "MACRO", "AP"),
        ("HYP_AP", "HYP", "AP"),
    ):
        check(
            result[group][metric],
            row[column],
            f"Mixture {selected}/{column}",
        )

assert observed_groups == expected_groups

print("PASS | All 20 mixtures")

print("\n=== PAIRED POINT ESTIMATES ===")

paired = pd.read_csv(RUN / "statistical_comparisons.csv")
assert len(paired) == 12

dual = calculated[("ensemble", "dual")]

for row in paired.to_dict("records"):
    group, metric = row["metric"].split("_", 1)
    group = group.upper()

    reference = calculated[
        ("ensemble", row["reference"])
    ]

    # Paired performance difference on the same ECG cohort
    difference = (
        dual[group][metric]
        - reference[group][metric]
    )

    check(
        difference,
        row["difference"],
        f"{row['reference']}/{row['metric']}",
    )

print("PASS | All 12 paired point estimates")

print("\n=== INDEPENDENTLY CALCULATED RESULTS ===")

for variant in VARIANTS:
    result = calculated[
        ("ensemble", variant)
    ]["MACRO"]

    print(
        variant,
        " ".join(
            f"{m}={result[m]:.8f}"
            for m in METRICS
        ),
    )

print("\nPASS | U4-C numerical reproduction")
print("Bootstrap confidence intervals not yet reproduced")
