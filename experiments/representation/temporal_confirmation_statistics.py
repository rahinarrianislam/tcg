"""Compute statistical comparisons for temporal representation experiments."""

from pathlib import Path
from itertools import combinations
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

B = 10000
SEED = 42

OUT = Path("results/temporal_confirmation_statistics_v1")
OUT.mkdir(parents=True, exist_ok=True)

RUNS = {
    "UA1": (
        Path('results/timing_self_supervision'),
        ["frozen", "nominal", "real"]
    ),
    "SSL2": (
        Path('results/beat_pretraining'),
        ["original_pretrained", "matched_mean", "masked_beat"]
    )
}

PRIMARY = {
    "UA1": ("real", "nominal"),
    "SSL2": ("masked_beat", "matched_mean")
}

def load_archive(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def verify(data, strategies):
    ref = data[strategies[0]]
    n = len(ref["ecg_id"])

    assert len(np.unique(ref["ecg_id"])) == n
    assert np.isfinite(ref["patient_id"]).all()
    assert ref["actual"].shape == (n, 5)
    assert ref["eligible"].shape == (n, 5)
    assert len(ref["classes"]) == 5
    assert len(ref["seeds"]) == 5

    for strategy in strategies:
        d = data[strategy]

        for key in [
            "ecg_id", "patient_id", "actual",
            "eligible", "classes", "seeds"
        ]:
            np.testing.assert_array_equal(
                d[key], ref[key],
                err_msg=f"{strategy}: {key} mismatch"
            )

        p = d["probabilities"]
        sp = d["seed_probabilities"]

        assert p.shape == (n, 5)
        assert sp.shape == (5, n, 5)
        assert np.isfinite(p).all()
        assert np.isfinite(sp).all()
        assert ((p >= 0) & (p <= 1)).all()
        assert ((sp >= 0) & (sp <= 1)).all()

        np.testing.assert_allclose(
            p, sp.mean(axis=0),
            atol=2e-6, rtol=0
        )

    assert np.isin(
        ref["actual"][ref["eligible"]], [0, 1]
    ).all()

    return ref

# Cache score ordering for efficient weighted bootstrap.
def prepare(y, p):
    order = np.argsort(-p, kind="stable")
    y = y[order].astype(np.float64)
    p = p[order]

    ends = np.r_[
        np.flatnonzero(p[1:] != p[:-1]),
        len(p) - 1
    ]

    return order, y, ends

def weighted_metrics(prepared, weights):
    order, y, ends = prepared
    w = weights[order]

    tp = np.cumsum(w * y)[ends]
    fp = np.cumsum(w * (1 - y))[ends]

    pos, neg = tp[-1], fp[-1]

    if pos <= 0 or neg <= 0:
        return np.nan, np.nan

    tpr = np.r_[0., tp / pos]
    fpr = np.r_[0., fp / neg]

    auc = np.sum(
        np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2
    )

    precision = np.divide(
        tp, tp + fp,
        out=np.zeros_like(tp),
        where=(tp + fp) > 0
    )

    ap = np.sum(
        np.diff(np.r_[0., tp / pos]) * precision
    )

    return auc, ap

all_stats = []
all_seeds = []
all_points = []

for experiment, (run, strategies) in RUNS.items():

    print(f"\n=== {experiment} ===")

    data = {
        s: load_archive(run / f"{s}_confirm_ensemble.npz")
        for s in strategies
    }

    ref = verify(data, strategies)

    y = ref["actual"]
    eligible = ref["eligible"]
    classes = ref["classes"].astype(str)
    n = len(y)

    patients, patient_index = np.unique(
        ref["patient_id"], return_inverse=True
    )

    P = len(patients)

    print(f"PASS | Alignment and ensemble reproduction")
    print(f"ECGs: {n}; patients: {P}")

    prepared = {}

    for s in strategies:
        for j in range(5):
            mask = eligible[:, j]
            prepared[s, j] = prepare(
                y[mask, j],
                data[s]["probabilities"][mask, j]
            )

    def evaluate(weights):
        values = np.empty((len(strategies), 6, 2))

        for i, s in enumerate(strategies):
            for j in range(5):
                values[i, j] = weighted_metrics(
                    prepared[s, j],
                    weights[eligible[:, j]]
                )

            values[i, 5] = values[i, :5].mean(axis=0)

        return values

    observed = evaluate(np.ones(n))
    endpoints = list(classes) + ["MACRO"]
    metrics = ["AUROC", "AP"]

    archived = pd.read_csv(run / "confirm_metrics.csv")

    for i, s in enumerate(strategies):
        for j, endpoint in enumerate(endpoints):
            row = archived.loc[
                (archived["strategy"] == s)
                & (archived["class"] == endpoint)
            ]

            assert len(row) == 1

            for k, metric in enumerate(metrics):
                np.testing.assert_allclose(
                    observed[i, j, k],
                    float(row.iloc[0][metric]),
                    atol=2e-6, rtol=0
                )

                all_points.append({
                    "experiment": experiment,
                    "strategy": s,
                    "endpoint": endpoint,
                    "metric": metric,
                    "estimate": observed[i, j, k]
                })

        # Independent verification of weighted metric implementation.
        for j in range(5):
            m = eligible[:, j]
            yy = y[m, j]
            pp = data[s]["probabilities"][m, j]

            np.testing.assert_allclose(
                observed[i, j],
                [
                    roc_auc_score(yy, pp),
                    average_precision_score(yy, pp)
                ],
                atol=1e-10, rtol=0
            )

    print("PASS | Archived metrics and sklearn reproduction")

    pairs = [
        (b, a) for a, b in combinations(strategies, 2)
    ]

    tests = []

    for candidate, reference in pairs:
        ci = strategies.index(candidate)
        ri = strategies.index(reference)

        for j, endpoint in enumerate(endpoints):
            for k, metric in enumerate(metrics):
                tests.append((ci, ri, j, k))

    def differences(values):
        return np.array([
            values[ci, j, k] - values[ri, j, k]
            for ci, ri, j, k in tests
        ])

    delta = differences(observed)
    draws = np.empty((B, len(tests)))
    rng = np.random.default_rng(SEED)

    for b in range(B):
        sampled = rng.integers(0, P, size=P)
        counts = np.bincount(sampled, minlength=P)
        weights = counts[patient_index]

        draws[b] = differences(evaluate(weights))

        if (b + 1) % 1000 == 0:
            print(f"Bootstrap {b+1}/{B}")

    assert np.isfinite(draws).all(), "Invalid bootstrap replicate"

    # Simultaneous max-standardized-deviation intervals.
    sd = draws.std(axis=0, ddof=1)
    active = sd > 0

    standardized = np.zeros_like(draws)
    standardized[:, active] = (
        draws[:, active] - delta[active]
    ) / sd[active]

    critical = np.quantile(
        np.max(np.abs(standardized), axis=1), 0.95
    )

    lower = delta - critical * sd
    upper = delta + critical * sd

    point_lower, point_upper = np.quantile(
        draws, [0.025, 0.975], axis=0
    )

    rows = []

    for t, (ci, ri, j, k) in enumerate(tests):
        candidate = strategies[ci]
        reference = strategies[ri]

        rows.append({
            "experiment": experiment,
            "candidate": candidate,
            "reference": reference,
            "endpoint": endpoints[j],
            "metric": metrics[k],
            "difference": delta[t],
            "lower_95": point_lower[t],
            "upper_95": point_upper[t],
            "adjusted_lower": lower[t],
            "adjusted_upper": upper[t],
            "significant": bool(
                lower[t] > 0 or upper[t] < 0
            ),
            "primary_contrast": (
                candidate, reference
            ) == PRIMARY[experiment]
        })

    all_stats.extend(rows)

    # Seed-level comparisons are descriptive sensitivity checks.
    for candidate, reference in pairs:
        for i, seed in enumerate(ref["seeds"]):
            for metric, fn in [
                ("AUROC", roc_auc_score),
                ("AP", average_precision_score)
            ]:
                gains = []

                for j in range(5):
                    m = eligible[:, j]
                    yy = y[m, j]

                    a = data[candidate]["seed_probabilities"][i, m, j]
                    b = data[reference]["seed_probabilities"][i, m, j]

                    gains.append(fn(yy, a) - fn(yy, b))

                all_seeds.append({
                    "experiment": experiment,
                    "candidate": candidate,
                    "reference": reference,
                    "seed": int(seed),
                    "metric": metric,
                    "macro_difference": np.mean(gains)
                })

    result = pd.DataFrame(rows)

    print("\n=== MACRO COMPARISONS ===")
    print(
        result[result.endpoint == "MACRO"]
        .round(6).to_string(index=False)
    )

    print("\n=== SIGNIFICANT CLASSWISE COMPARISONS ===")
    significant = result[
        result.significant & (result.endpoint != "MACRO")
    ]

    print(
        significant.round(6).to_string(index=False)
        if len(significant) else "None"
    )

    np.savez_compressed(
        OUT / f"{experiment}_bootstrap.npz",
        differences=draws,
        observed=delta
    )

stats = pd.DataFrame(all_stats)
seeds = pd.DataFrame(all_seeds)

stats.to_csv(OUT / "paired_statistics.csv", index=False)
seeds.to_csv(OUT / "seed_sensitivity.csv", index=False)
pd.DataFrame(all_points).to_csv(
    OUT / "point_estimates.csv", index=False
)

print("\n=== PRIMARY CONTRAST SEED SENSITIVITY ===")

for experiment, (candidate, reference) in PRIMARY.items():
    subset = seeds[
        (seeds.experiment == experiment)
        & (seeds.candidate == candidate)
        & (seeds.reference == reference)
    ]

    print(f"\n{experiment}")
    print(
        subset.pivot(
            index="seed",
            columns="metric",
            values="macro_difference"
        ).round(6).to_string()
    )

print("\n=== PRIMARY CONTRAST RESULTS ===")

print(
    stats[stats.primary_contrast]
    .round(6).to_string(index=False)
)

config = {
    "bootstrap_replicates": B,
    "random_seed": SEED,
    "resampling_unit": "patient",
    "metrics": ["AUROC", "AP"],
    "multiplicity": "max standardized deviation",
    "family_size_per_experiment": 36,
    "primary_contrasts": PRIMARY,
    "source_runs": {
        k: str(v[0]) for k, v in RUNS.items()
    }
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2)
)

(OUT / "DONE.txt").write_text(
    "UA1 and SSL2 paired patient bootstrap complete.\n"
)

print("\nDONE:", OUT)
