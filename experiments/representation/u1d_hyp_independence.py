"""Evaluate hypertrophy discrimination conditional on STTC status."""

import fcntl
from pathlib import Path
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from experiments.commercial_benchmarks import m3_paired as m
from experiments.commercial_benchmarks import train_multilabel_tcg as ml

ROOT = Path("results/u1d_hyp_independence_v1")
SSL = Path('results/self_supervised_learning')

JOBS = [
    (SSL, "C_ssl"),
    (m.A, "H_physiological"),
    (m.H, "H_invariant_12"),
    (m.M, "GE_12SL_all"),
    (m.M, "Glasgow_all"),
    (m.M, "ECGDeli_all"),
    (m.W, "xresnet101_12lead"),
    (m.W, "inception1d_12lead"),
]

NAMES = [name for _, name in JOBS]

DRAWS = 10000
BATCH = 40
THRESHOLD = 0.5


def evaluate(y, p, mask):
    """Calculate conditional ranking and threshold metrics."""

    truth = y[mask].astype(int)
    scores = p[mask]
    calls = scores >= THRESHOLD

    tn, fp, fn, tp = confusion_matrix(
        truth, calls, labels=[0, 1]
    ).ravel()

    return {
        "ECGs": len(truth),
        "positive": int(truth.sum()),
        "negative": int((truth == 0).sum()),
        "prevalence": truth.mean(),
        "AUROC": roc_auc_score(truth, scores),
        "AP": average_precision_score(truth, scores),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "precision": tp / max(tp + fp, 1),
        "F1": 2 * tp / max(2 * tp + fp + fn, 1),
        "FPR": fp / (fp + tn),
        "positive_mean_probability": scores[truth == 1].mean(),
        "negative_mean_probability": scores[truth == 0].mean(),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def ranking_plan(y, p, mask, inverse):
    """Cache score ordering and tied prediction boundaries."""

    idx = np.flatnonzero(mask)

    idx = idx[np.argsort(-p[idx], kind="stable")]

    # Group tied predictions before accumulating true and false positives
    starts = np.r_[
        0, np.flatnonzero(np.diff(p[idx])) + 1
    ]

    return (
        inverse[idx],
        y[idx].astype(float),
        p[idx] >= THRESHOLD,
        starts,
    )


def weighted_scores(plan, weights):
    """Compute patient-weighted conditional diagnostic metrics."""

    idx, y, calls, starts = plan

    # Map each patient's bootstrap weight to all their eligible ECGs
    w = weights[:, idx]

    positive = np.add.reduceat(
        w * y, starts, axis=1
    )

    negative = np.add.reduceat(
        w * (1 - y), starts, axis=1
    )

    tp = np.cumsum(positive, axis=1)
    fp = np.cumsum(negative, axis=1)

    npos = tp[:, -1]
    nneg = fp[:, -1]

    # AUROC requires both classes in every resample
    if np.any(npos <= 0) or np.any(nneg <= 0):
        raise RuntimeError("Single-class bootstrap sample.")

    # Account for ties in weighted AUROC and average precision.
    auc = (
        negative * (tp - 0.5 * positive)
    ).sum(axis=1) / (npos * nneg)

    precision = np.divide(
        tp,
        tp + fp,
        out=np.zeros_like(tp),
        where=(tp + fp) > 0,
    )

    ap = (positive * precision).sum(axis=1) / npos

    sensitivity = (
        w * y * calls
    ).sum(axis=1) / npos

    fpr = (
        w * (1 - y) * calls
    ).sum(axis=1) / nneg

    return np.stack(
        [auc, ap, sensitivity, fpr], axis=1
    )


def main():
    """Compare hypertrophy performance across STTC subgroups."""

    started = perf_counter()

    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / ".lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    out = Path("results/independent_hypertrophy_recognition")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Results already exist: {out}")
    out.mkdir()

    print("=== U1-D INDEPENDENT HYP RECOGNITION ===")
    print("Output:", out)

    # Reconstruct the same patient-separated validation cohort.
    cohort, folds = ml.load_cohort()
    y, eligible = ml.load_targets(cohort, folds)

    assert list(ml.CLASSES) == m.C

    validation = np.asarray(folds) == 9

    ids = cohort.ecg_id.to_numpy()[validation]
    pid = cohort.patient_id.to_numpy()[validation]

    assert len(ids) == 2146
    assert np.all(np.diff(ids) > 0)

    assert set(pid).isdisjoint(
        cohort.patient_id.to_numpy()[~validation]
    )

    y = y[validation]
    eligible = eligible[validation].astype(bool)

    patients, inverse = np.unique(pid, return_inverse=True)

    h = m.C.index("HYP")
    s = m.C.index("STTC")

    hyp = y[:, h].astype(bool)
    sttc = y[:, s].astype(bool)

    # Require known eligibility for both conditional labels.
    valid = eligible[:, h] & eligible[:, s]

    groups = {
        "STTC_absent": valid & ~sttc,
        "STTC_present": valid & sttc,
    }

    # Require all five labels to be known before calling HYP isolated
    isolated = (
        eligible.all(axis=1)
        & hyp
        & (y.sum(axis=1) == 1)
    )

    print("\n=== COHORT ===")
    print("Validation ECGs:", len(ids))
    print("Patients:", len(patients))
    print("Jointly eligible:", valid.sum())
    print("HYP with STTC:", (valid & hyp & sttc).sum())
    print("HYP without STTC:", (valid & hyp & ~sttc).sum())
    print("Isolated HYP:", isolated.sum())
    print("Fold 10 excluded.")

    # Match every commercial, waveform and TCG prediction by ECG ID.
    probabilities = []

    for root, name in JOBS:
        p = m.load(root, name, ids, pid, y, eligible)
        probabilities.append(p[:, h])

    probabilities = np.stack(probabilities)

    conditional = []
    isolated_rows = []
    plans = []

    for name, p in zip(NAMES, probabilities):
        model_plans = []

        for group, mask in groups.items():
            metrics = evaluate(hyp, p, mask)

            conditional.append({
                "model": name,
                "group": group,
                **metrics,
            })

            plan = ranking_plan(hyp, p, mask, inverse)
            model_plans.append(plan)

            # Verify optimized metrics against ordinary sklearn estimates.
            check = weighted_scores(
                plan, np.ones((1, len(patients)))
            )[0]

            np.testing.assert_allclose(
                check,
                [
                    metrics["AUROC"],
                    metrics["AP"],
                    metrics["sensitivity"],
                    metrics["FPR"],
                ],
                atol=1e-10,
                rtol=0,
            )

        plans.append(model_plans)

        # Isolated HYP consists entirely of positive reference cases.
        isolated_rows.append({
            "model": name,
            "ECGs": int(isolated.sum()),
            "detected": int(
                (p[isolated] >= THRESHOLD).sum()
            ),
            "sensitivity": (
                p[isolated] >= THRESHOLD
            ).mean(),
            "mean_probability": p[isolated].mean(),
            "median_probability": np.median(p[isolated]),
        })

    conditional = pd.DataFrame(conditional)
    isolated_table = pd.DataFrame(isolated_rows)

    conditional.to_csv(
        out / "conditional_metrics.csv", index=False
    )

    isolated_table.to_csv(
        out / "isolated_hyp.csv", index=False
    )

    print("\n=== CONDITIONAL HYP PERFORMANCE ===")

    print(conditional[[
        "model", "group", "ECGs", "positive",
        "AUROC", "AP", "sensitivity",
        "specificity", "F1", "TP", "FP", "FN"
    ]].round(6).to_string(index=False))

    print("\n=== ISOLATED HYP ===")
    print(isolated_table.round(6).to_string(index=False))

    print("\nPASS | All conditional metrics verified")

    def calculate(weights):
        return np.stack([
            np.stack([
                weighted_scores(plan, weights)
                for plan in model_plans
            ], axis=1)
            for model_plans in plans
        ], axis=1)

    point = calculate(
        np.ones((1, len(patients)))
    )[0]

    metrics = ["AUROC", "AP", "sensitivity", "FPR"]

    def contrasts(scores):
        # Measure within-model subgroup disparities and SSL comparisons.
        gap = scores[:, :, 1, :] - scores[:, :, 0, :]

        ssl_absent = (
            scores[:, :1, 0, :]
            - scores[:, 1:, 0, :]
        )

        ssl_gap = gap[:, :1, :] - gap[:, 1:, :]

        return np.concatenate(
            [gap, ssl_absent, ssl_gap],
            axis=1,
        )

    difference = contrasts(point[None])[0]

    print("\n=== PATIENT-CLUSTERED PAIRED BOOTSTRAP ===")

    rng = np.random.default_rng(2026)
    draws = []

    # Preserve within-patient dependence across both STTC groups.
    for begin in range(0, DRAWS, BATCH):
        weights = rng.multinomial(
            len(patients),
            np.full(len(patients), 1 / len(patients)),
            size=min(BATCH, DRAWS - begin),
        )

        draws.append(contrasts(calculate(weights)))

        if (begin + len(weights)) % 1000 == 0:
            print(f"Bootstrap {begin + len(weights)}/{DRAWS}")

    draws = np.concatenate(draws)

    se = draws.std(axis=0, ddof=1)

    if np.any(se <= 0):
        raise RuntimeError("Degenerate statistical contrast.")

    maximum = np.abs(
        (draws - difference) / se
    ).reshape(DRAWS, -1).max(axis=1)

    critical = np.quantile(maximum, .95)

    labels = (
        [("STTC_present_minus_absent", n) for n in NAMES]
        + [("SSL_minus_reference_absent", n) for n in NAMES[1:]]
        + [("SSL_gap_minus_reference_gap", n) for n in NAMES[1:]]
    )

    rows = []

    for j, (family, name) in enumerate(labels):
        for k, metric in enumerate(metrics):
            value = difference[j, k]

            low = value - critical * se[j, k]
            high = value + critical * se[j, k]

            rows.append({
                "family": family,
                "model": name,
                "metric": metric,
                "difference": value,
                "adjusted_lower": low,
                "adjusted_upper": high,
                "excludes_zero": low > 0 or high < 0,
            })

    table = pd.DataFrame(rows)

    table.to_csv(out / "paired_bootstrap.csv", index=False)

    np.savez_compressed(
        out / "bootstrap_draws.npz",
        differences=draws,
        metrics=np.array(metrics),
        models=np.array(NAMES),
    )

    print("\n=== SENSITIVITY DISPARITIES ===")

    print(table[
        (table.family == "STTC_present_minus_absent")
        & (table.metric == "sensitivity")
    ].round(6).to_string(index=False))

    print("\n=== SSL AMONG STTC-NEGATIVE ECGs ===")

    print(table[
        table.family == "SSL_minus_reference_absent"
    ].round(6).to_string(index=False))

    print("\n=== SSL SENSITIVITY GAP CHANGES ===")

    print(table[
        (table.family == "SSL_gap_minus_reference_gap")
        & (table.metric == "sensitivity")
    ].round(6).to_string(index=False))

    print("\n=== FINAL VERIFICATION ===")
    print("Models:", len(NAMES))
    print("Patient clusters:", len(patients))
    print("Bootstrap draws:", DRAWS)
    print("Statistical contrasts:", len(table))
    print("Simultaneous critical value:", round(critical, 6))

    elapsed = (perf_counter() - started) / 60

    (out / "DONE.txt").write_text(
        f"Models: {len(NAMES)}\n"
        f"Contrasts: {len(table)}\n"
        f"Elapsed minutes: {elapsed:.3f}\n"
    )

    print("Original predictions unchanged.")
    print(f"Elapsed: {elapsed:.2f} minutes")
    print("DONE |", out)


if __name__ == "__main__":
    main()
