"""Evaluate complementary representations for HYP classification."""

from pathlib import Path
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    confusion_matrix,
)


ROOT = Path(
    "results/matched_multilabel_v1/"
    "5447dcf584a2d1c821ac"
)

OUTPUT = (
    Path("results/hyp_complementarity")
    / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

MODELS = (
    "TCG_QRS_T",
    "TCG_ALL_GROUPED",
    "TCG_ALL_HYBRID",
    "GE_12SL_3lead",
    "Glasgow_3lead",
    "ECGDeli_3lead",
    "GE_12SL_all",
    "Glasgow_all",
    "ECGDeli_all",
)

REFERENCE = "TCG_ALL_HYBRID"

N_BOOT = 10000
BATCH = 32


def main():
    start = perf_counter()

    OUTPUT.mkdir(parents=True, exist_ok=False)

    predictions = {}
    reference = None

    for model in MODELS:
        path = ROOT / f"{model}_ensemble.npz"

        with np.load(path, allow_pickle=False) as z:
            ids = z["ecg_id"]
            patients = z["patient_id"]
            classes = z["classes"].astype(str)
            actual = z["actual"]
            eligible = z["eligible"].astype(bool)
            probabilities = z["probabilities"]

        assert len(ids) == 2146
        assert np.unique(ids).size == len(ids)
        assert probabilities.shape == (2146, 5)
        assert np.isfinite(probabilities).all()
        assert ((probabilities >= 0) & (probabilities <= 1)).all()

        if reference is None:
            reference = (
                ids.copy(),
                patients.copy(),
                classes.copy(),
                actual.copy(),
                eligible.copy(),
            )

        for observed, expected in zip(
            (ids, patients, classes, actual, eligible),
            reference,
        ):
            np.testing.assert_array_equal(observed, expected)

        c = list(classes).index("HYP")
        mask = eligible[:, c]

        predictions[model] = probabilities[mask, c]

    ids, patients, classes, actual, eligible = reference

    c = list(classes).index("HYP")
    mask = eligible[:, c]

    y = actual[mask, c].astype(int)
    patients = patients[mask]
    ids = ids[mask]

    assert len(y) == 2145
    assert y.sum() == 268

    print("=== H1 HYP COMPLEMENTARITY ===")
    print(f"Eligible ECGs: {len(y)}")
    print(f"Patients: {np.unique(patients).size}")
    print(f"HYP-positive ECGs: {y.sum()}")

    # Predefined equal-weight combinations.
    combinations = {
        "TCG_MEAN": (
            "TCG_QRS_T",
            "TCG_ALL_GROUPED",
            "TCG_ALL_HYBRID",
        ),
        "TCG_GE": (
            REFERENCE,
            "GE_12SL_3lead",
        ),
        "TCG_GLASGOW": (
            REFERENCE,
            "Glasgow_3lead",
        ),
        "TCG_ECGDELI": (
            REFERENCE,
            "ECGDeli_3lead",
        ),
        "GE_GLASGOW": (
            "GE_12SL_3lead",
            "Glasgow_3lead",
        ),
        "TCG_GE_GLASGOW": (
            REFERENCE,
            "GE_12SL_3lead",
            "Glasgow_3lead",
        ),
        "COMMERCIAL_MEAN": (
            "GE_12SL_3lead",
            "Glasgow_3lead",
            "ECGDeli_3lead",
        ),
        "ALL_THREE_LEAD": (
            REFERENCE,
            "GE_12SL_3lead",
            "Glasgow_3lead",
            "ECGDeli_3lead",
        ),
    }

    for name, members in combinations.items():
        predictions[name] = np.mean(
            [predictions[m] for m in members],
            axis=0,
        )

    rows = []

    for name, p in predictions.items():
        pred = p >= 0.5

        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()

        rows.append({
            "model": name,
            "AUROC": roc_auc_score(y, p),
            "AP": average_precision_score(y, p),
            "F1": f1_score(y, pred, zero_division=0),
            "precision": precision_score(
                y, pred, zero_division=0
            ),
            "recall": recall_score(
                y, pred, zero_division=0
            ),
            "specificity": tn / (tn + fp),
            "Brier": brier_score_loss(y, p),
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
        })

    results = pd.DataFrame(rows).set_index("model")

    results.to_csv(OUTPUT / "hyp_metrics.csv")

    print("\n=== HYP CLASSIFICATION RANKINGS ===")
    print(
        results.sort_values(
            "AUROC", ascending=False
        ).round(5).to_string()
    )

    tcg = predictions[REFERENCE] >= 0.5
    positive = y == 1
    negative = y == 0

    overlap = []

    for name in MODELS:
        if name == REFERENCE:
            continue

        other = predictions[name] >= 0.5

        both = positive & tcg & other
        tcg_only = positive & tcg & ~other
        other_only = positive & ~tcg & other
        neither = positive & ~tcg & ~other

        assert (
            both.sum()
            + tcg_only.sum()
            + other_only.sum()
            + neither.sum()
        ) == positive.sum()

        overlap.append({
            "competitor": name,
            "both_correct": both.sum(),
            "TCG_only_correct": tcg_only.sum(),
            "competitor_only_correct": other_only.sum(),
            "both_missed": neither.sum(),
            "union_recall": (
                (tcg | other)[positive].mean()
            ),
            "union_FPR": (
                (tcg | other)[negative].mean()
            ),
            "TCG_only_false_positive": (
                negative & tcg & ~other
            ).sum(),
            "competitor_only_false_positive": (
                negative & ~tcg & other
            ).sum(),
        })

    overlap = pd.DataFrame(overlap)

    overlap.to_csv(
        OUTPUT / "error_overlap.csv",
        index=False,
    )

    print("\n=== HYP ERROR COMPLEMENTARITY ===")
    print(overlap.round(5).to_string(index=False))

    score_frame = pd.DataFrame({
        name: predictions[name]
        for name in MODELS
    })

    correlation = score_frame.corr(method="spearman")

    correlation.to_csv(
        OUTPUT / "score_correlations.csv"
    )

    print("\n=== SCORE CORRELATIONS ===")
    print(correlation.round(4).to_string())

    # Characterize positive cases by diagnostic complexity.
    target = actual[mask]

    groups = {
        "HYP_only": positive & (target.sum(axis=1) == 1),
        "HYP_multiple": positive & (target.sum(axis=1) > 1),
    }

    for i, label in enumerate(classes):
        if label != "HYP":
            groups[f"HYP_with_{label}"] = (
                positive & (target[:, i] == 1)
            )

    subgroup_rows = []

    for group, subset in groups.items():
        if subset.sum() == 0:
            continue

        for name, p in predictions.items():
            subgroup_rows.append({
                "group": group,
                "model": name,
                "ECGs": int(subset.sum()),
                "detected": int((p[subset] >= 0.5).sum()),
                "recall": (p[subset] >= 0.5).mean(),
                "median_probability": np.median(p[subset]),
            })

    subgroup = pd.DataFrame(subgroup_rows)

    subgroup.to_csv(
        OUTPUT / "hyp_subgroups.csv",
        index=False,
    )

    print("\n=== HYP SUBGROUP RECALL ===")

    print(
        subgroup.pivot(
            index="model",
            columns="group",
            values="recall",
        ).round(4).to_string()
    )

    # Identify cases missed by every three-lead comparator.
    three_lead = (
        REFERENCE,
        "GE_12SL_3lead",
        "Glasgow_3lead",
        "ECGDeli_3lead",
    )

    calls = np.column_stack([
        predictions[name] >= 0.5
        for name in three_lead
    ])

    votes = calls.sum(axis=1)

    print("\n=== POSITIVE CASES BY DETECTION COUNT ===")

    counts = np.bincount(
        votes[positive], minlength=5
    )

    for i, count in enumerate(counts):
        print(
            f"{i}/4 classifiers: {count} ECGs "
            f"({100 * count / positive.sum():.2f}%)"
        )

    # Keep recording-level results locally.
    cases = pd.DataFrame({
        "ecg_id": ids,
        "patient_id": patients,
        "HYP": y,
        "positive_classes": target.sum(axis=1),
        "three_lead_detection_count": votes,
    })

    for name, p in predictions.items():
        cases[name] = p

    cases.to_csv(
        OUTPUT / "recording_predictions.csv",
        index=False,
    )

    comparisons = (
        (REFERENCE, "GE_12SL_3lead"),
        (REFERENCE, "Glasgow_3lead"),
        (REFERENCE, "ECGDeli_3lead"),
        ("TCG_MEAN", REFERENCE),
        ("TCG_GE", "GE_12SL_3lead"),
        ("TCG_GLASGOW", "Glasgow_3lead"),
        ("TCG_ECGDELI", "ECGDeli_3lead"),
        ("TCG_GE_GLASGOW", "GE_GLASGOW"),
        ("ALL_THREE_LEAD", "COMMERCIAL_MEAN"),
    )

    names = sorted({
        name
        for pair in comparisons
        for name in pair
    })

    plans = {}

    for name in names:
        p = predictions[name]
        order = np.argsort(-p, kind="stable")

        starts = np.r_[
            0,
            1 + np.flatnonzero(np.diff(p[order])),
        ]

        plans[name] = (
            order,
            starts,
            y[order].astype(bool),
            p[order] >= 0.5,
        )

    def calculate(weights):
        values = []

        for name in names:
            order, starts, pos, pred = plans[name]

            w = weights[:, order]

            hits = np.add.reduceat(
                w * pos, starts, axis=1
            )

            misses = np.add.reduceat(
                w * ~pos, starts, axis=1
            )

            tp = hits.cumsum(axis=1)
            fp = misses.cumsum(axis=1)

            n_pos = tp[:, -1]
            n_neg = fp[:, -1]

            if (n_pos == 0).any() or (n_neg == 0).any():
                raise RuntimeError("Missing bootstrap outcome.")

            auc = (
                (tp - 0.5 * hits) * misses
            ).sum(axis=1) / (n_pos * n_neg)

            precision = np.divide(
                tp,
                tp + fp,
                out=np.zeros_like(tp),
                where=(tp + fp) > 0,
            )

            ap = (precision * hits).sum(axis=1) / n_pos

            correct = w @ (pos & pred).astype(float)
            predicted = w @ pred.astype(float)

            f1 = 2 * correct / (n_pos + predicted)
            recall = correct / n_pos

            values.append(
                np.column_stack([auc, ap, f1, recall])
            )

        return np.stack(values, axis=1)

    metrics = ["AUROC", "AP", "F1", "recall"]

    base = calculate(np.ones((1, len(y))))[0]

    np.testing.assert_allclose(
        base,
        results.loc[names, metrics].to_numpy(),
        atol=1e-10,
        rtol=1e-10,
    )

    print("\nPASS | Bootstrap metrics verified")

    group, unique = pd.factorize(patients)
    n = len(unique)

    rng = np.random.default_rng(42)

    draws = np.empty(
        (N_BOOT, len(names), len(metrics))
    )

    for i in range(0, N_BOOT, BATCH):
        stop = min(i + BATCH, N_BOOT)

        weights = np.stack([
            np.bincount(
                rng.integers(n, size=n),
                minlength=n,
            )
            for _ in range(stop - i)
        ]).astype(float)

        draws[i:stop] = calculate(weights[:, group])

        if i // 1000 != stop // 1000 or stop == N_BOOT:
            print(
                f"Bootstrap {stop}/{N_BOOT}",
                flush=True,
            )

    bootstrap_rows = []

    for candidate, comparator in comparisons:
        i = names.index(candidate)
        j = names.index(comparator)

        for k, metric in enumerate(metrics):
            delta = draws[:, i, k] - draws[:, j, k]

            lo, hi = np.quantile(delta, [0.025, 0.975])

            tail = 0.025 / len(comparisons)

            adj_lo, adj_hi = np.quantile(
                delta, [tail, 1 - tail]
            )

            bootstrap_rows.append({
                "candidate": candidate,
                "comparator": comparator,
                "metric": metric,
                "difference": base[i, k] - base[j, k],
                "lower_95": lo,
                "upper_95": hi,
                "adjusted_lower": adj_lo,
                "adjusted_upper": adj_hi,
                "adjusted_excludes_zero": (
                    adj_lo > 0 or adj_hi < 0
                ),
            })

    bootstrap = pd.DataFrame(bootstrap_rows)

    bootstrap.to_csv(
        OUTPUT / "paired_bootstrap.csv",
        index=False,
    )

    print("\n=== PAIRED PATIENT BOOTSTRAP ===")
    print(bootstrap.round(6).to_string(index=False))

    elapsed = perf_counter() - start

    (OUTPUT / "DONE.txt").write_text(
        f"Bootstrap draws: {N_BOOT}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")
    print(f"DONE | {OUTPUT}")


if __name__ == "__main__":
    main()
