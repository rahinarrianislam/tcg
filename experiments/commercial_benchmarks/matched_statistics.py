"""Bootstrap matched classifier differences by patient."""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


ROOT = Path("results/matched_comparison")
OUTPUT = ROOT / "statistics"

CLASSES = np.array(["CD", "HYP", "MI", "NORM", "STTC"])

MODELS = (
    "TCG_QRS_T",
    "GE_12SL_3lead",
    "Glasgow_3lead",
    "ECGDeli_3lead",
    "GE_12SL_all",
    "Glasgow_all",
    "ECGDeli_all",
)

SEEDS = (42, 43, 44, 45, 46)

N_BOOT = 10000


def load_predictions():

    # prevent mixing predictions from different exp. runs
    tcg_files = [
        (ROOT / f"TCG_QRS_T_seed{s}.npz").exists()
        for s in SEEDS
    ]

    # Mixing partial seed sets from two runs would change the ensemble.
    if any(tcg_files) and not all(tcg_files):
        raise ValueError("Incomplete matched TCG prediction set.")

    reference = None
    predictions = {}

    for model in MODELS:
        scores = []

        for seed in SEEDS:
            path = ROOT / f"{model}_seed{seed}.npz"

            # reuse existing QRS + T predictions if stored separately
            if model == "TCG_QRS_T" and not path.exists():
                path = (
                    Path("results/waveform_ablation")
                    / f"qrs_t_seed{seed}.npz"
                )

            with np.load(path, allow_pickle=False) as z:
                key = "ecg_ids" if "ecg_ids" in z else "ecg_id"

                ids = z[key]
                patients = z["patient_id"]
                actual = z["actual"]
                classes = z["classes"]
                p = z["probabilities"]

            np.testing.assert_array_equal(classes, CLASSES)

            assert ids.shape == (2146,)
            assert patients.shape == (2146,)
            assert actual.shape == (2146,)
            assert p.shape == (2146, 5)

            assert np.unique(ids).size == len(ids)
            assert np.isfinite(patients).all()
            assert np.isfinite(p).all()
            assert ((p >= 0) & (p <= 1)).all()

            np.testing.assert_allclose(
                p.sum(axis=1), 1.0, atol=1e-6
            )

            # align recordings before paired comparisons
            order = np.argsort(ids)

            ids = ids[order]
            patients = patients[order]
            actual = actual[order]
            p = p[order]

            if reference is None:
                reference = (ids, patients, actual)

            for observed, expected in zip(
                (ids, patients, actual), reference
            ):
                np.testing.assert_array_equal(
                    observed, expected
                )

            scores.append(p)

        # Each ECG contributes one probability vector regardless of seed count.
        predictions[model] = np.mean(scores, axis=0)

    ids, patients, actual = reference

    assert np.unique(patients).size == 1917

    np.testing.assert_array_equal(
        np.bincount(actual, minlength=5),
        [340, 139, 401, 928, 338],
    )

    return ids, patients, actual, predictions



def overall_metrics(y, p):
    pred = p.argmax(axis=1)
    binary = np.eye(len(CLASSES))[y]

    return {
        "macro_auroc": roc_auc_score(
            y, p, multi_class="ovr", average="macro"
        ),
        "macro_ap": average_precision_score(
            binary, p, average="macro"
        ),
        "macro_f1": f1_score(
            y, pred, average="macro", zero_division=0
        ),
        "balanced_acc": balanced_accuracy_score(y, pred),
        "accuracy": accuracy_score(y, pred),
    }



def class_metrics(model, y, p):
    pred = p.argmax(axis=1)

    cm = confusion_matrix(
        y, pred, labels=np.arange(len(CLASSES))
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y,
            pred,
            labels=np.arange(len(CLASSES)),
            zero_division=0,
        )
    )

    rows = []

    for i, label in enumerate(CLASSES):
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp

        rows.append({
            "model": model,
            "class": label,
            "support": support[i],
            "AUROC": roc_auc_score(y == i, p[:, i]),
            "AP": average_precision_score(y == i, p[:, i]),
            "precision": precision[i],
            "recall": recall[i],
            "specificity": tn / (tn + fp),
            "F1": f1[i],
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
        })

    return rows



def ranking_plans(y, predictions):
    plans = []

    for model in MODELS:
        p = predictions[model]

        for c in range(len(CLASSES)):
            order = np.argsort(p[:, c])

            # retain equal-score groups for AUROC computation
            starts = np.r_[
                0,
                1 + np.flatnonzero(
                    np.diff(p[order, c])
                ),
            ]

            plans.append((
                order,
                starts,
                y[order] == c,
            ))

    return plans



def weighted_auroc(weights, plans):
    values = []

    for order, starts, positive in plans:
        w = weights[order]

        # Patient multiplicities change pair counts without changing the score order.
        pos = np.add.reduceat(
            w * positive, starts
        )

        neg = np.add.reduceat(
            w * ~positive, starts
        )

        if pos.sum() == 0 or neg.sum() == 0:
            raise ValueError("Bootstrap sample missing a class.")

        # tied positive-negative pairs receive half credit
        wins = pos @ (
            np.cumsum(neg) - 0.5 * neg
        )

        values.append(
            wins / (pos.sum() * neg.sum())
        )

    return np.asarray(values).reshape(
        len(MODELS), len(CLASSES)
    ).mean(axis=1)



def weighted_classification(weights, encoded):
    values = []

    for codes in encoded:
        # Flattened true and predicted class pairs index the confusion cells.
        cm = np.bincount(
            codes,
            weights=weights,
            minlength=25,
        ).reshape(5, 5)

        tp = np.diag(cm)
        actual = cm.sum(axis=1)
        predicted = cm.sum(axis=0)

        recall = tp / actual

        f1 = np.divide(
            2 * tp,
            actual + predicted,
            out=np.zeros(5),
            where=(actual + predicted) > 0,
        )

        values.append([
            f1.mean(),
            recall.mean(),
            tp.sum() / cm.sum(),
        ])

    return np.asarray(values)



def bootstrap(patients, y, predictions, overall):
    group, unique = pd.factorize(patients)

    n = len(unique)
    rng = np.random.default_rng(42)

    plans = ranking_plans(y, predictions)

    encoded = [
        5 * y + predictions[m].argmax(axis=1)
        for m in MODELS
    ]

    metrics = [
        "macro_auroc",
        "macro_f1",
        "balanced_acc",
        "accuracy",
    ]

    def calculate(weights):
        auc = weighted_auroc(weights, plans)

        classification = weighted_classification(
            weights, encoded
        )

        return np.column_stack([
            auc, classification
        ])

    base = calculate(np.ones(len(y)))

    # verify optimized calculations against scikit-learn
    np.testing.assert_allclose(
        base,
        overall.loc[list(MODELS), metrics].to_numpy(),
        atol=1e-10,
        rtol=1e-10,
    )

    print("\nAll baseline calculations verified.")

    draws = np.empty(
        (N_BOOT, len(MODELS), len(metrics))
    )

    for i in range(N_BOOT):
        # resample patients while retaining ECGs
        counts = np.bincount(
            rng.integers(n, size=n),
            minlength=n,
        )

        draws[i] = calculate(counts[group])

        if (i + 1) % 500 == 0:
            print(
                f"Bootstrap {i + 1}/{N_BOOT}",
                flush=True
            )

    rows = []

    # Subtract within each draw to preserve covariance between classifiers.
    for j, competitor in enumerate(MODELS[1:], 1):
        for k, metric in enumerate(metrics):
            delta = base[0, k] - base[j, k]

            paired = draws[:, 0, k] - draws[:, j, k]

            lo, hi = np.quantile(
                paired, [0.025, 0.975]
            )

            # adjust for six competitors within each metric
            tail = 0.025 / (len(MODELS) - 1)

            adjusted_lo, adjusted_hi = np.quantile(
                paired, [tail, 1 - tail]
            )

            rows.append({
                "competitor": competitor,
                "metric": metric,
                "TCG_minus_competitor": delta,
                "lower_95": lo,
                "upper_95": hi,
                "adjusted_lower": adjusted_lo,
                "adjusted_upper": adjusted_hi,
                "adjusted_excludes_zero": (
                    adjusted_lo > 0 or adjusted_hi < 0
                ),
            })

    return pd.DataFrame(rows)



def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    ids, patients, y, predictions = load_predictions()

    print(
        f"Matched cohort: {len(ids)} ECGs | "
        f"{len(np.unique(patients))} patients"
    )

    overall = pd.DataFrame({
        model: overall_metrics(y, p)
        for model, p in predictions.items()
    }).T

    overall.index.name = "model"

    print("\n=== ENSEMBLE METRICS ===")
    print(overall.round(5).to_string())

    overall.to_csv(OUTPUT / "ensemble_metrics.csv")

    rows = []

    for model, p in predictions.items():
        rows.extend(class_metrics(model, y, p))

    per_class = pd.DataFrame(rows)

    per_class.to_csv(
        OUTPUT / "per_class_metrics.csv", index=False
    )

    for metric in ["AUROC", "recall", "precision", "F1"]:
        print(f"\n=== PER CLASS {metric.upper()} ===")

        table = per_class.pivot(
            index="model",
            columns="class",
            values=metric,
        )

        print(table.round(4).to_string())

    results = bootstrap(
        patients, y, predictions, overall
    )

    results.to_csv(
        OUTPUT / "paired_comparisons.csv",
        index=False,
    )

    print("\n=== PAIRED PATIENT-BOOTSTRAP COMPARISONS ===")
    print(results.round(6).to_string(index=False))

    print(f"\nDONE | {OUTPUT}")



if __name__ == "__main__":
    main()