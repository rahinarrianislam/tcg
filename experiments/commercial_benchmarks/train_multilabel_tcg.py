"""Fit one binary TCG classifier per diagnosis."""

from hashlib import sha256
from pathlib import Path
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from experiments.commercial_benchmarks import waveform_ablation as wa


ROOT = Path("results/multilabel_tcg_v1")

AUDIT = Path(
    "results/diagnostic_label_audit/recording_label_audit.csv"
)

BASELINE = Path("results/waveform_ablation")

CLASSES = tuple(wa.CLASSES)
SEEDS = tuple(wa.SEEDS)

N_CLASSES = len(CLASSES)
NORMAL = CLASSES.index("NORM")

THRESHOLD = 0.5

EXPECTED_POSITIVES = np.array([
    495, 268, 540, 955, 515
])

EXPECTED_ELIGIBLE = np.array([
    2145, 2145, 2145, 2145, 2133
])


def membership(series):
    groups = [
        set(value.split("|")) if value else set()
        for value in series
    ]

    for group in groups:
        if not group.issubset(set(CLASSES)):
            raise ValueError(
                f"Unknown diagnostic class: {group}"
            )

    return np.array([
        [label in group for label in CLASSES]
        for group in groups
    ], dtype=bool)


def load_cohort():
    cohort = pd.read_csv(wa.MATCHED)

    cohort = cohort[
        cohort.split.isin(["train", "validation"])
    ].sort_values("ecg_id").reset_index(drop=True)

    if len(cohort) != 19228:
        raise ValueError("Unexpected cohort size.")

    if not cohort.ecg_id.is_unique:
        raise ValueError("Duplicate ECG IDs.")

    if not cohort.label.isin(CLASSES).all():
        raise ValueError("Unexpected assigned label.")

    metadata = pd.read_csv(
        "ptb-xl/1.0.3/ptbxl_database.csv",
        index_col="ecg_id",
        usecols=["ecg_id", "patient_id", "strat_fold"],
    )

    if not metadata.index.is_unique:
        raise ValueError("Duplicate metadata IDs.")

    metadata = metadata.loc[cohort.ecg_id]

    np.testing.assert_array_equal(
        metadata.patient_id.to_numpy(),
        cohort.patient_id.to_numpy(),
    )

    np.testing.assert_array_equal(
        metadata.strat_fold.to_numpy(),
        cohort.strat_fold.to_numpy(),
    )

    if metadata.patient_id.isna().any():
        raise ValueError("Missing patient IDs.")

    folds = metadata.strat_fold.to_numpy()

    if not np.isin(folds, np.arange(1, 10)).all():
        raise ValueError("Unexpected fold.")

    np.testing.assert_array_equal(
        cohort.split.to_numpy(),
        np.where(folds == 9, "validation", "train"),
    )

    # prevent patient overlap between folds
    if metadata.groupby("patient_id").strat_fold.nunique().max() != 1:
        raise ValueError("Patient overlap between folds.")

    if (folds == 9).sum() != 2146:
        raise ValueError("Unexpected validation size.")

    if metadata.loc[folds == 9, "patient_id"].nunique() != 1917:
        raise ValueError("Unexpected validation patient count.")

    return cohort, folds


def load_targets(cohort, folds):
    audit = pd.read_csv(
        AUDIT,
        keep_default_na=False,
    )

    if not audit.ecg_id.is_unique:
        raise ValueError("Duplicate audit IDs.")

    audit = audit.set_index("ecg_id").loc[cohort.ecg_id]

    np.testing.assert_array_equal(
        audit.patient_id.to_numpy(),
        cohort.patient_id.to_numpy(),
    )

    np.testing.assert_array_equal(
        audit.label.to_numpy(),
        cohort.label.to_numpy(),
    )

    np.testing.assert_array_equal(
        audit.strat_fold.to_numpy(),
        folds,
    )

    positive = membership(audit.positive)
    documented = membership(audit.documented)

    known = audit.maximum_likelihood.to_numpy() > 0

    np.testing.assert_array_equal(
        positive.any(axis=1),
        known,
    )

    # Every positive diagnosis must also appear in the documented code set.
    if (positive & ~documented).any():
        raise ValueError("Positive class missing from documentation.")

    # mask unknown-only statements independently for each class
    eligible = known[:, None] & (
        positive | ~documented
    )

    targets = positive.astype(np.int8)

    if targets.shape != (len(cohort), N_CLASSES):
        raise ValueError("Unexpected target dimensions.")

    validation = folds == 9

    np.testing.assert_array_equal(
        targets[validation].sum(axis=0),
        EXPECTED_POSITIVES,
    )

    np.testing.assert_array_equal(
        eligible[validation].sum(axis=0),
        EXPECTED_ELIGIBLE,
    )

    return targets, eligible


def describe_targets(folds, targets, eligible):
    groups = {
        "training": folds <= 7,
        "stopping": folds == 8,
        "validation": folds == 9,
    }

    rows = []

    for name, mask in groups.items():
        for c, label in enumerate(CLASSES):
            valid = mask & eligible[:, c]

            positive = int(targets[valid, c].sum())
            negative = int(valid.sum()) - positive

            if positive == 0 or negative == 0:
                raise ValueError(
                    f"Missing outcome: {name} / {label}"
                )

            rows.append({
                "split": name,
                "class": label,
                "eligible": int(valid.sum()),
                "positive": positive,
                "negative": negative,
                "excluded": int(mask.sum() - valid.sum()),
                "prevalence": positive / valid.sum(),
            })

    return pd.DataFrame(rows)


def fingerprint(x, cohort, folds, targets, eligible):
    # separate checkpoints when inputs or implementation change
    digest = sha256()

    for array in (
        x,
        cohort.ecg_id.to_numpy(),
        cohort.patient_id.to_numpy(),
        folds,
        targets,
        eligible,
    ):
        array = np.ascontiguousarray(array)

        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())

    # Include source files so target logic changes invalidate cached predictions.
    for path in (
        Path(__file__),
        Path(wa.__file__),
        Path("experiments/commercial_benchmarks/train_tensor_lgbm.py"),
        Path("preprocessing/fit.py"),
    ):
        digest.update(path.read_bytes())

    digest.update(lgb.__version__.encode())
    digest.update(np.__version__.encode())
    digest.update(pd.__version__.encode())

    return digest.hexdigest()


def check_scores(p, n):
    if p.shape != (n,):
        raise ValueError("Unexpected probability dimensions.")

    if not np.isfinite(p).all():
        raise ValueError("Nonfinite probabilities.")

    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Probabilities outside [0, 1].")


def train_binary(
    x,
    target,
    training,
    stopping,
    validation,
    seed,
):
    # remove constant features using training records only
    keep = pd.DataFrame(
        x[training]
    ).nunique().to_numpy() > 1

    features = x[:, keep]

    if not keep.any():
        raise ValueError("No usable features.")

    if np.isinf(features).any():
        raise ValueError("Infinite feature values.")

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=20,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        features[training],
        target[training],
        eval_set=[
            (
                features[stopping],
                target[stopping],
            )
        ],
        eval_metric="binary_logloss",
        callbacks=[
            lgb.early_stopping(50, verbose=False),
        ],
    )

    np.testing.assert_array_equal(
        model.classes_,
        np.array([0, 1]),
    )

    p = model.predict_proba(
        features[validation]
    )[:, 1]

    check_scores(p, int(validation.sum()))

    return (
        p,
        model.best_iteration_,
        keep,
        model,
    )


def fit_or_load(
    x,
    cohort,
    targets,
    eligible,
    folds,
    c,
    seed,
    run,
):
    label = CLASSES[c]

    training = (folds <= 7) & eligible[:, c]
    stopping = (folds == 8) & eligible[:, c]

    # retain identical prediction rows across all classifiers
    validation = folds == 9

    ids = cohort.ecg_id.to_numpy()[validation]
    patients = cohort.patient_id.to_numpy()[validation]

    path = run / f"{label}_seed{seed}.npz"
    model_path = run / f"{label}_seed{seed}.txt"

    # A complete checkpoint pairs the fitted model with its held-out predictions.
    if path.exists() and model_path.exists():
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(
                z["ecg_id"],
                ids,
            )

            np.testing.assert_array_equal(
                z["patient_id"],
                patients,
            )

            np.testing.assert_array_equal(
                z["actual"],
                targets[validation, c],
            )

            np.testing.assert_array_equal(
                z["eligible"],
                eligible[validation, c],
            )

            np.testing.assert_equal(
                z["label"].item(),
                label,
            )

            np.testing.assert_equal(
                z["seed"].item(),
                seed,
            )

            p = z["probabilities"]
            iteration = int(z["best_iteration"].item())
            features = int(z["keep"].sum())

        check_scores(p, len(ids))

        print(
            f"RESUMED | {label} | seed {seed}",
            flush=True,
        )

        return p, iteration, features

    print(
        f"\nTRAINING | {label} | seed {seed}",
        flush=True,
    )

    start = time.monotonic()

    p, iteration, keep, model = train_binary(
        x,
        targets[:, c],
        training,
        stopping,
        validation,
        seed,
    )

    elapsed = time.monotonic() - start

    temporary_model = model_path.with_suffix(".tmp")

    model.booster_.save_model(
        str(temporary_model),
        num_iteration=iteration,
    )

    temporary_model.replace(model_path)

    temporary = path.with_suffix(".tmp.npz")

    np.savez_compressed(
        temporary,
        ecg_id=ids,
        patient_id=patients,
        actual=targets[validation, c],
        eligible=eligible[validation, c],
        probabilities=p,
        label=label,
        seed=seed,
        keep=keep,
        best_iteration=iteration,
        elapsed_seconds=elapsed,
    )

    temporary.replace(path)

    completed = len(list(run.glob("*_seed*.npz")))

    print(
        f"SAVED {completed}/25 | "
        f"{label} | seed {seed} | "
        f"iteration {iteration} | "
        f"{elapsed:.1f} sec",
        flush=True,
    )

    return p, iteration, int(keep.sum())


def load_baseline(cohort, folds):
    validation = folds == 9

    ids = cohort.ecg_id.to_numpy()[validation]
    patients = cohort.patient_id.to_numpy()[validation]

    assigned = np.array([
        CLASSES.index(label)
        for label in cohort.label
    ])[validation]

    predictions = []

    # Compare against the same seed set used for the binary ensemble.
    for seed in SEEDS:
        path = BASELINE / f"qrs_t_seed{seed}.npz"

        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(
                z["ecg_id"],
                ids,
            )

            np.testing.assert_array_equal(
                z["patient_id"],
                patients,
            )

            np.testing.assert_array_equal(
                z["actual"],
                assigned,
            )

            np.testing.assert_array_equal(
                z["classes"],
                CLASSES,
            )

            p = z["probabilities"]

        if p.shape != (2146, N_CLASSES):
            raise ValueError("Unexpected baseline dimensions.")

        if not np.isfinite(p).all():
            raise ValueError("Invalid baseline scores.")

        if not ((p >= 0) & (p <= 1)).all():
            raise ValueError("Invalid baseline probabilities.")

        np.testing.assert_allclose(
            p.sum(axis=1),
            1.0,
            atol=1e-6,
            rtol=0,
        )

        predictions.append(p)

    return np.mean(predictions, axis=0)


def binary_metrics(y, p):
    pred = (p >= THRESHOLD).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    return {
        "eligible": len(y),
        "positive": int(y.sum()),
        "AUROC": roc_auc_score(y, p),
        "AP": average_precision_score(y, p),
        "Brier": brier_score_loss(y, p),
        "precision": precision_score(
            y, pred, zero_division=0
        ),
        "recall": recall_score(
            y, pred, zero_division=0
        ),
        "specificity": tn / (tn + fp),
        "F1": f1_score(
            y, pred, zero_division=0
        ),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def evaluate(
    name,
    targets,
    eligible,
    probabilities,
    run,
):
    rows = []

    for c, label in enumerate(CLASSES):
        mask = eligible[:, c]

        y = targets[mask, c]
        p = probabilities[mask, c]

        metrics = binary_metrics(y, p)

        rows.append({
            "model": name,
            "class": label,
            **metrics,
        })

        # Store counts for each class separately because a recording may have several labels.
        cm = np.array([
            [metrics["TN"], metrics["FP"]],
            [metrics["FN"], metrics["TP"]],
        ])

        pd.DataFrame(
            cm,
            index=["absent", "present"],
            columns=["absent", "present"],
        ).to_csv(
            run / f"confusion_{name}_{label}.csv",
            index_label="reference",
        )

    results = pd.DataFrame(rows)

    pred = probabilities >= THRESHOLD

    # evaluate micro F1 only over known target entries
    micro_f1 = f1_score(
        targets[eligible],
        pred[eligible],
        zero_division=0,
    )

    disease_cols = [
        i for i in range(N_CLASSES)
        if i != NORMAL
    ]

    known = eligible.any(axis=1)

    normal_and_disease = (
        pred[:, NORMAL]
        & pred[:, disease_cols].any(axis=1)
    )

    no_prediction = ~pred.any(axis=1)

    summary = {
        "model": name,
        "macro_AUROC": results.AUROC.mean(),
        "macro_AP": results.AP.mean(),
        "macro_F1": results.F1.mean(),
        "micro_F1": micro_f1,
        "macro_recall": results.recall.mean(),
        "macro_precision": results.precision.mean(),
        "macro_Brier": results.Brier.mean(),
        "no_prediction": int(
            no_prediction[known].sum()
        ),
        "normal_and_disease": int(
            normal_and_disease[known].sum()
        ),
        "multiple_predictions": int(
            (pred[known].sum(axis=1) > 1).sum()
        ),
    }

    return results, summary


def main():
    started = time.monotonic()

    if CLASSES != ("CD", "HYP", "MI", "NORM", "STTC"):
        raise ValueError("Unexpected diagnostic ordering.")

    if SEEDS != (42, 43, 44, 45, 46):
        raise ValueError("Unexpected training seeds.")

    ROOT.mkdir(parents=True, exist_ok=True)

    cohort, folds = load_cohort()

    targets, eligible = load_targets(
        cohort,
        folds,
    )

    distribution = describe_targets(
        folds,
        targets,
        eligible,
    )

    print("\n=== MULTILABEL TARGET DISTRIBUTION ===")
    print(distribution.round(5).to_string(index=False))

    baseline = load_baseline(cohort, folds)

    validation = folds == 9

    y = targets[validation]
    valid = eligible[validation]

    print("\nPreparing QRS + T features...", flush=True)

    # preserve the original 191-feature representation
    x = wa.prepare(cohort)["qrs_t"]

    if x.shape != (19228, 191):
        raise ValueError("Unexpected feature dimensions.")

    if np.isinf(x).any():
        raise ValueError("Infinite feature values.")

    signature = fingerprint(
        x,
        cohort,
        folds,
        targets,
        eligible,
    )

    run = ROOT / signature[:20]
    run.mkdir(parents=True, exist_ok=True)

    print(f"\nRun directory: {run}", flush=True)

    distribution.to_csv(
        run / "target_distribution.csv",
        index=False,
    )

    configuration = {
        "fingerprint": signature,
        "classes": CLASSES,
        "seeds": SEEDS,
        "threshold": THRESHOLD,
        "features": 191,
        "representation": "qrs_t",
        "objective": "binary",
        "training_folds": list(range(1, 8)),
        "stopping_fold": 8,
        "validation_fold": 9,
        "lightgbm": lgb.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }

    (run / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    baseline_classes, baseline_summary = evaluate(
        "single_label",
        y,
        valid,
        baseline,
        run,
    )

    # reproduce the previous multilabel ranking experiment
    np.testing.assert_allclose(
        baseline_summary["macro_AUROC"],
        0.89924,
        atol=0.00001,
        rtol=0,
    )

    np.testing.assert_allclose(
        baseline_summary["macro_AP"],
        0.76413,
        atol=0.00001,
        rtol=0,
    )

    print("\nPASS | Original multilabel ranking reproduced.")
    print("Planned binary classifier fits: 25")

    ensemble = np.empty(
        (validation.sum(), N_CLASSES)
    )

    individual = []

    for c, label in enumerate(CLASSES):
        print(f"\n=== {label} ===", flush=True)

        scores = []

        for seed in SEEDS:
            p, iteration, features = fit_or_load(
                x,
                cohort,
                targets,
                eligible,
                folds,
                c,
                seed,
                run,
            )

            scores.append(p)

            mask = valid[:, c]

            metrics = binary_metrics(
                y[mask, c],
                p[mask],
            )

            individual.append({
                "class": label,
                "seed": seed,
                "best_iteration": iteration,
                "features": features,
                **metrics,
            })

            print(
                f"AUROC {metrics['AUROC']:.5f} | "
                f"AP {metrics['AP']:.5f} | "
                f"F1 {metrics['F1']:.5f}",
                flush=True,
            )

            pd.DataFrame(individual).to_csv(
                run / "individual_results.csv",
                index=False,
            )

        # Independent class probabilities can sum to more than one.
        ensemble[:, c] = np.mean(scores, axis=0)

        check_scores(
            ensemble[:, c],
            int(validation.sum()),
        )

    # independent probabilities need not sum to one
    np.savez_compressed(
        run / "ensemble_predictions.npz",
        ecg_id=cohort.ecg_id.to_numpy()[validation],
        patient_id=cohort.patient_id.to_numpy()[validation],
        actual=y,
        eligible=valid,
        probabilities=ensemble,
        baseline_probabilities=baseline,
        classes=np.asarray(CLASSES),
    )

    multilabel_classes, multilabel_summary = evaluate(
        "multilabel",
        y,
        valid,
        ensemble,
        run,
    )

    per_class = pd.concat(
        [baseline_classes, multilabel_classes],
        ignore_index=True,
    )

    per_class.to_csv(
        run / "per_class_results.csv",
        index=False,
    )

    summary = pd.DataFrame([
        baseline_summary,
        multilabel_summary,
    ]).set_index("model")

    summary.to_csv(run / "ensemble_results.csv")

    print("\n=== ENSEMBLE COMPARISON ===")
    print(summary.round(5).to_string())

    for metric in (
        "AUROC",
        "AP",
        "F1",
        "recall",
        "precision",
        "specificity",
        "Brier",
    ):
        table = per_class.pivot(
            index="class",
            columns="model",
            values=metric,
        )

        table["difference"] = (
            table["multilabel"]
            - table["single_label"]
        )

        print(f"\n=== {metric.upper()} ===")
        print(table.round(5).to_string())

    seed_metrics = [
        "AUROC",
        "AP",
        "F1",
        "recall",
        "precision",
    ]

    seed_summary = pd.DataFrame(
        individual
    ).groupby("class")[seed_metrics].agg(
        ["mean", "std"]
    )

    seed_summary.to_csv(
        run / "seed_summary.csv"
    )

    print("\n=== FIVE-SEED SUMMARY ===")
    print(seed_summary.round(5).to_string())

    elapsed = (time.monotonic() - started) / 60

    print(f"\nElapsed: {elapsed:.2f} minutes")
    print(f"DONE | {run}", flush=True)


if __name__ == "__main__":
    main()