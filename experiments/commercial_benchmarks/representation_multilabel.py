"""Compare waveform encodings and diagnostic training targets."""

from hashlib import sha256
from pathlib import Path
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from experiments.commercial_benchmarks import waveform_ablation as wa
from experiments.commercial_benchmarks import train_multilabel_tcg as ml


ROOT = Path("results/representation_multilabel_v1")

CLASSES = tuple(wa.CLASSES)
N_CLASSES = len(CLASSES)
NORMAL = CLASSES.index("NORM")

SEEDS = tuple(range(42, 52))

VIEWS = (
    "qrs_t",
    "original",
    "all_grouped",
    "all_hybrid",
    "qrs",
    "t",
    "p_qrs",
    "p_t",
    "p",
)

STRATEGIES = (
    "multiclass",
    "binary_assigned",
    "binary_multilabel",
)

HELD_FOLDS = (1, 2, 3, 4, 5, 6, 7, 9)

TOTAL_FITS = (
    len(VIEWS)
    * len(SEEDS)
    * len(HELD_FOLDS)
    * (1 + 2 * N_CLASSES)
)

PARAMETERS = {
    "n_estimators": 2000,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "subsample_for_bin": 50000,
    "colsample_bytree": 0.8,
    "subsample": 0.8,
    "subsample_freq": 1,
    "min_child_samples": 20,
    "n_jobs": -1,
    "verbose": -1,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_npz(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")

    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def save_csv(frame, path):
    temporary = path.with_suffix(".tmp.csv")

    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def fingerprint(cohort, folds, y, targets, eligible, data):
    digest = sha256()

    arrays = [
        cohort.ecg_id.to_numpy(),
        cohort.patient_id.to_numpy(),
        folds,
        y,
        targets,
        eligible,
    ]

    for view in VIEWS:
        arrays.append(data[view])

    for array in arrays:
        a = np.ascontiguousarray(array)

        digest.update(str(a.dtype).encode())
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())

    # Source edits change the fingerprint even when model settings stay fixed.
    for path in (
        Path(__file__),
        Path(wa.__file__),
        Path(ml.__file__),
        Path("experiments/commercial_benchmarks/train_tensor_lgbm.py"),
        Path("preprocessing/fit.py"),
    ):
        digest.update(path.read_bytes())

    for version in (
        np.__version__,
        pd.__version__,
        lgb.__version__,
        sklearn.__version__,
    ):
        digest.update(version.encode())

    return digest.hexdigest()


def validate_scores(p, n, multiclass):
    expected = (n, N_CLASSES) if multiclass else (n,)

    require(
        p.shape == expected,
        f"Unexpected prediction shape: {p.shape}",
    )

    require(
        np.isfinite(p).all(),
        "Nonfinite prediction.",
    )

    require(
        ((p >= 0) & (p <= 1)).all(),
        "Probability outside [0, 1].",
    )

    # Only mutually exclusive class probabilities must sum to one.
    if multiclass:
        np.testing.assert_allclose(
            p.sum(axis=1),
            1.0,
            atol=1e-6,
            rtol=0,
        )


def train_one(
    x,
    target,
    training,
    stopping,
    evaluation,
    seed,
    multiclass,
):
    # determine usable features from training ECGs only
    keep = pd.DataFrame(
        x[training]
    ).nunique().to_numpy() > 1

    require(keep.any(), "No usable features.")

    expected_classes = np.arange(
        N_CLASSES if multiclass else 2
    )

    for mask in (training, stopping):
        np.testing.assert_array_equal(
            np.unique(target[mask]),
            expected_classes,
        )

    params = PARAMETERS.copy()

    params["random_state"] = seed

    if multiclass:
        params["objective"] = "multiclass"
        params["num_class"] = N_CLASSES
        metric = "multi_logloss"
    else:
        params["objective"] = "binary"
        metric = "binary_logloss"

    model = lgb.LGBMClassifier(**params)

    model.fit(
        x[training][:, keep],
        target[training],
        eval_set=[
            (
                x[stopping][:, keep],
                target[stopping],
            )
        ],
        eval_metric=metric,
        callbacks=[
            lgb.early_stopping(50, verbose=False),
        ],
    )

    np.testing.assert_array_equal(
        model.classes_,
        expected_classes,
    )

    p = model.predict_proba(x[evaluation][:, keep])

    if not multiclass:
        p = p[:, 1]

    validate_scores(
        p,
        int(evaluation.sum()),
        multiclass,
    )

    return p, int(model.best_iteration_), int(keep.sum())


def fit_or_load(
    x,
    target,
    usable,
    folds,
    ids,
    patients,
    view,
    strategy,
    label,
    seed,
    held,
    run,
    progress,
):
    folder = run / "checkpoints" / view / strategy
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / f"{label}_fold{held}_seed{seed}.npz"

    multiclass = strategy == "multiclass"

    # exclude the held fold from every training operation
    training = (folds <= 7) & (folds != held) & usable
    stopping = (folds == 8) & usable
    evaluation = folds == held

    require(
        not (training & evaluation).any(),
        "Training and evaluation overlap.",
    )

    # Check the saved fold and target identity before reusing predictions.
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(
                z["ecg_id"], ids[evaluation]
            )

            np.testing.assert_array_equal(
                z["patient_id"], patients[evaluation]
            )

            np.testing.assert_array_equal(
                z["actual"], target[evaluation]
            )

            np.testing.assert_array_equal(
                z["usable"], usable[evaluation]
            )

            np.testing.assert_array_equal(
                z["classes"], CLASSES
            )

            require(z["seed"].item() == seed, "Seed mismatch.")
            require(z["held"].item() == held, "Fold mismatch.")
            require(z["view"].item() == view, "View mismatch.")

            require(
                z["strategy"].item() == strategy,
                "Strategy mismatch.",
            )

            require(
                z["label"].item() == label,
                "Class mismatch.",
            )

            p = z["probabilities"]

        validate_scores(
            p,
            int(evaluation.sum()),
            multiclass,
        )

        progress["resumed"] += 1

    else:
        started = time.monotonic()

        p, iteration, features = train_one(
            x,
            target,
            training,
            stopping,
            evaluation,
            seed,
            multiclass,
        )

        elapsed = time.monotonic() - started

        save_npz(
            path,
            ecg_id=ids[evaluation],
            patient_id=patients[evaluation],
            actual=target[evaluation],
            usable=usable[evaluation],
            probabilities=p,
            classes=np.asarray(CLASSES),
            view=view,
            strategy=strategy,
            label=label,
            seed=seed,
            held=held,
            best_iteration=iteration,
            features=features,
            training_count=int(training.sum()),
            stopping_count=int(stopping.sum()),
            elapsed_seconds=elapsed,
        )

        progress["trained"] += 1
        progress["seconds"] += elapsed

    progress["complete"] += 1

    completed = progress["complete"]

    if completed % 10 == 0 or completed == TOTAL_FITS:
        remaining = TOTAL_FITS - completed

        if progress["trained"]:
            average = (
                progress["seconds"]
                / progress["trained"]
            )

            eta = f"{average * remaining / 3600:.2f} h"
        else:
            eta = "pending"

        elapsed = (
            time.monotonic() - progress["start"]
        ) / 60

        print(
            f"SAVED {completed}/{TOTAL_FITS} | "
            f"{100 * completed / TOTAL_FITS:.2f}% | "
            f"{view} | {strategy} | {label} | "
            f"fold {held} | seed {seed} | "
            f"{elapsed:.1f} min | ETA {eta}",
            flush=True,
        )

    return p


def generate_predictions(
    x,
    view,
    strategy,
    y,
    targets,
    eligible,
    folds,
    ids,
    patients,
    run,
    progress,
):
    # Missing entries remain visible until every held fold has been populated.
    scores = np.full(
        (len(SEEDS), len(y), N_CLASSES),
        np.nan,
        dtype=np.float64,
    )

    known = eligible.any(axis=1)

    for held in HELD_FOLDS:
        evaluation = folds == held

        for j, seed in enumerate(SEEDS):
            if strategy == "multiclass":
                scores[j, evaluation] = fit_or_load(
                    x=x,
                    target=y,
                    usable=known,
                    folds=folds,
                    ids=ids,
                    patients=patients,
                    view=view,
                    strategy=strategy,
                    label="all",
                    seed=seed,
                    held=held,
                    run=run,
                    progress=progress,
                )

            else:
                for c, label in enumerate(CLASSES):
                    if strategy == "binary_assigned":
                        target = (y == c).astype(np.int8)

                    elif strategy == "binary_multilabel":
                        target = targets[:, c]

                    else:
                        raise ValueError(strategy)

                    # match eligibility across binary strategies
                    scores[j, evaluation, c] = fit_or_load(
                        x=x,
                        target=target,
                        usable=eligible[:, c],
                        folds=folds,
                        ids=ids,
                        patients=patients,
                        view=view,
                        strategy=strategy,
                        label=label,
                        seed=seed,
                        held=held,
                        run=run,
                        progress=progress,
                    )

    development = folds <= 7
    validation = folds == 9

    require(
        np.isfinite(scores[:, development]).all(),
        "Incomplete out-of-fold predictions.",
    )

    require(
        np.isfinite(scores[:, validation]).all(),
        "Incomplete validation predictions.",
    )

    require(
        np.isnan(scores[:, folds == 8]).all(),
        "Unexpected early-stopping predictions.",
    )

    return scores


def optimize_thresholds(y, eligible, p):
    thresholds = np.zeros(N_CLASSES)
    rows = []

    # Select a separate decision threshold for each diagnosis.
    for c, label in enumerate(CLASSES):
        mask = eligible[:, c]

        actual = y[mask, c]
        probabilities = p[mask, c]

        require(
            np.unique(actual).size == 2,
            f"Missing outcome for {label}.",
        )

        precision, recall, candidates = (
            precision_recall_curve(actual, probabilities)
        )

        precision = precision[:-1]
        recall = recall[:-1]

        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(precision),
            where=(precision + recall) > 0,
        )

        # favor the higher threshold when F1 is tied
        best = np.flatnonzero(
            np.isclose(
                f1,
                f1.max(),
                atol=1e-12,
                rtol=0,
            )
        )[-1]

        threshold = float(candidates[best])
        thresholds[c] = threshold

        predicted = probabilities >= threshold

        np.testing.assert_allclose(
            f1_score(actual, predicted),
            f1[best],
            atol=1e-10,
            rtol=0,
        )

        rows.append({
            "class": label,
            "threshold": threshold,
            "OOF_F1": f1[best],
            "OOF_precision": precision[best],
            "OOF_recall": recall[best],
            "eligible": int(mask.sum()),
            "positive": int(actual.sum()),
        })

    return thresholds, rows


def evaluate(
    y,
    eligible,
    p,
    thresholds,
    view,
    strategy,
    rule,
    seed,
):
    pred = p >= thresholds
    rows = []

    for c, label in enumerate(CLASSES):
        mask = eligible[:, c]

        actual = y[mask, c]
        prob = p[mask, c]
        called = pred[mask, c]

        tn, fp, fn, tp = confusion_matrix(
            actual,
            called,
            labels=[0, 1],
        ).ravel()

        rows.append({
            "view": view,
            "strategy": strategy,
            "rule": rule,
            "seed": seed,
            "class": label,
            "threshold": thresholds[c],
            "eligible": int(mask.sum()),
            "positive": int(actual.sum()),
            "AUROC": roc_auc_score(actual, prob),
            "AP": average_precision_score(actual, prob),
            "Brier": np.mean((prob - actual) ** 2),
            "F1": f1_score(
                actual, called, zero_division=0
            ),
            "recall": recall_score(
                actual, called, zero_division=0
            ),
            "precision": precision_score(
                actual, called, zero_division=0
            ),
            "specificity": tn / (tn + fp),
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
        })

    frame = pd.DataFrame(rows)

    summary = {
        "view": view,
        "strategy": strategy,
        "rule": rule,
        "seed": seed,
        "macro_AUROC": frame.AUROC.mean(),
        "macro_AP": frame.AP.mean(),
        "macro_Brier": frame.Brier.mean(),
        "macro_F1": frame.F1.mean(),
        "macro_recall": frame.recall.mean(),
        "macro_precision": frame.precision.mean(),
        "macro_specificity": frame.specificity.mean(),
        "micro_F1": f1_score(
            y[eligible],
            pred[eligible],
            zero_division=0,
        ),
    }

    known = eligible.any(axis=1)

    disease = [
        i for i in range(N_CLASSES)
        if i != NORMAL
    ]

    # distinguish raw model behavior from evaluable calls
    for prefix, calls in (
        ("raw", pred),
        ("eligible", pred & eligible),
    ):
        mixed = (
            calls[:, NORMAL]
            & calls[:, disease].any(axis=1)
        )

        summary[f"{prefix}_normal_and_disease"] = int(
            mixed[known].sum()
        )

        summary[f"{prefix}_no_prediction"] = int(
            (~calls[known].any(axis=1)).sum()
        )

        summary[f"{prefix}_multiple_predictions"] = int(
            (calls[known].sum(axis=1) > 1).sum()
        )

    return summary, rows


def main():
    start = time.monotonic()

    require(
        CLASSES == ("CD", "HYP", "MI", "NORM", "STTC"),
        "Unexpected diagnostic class ordering.",
    )

    require(
        set(VIEWS) == set(wa.VIEWS),
        "Representation mismatch.",
    )

    require(TOTAL_FITS == 7920, "Unexpected fit count.")

    print("=== LARGE-SCALE TCG REPRESENTATION STUDY ===")
    print(f"Representations: {len(VIEWS)}")
    print(f"Strategies: {len(STRATEGIES)}")
    print(f"Seeds: {len(SEEDS)}")
    print(f"Planned fits: {TOTAL_FITS:,}")

    cohort, folds = ml.load_cohort()

    targets, eligible = ml.load_targets(
        cohort,
        folds,
    )

    ids = cohort.ecg_id.to_numpy()
    patients = cohort.patient_id.to_numpy()

    y = np.array([
        CLASSES.index(label)
        for label in cohort.label
    ], dtype=np.int64)

    known = eligible.any(axis=1)

    require(
        targets[
            np.flatnonzero(known),
            y[known],
        ].all(),
        "Assigned diagnosis missing from positive targets.",
    )

    development = folds <= 7
    stopping = folds == 8
    validation = folds == 9

    print(f"Development ECGs: {development.sum():,}")
    print(f"Early stopping ECGs: {stopping.sum():,}")
    print(f"Validation ECGs: {validation.sum():,}")
    print(f"Evaluable ECGs: {(validation & known).sum():,}")

    print("\nPreparing all nine representations...", flush=True)

    data = wa.prepare(cohort)

    # The hybrid appends samples while the other views share a fixed feature budget.
    for view in VIEWS:
        x = data[view]

        expected = 371 if view == "all_hybrid" else 191

        require(
            x.shape == (len(cohort), expected),
            f"Unexpected feature shape for {view}.",
        )

        require(
            not np.isinf(x).any(),
            f"Infinite features for {view}.",
        )

    signature = fingerprint(
        cohort,
        folds,
        y,
        targets,
        eligible,
        data,
    )

    run = ROOT / signature[:20]
    run.mkdir(parents=True, exist_ok=True)

    print(f"\nRun directory: {run}", flush=True)

    configuration = {
        "fingerprint": signature,
        "classes": CLASSES,
        "views": VIEWS,
        "strategies": STRATEGIES,
        "seeds": SEEDS,
        "held_folds": HELD_FOLDS,
        "training_folds": list(range(1, 8)),
        "stopping_fold": 8,
        "validation_fold": 9,
        "planned_fits": TOTAL_FITS,
        "parameters": PARAMETERS,
        "fixed_threshold": 0.5,
        "threshold_selection": "per-class OOF F1",
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "lightgbm": lgb.__version__,
        "sklearn": sklearn.__version__,
    }

    (run / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    save_csv(
        ml.describe_targets(folds, targets, eligible),
        run / "target_distribution.csv",
    )

    progress = {
        "complete": 0,
        "resumed": 0,
        "trained": 0,
        "seconds": 0.0,
        "start": start,
    }

    ensemble_results = []
    individual_results = []
    per_class_results = []
    threshold_results = []

    for view in VIEWS:
        x = data[view]

        for strategy in STRATEGIES:
            print(
                f"\n=== {view.upper()} | "
                f"{strategy.upper()} ===",
                flush=True,
            )

            scores = generate_predictions(
                x,
                view,
                strategy,
                y,
                targets,
                eligible,
                folds,
                ids,
                patients,
                run,
                progress,
            )

            oof = scores[:, development].mean(axis=0)

            thresholds, selected = optimize_thresholds(
                targets[development],
                eligible[development],
                oof,
            )

            for row in selected:
                threshold_results.append({
                    "view": view,
                    "strategy": strategy,
                    **row,
                })

            save_csv(
                pd.DataFrame(threshold_results),
                run / "locked_thresholds.csv",
            )

            validation_scores = scores[:, validation]
            ensemble = validation_scores.mean(axis=0)

            folder = run / "predictions"
            folder.mkdir(exist_ok=True)

            save_npz(
                folder / f"{view}_{strategy}.npz",
                ecg_id=ids[validation],
                patient_id=patients[validation],
                actual=targets[validation],
                eligible=eligible[validation],
                assigned=y[validation],
                probabilities=ensemble,
                seed_probabilities=validation_scores,
                thresholds=thresholds,
                classes=np.asarray(CLASSES),
                seeds=np.asarray(SEEDS),
            )

            save_npz(
                folder / f"{view}_{strategy}_oof.npz",
                ecg_id=ids[development],
                patient_id=patients[development],
                actual=targets[development],
                eligible=eligible[development],
                assigned=y[development],
                fold=folds[development],
                probabilities=oof,
                classes=np.asarray(CLASSES),
            )

            for rule, cutoff in (
                ("fixed", np.full(N_CLASSES, 0.5)),
                ("optimized", thresholds),
            ):
                summary, rows = evaluate(
                    targets[validation],
                    eligible[validation],
                    ensemble,
                    cutoff,
                    view,
                    strategy,
                    rule,
                    "ensemble",
                )

                ensemble_results.append(summary)
                per_class_results.extend(rows)

                print(
                    f"{rule:10s} | "
                    f"AUROC {summary['macro_AUROC']:.5f} | "
                    f"AP {summary['macro_AP']:.5f} | "
                    f"F1 {summary['macro_F1']:.5f} | "
                    f"Recall {summary['macro_recall']:.5f}",
                    flush=True,
                )

                for j, seed in enumerate(SEEDS):
                    individual, _ = evaluate(
                        targets[validation],
                        eligible[validation],
                        validation_scores[j],
                        cutoff,
                        view,
                        strategy,
                        rule,
                        seed,
                    )

                    individual_results.append(individual)

            save_csv(
                pd.DataFrame(ensemble_results),
                run / "ensemble_results.csv",
            )

            save_csv(
                pd.DataFrame(individual_results),
                run / "individual_results.csv",
            )

            save_csv(
                pd.DataFrame(per_class_results),
                run / "per_class_results.csv",
            )

    require(
        progress["complete"] == TOTAL_FITS,
        "Incomplete experiment.",
    )

    ensemble = pd.DataFrame(ensemble_results)
    individual = pd.DataFrame(individual_results)

    require(len(ensemble) == 54, "Missing ensemble results.")
    require(len(individual) == 540, "Missing seed results.")

    require(
        len(per_class_results) == 270,
        "Missing class results.",
    )

    metrics = [
        "macro_AUROC",
        "macro_AP",
        "macro_F1",
        "micro_F1",
        "macro_recall",
        "macro_precision",
        "macro_Brier",
    ]

    seed_summary = individual.groupby(
        ["view", "strategy", "rule"]
    )[metrics].agg(["mean", "std"])

    seed_summary.to_csv(run / "seed_summary.csv")

    # Changing the decision rule leaves score rankings unchanged.
    for rule in ("fixed", "optimized"):
        selected = ensemble[ensemble.rule == rule]

        print(f"\n=== {rule.upper()} ENSEMBLES ===")

        print(
            selected.set_index(
                ["view", "strategy"]
            )[metrics].round(5).to_string()
        )

        for metric in ("macro_AUROC", "macro_AP", "macro_F1"):
            table = selected.pivot(
                index="view",
                columns="strategy",
                values=metric,
            )

            print(f"\n=== {rule.upper()} | {metric} ===")
            print(table.round(5).to_string())

            table.to_csv(
                run / f"{rule}_{metric}.csv"
            )

    elapsed = (time.monotonic() - start) / 3600

    print("\n=== COMPLETION REPORT ===")
    print(f"Completed fits: {progress['complete']}")
    print(f"New fits: {progress['trained']}")
    print(f"Resumed fits: {progress['resumed']}")
    print(f"Elapsed this session: {elapsed:.2f} hours")
    print(f"DONE | {run}", flush=True)

    (run / "DONE.txt").write_text(
        f"Completed {TOTAL_FITS} fits\\n"
        f"Fingerprint: {signature}\\n"
    )


if __name__ == "__main__":
    main()