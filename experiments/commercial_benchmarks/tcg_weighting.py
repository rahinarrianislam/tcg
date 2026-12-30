"""Compare class weighting and decision rules for TCG."""

from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

from experiments.commercial_benchmarks import waveform_ablation as wa


ROOT = Path("results/tcg_weighting_v1")
BASELINE = Path("results/waveform_ablation")

CLASSES = tuple(wa.CLASSES)
SEEDS = tuple(wa.SEEDS)

ALPHAS = (0.0, 0.25, 0.50, 0.75, 1.0)
MULTIPLIERS = (0.8, 1.0, 1.25, 1.5, 2.0)

N_BOOT = 10000
N_CLASSES = len(CLASSES)
NORMAL = CLASSES.index("NORM")

MAX_ACCURACY_LOSS = 0.005
MAX_FALSE_ALARM_INCREASE = 0.01


def load_cohort():
    cohort = pd.read_csv(wa.MATCHED)

    cohort = cohort[
        cohort.split.isin(["train", "validation"])
    ].sort_values("ecg_id").reset_index(drop=True)

    if len(cohort) != 19228:
        raise ValueError("Unexpected matched cohort size.")

    if not cohort.ecg_id.is_unique:
        raise ValueError("Duplicate ECG IDs.")

    if not cohort.label.isin(CLASSES).all():
        raise ValueError("Unexpected diagnostic label.")

    meta = pd.read_csv(
        "ptb-xl/1.0.3/ptbxl_database.csv",
        index_col="ecg_id",
        usecols=["ecg_id", "patient_id", "strat_fold"],
    )

    if not meta.index.is_unique:
        raise ValueError("Duplicate metadata IDs.")

    meta = meta.loc[cohort.ecg_id]

    np.testing.assert_array_equal(
        meta.patient_id.to_numpy(),
        cohort.patient_id.to_numpy(),
    )

    if meta.patient_id.isna().any():
        raise ValueError("Missing patient IDs.")

    folds = meta.strat_fold.to_numpy()

    if not np.isin(folds, np.arange(1, 10)).all():
        raise ValueError("Unexpected fold.")

    if (folds == 9).sum() != 2146:
        raise ValueError("Unexpected validation size.")

    # prevent patient overlap between all folds
    if meta.groupby("patient_id").strat_fold.nunique().max() != 1:
        raise ValueError("Patient overlap between folds.")

    np.testing.assert_array_equal(
        cohort.split.to_numpy(),
        np.where(folds == 9, "validation", "train"),
    )

    y = np.array(
        [CLASSES.index(c) for c in cohort.label],
        dtype=np.int64,
    )

    np.testing.assert_array_equal(
        np.bincount(y[folds == 9], minlength=N_CLASSES),
        [340, 139, 401, 928, 338],
    )

    if meta.loc[folds == 9, "patient_id"].nunique() != 1917:
        raise ValueError("Unexpected validation patient count.")

    return cohort, folds, y


def fingerprint(x, cohort, folds, y):
    # prevent reuse of checkpoints from a different experiment
    digest = sha256()

    for array in (
        x,
        cohort.ecg_id.to_numpy(),
        cohort.patient_id.to_numpy(),
        folds,
        y,
    ):
        a = np.ascontiguousarray(array)

        digest.update(str(a.dtype).encode())
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())

    # Changes to the training code invalidate previously cached fits.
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


def validate_probabilities(p, n):
    if p.shape != (n, N_CLASSES):
        raise ValueError("Unexpected probability dimensions.")

    if not np.isfinite(p).all():
        raise ValueError("Nonfinite probabilities.")

    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Probabilities outside [0, 1].")

    np.testing.assert_allclose(
        p.sum(axis=1),
        1.0,
        atol=1e-6,
        rtol=0,
    )


def weighted_train(x, y, training, stopping, evaluation, seed, alpha):
    # preserve the original implementation for the control
    if alpha == 0:
        return wa.train(
            x, y, training, stopping, evaluation, seed
        )

    keep = pd.DataFrame(
        x[training]
    ).nunique().to_numpy() > 1

    features = x[:, keep]

    if np.isinf(features).any():
        raise ValueError("Infinite feature values.")

    # estimate class frequencies from training records only
    counts = np.bincount(
        y[training],
        minlength=N_CLASSES,
    )

    if (counts == 0).any():
        raise ValueError("Training partition missing a class.")

    class_weights = (
        counts.sum() / (N_CLASSES * counts)
    ) ** alpha

    weights = class_weights[y[training]]
    weights = weights / weights.mean()

    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=N_CLASSES,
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

    # retain unweighted validation loss for early stopping
    model.fit(
        features[training],
        y[training],
        sample_weight=weights,
        eval_set=[
            (features[stopping], y[stopping]),
        ],
        eval_metric="multi_logloss",
        callbacks=[
            lgb.early_stopping(50, verbose=False),
        ],
    )

    np.testing.assert_array_equal(
        model.classes_,
        np.arange(N_CLASSES),
    )

    p = model.predict_proba(features[evaluation])

    return p, model.best_iteration_, int(keep.sum())


def fit_or_load(
    x,
    y,
    cohort,
    folds,
    alpha,
    seed,
    held,
    run,
):
    folder = run / f"alpha_{alpha:.2f}"
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / f"fold{held}_seed{seed}.npz"

    training = (folds <= 7) & (folds != held)
    stopping = folds == 8
    evaluation = folds == held

    ids = cohort.ecg_id.to_numpy()[evaluation]
    patients = cohort.patient_id.to_numpy()[evaluation]

    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ecg_id"], ids)
            np.testing.assert_array_equal(z["patient_id"], patients)
            np.testing.assert_array_equal(z["actual"], y[evaluation])
            np.testing.assert_array_equal(z["classes"], CLASSES)

            np.testing.assert_equal(z["alpha"].item(), alpha)
            np.testing.assert_equal(z["seed"].item(), seed)
            np.testing.assert_equal(z["fold"].item(), held)

            p = z["probabilities"]

        validate_probabilities(p, len(ids))

        print(
            f"RESUMED | alpha {alpha:.2f} | "
            f"fold {held} | seed {seed}",
            flush=True,
        )

        return p

    start = time.monotonic()

    print(
        f"TRAINING | alpha {alpha:.2f} | "
        f"fold {held} | seed {seed}",
        flush=True,
    )

    p, iteration, features = weighted_train(
        x,
        y,
        training,
        stopping,
        evaluation,
        seed,
        alpha,
    )

    validate_probabilities(p, len(ids))

    elapsed = time.monotonic() - start

    # replace the checkpoint only after a complete write
    temporary = path.with_suffix(".tmp.npz")

    np.savez_compressed(
        temporary,
        ecg_id=ids,
        patient_id=patients,
        actual=y[evaluation],
        probabilities=p,
        classes=np.asarray(CLASSES),
        alpha=alpha,
        seed=seed,
        fold=held,
        best_iteration=iteration,
        features=features,
        elapsed_seconds=elapsed,
    )

    temporary.replace(path)

    completed = len(list(run.glob("alpha_*/fold*_seed*.npz")))

    print(
        f"SAVED {completed}/200 | "
        f"alpha {alpha:.2f} | fold {held} | seed {seed} | "
        f"iteration {iteration} | {elapsed:.1f} sec",
        flush=True,
    )

    return p


def verify_baseline(x, y, cohort, folds, run):
    validation = folds == 9
    predictions = []

    print("\n=== ORIGINAL BASELINE VERIFICATION ===")

    for seed in SEEDS:
        p = fit_or_load(
            x, y, cohort, folds, 0.0, seed, 9, run
        )

        path = BASELINE / f"qrs_t_seed{seed}.npz"

        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(
                z["ecg_id"],
                cohort.ecg_id.to_numpy()[validation],
            )

            np.testing.assert_array_equal(
                z["patient_id"],
                cohort.patient_id.to_numpy()[validation],
            )

            np.testing.assert_array_equal(
                z["actual"],
                y[validation],
            )

            np.testing.assert_array_equal(
                z["classes"],
                CLASSES,
            )

            previous = z["probabilities"]

        validate_probabilities(previous, validation.sum())

        np.testing.assert_allclose(
            p,
            previous,
            atol=1e-7,
            rtol=1e-6,
            err_msg=f"Seed {seed} baseline mismatch.",
        )

        np.testing.assert_array_equal(
            p.argmax(axis=1),
            previous.argmax(axis=1),
        )

        predictions.append(p)

    ensemble = np.mean(predictions, axis=0)

    score = roc_auc_score(
        y[validation],
        ensemble,
        multi_class="ovr",
        average="macro",
    )

    if abs(score - 0.91415) > 0.00001:
        raise ValueError("Original ensemble AUROC mismatch.")

    print(
        f"PASS | Original ensemble AUROC {score:.5f}",
        flush=True,
    )

    return ensemble


def generate_oof(x, y, cohort, folds, alpha, run):
    scores = np.full(
        (len(y), N_CLASSES),
        np.nan,
    )

    # Reserve fold 8 for stopping and fold 9 for validation.
    for held in range(1, 8):
        predictions = []

        for seed in SEEDS:
            p = fit_or_load(
                x,
                y,
                cohort,
                folds,
                alpha,
                seed,
                held,
                run,
            )

            predictions.append(p)

        scores[folds == held] = np.mean(
            predictions,
            axis=0,
        )

    scores = scores[folds <= 7]

    validate_probabilities(scores, (folds <= 7).sum())

    return scores


def classification_metrics(cm):
    tp = np.diag(cm)
    actual = cm.sum(axis=1)
    predicted = cm.sum(axis=0)

    if (actual == 0).any():
        raise ValueError("Evaluation partition missing a class.")

    recall = tp / actual

    f1 = np.divide(
        2 * tp,
        actual + predicted,
        out=np.zeros(N_CLASSES),
        where=(actual + predicted) > 0,
    )

    false_alarms = actual[NORMAL] - tp[NORMAL]
    missed = predicted[NORMAL] - tp[NORMAL]

    return {
        "macro_f1": f1.mean(),
        "balanced_acc": recall.mean(),
        "accuracy": tp.sum() / cm.sum(),
        "false_alarm_rate": false_alarms / actual[NORMAL],
        "false_alarms": int(false_alarms),
        "missed": int(missed),
        "HYP_recall": recall[CLASSES.index("HYP")],
        "STTC_recall": recall[CLASSES.index("STTC")],
    }


def matrix(y, pred):
    return np.bincount(
        N_CLASSES * y + pred,
        minlength=N_CLASSES ** 2,
    ).reshape(N_CLASSES, N_CLASSES)


def decision_search(y, p, alpha):
    rows = []

    disease = [
        i for i in range(N_CLASSES)
        if i != NORMAL
    ]

    # fix NORM at one to remove redundant global scaling
    # Multipliers shift the winning class without retraining the classifier.
    for values in product(MULTIPLIERS, repeat=len(disease)):
        m = np.ones(N_CLASSES)
        m[disease] = values

        pred = (p * m).argmax(axis=1)

        metrics = classification_metrics(matrix(y, pred))

        rows.append({
            "alpha": alpha,
            **{
                f"m_{label}": m[i]
                for i, label in enumerate(CLASSES)
            },
            "adjustment": np.square(np.log(m)).sum(),
            **metrics,
        })

    return pd.DataFrame(rows)


def select_rules(candidates):
    columns = [f"m_{label}" for label in CLASSES]

    unchanged = candidates[columns].eq(1.0).all(axis=1)

    baseline = candidates[
        unchanged & candidates.alpha.eq(0.0)
    ].iloc[0]

    def best(frame):
        return frame.sort_values(
            [
                "macro_f1",
                "balanced_acc",
                "accuracy",
                "adjustment",
                "alpha",
            ],
            ascending=[False, False, False, True, True],
            kind="stable",
        ).iloc[0]

    constrained = candidates[
        (
            candidates.accuracy
            >= baseline.accuracy - MAX_ACCURACY_LOSS
        )
        & (
            candidates.false_alarm_rate
            <= baseline.false_alarm_rate
            + MAX_FALSE_ALARM_INCREASE
        )
    ]

    selected = {
        "baseline": baseline,
        "decision_only": best(
            candidates[candidates.alpha.eq(0.0)]
        ),
        "weighting_only": best(
            candidates[unchanged]
        ),
        "joint": best(candidates),
        "joint_constrained": best(constrained),
    }

    return pd.DataFrame(selected).T


def probability_metrics(y, p):
    # Evaluate probability quality before applying any decision multipliers.
    binary = np.eye(N_CLASSES)[y]

    return {
        "macro_auroc": roc_auc_score(
            y,
            p,
            multi_class="ovr",
            average="macro",
        ),
        "macro_ap": average_precision_score(
            binary,
            p,
            average="macro",
        ),
        "log_loss": log_loss(
            y,
            p,
            labels=np.arange(N_CLASSES),
        ),
        "brier": np.mean(
            np.square(p - binary).sum(axis=1)
        ),
    }


def evaluate(name, y, p, multipliers, run):
    # decision multipliers affect class calls only
    pred = (p * multipliers).argmax(axis=1)

    cm = matrix(y, pred)

    np.testing.assert_array_equal(
        cm,
        confusion_matrix(
            y,
            pred,
            labels=np.arange(N_CLASSES),
        ),
    )

    metrics = classification_metrics(cm)

    np.testing.assert_allclose(
        metrics["macro_f1"],
        f1_score(y, pred, average="macro", zero_division=0),
    )

    np.testing.assert_allclose(
        metrics["balanced_acc"],
        balanced_accuracy_score(y, pred),
    )

    np.testing.assert_allclose(
        metrics["accuracy"],
        accuracy_score(y, pred),
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y,
            pred,
            labels=np.arange(N_CLASSES),
            zero_division=0,
        )
    )

    per_class = pd.DataFrame({
        "method": name,
        "class": CLASSES,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "predicted": cm.sum(axis=0),
    })

    pd.DataFrame(
        cm,
        index=CLASSES,
        columns=CLASSES,
    ).to_csv(
        run / f"confusion_{name}.csv",
        index_label="reference_class",
    )

    return (
        {
            "method": name,
            **probability_metrics(y, p),
            **metrics,
        },
        per_class,
        pred,
    )


def patient_bootstrap(y, patients, predictions):
    group, unique = pd.factorize(patients)

    if len(unique) != 1917 or group.min() < 0:
        raise ValueError("Unexpected patient grouping.")

    methods = list(predictions)
    n = len(unique)

    rng = np.random.default_rng(42)

    metrics = [
        "macro_f1",
        "balanced_acc",
        "accuracy",
        "HYP_recall",
        "false_alarm_rate",
    ]

    # retain all ECGs from each sampled patient
    encoded = {
        name: N_CLASSES * y + pred
        for name, pred in predictions.items()
    }

    def calculate(weights):
        values = []

        for name in methods:
            # A repeated patient adds weight to every confusion cell they contributed to.
            cm = np.bincount(
                encoded[name],
                weights=weights,
                minlength=N_CLASSES ** 2,
            ).reshape(N_CLASSES, N_CLASSES)

            result = classification_metrics(cm)

            values.append([
                result[metric] for metric in metrics
            ])

        return np.asarray(values)

    base = calculate(np.ones(len(y)))

    draws = np.empty(
        (N_BOOT, len(methods), len(metrics))
    )

    for i in range(N_BOOT):
        counts = np.bincount(
            rng.integers(n, size=n),
            minlength=n,
        )

        draws[i] = calculate(counts[group])

        if (i + 1) % 1000 == 0:
            print(
                f"Bootstrap {i + 1}/{N_BOOT}",
                flush=True,
            )

    rows = []
    reference = methods.index("baseline")

    # adjust across alternative methods within each metric
    tail = 0.025 / (len(methods) - 1)

    for j, name in enumerate(methods):
        if j == reference:
            continue

        for k, metric in enumerate(metrics):
            paired = draws[:, j, k] - draws[:, reference, k]

            lo, hi = np.quantile(
                paired, [0.025, 0.975]
            )

            adjusted_lo, adjusted_hi = np.quantile(
                paired, [tail, 1 - tail]
            )

            rows.append({
                "method": name,
                "metric": metric,
                "difference": base[j, k] - base[reference, k],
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
    start = time.monotonic()

    ROOT.mkdir(parents=True, exist_ok=True)

    if CLASSES != ("CD", "HYP", "MI", "NORM", "STTC"):
        raise ValueError("Unexpected class ordering.")

    if SEEDS != (42, 43, 44, 45, 46):
        raise ValueError("Unexpected training seeds.")

    cohort, folds, y = load_cohort()

    print("\n=== TCG WEIGHTING EXPERIMENT ===")
    print(f"Training ECGs: {(folds <= 7).sum():,}")
    print(f"Stopping ECGs: {(folds == 8).sum():,}")
    print(f"Validation ECGs: {(folds == 9).sum():,}")
    print("Planned model fits: 200")

    for seed in SEEDS:
        path = BASELINE / f"qrs_t_seed{seed}.npz"

        if not path.is_file():
            raise FileNotFoundError(path)

    print("\nPreparing original QRS + T features...", flush=True)

    # reuse the exact representation from waveform ablation
    x = wa.prepare(cohort)["qrs_t"]

    if x.shape != (len(cohort), 191):
        raise ValueError("Unexpected QRS + T dimensions.")

    if np.isinf(x).any():
        raise ValueError("Infinite feature values.")

    signature = fingerprint(x, cohort, folds, y)

    run = ROOT / signature[:20]
    run.mkdir(parents=True, exist_ok=True)

    print(f"Run directory: {run}", flush=True)

    configuration = {
        "fingerprint": signature,
        "classes": CLASSES,
        "seeds": SEEDS,
        "alphas": ALPHAS,
        "multipliers": MULTIPLIERS,
        "lightgbm": lgb.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "max_accuracy_loss": MAX_ACCURACY_LOSS,
        "max_false_alarm_increase": MAX_FALSE_ALARM_INCREASE,
    }

    (run / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    baseline = verify_baseline(
        x, y, cohort, folds, run
    )

    training = folds <= 7
    validation = folds == 9

    ids = cohort.ecg_id.to_numpy()
    patients = cohort.patient_id.to_numpy()

    candidates = []

    for alpha in ALPHAS:
        print(
            f"\n=== OUT-OF-FOLD ALPHA {alpha:.2f} ===",
            flush=True,
        )

        oof = generate_oof(
            x, y, cohort, folds, alpha, run
        )

        np.savez_compressed(
            run / f"oof_alpha_{alpha:.2f}.npz",
            ecg_id=ids[training],
            patient_id=patients[training],
            actual=y[training],
            fold=folds[training],
            probabilities=oof,
            classes=np.asarray(CLASSES),
        )

        search = decision_search(
            y[training],
            oof,
            alpha,
        )

        candidates.append(search)

        print(
            f"Best OOF macro F1: {search.macro_f1.max():.5f}",
            flush=True,
        )

    # Pool candidate rules across weighting levels before imposing constraints.
    candidates = pd.concat(
        candidates,
        ignore_index=True,
    )

    if len(candidates) != 3125:
        raise ValueError("Unexpected decision search size.")

    candidates.to_csv(
        run / "decision_candidates.csv",
        index=False,
    )

    # select rules using only out-of-fold predictions from folds 1–7
    selected = select_rules(candidates)
    selected.index.name = "method"

    selected.to_csv(run / "locked_rules.csv")

    print("\n=== LOCKED OUT-OF-FOLD RULES ===")
    print(selected.round(5).to_string())

    final = {0.0: baseline}

    for alpha in ALPHAS[1:]:
        print(
            f"\n=== FINAL TRAINING ALPHA {alpha:.2f} ===",
            flush=True,
        )

        scores = []

        for seed in SEEDS:
            p = fit_or_load(
                x,
                y,
                cohort,
                folds,
                alpha,
                seed,
                9,
                run,
            )

            scores.append(p)

        final[alpha] = np.mean(scores, axis=0)

    print("\n=== ALL WEIGHTING CONDITIONS ===")

    weighting_rows = []

    for alpha, p in final.items():
        pred = p.argmax(axis=1)

        result = {
            "alpha": alpha,
            **probability_metrics(y[validation], p),
            **classification_metrics(
                matrix(y[validation], pred)
            ),
        }

        weighting_rows.append(result)

    weighting = pd.DataFrame(weighting_rows)

    weighting.to_csv(
        run / "weighting_results.csv",
        index=False,
    )

    print(weighting.round(5).to_string(index=False))

    results = []
    per_class = []
    predictions = {}

    # Apply the locked rules to validation scores without repeating the search.
    for name, rule in selected.iterrows():
        alpha = float(rule["alpha"])

        multipliers = np.array([
            rule[f"m_{label}"]
            for label in CLASSES
        ])

        p = final[alpha]

        metrics, class_table, pred = evaluate(
            name,
            y[validation],
            p,
            multipliers,
            run,
        )

        results.append(metrics)
        per_class.append(class_table)
        predictions[name] = pred

        np.savez_compressed(
            run / f"validation_{name}.npz",
            ecg_id=ids[validation],
            patient_id=patients[validation],
            actual=y[validation],
            probabilities=p,
            predicted=pred,
            multipliers=multipliers,
            classes=np.asarray(CLASSES),
            alpha=alpha,
        )

    results = pd.DataFrame(results).set_index("method")

    results.to_csv(run / "validation_results.csv")

    per_class = pd.concat(
        per_class,
        ignore_index=True,
    )

    per_class.to_csv(
        run / "per_class_results.csv",
        index=False,
    )

    print("\n=== FOLD 9 OPTIMIZATION RESULTS ===")
    print(results.round(5).to_string())

    print("\n=== CLASS-SPECIFIC RECALL ===")

    print(
        per_class.pivot(
            index="method",
            columns="class",
            values="recall",
        ).round(4).to_string()
    )

    print("\n=== PAIRED PATIENT BOOTSTRAP ===")

    comparisons = patient_bootstrap(
        y[validation],
        patients[validation],
        predictions,
    )

    comparisons.to_csv(
        run / "paired_bootstrap.csv",
        index=False,
    )

    print(comparisons.round(6).to_string(index=False))

    elapsed = (time.monotonic() - start) / 3600

    print(f"\nElapsed this session: {elapsed:.2f} hours")
    print(f"DONE | {run}", flush=True)


if __name__ == "__main__":
    main()