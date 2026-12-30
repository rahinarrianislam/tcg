"""Evaluate classification thresholds across matched ECG models."""

from pathlib import Path
from time import monotonic
from hashlib import sha256

import fcntl
import json
import os

import numpy as np
import pandas as pd

from experiments.commercial_benchmarks import matched_multilabel as m
from experiments.commercial_benchmarks import representation_multilabel as r


ROOT = Path("results/matched_thresholds_v1")

M1 = Path(
    'results/matched_diagnostic_benchmark'
)

REP = Path(
    'results/representation_multilabel'
)

CLASSES = tuple(m.CLASSES)
MODELS = tuple(m.MODELS)
SEEDS = tuple(m.SEEDS)

STRATEGY = "binary_multilabel"
FOLDS = tuple(range(1, 8))

BOOTSTRAPS = 10000
BATCH = 64

r.PARAMETERS["n_jobs"] = 1

r.TOTAL_FITS = (
    len(m.COMMERCIAL)
    * len(CLASSES)
    * len(SEEDS)
    * len(FOLDS)
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save_csv(frame, path):
    # Prevent incomplete result tables through atomic replacement.
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def configuration(cohort, folds, targets, eligible):
    # Record the threshold-selection protocol and experiment settings.
    return {
        "models": MODELS,
        "classes": CLASSES,
        "seeds": SEEDS,
        "folds": FOLDS,
        "bootstrap": BOOTSTRAPS,
        "threshold_rule": "maximum OOF F1",
        "parameters": r.PARAMETERS,
        "cohort": m.digest_array(
            cohort[["ecg_id", "patient_id"]].to_numpy()
        ),
        "targets": m.digest_array(targets),
        "eligible": m.digest_array(eligible),
        "fold_hash": m.digest_array(folds),
        "sources": {
            str(path): m.digest_file(path)
            for path in (
                Path(__file__),
                Path(m.__file__),
                Path(r.__file__),
                Path(m.ml.__file__),
                M1 / "configuration.json",
                REP / "configuration.json",
                M1 / "feature_details.csv",
            )
        },
        "validation_files": {
            name: m.digest_file(
                M1 / f"{name}_ensemble.npz"
            )
            for name in MODELS
        },
        "lightgbm": m.lgb.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def load_validation(cohort, folds, targets, eligible):
    # Keep final validation predictions separate from threshold optimization.
    validation = folds == 9

    ids = cohort.ecg_id.to_numpy()[validation]
    patients = cohort.patient_id.to_numpy()[validation]

    predictions = {}
    seed_predictions = {}

    for name in MODELS:
        path = M1 / f"{name}_ensemble.npz"

        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(
                z["ecg_id"], ids
            )

            np.testing.assert_array_equal(
                z["patient_id"], patients
            )

            np.testing.assert_array_equal(
                z["actual"], targets[validation]
            )

            np.testing.assert_array_equal(
                z["eligible"], eligible[validation]
            )

            np.testing.assert_array_equal(
                z["classes"], CLASSES
            )

            np.testing.assert_array_equal(
                z["seeds"], SEEDS
            )

            p = z["probabilities"].copy()
            seeds = z["seed_probabilities"].copy()

        require(
            p.shape == (2146, 5),
            f"Invalid ensemble shape: {name}",
        )

        require(
            seeds.shape == (5, 2146, 5),
            f"Invalid seed shape: {name}",
        )

        require(
            np.isfinite(seeds).all()
            and ((seeds >= 0) & (seeds <= 1)).all(),
            f"Invalid probabilities: {name}",
        )

        np.testing.assert_allclose(
            p,
            seeds.mean(axis=0),
            atol=1e-12,
            rtol=1e-12,
        )

        predictions[name] = p
        seed_predictions[name] = seeds

        print(f"VERIFIED | M1 | {name}")

    return predictions, seed_predictions


def load_tcg_oof(
    name,
    view,
    cohort,
    folds,
    targets,
    eligible,
    reference,
):
    # Recover development predictions produced outside their training folds.
    ids = cohort.ecg_id.to_numpy()
    patients = cohort.patient_id.to_numpy()

    scores = np.full(
        (len(SEEDS), len(folds), len(CLASSES)),
        np.nan,
    )

    folder = REP / "checkpoints" / view / STRATEGY

    for held in (*FOLDS, 9):
        mask = folds == held

        for j, seed in enumerate(SEEDS):
            for c, label in enumerate(CLASSES):
                path = (
                    folder
                    / f"{label}_fold{held}_seed{seed}.npz"
                )

                require(
                    path.exists(),
                    f"Missing checkpoint: {path}",
                )

                with np.load(
                    path, allow_pickle=False
                ) as z:
                    np.testing.assert_array_equal(
                        z["ecg_id"], ids[mask]
                    )

                    np.testing.assert_array_equal(
                        z["patient_id"], patients[mask]
                    )

                    np.testing.assert_array_equal(
                        z["actual"], targets[mask, c]
                    )

                    np.testing.assert_array_equal(
                        z["usable"], eligible[mask, c]
                    )

                    np.testing.assert_array_equal(
                        z["classes"], CLASSES
                    )

                    for key, expected in (
                        ("view", view),
                        ("strategy", STRATEGY),
                        ("label", label),
                        ("seed", seed),
                        ("held", held),
                    ):
                        require(
                            z[key].item() == expected,
                            f"Metadata mismatch: {path}",
                        )

                    training = (
                        (folds <= 7)
                        & (folds != held)
                        & eligible[:, c]
                    )

                    stopping = (
                        (folds == 8)
                        & eligible[:, c]
                    )

                    require(
                        z["training_count"].item()
                        == training.sum(),
                        f"Training count mismatch: {path}",
                    )

                    require(
                        z["stopping_count"].item()
                        == stopping.sum(),
                        f"Stopping count mismatch: {path}",
                    )

                    p = z["probabilities"].copy()

                m.ml.check_scores(p, int(mask.sum()))

                scores[j, mask, c] = p

    # Verify historical Fold 9 predictions against M1.
    observed = scores[:, folds == 9, :]

    maximum = np.max(np.abs(observed - reference))

    print(
        f"{name} | Maximum validation discrepancy: "
        f"{maximum:.12g}"
    )

    np.testing.assert_allclose(
        observed,
        reference,
        atol=1e-8,
        rtol=1e-8,
        err_msg=(
            f"{name}: historical and M1 predictions differ. "
            "Checkpoint reuse rejected."
        ),
    )

    oof = scores[:, folds <= 7, :].mean(axis=0)

    require(
        np.isfinite(oof).all(),
        f"Incomplete OOF predictions: {name}",
    )

    print(
        f"PASS | {name} | 175 OOF fits reused"
    )

    return oof


def commercial_features(cohort):
    # Use the feature definitions established by the matched benchmark.
    details = pd.read_csv(
        M1 / "feature_details.csv"
    ).set_index("model")

    for source, filename in m.SOURCES.items():
        df = pd.read_csv(
            m.FEATURES / filename,
            low_memory=False,
        ).set_index("ecg_id")

        require(
            df.index.is_unique,
            f"Duplicate ECG IDs: {source}",
        )

        df = df.loc[cohort.ecg_id]

        np.testing.assert_array_equal(
            df.index.to_numpy(),
            cohort.ecg_id.to_numpy(),
        )

        for mode in ("3lead", "all"):
            name = f"{source}_{mode}"

            columns = [
                column
                for column in df.columns
                if mode == "all"
                or m.is_target_3lead(column)
            ]

            forbidden = {
                "ecg_id",
                "patient_id",
                "strat_fold",
                "label",
                "split",
            }

            require(
                not forbidden.intersection(columns),
                f"Metadata leakage: {name}",
            )

            x = df[columns].to_numpy(dtype=np.float64)

            require(
                not np.isinf(x).any(),
                f"Infinite values: {name}",
            )

            require(
                x.shape[1]
                == int(details.loc[name, "features"]),
                f"Feature count mismatch: {name}",
            )

            require(
                m.digest_array(x)
                == details.loc[name, "matrix_hash"],
                f"M1 feature fingerprint mismatch: {name}",
            )

            print(
                f"PASS | {name} | "
                f"{x.shape[1]} verified features"
            )

            yield name, x


def commercial_oof(
    name,
    x,
    cohort,
    folds,
    targets,
    eligible,
    output,
    progress,
):
    # Generate commercial-feature predictions for out-of-fold threshold selection.
    ids = cohort.ecg_id.to_numpy()
    patients = cohort.patient_id.to_numpy()

    scores = np.full(
        (len(SEEDS), len(folds), len(CLASSES)),
        np.nan,
    )

    for held in FOLDS:
        evaluation = folds == held

        for j, seed in enumerate(SEEDS):
            for c, label in enumerate(CLASSES):
                scores[j, evaluation, c] = r.fit_or_load(
                    x=x,
                    target=targets[:, c],
                    usable=eligible[:, c],
                    folds=folds,
                    ids=ids,
                    patients=patients,
                    view=name,
                    strategy=STRATEGY,
                    label=label,
                    seed=seed,
                    held=held,
                    run=output,
                    progress=progress,
                )

    oof = scores[:, folds <= 7, :].mean(axis=0)

    require(
        np.isfinite(oof).all(),
        f"Incomplete predictions: {name}",
    )

    require(
        ((oof >= 0) & (oof <= 1)).all(),
        f"Invalid predictions: {name}",
    )

    return oof


def score_counts(counts):
    # Derive F1 and related measures from aggregated diagnostic counts.
    tp = counts[..., 0]
    called = counts[..., 1]
    positive = counts[..., 2]

    f1 = np.divide(
        2 * tp,
        called + positive,
        out=np.zeros_like(tp),
        where=(called + positive) > 0,
    )

    recall = np.divide(
        tp,
        positive,
        out=np.zeros_like(tp),
        where=positive > 0,
    )

    precision = np.divide(
        tp,
        called,
        out=np.zeros_like(tp),
        where=called > 0,
    )

    hyp = CLASSES.index("HYP")

    return np.stack(
        [
            f1.mean(axis=-1),
            recall.mean(axis=-1),
            precision.mean(axis=-1),
            f1[..., hyp],
            recall[..., hyp],
            precision[..., hyp],
        ],
        axis=-1,
    )


def bootstrap(
    patients,
    y,
    eligible,
    calls,
    overall,
    per_class,
):
    # Preserve patient clustering and matched predictions during inference.
    metrics = (
        "macro_F1",
        "macro_recall",
        "macro_precision",
        "HYP_F1",
        "HYP_recall",
        "HYP_precision",
    )

    keys = [
        (name, rule)
        for name in MODELS
        for rule in ("fixed", "optimized")
    ]

    predictions = np.stack(
        [calls[key] for key in keys],
        axis=1,
    )

    positive = (y == 1) & eligible

    counts = np.stack(
        [
            predictions & positive[:, None, :],
            predictions & eligible[:, None, :],
            np.broadcast_to(
                positive[:, None, :],
                predictions.shape,
            ),
        ],
        axis=-1,
    )

    group, unique = pd.factorize(patients)
    n = len(unique)

    patient_counts = np.zeros(
        (n, len(keys), len(CLASSES), 3),
        dtype=np.float64,
    )

    np.add.at(patient_counts, group, counts)

    base = score_counts(
        patient_counts.sum(axis=0)
    )

    # Independently verify every bootstrap metric.
    for i, (name, rule) in enumerate(keys):
        row = overall[
            (overall["view"] == name)
            & (overall["rule"] == rule)
        ].iloc[0]

        hyp = per_class[
            (per_class["view"] == name)
            & (per_class["rule"] == rule)
            & (per_class["class"] == "HYP")
        ].iloc[0]

        expected = np.array([
            row.macro_F1,
            row.macro_recall,
            row.macro_precision,
            hyp.F1,
            hyp.recall,
            hyp.precision,
        ])

        np.testing.assert_allclose(
            base[i],
            expected,
            atol=1e-12,
            rtol=1e-12,
        )

    print("\nPASS | Bootstrap metrics verified")
    print(f"Patients: {n:,}")

    rng = np.random.default_rng(42)

    draws = np.empty(
        (BOOTSTRAPS, len(keys), len(metrics))
    )

    flat = patient_counts.reshape(n, -1)

    for start in range(0, BOOTSTRAPS, BATCH):
        stop = min(start + BATCH, BOOTSTRAPS)

        weights = rng.multinomial(
            n,
            np.full(n, 1 / n),
            size=stop - start,
        )

        sampled = (weights @ flat).reshape(
            stop - start,
            len(keys),
            len(CLASSES),
            3,
        )

        draws[start:stop] = score_counts(sampled)

        if start // 1000 != stop // 1000:
            print(
                f"Bootstrap {stop}/{BOOTSTRAPS}",
                flush=True,
            )

    comparisons = []

    for tcg in m.TCG_VIEWS:
        for competitor in m.COMMERCIAL:
            comparisons.append((
                "commercial",
                (tcg, "optimized"),
                (competitor, "optimized"),
            ))

    for name in MODELS:
        comparisons.append((
            "threshold_gain",
            (name, "optimized"),
            (name, "fixed"),
        ))

    rows = []

    for family, first, second in comparisons:
        i = keys.index(first)
        j = keys.index(second)

        family_size = sum(
            item[0] == family
            for item in comparisons
        )

        tail = 0.025 / family_size

        for k, metric in enumerate(metrics):
            delta = base[i, k] - base[j, k]

            paired = (
                draws[:, i, k] - draws[:, j, k]
            )

            lo, hi = np.quantile(
                paired,
                [0.025, 0.975],
            )

            adj_lo, adj_hi = np.quantile(
                paired,
                [tail, 1 - tail],
            )

            rows.append({
                "family": family,
                "candidate": first[0],
                "candidate_rule": first[1],
                "comparator": second[0],
                "comparator_rule": second[1],
                "metric": metric,
                "difference": delta,
                "lower_95": lo,
                "upper_95": hi,
                "family_size": family_size,
                "adjusted_lower": adj_lo,
                "adjusted_upper": adj_hi,
                "adjusted_excludes_zero": (
                    adj_lo > 0 or adj_hi < 0
                ),
                "bootstrap_se": paired.std(ddof=1),
            })

    return pd.DataFrame(rows)


def run():
    # Compare decision rules while excluding the reserved tenth fold.
    started = monotonic()

    print("=== M3 MATCHED THRESHOLD BENCHMARK ===")
    print(f"Representations: {len(MODELS)}")
    print(f"Seeds: {SEEDS}")
    print(f"New planned fits: {r.TOTAL_FITS}")
    print("Fold 10 excluded.")

    require(
        (M1 / "DONE.txt").exists(),
        "M1 is incomplete.",
    )

    require(
        (REP / "DONE.txt").exists(),
        "Representation study is incomplete.",
    )

    require(
        CLASSES == tuple(r.CLASSES),
        "Class order mismatch.",
    )

    parameters = {
        **r.PARAMETERS,
        "objective": "binary",
    }

    for key, value in m.PARAMETERS.items():
        if key != "n_jobs":
            require(
                parameters.get(key) == value,
                f"Training parameter mismatch: {key}",
            )

    cohort, folds = m.ml.load_cohort()

    targets, eligible = m.ml.load_targets(
        cohort,
        folds,
    )

    m.verify_cohort(
        cohort,
        folds,
        targets,
        eligible,
    )

    config = configuration(
        cohort,
        folds,
        targets,
        eligible,
    )

    previous = json.loads(
        (M1 / "configuration.json").read_text()
    )

    for key in ("cohort", "targets", "eligible"):
        require(
            config[key] == previous[key],
            f"M1 mismatch: {key}",
        )

    require(
        config["fold_hash"] == previous["folds"],
        "M1 fold mismatch.",
    )

    fingerprint = sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('matched_thresholds', fingerprint)
    output.mkdir(parents=True, exist_ok=True)

    print(f"\nOutput: {output}")

    if (output / "DONE.txt").exists():
        print("Experiment already completed.")
        return

    (output / "configuration.json").write_text(
        json.dumps(config, indent=2)
    )

    validation = folds == 9
    development = folds <= 7

    y = targets[validation]
    valid = eligible[validation]
    patients = cohort.patient_id.to_numpy()[validation]

    predictions, seed_predictions = load_validation(
        cohort,
        folds,
        targets,
        eligible,
    )

    progress = {
        "start": monotonic(),
        "complete": 0,
        "trained": 0,
        "resumed": 0,
        "seconds": 0.0,
    }

    threshold_rows = []
    overall_rows = []
    class_rows = []
    calls = {}

    def evaluate_model(name, oof):
        # Select thresholds using development predictions before validation.
        thresholds, selected = r.optimize_thresholds(
            targets[development],
            eligible[development],
            oof,
        )

        for row in selected:
            threshold_rows.append({
                "model": name,
                **row,
            })

        m.atomic_npz(
            output / f"{name}_oof.npz",
            ecg_id=cohort.ecg_id.to_numpy()[development],
            patient_id=cohort.patient_id.to_numpy()[development],
            folds=folds[development],
            probabilities=oof,
            actual=targets[development],
            eligible=eligible[development],
            thresholds=thresholds,
            classes=np.asarray(CLASSES),
        )

        for rule, cutoffs in (
            ("fixed", np.full(5, 0.5)),
            ("optimized", thresholds),
        ):
            summary, rows = r.evaluate(
                y,
                valid,
                predictions[name],
                cutoffs,
                name,
                STRATEGY,
                rule,
                "ensemble",
            )

            overall_rows.append(summary)
            class_rows.extend(rows)

            calls[(name, rule)] = (
                predictions[name] >= cutoffs
            )

            print(
                f"{name} | {rule} | "
                f"F1={summary['macro_F1']:.5f} | "
                f"Recall={summary['macro_recall']:.5f} | "
                f"Precision={summary['macro_precision']:.5f}"
            )

        save_csv(
            pd.DataFrame(threshold_rows),
            output / "locked_thresholds.csv",
        )

        save_csv(
            pd.DataFrame(overall_rows),
            output / "overall_results.csv",
        )

        save_csv(
            pd.DataFrame(class_rows),
            output / "per_class_results.csv",
        )

    print("\n=== VERIFYING EXISTING TCG FITS ===")

    for name, view in m.TCG_VIEWS.items():
        oof = load_tcg_oof(
            name,
            view,
            cohort,
            folds,
            targets,
            eligible,
            seed_predictions[name],
        )

        evaluate_model(name, oof)

    print("\nPASS | 525 existing OOF fits reused")

    print("\n=== COMMERCIAL OOF TRAINING ===")

    for name, x in commercial_features(cohort):
        print(f"\n=== {name} ===")

        oof = commercial_oof(
            name,
            x,
            cohort,
            folds,
            targets,
            eligible,
            output,
            progress,
        )

        evaluate_model(name, oof)

        del x, oof

    require(
        progress["complete"] == r.TOTAL_FITS,
        "Incomplete commercial training.",
    )

    overall = pd.DataFrame(overall_rows)
    per_class = pd.DataFrame(class_rows)

    require(
        len(overall) == 18,
        "Incomplete ensemble results.",
    )

    require(
        len(per_class) == 90,
        "Incomplete per-class results.",
    )

    print("\n=== OPTIMIZED ENSEMBLE RESULTS ===")

    optimized = overall[
        overall.rule == "optimized"
    ].sort_values("macro_F1", ascending=False)

    print(
        optimized[[
            "view",
            "macro_AUROC",
            "macro_AP",
            "macro_F1",
            "micro_F1",
            "macro_recall",
            "macro_precision",
            "macro_specificity",
            "macro_Brier",
        ]].round(5).to_string(index=False)
    )

    print("\n=== OPTIMIZED HYP RESULTS ===")

    hyp = per_class[
        (per_class["class"] == "HYP")
        & (per_class.rule == "optimized")
    ].sort_values("F1", ascending=False)

    print(
        hyp[[
            "view",
            "threshold",
            "AUROC",
            "AP",
            "F1",
            "recall",
            "precision",
            "specificity",
            "TP",
            "FP",
            "FN",
        ]].round(5).to_string(index=False)
    )

    print("\n=== PAIRED PATIENT BOOTSTRAP ===")

    results = bootstrap(
        patients,
        y,
        valid,
        calls,
        overall,
        per_class,
    )

    save_csv(
        results,
        output / "paired_comparisons.csv",
    )

    print("\n=== COMMERCIAL MACRO F1 COMPARISONS ===")

    print(
        results[
            (results.family == "commercial")
            & (results.metric == "macro_F1")
        ][[
            "candidate",
            "comparator",
            "difference",
            "adjusted_lower",
            "adjusted_upper",
            "adjusted_excludes_zero",
        ]].round(6).to_string(index=False)
    )

    print("\n=== THRESHOLD OPTIMIZATION GAINS ===")

    print(
        results[
            (results.family == "threshold_gain")
            & (results.metric == "macro_F1")
        ][[
            "candidate",
            "difference",
            "adjusted_lower",
            "adjusted_upper",
            "adjusted_excludes_zero",
        ]].round(6).to_string(index=False)
    )

    elapsed = monotonic() - started

    (output / "DONE.txt").write_text(
        f"Reused TCG fits: 525\n"
        f"Commercial fits: {progress['complete']}\n"
        f"New commercial fits: {progress['trained']}\n"
        f"Resumed fits: {progress['resumed']}\n"
        f"Bootstrap samples: {BOOTSTRAPS}\n"
        f"Comparisons: {len(results)}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")
    print(f"DONE | {output}")


def main():
    # Prevent concurrent processes from writing to the same experiment.
    ROOT.mkdir(parents=True, exist_ok=True)

    with (ROOT / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(
                lock,
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError:
            raise RuntimeError(
                "M3 is already running."
            ) from None

        run()


if __name__ == "__main__":
    main()