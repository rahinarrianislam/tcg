"""Benchmark matched commercial and TCG multilabel classifiers."""

from pathlib import Path
from time import perf_counter
import fcntl
import hashlib
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from experiments.commercial_benchmarks import train_multilabel_tcg as ml
from experiments.commercial_benchmarks import waveform_ablation as wa

from experiments.commercial_benchmarks.train_commercial_lgbm import (
    FEATURES,
    SOURCES,
    is_target_3lead,
)


ROOT = Path("results/matched_multilabel_v1")

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")
SEEDS = (42, 43, 44, 45, 46)

TCG_VIEWS = {
    "TCG_QRS_T": "qrs_t",
    "TCG_ALL_GROUPED": "all_grouped",
    "TCG_ALL_HYBRID": "all_hybrid",
}

COMMERCIAL = (
    "GE_12SL_3lead",
    "Glasgow_3lead",
    "ECGDeli_3lead",
    "GE_12SL_all",
    "Glasgow_all",
    "ECGDeli_all",
)

MODELS = tuple(TCG_VIEWS) + COMMERCIAL

EXPECTED_COLUMNS = {
    "GE_12SL": 190,
    "Glasgow": 170,
    "ECGDeli": 126,
}

PRIMARY = "TCG_QRS_T"

N_BOOT = 10000
BOOT_BATCH = 32
THRESHOLD = 0.5

METRICS = ("macro_AUROC", "macro_AP", "macro_F1")

TOTAL_FITS = len(MODELS) * len(CLASSES) * len(SEEDS)

PARAMETERS = {
    "objective": "binary",
    "n_estimators": 2000,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "subsample_for_bin": 50000,
    "colsample_bytree": 0.8,
    "subsample": 0.8,
    "subsample_freq": 1,
    "min_child_samples": 20,
    "n_jobs": 2,
    "verbose": -1,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def digest_array(array):
    array = np.ascontiguousarray(array)

    h = hashlib.sha256()
    h.update(str(array.shape).encode())
    h.update(str(array.dtype).encode())
    h.update(array.tobytes())

    return h.hexdigest()


def atomic_npz(path, **arrays):
    temporary = path.with_suffix(".tmp")

    with temporary.open("wb") as file:
        np.savez_compressed(file, **arrays)

    os.replace(temporary, path)


def configuration(cohort, folds, targets, eligible):
    sources = (
        Path(__file__),
        Path(ml.__file__),
        Path(wa.__file__),
        Path("experiments/commercial_benchmarks/train_tensor_lgbm.py"),
        Path("experiments/commercial_benchmarks/train_commercial_lgbm.py"),
        Path("preprocessing/fit.py"),
    )

    return {
        "models": MODELS,
        "primary": PRIMARY,
        "classes": CLASSES,
        "seeds": SEEDS,
        "threshold": THRESHOLD,
        "parameters": PARAMETERS,
        "bootstrap": N_BOOT,
        "cohort": digest_array(
            cohort[["ecg_id", "patient_id"]].to_numpy()
        ),
        "folds": digest_array(folds),
        "targets": digest_array(targets),
        "eligible": digest_array(eligible),
        "source_hashes": {
            str(path): digest_file(path)
            for path in sources
        },
        "commercial_files": {
            name: digest_file(FEATURES / filename)
            for name, filename in SOURCES.items()
        },
        "lightgbm": lgb.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def verify_cohort(cohort, folds, targets, eligible):
    require(tuple(ml.CLASSES) == CLASSES, "Class order mismatch.")
    require(ml.THRESHOLD == THRESHOLD, "Threshold mismatch.")

    require(len(cohort) == 19228, "Unexpected cohort size.")
    require(cohort.ecg_id.is_unique, "Duplicate ECG IDs.")
    require(np.isin(folds, np.arange(1, 10)).all(), "Invalid folds.")

    require(
        targets.shape == (19228, 5),
        "Invalid target dimensions.",
    )

    require(
        eligible.shape == targets.shape,
        "Eligibility dimensions differ.",
    )

    require(
        not ((targets == 1) & ~eligible).any(),
        "Positive labels were excluded.",
    )

    validation = folds == 9

    require(validation.sum() == 2146, "Unexpected Fold 9 size.")

    require(
        cohort.loc[validation, "patient_id"].nunique() == 1917,
        "Unexpected Fold 9 patient count.",
    )

    print("\n=== COHORT VERIFICATION ===")

    for name, mask in (
        ("development", folds <= 7),
        ("stopping", folds == 8),
        ("validation", validation),
    ):
        print(
            f"{name}: {mask.sum():,} ECGs | "
            f"{cohort.loc[mask, 'patient_id'].nunique():,} patients"
        )

    print("\n=== MULTILABEL DISTRIBUTION ===")

    distribution = ml.describe_targets(
        folds,
        targets,
        eligible,
    )

    print(distribution.to_string(index=False))

    return distribution


def feature_sets(cohort):
    print("\nPreparing TCG representations...", flush=True)

    tcg = wa.prepare(cohort)

    for name, key in TCG_VIEWS.items():
        x = np.asarray(tcg[key], dtype=np.float64)

        expected = 371 if key == "all_hybrid" else 191

        require(
            x.shape == (len(cohort), expected),
            f"Invalid TCG matrix: {name}",
        )

        require(not np.isinf(x).any(), f"Infinite values: {name}")

        yield name, x

    del tcg

    for source, filename in SOURCES.items():
        print(f"\nLoading {source}...", flush=True)

        df = pd.read_csv(
            FEATURES / filename,
            low_memory=False,
        ).set_index("ecg_id")

        require(df.index.is_unique, f"Duplicate IDs: {source}")

        df = df.loc[cohort.ecg_id]

        np.testing.assert_array_equal(
            df.index.to_numpy(),
            cohort.ecg_id.to_numpy(),
        )

        for mode in ("3lead", "all"):
            name = f"{source}_{mode}"

            columns = [
                column for column in df.columns
                if mode == "all" or is_target_3lead(column)
            ]

            if mode == "3lead":
                require(
                    len(columns) == EXPECTED_COLUMNS[source],
                    f"Unexpected lead feature count: {source}",
                )

            forbidden = {
                "patient_id",
                "strat_fold",
                "label",
                "split",
                "ecg_id",
            }

            require(
                not forbidden.intersection(columns),
                f"Metadata leakage detected: {name}",
            )

            x = df[columns].to_numpy(dtype=np.float64)

            require(
                x.shape[0] == len(cohort),
                f"Invalid ECG count: {name}",
            )

            require(
                not np.isinf(x).any(),
                f"Infinite feature values: {name}",
            )

            yield name, x

        del df


def train_one(
    x,
    y,
    training,
    stopping,
    validation,
    seed,
):
    keep = (
        pd.DataFrame(x[training])
        .nunique(dropna=True)
        .to_numpy() > 1
    )

    require(keep.any(), "No usable training features.")

    features = x[:, keep]

    for mask in (training, stopping):
        require(
            np.unique(y[mask]).size == 2,
            "Missing binary outcome.",
        )

    model = lgb.LGBMClassifier(
        random_state=seed,
        **PARAMETERS,
    )

    model.fit(
        features[training],
        y[training],
        eval_set=[
            (
                features[stopping],
                y[stopping],
            )
        ],
        eval_metric="binary_logloss",
        callbacks=[
            lgb.early_stopping(50, verbose=False),
        ],
    )

    np.testing.assert_array_equal(
        model.classes_,
        [0, 1],
    )

    probabilities = model.predict_proba(
        features[validation]
    )[:, 1]

    ml.check_scores(probabilities, int(validation.sum()))

    require(
        model.best_iteration_ > 0,
        "Invalid best iteration.",
    )

    return probabilities, model, keep


def checkpoint(
    folder,
    name,
    x,
    matrix_hash,
    cohort,
    folds,
    targets,
    eligible,
    c,
    seed,
):
    label = CLASSES[c]

    training = (folds <= 7) & eligible[:, c]
    stopping = (folds == 8) & eligible[:, c]
    validation = folds == 9

    ids = cohort.ecg_id.to_numpy()[validation]
    patients = cohort.patient_id.to_numpy()[validation]

    path = folder / f"{label}_seed{seed}.npz"
    model_path = folder / f"{label}_seed{seed}.txt"

    if path.exists() and model_path.exists():
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ecg_id"], ids)

            np.testing.assert_array_equal(
                z["patient_id"], patients
            )

            np.testing.assert_array_equal(
                z["actual"], targets[validation, c]
            )

            np.testing.assert_array_equal(
                z["eligible"], eligible[validation, c]
            )

            require(
                z["matrix_hash"].item() == matrix_hash,
                f"Feature matrix changed: {name}",
            )

            require(z["model"].item() == name, "Model mismatch.")
            require(z["label"].item() == label, "Class mismatch.")
            require(int(z["seed"].item()) == seed, "Seed mismatch.")

            p = z["probabilities"]
            best = int(z["best_iteration"].item())
            count = int(z["keep"].sum())

        ml.check_scores(p, len(ids))

        return p, best, count, True

    p, model, keep = train_one(
        x,
        targets[:, c],
        training,
        stopping,
        validation,
        seed,
    )

    tmp = model_path.with_suffix(".tmp")

    model.booster_.save_model(
        str(tmp),
        num_iteration=model.best_iteration_,
    )

    os.replace(tmp, model_path)

    atomic_npz(
        path,
        model=name,
        label=label,
        seed=seed,
        ecg_id=ids,
        patient_id=patients,
        actual=targets[validation, c],
        eligible=eligible[validation, c],
        probabilities=p,
        best_iteration=model.best_iteration_,
        keep=keep,
        matrix_hash=matrix_hash,
    )

    return p, model.best_iteration_, int(keep.sum()), False


def ranking_plan(y, p, mask):
    idx = np.flatnonzero(mask)

    idx = idx[
        np.argsort(-p[idx], kind="stable")
    ]

    # Equal probabilities must receive identical ranking treatment.
    starts = np.r_[
        0,
        1 + np.flatnonzero(np.diff(p[idx])),
    ]

    return (
        idx,
        starts,
        y[idx].astype(bool),
        p[idx] >= THRESHOLD,
    )


def weighted_scores(weights, plan):
    idx, starts, positive, predicted = plan

    w = weights[:, idx]

    tp = w @ (positive & predicted).astype(float)
    calls = w @ predicted.astype(float)

    hits = np.add.reduceat(
        w * positive,
        starts,
        axis=1,
    )

    misses = np.add.reduceat(
        w * ~positive,
        starts,
        axis=1,
    )

    cumulative_tp = hits.cumsum(axis=1)
    cumulative_fp = misses.cumsum(axis=1)

    n_pos = cumulative_tp[:, -1]
    n_neg = cumulative_fp[:, -1]

    require(
        (n_pos > 0).all() and (n_neg > 0).all(),
        "Bootstrap sample missing an outcome.",
    )

    auc = (
        (cumulative_tp - 0.5 * hits) * misses
    ).sum(axis=1) / (n_pos * n_neg)

    denominator = cumulative_tp + cumulative_fp

    precision = np.divide(
        cumulative_tp,
        denominator,
        out=np.zeros_like(cumulative_tp),
        where=denominator > 0,
    )

    ap = (precision * hits).sum(axis=1) / n_pos

    f1 = 2 * tp / (n_pos + calls)

    return np.column_stack([auc, ap, f1])


def bootstrap(
    patients,
    targets,
    eligible,
    predictions,
    overall,
    output,
):
    print("\n=== PAIRED PATIENT BOOTSTRAP ===")

    groups, unique = pd.factorize(patients)
    n = len(unique)

    require(n == 1917, "Unexpected bootstrap population.")

    plans = {
        name: [
            ranking_plan(
                targets[:, c],
                predictions[name][:, c],
                eligible[:, c],
            )
            for c in range(len(CLASSES))
        ]
        for name in MODELS
    }

    def calculate(weights):
        result = []

        for name in MODELS:
            per_class = [
                weighted_scores(weights, plan)
                for plan in plans[name]
            ]

            result.append(
                np.mean(per_class, axis=0)
            )

        return np.stack(result, axis=1)

    base = calculate(
        np.ones((1, len(patients)), dtype=float)
    )[0]

    np.testing.assert_allclose(
        base,
        overall.loc[list(MODELS), list(METRICS)].to_numpy(),
        atol=1e-10,
        rtol=1e-10,
    )

    print("PASS | Bootstrap implementation verified against sklearn")

    draws = np.empty(
        (N_BOOT, len(MODELS), len(METRICS)),
        dtype=np.float64,
    )

    rng = np.random.default_rng(42)

    for start in range(0, N_BOOT, BOOT_BATCH):
        stop = min(start + BOOT_BATCH, N_BOOT)

        counts = np.stack([
            np.bincount(
                rng.integers(n, size=n),
                minlength=n,
            )
            for _ in range(stop - start)
        ]).astype(np.float64)

        draws[start:stop] = calculate(
            counts[:, groups]
        )

        if start // 500 != stop // 500 or stop == N_BOOT:
            print(
                f"Bootstrap {stop}/{N_BOOT}",
                flush=True,
            )

    atomic_npz(
        output / "bootstrap_draws.npz",
        models=np.asarray(MODELS),
        metrics=np.asarray(METRICS),
        draws=draws,
    )

    rows = []

    for candidate in TCG_VIEWS:
        i = MODELS.index(candidate)

        for competitor in COMMERCIAL:
            j = MODELS.index(competitor)

            for k, metric in enumerate(METRICS):
                difference = base[i, k] - base[j, k]

                paired = draws[:, i, k] - draws[:, j, k]

                lo, hi = np.quantile(
                    paired, [0.025, 0.975]
                )

                # Six planned comparisons for the primary representation.
                # Exploratory results span all 18 representation pairs.
                family = (
                    len(COMMERCIAL)
                    if candidate == PRIMARY
                    else len(TCG_VIEWS) * len(COMMERCIAL)
                )

                tail = 0.025 / family

                adj_lo, adj_hi = np.quantile(
                    paired, [tail, 1 - tail]
                )

                rows.append({
                    "candidate": candidate,
                    "competitor": competitor,
                    "metric": metric,
                    "difference": difference,
                    "lower_95": lo,
                    "upper_95": hi,
                    "adjusted_lower": adj_lo,
                    "adjusted_upper": adj_hi,
                    "adjusted_excludes_zero": (
                        adj_lo > 0 or adj_hi < 0
                    ),
                    "primary_endpoint": (
                        candidate == PRIMARY
                        and metric == "macro_AUROC"
                    ),
                    "comparisons_per_metric": family,
                })

    table = pd.DataFrame(rows)

    table.to_csv(
        output / "paired_comparisons.csv",
        index=False,
    )

    for metric in METRICS:
        print(f"\n=== {metric} ===")
        print("Positive differences favor TCG.")

        display = table.loc[
            table.metric.eq(metric),
            [
                "candidate",
                "competitor",
                "difference",
                "lower_95",
                "upper_95",
                "adjusted_lower",
                "adjusted_upper",
                "adjusted_excludes_zero",
            ],
        ]

        print(display.round(6).to_string(index=False))


def run():
    start = perf_counter()

    print("=== M1 MATCHED MULTILABEL BENCHMARK ===")
    print(f"Representations: {len(MODELS)}")
    print(f"Seeds: {len(SEEDS)}")
    print(f"Classes: {len(CLASSES)}")
    print(f"Planned classifiers: {TOTAL_FITS}")
    print("Fold 10 excluded.")

    cohort, folds = ml.load_cohort()

    targets, eligible = ml.load_targets(
        cohort,
        folds,
    )

    distribution = verify_cohort(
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

    fingerprint = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('matched_diagnostic_benchmark', fingerprint)

    output.mkdir(parents=True, exist_ok=True)

    print(f"\nFingerprint: {fingerprint}")
    print(f"Output: {output}")

    if (output / "DONE.txt").exists():
        print("Completed experiment already exists.")
        return

    (output / "configuration.json").write_text(
        json.dumps(config, indent=2)
    )

    distribution.to_csv(
        output / "target_distribution.csv",
        index=False,
    )

    validation = folds == 9

    y = targets[validation]
    valid = eligible[validation]

    ids = cohort.ecg_id.to_numpy()[validation]
    patients = cohort.patient_id.to_numpy()[validation]

    predictions = {}

    overall_rows = []
    class_rows = []
    individual_rows = []
    fit_rows = []
    feature_rows = []

    completed = 0
    trained = 0

    for name, x in feature_sets(cohort):
        print(f"\n=== {name} ===")
        print(f"Feature matrix: {x.shape}")

        matrix_hash = digest_array(x)

        folder = output / "checkpoints" / name
        folder.mkdir(parents=True, exist_ok=True)

        feature_rows.append({
            "model": name,
            "features": x.shape[1],
            "missing_pct": 100 * np.isnan(x).mean(),
            "matrix_hash": matrix_hash,
        })

        seed_scores = []

        for seed in SEEDS:
            p = np.empty(
                (len(ids), len(CLASSES)),
                dtype=np.float64,
            )

            for c, label in enumerate(CLASSES):
                scores, best, count, reused = checkpoint(
                    folder,
                    name,
                    x,
                    matrix_hash,
                    cohort,
                    folds,
                    targets,
                    eligible,
                    c,
                    seed,
                )

                p[:, c] = scores

                completed += 1

                if not reused:
                    trained += 1

                elapsed = perf_counter() - start

                eta = (
                    elapsed / trained * (TOTAL_FITS - completed)
                    if trained else 0.0
                )

                action = "REUSED" if reused else "SAVED"

                print(
                    f"{action} {completed}/{TOTAL_FITS} | "
                    f"{name} | {label} | seed {seed} | "
                    f"iteration {best} | "
                    f"{elapsed / 60:.2f} min | "
                    f"ETA {eta / 60:.2f} min",
                    flush=True,
                )

                fit_rows.append({
                    "model": name,
                    "class": label,
                    "seed": seed,
                    "best_iteration": best,
                    "features": count,
                    "reused": reused,
                })

            seed_scores.append(p)

            for c, label in enumerate(CLASSES):
                mask = valid[:, c]

                individual_rows.append({
                    "model": name,
                    "seed": seed,
                    "class": label,
                    **ml.binary_metrics(
                        y[mask, c],
                        p[mask, c],
                    ),
                })

        ensemble = np.mean(seed_scores, axis=0)

        require(
            np.isfinite(ensemble).all(),
            f"Nonfinite ensemble: {name}",
        )

        predictions[name] = ensemble

        atomic_npz(
            output / f"{name}_ensemble.npz",
            ecg_id=ids,
            patient_id=patients,
            actual=y,
            eligible=valid,
            classes=np.asarray(CLASSES),
            probabilities=ensemble,
            seed_probabilities=np.stack(seed_scores),
            seeds=np.asarray(SEEDS),
        )

        per_class, summary = ml.evaluate(
            name,
            y,
            valid,
            ensemble,
            output,
        )

        overall_rows.append(summary)
        class_rows.append(per_class)

        print(
            f"{name} | "
            f"AUROC={summary['macro_AUROC']:.5f} | "
            f"AP={summary['macro_AP']:.5f} | "
            f"F1={summary['macro_F1']:.5f}",
            flush=True,
        )

        pd.DataFrame(overall_rows).to_csv(
            output / "ensemble_results.csv",
            index=False,
        )

        pd.DataFrame(fit_rows).to_csv(
            output / "fit_details.csv",
            index=False,
        )

        pd.DataFrame(feature_rows).to_csv(
            output / "feature_details.csv",
            index=False,
        )

        del x

    require(completed == TOTAL_FITS, "Incomplete classifiers.")
    require(set(predictions) == set(MODELS), "Missing models.")

    overall = pd.DataFrame(overall_rows).set_index("model")

    classes = pd.concat(class_rows, ignore_index=True)

    classes.to_csv(
        output / "per_class_results.csv",
        index=False,
    )

    individual = pd.DataFrame(individual_rows)

    individual.to_csv(
        output / "individual_seed_results.csv",
        index=False,
    )

    seed_summary = (
        individual.groupby(["model", "seed"])[
            ["AUROC", "AP", "F1", "recall", "precision"]
        ]
        .mean()
        .groupby("model")
        .agg(["mean", "std"])
    )

    seed_summary.to_csv(output / "seed_summary.csv")

    print("\n=== FINAL ENSEMBLE COMPARISON ===")

    print(
        overall.sort_values(
            "macro_AUROC",
            ascending=False,
        ).round(5).to_string()
    )

    for metric in (
        "AUROC",
        "AP",
        "F1",
        "recall",
        "precision",
        "specificity",
    ):
        print(f"\n=== PER-CLASS {metric.upper()} ===")

        table = classes.pivot(
            index="model",
            columns="class",
            values=metric,
        )

        print(table.round(5).to_string())

    print("\n=== SEED STABILITY ===")
    print(seed_summary.round(5).to_string())

    bootstrap(
        patients,
        y,
        valid,
        predictions,
        overall,
        output,
    )

    elapsed = perf_counter() - start

    (output / "DONE.txt").write_text(
        f"Completed classifiers: {completed}\n"
        f"Bootstrap samples: {N_BOOT}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")
    print(f"DONE | {output}")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)

    with (ROOT / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError:
            raise SystemExit("M1 is already running.")

        run()


if __name__ == "__main__":
    main()