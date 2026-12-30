"""Evaluate diagnostic information preservation under TCG reconstruction."""

from pathlib import Path
from time import perf_counter
import hashlib
import json
import fcntl
import os

import numpy as np
import pandas as pd
import sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    log_loss,
)

from experiments.commercial_benchmarks import train_multilabel_tcg as ml


CACHE = Path("paired_median_ii_v1_v5_ids_v3.npz")
ROOT = Path("results/information_preservation_v1")

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

VARIANTS = (
    "A_measured",
    "B_reconstructed",
    "C_residual",
    "D_reconstructed_residual",
    "E_measured_reconstructed",
)

C_GRID = (0.0001, 0.001, 0.01, 0.1, 1.0)

N_BOOT = 10000
BOOT_BATCH = 32

COMPARISONS = (
    ("B_reconstructed", "A_measured"),
    ("D_reconstructed_residual", "B_reconstructed"),
    ("E_measured_reconstructed", "A_measured"),
    ("D_reconstructed_residual", "A_measured"),
)

TOTAL = len(VARIANTS) * len(CLASSES) * len(C_GRID)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    # Hash input files to support reproducible experiment identities.
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def atomic_npz(path, **arrays):
    # Save prediction archives without exposing partially written files.
    temporary = path.with_suffix(".tmp")

    with temporary.open("wb") as f:
        np.savez_compressed(f, **arrays)

    os.replace(temporary, path)


def get_key(z, options):
    for key in options:
        if key in z:
            return np.asarray(z[key])

    raise KeyError(
        f"Expected one of {options}. Available fields: {z.files}"
    )


def load_data():
    # Align waveform representations with the established diagnostic targets.
    cohort, folds = ml.load_cohort()

    targets, eligible = ml.load_targets(
        cohort,
        folds,
    )

    require(tuple(ml.CLASSES) == CLASSES, "Class order mismatch.")
    require(CACHE.exists(), f"Missing cache: {CACHE}")

    with np.load(CACHE, allow_pickle=False) as z:
        print("Cache fields:", z.files)

        x = np.asarray(z["x"], dtype=np.float64)

        ids = get_key(
            z,
            ("ecg_id", "ecg_ids", "ids"),
        )

        patients = get_key(
            z,
            ("patient_id", "patient_ids", "patients"),
        )

        train = np.asarray(z["train"], dtype=bool)

        if "leads" in z:
            require(
                tuple(z["leads"].astype(str)) == ("II", "V1", "V5"),
                "Unexpected lead order.",
            )

    require(
        x.shape == (19228, 2, 3, 288),
        f"Unexpected waveform shape: {x.shape}",
    )

    require(np.isfinite(x).all(), "Nonfinite waveforms.")
    require(np.unique(ids).size == len(ids), "Duplicate ECG IDs.")

    order = np.argsort(ids)

    x = x[order]
    ids = ids[order]
    patients = patients[order]
    train = train[order]

    np.testing.assert_array_equal(
        ids,
        cohort.ecg_id.to_numpy(),
    )

    np.testing.assert_array_equal(
        patients,
        cohort.patient_id.to_numpy(),
    )

    np.testing.assert_array_equal(train, folds <= 8)

    measured = x[:, 0]
    reconstructed = x[:, 1]

    residual = measured - reconstructed

    np.testing.assert_allclose(
        reconstructed + residual,
        measured,
        atol=1e-10,
        rtol=1e-10,
    )

    require(
        np.std(residual) > 1e-10,
        "Residual is unexpectedly zero.",
    )

    print("\n=== COHORT VERIFICATION ===")
    print(f"ECGs: {len(ids):,}")
    print(f"Patients: {np.unique(patients).size:,}")
    print(f"Development: {(folds <= 7).sum():,}")
    print(f"Stopping: {(folds == 8).sum():,}")
    print(f"Validation: {(folds == 9).sum():,}")
    print("Fold 10 excluded.")

    return (
        cohort,
        folds,
        targets,
        eligible,
        measured,
        reconstructed,
        residual,
    )


def reconstruction_summary(
    cohort,
    folds,
    measured,
    residual,
    output,
):
    # Summarize reconstruction fidelity on validation recordings.
    mask = folds == 9
    rows = []

    for lead_index, lead in enumerate(("II", "V1", "V5")):
        original = measured[mask, lead_index]
        error = residual[mask, lead_index]

        rmse = np.sqrt(np.mean(error ** 2, axis=1))

        signal_energy = np.sum(
            (original - original.mean(axis=1, keepdims=True)) ** 2,
            axis=1,
        )

        residual_energy = np.sum(error ** 2, axis=1)

        energy_pct = 100 * residual_energy / np.maximum(
            signal_energy, 1e-12
        )

        frame = pd.DataFrame({
            "ecg_id": cohort.ecg_id.to_numpy()[mask],
            "patient_id": cohort.patient_id.to_numpy()[mask],
            "label": cohort.label.to_numpy()[mask],
            "lead": lead,
            "rmse_uV": 1000 * rmse,
            "residual_energy_pct": energy_pct,
        })

        rows.append(frame)

    result = pd.concat(rows, ignore_index=True)

    result.to_csv(
        output / "reconstruction_quality.csv",
        index=False,
    )

    print("\n=== RECONSTRUCTION QUALITY ===")

    print(
        result.groupby(["label", "lead"])[
            ["rmse_uV", "residual_energy_pct"]
        ].median().round(5).to_string()
    )


def feature_sets(measured, reconstructed, residual):
    # Separate retained signal information from reconstruction residual information.
    n = len(measured)

    a = measured.reshape(n, -1)
    b = reconstructed.reshape(n, -1)
    # Preserve residual waveform information for the independent control.
    c = residual.reshape(n, -1)

    yield "A_measured", a
    yield "B_reconstructed", b
    yield "C_residual", c

    yield (
        "D_reconstructed_residual",
        np.concatenate([b, c], axis=1),
    )

    yield (
        "E_measured_reconstructed",
        np.concatenate([a, b], axis=1),
    )


def standardize(x, training):
    # Learn all preprocessing statistics from development ECGs.
    mean = x[training].mean(axis=0)
    std = x[training].std(axis=0)

    # Remove constant or nearly constant development features.
    keep = std > 1e-10

    require(keep.any(), "No usable features.")

    x = (x[:, keep] - mean[keep]) / std[keep]

    require(np.isfinite(x).all(), "Invalid standardized features.")

    return x


def fit_candidate(
    x,
    target,
    training,
    stopping,
    validation,
    regularization,
):
    # Evaluate the specified regularization candidate using fixed data partitions.
    model = LogisticRegression(
        C=regularization,
        solver="lbfgs",
        max_iter=3000,
        tol=1e-6,
        fit_intercept=True,
    )

    model.fit(
        x[training],
        target[training],
    )

    require(
        model.n_iter_.max() < model.max_iter,
        "Logistic regression did not converge.",
    )

    p_stop = model.predict_proba(
        x[stopping]
    )[:, 1]

    p_validation = model.predict_proba(
        x[validation]
    )[:, 1]

    loss = log_loss(
        target[stopping],
        p_stop,
        labels=[0, 1],
    )

    return (
        p_validation,
        loss,
        int(model.n_iter_.max()),
    )


def ranking_plan(y, p, mask):
    # Group score ties before repeated weighted ranking calculations.
    idx = np.flatnonzero(mask)

    idx = idx[
        np.argsort(-p[idx], kind="stable")
    ]

    starts = np.r_[
        0,
        1 + np.flatnonzero(np.diff(p[idx])),
    ]

    return idx, starts, y[idx].astype(bool)


def weighted_metrics(weights, plan):
    # Evaluate ranking statistics using resampling weights.
    idx, starts, positive = plan

    w = weights[:, idx]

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

    tp = hits.cumsum(axis=1)
    fp = misses.cumsum(axis=1)

    n_pos = tp[:, -1]
    n_neg = fp[:, -1]

    require(
        (n_pos > 0).all() and (n_neg > 0).all(),
        "Bootstrap sample missing an outcome.",
    )

    auc = (
        (tp - 0.5 * hits) * misses
    ).sum(axis=1) / (n_pos * n_neg)

    denominator = tp + fp

    precision = np.divide(
        tp,
        denominator,
        out=np.zeros_like(tp),
        where=denominator > 0,
    )

    ap = (precision * hits).sum(axis=1) / n_pos

    return np.column_stack([auc, ap])


def bootstrap(
    patients,
    y,
    eligible,
    predictions,
    overall,
    output,
):
    # Compare representations through paired patient-level resampling.
    print("\n=== PATIENT BOOTSTRAP ===")

    group, unique = pd.factorize(patients)

    n = len(unique)

    require(n == 1917, "Unexpected validation patient count.")

    plans = {
        name: [
            ranking_plan(
                y[:, c],
                predictions[name][:, c],
                eligible[:, c],
            )
            for c in range(len(CLASSES))
        ]
        for name in VARIANTS
    }

    def calculate(weights):
        values = []

        for name in VARIANTS:
            scores = [
                weighted_metrics(weights, plan)
                for plan in plans[name]
            ]

            values.append(np.mean(scores, axis=0))

        return np.stack(values, axis=1)

    metrics = ("macro_AUROC", "macro_AP")

    base = calculate(
        np.ones((1, len(patients)), dtype=float)
    )[0]

    np.testing.assert_allclose(
        base,
        overall.loc[
            list(VARIANTS), list(metrics)
        ].to_numpy(),
        atol=1e-10,
        rtol=1e-10,
    )

    print("PASS | Optimized metrics verified against sklearn")

    draws = np.empty(
        (N_BOOT, len(VARIANTS), len(metrics))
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
        ]).astype(float)

        draws[start:stop] = calculate(counts[:, group])

        if start // 500 != stop // 500 or stop == N_BOOT:
            print(
                f"Bootstrap {stop}/{N_BOOT}",
                flush=True,
            )

    atomic_npz(
        output / "bootstrap_draws.npz",
        variants=np.asarray(VARIANTS),
        metrics=np.asarray(metrics),
        draws=draws,
    )

    rows = []

    for candidate, comparator in COMPARISONS:
        i = VARIANTS.index(candidate)
        j = VARIANTS.index(comparator)

        for k, metric in enumerate(metrics):
            paired = draws[:, i, k] - draws[:, j, k]

            lo, hi = np.quantile(
                paired, [0.025, 0.975]
            )

            tail = 0.025 / len(COMPARISONS)

            adj_lo, adj_hi = np.quantile(
                paired, [tail, 1 - tail]
            )

            rows.append({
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

    result = pd.DataFrame(rows)

    result.to_csv(
        output / "paired_comparisons.csv",
        index=False,
    )

    print("\n=== PAIRED REPRESENTATION COMPARISONS ===")
    print(result.round(6).to_string(index=False))

    residual_index = VARIANTS.index("C_residual")

    residual_auc = draws[:, residual_index, 0]

    lo, hi = np.quantile(
        residual_auc, [0.025, 0.975]
    )

    print("\n=== RESIDUAL-ONLY DISCRIMINATION ===")
    print(f"Macro AUROC: {base[residual_index, 0]:.6f}")
    print(f"95% patient-bootstrap CI: [{lo:.6f}, {hi:.6f}]")

    pd.DataFrame([{
        "macro_AUROC": base[residual_index, 0],
        "lower_95": lo,
        "upper_95": hi,
    }]).to_csv(
        output / "residual_discrimination.csv",
        index=False,
    )


def run():
    # Evaluate whether reconstruction retains discriminative diagnostic information.
    start = perf_counter()

    print("=== M2 DIAGNOSTIC INFORMATION PRESERVATION ===")
    print(f"Representations: {len(VARIANTS)}")
    print(f"Classes: {len(CLASSES)}")
    print(f"Regularization candidates: {len(C_GRID)}")
    print(f"Planned classifier fits: {TOTAL}")

    (
        cohort,
        folds,
        targets,
        eligible,
        measured,
        reconstructed,
        residual,
    ) = load_data()

    config = {
        "source_hash": digest(__file__),
        "multilabel_hash": digest(ml.__file__),
        "cache_hash": digest(CACHE),
        "target_hash": hashlib.sha256(
            np.ascontiguousarray(targets).tobytes()
        ).hexdigest(),
        "eligibility_hash": hashlib.sha256(
            np.ascontiguousarray(eligible).tobytes()
        ).hexdigest(),
        "fold_hash": hashlib.sha256(
            np.ascontiguousarray(folds).tobytes()
        ).hexdigest(),
        "variants": VARIANTS,
        "classes": CLASSES,
        "regularization": C_GRID,
        "bootstrap": N_BOOT,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }

    fingerprint = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('information_preservation', fingerprint)

    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    print(f"Fingerprint: {fingerprint}")
    print(f"Output: {output}")

    if (output / "DONE.txt").exists():
        print("Experiment already completed.")
        return

    (output / "configuration.json").write_text(
        json.dumps(config, indent=2)
    )

    reconstruction_summary(
        cohort,
        folds,
        measured,
        residual,
        output,
    )

    validation = folds == 9

    y = targets[validation]
    valid = eligible[validation]

    ids = cohort.ecg_id.to_numpy()[validation]
    patients = cohort.patient_id.to_numpy()[validation]

    predictions = {}

    overall_rows = []
    class_rows = []
    selection_rows = []
    candidate_rows = []

    completed = 0
    trained = 0

    for name, raw_features in feature_sets(
        measured,
        reconstructed,
        residual,
    ):
        print(f"\n=== {name} ===", flush=True)
        print(f"Features: {raw_features.shape}")

        p = np.empty((len(ids), len(CLASSES)))

        for c, label in enumerate(CLASSES):
            training = (folds <= 7) & eligible[:, c]
            stopping = (folds == 8) & eligible[:, c]

            target = targets[:, c]

            for mask in (training, stopping):
                require(
                    np.unique(target[mask]).size == 2,
                    f"Missing outcome: {label}",
                )

            x = standardize(raw_features, training)

            best_loss = np.inf
            best_c = None
            best_scores = None

            for index, regularization in enumerate(C_GRID):
                path = checkpoints / (
                    f"{name}_{label}_c{index}.npz"
                )

                if path.exists():
                    with np.load(path, allow_pickle=False) as z:
                        np.testing.assert_array_equal(
                            z["ecg_id"], ids
                        )

                        np.testing.assert_array_equal(
                            z["patient_id"], patients
                        )

                        require(
                            z["fingerprint"].item() == fingerprint,
                            "Checkpoint fingerprint mismatch.",
                        )

                        scores = z["probabilities"]
                        loss = float(z["stopping_loss"].item())
                        iterations = int(z["iterations"].item())

                    action = "REUSED"

                else:
                    scores, loss, iterations = fit_candidate(
                        x,
                        target,
                        training,
                        stopping,
                        validation,
                        regularization,
                    )

                    atomic_npz(
                        path,
                        fingerprint=fingerprint,
                        ecg_id=ids,
                        patient_id=patients,
                        probabilities=scores,
                        stopping_loss=loss,
                        iterations=iterations,
                        regularization=regularization,
                        variant=name,
                        label=label,
                    )

                    trained += 1
                    action = "SAVED"

                ml.check_scores(scores, len(ids))

                require(
                    np.isfinite(loss),
                    "Nonfinite stopping loss.",
                )

                if loss < best_loss:
                    best_loss = loss
                    best_scores = scores.copy()
                    best_c = regularization

                candidate_rows.append({
                    "variant": name,
                    "class": label,
                    "C": regularization,
                    "stopping_loss": loss,
                    "iterations": iterations,
                })

                completed += 1

                elapsed = perf_counter() - start

                eta = (
                    elapsed / trained * (TOTAL - completed)
                    if trained else 0.0
                )

                print(
                    f"{action} {completed}/{TOTAL} | "
                    f"{name} | {label} | C={regularization} | "
                    f"loss={loss:.6f} | "
                    f"{elapsed / 60:.2f} min | "
                    f"ETA={eta / 60:.2f} min",
                    flush=True,
                )

            require(best_scores is not None, "No selected model.")

            p[:, c] = best_scores

            selection_rows.append({
                "variant": name,
                "class": label,
                "selected_C": best_c,
                "stopping_loss": best_loss,
            })

            del x

        predictions[name] = p

        atomic_npz(
            output / f"{name}_predictions.npz",
            ecg_id=ids,
            patient_id=patients,
            actual=y,
            eligible=valid,
            classes=np.asarray(CLASSES),
            probabilities=p,
        )

        per_class, summary = ml.evaluate(
            name,
            y,
            valid,
            p,
            output,
        )

        class_rows.append(per_class)
        overall_rows.append(summary)

        print(
            f"\n{name} | "
            f"AUROC={summary['macro_AUROC']:.5f} | "
            f"AP={summary['macro_AP']:.5f} | "
            f"F1={summary['macro_F1']:.5f}",
            flush=True,
        )

        pd.DataFrame(overall_rows).to_csv(
            output / "overall_results.csv",
            index=False,
        )

        pd.DataFrame(selection_rows).to_csv(
            output / "selected_regularization.csv",
            index=False,
        )

        pd.DataFrame(candidate_rows).to_csv(
            output / "candidate_results.csv",
            index=False,
        )

    require(completed == TOTAL, "Incomplete experiment.")

    overall = pd.DataFrame(overall_rows).set_index("model")

    classes = pd.concat(class_rows, ignore_index=True)

    classes.to_csv(
        output / "per_class_results.csv",
        index=False,
    )

    print("\n=== OVERALL CLASSIFICATION RESULTS ===")
    print(overall.round(5).to_string())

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
        f"Completed fits: {completed}\n"
        f"Bootstrap samples: {N_BOOT}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")
    print(f"DONE | {output}")


def main():
    # Prevent multiple training processes from modifying the same outputs.
    ROOT.mkdir(parents=True, exist_ok=True)

    with (ROOT / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError:
            raise SystemExit("M2 is already running.")

        run()


if __name__ == "__main__":
    main()