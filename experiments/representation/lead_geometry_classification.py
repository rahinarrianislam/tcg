"""Evaluate diagnostic classification under analytical lead reconstruction."""

import hashlib
import json
import re
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from scipy.special import ndtr
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.commercial_benchmarks import train_multilabel_tcg as ml
from experiments.optimization import varpro_leads as v


SOURCE = Path("results/hyp_twelve_lead_v1/tensors")
ROOT = Path("results/lead_geometry_classification_v1")

CLASSES = tuple(ml.CLASSES)
SEEDS = (42, 43, 44)
BOOTSTRAPS = 10000
CHUNK = 128

MODELS = (
    "A_8_direct",
    "B_12_direct",
    "C_12_derived",
    "D_12_projected",
)

INDEPENDENT = np.array([0, 1, 6, 7, 8, 9, 10, 11])
T = v.T

SIGN = np.array([1, -1, -1, 1, 1, -1, -1, 1, 1, -1])
DIRECTION = np.array([1] * 8 + [-1] * 2)

# Map two independent limb leads to six physically consistent leads.
M = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [-1.0, 1.0],
    [-0.5, -0.5],
    [1.0, -0.5],
    [-0.5, 1.0],
])

M_PINV = np.linalg.pinv(M)


def reconstruct(tensor, baseline):
    """Decode every lead and beat using vectorized CDF evaluation."""
    weight = tensor[:, :, 0, :]
    midpoint = tensor[:, :, 1, :]
    spread = tensor[:, :, 2, :]

    z = (
        DIRECTION[None, :, None, None]
        * (T[None, None, :, None] - midpoint[:, :, None, :])
        / spread[:, :, None, :]
    )

    return (
        np.sum(
            SIGN[None, :, None, None]
            * weight[:, :, None, :]
            * ndtr(z),
            axis=1,
        )
        + baseline[:, None, :]
    )


def enforce_geometry(x, project):
    """Derive limb leads or project onto their consistent subspace."""
    result = x.copy()

    if project:
        independent = np.einsum("ab,bsc->asc", M_PINV, x[:6])
    else:
        independent = x[:2]

    result[:6] = np.einsum("ab,bsc->asc", M, independent)

    return result


def features(x, peaks):
    """Extract waveform-invariant morphology and beat variability."""
    sampled = x[:, ::3, :]

    fields = [
        np.median(sampled, axis=2),
        np.diff(
            np.quantile(sampled, [0.25, 0.75], axis=2),
            axis=0,
        )[0],
    ]

    # Summarize fixed P, QRS and T waveform regions.
    for low, high in (
        (-230, -70),
        (-70, 110),
        (110, 460),
    ):
        a = x[:, (T >= low) & (T < high), :]

        measurements = (
            a.max(axis=1),
            a.min(axis=1),
            np.ptp(a, axis=1),
            np.sqrt(np.mean(a ** 2, axis=1)),
            np.mean(a, axis=1),
            np.mean(np.abs(np.diff(a, axis=1)), axis=1),
        )

        for value in measurements:
            fields.append(np.median(value, axis=1)[:, None])

            fields.append(
                np.ptp(
                    np.quantile(value, [0.25, 0.75], axis=1),
                    axis=0,
                )[:, None]
            )

    rr = np.diff(peaks) * 1000 / v.model.fit.FS

    rhythm = (
        np.array([
            np.median(rr),
            np.std(rr),
            np.min(rr),
            np.max(rr),
            len(peaks),
        ])
        if len(rr)
        else np.array([np.nan, np.nan, np.nan, np.nan, len(peaks)])
    )

    return np.r_[
        np.concatenate(fields, axis=1).ravel(),
        rhythm,
    ].astype(np.float32)


def extract(path, ecg_id, verify=False):
    with np.load(path, allow_pickle=False) as z:
        assert int(z["ecg_id"]) == ecg_id
        assert tuple(z["leads"]) == v.LEADS
        assert int(z["sampling_hz"]) == v.model.fit.FS

        tensor = z["tensor"]
        baseline = z["baseline_mV"]
        peaks = z["qrs_samples"]

        assert np.isfinite(tensor).all()
        assert np.isfinite(baseline).all()
        assert z["converged"].all()

    x = reconstruct(tensor, baseline)

    if verify:
        for lead in range(12):
            expected = v.decode(
                v.unpack(tensor, baseline, lead, 0)
            )

            np.testing.assert_allclose(
                x[lead, :, 0],
                expected,
                atol=1e-10,
                rtol=1e-10,
            )

    derived = enforce_geometry(x, project=False)
    projected = enforce_geometry(x, project=True)

    for candidate in (derived, projected):
        np.testing.assert_allclose(
            candidate[2],
            candidate[1] - candidate[0],
            atol=1e-10,
            rtol=1e-10,
        )

    return (
        features(x[INDEPENDENT], peaks),
        features(x, peaks),
        features(derived, peaks),
        features(projected, peaks),
    )


def prepare_scores(y, p, eligible, inverse):
    """Prepare tied-score groups for weighted AUROC and AP."""
    ids = np.flatnonzero(eligible)
    ids = ids[np.argsort(-p[ids], kind="stable")]

    starts = np.r_[
        0,
        1 + np.flatnonzero(np.diff(p[ids]) != 0),
    ]

    return inverse[ids], y[ids], starts


def weighted_scores(prepared, weights):
    idx, y, starts = prepared

    z = weights[:, idx]

    positive = np.add.reduceat(z * y, starts, axis=1)
    negative = np.add.reduceat(z * (1 - y), starts, axis=1)

    cp = np.cumsum(positive, axis=1)
    cn = np.cumsum(negative, axis=1)

    auc = (
        positive * (cn[:, -1:] - cn + 0.5 * negative)
    ).sum(axis=1) / (cp[:, -1] * cn[:, -1])

    precision = np.divide(
        cp,
        cp + cn,
        out=np.zeros_like(cp, dtype=float),
        where=(cp + cn) > 0,
    )

    ap = (positive * precision).sum(axis=1) / cp[:, -1]

    return np.stack([auc, ap], axis=1)


def atomic_save(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def main():
    start = time.perf_counter()

    cohort, folds = ml.load_cohort()
    targets, eligible = ml.load_targets(cohort, folds)

    ids = cohort.ecg_id.to_numpy()
    patients = cohort.patient_id.to_numpy()

    assert len(ids) == 19228
    assert np.isin(folds, np.arange(1, 10)).all()

    validation = folds == 9

    fingerprint = hashlib.sha256(
        Path(__file__).read_bytes()
        + Path(v.__file__).read_bytes()
        + ids.tobytes()
        + patients.tobytes()
        + targets.tobytes()
        + eligible.tobytes()
        + folds.tobytes()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    out = output_directory('lead_geometry_classification', fingerprint)
    chunks = out / "feature_chunks"
    checkpoints = out / "checkpoints"

    chunks.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)

    archives = {}

    for path in SOURCE.glob("*.npz"):
        match = re.search(r"(\d+)$", path.stem)

        if match:
            ecg_id = int(match.group(1))

            if ecg_id in archives:
                raise RuntimeError(f"Duplicate archive {ecg_id}")

            archives[ecg_id] = path

    assert set(ids.astype(int)).issubset(archives)

    print("=== L2: LEAD GEOMETRY CLASSIFICATION ===")
    print("ECGs:", len(ids))
    print("Validation ECGs:", int(validation.sum()))
    print("Patients:", len(np.unique(patients)))
    print("Fold 10 excluded.")
    print("Output:", out)

    (out / "configuration.json").write_text(json.dumps({
        "models": MODELS,
        "classes": CLASSES,
        "seeds": SEEDS,
        "bootstraps": BOOTSTRAPS,
        "features": "decoded morphology and beat variability",
        "training_folds": list(range(1, 8)),
        "stopping_fold": 8,
        "validation_fold": 9,
    }, indent=2))

    # Checkpoint feature extraction by cohort chunk.
    for lo in range(0, len(ids), CHUNK):
        hi = min(lo + CHUNK, len(ids))
        path = chunks / f"{lo:05d}.npz"

        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["ecg_id"], ids[lo:hi])

            continue

        rows = [
            extract(
                archives[int(ids[i])],
                int(ids[i]),
                verify=(i == lo),
            )
            for i in range(lo, hi)
        ]

        arrays = {
            name: np.stack([r[j] for r in rows])
            for j, name in enumerate(MODELS)
        }

        atomic_save(path, ecg_id=ids[lo:hi], **arrays)

        if hi % 1024 == 0 or hi == len(ids):
            print(f"PREPARED {hi}/{len(ids)}", flush=True)

    # Train equivalent classifiers with identical supervision and splits.
    predictions = np.empty((
        len(MODELS),
        len(SEEDS),
        validation.sum(),
        len(CLASSES),
    ))

    for j, name in enumerate(MODELS):
        parts = []

        for lo in range(0, len(ids), CHUNK):
            with np.load(
                chunks / f"{lo:05d}.npz",
                allow_pickle=False,
            ) as z:
                parts.append(z[name])

        x = np.concatenate(parts)
        del parts

        print(f"\n=== {name} | Features: {x.shape[1]} ===")

        for s, seed in enumerate(SEEDS):
            for c, label in enumerate(CLASSES):
                path = checkpoints / f"{name}_{label}_{seed}.npz"

                if path.exists():
                    with np.load(path, allow_pickle=False) as z:
                        np.testing.assert_array_equal(
                            z["ecg_id"], ids[validation]
                        )

                        predictions[j, s, :, c] = z["probability"]

                    continue

                train = (folds <= 7) & eligible[:, c]
                stopping = (folds == 8) & eligible[:, c]

                clf = lgb.LGBMClassifier(
                    objective="binary",
                    n_estimators=2000,
                    learning_rate=0.03,
                    num_leaves=31,
                    colsample_bytree=0.8,
                    subsample=0.8,
                    subsample_freq=1,
                    min_child_samples=20,
                    random_state=seed,
                    n_jobs=2,
                    verbosity=-1,
                )

                clf.fit(
                    x[train],
                    targets[train, c],
                    eval_set=[(
                        x[stopping],
                        targets[stopping, c],
                    )],
                    eval_metric="binary_logloss",
                    callbacks=[
                        lgb.early_stopping(50, verbose=False)
                    ],
                )

                p = clf.predict_proba(x[validation])[:, 1]

                assert np.isfinite(p).all()

                predictions[j, s, :, c] = p

                atomic_save(
                    path,
                    ecg_id=ids[validation],
                    probability=p,
                )

                print(
                    f"SAVED | {name} | {label} | seed {seed} "
                    f"| iteration {clf.best_iteration_}",
                    flush=True,
                )

        del x

    p = predictions.mean(axis=1)
    y = targets[validation]
    e = eligible[validation]

    atomic_save(
        out / "predictions.npz",
        models=np.array(MODELS),
        classes=np.array(CLASSES),
        ecg_id=ids[validation],
        patient_id=patients[validation],
        actual=y,
        eligible=e,
        probabilities=p,
        seed_probabilities=predictions,
    )

    _, inverse = np.unique(
        patients[validation],
        return_inverse=True,
    )

    count = int(inverse.max()) + 1
    prepared = []
    observed = np.zeros((len(MODELS), len(CLASSES), 2))
    rows = []

    for j, name in enumerate(MODELS):
        group = []

        for c, label in enumerate(CLASSES):
            mask = e[:, c]

            auc = roc_auc_score(y[mask, c], p[j, mask, c])
            ap = average_precision_score(y[mask, c], p[j, mask, c])

            observed[j, c] = [auc, ap]

            ref = prepare_scores(
                y[:, c], p[j, :, c], mask, inverse,
            )

            np.testing.assert_allclose(
                weighted_scores(
                    ref, np.ones((1, count))
                )[0],
                [auc, ap],
                atol=1e-10,
            )

            group.append(ref)

            rows.append({
                "model": name,
                "class": label,
                "AUROC": auc,
                "AP": ap,
            })

        prepared.append(group)

    frame = pd.DataFrame(rows)
    frame.to_csv(out / "per_class.csv", index=False)

    print("\n=== PER-CLASS AUROC ===")
    print(frame.pivot(
        index="model", columns="class", values="AUROC"
    ).round(6).to_string())

    print("\n=== PER-CLASS AP ===")
    print(frame.pivot(
        index="model", columns="class", values="AP"
    ).round(6).to_string())

    print("\n=== MACRO RESULTS ===")
    print(frame.groupby("model")[["AUROC", "AP"]]
          .mean().round(6).to_string())

    print("\nPASS | Weighted metric implementation")

    # Verify nonuniform patient-cluster weights against sklearn.
    rng = np.random.default_rng(42)

    weights = rng.multinomial(
        count, np.full(count, 1 / count), size=4
    )

    for j in range(len(MODELS)):
        for c in range(len(CLASSES)):
            mask = e[:, c]
            actual = weighted_scores(prepared[j][c], weights)

            for k in range(len(weights)):
                w = weights[k, inverse[mask]]

                expected = [
                    roc_auc_score(
                        y[mask, c], p[j, mask, c],
                        sample_weight=w,
                    ),
                    average_precision_score(
                        y[mask, c], p[j, mask, c],
                        sample_weight=w,
                    ),
                ]

                np.testing.assert_allclose(
                    actual[k], expected, atol=1e-10
                )

    print("PASS | Patient-cluster weighting and tied scores")

    # Generate simultaneous paired patient-bootstrap intervals.
    hyp = CLASSES.index("HYP")
    reference = MODELS.index("B_12_direct")
    candidates = [j for j in range(len(MODELS)) if j != reference]

    endpoints = ("macro_AUROC", "macro_AP", "HYP_AUROC", "HYP_AP")

    def endpoints_of(a):
        return np.concatenate(
            [a.mean(axis=-2), a[..., hyp, :]],
            axis=-1,
        )

    point = endpoints_of(observed)
    delta = point[candidates] - point[reference]

    draws = np.empty((BOOTSTRAPS, len(candidates), 4))

    for lo in range(0, BOOTSTRAPS, 32):
        hi = min(lo + 32, BOOTSTRAPS)

        weights = rng.multinomial(
            count, np.full(count, 1 / count), size=hi - lo
        )

        scores = np.empty((
            hi - lo, len(MODELS), len(CLASSES), 2
        ))

        for j in range(len(MODELS)):
            for c in range(len(CLASSES)):
                scores[:, j, c] = weighted_scores(
                    prepared[j][c], weights,
                )

        metrics = endpoints_of(scores)

        draws[lo:hi] = (
            metrics[:, candidates]
            - metrics[:, reference, None]
        )

        if hi % 1024 == 0 or hi == BOOTSTRAPS:
            print(f"Bootstrap {hi}/{BOOTSTRAPS}", flush=True)

    assert np.isfinite(draws).all()

    se = draws.std(axis=0, ddof=1)

    standardized = np.divide(
        np.abs(draws - delta),
        se,
        out=np.zeros_like(draws),
        where=se > 0,
    )

    critical = np.quantile(
        standardized.max(axis=(1, 2)),
        0.95,
    )

    lower = delta - critical * se
    upper = delta + critical * se

    rows = []

    for i, j in enumerate(candidates):
        for k, metric in enumerate(endpoints):
            rows.append({
                "candidate": MODELS[j],
                "reference": MODELS[reference],
                "metric": metric,
                "difference": delta[i, k],
                "adjusted_lower": lower[i, k],
                "adjusted_upper": upper[i, k],
                "adjusted_excludes_zero": (
                    lower[i, k] > 0 or upper[i, k] < 0
                ),
            })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        out / "paired_bootstrap.csv", index=False
    )

    print("\n=== SIMULTANEOUS PAIRED COMPARISONS ===")
    print(comparison.round(6).to_string(index=False))

    elapsed = (time.perf_counter() - start) / 60

    (out / "DONE.txt").write_text(
        f"ECGs: {len(ids)}\n"
        f"Training runs: {len(MODELS) * len(SEEDS) * len(CLASSES)}\n"
        f"Bootstrap draws: {BOOTSTRAPS}\n"
        f"Elapsed minutes: {elapsed:.3f}\n"
    )

    print(f"\nElapsed: {elapsed:.2f} minutes")
    print("DONE |", out)


if __name__ == "__main__":
    main()
