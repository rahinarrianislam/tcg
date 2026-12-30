"""Evaluate morphological features for hypertrophy detection."""

from pathlib import Path
from time import perf_counter
import hashlib
import json
import fcntl

import numpy as np
import pandas as pd

from experiments.commercial_benchmarks import matched_multilabel as m
from experiments.representation import information_preservation as ip


ROOT = Path("results/hyp_morphology_v1")

REFERENCE = "A_hybrid"

SEEDS = (42, 43, 44, 45, 46)
N_BOOT = 10000
BATCH = 32

VARIANTS = (
    "A_hybrid",
    "B_measured",
    "C_reconstructed",
    "D_hybrid_measured",
    "E_hybrid_reconstructed",
    "F_hybrid_residual",
    "G_hybrid_crosslead",
    "H_hybrid_both",
    "I_hybrid_all",
)

METRICS = ("AUROC", "AP", "F1")


def morphology(x):
    # Time in milliseconds relative to the existing QRS marker.
    t = (np.arange(288) - 90) / 0.36

    baseline = np.median(
        x[:, :, (t >= -85) & (t < -65)],
        axis=2,
        keepdims=True,
    )

    z = x - baseline

    regions = (
        ("P_region", -220, -85),
        ("QRS_region", -60, 80),
        ("early_ST_region", 80, 130),
        ("late_region", 130, 350),
    )

    blocks = []
    names = []

    leads = ("II", "V1", "V5")

    for region, left, right in regions:
        s = z[:, :, (t >= left) & (t < right)]

        features = {
            "maximum": s.max(axis=2),
            "minimum": s.min(axis=2),
            "peak_to_peak": np.ptp(s, axis=2),
            "mean": s.mean(axis=2),
            "absolute_mean": np.abs(s).mean(axis=2),
            "std": s.std(axis=2),
            "mean_abs_difference": np.abs(
                np.diff(s, axis=2)
            ).mean(axis=2),
        }

        for feature, values in features.items():
            blocks.append(values)

            names.extend(
                f"{lead}_{region}_{feature}"
                for lead in leads
            )

    qrs = z[:, :, (t >= -60) & (t < 80)]

    hi = qrs.max(axis=2)
    lo = -qrs.min(axis=2)

    cross = np.column_stack([
        hi[:, 2] + lo[:, 1],
        hi[:, 2] - hi[:, 1],
        lo[:, 1] - lo[:, 2],
        np.linalg.norm(hi + lo, axis=1),
        (hi[:, 2] + lo[:, 2])
        / (hi[:, 1] + lo[:, 1] + 0.01),
    ])

    cross_names = [
        "V5_max_plus_V1_negative_min",
        "V5_minus_V1_max",
        "V1_minus_V5_negative_min",
        "QRS_voltage_norm",
        "V5_V1_range_ratio",
    ]

    features = np.hstack(blocks)

    assert features.shape == (len(x), 84)
    assert cross.shape == (len(x), 5)
    assert np.isfinite(features).all()
    assert np.isfinite(cross).all()

    return features, cross, names, cross_names


def feature_sets(hybrid, measured, reconstructed, residual):
    # Compare measured, reconstructed and residual morphological information.
    measured_features, mc, names, cross_names = morphology(
        measured
    )

    reconstructed_features, rc, _, _ = morphology(
        reconstructed
    )

    residual_features, _, _, _ = morphology(residual)

    cross = np.column_stack([mc, rc])

    yield "A_hybrid", hybrid
    yield "B_measured", measured_features
    yield "C_reconstructed", reconstructed_features

    yield (
        "D_hybrid_measured",
        np.column_stack([hybrid, measured_features]),
    )

    yield (
        "E_hybrid_reconstructed",
        np.column_stack([hybrid, reconstructed_features]),
    )

    yield (
        "F_hybrid_residual",
        np.column_stack([hybrid, residual_features]),
    )

    yield (
        "G_hybrid_crosslead",
        np.column_stack([hybrid, cross]),
    )

    yield (
        "H_hybrid_both",
        np.column_stack([
            hybrid,
            measured_features,
            reconstructed_features,
        ]),
    )

    yield (
        "I_hybrid_all",
        np.column_stack([
            hybrid,
            measured_features,
            reconstructed_features,
            residual_features,
            cross,
        ]),
    )


def bootstrap(patients, y, predictions, overall, output):
    # Preserve patient clusters when estimating differences between HYP classifiers.
    group, unique = pd.factorize(patients)

    n = len(unique)

    plans = [
        m.ranking_plan(
            y,
            predictions[name],
            np.ones(len(y), dtype=bool),
        )
        for name in VARIANTS
    ]

    def calculate(weights):
        return np.stack(
            [
                m.weighted_scores(weights, plan)
                for plan in plans
            ],
            axis=1,
        )

    base = calculate(np.ones((1, len(y))))[0]

    np.testing.assert_allclose(
        base,
        overall.loc[
            list(VARIANTS), list(METRICS)
        ].to_numpy(),
        atol=1e-10,
        rtol=1e-10,
    )

    print("\nPASS | Bootstrap verified against sklearn")

    rng = np.random.default_rng(42)

    draws = np.empty(
        (N_BOOT, len(VARIANTS), len(METRICS))
    )

    for start in range(0, N_BOOT, BATCH):
        stop = min(start + BATCH, N_BOOT)

        counts = np.stack([
            np.bincount(
                rng.integers(n, size=n),
                minlength=n,
            )
            for _ in range(stop - start)
        ]).astype(float)

        draws[start:stop] = calculate(counts[:, group])

        if start // 1000 != stop // 1000 or stop == N_BOOT:
            print(
                f"Bootstrap {stop}/{N_BOOT}",
                flush=True,
            )

    m.atomic_npz(
        output / "bootstrap_draws.npz",
        variants=np.asarray(VARIANTS),
        metrics=np.asarray(METRICS),
        draws=draws,
    )

    rows = []

    for i, candidate in enumerate(VARIANTS[1:], 1):
        for j, metric in enumerate(METRICS):
            differences = draws[:, i, j] - draws[:, 0, j]

            low, high = np.quantile(
                differences, [0.025, 0.975]
            )

            tail = 0.025 / (len(VARIANTS) - 1)

            adj_low, adj_high = np.quantile(
                differences, [tail, 1 - tail]
            )

            rows.append({
                "candidate": candidate,
                "reference": REFERENCE,
                "metric": metric,
                "difference": base[i, j] - base[0, j],
                "lower_95": low,
                "upper_95": high,
                "adjusted_lower": adj_low,
                "adjusted_upper": adj_high,
                "adjusted_excludes_zero": (
                    adj_low > 0 or adj_high < 0
                ),
            })

    table = pd.DataFrame(rows)

    table.to_csv(
        output / "paired_comparisons.csv",
        index=False,
    )

    print("\n=== PAIRED PATIENT BOOTSTRAP ===")
    print(table.round(6).to_string(index=False))


def run():
    # Evaluate hypertrophy-focused feature sets without using fold 10.
    start = perf_counter()

    print("=== H2 HYP MORPHOLOGY ENGINEERING ===")
    print("Planned classifiers: 45")
    print("Primary endpoint: HYP AUROC")
    print("Fold 10 excluded.")

    m.PARAMETERS["n_jobs"] = 1

    (
        cohort,
        folds,
        targets,
        eligible,
        measured,
        reconstructed,
        residual,
    ) = ip.load_data()

    c = m.CLASSES.index("HYP")

    validation = folds == 9
    mask = eligible[validation, c]

    y = targets[validation, c][mask]

    ids = cohort.ecg_id.to_numpy()[validation][mask]
    patients = cohort.patient_id.to_numpy()[validation][mask]

    assert len(y) == 2145
    assert y.sum() == 268
    assert np.unique(patients).size == 1916

    print("\nPreparing hybrid TCG features...", flush=True)

    hybrid = m.wa.prepare(cohort)["all_hybrid"]

    assert hybrid.shape == (19228, 371)

    config = {
        "source": m.digest_file(__file__),
        "m1_source": m.digest_file(m.__file__),
        "m2_source": m.digest_file(ip.__file__),
        "trainer_source": m.digest_file(m.ml.__file__),
        "cache": m.digest_file(ip.CACHE),
        "hybrid": m.digest_array(hybrid),
        "targets": m.digest_array(targets),
        "eligible": m.digest_array(eligible),
        "folds": m.digest_array(folds),
        "ecg_ids": m.digest_array(cohort.ecg_id.to_numpy()),
        "patient_ids": m.digest_array(
            cohort.patient_id.to_numpy()
        ),
        "seeds": SEEDS,
        "variants": VARIANTS,
        "parameters": m.PARAMETERS,
        "bootstrap": N_BOOT,
        "primary_metric": "AUROC",
        "lightgbm": m.lgb.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }

    fingerprint = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('hypertrophy_morphology', fingerprint)
    output.mkdir(parents=True, exist_ok=True)

    print(f"Output: {output}")

    if (output / "DONE.txt").exists():
        print("Experiment already completed.")
        return

    (output / "configuration.json").write_text(
        json.dumps(config, indent=2)
    )

    predictions = {}
    results = []
    individual = []
    completed = 0

    for name, x in feature_sets(
        hybrid, measured, reconstructed, residual
    ):
        print(f"\n=== {name} ===")
        print(f"Feature dimensions: {x.shape}")

        assert not np.isinf(x).any()

        folder = output / "checkpoints" / name
        folder.mkdir(parents=True, exist_ok=True)

        matrix_hash = m.digest_array(x)
        scores = []

        for seed in SEEDS:
            p, best, count, reused = m.checkpoint(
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

            p = p[mask]
            scores.append(p)

            metrics = m.ml.binary_metrics(y, p)

            individual.append({
                "variant": name,
                "seed": seed,
                "features": count,
                "best_iteration": best,
                **metrics,
            })

            completed += 1
            elapsed = perf_counter() - start

            action = "REUSED" if reused else "SAVED"

            print(
                f"{action} {completed}/45 | "
                f"{name} | seed {seed} | "
                f"AUROC={metrics['AUROC']:.5f} | "
                f"AP={metrics['AP']:.5f} | "
                f"{elapsed / 60:.2f} min",
                flush=True,
            )

        ensemble = np.mean(scores, axis=0)

        predictions[name] = ensemble

        results.append({
            "variant": name,
            "features": x.shape[1],
            **m.ml.binary_metrics(y, ensemble),
        })

        m.atomic_npz(
            output / f"{name}.npz",
            ecg_id=ids,
            patient_id=patients,
            actual=y,
            probabilities=ensemble,
            seed_probabilities=np.stack(scores),
        )

        pd.DataFrame(results).to_csv(
            output / "overall_results.csv",
            index=False,
        )

        pd.DataFrame(individual).to_csv(
            output / "individual_results.csv",
            index=False,
        )

    overall = pd.DataFrame(results).set_index("variant")

    print("\n=== HYP MORPHOLOGY RANKINGS ===")

    print(
        overall.sort_values(
            "AUROC", ascending=False
        ).round(6).to_string()
    )

    stability = pd.DataFrame(individual).groupby(
        "variant"
    )[["AUROC", "AP", "F1", "recall"]].agg(["mean", "std"])

    stability.to_csv(output / "seed_summary.csv")

    print("\n=== SEED STABILITY ===")
    print(stability.round(6).to_string())

    bootstrap(patients, y, predictions, overall, output)

    elapsed = perf_counter() - start

    (output / "DONE.txt").write_text(
        f"Classifiers: {completed}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")
    print(f"DONE | {output}")


def main():
    # Prevent simultaneous executions from overwriting HYP experiment outputs.
    ROOT.mkdir(parents=True, exist_ok=True)

    with (ROOT / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("H2 is already running.")

        run()


if __name__ == "__main__":
    main()