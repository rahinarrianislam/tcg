"""Benchmark TCG against matched PTB-XL+ feature sets."""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.commercial_benchmarks.waveform_ablation import (
    train, CLASSES, SEEDS, compute_metrics
)
from experiments.commercial_benchmarks.train_commercial_lgbm import (
    FEATURES, SOURCES, MATCHED, is_target_3lead,
)


OUTPUT = Path("results/matched_comparison")
TCG = Path("results/waveform_ablation")

EXPECTED = {
    "GE_12SL": 190,
    "Glasgow": 170,
    "ECGDeli": 126,
}



def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    cohort = pd.read_csv(MATCHED)
    cohort = cohort[
        cohort.split.isin(["train", "validation"])
    ].sort_values("ecg_id").reset_index(drop=True)

    assert len(cohort) == 19228
    assert cohort.ecg_id.is_unique

    meta = pd.read_csv(
        "ptb-xl/1.0.3/ptbxl_database.csv",
        index_col="ecg_id",
    ).loc[cohort.ecg_id]

    np.testing.assert_array_equal(
        meta.patient_id, cohort.patient_id
    )

    folds = meta.strat_fold.to_numpy()

    training = (folds >= 1) & (folds <= 7)
    stopping = folds == 8
    validation = folds == 9

    assert (training | stopping | validation).all()
    assert validation.sum() == 2146
    assert meta.patient_id.notna().all()

    patients = [
        set(meta.patient_id.to_numpy()[mask])
        for mask in (training, stopping, validation)
    ]

    assert patients[0].isdisjoint(patients[1])
    assert patients[0].isdisjoint(patients[2])
    assert patients[1].isdisjoint(patients[2])

    # Use a common class order so probability columns line up across sources.
    y = np.array([CLASSES.index(c) for c in cohort.label])

    ids = cohort.ecg_id.to_numpy()[validation]
    patient_ids = cohort.patient_id.to_numpy()[validation]

    rows = []
    ensembles = []

    # reuse existing TCG predictions
    tcg_predictions = []

    for seed in SEEDS:
        with np.load(
            TCG / f"qrs_t_seed{seed}.npz",
            allow_pickle=False,
        ) as z:
            np.testing.assert_array_equal(z["ecg_id"], ids)
            np.testing.assert_array_equal(z["patient_id"], patient_ids)
            np.testing.assert_array_equal(z["actual"], y[validation])
            np.testing.assert_array_equal(z["classes"], CLASSES)

            p = z["probabilities"]

        assert p.shape == (2146, 5)
        assert np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)

        tcg_predictions.append(p)

        rows.append({
            "model": "TCG_QRS_T",
            "seed": seed,
            **compute_metrics(y[validation], p),
        })

    tcg_mean = np.mean([r["macro_auroc"] for r in rows])

    assert abs(tcg_mean - 0.91270) < 0.00001

    print(f"TCG Baseline verified: {tcg_mean:.5f}", flush=True)

    ensembles.append({
        "model": "TCG_QRS_T",
        **compute_metrics(
            y[validation], np.mean(tcg_predictions, axis=0)
        ),
    })

    # Apply the same cohort to every source before comparing lead subsets.
    for name, filename in SOURCES.items():
        print(f"\nLoading {name}", flush=True)

        df = pd.read_csv(
            FEATURES / filename,
            low_memory=False,
        ).set_index("ecg_id")

        assert df.index.is_unique

        # preserve exact TCG recording order
        df = df.loc[cohort.ecg_id]

        np.testing.assert_array_equal(df.index, cohort.ecg_id)

        for mode in ("3lead", "all"):
            label = f"{name}_{mode}"

            cols = [
                c for c in df.columns
                if mode == "all" or is_target_3lead(c)
            ]

            if mode == "3lead":
                assert len(cols) == EXPECTED[name]

            x = df[cols].to_numpy(dtype=np.float64)

            assert len(x) == len(cohort)
            assert not np.isinf(x).any()

            predictions = []

            for seed in SEEDS:
                print(
                    f"Training {label} | seed { seed}",
                    flush=True,
                )

                p, epoch, count = train(
                    x, y, training, stopping, validation, seed
                )

                predictions.append(p)
                metrics = compute_metrics(y[validation], p)

                rows.append({
                    "model": label,
                    "seed": seed,
                    "features": count,
                    "best_iteration": epoch,
                    **metrics,
                })

                print(
                    f"AUROC {metrics['macro_auroc']:.5f} | "
                    f"AP {metrics['macro_ap']:.5f} | "
                    f"F1 {metrics['macro_f1']:.5f} | "
                    f"Accuracy {metrics['accuracy']:.2%}",
                    flush=True,
                )

                np.savez_compressed(
                    OUTPUT / f"{label}_seed{seed}.npz",
                    ecg_ids=ids,
                    patient_id=patient_ids,
                    actual=y[validation],
                    probabilities=p,
                    classes=np.asarray(CLASSES),
                )

                pd.DataFrame(rows).to_csv(
                    OUTPUT / "individual_results.csv",
                    index=False,
                )

            # Ensemble predictions before scoring to retain agreement across seeds.
            ensemble = np.mean(predictions, axis=0)

            ensembles.append({
                "model": label,
                **compute_metrics(y[validation], ensemble),
            })

    metrics = [
        "macro_auroc",
        "macro_ap",
        "macro_f1",
        "balanced_acc",
        "accuracy",
        ]

    summary = pd.DataFrame(rows).groupby(
        "model"
    )[metrics].agg(["mean", "std"])

    ensemble_results = pd.DataFrame(ensembles).set_index("model")

    print("\n=== MATCHED FIVE-SEED COMPARISON ===")
    print(summary.round(5).to_string())

    print("\n=== MATCHED ENSEMBLE COMPARISON ===")
    print(
        ensemble_results.sort_values(
            "macro_auroc", ascending=False
        ).round(5).to_string()
    )

    summary.to_csv(OUTPUT / "summary.csv")
    ensemble_results.to_csv(OUTPUT / "ensemble_results.csv")

    print(f"\nDONE | {OUTPUT}")


if __name__ == "__main__":
    main()