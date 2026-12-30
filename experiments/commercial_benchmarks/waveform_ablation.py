"""Test which waveform groups benefit from sampled encoding."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from preprocessing.fit import cdf_depol, cdf_repol
from experiments.commercial_benchmarks.train_tensor_lgbm import (
    CLASSES, MATCHED, compute_metrics, extract_one,
)


OUTPUT = Path("results/waveform_ablation")
P_GRID = np.linspace(-220, -70, 6)
QRS_GRID = np.linspace(-80, 90, 18)
T_GRID = np.arange(100, 351, 50)

SEEDS = (42, 43, 44, 45, 46)

VIEWS = (
    "original",
    "p",
    "qrs",
    "t",
    "p_qrs",
    "p_t",
    "qrs_t",
    "all_grouped",
    "all_hybrid",
)

def grouped_waves(ecg_id):
    with np.load(f"tcg_tensor_{ecg_id}.npz", allow_pickle=False) as z:
        assert z["ecg_id"].item() == ecg_id
        assert tuple(z["leads"]) == ("II", "V1", "V5")
        assert tuple(z["components"]) == (
            "P+", "P-", "Q+", "Q-", "R+",
            "R-", "S+", "S-", "T+", "T-",
        )
        assert tuple(z["fields"]) == (
            "weight_mV", "midpoint_ms", "spread_ms"
        )

        tensor = z["tensor"]

    assert tensor.shape[:3] == (3, 10, 3)
    assert tensor.shape[-1] > 0
    assert np.isfinite(tensor).all()

    def wave(i, grid):
        # recover paired CDF parameters across beats
        k, m, s = tensor[:, i:i+2].transpose(2, 0, 1, 3)[..., None]

        args = (
            k[:, 0], k[:, 1],
            m[:, 0], m[:, 1],
            s[:, 0], s[:, 1],
        )

        if i == 8:
            return cdf_repol(grid, *args, 0.0)

        return cdf_depol(grid, *args)

    p = wave(0, P_GRID)

    # preserve original Q, R, S component signs
    qrs = (
        -wave(2, QRS_GRID)
        + wave(4, QRS_GRID)
        - wave(6, QRS_GRID)
    )

    t = wave(8, T_GRID)

    # The P, QRS and T grids occupy 6, 18 and 6 slots per lead.
    curves = np.concatenate([p, qrs, t], axis=2)

    assert curves.shape == (3, tensor.shape[-1], 30)
    assert np.isfinite(curves).all()

    return np.stack([
        np.median(curves, axis=1),
        np.std(curves, axis=1),
    ])



def prepare(cohort):
    original = []
    grouped = []

    for i, ecg_id in enumerate(cohort.ecg_id, 1):
        raw = extract_one(int(ecg_id))
        waves = grouped_waves(int(ecg_id))

        assert raw.shape == (191,)
        assert waves.shape == (2, 3, 30)

        original.append(raw)
        grouped.append(waves)

        if i % 500 == 0 or i == len(cohort):
            print(f"Prepared {i}/{len(cohort)} ECGs", flush=True)

    original = np.stack(original)
    grouped = np.stack(grouped)

    # preserve baseline & RR feature across representations
    slices = {
        "p": slice(0, 6),
        "qrs": slice(6, 24),
        "t": slice(24, 30),
    }

    configurations = {
        "p": ("p",),
        "qrs": ("qrs",),
        "t": ("t",),
        "p_qrs": ("p", "qrs"),
        "p_t": ("p", "t"),
        "qrs_t": ("qrs", "t"),
        "all_grouped": ("p", "qrs", "t"),
    }

    data = {"original": original}

    # Each view starts from the original parameters to avoid cumulative replacements.
    for name, groups in configurations.items():
        features = original.copy()

        block = features[:, :180].reshape(
            len(cohort), 2, 3, 30
        )

        for group in groups:
            section = slices[group]
            block[:, :, :, section] = grouped[:, :, :, section]

        np.testing.assert_array_equal(
            features[:, 180:], original[:, 180:]
        )

        assert features.shape == (len(cohort), 191)
        data[name] = features

    # Appending every sampled curve increases the input from 191 to 371 features.
    data["all_hybrid"] = np.concatenate(
        [original, grouped.reshape(len(cohort), -1)],
        axis=1,
    )

    assert data["all_hybrid"].shape == (len(cohort), 371)
    assert set(data) == set(VIEWS)

    return data

def train(x, y, training, stopping, validation, seed):
    # remove constant features using only training records
    keep = pd.DataFrame(x[training]).nunique().to_numpy() > 1
    x = x[:, keep]

    assert not np.isinf(x).any()

    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(CLASSES),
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
        x[training],
        y[training],
        eval_set=[(x[stopping], y[stopping])],
        eval_metric="multi_logloss",
        callbacks=[
            lgb.early_stopping(50, verbose=False),
        ],
    )

    np.testing.assert_array_equal(
        model.classes_, np.arange(len(CLASSES))
    )

    p = model.predict_proba(x[validation])

    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)

    return p, model.best_iteration_, int(keep.sum())


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    cohort = pd.read_csv(MATCHED)
    cohort = cohort[cohort.split.isin(["train", "validation"])]
    cohort = cohort.sort_values("ecg_id").reset_index(drop=True)

    assert cohort.ecg_id.is_unique
    assert len(cohort) == 19228

    meta = pd.read_csv(
        "ptb-xl/1.0.3/ptbxl_database.csv",
        index_col="ecg_id",
    ).loc[cohort.ecg_id]

    np.testing.assert_array_equal(meta.patient_id, cohort.patient_id)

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

    print(f"Training: {training.sum()}")
    print(f"Early stopping: {stopping.sum()}")
    print(f"Validation: {validation.sum()}")

    y = np.array([CLASSES.index(c) for c in cohort.label])
    data = prepare(cohort)

    results = []

    for view in VIEWS:
        predictions = []

        for seed in SEEDS:
            print(f"\nTraining {view} | seed {seed}", flush=True)

            p, epoch, count = train(
                data[view], y, training, stopping, validation, seed
            )

            predictions.append(p)
            metrics = compute_metrics(y[validation], p)

            results.append({
                "view": view,
                "seed": seed,
                "features": count,
                "best_iteration": epoch,
                **metrics,
            })

            print(
                f"AUROC {metrics['macro_auroc']:.4f} | "
                f"AP {metrics['macro_ap']:.4f} | "
                f"F1 {metrics['macro_f1']:.4f} | "
                f"Accuracy {metrics['accuracy']:.2%}",
                flush=True
            )

            np.savez_compressed(
                OUTPUT / f"{view}_seed{seed}.npz",
                ecg_id=cohort.ecg_id.to_numpy()[validation],
                patient_id=cohort.patient_id.to_numpy()[validation],
                actual=y[validation],
                probabilities=p,
                classes=np.asarray(CLASSES),
            )

            pd.DataFrame(results).to_csv(
                OUTPUT / "individual_results.csv", index=False
            )

        ensemble = np.mean(predictions, axis=0)
        scores = compute_metrics(y[validation], ensemble)

        print(f"\n=== {view.upper()} ENSEMBLE ===")
        for metric, value in scores.items():
            print(f"{metric}: {value:.4f}")

    results = pd.DataFrame(results)

    metrics = [
        "macro_auroc", "macro_ap", "macro_f1",
        "balanced_acc", "accuracy",
    ]

    summary = results.groupby("view")[metrics].agg(["mean", "std"])

    print("\n=== FIVE-SEED SUMMARY ===")
    print(summary.round(5).to_string())

    summary.to_csv(OUTPUT / "summary.csv")

    print(f"\nDONE | Results saved in {OUTPUT}")



if __name__ == "__main__":
    main()