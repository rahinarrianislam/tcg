"""ZF2: Matched five-seed diagnostic filtration evaluation."""

from pathlib import Path
import sys
import time
import json
import hashlib

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    brier_score_loss,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/commercial_benchmarks"))

import matched_multilabel as mm

OUT = ROOT / "results/zscore_diagnostic_v1"
CHECKPOINTS = OUT / "checkpoints"
CHECKPOINTS.mkdir(exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]
CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]

started = time.perf_counter()

x = np.load(OUT / "features.npy", mmap_mode="r")

with np.load(OUT / "metadata.npz") as z:
    variants = z["variants"].tolist()
    ids = z["ecg_id"]
    patients = z["patient_id"]
    folds = z["folds"]
    targets = z["targets"]
    eligible = z["eligible"].astype(bool)
    fallback = z["fallback"]
    retained = z["retained_lead_beats"]
    original = z["original_beats"]
    restored = z["restored_features"]

assert x.shape == (122, 19228, 191)
assert targets.shape == eligible.shape == (19228, 5)
assert not (folds == 10).any()

development = folds <= 7
stopping = folds == 8
validation = folds == 9

assert development.sum() == 14953
assert stopping.sum() == 2129
assert validation.sum() == 2146

cohort, original_folds = mm.ml.load_cohort()
original_targets, original_eligible = mm.ml.load_targets(
    cohort, original_folds
)

mm.verify_cohort(
    cohort, original_folds,
    original_targets, original_eligible
)

np.testing.assert_array_equal(ids, cohort.ecg_id.to_numpy())
np.testing.assert_array_equal(folds, original_folds)
np.testing.assert_array_equal(targets, original_targets)
np.testing.assert_array_equal(eligible, original_eligible)

# Verify exact equivalence before reusing any classifier.
equivalence = pd.read_csv(
    OUT / "representation_equivalence.csv"
)

canonical = dict(zip(
    equivalence.variant,
    equivalence.canonical,
))

assert set(canonical) == set(variants)

indices = {name: i for i, name in enumerate(variants)}

unique = [
    name for name in variants
    if canonical[name] == name
]

assert len(unique) == 61

for name in variants:
    reference = canonical[name]

    assert canonical[reference] == reference

    if name != reference:
        np.testing.assert_array_equal(
            x[indices[name]],
            x[indices[reference]],
        )

print("PASS: exact representation equivalence")

def digest(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(8 * 1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


# Prevent incompatible checkpoint reuse.
config = {
    "variants": variants,
    "canonical": canonical,
    "seeds": SEEDS,
    "classes": CLASSES,
    "parameters": mm.PARAMETERS,
    "development_folds": list(range(1, 8)),
    "stopping_fold": 8,
    "validation_fold": 9,
    "features_sha256": digest(OUT / "features.npy"),
    "metadata_sha256": digest(OUT / "metadata.npz"),
    "statistics_sha256": digest(
        OUT / "development_statistics.npz"
    ),
    "training_source_sha256": digest(
        ROOT / "experiments/commercial_benchmarks/matched_multilabel.py"
    ),
    "script_sha256": digest(Path(__file__)),
}

config = json.loads(json.dumps(config, default=str))
config_path = OUT / "training_config.json"

if config_path.exists():
    assert json.loads(config_path.read_text()) == config, (
        "Incompatible existing training configuration."
    )
else:
    config_path.write_text(json.dumps(config, indent=2))


def save_npz(path, **arrays):
    tmp = path.with_suffix(".tmp")

    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)

    tmp.replace(path)


def metrics(y, p):
    decision = p >= 0.5

    return {
        "AUROC": roc_auc_score(y, p),
        "AP": average_precision_score(y, p),
        "F1": f1_score(y, decision, zero_division=0),
        "Brier": brier_score_loss(y, p),
        "sensitivity": recall_score(
            y, decision, zero_division=0
        ),
        "specificity": recall_score(
            1 - y, ~decision, zero_division=0
        ),
    }


predictions = {}
iterations = {}

completed = 0
trained = 0
reused = 0

total = len(unique) * len(SEEDS) * len(CLASSES)

print("\n=== ZF2 DIAGNOSTIC TRAINING ===")
print("Unique representations:", len(unique))
print("Classifier fits:", total)
print("Parameters:", mm.PARAMETERS)

for v, name in enumerate(unique):

    folder = CHECKPOINTS / name
    folder.mkdir(exist_ok=True)

    features = np.asarray(x[indices[name]])

    assert not np.isinf(features).any()

    p_all = np.full((5, 2146, 5), np.nan)
    iteration_all = np.zeros((5, 5), dtype=int)

    print(
        f"\n=== {name} ({v+1}/{len(unique)}) ===",
        flush=True,
    )

    for s, seed in enumerate(SEEDS):
        for c, label in enumerate(CLASSES):

            path = folder / f"{label}_seed{seed}.npz"
            model_path = folder / f"{label}_seed{seed}.txt"

            y = targets[:, c]

            train_mask = development & eligible[:, c]
            stop_mask = stopping & eligible[:, c]

            if path.exists() and model_path.exists():

                with np.load(path) as saved:

                    np.testing.assert_array_equal(
                        saved["ecg_id"], ids[validation]
                    )

                    np.testing.assert_array_equal(
                        saved["actual"], y[validation]
                    )

                    np.testing.assert_array_equal(
                        saved["eligible"],
                        eligible[validation, c],
                    )

                    assert saved["variant"].item() == name
                    assert saved["label"].item() == label
                    assert saved["seed"].item() == seed

                    p = saved["probabilities"]
                    iteration = int(saved["best_iteration"])

                reused += 1

            else:

                p, model, keep = mm.train_one(
                    features,
                    y,
                    train_mask,
                    stop_mask,
                    validation,
                    seed,
                )

                iteration = model.best_iteration_

                tmp = model_path.with_suffix(".tmp")

                model.booster_.save_model(
                    str(tmp),
                    num_iteration=iteration,
                )

                tmp.replace(model_path)

                save_npz(
                    path,
                    ecg_id=ids[validation],
                    patient_id=patients[validation],
                    actual=y[validation],
                    eligible=eligible[validation, c],
                    probabilities=p,
                    best_iteration=iteration,
                    keep=keep,
                    variant=name,
                    label=label,
                    seed=seed,
                )

                trained += 1

            assert p.shape == (2146,)
            assert np.isfinite(p).all()
            assert ((p >= 0) & (p <= 1)).all()

            p_all[s, :, c] = p
            iteration_all[s, c] = iteration

            mask = eligible[validation, c]

            result = metrics(
                y[validation][mask], p[mask]
            )

            completed += 1

            print(
                f"[{completed}/{total}] "
                f"{name} | {label} | seed {seed} | "
                f"AUROC {result['AUROC']:.5f} | "
                f"AP {result['AP']:.5f}",
                flush=True,
            )

    predictions[name] = p_all
    iterations[name] = iteration_all

    # Save complete results for every available representation,
    # including verified identical convergence counterparts.
    available = [
        name for name in variants
        if canonical[name] in predictions
    ]

    individual_rows = []
    class_rows = []

    for variant in available:

        reference = canonical[variant]
        p = predictions[reference]
        ensemble = p.mean(axis=0)

        for c, label in enumerate(CLASSES):

            mask = eligible[validation, c]
            y = targets[validation, c][mask]

            for s, seed in enumerate(SEEDS):

                individual_rows.append({
                    "variant": variant,
                    "canonical": reference,
                    "seed": seed,
                    "class": label,
                    "best_iteration": iterations[reference][s, c],
                    **metrics(y, p[s, mask, c]),
                })

            class_rows.append({
                "variant": variant,
                "canonical": reference,
                "class": label,
                **metrics(y, ensemble[mask, c]),
            })

    individual = pd.DataFrame(individual_rows)
    per_class = pd.DataFrame(class_rows)

    individual.to_csv(
        OUT / "individual_seed_results.csv",
        index=False,
    )

    per_class.to_csv(
        OUT / "per_class_results.csv",
        index=False,
    )

    summary = per_class.groupby(
        ["variant", "canonical"]
    )[
        [
            "AUROC", "AP", "F1", "Brier",
            "sensitivity", "specificity",
        ]
    ].mean().add_prefix("macro_").reset_index()

    hyp = per_class.loc[
        per_class["class"] == "HYP",
        ["variant", "AUROC", "AP", "F1", "sensitivity"],
    ].rename(columns={
        "AUROC": "HYP_AUROC",
        "AP": "HYP_AP",
        "F1": "HYP_F1",
        "sensitivity": "HYP_sensitivity",
    })

    summary = summary.merge(hyp, on="variant")

    baseline = summary.loc[
        summary.variant == "A"
    ].iloc[0]

    for metric in [
        "macro_AUROC", "macro_AP",
        "HYP_AUROC", "HYP_AP",
    ]:
        summary[f"delta_{metric}"] = (
            summary[metric] - baseline[metric]
        )

    coverage = pd.DataFrame({
        "variant": variants,
        "fallback_ecgs": (
            fallback[:, validation] > 0
        ).sum(axis=1),
        "retention_pct": (
            100 * retained[:, validation].sum(axis=1)
            / (3 * original[validation].sum())
        ),
        "restored_features": restored[:, validation].sum(axis=1),
    })

    summary = summary.merge(coverage, on="variant")

    summary = summary.sort_values(
        ["macro_AUROC", "macro_AP"],
        ascending=False,
    )

    summary.to_csv(
        OUT / "ensemble_results.csv",
        index=False,
    )

    distinct = summary[
        summary.variant == summary.canonical
    ]

    distinct.to_csv(
        OUT / "unique_ensemble_results.csv",
        index=False,
    )

    seed_probabilities = np.stack([
        predictions[canonical[name]]
        for name in available
    ])

    save_npz(
        OUT / "predictions.npz",
        variants=np.array(available),
        canonical=np.array([
            canonical[name] for name in available
        ]),
        seeds=np.array(SEEDS),
        classes=np.array(CLASSES),
        ecg_id=ids[validation],
        patient_id=patients[validation],
        actual=targets[validation],
        eligible=eligible[validation],
        seed_probabilities=seed_probabilities,
        probabilities=seed_probabilities.mean(axis=1),
    )

    print("\nCurrent top five distinct representations:")

    print(distinct[[
        "variant", "macro_AUROC", "macro_AP",
        "HYP_AUROC", "HYP_AP",
    ]].head(5).round(6).to_string(index=False))

assert completed == 1525
assert len(predictions) == 61
assert len(summary) == 122

columns = [
    "variant",
    "macro_AUROC",
    "macro_AP",
    "HYP_AUROC",
    "HYP_AP",
    "delta_macro_AUROC",
    "delta_macro_AP",
    "retention_pct",
    "fallback_ecgs",
]

for metric in [
    "macro_AUROC", "macro_AP",
    "HYP_AUROC", "HYP_AP",
]:

    print(f"\n=== RANKING: {metric} ===")

    print(
        distinct.sort_values(metric, ascending=False)
        [columns].round(6).to_string(index=False)
    )

print("\n=== ZF2 COMPLETE ===")
print("Unique representations:", len(predictions))
print("Total configurations:", len(summary))
print("Completed classifier fits:", completed)
print("Newly trained:", trained)
print("Recovered checkpoints:", reused)
print("Elapsed hours:", (time.perf_counter() - started) / 3600)
print("Fold 10 excluded.")

(OUT / "TRAINING_DONE").write_text(
    "1525 classifier fits; 122 configurations evaluated\n"
)
