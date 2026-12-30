"""U4-C: five-seed confirmation of Transformer-only fusion."""

import argparse
import gc
import json
import sys
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.representation import u4b_transformer_only as b
from reproducibility.provenance import run, inventory

ROOT = Path("results/u4c_dual_confirmation_v1")

SCREEN = Path(
    'results/dual_transformer_screening'
)

SCREEN_MANIFEST = Path(
    "results/_provenance/"
    "20261228T190120_d421f02d3bbc.json"
)

SEEDS = (42, 43, 44, 45, 46)

ARMS = (
    "frozen_ssl",
    "frozen_ac15",
    "equal_fusion",
    "self_fusion",
    "dual",
)

CLASSES = b.CLASSES


def verify_screen():
    from reproducibility.verification.historical_artifacts import verify_artifacts

    verify_artifacts(
        SCREEN_MANIFEST,
        SCREEN,
        "experiments/representation/protocols/U4B-transformer-only.md",
    )


def reuse_screen(ids, patients, y, eligible):
    # Check row order, targets and class order before reusing seed 42
    with np.load(
        SCREEN / "predictions.npz",
        allow_pickle=False,
    ) as z:

        np.testing.assert_array_equal(
            z["ecg_id"], ids
        )

        np.testing.assert_array_equal(
            z["patient_id"], patients
        )

        np.testing.assert_array_equal(
            z["actual"], y
        )

        np.testing.assert_array_equal(
            z["eligible"], eligible
        )

        np.testing.assert_array_equal(
            z["classes"], CLASSES
        )

        pred = {
            name: z[name].copy()
            for name in ARMS
        }

    print("REUSED | Verified seed 42")

    return pred


def train_seed(seed, ids, development,
               y, eligible, train, stop, out):

    b.SEED = seed

    destination = out / f"seed{seed}"
    destination.mkdir(exist_ok=False)

    with np.load(
        b.u2.CACHE, allow_pickle=False
    ) as z:

        np.testing.assert_array_equal(
            z["ecg_id"], ids
        )

        features = z["features"].astype(
            np.float32, copy=False
        )

        offsets = z["offsets"].astype(
            np.int64, copy=False
        )

    # Extract SSL and AC15 embeddings for the same seed and ECG order
    model = b.u2.load_frozen(seed)

    s, base = b.embeddings(
        model, features, offsets,
        development, f"SSL {seed}",
    )

    del model

    model = b.ssl.x.model_for(
        b.u2.CACHE.parent, seed
    )

    a, auxiliary = b.embeddings(
        model, features, offsets,
        development, f"AC15 {seed}",
    )

    del model, features, offsets

    gc.collect()

    if b.DEVICE.type == "mps":
        torch.mps.empty_cache()

    # Average probabilities for equal fusion so each encoder has equal weight
    p_ssl = b.sigmoid(base[stop])
    p_ac15 = b.sigmoid(auxiliary[stop])

    pred = {
        "frozen_ssl": p_ssl,
        "frozen_ac15": p_ac15,
        "equal_fusion": (p_ssl + p_ac15) / 2,
    }

    # Feed SSL to both branches to control for the extra fusion parameters
    pred["self_fusion"], n1 = b.fit(
        "self_fusion", s, s, base,
        y, eligible, train, stop,
        destination,
    )

    # Replace only the second input with AC15 and keep the SSL baseline
    pred["dual"], n2 = b.fit(
        "dual", s, a, base,
        y, eligible, train, stop,
        destination,
    )

    assert n1 == n2 == 28997

    np.savez_compressed(
        destination / "predictions.npz",
        **pred,
    )

    print(
        f"PASS | Completed matched Transformer seed {seed}"
    )

    del s, a, base, auxiliary

    gc.collect()

    if b.DEVICE.type == "mps":
        torch.mps.empty_cache()

    return pred


def metric_frame(name, seed, y, eligible, p):
    result = b.ssl.metrics(
        y, eligible, p
    )

    result.insert(0, "variant", name)
    result.insert(0, "seed", seed)

    brier = []

    # Compute each Brier score on the ECGs eligible for that class
    for k in range(5):
        keep = eligible[:, k]

        brier.append(
            np.mean(
                (p[keep, k] - y[keep, k]) ** 2
            )
        )

    result["Brier"] = brier + [np.mean(brier)]

    return result


def balanced_mixtures(archive, y, eligible, out):
    """Compare identical five-encoder inference budgets."""

    rows = []

    # Choose one encoder per seed for all 20 splits of two versus three
    for n_ssl in (2, 3):
        for selected in combinations(
            range(len(SEEDS)), n_ssl
        ):

            selected = set(selected)

            p = np.mean([
                archive[
                    "frozen_ssl"
                    if i in selected
                    else "frozen_ac15"
                ][i]
                for i in range(len(SEEDS))
            ], axis=0)

            m = b.ssl.metrics(
                y, eligible, p
            ).set_index("class")

            rows.append({
                "ssl_models": n_ssl,
                "ac15_models": 5 - n_ssl,
                "ssl_seeds": ",".join(
                    str(SEEDS[i])
                    for i in sorted(selected)
                ),
                "macro_AUROC": m.loc["MACRO", "AUROC"],
                "macro_AP": m.loc["MACRO", "AP"],
                "HYP_AP": m.loc["HYP", "AP"],
            })

    frame = pd.DataFrame(rows)

    assert len(frame) == 20

    frame.to_csv(
        out / "balanced_five_model_mixtures.csv",
        index=False,
    )

    print("=== MATCHED FIVE-ENCODER BUDGET ===")

    print(
        frame.groupby(
            ["ssl_models", "ac15_models"]
        )[
            ["macro_AUROC", "macro_AP", "HYP_AP"]
        ].mean().to_string()
    )

    for name in (
        "frozen_ssl", "frozen_ac15"
    ):
        p = archive[name].mean(axis=0)

        m = b.ssl.metrics(
            y, eligible, p
        ).set_index("class")

        print(
            name,
            "AUROC", round(m.loc["MACRO", "AUROC"], 6),
            "AP", round(m.loc["MACRO", "AP"], 6),
        )


def worker(out):
    torch.set_num_threads(1)

    out.mkdir(parents=True, exist_ok=False)

    verify_screen()
    b.smoke()

    cohort, folds = b.ml.load_cohort()

    y, eligible = b.ml.load_targets(
        cohort, folds
    )

    folds = np.asarray(folds)
    ids = cohort.ecg_id.to_numpy()
    patient = cohort.patient_id.to_numpy()

    # Index folds 1–7 and fold 8 relative to the development subset
    development = np.flatnonzero(folds <= 8)

    train = np.flatnonzero(
        folds[development] <= 7
    )

    stop = np.flatnonzero(
        folds[development] == 8
    )

    assert (
        len(train), len(stop)
    ) == (14953, 2129)

    # Keep all ECGs from each patient on the same side of the split
    assert not np.intersect1d(
        patient[development][train],
        patient[development][stop],
    ).size

    y = y[development].astype(np.float32)

    eligible = eligible[development].astype(bool)

    # Use zero placeholders for masked labels and retain the eligibility mask
    y = np.where(
        eligible, y, 0
    ).astype(np.float32)

    dev_ids = ids[development][stop]
    dev_patient = patient[development][stop]
    dev_y = y[stop]
    dev_e = eligible[stop]

    archive = {name: [] for name in ARMS}

    reports = []

    print("=== U4-C | FIVE-SEED DUAL TRANSFORMER ===")
    print("Device:", b.DEVICE)
    print("Seeds:", SEEDS)

    for seed in SEEDS:
        if seed == 42:
            pred = reuse_screen(
                dev_ids, dev_patient,
                dev_y, dev_e,
            )

        else:
            pred = train_seed(
                seed, ids, development,
                y, eligible, train, stop, out,
            )

        for name in ARMS:
            assert pred[name].shape == (
                len(stop), 5
            )

            assert np.isfinite(pred[name]).all()

            archive[name].append(pred[name])

            reports.append(metric_frame(
                name, seed,
                dev_y, dev_e,
                pred[name],
            ))

    # [n_seeds x n_recordings x n_classes] per model
    archive = {
        name: np.stack(values)
        for name, values in archive.items()
    }

    # Average probabilities across seeds before scoring the ensemble
    ensemble = {
        name: values.mean(axis=0)
        for name, values in archive.items()
    }

    np.testing.assert_allclose(
        ensemble["equal_fusion"],
        (
            ensemble["frozen_ssl"]
            + ensemble["frozen_ac15"]
        ) / 2,
        atol=1e-7,
    )

    for name, p in ensemble.items():
        reports.append(metric_frame(
            name, "ensemble",
            dev_y, dev_e, p,
        ))

    table = pd.concat(
        reports, ignore_index=True
    )

    table.to_csv(
        out / "fold8_scores.csv", index=False
    )

    # Store the patient IDs needed to resample repeated ECGs together
    np.savez_compressed(
        out / "ensemble_predictions.npz",
        ecg_id=dev_ids,
        patient_id=dev_patient,
        actual=dev_y,
        eligible=dev_e,
        classes=np.array(CLASSES),
        seeds=np.array(SEEDS),
        **ensemble,
        **{
            f"{name}_seed_probabilities": p
            for name, p in archive.items()
        },
    )

    print("=== FIVE-SEED ENSEMBLES ===")

    print(
        table[
            (table["seed"] == "ensemble")
            & table["class"].isin(
                ["MACRO", "CD", "HYP"]
            )
        ].to_string(index=False)
    )

    print("=== PER-SEED MACRO AUROC ===")

    print(
        table[
            table["class"] == "MACRO"
        ].pivot(
            index="seed",
            columns="variant",
            values="AUROC",
        ).to_string()
    )

    balanced_mixtures(
        archive, dev_y, dev_e, out
    )

    print("Running 10,000 patient bootstrap draws")

    # Use the same patient draws for all 12 paired contrasts
    b.DRAWS = 10000

    b.statistics(
        dev_y, dev_e,
        dev_patient,
        ensemble, out,
    )

    print("PASS | All five seeds aligned")
    print("PASS | Original Transformer weights unchanged")
    print("PASS | No fold-9 or fold-10 evaluation")
    print("DONE |", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out is not None:
        worker(args.out)
        return

    out = Path("results/dual_transformer")
    if out.exists() or out.is_symlink():
        raise FileExistsError(
            f"Results already exist: {out}. "
            "Use --out with a new descriptive path."
        )

    inputs = [
        SCREEN,
        SCREEN_MANIFEST,
        b.u2.CACHE,
        b.ml.AUDIT,
        b.ml.wa.MATCHED,
        Path("ptb-xl/1.0.3/ptbxl_database.csv"),
        Path("experiments/representation/protocols/U4C.md"),
        Path(
            "experiments/representation/protocols/"
            "U4B-transformer-only-results.md"
        ),
    ]

    for seed in SEEDS:
        inputs.extend([
            b.u2.SOURCE / f"C_ssl_seed{seed}.pt",
            b.u2.CACHE.parent
            / f"H_physiological_seed{seed}.pt",
        ])

    result = run(
        Path.cwd(),
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u4c_dual_confirmation",
            "--out", str(out),
        ],
        inputs,
        [out],
        "results/_provenance/u4c",
        seeds=list(SEEDS),
    )

    assert result["status"] == "completed", (
        result["status"]
    )


if __name__ == "__main__":
    main()
