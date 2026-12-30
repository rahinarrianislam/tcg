"""Extract frozen public-model scores on development folds."""

import argparse
import gc
import sys

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from experiments.commercial_benchmarks import (
    m9_public_clinical as m9,
    m9b_public_benchmark as m9b,
    waveform_ablation as wa,
)

from reproducibility.provenance import run

ROOT = Path.cwd()


def development_cohort():
    matched = pd.read_csv(
        wa.MATCHED,
        usecols=[
            "ecg_id", "patient_id",
            "strat_fold", "split",
        ],
    )

    matched = matched[
        matched.split.isin(["train", "validation"])
    ].sort_values("ecg_id")

    assert len(matched) == 19228
    assert matched.ecg_id.is_unique

    metadata = pd.read_csv(
        m9.DATA / "ptbxl_database.csv",
        usecols=[
            "ecg_id", "patient_id",
            "strat_fold", "filename_hr",
        ],
    ).set_index("ecg_id")

    df = metadata.loc[matched.ecg_id].reset_index()

    np.testing.assert_array_equal(
        df.patient_id, matched.patient_id
    )

    np.testing.assert_array_equal(
        df.strat_fold, matched.strat_fold
    )

    assert df.groupby("patient_id").strat_fold.nunique().max() == 1

    train = df.strat_fold <= 7
    stopping = df.strat_fold == 8

    assert train.sum() == 14953
    assert stopping.sum() == 2129

    development = df[train | stopping].copy()

    assert len(development) == 17082
    assert not set(development.patient_id).intersection(
        df.loc[df.strat_fold == 9, "patient_id"]
    )

    print("PASS | 17,082 development ECGs")
    print("PASS | Patient-separated folds")
    print("PASS | Fold 9/10 excluded from extraction")

    return development


def worker(model, out):
    m9b.verify_manifest(model)

    df = development_cohort()
    out.mkdir(parents=True, exist_ok=False)

    df.to_csv(out / "development_cohort.csv", index=False)

    for fold in range(1, 9):
        subset = df[df.strat_fold == fold].copy()

        print(
            f"=== {model} | FOLD {fold} | "
            f"ECGs {len(subset)} ===",
            flush=True,
        )

        config = SimpleNamespace(
            model=model,
            stage="full",
            device="mps" if model == "founder" else "cpu",
            batch_size=4 if model == "founder" else 8,
        )

        # Substitute only the cohort supplier in this process.
        # Reuse the verified frozen model and preprocessing code.
        with patch.object(m9, "cohort", return_value=subset):
            m9.inference(
                config,
                out / f"fold{fold}",
            )

        gc.collect()

        if model == "founder" and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    native = []
    ids = []
    patients = []
    folds = []
    labels = None

    for fold in range(1, 9):
        with np.load(
            out / f"fold{fold}/predictions.npz",
            allow_pickle=False,
        ) as z:

            if labels is None:
                labels = z["native_labels"].copy()

            np.testing.assert_array_equal(
                z["native_labels"], labels
            )

            native.append(z["native_probabilities"])
            ids.append(z["ecg_id"])
            patients.append(z["patient_id"])

            folds.append(np.full(
                len(z["ecg_id"]), fold
            ))

    native = np.concatenate(native)
    ids = np.concatenate(ids)
    patients = np.concatenate(patients)
    folds = np.concatenate(folds)

    order = np.argsort(ids)

    np.testing.assert_array_equal(
        ids[order], df.ecg_id
    )

    np.testing.assert_array_equal(
        patients[order], df.patient_id
    )

    np.testing.assert_array_equal(
        folds[order], df.strat_fold
    )

    assert native.shape == (
        17082, 150 if model == "founder" else 77
    )

    assert np.isfinite(native).all()

    np.savez_compressed(
        out / "development_scores.npz",
        ecg_id=ids[order],
        patient_id=patients[order],
        strat_fold=folds[order],
        native_labels=labels,
        native_probabilities=native[order],
    )

    print("PASS | Development score archive")
    print("Shape:", native.shape)
    print("PASS | No diagnostic labels accessed")
    print("DONE |", out)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model", required=True,
        choices=["founder", "deep"],
    )

    parser.add_argument(
        "--output", type=Path, required=True,
    )

    parser.add_argument(
        "--worker", action="store_true",
    )

    args = parser.parse_args()

    if args.worker:
        worker(args.model, args.output)
        return

    m9b.verify_manifest(args.model)

    df = development_cohort()

    _, weight, source, _ = m9.paths(args.model)

    inputs = [
        Path(wa.MATCHED),
        m9.DATA / "ptbxl_database.csv",
        weight,
        m9b.MANIFESTS[args.model],
        Path("experiments/commercial_benchmarks/protocols/M9C.md"),
        *source,
    ]

    for filename in df.filename_hr:
        inputs.extend([
            m9.DATA / (filename + ".hea"),
            m9.DATA / (filename + ".dat"),
        ])

    record = run(
        ROOT,
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.commercial_benchmarks.m9c_development_features",
            "--model", args.model,
            "--output", str(args.output),
            "--worker",
        ],
        inputs,
        [args.output],
        "results/_provenance/m9c",
        seeds=[],
    )

    assert record["status"] == "completed", record["status"]


if __name__ == "__main__":
    main()
