"""Build and validate the shared paired-beat cache."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


CACHE = Path("paired_median_ii_v1_v5_ids_v3.npz")

MANIFEST = Path("tensor_cohort_full_manifest.csv")
COMPLETED = Path("tensor_cohort_completed.txt")
DATABASE = Path("ptb-xl/1.0.3/ptbxl_database.csv")

LEADS = ("II", "V1", "V5")
CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

SCHEMA_VERSION = 3
EXPECTED_SHAPE = (19228, 2, 3, 288)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_reference():
    manifest = pd.read_csv(MANIFEST)

    completed = set(
        COMPLETED.read_text().split()
    )

    require(
        manifest.ecg_id.is_unique,
        "Duplicate ECG identifiers in manifest.",
    )

    rows = manifest.loc[
        manifest.split.isin(["train", "validation"])
        & manifest.ecg_id.astype(str).isin(completed)
    ].copy()

    rows = rows.reset_index(drop=True)

    require(len(rows) == 19228, "Unexpected cohort size.")

    require(
        rows.patient_id.nunique() == 16739,
        "Unexpected patient count.",
    )

    require(
        rows.patient_id.notna().all(),
        "Missing patient identifiers.",
    )

    require(
        rows.label.isin(CLASSES).all(),
        "Unexpected diagnostic label.",
    )

    records = pd.read_csv(
        DATABASE,
        index_col="ecg_id",
        usecols=[
            "ecg_id",
            "patient_id",
            "strat_fold",
            "filename_hr",
        ],
    )

    require(
        records.index.is_unique,
        "Duplicate PTB-XL metadata identifiers.",
    )

    records = records.loc[rows.ecg_id]

    np.testing.assert_array_equal(
        records.patient_id.to_numpy(),
        rows.patient_id.to_numpy(),
    )

    np.testing.assert_array_equal(
        records.strat_fold.to_numpy(),
        rows.strat_fold.to_numpy(),
    )

    train = rows.split.eq("train").to_numpy()
    folds = records.strat_fold.to_numpy()

    require(train.sum() == 17082, "Training size mismatch.")
    require((~train).sum() == 2146, "Validation size mismatch.")

    require(
        np.isin(folds[train], np.arange(1, 9)).all(),
        "Invalid training partition.",
    )

    require(
        (folds[~train] == 9).all(),
        "Invalid validation partition.",
    )

    # prevent patient overlap between training and validation
    training_patients = set(rows.patient_id[train])
    validation_patients = set(rows.patient_id[~train])

    require(
        training_patients.isdisjoint(validation_patients),
        "Patient leakage between partitions.",
    )

    return rows, records


def reference_arrays(rows):
    return {
        "ecg_id": rows.ecg_id.to_numpy(),
        "patient_id": rows.patient_id.to_numpy(),
        "strat_fold": rows.strat_fold.to_numpy(),
        "y": np.array(
            [CLASSES.index(label) for label in rows.label],
            dtype=np.int64,
        ),
        "train": rows.split.eq("train").to_numpy(),
        "classes": np.asarray(CLASSES),
        "leads": np.asarray(LEADS),
        "schema_version": np.asarray(SCHEMA_VERSION),
    }


def validate_cache(path, rows):
    expected = reference_arrays(rows)

    # Matching dimensions alone cannot detect a cache with permuted ECG rows.
    with np.load(path, allow_pickle=False) as saved:
        missing = set(expected) - set(saved.files)

        require(
            not missing,
            f"Missing cache fields: {sorted(missing)}",
        )

        require("x" in saved.files, "Missing paired waveforms.")

        # verify identity and ordering before using cached signals
        for key, values in expected.items():
            np.testing.assert_array_equal(
                saved[key],
                values,
                err_msg=f"Cache mismatch: {key}",
            )

        x = saved["x"]
        y = saved["y"]
        train = saved["train"]

    require(
        x.shape == EXPECTED_SHAPE,
        f"Unexpected waveform dimensions: {x.shape}",
    )

    require(
        x.dtype == np.float32,
        "Unexpected waveform data type.",
    )

    require(
        train.dtype == np.bool_,
        "Invalid training mask type.",
    )

    require(
        np.isfinite(x).all(),
        "Nonfinite cached waveforms.",
    )

    return x, y, train


def build_cache(paired_beats):
    rows, records = load_reference()

    # Axis one pairs measured and reconstructed median beats for each ECG.
    x = np.empty(EXPECTED_SHAPE, dtype=np.float32)

    for i, row in enumerate(rows.itertuples(index=False)):
        ecg_id = row.ecg_id

        # Verify the archived tensor belongs to the current manifest entry.
        tensor_path = Path(f"tcg_tensor_{ecg_id}.npz")

        with np.load(tensor_path, allow_pickle=False) as saved:
            require(
                saved["ecg_id"].item() == ecg_id,
                f"Tensor identity mismatch: {ecg_id}",
            )

            require(
                tuple(saved["leads"]) == LEADS,
                f"Lead mismatch: {ecg_id}",
            )

            require(
                saved["sampling_hz"].item() == 360,
                f"Sampling frequency mismatch: {ecg_id}",
            )

        record_path = (
            DATABASE.parent / records.at[ecg_id, "filename_hr"]
        )

        pair = paired_beats(ecg_id, record_path)

        require(
            pair.shape == EXPECTED_SHAPE[1:],
            f"Unexpected paired beat shape: {ecg_id}",
        )

        require(
            np.isfinite(pair).all(),
            f"Nonfinite paired beats: {ecg_id}",
        )

        x[i] = pair

        if (i + 1) % 100 == 0 or i == len(rows) - 1:
            print(
                f"Prepared {i + 1}/{len(rows)} ECGs",
                flush=True,
            )

    temporary = None

    try:
        # publish the cache only after validating the complete archive
        with NamedTemporaryFile(
            dir=CACHE.parent,
            prefix=CACHE.stem + "_",
            suffix=".tmp.npz",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)

            np.savez(
                handle,
                x=x,
                **reference_arrays(rows),
            )

        validate_cache(temporary, rows)
        temporary.replace(CACHE)

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    print(f"Verified cache saved to {CACHE}", flush=True)


def load_paired(paired_beats=None):
    # Existing caches must pass validation even when construction is skipped.
    if not CACHE.exists():
        if paired_beats is None:
            raise FileNotFoundError(
                f"Missing verified paired cache: {CACHE}"
            )

        build_cache(paired_beats)

    rows, _ = load_reference()

    return validate_cache(CACHE, rows)
