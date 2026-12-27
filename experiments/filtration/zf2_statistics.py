"""Fit filtration reference distributions on development folds only."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/zscore_diagnostic_v1"

# Load patient identities and predefined PTB-XL folds.
db = pd.read_csv(
    ROOT / "ptb-xl/1.0.3/ptbxl_database.csv"
).set_index("ecg_id")

parameters, errors, intervals = [], [], []
ids = []

# Estimate reference distributions exclusively from development recordings.
for path in sorted(ROOT.glob("tcg_tensor_*.npz")):
    ecg_id = int(path.stem.split("_")[-1])

    if int(db.loc[ecg_id, "strat_fold"]) > 7:
        continue

    with np.load(path, allow_pickle=False) as z:
        n = len(z["qrs_samples"])

        # Rearrange tensors into beat-by-lead parameter vectors.
        p = z["tensor"].transpose(3, 0, 1, 2)
        p = p.reshape(n, 3, 30)

        p = np.concatenate([
            p,
            z["baseline_mV"].T[..., None],
        ], axis=-1)

        # Convert reconstruction errors from millivolts to microvolts.
        e = z["rmse_mV"].T * 1000
        converged = z["converged"].T

        # Exclude unsuccessful fits from parameter and error statistics.
        p[~converged] = np.nan
        e[~converged] = np.nan

        parameters.append(p)
        errors.append(e)

        # Calculate consecutive QRS intervals in milliseconds.
        rr = np.diff(z["qrs_samples"]) * 1000 / 360

        if len(rr):
            intervals.append(rr)

        ids.append(ecg_id)

assert len(ids) == 14953

payload = {
    "ecg_id": np.array(ids),
    "reference_folds": np.arange(1, 8),
}

for name, values in [
    ("parameter", parameters),
    ("error", errors),
    ("rr", intervals),
]:
    x = np.concatenate(values)

    # Estimate conventional location and scale while ignoring invalid fits.
    mean = np.nanmean(x, axis=0)
    std = np.nanstd(x, axis=0)
    median = np.nanmedian(x, axis=0)

    # Estimate robust scale using the normal-consistent median absolute deviation.
    mad = 1.4826 * np.nanmedian(
        np.abs(x - median), axis=0
    )

    payload[f"{name}_standard_center"] = mean
    payload[f"{name}_standard_scale"] = std
    payload[f"{name}_robust_center"] = median
    payload[f"{name}_robust_scale"] = mad

    print(
        name,
        "| standard dimensions:", (std > 1e-10).sum(),
        "| robust dimensions:", (mad > 1e-10).sum(),
    )

# Preserve development-only statistics and their reference cohort identities.
np.savez_compressed(
    OUT / "development_statistics.npz",
    **payload,
)

print("\n=== STRICT REFERENCE STATISTICS ===")
print("ECGs:", len(ids))
print("Patients:", db.loc[ids, "patient_id"].nunique())
print("Folds:", sorted(db.loc[ids, "strat_fold"].unique()))
print("PASS: stopping, validation and test folds excluded.")
