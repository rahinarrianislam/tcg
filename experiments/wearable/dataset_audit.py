"""Audit wearable ECG dataset structure and integrity."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path.home() / "tcg-data" / "sadia"
OUTPUT = Path.home() / "tcg-runs" / "wearable"

TRAIN = {
    "TRM128", "TRM158", "TRM159", "TRM160",
    "TRM163", "TRM164", "TRM172", "TRM174",
}

VALIDATION = {"TRM145", "TRM148"}
TEST = {"TRM107", "TRM127", "TRM170"}

REQUIRED = [
    "time_s",
    "ECG_lead_I",
    "patch_ACC_lat",
    "patch_ACC_hf",
    "patch_ACC_dv",
]

LABELS = [
    "heart_failure",
    "NYHAC",
    "CDecomp",
    "PDecomp",
]


def split_of(patient):
    # Assign recordings according to predefined patient-level partitions.
    if patient in TRAIN:
        return "train"
    if patient in VALIDATION:
        return "validation"
    if patient in TEST:
        return "test"
    return "unassigned"


def main():
    # Inventory wearable recordings and detect duplicate file identities.
    OUTPUT.mkdir(parents=True, exist_ok=True)

    files = sorted(DATA.rglob("TRM*.csv"))

    if not files:
        raise FileNotFoundError(f"No recordings found in {DATA}")

    assert len({p.name for p in files}) == len(files)
    assert TRAIN.isdisjoint(VALIDATION)
    assert TRAIN.isdisjoint(TEST)
    assert VALIDATION.isdisjoint(TEST)

    rows = []

    for path in files:
        patient = path.stem.split("-")[0]
        split = split_of(patient)

        columns = pd.read_csv(path, nrows=0).columns

        missing = [c for c in REQUIRED if c not in columns]

        available = [
            c for c in REQUIRED + LABELS
            if c in columns
        ]

        d = pd.read_csv(path, usecols=available)

        if d.empty:
            raise ValueError(f"Empty recording: {path.name}")

        row = {
            "recording": path.stem,
            "patient": patient,
            "split": split,
            "samples": len(d),
            "missing_columns": "|".join(missing),
            "sampling_hz": np.nan,
            "irregular_intervals": np.nan,
            "duration_min": np.nan,
            "nonfinite_values": np.nan,
            "complete_windows": np.nan,
            "valid_windows": np.nan,
            "lead_I_std_mV": np.nan,
        }

        if "time_s" in d:
            dt = np.diff(d["time_s"].to_numpy(float))

            row["irregular_intervals"] = int(
                (~np.isclose(dt, 0.002, atol=1e-7)).sum()
            )

            row["sampling_hz"] = (
                1 / np.median(dt) if len(dt) and np.median(dt) > 0 else np.nan
            )

            row["duration_min"] = (
                d["time_s"].iloc[-1] - d["time_s"].iloc[0]
            ) / 60

        if not missing:
            x = d[REQUIRED].to_numpy(float)

            row["nonfinite_values"] = int(
                (~np.isfinite(x)).sum()
            )

            row["complete_windows"] = len(d) // 2500

            row["valid_windows"] = sum(
                np.isfinite(x[i:i + 2500]).all()
                and np.isclose(
                    dt[i:i + 2499], 0.002, atol=1e-7
                ).all()

                for i in range(0, len(d) - 2499, 2500)
            )

            row["lead_I_std_mV"] = d["ECG_lead_I"].std()

        for label in LABELS:
            if label in d:
                row[label] = "|".join(
                    map(str, d[label].dropna().unique())
                )

        rows.append(row)

        print(
            f"{path.stem} | {split} | "
            f"{len(d):,} samples | "
            f"missing {missing}",
            flush=True,
        )

    result = pd.DataFrame(rows)

    result.to_csv(OUTPUT / "dataset_audit.csv", index=False)

    print("\n=== DATASET SUMMARY ===")

    print(
        result.groupby("split").agg(
            patients=("patient", "nunique"),
            recordings=("recording", "size"),
            minutes=("duration_min", "sum"),
            valid_windows=("valid_windows", "sum"),
        ).round(2)
    )

    print("\n=== RECORDING QUALITY ===")

    print(
        result[
            [
                "recording",
                "sampling_hz",
                "irregular_intervals",
                "nonfinite_values",
                "missing_columns",
            ]
        ].to_string(index=False)
    )

    print("\n=== LABEL DISTRIBUTIONS ===")

    for label in LABELS:
        if label in result:
            print(f"\n{label}")
            print(result[label].value_counts(dropna=False))

            print("Unique patients per recorded label:")
            print(
                result.groupby(label, dropna=False)["patient"]
                .nunique()
            )


    print(f"\nSaved {OUTPUT / 'dataset_audit.csv'}")



if __name__ == "__main__":
    main()