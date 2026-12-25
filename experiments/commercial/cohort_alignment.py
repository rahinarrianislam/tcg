"""Identify ECGs shared by TCG and PTB-XL+ features."""

from pathlib import Path

import pandas as pd

FEATURES = Path("ptbxl_plus/features")
OUTPUT = Path("results/commercial")

SOURCES = {
    "GE_12SL": "12sl_features.csv",
    "Glasgow": "unig_features.csv",
    "ECGDeli": "ecgdeli_features.csv",
}

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv("tensor_cohort_full_manifest.csv")

    completed = {
        int(value)
        for value in Path(
            "tensor_cohort_completed.txt"
        ).read_text().split()
    }

    # restrict comparison to successfully extracted tensors
    cohort = manifest.loc[
        manifest.ecg_id.isin(completed)
    ].copy()

    assert cohort.ecg_id.is_unique
    assert cohort.label.isin(CLASSES).all()
    assert cohort.patient_id.notna().all()
    assert len(cohort) == 21386

    # prevent patient overlap between evaluation splits
    assert cohort.groupby("patient_id").split.nunique().max() == 1

    expected = {
        "train": 17082,
        "validation": 2146,
        "test": 2158,
    }

    assert cohort.split.value_counts().to_dict() == expected

    print("=== ORIGINAL TENSOR COHORT ===")
    print(cohort.split.value_counts().to_string())

    tensor_ids = set(cohort.ecg_id)
    common = tensor_ids.copy()
    availability = {}

    # Match on recording IDs because one patient may contribute several ECGs.
    for name, filename in SOURCES.items():
        ids = pd.read_csv(
            FEATURES / filename,
            usecols=["ecg_id"],
        ).ecg_id

        assert ids.notna().all()
        assert ids.is_unique

        source_ids = set(ids)

        availability[name] = cohort.ecg_id.isin(source_ids)
        common &= source_ids

        print(f"\n=== {name} ===")
        print(f"Total recordings: {len(source_ids):,}")
        print(f"Matched tensors: {len(tensor_ids & source_ids):,}")
        print(f"Missing tensors: {len(tensor_ids - source_ids):,}")
        print(f"Outside tensor cohort: {len(source_ids - tensor_ids):,}")


    # keep identical recordings across all representations
    matched = cohort.loc[cohort.ecg_id.isin(common)].copy()

    assert matched.ecg_id.is_unique
    assert len(matched) == len(cohort), "Incomplete matched cohort"

    print("\n=== COMMON COHORT ===")
    print(f"ECGs: {len(matched):,}")
    print(f"Patients: {matched.patient_id.nunique():,}")
    print(f"Retention: {len(matched)/len(cohort):.3%}")

    print("\n=== SPLIT & CLASS DISTRIBUTION ===")

    distribution = pd.crosstab(
        matched.split,
        matched.label,
        margins=True,
    )

    print(distribution.to_string())

    excluded = cohort.loc[~cohort.ecg_id.isin(common)].copy()

    print("\n=== EXCLUDED RECORDINGS ===")
    print(f"Excluded ECGs: {len(excluded)}")

    if not excluded.empty:
        print(pd.crosstab(
            excluded.split,
            excluded.label,
            margins=True,
        ).to_string())

    matched.to_csv(
        OUTPUT / "matched_cohort.csv",
        index=False,
    )

    distribution.to_csv(
        OUTPUT / "cohort_distribution.csv",
    )

    # Keep source availability for excluded recordings so losses can be traced.
    for name, available in availability.items():
        cohort[name] = available

    cohort.to_csv(
        OUTPUT / "feature_availability.csv",
        index=False,
    )

    print("\nCohort alignment complete.")


if __name__ == "__main__":
    main()