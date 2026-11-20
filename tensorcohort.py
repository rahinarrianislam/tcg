import argparse
import ast
from pathlib import Path

import pandas as pd

from tcg_tensor import build_tensor, model

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")
MANIFEST = Path("tensor_cohort_manifest.csv")
COMPLETED = Path("tensor_cohort_completed.txt")

def select_cohort(
        records, 
        split_plan=(("train", 1, 8, 40), ("validation", 9, 9, 10), ("test", 10, 10, 10))
):
    statements = pd.read_csv(model.DATA / "scp_statements.csv", index_col=0)
    code_to_class = statements.loc[
        statements["diagnostic"] == 1, "diagnostic_class"
    ].dropna().to_dict()

    def get_label(raw_codes):
        codes = ast.literal_eval(raw_codes)
        mapped = {code: score for code, score in codes.items() if code in code_to_class}
        if mapped:
            return code_to_class[max(mapped, key=mapped.get)]
        
        # use max one ECG per patient across cohort
    shuffled = records.dropna(subset=["patient_id"]).sample(frac=1, random_state=42)
    shuffled = shuffled.assign(label=shuffled["scp_codes"].map(get_label))
    selected = []
    used_patients = set()

    for split, first_fold, last_fold, per_class in split_plan:
        for label in CLASSES:
            eligible = shuffled.loc[
                shuffled["strat_fold"].between(first_fold, last_fold)
                & shuffled["label"].eq(label)
                & ~shuffled["patient_id"].isin(used_patients)
                & ~shuffled["patient_id"].isin(used_patients)
            ].drop_duplicates("patient_id")

            chosen = eligible.head(per_class)
            if len(chosen) != per_class:
                raise ValueError(f"Too few eligible patients for {split}/{label}")
            
            used_patients.update(chosen["patient_id"])
            selected.append(
                chosen[["patient_id", "strat_fold", "label"]].assign(split=split)
            )

    return pd.concat(selected).reset_index()

def main():
    records = pd.read_csv(model.DATA / "ptbxl_database.csv", index_col="ecg_id")

    if MANIFEST.exists():
        cohort = pd.read_csv(MANIFEST)
    else:
        cohort = select_cohort(records)
        cohort.to_csv(MANIFEST, index=False)

    print(cohort.groupby(["split", "label"]).size().unstack().to_string(), flush=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--train-per-class", type=int)
    args = parser.parse_args()

    to_extract = cohort

    if args.train_per_class is not None:
        train_rows = cohort.loc[cohort["split"].eq("train")]
        counts = train_rows["label"].value_counts().reindex(CLASSES, fill_value=0)

        if counts.nunique() != 1:
            raise ValueError("Expected equal training counts per class in manifest.")
        
        current = int(counts.iloc[0])
        if args.train_per_class < current:
            parser.error(f"The manifest already has {current} training ECGs per class.")

        extra_per_class = args.train_per_class - current
        if extra_per_class:
            # Exclude patients already selected in split
            eligible = records.loc[~records["patient_id"].isin(cohort["patient_id"])]
            additions = select_cohort(
                eligible, 
                split_plan=(("train", 1, 8, extra_per_class),),
            )
            cohort = pd.concat([cohort, additions], ignore_index=True)

            # write new manifest before replacing saved one
            temporary = MANIFEST.with_suffix(".tmp")
            cohort.to_csv(temporary, index=False)
            temporary.replace(MANIFEST)
            print(f"Added {len(additions)} training ECGs to the manifest.", flush=True)

        # resume pending training fits
        to_extract = cohort.loc[cohort["split"].eq("train")]

    print(cohort.groupby(["split", "label"]).size().unstack().to_string(), flush=True)

    # resume ECGs recorded as complete (w/ existing tensor files)
    completed = set(COMPLETED.read_text().splitlines() if COMPLETED.exists() else set())
    ready = 0
    failures = []

    for position, row in enumerate(to_extract.itertuples(index=False), start=1):
        ecg_id = int(row.ecg_id)
        output = Path(f"tcg_tensor_{ecg_id}.npz")
        if str(ecg_id) in completed and output.is_file():
            ready += 1
            continue
        
        print(f"[{position}/{len(to_extract)}] {row.split} {row.label} ECG {ecg_id}", flush=True)
        try:
            build_tensor(ecg_id, metadata=records)
            if not output.is_file():
                raise RuntimeError(f"Expected output file is missing: {output}")
        except (OSError, ValueError, RuntimeError) as exc:
            failures.append(ecg_id)
            print(f"ECG {ecg_id} failed: {exc}", flush=True)
            continue

        # record progress after tensor is saved
        with COMPLETED.open("a") as handle:
            handle.write(f"{ecg_id}\n")
        ready += 1

    print(f"\nCompleted {ready}/{len(to_extract)} ECGs.")
    if failures:
        print("Failed ECG IDs: ", failures)


if __name__ == "__main__":
    main()

