"""Construct validated patient-disjoint TCG cohorts."""

import ast
from pathlib import Path
import numpy as np

import pandas as pd

from preprocessing.tcg_tensor import build_tensor, model
from time import perf_counter 
from joblib import Parallel, delayed, parallel_config

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")
MANIFEST = Path("tensor_cohort_full_manifest.csv")
COMPLETED = Path("tensor_cohort_completed.txt")

def select_cohort(records):
    statements = pd.read_csv(model.DATA / "scp_statements.csv", index_col=0)
    code_to_class = statements.loc[
        statements["diagnostic"] == 1, "diagnostic_class"
    ].dropna().to_dict()

    def get_label(raw_codes):
        codes = ast.literal_eval(raw_codes)
        mapped = {code: score for code, score in codes.items() if code in code_to_class}
        if mapped:
            return code_to_class[max(mapped, key=mapped.get)]

    # Keep labeled ECG & assign split from PTB-XL fold
    cohort = records.dropna(subset=["patient_id", "strat_fold"]).copy()
    cohort["label"] = cohort["scp_codes"].map(get_label)
    cohort = cohort.loc[
        cohort["label"].isin(CLASSES) & cohort["strat_fold"].between(1, 10)
    ].copy()

    split_by_fold = {
        **dict.fromkeys(range(1, 9), "train"),
        9: "validation",
        10: "test",
    }
    cohort["split"] = cohort["strat_fold"].map(split_by_fold)

    if cohort.groupby("patient_id")["split"].nunique().gt(1).any():
        raise ValueError("A patient appears in multiple splits.")
    if not cohort.index.is_unique:
        raise ValueError("Duplicate ECG IDs would write to same tensor file.")
    
    return cohort[["patient_id", "strat_fold", "label", "split"]].reset_index()


def extract(ecg_id, metadata):
    try:
        build_tensor(ecg_id, metadata=metadata)
        if not Path(f"tcg_tensor_{ecg_id}.npz").is_file():
            raise RuntimeError("Tensor file missing after extraction.")
    except (OSError, ValueError, RuntimeError) as exc:
        return ecg_id, str(exc)
    
    return ecg_id, None


def main():
    records = pd.read_csv(model.DATA / "ptbxl_database.csv", index_col="ecg_id")

    cohort = select_cohort(records)

    # Save full recording list before extraction onset
    temporary = MANIFEST.with_suffix(".tmp")
    cohort.to_csv(temporary, index=False)
    temporary.replace(MANIFEST)

    print(cohort.groupby(["split", "label"]).size().unstack(fill_value=0), flush=True)

    # resume ECGs recorded as complete (w/ existing tensor files)
    completed = (
        set(COMPLETED.read_text().splitlines())
        if COMPLETED.exists()
        else set()
    )

    # Reuse prev fit if completion entry & tensor exist
    pending = []
    for ecg_id in cohort["ecg_id"]:
        ecg_id=int(ecg_id)
        output = Path(f"tcg_tensor_{ecg_id}.npz")
        if str(ecg_id) not in completed or not output.is_file():
            pending.append(ecg_id)
        else:
            # verify previously completed tensors before reuse
            with np.load(output, allow_pickle=False) as saved:
                assert saved["ecg_id"].item() == ecg_id
                assert tuple(saved["leads"]) == ("II", "V1", "V5")
                assert saved["sampling_hz"].item() == 360
                assert saved["tensor"].shape == (
                    3, 10, 3, len(saved["qrs_samples"])
                )
                assert np.isfinite(saved["tensor"]).all()
                assert np.isfinite(saved["rmse_mV"]).all()

    
    reused = len(cohort) - len(pending)
    print(f"Full target: {len(cohort)} | Reusing: {reused} | To fit: {len(pending)}",
          flush=True)
    if not pending:
        return
    
    start = perf_counter()
    saved = 0
    failures = []

    # Each worker fits one ECG using own metadata row
    with parallel_config(backend="loky", n_jobs=4, inner_max_num_threads=1):
        results=Parallel(return_as="generator_unordered", batch_size=1)(
            delayed(extract)(ecg_id, records.loc[[ecg_id], ["filename_hr"]])
            for ecg_id in pending
        )

        with COMPLETED.open("a", buffering=1) as log:
            for attempted, (ecg_id, error) in enumerate(results, start=1):
                if error is None:
                    log.write(f"{ecg_id}\n")
                    saved +=1
                else:
                    failures.append(ecg_id)
                    print(f"ECG {ecg_id} failed: {error}", flush=True)

                if attempted % 100 == 0:
                    elapsed = perf_counter() - start
                    remaining = len(pending) - attempted
                    hours_left = elapsed / attempted * remaining / 3600
                    print(
                        f"Attempted {attempted}/{len(pending)} | "
                        f"Saved {saved} | Failed {len(failures)} | "
                        f"Estimated {hours_left:.1f} hours left",
                        flush=True,
                    )

    print(f"Usable tensors: {reused + saved}/{len(cohort)}", flush=True)
    if failures:
        print("Failed ECG IDs:", failures)

if __name__ == "__main__":
    main()