"""Check tensor extraction on a small diagnostic cohort."""

import ast
from time import perf_counter
import numpy as np
import pandas as pd

from preprocessing.tcg_tensor import build_tensor, model

def main():
    # Sample training folds 1-8
    # Retain folds 9 & 10 for validation
    records = pd.read_csv(model.DATA / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(model.DATA / "scp_statements.csv", index_col=0)
    code_to_class = statements.loc[
        statements["diagnostic"] == 1, "diagnostic_class"
    ].dropna().to_dict()

    def get_label(raw_codes):
        codes = ast.literal_eval(raw_codes)
        diagnostic = {c: score for c, score in codes.items() if c in code_to_class}
        if diagnostic:
            return code_to_class[max(diagnostic, key=diagnostic.get)]
        
    records = records.loc[records["strat_fold"].between(1, 8)].copy()
    records["label"] = records["scp_codes"].map(get_label)
    records = records.dropna(subset=["patient_id", "label"])

    # Shuffle before sampling; track patients across groups
    records = records.sample(frac=1, random_state=42)
    selected = []
    used_patients=set()
    # Sample each class separately so common diagnoses cannot dominate the pilot.
    for label in ("CD", "HYP", "MI", "NORM", "STTC"):
        candidates = records.loc[
            (records["label"] == label)
            & ~records["patient_id"].isin(used_patients)
        ].drop_duplicates("patient_id")

        chosen = candidates.head(2)
        if len(chosen) < 2:
            raise ValueError(f"Fewer than two eligible patients for {label}")
        selected.append(chosen)
        used_patients.update(chosen["patient_id"])

    pilot = pd.concat(selected)
    print(pilot[["patient_id", "label", "strat_fold"]].to_string(), flush=True)

    # reuse fitter and tensor builder
    fit_rows = []
    failures = []
    start = perf_counter()

    for i, (ecg_id, row) in enumerate(pilot.iterrows(), start=1):
        label = row["label"]
        print(f"\n[{i}/{len(pilot)}] ECG {ecg_id} | {label}", flush=True)

        try:
            build_tensor(ecg_id, metadata=pilot)
            with np.load(f"tcg_tensor_{ecg_id}.npz") as saved:
                leads = saved["leads"].tolist()
                rmse = saved["rmse_mV"]
                converged = saved["converged"]
                n_beats = len(saved["qrs_samples"])

                if saved["tensor"].shape != (len(leads), 10, 3, n_beats):
                    raise ValueError("Unexpected tensor shape.")
                if rmse.shape != converged.shape or rmse.shape != (len(leads), n_beats):
                    raise ValueError("Fit diagnostics don't match lead & bat axes.")
                if not np.isfinite(saved["tensor"]).all() or not np.isfinite(rmse).all():
                    raise ValueError("Nonfinite fitted parameters or RMSE")
                
                for lead_idx, lead in enumerate(leads):
                    for beat_idx in range(n_beats):
                        fit_rows.append({
                            "ecg_id": ecg_id,
                            "label": label,
                            "lead": lead,
                            "beat": beat_idx + 1,
                            "converged": bool(converged[lead_idx, beat_idx]),
                            "rmse_mV": float(rmse[lead_idx, beat_idx]),
                        })

        except (OSError, ValueError, RuntimeError) as exc:
            failures.append((ecg_id, label, str(exc)))
            print(f"Failed ECG {ecg_id}: {exc}", flush=True)

    print(f"\nCompleted {len(pilot) - len(failures)}/{len(pilot)} recordings "
        f"in {(perf_counter() - start) / 60:.1f} minutes.")
    if not fit_rows:
        raise RuntimeError("No recording produced usable tensor diagnostics.")
    
    # One row is one lead fitted on one beat
    # Retain noncoverged fits for accurate convergence rate
    # Retain lead-level diagnostics to expose failures hidden by a recording average.
    fits = pd.DataFrame(fit_rows)
    fits.to_csv("tensor_pilot_fits.csv", index=False)

    def summarize(groups):
        return fits.groupby(groups).agg(
            recordings=("ecg_id", "nunique"),
            fits=("converged", "size"),
            converged_pct=("converged", lambda x: 100 * x.mean()),
            median_rmse_mV=("rmse_mV", "median"),
            worst_rmse_mV=("rmse_mV", "max"),
        ).round(5)
    
    print("\nBy Lead:")
    print(summarize("lead").to_string())
    print("\nBy diagnostic group & lead:")
    print(summarize(["label", "lead"]).to_string())

    if failures:
        print("\nRecordings excluded from those tables:")
        for ecg_id, label, reason in failures:
            print(f"  ECG {ecg_id} ({label}): {reason}")

if __name__ == "__main__":
    main()