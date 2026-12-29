"""Evaluate a twelve-lead tensor cardiography pilot."""

from pathlib import Path
from time import perf_counter
from math import gcd
import hashlib
import json
import fcntl
import os

import numpy as np
import pandas as pd
import wfdb

from scipy.signal import (
    butter,
    filtfilt,
    iirnotch,
    resample_poly,
)

from preprocessing.tcg_tensor import model, fit


ROOT = Path("results/tcg12_pilot_v1")

DATA = Path("ptb-xl/1.0.3")

MATCHED = Path("results/commercial/matched_cohort.csv")

LEADS = (
    "I", "II", "III",
    "aVR", "aVL", "aVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6",
)

ORIGINAL = ("II", "V1", "V5")

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

N_PER_CLASS = 20
MAX_BEATS = 3
SEED = 42


def digest(path):
    # Record implementation hashes for reproducibility.
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def select_cohort():
    # Restrict the extraction pilot to development folds.
    cohort = pd.read_csv(MATCHED)

    cohort = cohort.loc[
        cohort.strat_fold.between(1, 7)
        & cohort.split.eq("train")
    ].copy()

    assert cohort.ecg_id.is_unique

    metadata = pd.read_csv(
        DATA / "ptbxl_database.csv",
        index_col="ecg_id",
    )

    aligned = metadata.loc[cohort.ecg_id]

    np.testing.assert_array_equal(
        aligned.patient_id.to_numpy(),
        cohort.patient_id.to_numpy(),
    )

    np.testing.assert_array_equal(
        aligned.strat_fold.to_numpy(),
        cohort.strat_fold.to_numpy(),
    )

    cohort["filename_hr"] = aligned.filename_hr.to_numpy()

    selected = []
    used = set()

    for i, label in enumerate(CLASSES):
        pool = cohort.loc[
            cohort.label.eq(label)
        ].sample(frac=1, random_state=SEED + i)

        count = 0

        for row in pool.itertuples(index=False):
            if row.patient_id in used:
                continue

            selected.append(row._asdict())
            used.add(row.patient_id)

            count += 1

            if count == N_PER_CLASS:
                break

        if count != N_PER_CLASS:
            raise RuntimeError(f"Insufficient ECGs: {label}")

    selected = pd.DataFrame(selected).sort_values(
        "ecg_id"
    ).reset_index(drop=True)

    assert selected.patient_id.is_unique
    assert len(selected) == N_PER_CLASS * len(CLASSES)
    assert selected.strat_fold.max() <= 7

    return selected


def read_signal(path):
    # Resolve lead names before constructing the canonical signal array.
    signal, header = wfdb.rdsamp(str(path))

    available = [
        str(name).strip().upper()
        for name in header["sig_name"]
    ]

    indices = [
        available.index(lead.upper())
        for lead in LEADS
    ]

    if len(set(indices)) != 12:
        raise ValueError("Lead selection is not unique.")

    units = [header["units"][i] for i in indices]

    if any(str(unit).lower() != "mv" for unit in units):
        raise ValueError(f"Unexpected voltage units: {units}")

    source_hz = int(header["fs"])

    divisor = gcd(source_hz, fit.FS)

    signal = resample_poly(
        signal[:, indices],
        fit.FS // divisor,
        source_hz // divisor,
        axis=0,
    )

    b, a = iirnotch(50.0, 30.0, fit.FS)

    signal = filtfilt(b, a, signal, axis=0)

    b, a = butter(
        1,
        [0.5 / (fit.FS / 2), 45.0 / (fit.FS / 2)],
        btype="bandpass",
    )

    signal = filtfilt(b, a, signal, axis=0)

    if not np.isfinite(signal).all():
        raise ValueError("Nonfinite waveform samples.")

    return signal


def process_record(row, destination):
    # Validate the original tensor before extracting additional leads.
    ecg_id = int(row.ecg_id)

    archive = Path(f"tcg_tensor_{ecg_id}.npz")

    with np.load(archive, allow_pickle=False) as z:
        assert int(z["ecg_id"].item()) == ecg_id
        assert tuple(z["leads"]) == ORIGINAL
        assert float(z["sampling_hz"]) == fit.FS

        all_peaks = z["qrs_samples"].astype(int)
        old_rmse = z["rmse_mV"].copy()

    assert len(all_peaks) > 0
    assert np.all(np.diff(all_peaks) > 0)

    selected = np.unique(
        np.linspace(
            0,
            len(all_peaks) - 1,
            min(MAX_BEATS, len(all_peaks)),
            dtype=int,
        )
    )

    peaks = all_peaks[selected]

    signal = read_signal(DATA / row.filename_hr)

    assert (peaks >= fit.PRE).all()
    assert (peaks + fit.POST <= len(signal)).all()

    n = len(peaks)

    tensor = np.full((12, 10, 3, n), np.nan)

    baseline = np.full((12, n), np.nan)
    rmse = np.full((12, n), np.nan)
    nrmse = np.full((12, n), np.nan)
    correlation = np.full((12, n), np.nan)
    converged = np.zeros((12, n), dtype=bool)
    errors = np.full((12, n), "", dtype="U300")
    reproduction_delta = np.full((12, n), np.nan)

    for j, peak in enumerate(peaks):
        for i, lead in enumerate(LEADS):
            beat = signal[
                peak - fit.PRE:peak + fit.POST,
                i,
            ]

            try:
                result = model.fit_10cdf_beat(beat)

                p = np.asarray(result["params"])
                fitted = np.asarray(result["fitted_mV"])

                if p.shape != (31,):
                    raise ValueError("Invalid parameter count.")

                if not np.isfinite(p).all():
                    raise ValueError("Nonfinite parameters.")

                if not np.isfinite(fitted).all():
                    raise ValueError("Nonfinite reconstruction.")

                error = np.sqrt(
                    np.mean((beat - fitted) ** 2)
                )

                np.testing.assert_allclose(
                    error,
                    result["rmse_mV"],
                    atol=1e-10,
                    rtol=1e-8,
                )

                waves = p[:30].reshape(5, 6)

                tensor[i, 0::2, :, j] = waves[:, [0, 2, 4]]
                tensor[i, 1::2, :, j] = waves[:, [1, 3, 5]]

                baseline[i, j] = p[30]
                rmse[i, j] = error

                if beat.std() > 1e-10:
                    nrmse[i, j] = 100 * error / beat.std()

                if beat.std() > 1e-10 and fitted.std() > 1e-10:
                    correlation[i, j] = np.corrcoef(
                        beat, fitted
                    )[0, 1]

                converged[i, j] = bool(result["converged"])

                if lead in ORIGINAL:
                    old = old_rmse[
                        ORIGINAL.index(lead),
                        selected[j],
                    ]

                    reproduction_delta[i, j] = 1000 * abs(
                        error - old
                    )

            except Exception as exc:
                errors[i, j] = (
                    f"{type(exc).__name__}: {exc}"
                )[:300]

    temporary = destination.with_suffix(".tmp")

    with temporary.open("wb") as f:
        np.savez_compressed(
            f,
            ecg_id=ecg_id,
            patient_id=row.patient_id,
            label=row.label,
            leads=np.asarray(LEADS),
            tensor=tensor,
            baseline_mV=baseline,
            rmse_mV=rmse,
            nrmse_pct=nrmse,
            correlation=correlation,
            converged=converged,
            errors=errors,
            reproduction_delta_uV=reproduction_delta,
            qrs_samples=peaks,
            original_beat_indices=selected,
            sampling_hz=fit.FS,
        )

    os.replace(temporary, destination)


def summarize_record(path, row):
    # Verify recording identity and saved lead metadata before aggregation.
    rows = []

    with np.load(path, allow_pickle=False) as z:
        assert int(z["ecg_id"].item()) == int(row.ecg_id)
        assert z["patient_id"].item() == row.patient_id
        assert tuple(z["leads"]) == LEADS

        peaks = z["qrs_samples"]
        tensor = z["tensor"]
        rmse = z["rmse_mV"]
        nrmse = z["nrmse_pct"]
        corr = z["correlation"]
        converged = z["converged"]
        errors = z["errors"]
        deltas = z["reproduction_delta_uV"]

        assert tensor.shape == (12, 10, 3, len(peaks))
        assert rmse.shape == (12, len(peaks))

        for i, lead in enumerate(LEADS):
            for j, peak in enumerate(peaks):
                if converged[i, j]:
                    assert np.isfinite(tensor[i, :, :, j]).all()
                    assert np.isfinite(rmse[i, j])

                rows.append({
                    "ecg_id": row.ecg_id,
                    "patient_id": row.patient_id,
                    "label": row.label,
                    "lead": lead,
                    "peak": int(peak),
                    "rmse_uV": rmse[i, j] * 1000,
                    "nrmse_pct": nrmse[i, j],
                    "correlation": corr[i, j],
                    "converged": bool(converged[i, j]),
                    "error": str(errors[i, j]),
                    "reproduction_delta_uV": deltas[i, j],
                })

    return rows


def run():
    # Bind the pilot configuration to the original fitter and model implementations.
    start = perf_counter()

    cohort = select_cohort()

    config = {
        "source": digest(__file__),
        "fit": digest(fit.__file__),
        "model": digest(model.__file__),
        "cohort": hashlib.sha256(
            cohort.to_csv(index=False).encode()
        ).hexdigest(),
        "leads": LEADS,
        "max_beats": MAX_BEATS,
        "seed": SEED,
        "numpy": np.__version__,
        "wfdb": wfdb.__version__,
    }

    fingerprint = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('twelve_component_pilot', fingerprint)
    checkpoints = output / "tensors"

    checkpoints.mkdir(parents=True, exist_ok=True)

    print("=== TCG-12 FEASIBILITY PILOT ===")
    print(f"Output: {output}")
    print(f"ECGs: {len(cohort)}")
    print(f"Leads: {len(LEADS)}")
    print(f"Maximum fits: {len(cohort) * 12 * MAX_BEATS}")
    print("Existing three-lead archives are read-only.")

    print("\n=== COHORT ===")
    print(cohort.label.value_counts().to_string())

    if (output / "DONE.txt").exists():
        print("Experiment already completed.")
        return

    cohort.to_csv(output / "cohort.csv", index=False)

    (output / "configuration.json").write_text(
        json.dumps(config, indent=2)
    )

    rows = []
    processed = 0

    for i, row in enumerate(
        cohort.itertuples(index=False), 1
    ):
        path = checkpoints / f"tcg12_{int(row.ecg_id)}.npz"

        if path.exists():
            action = "REUSED"
        else:
            process_record(row, path)
            processed += 1
            action = "SAVED"

        record_rows = summarize_record(path, row)
        rows.extend(record_rows)

        if i == 1 and not any(
            item["converged"] for item in record_rows
        ):
            raise RuntimeError(
                f"First ECG failed: {record_rows[0]['error']}"
            )

        elapsed = perf_counter() - start

        eta = (
            elapsed / processed * (len(cohort) - i)
            if processed else 0.0
        )

        print(
            f"{action} {i}/{len(cohort)} | "
            f"ECG {row.ecg_id} | "
            f"{row.label} | "
            f"{elapsed / 60:.2f} min | "
            f"ETA {eta / 60:.2f} min",
            flush=True,
        )

    data = pd.DataFrame(rows)

    data.to_csv(
        output / "individual_fits.csv",
        index=False,
    )

    quality = data.groupby("lead").agg(
        fits=("converged", "size"),
        converged=("converged", "sum"),
        exceptions=("error", lambda x: x.ne("").sum()),
        convergence_pct=("converged", lambda x: 100 * x.mean()),
    )

    valid = data[data.converged].copy()

    patient = valid.groupby(
        ["patient_id", "label", "lead"],
        as_index=False,
    )[
        ["rmse_uV", "nrmse_pct", "correlation"]
    ].median()

    patient.to_csv(
        output / "patient_quality.csv",
        index=False,
    )

    summary = patient.groupby("lead").agg(
        patients=("patient_id", "nunique"),
        median_rmse_uV=("rmse_uV", "median"),
        p95_rmse_uV=("rmse_uV", lambda x: x.quantile(0.95)),
        median_nrmse_pct=("nrmse_pct", "median"),
        median_correlation=("correlation", "median"),
    )

    summary = quality.join(summary).reindex(LEADS)

    summary.to_csv(output / "lead_quality.csv")

    print("\n=== TWELVE-LEAD QUALITY ===")
    print(summary.round(5).to_string())

    table = patient.pivot_table(
        index="label",
        columns="lead",
        values="rmse_uV",
        aggfunc="median",
    ).reindex(columns=LEADS)

    table.to_csv(output / "class_lead_rmse.csv")

    print("\n=== CLASS-SPECIFIC RMSE ===")
    print(table.round(5).to_string())

    reproduction = data[
        data.lead.isin(ORIGINAL)
    ].reproduction_delta_uV.dropna()

    print("\n=== ORIGINAL LEAD REPRODUCTION ===")
    print(f"Comparisons: {len(reproduction)}")
    print(f"Median difference: {reproduction.median():.8f} uV")
    print(f"Maximum difference: {reproduction.max():.8f} uV")
    print(
        "Within 0.01 uV:",
        f"{100 * (reproduction <= 0.01).mean():.3f}%",
    )

    failed = data[~data.converged]

    failed.to_csv(output / "failed_fits.csv", index=False)

    elapsed = perf_counter() - start

    print("\n=== FINAL SUMMARY ===")
    print(f"Total fits: {len(data):,}")
    print(f"Converged: {data.converged.sum():,}")
    print(f"Nonconverged: {len(failed):,}")
    print(f"Elapsed: {elapsed / 60:.2f} minutes")

    if len(failed):
        print("\n=== FAILURE TYPES ===")
        print(failed.error.value_counts().head(10).to_string())

    (output / "DONE.txt").write_text(
        f"Attempted fits: {len(data)}\n"
        f"Converged: {data.converged.sum()}\n"
        f"Nonconverged: {len(failed)}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"DONE | {output}")


def main():
    # Use an exclusive lock to prevent duplicate extraction runs.
    ROOT.mkdir(parents=True, exist_ok=True)

    with (ROOT / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("TCG-12 is already running.")

        run()


if __name__ == "__main__":
    main()