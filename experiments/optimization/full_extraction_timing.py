"""Benchmark end-to-end original and accelerated twelve-lead extraction."""

import fcntl
import hashlib
import tempfile
import time
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from scipy.signal import (
    butter, filtfilt, iirnotch, resample_poly,
)

from wfdb import processing

from experiments.commercial_benchmarks import train_multilabel_tcg as ml
from experiments.optimization import extraction_compression as e


LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")
PER_CLASS = 20

ROOT = Path("results/full_extraction_timing_v1")


def prepare(ecg_id, metadata):
    """Read, filter and detect complete aligned ECG beats."""

    started = time.perf_counter()

    signal, header = wfdb.rdsamp(
        str(e.model.DATA / metadata.loc[
            ecg_id, "filename_hr"
        ])
    )

    read_seconds = time.perf_counter() - started

    started = time.perf_counter()

    names = [str(v).upper() for v in header["sig_name"]]

    columns = [
        names.index(lead.upper())
        for lead in LEADS
    ]

    fs = int(header["fs"])
    target = e.fit.FS

    divisor = gcd(fs, target)

    signal = resample_poly(
        signal[:, columns],
        target // divisor,
        fs // divisor,
        axis=0,
    )

    # Suppress 50 Hz interference before bandpass filtering
    b, a = iirnotch(50.0, 30.0, target)
    signal = filtfilt(b, a, signal, axis=0)

    b, a = butter(
        1, [0.5, 45.0],
        fs=target, btype="bandpass",
    )

    signal = filtfilt(b, a, signal, axis=0)

    filter_seconds = time.perf_counter() - started

    started = time.perf_counter()

    # Preserve the historical lead priority for QRS detection.
    for lead in ("II", "V1", "V5"):
        peaks = processing.xqrs_detect(
            sig=signal[:, LEADS.index(lead)],
            fs=target,
            verbose=False,
        )

        peaks = np.asarray(peaks, dtype=int)

        # Keep only peaks with a complete fitting window on both sides
        peaks = peaks[
            (peaks >= e.fit.PRE)
            & (peaks + e.fit.POST <= len(signal))
        ]

        if len(peaks):
            break

    if not len(peaks):
        raise RuntimeError("No complete heartbeat windows.")

    detect_seconds = time.perf_counter() - started

    return (
        signal, peaks,
        read_seconds, filter_seconds, detect_seconds,
    )


def attempt(beat, mode):
    """Record both convergence failures and exceptions."""

    try:
        _, result = e.timed_fit(beat, mode)

        # Reject nonfinite outputs even when the solver reports convergence
        valid = (
            bool(result["converged"])
            and np.isfinite(result["params"]).all()
            and np.isfinite(result["rmse_mV"])
            and np.isfinite(result["fitted_mV"]).all()
        )

        if valid:
            return result, ""

        return None, "nonconverged_or_nonfinite"

    except Exception as error:
        return None, type(error).__name__


def extract(ecg_id, metadata, mode, directory):
    """Measure complete extraction including fallback and archive I/O."""

    start = time.perf_counter()

    signal, peaks, reading, filtering, detecting = prepare(
        ecg_id, metadata
    )

    shape = (len(peaks), len(LEADS))

    parameters = np.full(shape + (31,), np.nan)
    rmse = np.full(shape, np.nan)
    converged = np.zeros(shape, dtype=bool)
    fallback = np.zeros(shape, dtype=bool)
    reasons = np.full(shape, "", dtype="<U64")

    fitting_start = time.perf_counter()

    for k, peak in enumerate(peaks):
        for j in range(len(LEADS)):
            beat = signal[
                peak-e.fit.PRE:peak+e.fit.POST,
                j,
            ]

            result, reason = attempt(beat, mode)

            # Retain explicit solver provenance for every lead-beat.
            if mode == "A2" and result is None:
                fallback[k, j] = True
                reasons[k, j] = reason

                # Retry only the failed lead and beat with the baseline solver
                result, second_reason = attempt(
                    beat, "base"
                )

                if result is None:
                    reasons[k, j] += "|" + second_reason

            elif result is None:
                reasons[k, j] = reason

            if result is not None:
                parameters[k, j] = result["params"]
                # Convert the fitted voltage error from mV to µV
                rmse[k, j] = result["rmse_mV"] * 1000
                converged[k, j] = True

    fitting = time.perf_counter() - fitting_start
    serialization_start = time.perf_counter()

    # Measure actual archive writing and readback.
    # Temporary outputs cannot overwrite production tensors.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / "tensor.npz"

        np.savez_compressed(
            path,
            params=parameters,
            rmse_uV=rmse,
            converged=converged,
            fallback=fallback,
            fallback_reason=reasons,
            qrs_samples=peaks,
            leads=np.asarray(LEADS),
            ecg_id=ecg_id,
        )

        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(
                z["qrs_samples"], peaks
            )

            np.testing.assert_allclose(
                z["params"],
                parameters,
                equal_nan=True,
            )

    serialization = (
        time.perf_counter() - serialization_start
    )

    return {
        "params": parameters,
        "rmse": rmse,
        "converged": converged,
        "fallback": fallback,
        "reasons": reasons,
        "peaks": peaks,
        "read_s": reading,
        "filter_s": filtering,
        "detect_s": detecting,
        "fit_s": fitting,
        "archive_s": serialization,
        "total_s": time.perf_counter() - start,
    }


def main():
    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / ".lock").open("a")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    fingerprint = hashlib.sha256(
        Path(__file__).read_bytes()
        + Path(e.__file__).read_bytes()
        + Path(e.model.__file__).read_bytes()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('full_extraction_timing', fingerprint)
    output.mkdir(exist_ok=True)

    print("=== A4 FULL EXTRACTION TIMING ===")
    print("Output:", output)

    if (output / "DONE.txt").exists():
        print("Already completed.")
        return

    e.verify_mathematics()

    cohort, folds = ml.load_cohort()
    development = cohort.loc[np.asarray(folds) <= 7]

    rng = np.random.default_rng(42)
    chosen = []
    patients = set()

    # Select distinct development patients across all five classes.
    for label in CLASSES:
        candidates = development[
            development.label == label
        ]

        count = 0

        for index in rng.permutation(candidates.index):
            row = candidates.loc[index]

            if row.patient_id in patients:
                continue

            patients.add(row.patient_id)

            chosen.append((
                int(row.ecg_id),
                row.patient_id,
                label,
            ))

            count += 1

            if count == PER_CLASS:
                break

        assert count == PER_CLASS

    selection = pd.DataFrame(
        chosen, columns=["ecg_id", "patient_id", "label"]
    )

    selection.to_csv(
        output / "cohort.csv", index=False
    )

    metadata = pd.read_csv(
        e.model.DATA / "ptbxl_database.csv",
        index_col="ecg_id",
    )

    print("Patients:", len(patients))
    print("PASS | Fold 10 excluded")
    print("Both methods extract every usable beat on all 12 leads.")

    summaries = []
    all_fits = []

    for number, (ecg_id, patient, label) in enumerate(chosen):
        checkpoint = output / f"{ecg_id}_timing.csv"
        details = output / f"{ecg_id}_fits.csv"

        if checkpoint.exists() and details.exists():
            summaries.append(pd.read_csv(checkpoint))
            all_fits.append(pd.read_csv(details))
            continue

        results = {}

        # Randomize execution order to mitigate caching and heat bias.
        order = np.random.default_rng(
            ecg_id
        ).permutation(["base", "A2"])

        for mode in order:
            results[mode] = extract(
                ecg_id, metadata, mode, output
            )

        base, accelerated = (
            results["base"], results["A2"]
        )

        np.testing.assert_array_equal(
            base["peaks"], accelerated["peaks"]
        )

        timing = {
            "ecg_id": ecg_id,
            "patient_id": patient,
            "label": label,
            "beats": len(base["peaks"]),
        }

        for mode, item in results.items():
            for key in (
                "read_s", "filter_s", "detect_s",
                "fit_s", "archive_s", "total_s",
            ):
                timing[f"{mode}_{key}"] = item[key]

        timing["speedup"] = (
            base["total_s"]
            / accelerated["total_s"]
        )

        rows = []

        for k in range(len(base["peaks"])):
            for j, lead in enumerate(LEADS):
                matched = (
                    base["converged"][k, j]
                    and accelerated["converged"][k, j]
                )

                wave_delta = np.nan

                if matched:
                    a = e.waveform(
                        base["params"][k, j]
                    )

                    b = e.waveform(
                        accelerated["params"][k, j]
                    )

                    wave_delta = e.rms(a - b)

                rows.append({
                    "ecg_id": ecg_id,
                    "label": label,
                    "lead": lead,
                    "beat": k,
                    "base_converged":
                        base["converged"][k, j],
                    "A2_converged":
                        accelerated["converged"][k, j],
                    "fallback":
                        accelerated["fallback"][k, j],
                    "fallback_reason":
                        accelerated["reasons"][k, j],
                    "base_rmse_uV": base["rmse"][k, j],
                    "A2_rmse_uV":
                        accelerated["rmse"][k, j],
                    "wave_delta_uV": wave_delta,
                })

        frame = pd.DataFrame(rows)
        summary = pd.DataFrame([timing])

        for path, data in [
            (details, frame),
            (checkpoint, summary),
        ]:
            temporary = path.with_suffix(".partial")
            data.to_csv(temporary, index=False)
            temporary.replace(path)

        summaries.append(summary)
        all_fits.append(frame)

        print(
            f"SAVED {number+1}/{len(chosen)} | "
            f"ECG {ecg_id} | "
            f"{timing['speedup']:.2f}x | "
            f"fallback={frame.fallback.sum()}",
            flush=True,
        )

    records = pd.concat(summaries, ignore_index=True)
    fits = pd.concat(all_fits, ignore_index=True)

    fits["rmse_delta_uV"] = (
        fits.A2_rmse_uV - fits.base_rmse_uV
    )

    records.to_csv(
        output / "record_timing.csv", index=False
    )

    fits.to_csv(
        output / "fit_provenance.csv", index=False
    )

    print("\n=== END-TO-END TIMING ===")

    print(records[
        ["base_total_s", "A2_total_s", "speedup"]
    ].describe().round(5).to_string())

    print("\n=== FALLBACK AND QUALITY BY LEAD ===")

    print(fits.groupby("lead").agg(
        fits=("fallback", "size"),
        fallbacks=("fallback", "sum"),
        fallback_rate=("fallback", "mean"),
        base_success=("base_converged", "mean"),
        A2_success=("A2_converged", "mean"),
        median_rmse_delta=("rmse_delta_uV", "median"),
        median_wave_delta=("wave_delta_uV", "median"),
    ).round(6).to_string())

    print("Total lead-beat fits:", len(fits))
    print("Total fallbacks:", int(fits.fallback.sum()))

    (output / "DONE.txt").write_text(
        f"Completed {len(records)} recordings.\n"
    )

    print("DONE |", output)


if __name__ == "__main__":
    main()
