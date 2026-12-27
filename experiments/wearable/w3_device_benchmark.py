"""Benchmark TCG reconstruction across simulator ECG devices."""

import fcntl
import re

from datetime import datetime
from math import gcd
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from scipy.signal import resample_poly, iirnotch, butter, filtfilt
from wfdb.processing import xqrs_detect

from preprocessing.watch_devices import inventory, load_record
from experiments.optimization import full_extraction_timing as timing

ROOT = Path("results/w3_device_benchmark_v1")
FS = 360
PRE = timing.e.fit.PRE
POST = timing.e.fit.POST


def preprocess(x, fs):
    """Apply the established TCG sampling and filtering pipeline."""

    divisor = gcd(int(fs), FS)

    y = resample_poly(
        x, FS // divisor, int(fs) // divisor
    )

    b, a = iirnotch(50, 30, FS)
    y = filtfilt(b, a, y)

    b, a = butter(
        1, [0.5, 45],
        fs=FS, btype="bandpass"
    )

    return filtfilt(b, a, y)


def describe_condition(condition):
    """Extract simulator settings from recording names."""

    stem = Path(condition).name
    name, repeat = stem.rsplit("_", 1)

    rate = amplitude = st = np.nan

    if re.fullmatch(r"f\d+", name):
        rate = float(name[1:])

    elif re.fullmatch(r"amp\d+", name):
        amplitude = float(name[3:])

    elif re.fullmatch(r"st-[pm]\d+", name):
        sign = 1 if name[3] == "p" else -1
        st = sign * float(name[4:]) * 100

    return name, int(repeat), rate, amplitude, st


def evaluate(path):
    """Quantify acquisition, detection and reconstruction fidelity."""

    record = load_record(path)

    x = record["signal_mV"]
    fs = record["fs"]

    name, repeat, rate, amplitude, st = describe_condition(
        record["condition"]
    )

    # Record native-sampling characteristics before TCG preprocessing.
    row = {
        "device": record["device"],
        "test": record["test"],
        "condition": record["condition"],
        "setting": name,
        "repeat": repeat,
        "expected_bpm": rate,
        "expected_amplitude_uV": amplitude,
        "expected_ST_uV": st,
        "native_fs": fs,
        "duration_s": record["duration_s"],
        "native_range_uV": np.ptp(x) * 1000,
        "native_robust_range_uV": (
            np.percentile(x, 99.5) - np.percentile(x, .5)
        ) * 1000,
        "trimmed": record["trimmed"],
        "attempted": 0,
        "converged": 0,
        "fallbacks": 0,
        "status": "pending",
    }

    # Square waves characterize instrument response separately.
    if record["test"] == "sqr-2hz":
        row["status"] = "square_wave"
        return row, []

    y = preprocess(x, fs)

    peaks = np.asarray(
        xqrs_detect(sig=y, fs=FS, verbose=False),
        dtype=int,
    )

    row["detected_peaks"] = len(peaks)

    if len(peaks) >= 2:
        bpm = 60 * FS / np.median(np.diff(peaks))
        row["detected_bpm"] = bpm

        if np.isfinite(rate):
            row["absolute_bpm_error"] = abs(bpm - rate)

    # Retain complete beat windows with the historical QRS alignment.
    peaks = peaks[
        (peaks >= PRE)
        & (peaks + POST <= len(y))
    ]

    row["complete_peaks"] = len(peaks)

    if not len(peaks):
        row["status"] = "no_complete_peaks"
        return row, []

    # Sample at most five evenly spaced beats per recording.
    selection = np.unique(
        np.linspace(
            0, len(peaks) - 1,
            min(5, len(peaks)),
        ).round().astype(int)
    )

    beats = []

    for index in selection:
        peak = peaks[index]
        beat = y[peak - PRE:peak + POST]

        started = perf_counter()

        result, reason = timing.attempt(beat, "A2")

        fallback = result is None

        if fallback:
            result, fallback_reason = timing.attempt(beat, "base")

            if result is None:
                reason = f"{reason}/{fallback_reason}"

        elapsed = 1000 * (perf_counter() - started)

        row["attempted"] += 1
        row["fallbacks"] += int(fallback)

        entry = {
            "device": record["device"],
            "condition": record["condition"],
            "test": record["test"],
            "setting": name,
            "repeat": repeat,
            "peak_sample": int(peak),
            "fallback": fallback,
            "elapsed_ms": elapsed,
            "converged": result is not None,
            "failure_reason": reason,
        }

        if result is not None:
            fitted = np.asarray(result["fitted_mV"])
            error = fitted - beat

            row["converged"] += 1

            # Measure distortion relative to the filtered device waveform.
            variance = np.mean((beat - beat.mean()) ** 2)
            mse = np.mean(error ** 2)

            entry.update({
                "rmse_uV": 1000 * np.sqrt(mse),
                "prdn_pct": 100 * np.sqrt(
                    mse / max(variance, 1e-20)
                ),
                "snr_dB": 10 * np.log10(
                    max(variance, 1e-20) / max(mse, 1e-20)
                ),
                "correlation": (
                    np.corrcoef(beat, fitted)[0, 1]
                    if np.std(beat) > 0 and np.std(fitted) > 0
                    else np.nan
                ),
                "measured_range_uV": np.ptp(beat) * 1000,
                "reconstructed_range_uV": np.ptp(fitted) * 1000,
                "range_error_uV": (
                    np.ptp(fitted) - np.ptp(beat)
                ) * 1000,
            })

        beats.append(entry)

    row["status"] = (
        "complete" if row["attempted"] == row["converged"]
        else "partial" if row["converged"] else "failed"
    )

    return row, beats


def main():
    """Evaluate all matched wearable and clinical reference recordings."""

    start = perf_counter()

    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / ".lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    out = ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir()

    files = inventory()

    assert len(files) == 900
    assert timing.e.fit.FS == FS

    print("=== W3 MULTI-DEVICE TCG BENCHMARK ===")
    print("Recordings:", len(files))
    print("Output:", out)

    rows = []
    beats = []
    failures = []

    for i, path in enumerate(files, 1):
        try:
            record, fitted = evaluate(path)
            rows.append(record)
            beats.extend(fitted)

        except Exception as exc:
            failures.append({
                "path": str(path),
                "error": type(exc).__name__,
                "message": str(exc),
            })

            if len(failures) <= 5:
                print("FAILED |", failures[-1])

        # Save intermediate aggregate tables for crash recovery.
        if i % 50 == 0 or i == len(files):
            pd.DataFrame(rows).to_csv(
                out / "recordings.csv", index=False
            )

            pd.DataFrame(beats).to_csv(
                out / "beats.csv", index=False
            )

            pd.DataFrame(failures).to_csv(
                out / "failures.csv", index=False
            )

            elapsed = (perf_counter() - start) / 60

            print(
                f"Processed {i}/{len(files)} | "
                f"{elapsed:.2f} min | "
                f"ETA {elapsed * (len(files)-i)/i:.2f} min"
            )

    d = pd.DataFrame(rows)
    b = pd.DataFrame(beats)

    if d.empty or b.empty:
        raise RuntimeError("No usable reconstruction results.")

    print("\n=== RECORDING STATUS ===")
    print(pd.crosstab(d.device, d.status).to_string())

    print("\n=== FITTING PERFORMANCE ===")

    fitting = d.groupby("device").agg(
        recordings=("condition", "size"),
        attempted=("attempted", "sum"),
        converged=("converged", "sum"),
        fallbacks=("fallbacks", "sum"),
    )

    fitting["convergence_pct"] = (
        100 * fitting.converged / fitting.attempted
    )

    print(fitting.round(5).to_string())

    fitting.to_csv(out / "fitting_summary.csv")

    valid = b[b.converged].copy()

    if valid.empty:
        raise RuntimeError("All fits failed.")

    # Give each recording equal weight in device-level summaries.
    per_record = valid.groupby(
        ["device", "condition", "test", "setting", "repeat"],
        as_index=False,
    ).agg(
        rmse_uV=("rmse_uV", "median"),
        prdn_pct=("prdn_pct", "median"),
        snr_dB=("snr_dB", "median"),
        correlation=("correlation", "median"),
        range_error_uV=("range_error_uV", "median"),
        elapsed_ms=("elapsed_ms", "median"),
    )

    per_record.to_csv(out / "record_metrics.csv", index=False)

    quality = per_record.groupby("device").agg(
        usable_recordings=("condition", "size"),
        median_rmse_uV=("rmse_uV", "median"),
        p95_rmse_uV=("rmse_uV", lambda x: x.quantile(.95)),
        median_PRDN_pct=("prdn_pct", "median"),
        median_SNR_dB=("snr_dB", "median"),
        median_correlation=("correlation", "median"),
        median_fit_ms=("elapsed_ms", "median"),
    )

    print("\n=== RECONSTRUCTION QUALITY ===")
    print(quality.round(5).to_string())

    quality.to_csv(out / "device_summary.csv")

    print("\n=== HEART RATE DETECTION ===")

    rate = d[d.test == "freq_test"].copy()

    if "absolute_bpm_error" in rate:
        rate["within_5_bpm"] = rate.absolute_bpm_error.le(5)

        rates = rate.groupby("device").agg(
            recordings=("condition", "size"),
            valid_rates=("absolute_bpm_error", "count"),
            median_error_bpm=("absolute_bpm_error", "median"),
            maximum_error_bpm=("absolute_bpm_error", "max"),
            within_5_bpm=("within_5_bpm", "mean"),
        )

        print(rates.round(5).to_string())

        rates.to_csv(out / "heart_rate_summary.csv")

        rate_table = rate.pivot_table(
            index="expected_bpm",
            columns="device",
            values="detected_bpm",
            aggfunc="median",
        )

        print("\n=== EXPECTED VERSUS DETECTED BPM ===")
        print(rate_table.round(2).to_string())

        rate_table.to_csv(out / "rate_response.csv")

    # Estimate variability across repeated simulator trials.
    repeatability = per_record.groupby(
        ["device", "test", "setting"]
    ).agg(
        repetitions=("rmse_uV", "size"),
        mean_rmse_uV=("rmse_uV", "mean"),
        sd_rmse_uV=("rmse_uV", "std"),
    ).reset_index()

    repeatability.to_csv(out / "repeatability.csv", index=False)

    print("\n=== FINAL VERIFICATION ===")
    print("Recordings processed:", len(d))
    print("Exceptions:", len(failures))
    print("Fit attempts:", len(b))
    print("Successful fits:", len(valid))

    elapsed = (perf_counter() - start) / 60

    print(f"Elapsed: {elapsed:.2f} minutes")
    print("Original recordings unchanged.")

    if failures:
        raise RuntimeError(
            "Review failed recordings before declaring completion."
        )

    (out / "DONE.txt").write_text(
        f"Recordings: {len(d)}\n"
        f"Fits: {len(b)}\n"
        f"Successful fits: {len(valid)}\n"
    )

    print("DONE |", out)


if __name__ == "__main__":
    main()
