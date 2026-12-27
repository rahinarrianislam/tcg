"""Benchmark wearable ECG reconstruction methods."""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from scipy.signal import (
    butter,
    find_peaks,
    resample_poly,
    sosfiltfilt,
)

from sklearn.preprocessing import StandardScaler

from preprocessing.tcg_tensor import fit, model
from experiments.wearable.dataset_audit import DATA, OUTPUT, REQUIRED


FS = 500
WINDOW = 2500
SEEDS = (42, 43, 44)
CONDITIONS = (20, 10, 5, 0)

RUN = OUTPUT / "reconstruction_v1"

RECORDINGS = (
    "TRM107-RHC1",
    "TRM127-RHC1",
    "TRM170-RHC1",
    "TRM170-RHC2",
)

ACC = [
    "patch_ACC_lat",
    "patch_ACC_hf",
    "patch_ACC_dv",
]



def bandlimited(n, rng, low, high):
    x = rng.standard_normal(n)

    # second-order sections stabilize low-frequency filtering
    sos = butter(
        4,
        [low, high],
        btype="bandpass",
        fs=FS,
        output="sos",
    )

    return sosfiltfilt(sos, x)


def envelope(n, rng):
    t = np.arange(n) / FS
    e = np.zeros(n)

    for _ in range(3):
        f = rng.uniform(0.05, 0.5)

        e += rng.uniform(0.3, 1.0) * np.sin(
            2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)
        )

    e -= e.min()

    return e / (np.ptp(e) + 1e-8)


def artifact(clean, acc, rng, snr_db):
    n = len(clean)

    # mix motion axes with Sadia's evaluation procedure
    motion = acc @ rng.standard_normal(3)

    kernel = rng.standard_normal(int(rng.integers(8, 24)))
    kernel /= np.abs(kernel).sum() + 1e-8

    motion = np.convolve(motion, kernel, mode="same")

    sd = np.std(motion) + 1e-8

    motion = np.tanh(1.5 * motion / sd) * sd
    motion *= envelope(n, rng)
    motion /= np.std(motion) + 1e-8

    wander = bandlimited(n, rng, 0.05, 0.5)
    muscle = bandlimited(n, rng, 20, 120)

    independent = (
        rng.uniform(0.5, 1.0)
        * wander / (np.std(wander) + 1e-8)
        + rng.uniform(0.3, 0.8)
        * muscle / (np.std(muscle) + 1e-8)
    )

    noise = motion + rng.uniform(0.5, 1.2) * independent

    # scale noise variance to requested SNR
    scale = np.sqrt(
        (np.var(clean) + 1e-12)
        / (10 ** (snr_db / 10))
        / (np.var(noise) + 1e-12)
    )

    return noise * scale


def bandpass(x, low=0.5, high=40):
    sos = butter(
        2,
        [low, high],
        btype="bandpass",
        fs=fit.FS,
        output="sos",
    )

    return sosfiltfilt(sos, x)


def lowpass(x):
    sos = butter(
        2,
        40,
        btype="lowpass",
        fs=fit.FS,
        output="sos",
    )

    return sosfiltfilt(sos, x)



def adaptive_filter(x, acc):
    # eight delayed samples from each motion axis
    padded = np.pad(acc, ((7, 0), (0, 0)))

    windows = np.lib.stride_tricks.sliding_window_view(
        padded, 8, axis=0
    ).reshape(len(x), 24)

    weights = np.zeros(24)
    output = np.empty_like(x)

    for i, u in enumerate(windows):
        output[i] = x[i] - weights @ u

        weights += (
            0.02 * output[i] * u
            / (0.01 + u @ u)
        )

    return bandpass(output)



def detect_beat(x):
    qrs = np.abs(bandpass(x, 5, 20))

    if qrs.max() < 1e-8:
        return None

    peaks = find_peaks(
        qrs,
        distance=int(0.25 * fit.FS),
        prominence=0.25 * qrs.max(),
    )[0]

    peaks = peaks[
        (peaks >= fit.PRE)
        & (peaks + fit.POST <= len(x))
    ]

    if len(peaks) == 0:
        return None

    return int(peaks[np.argmin(np.abs(peaks - len(x) // 2))])



def rms(x):
    return np.sqrt(np.mean(x **2))


def min_rmse(pred, true, radius):
    # equal-length interior for every candidate shift
    stop = len(true) - 10

    return min(
        rms(pred[10 + j:stop + j] - true[10:stop])
        for j in range(-radius, radius + 1)
    )



def metrics(pred, true, noisy, filtered_true):
    error = pred - true

    near_qrs = (fit.T_AX >= -60) & (fit.T_AX < 80)
    later = (fit.T_AX >= 80) & (fit.T_AX < 350)

    variance = np.sum((true - true.mean()) ** 2)
    input_error = np.mean((noisy - true) ** 2)
    output_error = np.mean(error ** 2)

    return {
        "rmse_uV": 1000 * rms(error),

        "mae_uV": 1000 * np.mean(np.abs(error)),

        "effective_input_snr_db": (
            10 * np.log10(
                np.var(true) / np.var(noisy - true)
            )
            if np.var(noisy - true) > 1e-15
            and np.var(true) > 1e-15
            else np.nan
        ),

        "pearson_r": (
            np.corrcoef(pred, true)[0,1]
            if pred.std() > 0 and true.std() > 0
            else np.nan
        ),

        "r2": (
            1 - np.sum(error ** 2) / variance
            if variance > 1e-12 else np.nan
        ),

        "snr_gain_db": (
            10 * np.log10(
                input_error / max(output_error, 1e-15)
            )
            if input_error > 1e-15 else np.nan
        ),

        "near_qrs_uV": 1000 * rms(error[near_qrs]),

        "later_uV": 1000 * rms(error[later]),

        "filtered_reference_uV": (
            1000 * rms(pred - filtered_true)
        ),

        **{
            f"min_rmse_{k}_uV": (
                1000 * min_rmse(pred, true, k)
            )
            for k in (0, 1, 2, 5, 10)
        },
    }



def process_window(clean, acc, recording, start, seed, snr):
    patient = recording.split("-")[0]

    patient_number = int(patient[3:])
    recording_number = int(recording.split("RHC")[1])

    rng = np.random.default_rng([
        seed, patient_number, recording_number, start
    ])

    if snr is None:
        corrupted = clean.copy()
    else:
        corrupted = clean + artifact(clean, acc, rng, snr)

    # match 360 Hz TCG time axis
    x = resample_poly(corrupted, 18, 25)
    reference = resample_poly(clean, 18, 25)
    motion = resample_poly(acc, 18, 25, axis=0)

    peak = detect_beat(x)

    info = {
        "patient": patient,
        "recording": recording,
        "start": start,
        "seed": seed,
        "condition": "clean" if snr is None else f"{snr}dB",
    }

    if peak is None:
        return [{
            **info,
            "method": "detection_failure",
            "converged": False,
        }]

    # use identical beat boundaries for all methods
    window = slice(peak - fit.PRE, peak + fit.POST)

    true = reference[window]
    noisy = x[window]
    filtered_true = bandpass(reference)[window]

    bp = bandpass(x)

    methods = {
        "noisy": noisy,
        "lowpass": lowpass(x)[window],
        "bandpass": bp[window],
        "nlms": adaptive_filter(x, motion)[window],
        "shifted_nlms": adaptive_filter(
            x, np.roll(motion, len(motion) // 2, axis=0)
        )[window],
    }

    rows = []

    for name, pred in methods.items():
        rows.append({
            **info,
            "method": name,
            "peak": peak,
            "converged": True,
            **metrics(pred, true, noisy, filtered_true),
        })

    for name, beat in [
        ("tcg", noisy),
        ("bandpass_tcg", bp[window]),
    ]:
        try:
            result = model.fit_10cdf_beat(beat)
            pred = result["fitted_mV"]

            success = (
                bool(result["converged"])
                and np.isfinite(pred).all()
            )

            row = {
                **info,
                "method": name,
                "peak": peak,
                "converged": success,
            }

            if success:
                row.update(
                    metrics(pred, true, noisy, filtered_true)
                )

            rows.append(row)

        except (ValueError, RuntimeError, FloatingPointError) as exc:
            rows.append({
                **info,
                "method": name,
                "peak": peak,
                "converged": False,
                "error": str(exc),
            })

    return rows



def main():
    assert fit.FS == 360
    assert fit.PRE + fit.POST == 288

    RUN.mkdir(parents=True, exist_ok=True)

    paths = list(DATA.rglob("TRM*.csv"))

    assert len(paths) == len({p.stem for p in paths})

    files = {p.stem: p for p in paths}

    missing = set(RECORDINGS) - files.keys()

    if missing:
        raise FileNotFoundError(
            f"Missing test recordings: {sorted(missing)}"
        )

    conditions = [(42, None)] + [
        (seed, snr)
        for snr in CONDITIONS
        for seed in SEEDS
    ]

    started = time.monotonic()

    for recording in RECORDINGS:
        d = pd.read_csv(
            files[recording],
            usecols=REQUIRED
        )

        dt = np.diff(d["time_s"].to_numpy(float))

        if not np.allclose(dt, 0.002, atol=1e-7):
            raise ValueError(
                f"Irregular sampling in {recording}"
            )

        clean = d["ECG_lead_I"].to_numpy(float)
        acc = d[ACC].to_numpy(float)

        if not np.isfinite(acc).all():
            raise ValueError(
                f"Invalid accelerometer values in {recording}."
            )

        # match Sadia's offline accelerometer normalization
        acc = StandardScaler().fit_transform(acc)

        starts = list(range(0, len(d) - WINDOW + 1, WINDOW))

        for seed, snr in conditions:
            condition = "clean" if snr is None else f"{snr}dB"

            print(
                f"\n{recording} | {condition} | seed {seed}",
                flush=True
            )

            # save every 25 windows for automatic resumption
            for first in range(0, len(starts), 25):
                batch = starts[first:first + 25]

                target = RUN / (
                    f"{recording}_{condition}_"
                    f"seed{seed}_{first:05d}.csv"
                )

                if target.exists():
                    continue

                rows = []

                for start in batch:
                    sl = slice(start, start + WINDOW)

                    if not np.isfinite(clean[sl]).all():
                        rows.append({
                            "patient": recording.split("-")[0],
                            "recording": recording,
                            "start": start,
                            "seed": seed,
                            "condition": condition,
                            "method": "invalid_reference",
                            "converged": False
                        })
                        continue

                    rows.extend(
                        process_window(
                            clean[sl],
                            acc[sl],
                            recording,
                            start,
                            seed,
                            snr,
                        )
                    )

                temporary = target.with_suffix(".tmp")

                pd.DataFrame(rows).to_csv(
                    temporary, index=False
                )

                temporary.replace(target)

                elapsed = (time.monotonic() - started) / 60

                print(
                    f"Saved {first + len(batch)}/{len(starts)} "
                    f"| {elapsed:.1f} min elapsed",
                    flush=True,
                )

    print(f"\nDONE | Results saved in {RUN}")



if __name__ == "__main__":
    main()