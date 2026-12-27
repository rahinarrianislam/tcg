"""Compare synchronized smartwatch and clinical lead-I ECGs."""

import fcntl
import time
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from scipy.signal import (
    butter,
    sosfiltfilt,
    resample_poly,
    find_peaks,
)


DATA = (
    Path.home()
    / "tcg-data/physionet"
    / "smartwatch-and-12-lead-ecg/1.0.0"
)

OUT = Path("results/simultaneous_watch_v1")
OUT.mkdir(parents=True, exist_ok=True)

FS = 128
BOOTSTRAPS = 10000

FILTER = butter(
    4, [0.5, 40],
    btype="bandpass",
    fs=FS,
    output="sos",
)


def wait_for_dataset():
    # Wait for the independent acquisition process.
    started = time.monotonic()

    while not (DATA / "VERIFIED.txt").exists():
        if time.monotonic() - started > 21600:
            raise TimeoutError(
                "Acquisition not verified after six hours."
            )

        print(
            "WAITING | PhysioNet acquisition",
            flush=True,
        )
        time.sleep(60)


def read_lead(participant, name):
    path = DATA / participant / name

    header = wfdb.rdheader(str(path))

    names = [
        s.strip().upper().replace("LEAD ", "")
        for s in header.sig_name
    ]

    channel = names.index("I")

    record = wfdb.rdrecord(
        str(path),
        channels=[channel],
        physical=True,
    )

    if record.units[0].lower() != "mv":
        raise ValueError(f"Unexpected units: {record.units}")

    signal = record.p_signal[:, 0].astype(float)

    if not np.isfinite(signal).all():
        raise ValueError(f"Nonfinite signal: {name}")

    return signal, float(record.fs)


def calculate(reference, watch):
    # Apply an identical shared-band filter without z-scoring.
    x = sosfiltfilt(FILTER, reference)
    y = sosfiltfilt(FILTER, watch)

    # Exclude edge transients from the comparison.
    x = x[FS:-FS]
    y = y[FS:-FS]

    if len(x) != len(y) or len(x) < 10*FS:
        raise ValueError("Invalid common signal duration.")

    if min(np.std(x), np.std(y)) < 1e-9:
        raise ValueError("Constant signal.")

    residual = y-x

    rmse = np.sqrt(np.mean(residual**2))
    power = np.mean(x**2)

    # Evaluate QRS-region morphology using reference-only anchors.
    energy = np.convolve(
        np.gradient(x)**2,
        np.ones(10)/10,
        mode="same",
    )

    peaks, _ = find_peaks(
        energy,
        distance=int(0.30*FS),
        prominence=max(
            np.percentile(energy, 90)*0.6,
            1e-10,
        ),
    )

    peaks = peaks[
        (peaks > 20) & (peaks < len(x)-20)
    ]

    qrs_error = []
    amplitudes = []

    for peak in peaks:
        a = x[peak-12:peak+13]
        b = y[peak-12:peak+13]

        qrs_error.append(
            1000*np.sqrt(np.mean((a-b)**2))
        )

        amplitudes.append(
            1000*abs(np.ptp(a)-np.ptp(b))
        )

    return {
        "correlation": np.corrcoef(x, y)[0, 1],
        "rmse_uV": 1000*rmse,
        "mae_uV": 1000*np.mean(np.abs(residual)),
        "PRDN_pct": (
            100*np.linalg.norm(residual)
            / np.linalg.norm(x-x.mean())
        ),
        "agreement_snr_db": (
            10*np.log10(power/max(rmse**2, 1e-20))
        ),
        "voltage_ratio": np.std(y)/np.std(x),
        "qrs_region_rmse_uV": (
            np.median(qrs_error) if qrs_error else np.nan
        ),
        "qrs_amplitude_error_uV": (
            np.median(amplitudes) if amplitudes else np.nan
        ),
        "reference_peak_candidates": len(peaks),
    }


def bootstrap(data):
    metrics = [
        "correlation",
        "rmse_uV",
        "mae_uV",
        "PRDN_pct",
        "agreement_snr_db",
        "voltage_ratio",
        "qrs_region_rmse_uV",
        "qrs_amplitude_error_uV",
    ]

    # Give each participant equal weight.
    participant = data.groupby(
        ["participant", "condition"]
    )[metrics].median()

    participant.to_csv(OUT / "participant_metrics.csv")

    rng = np.random.default_rng(42)
    rows = []

    for condition in data.condition.unique():
        group = participant.xs(
            condition, level="condition"
        )

        ix = rng.integers(
            0, len(group),
            size=(BOOTSTRAPS, len(group)),
        )

        for metric in metrics:
            values = group[metric].to_numpy()

            draws = np.nanmean(
                values[ix], axis=1
            )

            low, high = np.nanpercentile(
                draws, [2.5, 97.5]
            )

            rows.append({
                "condition": condition,
                "metric": metric,
                "participants": np.isfinite(values).sum(),
                "estimate": np.nanmean(values),
                "lower_95": low,
                "upper_95": high,
            })

    # Paired post-exercise minus pre-exercise comparisons.
    pre = participant.xs(
        "pre_exercise", level="condition"
    )

    post = participant.xs(
        "post_exercise", level="condition"
    )

    shared = pre.index.intersection(post.index)
    delta = post.loc[shared] - pre.loc[shared]

    if len(shared) > 1:
        ix = rng.integers(
            0, len(shared),
            size=(BOOTSTRAPS, len(shared)),
        )

        for metric in metrics:
            values = delta[metric].to_numpy()
            draws = np.nanmean(values[ix], axis=1)

            low, high = np.nanpercentile(
                draws, [2.5, 97.5]
            )

            rows.append({
                "condition": "post_minus_pre",
                "metric": metric,
                "participants": np.isfinite(values).sum(),
                "estimate": np.nanmean(values),
                "lower_95": low,
                "upper_95": high,
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUT / "participant_bootstrap.csv",
        index=False,
    )

    print("\n=== PARTICIPANT BOOTSTRAP ===")
    print(result.round(5).to_string(index=False))


def main():
    lock = (OUT / ".lock").open("a")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    print("=== W1 SIMULTANEOUS WATCH VALIDATION ===")
    wait_for_dataset()

    start = time.perf_counter()

    records = (DATA / "RECORDS").read_text().splitlines()
    assert len(records) == 711

    for record in records:
        for extension in (".hea", ".dat"):
            if not (DATA / (record+extension)).is_file():
                raise FileNotFoundError(record+extension)

    data = pd.read_csv(DATA / "alignment.csv")

    assert len(data) == 647
    assert data.watch_record.is_unique

    reliable = data[
        data.alignment_reliable.astype(str)
        .str.lower().eq("true")
    ].copy()

    assert len(reliable) == 601
    assert reliable.participant.nunique() == 32

    print("PASS | Complete release inventory")
    print("Participants:", reliable.participant.nunique())
    print("Reliable windows:", len(reliable))
    print("Excluded windows:", len(data)-len(reliable))

    print(reliable.groupby("condition").size())

    rows = []
    failures = []

    for (pid, refname), group in reliable.groupby(
        ["participant", "reference_record"]
    ):
        reference, fs = read_lead(pid, refname)
        assert fs == 500

        for row in group.itertuples():
            try:
                watch, fs_watch = read_lead(
                    pid, row.watch_record
                )

                assert fs_watch == 128

                # Use the authors' released alignment directly.
                begin = int(row.offset_sample_500hz)
                n = round(len(watch)*500/128)

                left = max(begin, 0)
                right = min(begin+n, len(reference))

                if right <= left:
                    raise ValueError("No temporal overlap")

                segment = reference[left:right]

                # Anti-alias before matching the watch sampling rate.
                x = resample_poly(segment, 32, 125)

                shift = round((left-begin)*128/500)

                y = watch[shift:shift+len(x)]

                length = min(len(x), len(y))

                metrics = calculate(
                    x[:length], y[:length]
                )

                rows.append({
                    "participant": pid,
                    "condition": row.condition,
                    "watch_record": row.watch_record,
                    "reference_record": refname,
                    **metrics,
                })

            except Exception as exc:
                failures.append({
                    "participant": pid,
                    "watch_record": row.watch_record,
                    "exception": type(exc).__name__,
                    "message": str(exc),
                })

        print(
            f"PROGRESS | {pid} | {len(rows)}/601 "
            f"| failures={len(failures)}",
            flush=True,
        )

    result = pd.DataFrame(rows)

    result.to_csv(
        OUT / "window_metrics.csv", index=False
    )

    pd.DataFrame(
        failures,
        columns=[
            "participant", "watch_record",
            "exception", "message",
        ],
    ).to_csv(OUT / "failures.csv", index=False)

    if result.empty:
        raise RuntimeError(
            "No usable windows. Inspect failures.csv."
        )

    print("\n=== WINDOW MEDIANS ===")
    print(
        result.groupby("condition")
        .median(numeric_only=True)
        .round(5).to_string()
    )

    bootstrap(result)

    print("\n=== FINAL VERIFICATION ===")
    print("Successful windows:", len(result))
    print("Failures:", len(failures))
    print("Participants:", result.participant.nunique())

    if failures:
        raise RuntimeError(
            "Partial results saved. Review failures.csv."
        )

    elapsed = (time.perf_counter()-start)/60

    (OUT / "DONE.txt").write_text(
        f"Windows: {len(result)}\n"
        f"Elapsed minutes: {elapsed:.3f}\n"
    )

    print(f"Elapsed: {elapsed:.2f} minutes")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()