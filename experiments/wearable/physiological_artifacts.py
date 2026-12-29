"""Investigate physiological artifacts in wearable recordings."""

from pathlib import Path
from time import monotonic
from hashlib import sha256

import fcntl
import json
import os

import numpy as np
import pandas as pd
import wfdb

from scipy.signal import resample_poly
from sklearn.preprocessing import StandardScaler

from experiments.wearable import reconstruction_benchmark as w
from experiments.robustness import nstdb_reconstruction as n


ROOT = Path("results/wearable_physiological_v1")

LEVELS = (20, 10, 5, 0, -6)

ARTIFACTS = (
    "bw",
    "ma",
    "em",
    "mixed",
    "imu",
)

METHODS = (
    "noisy",
    "bandpass",
    "nlms",
    "shifted_nlms",
    "bandpass_tcg",
    "nlms_tcg",
    "shifted_nlms_tcg",
)

WINDOWS_PER_RECORD = 16
SEED = 42

FS = 360
WINDOW = 2500

T = np.arange(-90, 198) / FS

QRS = (T >= -0.060) & (T < 0.080)
LATE = (T >= 0.080) & (T < 0.350)

CONDITIONS = [("clean", None)] + [
    (artifact, snr)
    for artifact in ARTIFACTS
    for snr in LEVELS
]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = sha256()

    with Path(path).open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def standardize(x):
    x = np.asarray(x, dtype=np.float64)

    require(
        np.isfinite(x).all(),
        "Nonfinite signal.",
    )

    sd = np.std(x)

    require(sd > 1e-10, "Degenerate signal.")

    return (x - x.mean()) / sd


def save_csv(frame, path):
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def load_noise():
    sources = {}

    for name in ("bw", "ma", "em"):
        path = n.NST / name

        signal, metadata = wfdb.rdsamp(str(path))

        require(
            metadata["fs"] == FS,
            f"Unexpected sampling rate: {name}",
        )

        require(
            signal.ndim == 2
            and signal.shape[1] >= 2,
            f"Unexpected channels: {name}",
        )

        require(
            np.isfinite(signal).all(),
            f"Nonfinite artifact: {name}",
        )

        sources[name] = signal

        print(
            f"VERIFIED | {name} | "
            f"{signal.shape} | {FS} Hz"
        )

    return sources


def recording_files():
    paths = list(w.DATA.rglob("TRM*.csv"))

    require(
        len(paths) == len({p.stem for p in paths}),
        "Duplicate recording names.",
    )

    files = {p.stem: p for p in paths}

    for recording in w.RECORDINGS:
        require(
            recording in files,
            f"Missing recording: {recording}",
        )

    return {
        name: files[name]
        for name in w.RECORDINGS
    }


def configuration(files):
    return {
        "levels": LEVELS,
        "artifacts": ARTIFACTS,
        "methods": METHODS,
        "windows_per_record": WINDOWS_PER_RECORD,
        "seed": SEED,
        "files": {
            name: digest(path)
            for name, path in files.items()
        },
        "noise": {
            f"{name}.{ext}": digest(
                n.NST / f"{name}.{ext}"
            )
            for name in ("bw", "ma", "em")
            for ext in ("dat", "hea")
        },
        "source": {
            str(path): digest(path)
            for path in (
                Path(__file__),
                Path(w.__file__),
                Path(n.__file__),
                Path(n.model.__file__),
                Path(n.fit.__file__),
            )
        },
        "numpy": np.__version__,
    }


def read_record(path):
    columns = [
        "time_s",
        "ECG_lead_I",
        *w.ACC,
    ]

    frame = pd.read_csv(path, usecols=columns)

    values = frame[columns].to_numpy(float)

    require(
        np.isfinite(values).all(),
        f"Nonfinite values: {path.name}",
    )

    dt = np.diff(frame.time_s.to_numpy(float))

    require(
        np.allclose(dt, 0.002, atol=1e-7, rtol=0),
        f"Sampling irregularity: {path.name}",
    )

    clean = frame["ECG_lead_I"].to_numpy(float)

    acc = StandardScaler().fit_transform(
        frame[w.ACC].to_numpy(float)
    )

    return clean, acc


def get_noise(
    kind,
    sources,
    clean,
    acc,
    length,
    index,
):
    rng = np.random.default_rng([SEED, index])

    if kind == "imu":
        raw = w.artifact(clean, acc, rng, 0)

        return standardize(
            resample_poly(raw, 18, 25)
        )

    components = {}

    for name, signal in sources.items():
        channel = index % signal.shape[1]

        # Disjoint five-second segments across windows.
        offset = index * length

        require(
            offset + length <= len(signal),
            "Insufficient artifact recording length.",
        )

        segment = signal[
            offset:offset + length,
            channel,
        ]

        components[name] = standardize(segment)

    if kind == "mixed":
        return standardize(
            components["bw"]
            + components["ma"]
            + components["em"]
        )

    return components[kind]


def calculate_metrics(prediction, reference, observed):
    error = prediction - reference
    centered = reference - reference.mean()

    signal_rms = rms(centered)

    require(signal_rms > 1e-10, "Flat reference beat.")

    error_rms = rms(error)
    noisy_rms = rms(observed - reference)

    correlation = (
        np.corrcoef(prediction, reference)[0, 1]
        if np.std(prediction) > 1e-10
        else np.nan
    )

    return {
        "rmse_uV": 1000 * error_rms,
        "mae_uV": 1000 * np.mean(np.abs(error)),
        "nrmse_pct": 100 * error_rms / signal_rms,
        "centered_rmse_uV": (
            1000 * rms(error - error.mean())
        ),
        "qrs_rmse_uV": 1000 * rms(error[QRS]),
        "late_rmse_uV": 1000 * rms(error[LATE]),
        "correlation": correlation,
        "qrs_peak_error_uV": 1000 * abs(
            prediction[QRS].max()
            - reference[QRS].max()
        ),
        "qrs_trough_error_uV": 1000 * abs(
            prediction[QRS].min()
            - reference[QRS].min()
        ),
        "snr_gain_db": (
            20 * np.log10(
                noisy_rms / max(error_rms, 1e-12)
            )
            if noisy_rms > 1e-12
            else np.nan
        ),
    }


def evaluate_window(
    recording,
    start,
    clean,
    acc,
    index,
    sources,
    lower,
    upper,
):
    reference = resample_poly(clean, 18, 25)

    motion = resample_poly(
        acc,
        18,
        25,
        axis=0,
    )

    require(
        len(reference) == 1800,
        "Unexpected resampling length.",
    )

    # Reference alignment isolates reconstruction
    # performance from beat-detection performance.
    peak = w.detect_beat(reference)

    require(
        peak is not None,
        f"Reference detection failed: {recording}, {start}",
    )

    region = slice(peak - 90, peak + 198)

    target = reference[region]

    shifted = np.roll(
        motion,
        len(motion) // 2,
        axis=0,
    )

    noise = {
        kind: get_noise(
            kind,
            sources,
            clean,
            acc,
            len(reference),
            index,
        )
        for kind in ARTIFACTS
    }

    rows = []

    for kind, snr in CONDITIONS:
        if kind == "clean":
            observed = reference.copy()
            measured_snr = np.nan

        else:
            perturbation = (
                noise[kind]
                * np.std(reference)
                * 10 ** (-snr / 20)
            )

            observed = reference + perturbation

            measured_snr = 10 * np.log10(
                np.var(reference)
                / np.var(perturbation)
            )

            np.testing.assert_allclose(
                measured_snr,
                snr,
                atol=1e-8,
                rtol=0,
            )

        noisy_peak = w.detect_beat(observed)

        detected_shift = (
            abs(noisy_peak - peak) * 1000 / FS
            if noisy_peak is not None
            else np.nan
        )

        signals = {
            "noisy": observed,
            "bandpass": w.bandpass(observed),
            "nlms": w.adaptive_filter(
                observed,
                motion,
            ),
            "shifted_nlms": w.adaptive_filter(
                observed,
                shifted,
            ),
        }

        baseline = {
            "recording": recording,
            "patient": recording.split("-")[0],
            "start": start,
            "window_id": index,
            "artifact": kind,
            "snr_db": snr,
            "actual_snr_db": measured_snr,
            "reference_peak": peak,
            "noisy_peak": noisy_peak,
            "detected_shift_ms": detected_shift,
        }

        for method, signal in signals.items():
            beat = signal[region]

            require(
                beat.shape == (288,),
                "Invalid beat length.",
            )

            rows.append({
                **baseline,
                "method": method,
                "success": True,
                "error": "",
                **calculate_metrics(
                    beat,
                    target,
                    observed[region],
                ),
            })

            if method == "noisy":
                continue

            candidate = f"{method}_tcg"

            try:
                fitted, params, details = n.reconstruct(
                    beat,
                    lower,
                    upper,
                )

                converged = bool(
                    details["fit_converged"]
                )

                rows.append({
                    **baseline,
                    "method": candidate,
                    "success": converged,
                    "error": (
                        "" if converged
                        else "nonconverged"
                    ),
                    **details,
                    **calculate_metrics(
                        fitted,
                        target,
                        observed[region],
                    ),
                })

            except Exception as exc:
                rows.append({
                    **baseline,
                    "method": candidate,
                    "success": False,
                    "error": (
                        f"{type(exc).__name__}: {exc}"
                    ),
                })

    frame = pd.DataFrame(rows)

    require(
        len(frame) == len(CONDITIONS) * len(METHODS),
        "Incomplete window.",
    )

    return frame


def summarize(data, output):
    valid = data[data.success].copy()

    valid["condition"] = np.where(
        valid.artifact.eq("clean"),
        "clean",
        valid.snr_db.fillna(0).astype(int).astype(str)
        + "dB",
    )

    metrics = [
        "rmse_uV",
        "centered_rmse_uV",
        "nrmse_pct",
        "qrs_rmse_uV",
        "late_rmse_uV",
        "correlation",
        "snr_gain_db",
        "qrs_peak_error_uV",
        "qrs_trough_error_uV",
    ]

    patient = (
        valid.groupby([
            "patient",
            "artifact",
            "condition",
            "method",
        ])[metrics]
        .median()
        .reset_index()
    )

    save_csv(
        patient,
        output / "patient_metrics.csv",
    )

    overall = (
        patient.groupby([
            "artifact",
            "condition",
            "method",
        ])[metrics]
        .mean()
        .reset_index()
    )

    save_csv(
        overall,
        output / "patient_weighted_metrics.csv",
    )

    comparisons = (
        ("bandpass_tcg", "bandpass"),
        ("nlms_tcg", "nlms"),
        ("nlms", "bandpass"),
        ("nlms", "shifted_nlms"),
        ("nlms_tcg", "shifted_nlms_tcg"),
        ("nlms_tcg", "bandpass_tcg"),
    )

    rows = []

    for metric in (
        "rmse_uV",
        "centered_rmse_uV",
        "qrs_rmse_uV",
        "late_rmse_uV",
    ):
        wide = valid.pivot(
            index=[
                "patient",
                "window_id",
                "artifact",
                "condition",
            ],
            columns="method",
            values=metric,
        )

        for candidate, comparator in comparisons:
            if (
                candidate not in wide.columns
                or comparator not in wide.columns
            ):
                continue

            delta = (
                wide[comparator] - wide[candidate]
            ).dropna()

            paired = delta.rename(
                "improvement"
            ).reset_index()

            for (kind, condition), group in (
                paired.groupby(["artifact", "condition"])
            ):
                by_patient = group.groupby(
                    "patient"
                ).improvement.median()

                rows.append({
                    "artifact": kind,
                    "condition": condition,
                    "candidate": candidate,
                    "comparator": comparator,
                    "metric": metric,
                    "paired_windows": len(group),
                    "patients": len(by_patient),
                    "patient_mean_improvement_uV": (
                        by_patient.mean()
                    ),
                    "patients_improved": int(
                        (by_patient > 0).sum()
                    ),
                    "window_win_pct": (
                        100 * (group.improvement > 0).mean()
                    ),
                })

    paired = pd.DataFrame(rows)

    save_csv(
        paired,
        output / "paired_comparisons.csv",
    )

    print("\n=== BANDPASS + TCG VS BANDPASS ===")
    print("Positive differences favor adding TCG.")

    if not paired.empty:
        selection = paired[
            paired.candidate.eq("bandpass_tcg")
            & paired.comparator.eq("bandpass")
            & paired.metric.eq("rmse_uV")
        ]

        print(
            selection.round(4).to_string(index=False)
        )

        print("\n=== SYNCHRONIZED IMU VS SHIFTED IMU ===")

        selection = paired[
            paired.candidate.eq("nlms_tcg")
            & paired.comparator.eq("shifted_nlms_tcg")
            & paired.metric.eq("rmse_uV")
        ]

        print(
            selection.round(4).to_string(index=False)
        )


def run():
    started = monotonic()

    print("=== W2 PHYSIOLOGICAL ARTIFACT BENCHMARK ===")

    files = recording_files()
    sources = load_noise()
    lower, upper = n.get_bounds()

    config = configuration(files)

    fingerprint = sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('wearable_physiological_artifacts', fingerprint)
    output.mkdir(parents=True, exist_ok=True)

    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)

    print(f"Output: {output}")

    if (output / "DONE.txt").exists():
        print("Already completed.")
        return

    (output / "configuration.json").write_text(
        json.dumps(config, indent=2)
    )

    total = len(files) * WINDOWS_PER_RECORD

    print(f"Selected windows: {total}")
    print(f"Conditions: {len(CONDITIONS)}")
    print(f"Methods: {len(METHODS)}")
    print(f"Planned TCG fits: {total * len(CONDITIONS) * 3}")

    completed = 0
    trained = 0
    tables = []

    for recording, path in files.items():
        clean, acc = read_record(path)

        available = len(clean) // WINDOW

        require(
            available >= WINDOWS_PER_RECORD,
            f"Insufficient windows: {recording}",
        )

        selected = np.linspace(
            0,
            available - 1,
            WINDOWS_PER_RECORD,
            dtype=int,
        )

        for window_number in selected:
            start = int(window_number * WINDOW)
            index = completed

            checkpoint = (
                checkpoints / f"window_{index:04d}.csv"
            )

            if checkpoint.exists():
                table = pd.read_csv(checkpoint)

                require(
                    len(table)
                    == len(CONDITIONS) * len(METHODS),
                    f"Corrupt checkpoint: {checkpoint}",
                )

                require(
                    table.recording.eq(recording).all()
                    and table.start.eq(start).all(),
                    f"Checkpoint mismatch: {checkpoint}",
                )

                action = "REUSED"

            else:
                table = evaluate_window(
                    recording,
                    start,
                    clean[start:start + WINDOW],
                    acc[start:start + WINDOW],
                    index,
                    sources,
                    lower,
                    upper,
                )

                save_csv(table, checkpoint)

                trained += 1
                action = "SAVED"

            tables.append(table)
            completed += 1

            elapsed = monotonic() - started

            eta = (
                elapsed / trained
                * (total - completed) / 60
                if trained
                else 0
            )

            print(
                f"{action} {completed}/{total} | "
                f"{recording} | "
                f"{elapsed / 60:.2f} min | "
                f"ETA {eta:.2f} min",
                flush=True,
            )

    data = pd.concat(tables, ignore_index=True)

    expected = total * len(CONDITIONS) * len(METHODS)

    require(
        len(data) == expected,
        "Incomplete experiment.",
    )

    save_csv(data, output / "window_results.csv")

    failures = data[~data.success]

    save_csv(
        failures,
        output / "fit_failures.csv",
    )

    summarize(data, output)

    elapsed = monotonic() - started

    print("\n=== COMPLETION ===")
    print(f"Evaluations: {len(data):,}")
    print(f"Failed fits: {len(failures):,}")
    print(f"Elapsed: {elapsed / 60:.2f} minutes")

    (output / "DONE.txt").write_text(
        f"Evaluations: {len(data)}\n"
        f"Failures: {len(failures)}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"DONE | {output}")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)

    with (ROOT / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(
                lock,
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError:
            raise RuntimeError(
                "W2 is already running."
            ) from None

        run()


if __name__ == "__main__":
    main()