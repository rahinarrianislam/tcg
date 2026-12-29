"""Evaluate TCG using ScientISST wearable recordings."""

from pathlib import Path
from hashlib import sha256
from time import perf_counter
import json
import re

import numpy as np
import pandas as pd

from scipy.signal import (
    butter,
    iirnotch,
    sosfiltfilt,
    filtfilt,
    resample_poly,
)

from wfdb import processing
from preprocessing.tcg_tensor import fit, model


DATA = (
    Path.home()
    / "tcg-data"
    / "physionet"
    / "scientisst-move-biosignals"
)

ROOT = Path("results/scientisst_validation_v1")

FS = 360
SOURCE_FS = 500

WINDOW_SECONDS = 10
WINDOWS_PER_STRATUM = 12

N_BOOT = 10000
SEED = 42

STRATA = ("low", "moderate", "high")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_edf(path):
    with path.open("rb") as f:
        header = f.read(256)

        n = int(header[252:])
        size = int(header[184:192])
        records = int(header[236:244])
        seconds = float(header[244:252])

        require(
            header[:1] == b"0"
            and b"EDF+D" not in header
            and size == 256 * (1 + n)
            and records > 0
            and seconds > 0,
            "Unsupported EDF layout",
        )

        def fields(width):
            return [
                f.read(width).decode("latin1").strip()
                for _ in range(n)
            ]

        names = [
            re.sub("[^a-z0-9]", "", name.lower())
            for name in fields(16)
        ]

        fields(80)
        units = fields(8)

        physical_min, physical_max, digital_min, digital_max = [
            np.array(fields(8), float)
            for _ in range(4)
        ]

        fields(80)
        width = np.array(fields(8), int)

        f.seek(size)

        raw = np.fromfile(
            f, dtype="<i2"
        ).reshape(records, width.sum())

    offsets = np.r_[0, width.cumsum()]

    channels = {}

    for key in (
        "ecgdry",
        "ecggel",
        "accchestx",
        "accchesty",
        "accchestz",
    ):
        require(
            names.count(key) == 1,
            f"Missing or duplicated channel {key}: {names}",
        )

        i = names.index(key)

        expected_unit = "mv" if key.startswith("ecg") else "g"

        require(
            units[i].lower() == expected_unit,
            f"Unexpected unit for {key}: {units[i]}",
        )

        require(
            np.isclose(width[i] / seconds, SOURCE_FS),
            f"Unexpected sampling rate for {key}",
        )

        require(
            digital_max[i] > digital_min[i]
            and physical_max[i] > physical_min[i],
            f"Invalid calibration for {key}",
        )

        digital = raw[
            :, offsets[i]:offsets[i + 1]
        ].ravel().astype(float)

        physical = (
            physical_min[i]
            + (digital - digital_min[i])
            * (physical_max[i] - physical_min[i])
            / (digital_max[i] - digital_min[i])
        )

        require(
            np.isfinite(physical).all(),
            f"Nonfinite values in {key}",
        )

        channels[key] = physical

    return channels


def preprocess(x):
    result = resample_poly(x, 18, 25)

    b, a = iirnotch(50.0, 30.0, fs=FS)
    result = filtfilt(b, a, result)

    sos = butter(
        1,
        [0.5, 45.0],
        btype="bandpass",
        fs=FS,
        output="sos",
    )

    return sosfiltfilt(sos, result)


def motion_signal(channels):
    acceleration = np.column_stack([
        channels["accchestx"],
        channels["accchesty"],
        channels["accchestz"],
    ])

    sos = butter(
        2,
        [0.25, 15.0],
        btype="bandpass",
        fs=SOURCE_FS,
        output="sos",
    )

    return sosfiltfilt(
        sos,
        acceleration,
        axis=0,
    )


def select_windows(motion):
    length = WINDOW_SECONDS * SOURCE_FS
    rows = []

    # Exclude recording edges and use nonoverlapping windows.
    for start in range(
        length,
        len(motion) - 2 * length + 1,
        length,
    ):
        segment = motion[start:start + length]

        activity = np.sqrt(
            np.mean(np.sum(segment ** 2, axis=1))
        )

        rows.append({
            "start_source": start,
            "motion_g": activity,
        })

    frame = pd.DataFrame(rows)

    require(
        len(frame) >= 3,
        "Insufficient recording duration",
    )

    frame = frame.sort_values(
        ["motion_g", "start_source"]
    ).reset_index(drop=True)

    selected = []

    for stratum, indices in zip(
        STRATA,
        np.array_split(np.arange(len(frame)), 3),
        strict=True,
    ):
        n = min(len(indices), WINDOWS_PER_STRATUM)

        positions = np.linspace(
            0, len(indices) - 1, n
        ).round().astype(int)

        subset = frame.iloc[
            indices[positions]
        ].copy()

        subset["motion"] = stratum
        selected.append(subset)

    return pd.concat(
        selected, ignore_index=True
    )


def detect(x):
    try:
        return np.asarray(
            processing.xqrs_detect(
                sig=x,
                fs=FS,
                verbose=False,
            ),
            dtype=int,
        )
    except (RuntimeError, ValueError, IndexError) as exc:
        raise RuntimeError(
            f"QRS detection failed: {exc}"
        ) from exc


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


def metrics(reference, candidate):
    ref = reference - reference.mean()
    pred = candidate - candidate.mean()

    energy = np.sqrt(np.mean(ref ** 2))

    require(
        energy > 1e-8,
        "Insufficient reference variation",
    )

    qrs = (
        (fit.T_AX >= -80)
        & (fit.T_AX <= 100)
    )

    late = (
        (fit.T_AX >= 120)
        & (fit.T_AX <= 450)
    )

    correlation = (
        np.corrcoef(ref, pred)[0, 1]
        if np.std(pred) > 1e-10
        else np.nan
    )

    return {
        "rmse_uV": 1000 * rmse(reference, candidate),
        "centered_rmse_uV": 1000 * rmse(ref, pred),
        "nrmse_pct": 100 * rmse(ref, pred) / energy,
        "mae_uV": 1000 * np.mean(
            np.abs(reference - candidate)
        ),
        "correlation": correlation,
        "qrs_rmse_uV": 1000 * rmse(
            ref[qrs], pred[qrs]
        ),
        "late_rmse_uV": 1000 * rmse(
            ref[late], pred[late]
        ),
        "qrs_range_error_uV": 1000 * abs(
            np.ptp(ref[qrs]) - np.ptp(pred[qrs])
        ),
    }


def process_window(dry, gel, window, subject):
    start = round(
        window.start_source * FS / SOURCE_FS
    )

    end = start + WINDOW_SECONDS * FS

    dry_segment = dry[start:end]
    gel_segment = gel[start:end]

    base = {
        "subject": subject,
        "start_source": int(window.start_source),
        "motion": window.motion,
        "motion_g": float(window.motion_g),
        "gel_detected": False,
        "dry_detected": False,
        "dry_matched": False,
        "success": False,
        "error": "",
    }

    rows = []
    parameters = []

    stage = "gel_detection"

    try:
        peaks = detect(gel_segment)

        peaks = peaks[
            (peaks >= fit.PRE)
            & (peaks + fit.POST <= len(gel_segment))
        ]

        require(len(peaks) > 0, "No complete gel beat")

        peak = int(peaks[
            np.argmin(
                np.abs(peaks - len(gel_segment) // 2)
            )
        ])

        base["gel_detected"] = True
        base["reference_peak"] = peak

        # Evaluate dry detection independently.
        try:
            dry_peaks = detect(dry_segment)

            if len(dry_peaks):
                base["dry_detected"] = True

                nearest = dry_peaks[
                    np.argmin(np.abs(dry_peaks - peak))
                ]

                shift = 1000 * (nearest - peak) / FS

                base["dry_shift_ms"] = shift
                base["dry_matched"] = abs(shift) <= 100

        except RuntimeError as exc:
            base["dry_detection_error"] = str(exc)

        # Keep both electrodes at identical timestamps.
        section = slice(
            peak - fit.PRE,
            peak + fit.POST,
        )

        dry_beat = dry_segment[section]
        gel_beat = gel_segment[section]

        stage = "paired_waveform_validation"

        require(
            len(dry_beat) == len(gel_beat) == 288,
            "Invalid beat length",
        )

        require(
            np.isfinite(dry_beat).all()
            and np.isfinite(gel_beat).all(),
            "Nonfinite paired beat",
        )

        stage = "dry_fit"
        before = perf_counter()
        dry_fit = model.fit_10cdf_beat(dry_beat)
        base["dry_fit_ms"] = 1000 * (
            perf_counter() - before
        )

        base["dry_converged"] = bool(
            dry_fit["converged"]
        )

        stage = "gel_fit"
        before = perf_counter()
        gel_fit = model.fit_10cdf_beat(gel_beat)
        base["gel_fit_ms"] = 1000 * (
            perf_counter() - before
        )

        base["gel_converged"] = bool(
            gel_fit["converged"]
        )

        require(
            dry_fit["converged"] and gel_fit["converged"],
            "Nonconverged fit",
        )

        stage = "metric_evaluation"

        dry_reconstructed = dry_fit["fitted_mV"]
        gel_reconstructed = gel_fit["fitted_mV"]

        comparisons = {
            "dry_vs_gel": (gel_beat, dry_beat),
            "dry_tcg_vs_gel": (
                gel_beat, dry_reconstructed
            ),
            "dry_tcg_vs_gel_tcg": (
                gel_reconstructed, dry_reconstructed
            ),
            "dry_self": (
                dry_beat, dry_reconstructed
            ),
            "gel_self": (
                gel_beat, gel_reconstructed
            ),
        }

        for method, (reference, candidate) in comparisons.items():
            rows.append({
                "subject": subject,
                "start_source": int(window.start_source),
                "motion": window.motion,
                "motion_g": float(window.motion_g),
                "method": method,
                **metrics(reference, candidate),
            })

        stage = "parameter_comparison"

        d = dry_fit["params"][:30].reshape(5, 6)
        g = gel_fit["params"][:30].reshape(5, 6)

        for i, wave in enumerate(("P", "Q", "R", "S", "T")):
            delta = np.abs(d[i] - g[i])

            parameters.append({
                "subject": subject,
                "start_source": int(window.start_source),
                "motion": window.motion,
                "wave": wave,
                "weight_difference_uV": (
                    1000 * delta[:2].mean()
                ),
                "midpoint_difference_ms": (
                    delta[2:4].mean()
                ),
                "spread_difference_ms": (
                    delta[4:6].mean()
                ),
            })

        base["success"] = True

    except Exception as exc:
        base["error"] = (
            f"{stage} | {type(exc).__name__}: {exc}"
        )

        rows = []
        parameters = []

    return base, rows, parameters


def save_csv(frame, path):
    temporary = path.with_suffix(".tmp.csv")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def summarize(data, status, parameters, output):
    metric_names = [
        "rmse_uV",
        "centered_rmse_uV",
        "nrmse_pct",
        "mae_uV",
        "correlation",
        "qrs_rmse_uV",
        "late_rmse_uV",
        "qrs_range_error_uV",
    ]

    subject_metrics = data.groupby(
        ["subject", "motion", "method"]
    )[metric_names].median().reset_index()

    summary = subject_metrics.groupby(
        ["motion", "method"]
    )[metric_names].mean()

    print("\n=== PARTICIPANT-WEIGHTED RESULTS ===")
    print(summary.round(5).to_string())

    save_csv(
        subject_metrics,
        output / "participant_metrics.csv",
    )

    save_csv(
        summary.reset_index(),
        output / "motion_summary.csv",
    )

    reliability = status.groupby("motion").agg(
        windows=("success", "size"),
        successful=("success", "sum"),
        gel_detected=("gel_detected", "mean"),
        dry_detected=("dry_detected", "mean"),
        dry_matched=("dry_matched", "mean"),
        success_rate=("success", "mean"),
        median_motion_g=("motion_g", "median"),
        median_dry_fit_ms=("dry_fit_ms", "median"),
        median_gel_fit_ms=("gel_fit_ms", "median"),
    )

    print("\n=== DETECTION AND FIT RELIABILITY ===")
    print(reliability.round(5).to_string())

    save_csv(
        reliability.reset_index(),
        output / "reliability.csv",
    )

    parameter_metrics = [
        "weight_difference_uV",
        "midpoint_difference_ms",
        "spread_difference_ms",
    ]

    subject_parameters = parameters.groupby(
        ["subject", "motion", "wave"]
    )[parameter_metrics].median().reset_index()

    parameter_summary = subject_parameters.groupby(
        ["motion", "wave"]
    )[parameter_metrics].median()

    print("\n=== DRY / GEL PARAMETER DIFFERENCES ===")
    print(parameter_summary.round(5).to_string())

    save_csv(
        subject_parameters,
        output / "participant_parameters.csv",
    )

    save_csv(
        parameter_summary.reset_index(),
        output / "parameter_summary.csv",
    )

    rng = np.random.default_rng(SEED)
    results = []

    comparison_metrics = [
        "centered_rmse_uV",
        "qrs_rmse_uV",
        "late_rmse_uV",
        "correlation",
    ]

    family_size = len(STRATA) * len(comparison_metrics)

    for motion in STRATA:
        subset = data[data.motion == motion]

        for metric in comparison_metrics:
            paired = subset.pivot(
                index=["subject", "start_source"],
                columns="method",
                values=metric,
            )

            required = ["dry_vs_gel", "dry_tcg_vs_gel"]

            if not set(required).issubset(paired.columns):
                continue

            paired = paired.dropna(subset=required)

            improvement = (
                paired["dry_vs_gel"]
                - paired["dry_tcg_vs_gel"]
            )

            if metric == "correlation":
                improvement = -improvement

            values = improvement.groupby(
                level="subject"
            ).median().to_numpy()

            n = len(values)

            if n < 2:
                continue

            indices = rng.integers(
                n, size=(N_BOOT, n)
            )

            draws = values[indices].mean(axis=1)

            lo, hi = np.quantile(
                draws, [0.025, 0.975]
            )

            tail = 0.025 / family_size

            adj_lo, adj_hi = np.quantile(
                draws, [tail, 1 - tail]
            )

            results.append({
                "motion": motion,
                "metric": metric,
                "participants": n,
                "windows": len(paired),
                "mean_improvement": values.mean(),
                "participants_improved": int(
                    (values > 0).sum()
                ),
                "lower_95": lo,
                "upper_95": hi,
                "adjusted_lower": adj_lo,
                "adjusted_upper": adj_hi,
                "adjusted_excludes_zero": (
                    adj_lo > 0 or adj_hi < 0
                ),
            })

    comparisons = pd.DataFrame(results)

    print("\n=== PAIRED PARTICIPANT BOOTSTRAP ===")
    print("Positive differences favor TCG.")
    print(comparisons.round(6).to_string(index=False))

    save_csv(
        comparisons,
        output / "paired_bootstrap.csv",
    )


def main():
    start = perf_counter()

    print("=== SCIENTISST MOVE W3-W5 ===")

    require(fit.FS == FS, "Sampling rate mismatch")
    require(fit.PRE == 90, "PRE mismatch")
    require(fit.POST == 198, "POST mismatch")

    paths = sorted(DATA.rglob("scientisst_chest.edf"))

    require(
        len(paths) == 17,
        f"Expected 17 chest files, found {len(paths)}",
    )

    require(
        len({p.parent for p in paths}) == len(paths),
        "Duplicate participant directories",
    )

    fingerprint = sha256()

    for file in (
        Path(__file__),
        Path(model.__file__),
        Path(fit.__file__),
    ):
        fingerprint.update(file.read_bytes())

    for path in paths:
        fingerprint.update(
            str(path.relative_to(DATA)).encode()
        )

        with path.open("rb") as stream:
            for block in iter(
                lambda: stream.read(1024 * 1024),
                b"",
            ):
                fingerprint.update(block)

    from experiments.output_directory import output_directory
    output = output_directory('scientisst_validation', fingerprint.hexdigest()[:20])
    output.mkdir(parents=True, exist_ok=True)

    print(f"Output: {output}")
    print(f"Chest recordings: {len(paths)}")

    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)

    all_status = []
    all_metrics = []
    all_parameters = []
    excluded = []

    for index, path in enumerate(paths, 1):
        subject = f"S{index:02d}"

        checkpoint = checkpoints / f"{subject}.json"

        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())

            all_status.extend(saved["status"])
            all_metrics.extend(saved["metrics"])
            all_parameters.extend(saved["parameters"])

            print(f"REUSED | {subject}")
            continue

        print(
            f"\nRUNNING | {subject} | {index}/{len(paths)}",
            flush=True,
        )

        try:
            channels = read_edf(path)

            dry = preprocess(channels["ecgdry"])
            gel = preprocess(channels["ecggel"])

            motion = motion_signal(channels)
            windows = select_windows(motion)

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

            excluded.append({
                "subject": subject,
                "error": error,
            })

            print(f"EXCLUDED | {subject} | {error}")
            continue

        status_rows = []
        metric_rows = []
        parameter_rows = []

        for j, window in enumerate(
            windows.itertuples(index=False), 1
        ):
            status, metrics_rows, params = process_window(
                dry, gel, window, subject
            )

            status_rows.append(status)
            metric_rows.extend(metrics_rows)
            parameter_rows.extend(params)

            if j % 6 == 0:
                print(
                    f"  {subject} | {j}/{len(windows)} windows",
                    flush=True,
                )

        saved = {
            "status": status_rows,
            "metrics": metric_rows,
            "parameters": parameter_rows,
        }

        temporary = checkpoint.with_suffix(".tmp")

        temporary.write_text(
            json.dumps(
                saved,
                default=lambda value: value.item(),
            )
        )

        temporary.replace(checkpoint)

        all_status.extend(status_rows)
        all_metrics.extend(metric_rows)
        all_parameters.extend(parameter_rows)

        elapsed = perf_counter() - start
        eta = elapsed / index * (len(paths) - index)

        successful = sum(
            row["success"] for row in status_rows
        )

        print(
            f"SAVED | {subject} | "
            f"{successful}/{len(windows)} successful | "
            f"{elapsed / 60:.2f} min | "
            f"ETA {eta / 60:.2f} min",
            flush=True,
        )

    status = pd.DataFrame(all_status)
    data = pd.DataFrame(all_metrics)
    parameters = pd.DataFrame(all_parameters)

    save_csv(status, output / "window_status.csv")
    save_csv(data, output / "window_metrics.csv")
    save_csv(parameters, output / "parameters.csv")

    save_csv(
        pd.DataFrame(
            excluded,
            columns=["subject", "error"],
        ),
        output / "excluded_subjects.csv",
    )

    require(not data.empty, "No successful paired evaluations")

    require(
        len(data) == 5 * int(status.success.sum()),
        "Incomplete method comparisons",
    )

    require(
        not data.duplicated(
            ["subject", "start_source", "method"]
        ).any(),
        "Duplicate evaluations",
    )

    summarize(data, status, parameters, output)

    failures = status[~status.success]

    print("\n=== FINAL VERIFICATION ===")
    print(f"Participants processed: {status.subject.nunique()}")
    print(f"Participants excluded: {len(excluded)}")
    print(f"Windows attempted: {len(status)}")
    print(f"Successful pairs: {status.success.sum()}")
    print(f"Failed windows: {len(failures)}")
    print(f"Method evaluations: {len(data)}")

    if len(failures):
        print("\n=== FAILURE REASONS ===")
        print(failures.error.value_counts().to_string())

    elapsed = perf_counter() - start

    configuration = {
        "sampling_hz": FS,
        "source_sampling_hz": SOURCE_FS,
        "window_seconds": WINDOW_SECONDS,
        "windows_per_stratum": WINDOWS_PER_STRATUM,
        "bootstrap_draws": N_BOOT,
        "seed": SEED,
        "participants": int(status.subject.nunique()),
        "excluded": len(excluded),
        "successful_windows": int(status.success.sum()),
        "elapsed_seconds": elapsed,
    }

    (output / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    marker = (
        "DONE.txt"
        if not excluded
        else "COMPLETED_WITH_EXCLUSIONS.txt"
    )

    (output / marker).write_text(
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")
    print(f"{marker} | {output}")


if __name__ == "__main__":
    main()