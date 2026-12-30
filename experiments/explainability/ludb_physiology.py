"""Validate TCG morphology against annotated LUDB waveforms."""

from pathlib import Path
from hashlib import sha256
from time import perf_counter
from importlib import import_module

import fcntl
import json

import numpy as np
import pandas as pd
import wfdb

from wfdb import processing

from scipy.signal import (
    butter,
    filtfilt,
    iirnotch,
    resample_poly,
)

from scipy.special import ndtr


model = import_module("preprocessing.cdf10_model")

DATA = Path.home() / "tcg-data" / "physionet" / "ludb"

ROOT = Path("results/ludb_physiology_v1")

LEADS = ("II", "V1", "V5")

FS = 360
PRE = 90
POST = 198

T = np.arange(-PRE, POST) * 1000 / FS

N_BOOT = 10000

MATCH_MS = 150.0

WAVES = ("P", "QRS", "T")

LANDMARKS = (
    "onset",
    "peak",
    "offset",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_csv(frame, path):
    temporary = path.with_suffix(".tmp.csv")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def locate_records():
    headers = sorted(
        p for p in DATA.rglob("*.hea")
        if p.stem.isdigit()
        and p.with_suffix(".dat").exists()
    )

    require(
        len(headers) == 200,
        f"Expected 200 LUDB records, found {len(headers)}.",
    )

    ids = [int(p.stem) for p in headers]

    require(
        len(set(ids)) == 200,
        "Duplicate LUDB records.",
    )

    return sorted(headers, key=lambda p: int(p.stem))


def annotation_extension(path, lead):
    candidates = [
        lead.lower(),
        lead.upper(),
        lead,
    ]

    for extension in candidates:
        if path.with_suffix("." + extension).exists():
            return extension

    raise FileNotFoundError(
        f"Missing annotation for {path.stem}, lead {lead}."
    )


def read_annotations(path, lead):
    extension = annotation_extension(path, lead)

    ann = wfdb.rdann(
        str(path.with_suffix("")),
        extension,
    )

    samples = np.asarray(ann.sample)
    symbols = np.asarray(ann.symbol)

    mapping = {
        "p": "P",
        "N": "QRS",
        "t": "T",
    }

    rows = []
    incomplete = 0

    for i, symbol in enumerate(symbols):
        if symbol not in mapping:
            continue

        if (
            i == 0
            or i == len(symbols) - 1
            or symbols[i-1] != "("
            or symbols[i+1] != ")"
        ):
            incomplete += 1
            continue

        onset, peak, offset = (
            samples[i-1:i+2] * 1000.0 / 500.0
        )

        if not onset <= peak <= offset:
            incomplete += 1
            continue

        rows.append({
            "wave": mapping[symbol],
            "onset": onset,
            "peak": peak,
            "offset": offset,
        })

    frame = pd.DataFrame(
        rows,
        columns=["wave", "onset", "peak", "offset"],
    )

    return frame, incomplete


def load_signal(path):
    signal, header = wfdb.rdsamp(
        str(path.with_suffix(""))
    )

    require(
        header["fs"] == 500,
        "Unexpected LUDB sampling rate.",
    )

    names = [
        name.upper()
        for name in header["sig_name"]
    ]

    indices = [
        names.index(lead)
        for lead in LEADS
    ]

    x = signal[:, indices].astype(np.float64)

    for j, index in enumerate(indices):
        unit = header["units"][index].lower()

        if unit in ("uv", "µv", "μv"):
            x[:, j] /= 1000

        elif unit == "v":
            x[:, j] *= 1000

        elif unit != "mv":
            raise ValueError(
                f"Unexpected ECG units: {unit}"
            )

    require(
        np.isfinite(x).all(),
        "Nonfinite ECG signal.",
    )

    x = resample_poly(
        x,
        18,
        25,
        axis=0,
    )

    x = filtfilt(
        *iirnotch(50, 30, FS),
        x,
        axis=0,
    )

    x = filtfilt(
        *butter(
            1,
            [0.5, 45],
            fs=FS,
            btype="bandpass",
        ),
        x,
        axis=0,
    )

    return x


def detect_beats(x):
    for j, lead in enumerate(LEADS):
        try:
            peaks = processing.xqrs_detect(
                sig=x[:, j],
                fs=FS,
                verbose=False,
            )
        except Exception:
            continue

        peaks = np.asarray(peaks, dtype=int)

        peaks = peaks[
            (peaks >= PRE)
            & (peaks + POST <= len(x))
        ]

        if len(peaks):
            return peaks, lead

    return np.array([], dtype=int), "none"


def reconstruct_groups(params):
    k, h, m, n, s, u = (
        params[:30]
        .reshape(5, 6)
        .T[:, :, None]
    )

    direction = np.array(
        [1, 1, 1, 1, -1]
    )[:, None]

    positive = ndtr(
        direction * (T - m) / s
    )

    negative = ndtr(
        direction * (T - n) / u
    )

    exact = k * positive - h * negative

    reconstructed = (
        exact[0]
        - exact[1]
        + exact[2]
        - exact[3]
        + exact[4]
        + params[30]
    )

    np.testing.assert_allclose(
        reconstructed,
        model.model_10cdf(T, params),
        atol=1e-8,
        rtol=1e-8,
    )

    # Balance each CDF pair for landmark estimation.
    # This removes residual step offsets.
    balanced = (
        0.5 * (k + h)
        * (positive - negative)
    )

    return {
        "P": balanced[0],
        "QRS": (
            -balanced[1]
            + balanced[2]
            - balanced[3]
        ),
        "T": balanced[4],
    }


def extract_landmarks(waveform):
    amplitude = np.max(np.abs(waveform))
    energy = waveform ** 2
    total = energy.sum()

    if (
        not np.isfinite(total)
        or total <= 1e-12
        or amplitude < 0.005
    ):
        return None

    cumulative = np.cumsum(energy) / total

    onset = np.searchsorted(
        cumulative, 0.025
    )

    offset = np.searchsorted(
        cumulative, 0.975
    )

    peak = np.argmax(np.abs(waveform))

    if not onset <= peak <= offset:
        return None

    if onset == 0 or offset >= len(T) - 1:
        return None

    return {
        "onset": float(T[onset]),
        "peak": float(T[peak]),
        "offset": float(T[offset]),
        "amplitude_uV": float(amplitude * 1000),
        "energy": float(total),
    }


def fit_record(path):
    record = int(path.stem)

    x = load_signal(path)
    peaks, detection_lead = detect_beats(x)

    fits = []
    parameters = []

    for beat_index, peak in enumerate(peaks):
        anchor = peak * 1000.0 / FS

        for j, lead in enumerate(LEADS):
            beat = x[
                peak-PRE:peak+POST,
                j,
            ]

            base = {
                "record": record,
                "lead": lead,
                "beat": beat_index,
                "anchor_ms": anchor,
                "detection_lead": detection_lead,
            }

            try:
                fitted = model.fit_10cdf_beat(beat)

                params = fitted["params"]

                require(
                    fitted["converged"],
                    "Optimizer did not converge.",
                )

                require(
                    np.isfinite(params).all(),
                    "Nonfinite fit.",
                )

                groups = reconstruct_groups(params)

                parameters.append({
                    **base,
                    **{
                        f"p{i}": float(value)
                        for i, value in enumerate(params)
                    },
                })

                for wave in WAVES:
                    estimate = extract_landmarks(
                        groups[wave]
                    )

                    row = {
                        **base,
                        "wave": wave,
                        "fit_success": True,
                        "rmse_uV": (
                            fitted["rmse_mV"] * 1000
                        ),
                        "detected": estimate is not None,
                        "error": "",
                    }

                    for field in LANDMARKS:
                        row[field] = (
                            anchor + estimate[field]
                            if estimate is not None
                            else np.nan
                        )

                    row["amplitude_uV"] = (
                        estimate["amplitude_uV"]
                        if estimate is not None
                        else np.nan
                    )

                    fits.append(row)

            except AssertionError:
                raise

            except Exception as exc:
                for wave in WAVES:
                    fits.append({
                        **base,
                        "wave": wave,
                        "fit_success": False,
                        "detected": False,
                        "onset": np.nan,
                        "peak": np.nan,
                        "offset": np.nan,
                        "rmse_uV": np.nan,
                        "amplitude_uV": np.nan,
                        "error": str(exc),
                    })

    columns = [
        "record", "lead", "beat", "anchor_ms",
        "detection_lead", "wave", "fit_success",
        "rmse_uV", "detected", "error",
        "onset", "peak", "offset", "amplitude_uV",
    ]

    return (
        pd.DataFrame(fits, columns=columns),
        pd.DataFrame(parameters),
        len(peaks),
    )


def pair_qrs(anchors, reference):
    candidates = []

    for i, anchor in enumerate(anchors):
        for j, peak in enumerate(reference):
            distance = abs(anchor - peak)

            if distance <= MATCH_MS:
                candidates.append(
                    (distance, i, j)
                )

    used_predicted = set()
    used_reference = set()
    pairs = []

    for distance, i, j in sorted(candidates):
        if i in used_predicted or j in used_reference:
            continue

        used_predicted.add(i)
        used_reference.add(j)

        pairs.append((i, j))

    return sorted(pairs)


def assign_reference(annotations):
    qrs = annotations[
        annotations.wave == "QRS"
    ].sort_values("peak").reset_index(drop=True)

    groups = []

    for i, row in qrs.iterrows():
        previous = (
            qrs.iloc[i-1].peak
            if i > 0 else -np.inf
        )

        following = (
            qrs.iloc[i+1].peak
            if i+1 < len(qrs) else np.inf
        )

        p = annotations[
            (annotations.wave == "P")
            & (annotations.peak > previous)
            & (annotations.peak < row.peak)
            & (annotations.peak >= row.peak - 400)
        ]

        t = annotations[
            (annotations.wave == "T")
            & (annotations.peak > row.peak)
            & (annotations.peak < following)
            & (annotations.peak <= row.peak + 600)
        ]

        groups.append({
            "QRS": row,
            "P": p.iloc[0] if len(p) == 1 else None,
            "T": t.iloc[0] if len(t) == 1 else None,
        })

    return qrs, groups


def evaluate_record(path, fits):
    record = int(path.stem)

    rows = []
    coverage = []

    for lead in LEADS:
        annotations, incomplete = read_annotations(
            path, lead
        )

        qrs, reference = assign_reference(
            annotations
        )

        current = fits[
            fits.lead == lead
        ]

        anchors = (
            current[["beat", "anchor_ms"]]
            .drop_duplicates()
            .sort_values("beat")
            .reset_index(drop=True)
        )

        pairs = pair_qrs(
            anchors.anchor_ms.to_numpy(),
            qrs.peak.to_numpy(),
        )

        for wave in WAVES:
            eligible = 0
            detected = 0

            for i, j in pairs:
                target = reference[j][wave]

                if target is None:
                    continue

                anchor = anchors.iloc[i].anchor_ms

                if (
                    target.onset < anchor - 250
                    or target.offset > anchor + 197 * 1000 / FS
                ):
                    continue

                eligible += 1

                predicted = current[
                    (current.beat == anchors.iloc[i].beat)
                    & (current.wave == wave)
                ]

                if predicted.empty:
                    continue

                predicted = predicted.iloc[0]

                if not predicted.detected:
                    continue

                detected += 1

                for landmark in LANDMARKS:
                    estimate = float(predicted[landmark])
                    actual = float(target[landmark])

                    rows.append({
                        "record": record,
                        "lead": lead,
                        "beat": int(anchors.iloc[i].beat),
                        "wave": wave,
                        "landmark": landmark,
                        "anchor_ms": anchor,
                        "estimated_ms": estimate,
                        "reference_ms": actual,
                        "relative_ms": estimate - anchor,
                        "error_ms": estimate - actual,
                        "absolute_error_ms": abs(
                            estimate - actual
                        ),
                        "amplitude_uV": predicted.amplitude_uV,
                        "rmse_uV": predicted.rmse_uV,
                    })

            coverage.append({
                "record": record,
                "lead": lead,
                "wave": wave,
                "reference_waves": int(
                    (annotations.wave == wave).sum()
                ),
                "incomplete_annotations": incomplete,
                "annotated_QRS": len(qrs),
                "automatic_QRS": len(anchors),
                "matched_QRS": len(pairs),
                "eligible": eligible,
                "detected": detected,
            })

    return rows, coverage


def interval_results(frame):
    rows = []

    for keys, g in frame.groupby(
        ["record", "lead", "beat"]
    ):
        lookup = {
            (r.wave, r.landmark): r
            for r in g.itertuples()
        }

        definitions = {
            "P_duration": (
                ("P", "onset"),
                ("P", "offset"),
            ),
            "QRS_duration": (
                ("QRS", "onset"),
                ("QRS", "offset"),
            ),
            "T_duration": (
                ("T", "onset"),
                ("T", "offset"),
            ),
            "PR": (
                ("P", "onset"),
                ("QRS", "onset"),
            ),
            "QT": (
                ("QRS", "onset"),
                ("T", "offset"),
            ),
        }

        for name, (left, right) in definitions.items():
            if left not in lookup or right not in lookup:
                continue

            actual = (
                lookup[right].reference_ms
                - lookup[left].reference_ms
            )

            predicted = (
                lookup[right].estimated_ms
                - lookup[left].estimated_ms
            )

            rows.append({
                "record": keys[0],
                "lead": keys[1],
                "beat": keys[2],
                "interval": name,
                "reference_ms": actual,
                "estimated_ms": predicted,
                "error_ms": predicted - actual,
                "absolute_error_ms": abs(
                    predicted - actual
                ),
            })

    return pd.DataFrame(rows)


def add_timing_control(frame):
    frame = frame.copy()

    frame["control_ms"] = np.nan

    for _, subset in frame.groupby(
        ["lead", "wave", "landmark"]
    ):
        # Each recording contributes one timing estimate.
        medians = subset.groupby(
            "record"
        ).relative_ms.median()

        for record, g in subset.groupby("record"):
            remaining = medians.drop(record)

            if remaining.empty:
                continue

            frame.loc[g.index, "control_ms"] = (
                g.anchor_ms + remaining.median()
            )

    frame["control_absolute_error_ms"] = (
        frame.control_ms - frame.reference_ms
    ).abs()

    frame["improvement_ms"] = (
        frame.control_absolute_error_ms
        - frame.absolute_error_ms
    )

    return frame


def summarize(frame, keys):
    rows = []

    for group, data in frame.groupby(keys):
        if not isinstance(group, tuple):
            group = (group,)

        errors = data.error_ms.to_numpy()
        absolute = np.abs(errors)

        rows.append({
            **dict(zip(keys, group)),
            "records": data.record.nunique(),
            "observations": len(data),
            "median_absolute_ms": np.median(absolute),
            "mean_absolute_ms": absolute.mean(),
            "bias_ms": errors.mean(),
            "p95_absolute_ms": np.quantile(
                absolute, 0.95
            ),
            "within_10ms_pct": 100 * (
                absolute <= 10
            ).mean(),
            "within_20ms_pct": 100 * (
                absolute <= 20
            ).mean(),
            "within_40ms_pct": 100 * (
                absolute <= 40
            ).mean(),
        })

    return pd.DataFrame(rows)


def bootstrap_control(frame):
    rng = np.random.default_rng(42)

    rows = []

    groups = list(
        frame.groupby(["wave", "landmark"])
    )

    tail = 0.025 / len(groups)

    for (wave, landmark), g in groups:
        # Aggregate repeated beats and leads by record.
        per_record = g.groupby(
            "record"
        ).improvement_ms.mean().dropna()

        values = per_record.to_numpy()

        if len(values) < 2:
            continue

        draws = np.empty(N_BOOT)

        for start in range(0, N_BOOT, 500):
            stop = min(start + 500, N_BOOT)

            indices = rng.integers(
                len(values),
                size=(stop-start, len(values)),
            )

            draws[start:stop] = (
                values[indices].mean(axis=1)
            )

        lo, hi, alo, ahi = np.quantile(
            draws,
            [0.025, 0.975, tail, 1-tail],
        )

        rows.append({
            "wave": wave,
            "landmark": landmark,
            "records": len(values),
            "mean_improvement_ms": values.mean(),
            "records_improved_pct": (
                100 * (values > 0).mean()
            ),
            "lower_95": lo,
            "upper_95": hi,
            "adjusted_lower": alo,
            "adjusted_upper": ahi,
            "adjusted_favors_TCG": alo > 0,
        })

    return pd.DataFrame(rows)


def main():
    start = perf_counter()

    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / "run.lock").open("a")

    try:
        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError:
        raise RuntimeError(
            "LUDB experiment already running."
        )

    records = locate_records()

    digest = sha256(Path(__file__).read_bytes())

    digest.update(
        Path(model.__file__).read_bytes()
    )

    digest.update(
        Path(model.fit.__file__).read_bytes()
    )

    for path in records:
        for item in [
            path,
            path.with_suffix(".dat"),
            *[
                path.with_suffix(
                    "." + annotation_extension(path, lead)
                )
                for lead in LEADS
            ],
        ]:
            digest.update(item.read_bytes())

    from experiments.output_directory import output_directory
    output = output_directory('physiological_validation', digest.hexdigest()[:20])

    checkpoints = output / "checkpoints"
    parameters = output / "parameters"

    checkpoints.mkdir(
        parents=True,
        exist_ok=True,
    )

    parameters.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== LUDB PHYSIOLOGICAL VALIDATION ===")
    print(f"Records: {len(records)}")
    print(f"Leads: {LEADS}")
    print(f"Output: {output}")

    if (output / "DONE.txt").exists():
        print("Already completed.")
        return

    configuration = {
        "leads": LEADS,
        "sampling_hz": FS,
        "energy_quantiles": [0.025, 0.975],
        "minimum_amplitude_uV": 5,
        "qrs_matching_ms": MATCH_MS,
        "bootstrap_draws": N_BOOT,
        "solver": "original_10cdf",
        "record_count": len(records),
    }

    (output / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    existing = len(list(checkpoints.glob("*.csv")))

    print(f"Existing checkpoints: {existing}")

    new_times = []

    # All predicted landmarks are generated independently
    # before loading reference annotations for evaluation.
    for i, path in enumerate(records):
        destination = checkpoints / f"{path.stem}.csv"

        if destination.exists():
            continue

        begin = perf_counter()

        fits, params, count = fit_record(path)

        if not params.empty:
            save_csv(
                params,
                parameters / f"{path.stem}.csv",
            )

        save_csv(fits, destination)

        new_times.append(perf_counter() - begin)

        completed = existing + len(new_times)

        remaining = len(records) - completed

        eta = np.mean(new_times) * remaining / 60

        print(
            f"SAVED {completed}/{len(records)} | "
            f"record {path.stem} | "
            f"{count} beats | "
            f"{(perf_counter()-start)/60:.2f} min | "
            f"ETA={eta:.1f} min",
            flush=True,
        )

    print("\n=== INDEPENDENT ANNOTATION EVALUATION ===")

    rows = []
    coverage = []
    all_fits = []

    for path in records:
        fits = pd.read_csv(
            checkpoints / f"{path.stem}.csv"
        )

        all_fits.append(fits)

        result, counts = evaluate_record(
            path, fits
        )

        rows.extend(result)
        coverage.extend(counts)

    frame = pd.DataFrame(rows)

    require(
        not frame.empty,
        "No eligible matched landmarks.",
    )

    frame = add_timing_control(frame)

    coverage = pd.DataFrame(coverage)
    fits = pd.concat(all_fits, ignore_index=True)

    intervals = interval_results(frame)

    overall = summarize(
        frame,
        ["wave", "landmark"],
    )

    by_lead = summarize(
        frame,
        ["lead", "wave", "landmark"],
    )

    interval_summary = summarize(
        intervals,
        ["interval"],
    )

    bootstrap = bootstrap_control(frame)

    cov = coverage.groupby("wave")[
        [
            "reference_waves",
            "eligible",
            "detected",
        ]
    ].sum()

    cov["conditional_detection_pct"] = (
        100 * cov.detected
        / cov.eligible.replace(0, np.nan)
    )

    cov["reference_coverage_pct"] = (
        100 * cov.detected
        / cov.reference_waves.replace(0, np.nan)
    )

    tables = {
        "landmark_observations.csv": frame,
        "landmark_summary.csv": overall,
        "landmark_by_lead.csv": by_lead,
        "interval_observations.csv": intervals,
        "interval_summary.csv": interval_summary,
        "coverage_by_record.csv": coverage,
        "coverage_summary.csv": cov.reset_index(),
        "timing_control_bootstrap.csv": bootstrap,
        "fit_results.csv": fits,
    }

    for filename, table in tables.items():
        save_csv(table, output / filename)

    print("\n=== LANDMARK AGREEMENT ===")
    print(overall.round(3).to_string(index=False))

    print("\n=== INTERVAL AGREEMENT ===")
    print(interval_summary.round(3).to_string(index=False))

    print("\n=== ANNOTATION COVERAGE ===")
    print(cov.round(3).to_string())

    print("\n=== PAIRED TIMING CONTROL ===")
    print("Positive improvements favor TCG.")
    print(bootstrap.round(4).to_string(index=False))

    unique_fits = fits.drop_duplicates(
        ["record", "lead", "beat"]
    )

    successes = unique_fits.fit_success.eq(True).sum()

    print("\n=== FIT QUALITY ===")
    print(f"Attempted fits: {len(unique_fits):,}")
    print(f"Successful fits: {successes:,}")
    print(f"Failed fits: {len(unique_fits)-successes:,}")
    print(f"Matched landmarks: {len(frame):,}")

    elapsed = perf_counter() - start

    (output / "DONE.txt").write_text(
        f"Records processed: {len(records)}\n"
        f"Matches: {len(frame)}\n"
        f"Successful fits: {successes}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed/60:.2f} minutes")
    print(f"DONE | {output}")


if __name__ == "__main__":
    main()