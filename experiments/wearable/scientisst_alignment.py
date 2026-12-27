"""Evaluate calibrated electrode polarity, timing and wearable reconstruction."""

import fcntl
import time
from datetime import datetime
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.signal import resample_poly
from wfdb import processing

from experiments.wearable import scientisst_emg as s


MODEL = import_module("preprocessing.10cdfmodel")

BASE = Path("results/scientisst_alignment_v3")
FS = 500
MAX_LAG = 25
BOOTSTRAPS = 10000
SEED = 31003


def align(dry, gel, lag, sign):
    # Positive lag advances the dry recording relative to gel.
    start = MAX_LAG
    end = dry.shape[-1] - MAX_LAG

    return (
        sign * dry[..., start + lag:end + lag],
        gel[..., start:end],
    )


def correlation(x, y):
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)

    return np.sum(x * y, axis=-1) / np.maximum(
        np.sqrt(
            np.sum(x * x, axis=-1)
            * np.sum(y * y, axis=-1)
        ),
        1e-12,
    )


def calibrate(dry, gel):
    # Estimate one fixed polarity and lag per participant.
    scores = []

    for lag in range(-MAX_LAG, MAX_LAG + 1):
        x, y = align(dry, gel, lag, 1)

        score = float(
            np.median(correlation(x, y))
        )

        scores.append((abs(score), score, lag))

    _, score, lag = max(
        scores,
        key=lambda item: (
            item[0], -abs(item[2])
        ),
    )

    sign = 1 if score >= 0 else -1

    return sign, lag, abs(score)


def paired_bootstrap(values):
    rng = np.random.default_rng(SEED)

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 2:
        return np.nan, np.nan, np.nan

    draws = rng.choice(
        values,
        size=(BOOTSTRAPS, len(values)),
        replace=True,
    ).mean(axis=1)

    lower, upper = np.percentile(
        draws, [2.5, 97.5]
    )

    return values.mean(), lower, upper


def beat_reconstruction(dry, gel):
    # Use a common reference time for both electrode views.
    dry = resample_poly(dry, 18, 25)
    gel = resample_poly(gel, 18, 25)

    peaks = processing.xqrs_detect(
        sig=gel,
        fs=360,
        verbose=False,
    )

    peaks = peaks[
        (peaks >= 90)
        & (peaks + 198 <= len(gel))
    ]

    if not len(peaks):
        raise ValueError("No complete gel beat")

    peak = peaks[
        np.argmin(np.abs(peaks - len(gel) / 2))
    ]

    x = dry[peak - 90:peak + 198]
    y = gel[peak - 90:peak + 198]

    fitted = MODEL.fit_10cdf_beat(x)

    if not fitted["converged"]:
        raise ValueError("TCG did not converge")

    reconstruction = fitted["fitted_mV"]

    return {
        "raw_rmse_uV": 1000 * s.rms(x - y),
        "tcg_rmse_uV": 1000 * s.rms(reconstruction - y),
        "raw_correlation": correlation(x, y),
        "tcg_correlation": correlation(reconstruction, y),
        "raw_qrs_uV": 1000 * s.rms(
            x[68:120] - y[68:120]
        ),
        "tcg_qrs_uV": 1000 * s.rms(
            reconstruction[68:120] - y[68:120]
        ),
    }


def analyze(path, pid):
    chest = s.edf(
        path,
        [
            "ecg:dry",
            "ecg:gel",
            "acc_chest:x",
            "acc_chest:y",
            "acc_chest:z",
        ],
    )

    arm = s.edf(
        path.with_name("scientisst_forearm.edf"),
        ["emg"],
    )

    shared = chest[2].keys() & arm[2].keys()

    offsets = [
        chest[2][event][0] - arm[2][event][0]
        for event in shared
        if len(chest[2][event]) == 1
        and len(arm[2][event]) == 1
    ]

    if len(offsets) < 2 or np.ptp(offsets) > 0.25:
        raise ValueError("Unverified device synchronization")

    offset = float(np.median(offsets))

    c = s.windows(chest, 0)
    e = s.windows(arm, offset)

    common = sorted(c.keys() & e.keys())

    if len(common) < 50:
        raise ValueError("Insufficient shared windows")

    x = np.stack([c[i] for i in common])
    emg = np.stack([e[i][0] for i in common])

    dry, gel = s.band(
        x[:, :2], 0.5, 40
    ).transpose(1, 0, 2)

    motion = np.linalg.norm(
        s.rms(s.band(x[:, 2:], 0.5, 20)),
        axis=1,
    )

    muscle = s.rms(s.band(emg, 30, 200))

    valid = (
        np.ptp(x[:, :2], axis=2) > 0.001
    ).all(axis=1)

    valid &= np.ptp(emg, axis=1) > 0.001
    valid &= s.rms(dry) > 0.001
    valid &= s.rms(gel) > 0.001

    indices = np.flatnonzero(valid)

    if len(indices) < 50:
        raise ValueError("Insufficient valid windows")

    split = max(10, int(len(indices) * 0.20))

    calibration = indices[:split]
    test = indices[split:]

    sign, lag, score = calibrate(
        dry[calibration],
        gel[calibration],
    )

    # Apply the locked calibration to the remaining recording.
    original, reference = align(
        dry[test], gel[test], 0, 1
    )

    polarity, _ = align(
        dry[test], gel[test], 0, sign
    )

    corrected, reference = align(
        dry[test], gel[test], lag, sign
    )

    frame = pd.DataFrame({
        "pid": pid,
        "time_s": np.asarray(common)[test] / FS,
        "motion": motion[test],
        "emg": muscle[test],
        "original_error": 1000 * s.rms(
            original - reference
        ),
        "polarity_error": 1000 * s.rms(
            polarity - reference
        ),
        "disagreement": 1000 * s.rms(
            corrected - reference
        ),
        "original_corr": correlation(
            original, reference
        ),
        "polarity_corr": correlation(
            polarity, reference
        ),
        "corrected_corr": correlation(
            corrected, reference
        ),
    })

    summary = {
        "pid": pid,
        "shared": len(common),
        "valid": len(indices),
        "calibration": len(calibration),
        "held_out": len(test),
        "polarity": sign,
        "lag_ms": lag * 1000 / FS,
        "calibration_score": score,
        "original_rmse": frame.original_error.median(),
        "corrected_rmse": frame.disagreement.median(),
        "original_corr": frame.original_corr.median(),
        "corrected_corr": frame.corrected_corr.median(),
    }

    # Sample held-out windows uniformly across recording time.
    chosen = np.unique(
        np.linspace(
            0, len(test) - 1,
            min(24, len(test)),
            dtype=int,
        )
    )

    beats = []
    failures = []

    for i in chosen:
        try:
            measures = beat_reconstruction(
                corrected[i], reference[i]
            )

            beats.append({
                "pid": pid,
                "time_s": frame.time_s.iloc[i],
                **measures,
            })

        except Exception as exc:
            failures.append({
                "pid": pid,
                "time_s": frame.time_s.iloc[i],
                "error": f"{type(exc).__name__}: {exc}",
            })

    return frame, summary, beats, failures


def main():
    start = time.perf_counter()

    BASE.mkdir(parents=True, exist_ok=True)

    lock = (BASE / ".lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    output = BASE / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output.mkdir()

    print("=== SCIENTISST-3 CALIBRATED ELECTRODE AGREEMENT ===")
    print("Output:", output)

    # Confirm lag and polarity conventions before processing recordings.
    rng = np.random.default_rng(SEED)
    reference = rng.normal(size=(12, 2000))
    dry = -np.roll(reference, 7, axis=1)

    sign, lag, score = calibrate(dry, reference)

    if sign != -1 or lag != 7 or score < 0.999:
        raise RuntimeError("Synthetic calibration failed.")

    print("PASS | Synthetic polarity and lag recovery")

    files = sorted(
        s.ROOT.rglob("scientisst_chest.edf")
    )

    if not files:
        raise FileNotFoundError(s.ROOT)

    frames = []
    participants = []
    beats = []
    failures = []
    exclusions = []

    for i, path in enumerate(files, 1):
        pid = f"S{i:02d}"

        print(f"RUNNING | {pid} | {i}/{len(files)}")

        try:
            frame, summary, records, errors = analyze(
                path, pid
            )

            frames.append(frame)
            participants.append(summary)
            beats.extend(records)
            failures.extend(errors)

            print(
                f"SAVED | {pid} | "
                f"polarity={summary['polarity']} | "
                f"lag={summary['lag_ms']:.1f} ms | "
                f"corr={summary['original_corr']:.3f}"
                f" -> {summary['corrected_corr']:.3f} | "
                f"fits={len(records)}"
            )

        except Exception as exc:
            exclusions.append({
                "pid": pid,
                "error": f"{type(exc).__name__}: {exc}",
            })

            print("SKIP |", pid, type(exc).__name__, exc)

    pd.DataFrame(exclusions).to_csv(
        output / "exclusions.csv", index=False
    )

    pd.DataFrame(failures).to_csv(
        output / "fit_failures.csv", index=False
    )

    if len(participants) < 5:
        raise RuntimeError("Insufficient verified participants.")

    table = pd.DataFrame(participants)
    data = pd.concat(frames, ignore_index=True)

    table.to_csv(
        output / "participants.csv", index=False
    )

    data.to_csv(
        output / "held_out_windows.csv", index=False
    )

    print("\n=== HELD-OUT ELECTRODE AGREEMENT ===")
    print(table.round(4).to_string(index=False))

    print("\n=== POLARITY AND TIMING SUMMARY ===")
    print("Participants:", len(table))
    print("Polarity reversed:", (table.polarity == -1).sum())
    print("Held-out windows:", len(data))

    for name, difference in (
        (
            "RMSE reduction (uV)",
            table.original_rmse - table.corrected_rmse,
        ),
        (
            "Correlation improvement",
            table.corrected_corr - table.original_corr,
        ),
    ):
        mean, low, high = paired_bootstrap(difference)

        print(
            f"{name}: {mean:.6f} | "
            f"95% CI [{low:.6f}, {high:.6f}]"
        )

    if beats:
        reconstructed = pd.DataFrame(beats)

        reconstructed.to_csv(
            output / "reconstruction.csv",
            index=False,
        )

        participant_metrics = reconstructed.groupby(
            "pid"
        ).median(numeric_only=True)

        participant_metrics.to_csv(
            output / "reconstruction_by_participant.csv"
        )

        print("\n=== CALIBRATED TCG RECONSTRUCTION ===")
        print(
            participant_metrics.mean()
            .round(5).to_string()
        )

        differences = (
            participant_metrics.raw_rmse_uV
            - participant_metrics.tcg_rmse_uV
        )

        mean, low, high = paired_bootstrap(differences)

        print(
            f"TCG RMSE improvement: {mean:.5f} uV | "
            f"95% CI [{low:.5f}, {high:.5f}]"
        )

    else:
        raise RuntimeError("No successful held-out TCG fits.")

    # Repeat the identical EMG regression with corrected disagreement.
    delayed = data[
        ["pid", "time_s", "emg"]
    ].rename(columns={"emg": "shifted"})

    delayed["time_s"] += 60

    matched = data.merge(
        delayed,
        on=["pid", "time_s"],
        validate="one_to_one",
    )

    matched = matched[
        matched.groupby("pid").pid.transform("size") >= 20
    ]

    if matched.pid.nunique() >= 5:
        print("\n=== CORRECTED EMG ANALYSIS ===")

        s.OUT = output
        s.compare(matched)

    else:
        print("Insufficient participants for corrected EMG analysis.")

    elapsed = (time.perf_counter() - start) / 60

    (output / "DONE.txt").write_text(
        f"Participants: {len(table)}\n"
        f"Held-out windows: {len(data)}\n"
        f"Successful fits: {len(beats)}\n"
        f"Failed fits: {len(failures)}\n"
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Successful TCG fits:", len(beats))
    print("Failed TCG fits:", len(failures))
    print("Excluded participants:", len(exclusions))
    print("Original recordings unchanged.")
    print(f"Elapsed: {elapsed:.2f} minutes")
    print("DONE |", output)


if __name__ == "__main__":
    main()
