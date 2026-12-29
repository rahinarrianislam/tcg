"""A1/A2 accelerated fitting and C1/C2 compression benchmark."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import io
import json
import time
import fcntl
import hashlib
import subprocess

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy
import wfdb

from scipy.special import ndtr
from scipy.optimize import least_squares
from scipy.signal import (
    resample_poly,
    iirnotch,
    butter,
    filtfilt,
)

from preprocessing.tcg_tensor import model, fit


ROOT = Path("results/extraction_compression_v1")

MATCHED = Path(
    "results/commercial/matched_cohort.csv"
)

LEADS = ["II", "V1", "V5"]

CLASSES = (
    "CD",
    "HYP",
    "MI",
    "NORM",
    "STTC",
)

SEED = 42

COMPRESSION_PER_CLASS = 100
TIMING_PER_CLASS = 10

MODES = ("base", "A1", "A2")

T = fit.T_AX

SIGNS = np.array(
    [1, -1, 1, -1, 1]
)[:, None]

DIRECTION = np.array(
    [1, 1, 1, 1, -1]
)[:, None]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def save_csv(frame, path):
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def terms(p):
    k, h, m, n, s, t = (
        p[:30]
        .reshape(5, 6)
        .T[:, :, None]
    )

    a = DIRECTION * (T - m) / s
    b = DIRECTION * (T - n) / t

    return k, h, s, t, a, b


def waveform(p):
    k, h, s, t, a, b = terms(p)

    return (
        SIGNS * (
            k * ndtr(a)
            - h * ndtr(b)
        )
    ).sum(axis=0) + p[30]


def jacobian(p):
    k, h, s, t, a, b = terms(p)

    f = (
        -SIGNS
        * k
        * np.exp(-0.5 * a * a)
        / np.sqrt(2 * np.pi)
        / s
    )

    g = (
        SIGNS
        * h
        * np.exp(-0.5 * b * b)
        / np.sqrt(2 * np.pi)
        / t
    )

    J = np.zeros((293, 31))

    J[:288, :30] = np.stack(
        [
            SIGNS * ndtr(a),
            -SIGNS * ndtr(b),
            DIRECTION * f,
            DIRECTION * g,
            a * f,
            b * g,
        ],
        axis=1,
    ).reshape(30, 288).T

    J[:288, 30] = 1

    # Retain the original paired-weight penalties.
    J[288:, 0:30:6] = 10 * np.eye(5)
    J[288:, 1:30:6] = -10 * np.eye(5)

    return J


def residual(p, x):
    return np.r_[
        waveform(p) - x,
        10 * (
            p[:30:6] - p[1:30:6]
        ),
    ]


def verify_mathematics():
    rng = np.random.default_rng(SEED)

    worst_waveform = 0.0
    worst_jacobian = 0.0

    for _ in range(20):
        p = np.array([
            0.15, 0.15, -160, -140, 15, 15,
            0.25, 0.25, -30, -20, 6, 6,
            1.00, 1.00, -8, 10, 6, 6,
            0.35, 0.35, 25, 40, 8, 8,
            0.40, 0.40, 280, 220, 30, 45,
            0.0,
        ], dtype=float)

        waves = p[:30].reshape(5, 6)

        waves[:, :2] *= rng.uniform(
            0.5, 1.5, size=(5, 2)
        )

        waves[:, 2:4] += rng.uniform(
            -2, 2, size=(5, 2)
        )

        waves[:, 4:6] *= rng.uniform(
            0.8, 1.2, size=(5, 2)
        )

        p[30] = rng.uniform(-0.2, 0.2)

        expected = model.model_10cdf(T, p)
        observed = waveform(p)

        np.testing.assert_allclose(
            expected,
            observed,
            atol=1e-10,
            rtol=1e-10,
        )

        worst_waveform = max(
            worst_waveform,
            np.max(np.abs(expected - observed)),
        )

        step = 1e-5

        numerical = np.column_stack([
            (
                residual(p + v, expected)
                - residual(p - v, expected)
            ) / (2 * step)
            for v in np.eye(31) * step
        ])

        analytical = jacobian(p)

        np.testing.assert_allclose(
            numerical,
            analytical,
            atol=1e-7,
            rtol=1e-5,
        )

        worst_jacobian = max(
            worst_jacobian,
            np.max(np.abs(
                numerical - analytical
            )),
        )

    print("\n=== MATHEMATICAL VERIFICATION ===")
    print("PASS | Vectorized waveform")
    print("PASS | Analytical Jacobian")
    print(f"Maximum waveform difference: {worst_waveform:.3e}")
    print(f"Maximum derivative difference: {worst_jacobian:.3e}")


def timed_fit(x, mode):
    # Reuse original initialization, bounds and tolerances.
    def solve(original, x0, **kwargs):
        def fun(p):
            return residual(p, x)

        if mode == "A2":
            kwargs["jac"] = jacobian

        return least_squares(
            original if mode == "base" else fun,
            x0,
            **kwargs,
        )

    # Temporary process-local substitution.
    with patch.object(
        model,
        "least_squares",
        solve,
    ):
        start = time.perf_counter()

        result = model.fit_10cdf_beat(x)

        elapsed = time.perf_counter() - start

    return elapsed, result


def rms(x):
    return 1000 * np.sqrt(
        np.mean(x * x, axis=-1)
    )


def get_record(ecg_id, metadata):
    path = (
        model.DATA
        / metadata.loc[ecg_id, "filename_hr"]
    )

    x, header = wfdb.rdsamp(str(path))

    require(
        header["fs"] == 500,
        "Unexpected source sampling frequency.",
    )

    columns = [
        header["sig_name"].index(lead)
        for lead in LEADS
    ]

    x = x[:, columns]

    # Match the production preprocessing pipeline.
    x = resample_poly(x, 18, 25, axis=0)

    b, a = iirnotch(50, 30, 360)

    x = filtfilt(
        b, a, x, axis=0
    )

    b, a = butter(
        1,
        [0.5, 45],
        fs=360,
        btype="bandpass",
    )

    return filtfilt(
        b, a, x, axis=0
    )


def select_cohort():
    cohort = pd.read_csv(MATCHED)

    cohort = cohort[
        cohort.strat_fold.between(1, 7)
        & cohort.split.eq("train")
    ].copy()

    require(
        cohort.ecg_id.is_unique,
        "Duplicate ECG IDs.",
    )

    selected = []
    used_patients = set()

    for j, label in enumerate(CLASSES):
        candidates = cohort[
            cohort.label.eq(label)
            & ~cohort.patient_id.isin(used_patients)
        ]

        candidates = (
            candidates.sample(
                frac=1,
                random_state=SEED + j,
            )
            .drop_duplicates("patient_id")
            .head(COMPRESSION_PER_CLASS)
            .copy()
        )

        require(
            len(candidates) == COMPRESSION_PER_CLASS,
            f"Insufficient records: {label}",
        )

        candidates["timing"] = (
            np.arange(len(candidates))
            < TIMING_PER_CLASS
        )

        used_patients.update(
            candidates.patient_id
        )

        selected.append(candidates)

    frame = pd.concat(
        selected,
        ignore_index=True,
    )

    require(
        frame.patient_id.is_unique,
        "Repeated patient in benchmark.",
    )

    require(
        len(frame) == 500,
        "Unexpected benchmark size.",
    )

    require(
        frame.timing.sum() == 50,
        "Unexpected timing cohort size.",
    )

    return frame


def extract_parameters(data):
    tensor = data["tensor"]
    baseline = data["baseline_mV"]
    peaks = data["qrs_samples"]

    count = len(peaks)

    require(
        tensor.shape == (3, 10, 3, count),
        "Invalid tensor shape.",
    )

    require(
        baseline.shape == (3, count),
        "Invalid baseline shape.",
    )

    p = (
        tensor.transpose(0, 3, 1, 2)
        .reshape(3, count, 5, 2, 3)
    )

    p = (
        p.transpose(0, 1, 2, 4, 3)
        .reshape(3 * count, 30)
    )

    return np.column_stack(
        (p, baseline.ravel())
    )


def benchmark_record(
    ecg_id,
    label,
    metadata,
    timing,
):
    path = Path(
        f"tcg_tensor_{ecg_id}.npz"
    )

    with np.load(
        path,
        allow_pickle=False,
    ) as z:
        data = {
            key: z[key]
            for key in z.files
        }

    require(
        data["ecg_id"].item() == ecg_id,
        "ECG identifier mismatch.",
    )

    require(
        list(data["leads"]) == LEADS,
        "Lead order mismatch.",
    )

    require(
        data["sampling_hz"].item() == 360,
        "Sampling rate mismatch.",
    )

    require(
        data["converged"].all(),
        f"Historical nonconvergence: {ecg_id}",
    )

    peaks = data["qrs_samples"]
    count = len(peaks)

    x = get_record(ecg_id, metadata)

    require(
        count > 0
        and peaks.min() >= 90
        and peaks.max() + 198 <= len(x),
        "Invalid beat boundaries.",
    )

    p = extract_parameters(data)

    beats = np.stack(
        [
            x[q - 90:q + 198].T
            for q in peaks
        ],
        axis=1,
    ).reshape(-1, 288)

    ref = np.stack([
        waveform(v) for v in p
    ])

    # Confirm alignment against historical fit errors.
    np.testing.assert_allclose(
        rms(ref - beats),
        1000 * data["rmse_mV"].ravel(),
        atol=0.01,
        rtol=1e-5,
    )

    coverage = np.zeros(
        len(x),
        dtype=bool,
    )

    for q in peaks:
        coverage[q - 90:q + 198] = True

    compression_rows = []

    for dtype in (
        "float64",
        "float32",
        "float16",
    ):
        payload = dict(data)

        for key in (
            "tensor",
            "baseline_mV",
        ):
            payload[key] = data[key].astype(dtype)

        # Measure compressed size without modifying archives.
        buffer = io.BytesIO()

        np.savez_compressed(
            buffer,
            **payload,
        )

        quantized = (
            p.astype(dtype)
            .astype(np.float64)
        )

        prediction = np.stack([
            waveform(v) for v in quantized
        ])

        additional = rms(prediction - ref)
        total = rms(prediction - beats)

        require(
            np.isfinite(additional).all()
            and np.isfinite(total).all(),
            "Invalid compression error.",
        )

        compression_rows.append({
            "ecg_id": ecg_id,
            "label": label,
            "dtype": dtype,
            "beats": count,
            "lead_beats": len(beats),

            "archive_bytes": path.stat().st_size,
            "repacked_bytes": buffer.tell(),
            "parameter_bytes": (
                p.size * np.dtype(dtype).itemsize
            ),

            "window_int16_bytes": beats.size * 2,

            "continuous_360hz_int16_bytes": (
                x.size * 2
            ),

            "continuous_500hz_int16_bytes": (
                5000 * 3 * 2
            ),

            "coverage_pct": (
                100 * coverage.mean()
            ),

            "quant_median_uV": np.median(additional),
            "quant_mean_uV": np.mean(additional),
            "quant_p95_uV": np.quantile(additional, 0.95),
            "quant_max_uV": additional.max(),

            "total_median_uV": np.median(total),
            "total_max_uV": total.max(),

            "max_abs_voltage_delta_uV": (
                1000 * np.abs(prediction - ref).max()
            ),
        })

    timing_rows = []

    if timing:
        rng = np.random.default_rng(
            [SEED, ecg_id]
        )

        for j, lead in enumerate(LEADS):
            beat = beats[
                j * count + count // 2
            ]

            # Randomize method order to reduce timing bias.
            runs = {
                mode: timed_fit(beat, mode)
                for mode in rng.permutation(MODES)
            }

            base_time, base = runs["base"]

            for mode, (elapsed, result) in runs.items():
                delta = (
                    result["params"]
                    - base["params"]
                )

                wave_delta = (
                    result["fitted_mV"]
                    - base["fitted_mV"]
                )

                timing_rows.append({
                    "ecg_id": ecg_id,
                    "label": label,
                    "lead": lead,
                    "mode": mode,

                    "runtime_ms": elapsed * 1000,
                    "speedup": base_time / elapsed,

                    "converged": bool(
                        result["converged"]
                    ),

                    "rmse_uV": (
                        result["rmse_mV"] * 1000
                    ),

                    "rmse_delta_uV": (
                        abs(
                            result["rmse_mV"]
                            - base["rmse_mV"]
                        ) * 1000
                    ),

                    "wave_delta_uV": rms(wave_delta),

                    "max_wave_delta_uV": (
                        1000 * np.abs(wave_delta).max()
                    ),

                    "max_weight_delta_mV": (
                        np.abs(
                            delta[:30]
                            .reshape(5, 6)[:, :2]
                        ).max()
                    ),

                    "max_midpoint_delta_ms": (
                        np.abs(
                            delta[:30]
                            .reshape(5, 6)[:, 2:4]
                        ).max()
                    ),

                    "max_spread_delta_ms": (
                        np.abs(
                            delta[:30]
                            .reshape(5, 6)[:, 4:6]
                        ).max()
                    ),
                })

    return compression_rows, timing_rows


def summarize(compression, timing, output):
    print("\n=== EXTRACTION SPEED ===")

    speed = timing.groupby("mode").agg(
        fits=("ecg_id", "size"),
        median_ms=("runtime_ms", "median"),
        mean_ms=("runtime_ms", "mean"),
        p95_ms=(
            "runtime_ms",
            lambda x: x.quantile(0.95),
        ),
        median_speedup=("speedup", "median"),
        converged=("converged", "sum"),
        median_rmse_uV=("rmse_uV", "median"),
        max_rmse_delta_uV=("rmse_delta_uV", "max"),
        max_wave_delta_uV=("wave_delta_uV", "max"),
    )

    print(speed.round(7).to_string())

    speed.to_csv(
        output / "speed_summary.csv"
    )

    print("\n=== SPEED BY DIAGNOSTIC CLASS ===")

    by_class = timing.groupby(
        ["label", "mode"]
    ).agg(
        median_ms=("runtime_ms", "median"),
        median_speedup=("speedup", "median"),
        median_rmse_uV=("rmse_uV", "median"),
        max_wave_delta_uV=("wave_delta_uV", "max"),
    )

    print(by_class.round(6).to_string())

    by_class.to_csv(
        output / "speed_by_class.csv"
    )

    print("\n=== PARAMETER STABILITY ===")

    stability = timing.groupby("mode")[
        [
            "max_weight_delta_mV",
            "max_midpoint_delta_ms",
            "max_spread_delta_ms",
            "wave_delta_uV",
        ]
    ].quantile([0.5, 0.95, 0.99, 1.0])

    print(stability.round(8).to_string())

    stability.to_csv(
        output / "parameter_stability.csv"
    )

    print("\n=== COMPRESSION AND DISTORTION ===")

    summary = compression.groupby("dtype").agg(
        ECGs=("ecg_id", "size"),
        lead_beats=("lead_beats", "sum"),
        original_bytes=("archive_bytes", "sum"),
        repacked_bytes=("repacked_bytes", "sum"),
        parameter_bytes=("parameter_bytes", "sum"),
        window_bytes=("window_int16_bytes", "sum"),
        continuous_bytes=(
            "continuous_360hz_int16_bytes",
            "sum",
        ),
        median_coverage_pct=("coverage_pct", "median"),
        median_quant_uV=("quant_median_uV", "median"),
        worst_quant_uV=("quant_max_uV", "max"),
        median_total_uV=("total_median_uV", "median"),
        worst_voltage_delta_uV=(
            "max_abs_voltage_delta_uV",
            "max",
        ),
    )

    summary["window_to_parameters"] = (
        summary.window_bytes
        / summary.parameter_bytes
    )

    summary["continuous_to_archive_bytes"] = (
        summary.continuous_bytes
        / summary.repacked_bytes
    )

    summary["archive_savings_pct"] = (
        100 * (
            1 - summary.repacked_bytes
            / summary.original_bytes
        )
    )

    print(summary.round(7).to_string())

    summary.to_csv(
        output / "compression_summary.csv"
    )

    print("\n=== COMPRESSION BY CLASS ===")

    by_class = compression.groupby(
        ["label", "dtype"]
    ).agg(
        median_quant_uV=("quant_median_uV", "median"),
        worst_quant_uV=("quant_max_uV", "max"),
        median_total_uV=("total_median_uV", "median"),
        median_coverage_pct=("coverage_pct", "median"),
    )

    print(by_class.round(7).to_string())

    by_class.to_csv(
        output / "compression_by_class.csv"
    )

    # Resample ECGs while retaining all three leads.
    print("\n=== PAIRED SPEEDUP BOOTSTRAP ===")

    table = timing.pivot(
        index=["ecg_id", "lead"],
        columns="mode",
        values="runtime_ms",
    )

    rng = np.random.default_rng(SEED)

    rows = []

    for mode in ("A1", "A2"):
        ratios = (
            table["base"] / table[mode]
        ).groupby(level="ecg_id").median()

        values = ratios.to_numpy()

        draws = rng.integers(
            len(values),
            size=(10000, len(values)),
        )

        distribution = np.median(
            values[draws],
            axis=1,
        )

        lo, hi = np.quantile(
            distribution,
            [0.025, 0.975],
        )

        rows.append({
            "mode": mode,
            "patient_median_speedup": np.median(values),
            "lower_95": lo,
            "upper_95": hi,
        })

    bootstrap = pd.DataFrame(rows)

    print(bootstrap.round(5).to_string(index=False))

    save_csv(
        bootstrap,
        output / "speed_bootstrap.csv",
    )


def run():
    started = time.perf_counter()

    print("=== A1/A2 + C1/C2 ===")

    verify_mathematics()

    cohort = select_cohort()

    metadata = pd.read_csv(
        model.DATA / "ptbxl_database.csv",
        index_col="ecg_id",
    )

    np.testing.assert_array_equal(
        metadata.loc[
            cohort.ecg_id, "patient_id"
        ].to_numpy(),
        cohort.patient_id.to_numpy(),
    )

    print("\n=== BENCHMARK COHORT ===")

    print(
        cohort.groupby("label").agg(
            ECGs=("ecg_id", "size"),
            timing_ECGs=("timing", "sum"),
        ).to_string()
    )

    config = {
        "source": digest(Path(__file__)),
        "fitter": digest(Path(model.__file__)),
        "waveform": digest(Path(fit.__file__)),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "seed": SEED,
        "ids": cohort.ecg_id.astype(int).tolist(),
        "archives": {
            str(i): digest(
                f"tcg_tensor_{int(i)}.npz"
            )
            for i in cohort.ecg_id
        },
    }

    fingerprint = hashlib.sha256(
        json.dumps(
            config,
            sort_keys=True,
        ).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('extraction_efficiency', fingerprint)
    output.mkdir(parents=True, exist_ok=True)

    print(f"\nOutput: {output}")

    if (output / "DONE.txt").exists():
        print("Already completed.")
        return

    (output / "configuration.json").write_text(
        json.dumps(config, indent=2)
    )

    save_csv(
        cohort,
        output / "cohort.csv",
    )

    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)

    compression_rows = []
    timing_rows = []

    for j, row in enumerate(
        cohort.itertuples(index=False),
        1,
    ):
        ecg_id = int(row.ecg_id)

        checkpoint = (
            checkpoints / f"{ecg_id}.json"
        )

        if checkpoint.exists():
            saved = json.loads(
                checkpoint.read_text()
            )

            cr = saved["compression"]
            tr = saved["timing"]

            require(
                len(cr) == 3
                and len(tr) == (9 if row.timing else 0),
                "Invalid checkpoint.",
            )

        else:
            cr, tr = benchmark_record(
                ecg_id,
                row.label,
                metadata,
                bool(row.timing),
            )

            temporary = checkpoint.with_suffix(".tmp")

            temporary.write_text(
                json.dumps(
                    {
                        "compression": cr,
                        "timing": tr,
                    },
                    default=lambda x: (
                        x.item()
                        if isinstance(x, np.generic)
                        else str(x)
                    ),
                    allow_nan=False,
                )
            )

            os.replace(
                temporary,
                checkpoint,
            )

        compression_rows.extend(cr)
        timing_rows.extend(tr)

        if j % 10 == 0 or j == len(cohort):
            elapsed = time.perf_counter() - started

            print(
                f"SAVED {j}/{len(cohort)} | "
                f"{len(timing_rows)} timed fits | "
                f"{elapsed / 60:.2f} min",
                flush=True,
            )

    compression = pd.DataFrame(compression_rows)
    timing = pd.DataFrame(timing_rows)

    require(
        len(compression) == 1500,
        "Incomplete compression evaluation.",
    )

    require(
        len(timing) == 450,
        "Incomplete extraction benchmark.",
    )

    save_csv(
        compression,
        output / "compression_results.csv",
    )

    save_csv(
        timing,
        output / "timing_results.csv",
    )

    summarize(compression, timing, output)

    elapsed = time.perf_counter() - started

    (output / "DONE.txt").write_text(
        f"Compression ECGs: {len(cohort)}\n"
        f"Timed fits: {len(timing)}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")
    print(f"DONE | {output}")


def main():
    ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    with (ROOT / ".lock").open("a") as lock:
        try:
            fcntl.flock(
                lock,
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )

        except BlockingIOError:
            print("Benchmark already running.")
            return

        run()


if __name__ == "__main__":
    main()