"""Benchmark ECG reconstruction under standardized NSTDB noise."""


from pathlib import Path
from importlib import import_module
from time import perf_counter
import ast
import hashlib
import json
import os
import sys
import fcntl

import numpy as np
import pandas as pd
import pywt
import scipy
import wfdb

from scipy.signal import butter, filtfilt, iirnotch, savgol_filter


model = import_module("preprocessing.cdf10_model")
fit = model.fit

ROOT = Path.home() / "tcg-data" / "physionet"
MIT = ROOT / "mitdb" / "1.0.0"
NST = ROOT / "nstdb" / "1.0.0"

OUTPUT_ROOT = (
    Path.home() / "tcg-runs" / "nstdb" / "reconstruction_v1"
)

RECORDS = ("118", "119")

LEVELS = {
    24: "24",
    18: "18",
    12: "12",
    6: "06",
    0: "00",
    -6: "_6",
}

METHODS = (
    "noisy",
    "bandpass",
    "savgol",
    "wavelet",
    "tcg",
    "bandpass_tcg",
)

TCG_METHODS = ("tcg", "bandpass_tcg")

BEAT_SYMBOLS = frozenset((
    "N", "L", "R", "B", "A", "a", "J",
    "S", "V", "r", "F", "e", "j", "n",
    "E", "/", "f", "Q",
))

FS = 360
PRE = 90
POST = 198

BEATS_PER_INTERVAL = 4
MARGIN_SECONDS = 3

T = np.arange(-PRE, POST) * 1000 / FS

QRS = (T >= -60) & (T < 80)
LATE = (T >= 80) & (T < 350)

METRICS = (
    "rmse_uV",
    "qrs_rmse_uV",
    "late_rmse_uV",
    "mae_uV",
    "correlation",
    "r2",
    "snr_improvement_db",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    # Hash input recordings and annotations for reproducible noise comparisons.
    h = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def get_bounds():
    # Recover the original nonlinear fitting constraints.
    tree = ast.parse(Path(model.__file__).read_text())

    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "fit_10cdf_beat"
    ]

    require(len(functions) == 1, "Cannot locate fitter")

    bounds = {}

    for node in functions[0].body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id in ("lower", "upper")
                ):
                    bounds[target.id] = np.asarray(
                        ast.literal_eval(node.value),
                        dtype=float,
                    )

    lower = bounds["lower"]
    upper = bounds["upper"]

    require(lower.shape == (31,), "Lower bound mismatch")
    require(upper.shape == (31,), "Upper bound mismatch")
    require((upper > lower).all(), "Invalid bounds")

    return lower, upper


def configuration():
    # Include clean and noisy reference files in the experiment configuration.
    paths = []

    for record in RECORDS:
        for extension in ("dat", "hea", "atr"):
            paths.append(MIT / f"{record}.{extension}")

        for suffix in LEVELS.values():
            for extension in ("dat", "hea", "atr"):
                paths.append(
                    NST / f"{record}e{suffix}.{extension}"
                )

    return {
        "records": RECORDS,
        "levels": LEVELS,
        "methods": METHODS,
        "sampling_hz": FS,
        "pre": PRE,
        "post": POST,
        "beats_per_interval": BEATS_PER_INTERVAL,
        "margin_seconds": MARGIN_SECONDS,
        "annotation_source": "current_mitdb",
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "wfdb": wfdb.__version__,
        "pywavelets": pywt.__version__,
        "experiment_sha256": digest(__file__),
        "fitter_sha256": digest(model.__file__),
        "waveform_sha256": digest(fit.__file__),
        "data_sha256": {
            str(path.relative_to(ROOT)): digest(path)
            for path in paths
        },
    }


def bandpass(x):
    # Suppress line-frequency interference and restrict signal bandwidth.
    b, a = iirnotch(50.0, 30.0, FS)
    y = filtfilt(b, a, x)

    b, a = butter(
        1,
        [0.5, 45.0],
        btype="bandpass",
        fs=FS,
    )

    return filtfilt(b, a, y)


def wavelet_denoise(x):
    # Decompose the waveform using multiscale detail coefficients.
    coefficients = pywt.wavedec(
        x,
        "db6",
        mode="symmetric",
        level=5,
    )

    # Access the finest-scale wavelet detail coefficients.
    detail = coefficients[-1]

    sigma = (
        np.median(np.abs(detail - np.median(detail)))
        / 0.67448975
    )

    if sigma <= np.finfo(float).eps:
        return x.copy()

    threshold = sigma * np.sqrt(2 * np.log(len(x)))

    filtered = [coefficients[0]]

    for detail in coefficients[1:]:
        filtered.append(
            pywt.threshold(detail, threshold, mode="soft")
        )

    return pywt.waverec(
        filtered,
        "db6",
        mode="symmetric",
    )[:len(x)]


def select_beats(annotation, length):
    # Use eligible annotation symbols and protect signal boundaries.
    samples = np.asarray(annotation.sample)
    symbols = np.asarray(annotation.symbol)

    eligible = np.isin(symbols, list(BEAT_SYMBOLS))

    selected = []
    margin = MARGIN_SECONDS * FS

    for number, start in enumerate(
        range(300 * FS, length, 240 * FS),
        start=1,
    ):
        end = start + 120 * FS

        if end > length:
            continue

        candidates = np.flatnonzero(
            eligible
            & (samples - PRE >= start + margin)
            & (samples + POST <= end - margin)
        )

        require(
            len(candidates) >= BEATS_PER_INTERVAL,
            f"Insufficient beats in interval {number}",
        )

        positions = np.linspace(
            0,
            len(candidates) - 1,
            BEATS_PER_INTERVAL,
            dtype=int,
        )

        regular = set(candidates[positions].tolist())
        chosen = regular.copy()

        pvc = candidates[symbols[candidates] == "V"]

        if len(pvc) and not any(
            symbols[i] == "V" for i in chosen
        ):
            chosen.add(int(pvc[len(pvc) // 2]))

        for i in sorted(chosen):
            selected.append({
                "annotation_index": int(i),
                "sample": int(samples[i]),
                "symbol": str(symbols[i]),
                "interval": number,
                "sampling_group": (
                    "systematic"
                    if i in regular
                    else "supplemental_pvc"
                ),
            })

    beats = pd.DataFrame(selected)

    require(not beats.empty, "No selected beats")
    require(beats["sample"].is_unique, "Duplicate beat markers")
    require(beats.interval.nunique() == 6, "Unexpected interval count")

    require(
        beats.sampling_group.eq("systematic").sum() == 24,
        "Unexpected systematic beat count",
    )

    return beats


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def metrics(prediction, reference, observed):
    # Measure reconstruction error relative to both clean and noisy references.
    error = prediction - reference
    original = observed - reference

    mse = np.mean(error ** 2)
    # Establish the unprocessed noise-error reference.
    initial_mse = np.mean(original ** 2)
    variance = np.var(reference)

    correlation = np.nan

    if (
        np.std(reference) > 1e-12
        and np.std(prediction) > 1e-12
    ):
        correlation = float(
            np.corrcoef(reference, prediction)[0, 1]
        )

    return {
        "rmse_uV": 1000 * rms(error),
        "qrs_rmse_uV": 1000 * rms(error[QRS]),
        "late_rmse_uV": 1000 * rms(error[LATE]),
        "mae_uV": 1000 * np.mean(np.abs(error)),
        "correlation": correlation,
        "r2": (
            1 - mse / variance
            if variance > 1e-15
            else np.nan
        ),
        "snr_improvement_db": (
            10 * np.log10(initial_mse / mse)
            if initial_mse > 0 and mse > 0
            else np.nan
        ),
    }


def reconstruct(beat, lower, upper):
    # Apply the original ten-CDF fitting procedure to the observed beat.
    result = model.fit_10cdf_beat(beat)

    prediction = np.asarray(
        result["fitted_mV"],
        dtype=float,
    )

    parameters = np.asarray(
        result["params"],
        dtype=float,
    )

    require(prediction.shape == (288,), "Waveform shape mismatch")
    require(parameters.shape == (31,), "Parameter shape mismatch")
    require(np.isfinite(prediction).all(), "Nonfinite prediction")
    require(np.isfinite(parameters).all(), "Nonfinite parameters")

    relative_distance = np.minimum(
        (parameters - lower) / (upper - lower),
        (upper - parameters) / (upper - lower),
    )

    require(
        relative_distance.min() >= -1e-7,
        "Optimization bounds violated",
    )

    hits = relative_distance <= 1e-3

    details = {
        "fit_converged": bool(result["converged"]),
        "fit_rmse_uV": 1000 * float(result["rmse_mV"]),
        "bound_count": int(hits.sum()),
        "P_bound_count": int(hits[:6].sum()),
        "QRS_bound_count": int(hits[6:24].sum()),
        "T_bound_count": int(hits[24:30].sum()),
        "baseline_bound": int(hits[30]),
    }

    return prediction, parameters, details


def evaluate(
    record,
    snr,
    channel,
    clean_record,
    noisy_record,
    beats,
    lower,
    upper,
):
    # Compare reconstruction methods using aligned reference and corrupted beats.
    lead = clean_record.sig_name[channel]

    clean = clean_record.p_signal[:, channel]
    noisy = noisy_record.p_signal[:, channel].copy()

    require(np.isfinite(clean).all(), "Invalid reference signal")
    require(np.isfinite(noisy).all(), "Invalid noisy signal")

    prefix = 300 * FS

    offset = np.median(noisy[:prefix] - clean[:prefix])

    require(
        np.isclose(offset, -5.12, atol=1e-7, rtol=0),
        f"Unexpected recording offset: {offset}",
    )

    noisy -= offset

    np.testing.assert_allclose(
        noisy[:prefix],
        clean[:prefix],
        atol=1e-8,
        rtol=0,
    )

    processed = {
        "noisy": noisy,
        "bandpass": bandpass(noisy),
        "savgol": savgol_filter(noisy, 11, 3),
        "wavelet": wavelet_denoise(noisy),
    }

    rows = []
    waveforms = []
    parameter_rows = []

    for beat in beats.itertuples(index=False):
        left = beat.sample - PRE
        right = beat.sample + POST

        reference = clean[left:right]
        observed = noisy[left:right]

        require(reference.shape == (288,), "Incomplete beat")

        for method in METHODS:
            started = perf_counter()

            parameters = np.full(31, np.nan)

            details = {
                "fit_converged": None,
                "fit_rmse_uV": np.nan,
                "bound_count": np.nan,
                "P_bound_count": np.nan,
                "QRS_bound_count": np.nan,
                "T_bound_count": np.nan,
                "baseline_bound": np.nan,
            }

            failure = ""

            try:
                if method in TCG_METHODS:
                    source = (
                        observed
                        if method == "tcg"
                        else processed["bandpass"][left:right]
                    )

                    prediction, parameters, details = reconstruct(
                        source,
                        lower,
                        upper,
                    )
                else:
                    prediction = processed[method][left:right]

                require(
                    prediction.shape == reference.shape,
                    "Prediction shape mismatch",
                )

                require(
                    np.isfinite(prediction).all(),
                    "Nonfinite output",
                )

                scores = metrics(
                    prediction,
                    reference,
                    observed,
                )

            except (
                RuntimeError,
                FloatingPointError,
                np.linalg.LinAlgError,
                ValueError,
            ) as exc:
                failure = f"{type(exc).__name__}: {exc}"

                prediction = np.full(288, np.nan)
                scores = {key: np.nan for key in METRICS}

                if method in TCG_METHODS:
                    details["fit_converged"] = False

            rows.append({
                "record": record,
                "lead": lead,
                "snr_db": snr,
                "interval": beat.interval,
                "sample": beat.sample,
                "symbol": beat.symbol,
                "sampling_group": beat.sampling_group,
                "method": method,
                "offset_mV": offset,
                "failure": failure,
                "evaluation_seconds": perf_counter() - started,
                **details,
                **scores,
            })

            waveforms.append(
                np.stack([reference, observed, prediction])
            )

            parameter_rows.append(parameters)

    return (
        pd.DataFrame(rows),
        np.stack(waveforms),
        np.stack(parameter_rows),
    )


def save_checkpoint(path, table, waveforms, parameters):
    # Preserve waveforms and fitting parameters for resumable evaluation.
    temporary = path.with_suffix(".tmp.npz")

    np.savez_compressed(
        temporary,
        table_json=np.asarray(
            table.to_json(
                orient="records",
                double_precision=15,
            )
        ),
        waveforms=waveforms,
        parameters=parameters,
    )

    with np.load(temporary, allow_pickle=False) as z:
        require(
            z["waveforms"].shape == (len(table), 3, 288),
            "Checkpoint waveform mismatch",
        )

        require(
            z["parameters"].shape == (len(table), 31),
            "Checkpoint parameter mismatch",
        )

        require(
            len(json.loads(z["table_json"].item())) == len(table),
            "Checkpoint metadata mismatch",
        )

    os.replace(temporary, path)


def load_checkpoint(path):
    # Validate saved waveform dimensions before reusing completed evaluations.
    with np.load(path, allow_pickle=False) as z:
        table = pd.DataFrame(
            json.loads(z["table_json"].item())
        )

        require(
            z["waveforms"].shape == (len(table), 3, 288),
            f"Invalid checkpoint: {path}",
        )

        require(
            z["parameters"].shape == (len(table), 31),
            f"Invalid parameter checkpoint: {path}",
        )

    return table


def summarize(data, output):
    # Require unique matched beat-method comparisons before aggregation.
    keys = ["record", "lead", "snr_db", "sample"]

    require(
        not data.duplicated(keys + ["method"]).any(),
        "Duplicate method evaluations",
    )

    require(
        data.groupby(keys).method.nunique().eq(len(METHODS)).all(),
        "Incomplete method groups",
    )

    data["failed"] = data.failure.fillna("").ne("")

    fit_rows = data.loc[
        data.method.isin(TCG_METHODS)
    ].copy()

    fit_rows["nonconverged"] = (
        ~fit_rows.fit_converged.eq(True)
    )

    failures = fit_rows.groupby(
        ["snr_db", "method"]
    ).agg(
        attempted=("method", "size"),
        exceptions=("failed", "sum"),
        nonconverged=("nonconverged", "sum"),
    )

    failures.to_csv(output / "fit_failures.csv")

    all_failures = data.loc[data.failed].copy()

    all_failures.to_csv(
        output / "exceptions.csv",
        index=False,
    )

    primary = data.loc[
        data.sampling_group.eq("systematic")
    ].copy()

    primary["available"] = (
        primary.rmse_uV.notna()
        & np.isfinite(primary.rmse_uV)
    )

    complete = primary.groupby(keys).available.transform("all")

    print("\n=== EVALUATION COVERAGE ===")

    print(
        "Systematic beat conditions:",
        primary.groupby(keys).ngroups,
    )

    print(
        "Complete paired beat conditions:",
        primary.loc[complete].groupby(keys).ngroups,
    )

    primary = primary.loc[complete].copy()

    require(not primary.empty, "No complete method comparisons")

    per_record = primary.groupby(
        ["record", "lead", "snr_db", "method"]
    )[list(METRICS)].median()

    per_record.to_csv(output / "record_lead_metrics.csv")

    summary = per_record.groupby(
        ["snr_db", "method"]
    )[list(METRICS)].median()

    summary.to_csv(output / "summary.csv")

    for metric in METRICS:
        print(f"\n=== {metric.upper()} ===")

        print(
            summary[metric].unstack()
            .sort_index(ascending=False)
            .round(4)
            .to_string()
        )

    comparisons = []

    for metric in (
        "rmse_uV",
        "qrs_rmse_uV",
        "late_rmse_uV",
    ):
        paired = primary.pivot(
            index=keys,
            columns="method",
            values=metric,
        )

        for candidate in TCG_METHODS:
            for comparator in (
                "noisy",
                "bandpass",
                "savgol",
                "wavelet",
            ):
                difference = (
                    paired[comparator] - paired[candidate]
                )

                for snr, values in difference.groupby(
                    level="snr_db"
                ):
                    comparisons.append({
                        "metric": metric,
                        "candidate": candidate,
                        "comparator": comparator,
                        "snr_db": snr,
                        "paired_beats": len(values),
                        "median_improvement_uV": values.median(),
                        "win_pct": 100 * (values > 0).mean(),
                    })

    comparisons = pd.DataFrame(comparisons)

    comparisons.to_csv(
        output / "paired_comparisons.csv",
        index=False,
    )

    print("\n=== BANDPASS + TCG VS BANDPASS ===")
    print("Positive differences favor adding TCG.")

    print(
        comparisons.loc[
            comparisons.candidate.eq("bandpass_tcg")
            & comparisons.comparator.eq("bandpass")
        ]
        .sort_values(
            ["metric", "snr_db"],
            ascending=[True, False],
        )
        .round(4)
        .to_string(index=False)
    )

    by_symbol = data.groupby(
        ["symbol", "snr_db", "method"]
    ).agg(
        evaluations=("method", "size"),
        valid=("rmse_uV", "count"),
        median_rmse_uV=("rmse_uV", "median"),
        median_qrs_rmse_uV=("qrs_rmse_uV", "median"),
        median_correlation=("correlation", "median"),
    )

    by_symbol.to_csv(output / "beat_type_metrics.csv")

    print("\n=== PVC RECONSTRUCTION ERROR ===")

    if "V" in by_symbol.index.get_level_values("symbol"):
        print(
            by_symbol.loc["V", "median_rmse_uV"]
            .unstack()
            .sort_index(ascending=False)
            .round(3)
            .to_string()
        )

    saturation = fit_rows.groupby(
        ["snr_db", "method"]
    ).agg(
        mean_bound_count=("bound_count", "mean"),
        mean_P_bounds=("P_bound_count", "mean"),
        mean_QRS_bounds=("QRS_bound_count", "mean"),
        mean_T_bounds=("T_bound_count", "mean"),
        baseline_hit_rate=("baseline_bound", "mean"),
    )

    saturation.to_csv(output / "boundary_saturation.csv")

    print("\n=== PARAMETER SATURATION ===")
    print(saturation.round(4).to_string())

    print("\n=== FIT FAILURES ===")
    print(failures.to_string())

    print(f"\nTotal method evaluations: {len(data):,}")
    print(f"TCG fit attempts: {len(fit_rows):,}")
    print(f"Fit exceptions: {fit_rows.failed.sum():,}")
    print(
        "Nonconverged including exceptions:",
        int(fit_rows.nonconverged.sum()),
    )


def main():
    # Verify sampling frequency and beat-window conventions against the original fitter.
    require(fit.FS == FS, "Fitter sampling mismatch")
    require(fit.PRE == PRE, "Fitter PRE mismatch")
    require(fit.POST == POST, "Fitter POST mismatch")

    np.testing.assert_allclose(fit.T_AX, T, atol=1e-10)

    lower, upper = get_bounds()

    print("=== MIT-BIH NSTDB RECONSTRUCTION ===", flush=True)
    print("Validating inputs and experiment fingerprint...", flush=True)

    config = configuration()

    fingerprint = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('noise_stress_reconstruction', fingerprint)

    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    lock = (output / "run.lock").open("a")

    try:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError:
        raise RuntimeError("This experiment is already running")

    (output / "configuration.json").write_text(
        json.dumps(config, indent=2)
    )

    start = perf_counter()

    tables = []

    total = len(RECORDS) * len(LEVELS) * 2
    completed = 0
    computed = 0

    print(f"Output: {output}")
    print(f"Checkpoint groups: {total}")
    print(f"Methods: {METHODS}")
    print(f"Sampling rate: {FS} Hz")
    print(f"Existing checkpoints: {len(list(checkpoints.glob('*.npz')))}")

    for record in RECORDS:
        clean = wfdb.rdrecord(str(MIT / record))

        annotation = wfdb.rdann(
            str(MIT / record),
            "atr",
        )

        require(clean.fs == FS, "Clean sampling mismatch")
        require(clean.n_sig == 2, "Unexpected channel count")

        require(
            all(unit == "mV" for unit in clean.units),
            "Unexpected signal units",
        )

        beats = select_beats(annotation, clean.sig_len)

        beats.to_csv(
            output / f"selected_beats_{record}.csv",
            index=False,
        )

        print(f"\n=== RECORD {record} ===")
        print(f"Selected beats: {len(beats)}")
        print(beats.symbol.value_counts().to_string())

        for snr, suffix in LEVELS.items():
            name = f"{record}e{suffix}"

            noisy = wfdb.rdrecord(str(NST / name))

            require(noisy.fs == FS, "Noisy sampling mismatch")

            require(
                noisy.sig_len == clean.sig_len,
                "Signal length mismatch",
            )

            require(
                tuple(noisy.sig_name) == tuple(clean.sig_name),
                "Lead mismatch",
            )

            require(
                tuple(noisy.units) == tuple(clean.units),
                "Unit mismatch",
            )

            for channel in range(2):
                lead = clean.sig_name[channel]

                path = checkpoints / (
                    f"{name}_channel{channel}.npz"
                )

                if path.is_file():
                    table = load_checkpoint(path)
                    status = "REUSED"

                else:
                    print(
                        f"RUNNING | {name} | {lead} | "
                        f"{len(beats)} beats",
                        flush=True,
                    )

                    table, waves, params = evaluate(
                        record,
                        snr,
                        channel,
                        clean,
                        noisy,
                        beats,
                        lower,
                        upper,
                    )

                    save_checkpoint(
                        path,
                        table,
                        waves,
                        params,
                    )

                    status = "SAVED"
                    computed += 1

                require(
                    len(table) == len(beats) * len(METHODS),
                    f"Incomplete checkpoint: {path}",
                )

                require(
                    table.record.eq(record).all()
                    and table.lead.eq(lead).all()
                    and table.snr_db.eq(snr).all(),
                    f"Checkpoint metadata mismatch: {path}",
                )

                require(
                    set(table["sample"]) == set(beats["sample"]),
                    "Beat selection mismatch",
                )

                require(
                    set(table.method) == set(METHODS),
                    "Method selection mismatch",
                )

                tables.append(table)

                completed += 1

                elapsed = perf_counter() - start

                eta = (
                    elapsed / computed * (total - completed)
                    if computed else 0
                )

                print(
                    f"{status} {completed}/{total} | "
                    f"{name} | {lead} | "
                    f"{len(table)} evaluations | "
                    f"{elapsed / 60:.2f} min elapsed | "
                    f"ETA {eta / 60:.2f} min",
                    flush=True,
                )

    require(completed == total, "Incomplete experiment")

    data = pd.concat(tables, ignore_index=True)

    data.to_csv(
        output / "beat_results.csv",
        index=False,
    )

    summarize(data, output)

    elapsed = perf_counter() - start

    (output / "DONE.txt").write_text(
        f"Completed groups: {completed}\n"
        f"Evaluations: {len(data)}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")
    print(f"DONE | {output}", flush=True)


if __name__ == "__main__":
    main()
