"""ZF1: Statistical filtration of fitted ECG representations."""

from pathlib import Path
import ast
import json
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "ptb-xl/1.0.3"
OUT = ROOT / "results/zscore_filtration_v1"

OUT.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [2.0, 2.5, 3.0, 3.5, 4.0]
CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]
LEADS = ["II", "V1", "V5"]

MIN_SCALE = 1e-10

started = time.perf_counter()

db = pd.read_csv(
    DATA / "ptbxl_database.csv"
).set_index("ecg_id")

scp = pd.read_csv(
    DATA / "scp_statements.csv",
    index_col=0,
)

mapping = scp.loc[
    scp.diagnostic.eq(1),
    "diagnostic_class",
].dropna().to_dict()


def diagnostic_labels(ecg_id):
    codes = ast.literal_eval(
        db.loc[ecg_id, "scp_codes"]
    )

    return [
        c for c in CLASSES
        if c in {
            mapping.get(code)
            for code in codes
        }
    ]


def load_record(path):
    with np.load(path, allow_pickle=False) as z:
        ecg_id = int(z["ecg_id"].item())

        assert list(z["leads"]) == LEADS

        # Beat × lead × component × parameter.
        x = z["tensor"].transpose(3, 0, 1, 2)
        x = x.reshape(len(x), 3, 30)

        baseline = z["baseline_mV"].T[..., None]

        x = np.concatenate(
            [x, baseline],
            axis=-1,
        )

        error = z["rmse_mV"].T * 1000
        converged = z["converged"].T

        qrs = z["qrs_samples"]
        fs = float(z["sampling_hz"].item())

        rr = np.diff(qrs) * 1000 / fs

        return {
            "ecg_id": ecg_id,
            "fold": int(db.loc[ecg_id, "strat_fold"]),
            "patient_id": int(db.loc[ecg_id, "patient_id"]),
            "parameters": x,
            "error": error,
            "converged": converged,
            "rr": rr,
            "beats": len(qrs),
        }


def fit_statistics(x):
    mean = np.nanmean(x, axis=0)
    std = np.nanstd(x, axis=0)

    median = np.nanmedian(x, axis=0)

    mad = 1.4826 * np.nanmedian(
        np.abs(x - median),
        axis=0,
    )

    return {
        "standard": (mean, std),
        "robust": (median, mad),
    }


def scores(x, center, scale):
    # Degenerate training distributions are not
    # assigned arbitrary infinite Z-scores.
    valid = (
        np.isfinite(center)
        & np.isfinite(scale)
        & (scale > MIN_SCALE)
    )

    return np.divide(
        np.abs(x - center),
        scale,
        out=np.full_like(
            x, np.nan, dtype=float
        ),
        where=valid,
    )


files = sorted(ROOT.glob("tcg_tensor_*.npz"))

assert len(files) == 21386

train_parameters = []
train_errors = []
train_rr = []

records = []

print("=== ZF1: INPUT PREPARATION ===")

for i, path in enumerate(files, 1):
    record = load_record(path)

    # Fold 10 remains locked during development.
    if record["fold"] == 10:
        continue

    records.append(record)

    if record["fold"] <= 8:
        p = record["parameters"].copy()
        e = record["error"].copy()

        # Estimate reference statistics using
        # converged lead-beat fits only.
        p[~record["converged"]] = np.nan
        e[~record["converged"]] = np.nan

        train_parameters.append(p)
        train_errors.append(e)

        if len(record["rr"]):
            train_rr.append(record["rr"])

    if i % 2000 == 0:
        print(
            f"Prepared {i}/{len(files)}",
            flush=True,
        )

assert len(records) == 19228

statistics = {
    "parameter": fit_statistics(
        np.concatenate(train_parameters)
    ),
    "error": fit_statistics(
        np.concatenate(train_errors)
    ),
    "rr": fit_statistics(
        np.concatenate(train_rr)
    ),
}

del train_parameters, train_errors, train_rr

# Save training-derived reference distributions.
payload = {}

for target, methods in statistics.items():
    for method, (center, scale) in methods.items():
        payload[f"{target}_{method}_center"] = center
        payload[f"{target}_{method}_scale"] = scale

np.savez_compressed(
    OUT / "training_statistics.npz",
    **payload,
)

print("\n=== REFERENCE DISTRIBUTIONS ===")

for target, methods in statistics.items():
    for method, (_, scale) in methods.items():
        print(
            target,
            method,
            "usable dimensions:",
            int(np.sum(scale > MIN_SCALE)),
            "/",
            np.size(scale),
        )

rows = []
feature_rows = []

print("\n=== FILTRATION SCREENING ===")

for i, record in enumerate(records, 1):
    ecg_id = record["ecg_id"]
    n = record["beats"]

    labels = diagnostic_labels(ecg_id)

    metadata = {
        "ecg_id": ecg_id,
        "patient_id": record["patient_id"],
        "fold": record["fold"],
        "split": (
            "train"
            if record["fold"] <= 8
            else "validation"
        ),
        "beats": n,
        **{
            c: int(c in labels)
            for c in CLASSES
        },
    }

    # The unfiltered control retains every beat.
    rows.append({
        **metadata,
        "target": "control",
        "method": "none",
        "threshold": 0.0,
        "flagged_beats": 0,
        "retained_beats": n,
        "flagged_lead_beats": 0,
        "retained_lead_beats": 3 * n,
        "untestable_beats": 0,
    })

    for method in ["standard", "robust"]:
        zp = scores(
            record["parameters"],
            *statistics["parameter"][method],
        )

        ze = scores(
            record["error"],
            *statistics["error"][method],
        )

        zr = scores(
            record["rr"],
            *statistics["rr"][method],
        )

        for threshold in THRESHOLDS:

            # Parameter screening:
            # flag a lead-beat if any fitted
            # parameter exceeds the threshold.
            p_flag = (
                zp > threshold
            ).any(axis=-1)

            p_valid = np.isfinite(zp).any(axis=-1)

            # Reconstruction error screening:
            # high-error observations only.
            center, scale = statistics["error"][method]

            e_flag = (
                (ze > threshold)
                & (record["error"] > center)
            )

            e_valid = np.isfinite(ze)

            # RR screening:
            # flag the beat following an
            # outlying interval.
            rr_flag = np.zeros(n, dtype=bool)
            rr_valid = np.zeros(n, dtype=bool)

            rr_flag[1:] = zr > threshold
            rr_valid[1:] = np.isfinite(zr)

            for target, flag, valid in [
                ("parameter", p_flag, p_valid),
                ("error", e_flag, e_valid),
                (
                    "rr",
                    np.repeat(rr_flag[:, None], 3, axis=1),
                    np.repeat(rr_valid[:, None], 3, axis=1),
                ),
            ]:
                beat_flag = flag.any(axis=1)

                rows.append({
                    **metadata,
                    "target": target,
                    "method": method,
                    "threshold": threshold,
                    "flagged_beats": int(beat_flag.sum()),
                    "retained_beats": int((~beat_flag).sum()),
                    "flagged_lead_beats": int(flag.sum()),
                    "retained_lead_beats": int((~flag).sum()),
                    "untestable_beats": int(
                        (~valid.any(axis=1)).sum()
                    ),
                })

            # Parameter-specific flag counts.
            # Keep detailed results on validation.
            if record["fold"] == 9:
                flags = (zp > threshold).sum(axis=0)
                valid = np.isfinite(zp).sum(axis=0)

                feature_rows.append({
                    "method": method,
                    "threshold": threshold,
                    "flags": flags,
                    "valid": valid,
                })

    if i % 2000 == 0:
        print(
            f"Screened {i}/{len(records)}",
            flush=True,
        )

results = pd.DataFrame(rows)

results.to_csv(
    OUT / "recording_filtration.csv",
    index=False,
)

validation = results[
    results["split"] == "validation"
].copy()

validation["empty_recording"] = (
    validation["retained_beats"] == 0
)

validation["fewer_than_3"] = (
    validation["retained_beats"] < 3
)

keys = ["target", "method", "threshold"]

summary = validation.groupby(keys).agg(
    recordings=("ecg_id", "size"),
    original_beats=("beats", "sum"),
    retained_beats=("retained_beats", "sum"),
    flagged_lead_beats=("flagged_lead_beats", "sum"),
    empty_recordings=("empty_recording", "sum"),
    fewer_than_3=("fewer_than_3", "sum"),
    untestable_beats=("untestable_beats", "sum"),
).reset_index()

summary["beat_retention_pct"] = (
    100 * summary.retained_beats
    / summary.original_beats
)

summary["recording_retention_pct"] = (
    100 * (
        1 - summary.empty_recordings
        / summary.recordings
    )
)

summary.to_csv(
    OUT / "validation_summary.csv",
    index=False,
)

class_rows = []

for label in CLASSES:
    subset = validation[validation[label] == 1]

    grouped = subset.groupby(keys).agg(
        recordings=("ecg_id", "size"),
        original_beats=("beats", "sum"),
        retained_beats=("retained_beats", "sum"),
        empty_recordings=("empty_recording", "sum"),
    ).reset_index()

    grouped["class"] = label

    grouped["beat_retention_pct"] = (
        100 * grouped.retained_beats
        / grouped.original_beats
    )

    class_rows.append(grouped)

pd.concat(
    class_rows,
    ignore_index=True,
).to_csv(
    OUT / "validation_by_class.csv",
    index=False,
)

with np.load(files[0], allow_pickle=False) as z:
    names = [
        f"{component}_{field}"
        for component in z["components"]
        for field in z["fields"]
    ] + ["baseline_mV"]

feature_summary = []

for method in ["standard", "robust"]:
    for threshold in THRESHOLDS:
        selected = [
            row for row in feature_rows
            if row["method"] == method
            and row["threshold"] == threshold
        ]

        flags = np.sum(
            [row["flags"] for row in selected],
            axis=0,
        )

        valid = np.sum(
            [row["valid"] for row in selected],
            axis=0,
        )

        for l, lead in enumerate(LEADS):
            for f, name in enumerate(names):
                count = int(valid[l, f])

                feature_summary.append({
                    "method": method,
                    "threshold": threshold,
                    "lead": lead,
                    "parameter": name,
                    "flagged": int(flags[l, f]),
                    "evaluated": count,
                    "flag_rate_pct": (
                        100 * flags[l, f] / count
                        if count else np.nan
                    ),
                })

pd.DataFrame(feature_summary).to_csv(
    OUT / "parameter_flag_frequency.csv",
    index=False,
)

print("\n=== VALIDATION RETENTION ===")

print(
    summary[[
        "target",
        "method",
        "threshold",
        "beat_retention_pct",
        "recording_retention_pct",
        "empty_recordings",
    ]].round(3).to_string(index=False)
)

print("\n=== MOST FREQUENT PARAMETER FLAGS ===")

feature_table = pd.DataFrame(feature_summary)

print(
    feature_table[
        (feature_table["method"] == "robust")
        & (feature_table["threshold"] == 3.5)
    ].sort_values(
        "flag_rate_pct",
        ascending=False,
    ).head(15).to_string(index=False)
)

config = {
    "training_folds": list(range(1, 9)),
    "validation_fold": 9,
    "locked_test_fold": 10,
    "thresholds": THRESHOLDS,
    "methods": ["standard", "robust"],
    "parameter_dimensions_per_lead": 31,
    "recordings": len(records),
    "elapsed_seconds": time.perf_counter() - started,
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2)
)

print("\n=== ZF1 SCREENING COMPLETE ===")
print("Results:", OUT)
print("Elapsed:", round(config["elapsed_seconds"], 1), "s")
print("No original tensors modified.")
print("No test-fold performance evaluated.")
