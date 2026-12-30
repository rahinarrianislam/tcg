"""Measure compensating parameter changes in TCG waveform components."""

import fcntl
import time
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from experiments.commercial_benchmarks import train_multilabel_tcg as ml


ROOT = Path("results/hyp_twelve_lead_v1/tensors")
BASE = Path("results/compensating_degeneracy_v1")

LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

WAVES = ("P", "Q", "R", "S", "T")

LOWER = np.array([0, 0, 0, 0, -6.0])
UPPER = np.array([3, 3, 10, 5, 6.0])

FRACTIONS = (0.01, 0.05, 0.10, 0.20)
THRESHOLDS = (0.5, 1.0, 2.0, 5.0)

PATIENTS_PER_CLASS = 100
BOOTSTRAPS = 10000
SEED = 42014

T = np.arange(-90, 198) * 1000 / 360


def rms(x):
    return np.sqrt(np.mean(x * x, axis=-1))


def archive_index():
    # Associate tensor archives with their recording identifiers.
    paths = {}

    for path in ROOT.glob("*.npz"):
        match = re.search(r"(\d+)$", path.stem)

        if match:
            ecg_id = int(match.group(1))

            if ecg_id in paths:
                raise ValueError(f"Duplicate ECG {ecg_id}")

            paths[ecg_id] = path

    return paths


def select_patients():
    # Sample unique patients exclusively from development folds.
    cohort, folds = ml.load_cohort()

    development = cohort.loc[folds <= 7].copy()

    development = development.sample(
        frac=1,
        random_state=SEED,
    ).drop_duplicates("patient_id")

    selected = []

    for label in ml.CLASSES:
        group = development[
            development.label == label
        ]

        if len(group) < PATIENTS_PER_CLASS:
            raise ValueError(f"Insufficient patients for {label}")

        selected.append(
            group.sample(
                n=PATIENTS_PER_CLASS,
                random_state=SEED,
            )
        )

    selected = pd.concat(
        selected, ignore_index=True
    )

    if not selected.patient_id.is_unique:
        raise ValueError("Duplicate patients.")

    if selected.strat_fold.max() > 7:
        raise ValueError("Unexpected validation patient.")

    return selected


def verify_math():
    # Test the compensation equations before applying empirical perturbations.
    rng = np.random.default_rng(SEED)

    a = rng.normal(size=(100, 1))
    b = rng.normal(size=(100, 1))

    m1 = rng.uniform(-100, 200, size=(100, 1))
    m2 = rng.uniform(-100, 200, size=(100, 1))

    s1 = rng.uniform(3, 100, size=(100, 1))
    s2 = rng.uniform(3, 100, size=(100, 1))

    f = ndtr((T - m1) / s1)
    g = ndtr((T - m2) / s2)

    delta = rng.uniform(-1, 1, size=(100, 1))

    original = a * f - b * g
    modified = (a + delta) * f - (b + delta) * g

    analytical = delta * (f - g)

    np.testing.assert_allclose(
        modified - original,
        analytical,
        atol=1e-12,
        rtol=0,
    )

    np.testing.assert_allclose(
        (a + delta) - (b + delta),
        a - b,
        atol=1e-12,
        rtol=0,
    )

    print("PASS | Analytical waveform difference")
    print("PASS | Weight-difference penalty preserved")


def analyze(record, path):
    # Validate archive identity before examining compensating parameter changes.
    with np.load(path, allow_pickle=False) as z:
        if int(z["ecg_id"].item()) != int(record.ecg_id):
            raise ValueError("ECG identity mismatch.")

        names = [
            str(v).casefold() for v in z["leads"]
        ]

        order = [names.index(v.casefold()) for v in LEADS]

        tensor = np.asarray(
            z["tensor"][order], dtype=np.float64
        )

        converged = z["converged"][order]

    if tensor.shape[:3] != (12, 10, 3):
        raise ValueError(f"Invalid tensor {record.ecg_id}")

    if not np.isfinite(tensor).all():
        raise ValueError("Nonfinite tensor.")

    if not converged.all():
        raise ValueError("Nonconverged archive.")

    # Select the central beat consistently across all leads.
    beat = tensor.shape[-1] // 2

    x = tensor[:, :, :, beat].reshape(12, 5, 2, 3)

    positive = x[:, :, 0, :]
    negative = x[:, :, 1, :]

    a = positive[..., 0]
    b = negative[..., 0]

    if (
        (a < LOWER - 1e-7).any()
        or (b < LOWER - 1e-7).any()
        or (a > UPPER + 1e-7).any()
        or (b > UPPER + 1e-7).any()
    ):
        raise ValueError(
            f"Unexpected amplitude bounds {record.ecg_id}"
        )

    if (x[..., 2] <= 0).any():
        raise ValueError("Invalid component spread.")

    direction = np.array(
        [1, 1, 1, 1, -1]
    )[None, :, None]

    first = ndtr(
        direction
        * (T - positive[..., 1, None])
        / positive[..., 2, None]
    )

    second = ndtr(
        direction
        * (T - negative[..., 1, None])
        / negative[..., 2, None]
    )

    # Common weight displacement cancels overlapping CDFs.
    paired_basis = rms(first - second)
    positive_basis = rms(first)
    negative_basis = rms(second)

    independent_basis = (
        positive_basis + negative_basis
    ) / 2

    cancellation = 1 - (
        paired_basis / np.maximum(independent_basis, 1e-15)
    )

    rows = []

    for fraction in FRACTIONS:
        magnitude = fraction * (UPPER - LOWER)

        upward = (
            (a + magnitude <= UPPER + 1e-10)
            & (b + magnitude <= UPPER + 1e-10)
        )

        downward = (
            (a - magnitude >= LOWER - 1e-10)
            & (b - magnitude >= LOWER - 1e-10)
        )

        feasible = upward | downward

        paired_error = paired_basis * magnitude * 1000
        positive_error = positive_basis * magnitude * 1000
        negative_error = negative_basis * magnitude * 1000

        for lead_idx, lead in enumerate(LEADS):
            for wave_idx, wave in enumerate(WAVES):
                idx = (lead_idx, wave_idx)

                valid = bool(feasible[idx])

                row = {
                    "ecg_id": int(record.ecg_id),
                    "patient_id": int(record.patient_id),
                    "label": record.label,
                    "lead": lead,
                    "wave": wave,
                    "beat": beat,
                    "perturbation_pct": fraction * 100,
                    "feasible": valid,
                    "weight_shift_mV": magnitude[wave_idx],
                    "paired_rms_uV": (
                        paired_error[idx] if valid else np.nan
                    ),
                    "positive_only_uV": (
                        positive_error[idx] if valid else np.nan
                    ),
                    "negative_only_uV": (
                        negative_error[idx] if valid else np.nan
                    ),
                    "independent_mean_uV": (
                        (
                            positive_error[idx]
                            + negative_error[idx]
                        ) / 2 if valid else np.nan
                    ),
                    "cancellation_pct": (
                        100 * cancellation[idx]
                        if valid else np.nan
                    ),
                    "weight_pos": a[idx],
                    "weight_neg": b[idx],
                    "midpoint_distance_ms": abs(
                        positive[idx][1] - negative[idx][1]
                    ),
                    "spread_distance_ms": abs(
                        positive[idx][2] - negative[idx][2]
                    ),
                }

                rows.append(row)

    return rows


def bootstrap(data, output):
    # Estimate patient-level uncertainty at the designated perturbation magnitude.
    rng = np.random.default_rng(SEED)

    print("\n=== PATIENT BOOTSTRAP ===")

    focus = data[data.perturbation_pct == 10].copy()

    results = []

    for wave in WAVES:
        group = focus[focus.wave == wave].copy()

        group["near_2uV"] = (
            group.feasible
            & (group.paired_rms_uV <= 2)
        )

        group["near_5uV"] = (
            group.feasible
            & (group.paired_rms_uV <= 5)
        )

        patient = group.groupby("patient_id").agg(
            feasible=("feasible", "mean"),
            near_2uV=("near_2uV", "mean"),
            near_5uV=("near_5uV", "mean"),
            cancellation=("cancellation_pct", "median"),
        )

        values = patient.to_numpy(dtype=float)

        draws = []

        for start in range(0, BOOTSTRAPS, 250):
            size = min(250, BOOTSTRAPS - start)

            indices = rng.integers(
                0, len(values),
                size=(size, len(values)),
            )

            draws.append(
                np.nanmean(values[indices], axis=1)
            )

        draws = np.concatenate(draws)

        for j, metric in enumerate(patient.columns):
            multiplier = 1 if metric == "cancellation" else 100

            low, high = np.nanpercentile(
                draws[:, j], [2.5, 97.5]
            )

            results.append({
                "wave": wave,
                "metric": metric,
                "patients": int(
                    np.isfinite(values[:, j]).sum()
                ),
                "estimate": (
                    np.nanmean(values[:, j]) * multiplier
                ),
                "lower_95": low * multiplier,
                "upper_95": high * multiplier,
            })

    results = pd.DataFrame(results)

    results.to_csv(
        output / "patient_bootstrap.csv",
        index=False,
    )

    print(results.round(5).to_string(index=False))
    print("Descriptive pointwise confidence intervals.")


def summarize(data, output):
    # Separate feasible transformations from the complete perturbation inventory.
    valid = data[data.feasible].copy()

    print("\n=== PERTURBATION FEASIBILITY (%) ===")

    feasibility = (
        data.groupby(["wave", "perturbation_pct"])
        .feasible.mean()
        .unstack() * 100
    )

    print(feasibility.round(4).to_string())

    feasibility.to_csv(output / "feasibility.csv")

    print("\n=== MEDIAN PAIRED WAVEFORM CHANGE (uV) ===")

    paired = valid.pivot_table(
        index="wave",
        columns="perturbation_pct",
        values="paired_rms_uV",
        aggfunc="median",
    )

    print(paired.round(5).to_string())
    paired.to_csv(output / "paired_waveform_change.csv")

    print("\n=== MEDIAN INDEPENDENT CHANGE (uV) ===")

    independent = valid.pivot_table(
        index="wave",
        columns="perturbation_pct",
        values="independent_mean_uV",
        aggfunc="median",
    )

    print(independent.round(5).to_string())
    independent.to_csv(output / "independent_waveform_change.csv")

    print("\n=== CANCELLATION AT 10% PERTURBATION ===")

    focus = valid[valid.perturbation_pct == 10]

    cancellation = focus.groupby("wave").agg(
        feasible_pairs=("paired_rms_uV", "size"),
        median_paired_uV=("paired_rms_uV", "median"),
        median_independent_uV=("independent_mean_uV", "median"),
        median_cancellation_pct=("cancellation_pct", "median"),
        p95_cancellation_pct=(
            "cancellation_pct",
            lambda x: x.quantile(0.95),
        ),
    )

    print(cancellation.round(5).to_string())
    cancellation.to_csv(output / "cancellation.csv")

    rows = []

    for (wave, magnitude), group in data.groupby(
        ["wave", "perturbation_pct"]
    ):
        feasible = group[group.feasible]

        for threshold in THRESHOLDS:
            successes = int(
                (feasible.paired_rms_uV <= threshold).sum()
            )

            rows.append({
                "wave": wave,
                "perturbation_pct": magnitude,
                "threshold_uV": threshold,
                "total": len(group),
                "feasible": len(feasible),
                "near_equivalent": successes,
                "all_pct": 100 * successes / len(group),
                "conditional_pct": (
                    100 * successes / len(feasible)
                    if len(feasible) else np.nan
                ),
            })

    summary = pd.DataFrame(rows)

    summary.to_csv(
        output / "near_equivalence.csv",
        index=False,
    )

    print("\n=== 10% WEIGHT CHANGE WITHIN WAVEFORM TOLERANCE ===")

    print(
        summary[
            summary.perturbation_pct == 10
        ].round(5).to_string(index=False)
    )

    print("\n=== CANCELLATION BY LEAD (%) ===")

    leads = focus.pivot_table(
        index="lead",
        columns="wave",
        values="cancellation_pct",
        aggfunc="median",
    ).reindex(LEADS)

    print(leads.round(3).to_string())
    leads.to_csv(output / "cancellation_by_lead.csv")

    print("\n=== CANCELLATION BY DIAGNOSTIC CLASS (%) ===")

    classes = focus.pivot_table(
        index="label",
        columns="wave",
        values="cancellation_pct",
        aggfunc="median",
    )

    print(classes.round(3).to_string())
    classes.to_csv(output / "cancellation_by_class.csv")

    bootstrap(data, output)


def main():
    # Protect the shared experiment directory from concurrent writers.
    start = time.perf_counter()

    BASE.mkdir(parents=True, exist_ok=True)

    lock = (BASE / ".lock").open("a")

    try:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError:
        raise RuntimeError("G2 is already running.")

    output = Path("results/compensating_degeneracy")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Results already exist: {output}")

    output.mkdir()

    print("=== G2: COMPENSATING PARAMETER DEGENERACY ===")
    print("Output:", output)

    verify_math()

    cohort = select_patients()
    paths = archive_index()

    missing = [
        int(i) for i in cohort.ecg_id
        if int(i) not in paths
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing tensor archives: {missing[:10]}"
        )

    cohort.to_csv(output / "cohort.csv", index=False)

    print("\n=== COHORT ===")
    print(cohort.label.value_counts().to_string())
    print("Patients:", cohort.patient_id.nunique())
    print("Development folds 1–7 only.")

    rows = []

    for i, record in enumerate(
        cohort.itertuples(index=False), 1
    ):
        rows.extend(
            analyze(record, paths[int(record.ecg_id)])
        )

        if i % 50 == 0:
            print(f"Analyzed {i}/{len(cohort)} patients")

    data = pd.DataFrame(rows)

    expected = (
        len(cohort)
        * len(LEADS)
        * len(WAVES)
        * len(FRACTIONS)
    )

    if len(data) != expected:
        raise RuntimeError("Incomplete evaluation.")

    data.to_csv(
        output / "perturbations.csv",
        index=False,
    )

    summarize(data, output)

    elapsed = time.perf_counter() - start

    print("\n=== FINAL VERIFICATION ===")
    print("Patients:", cohort.patient_id.nunique())
    print("Perturbation evaluations:", len(data))
    print("Feasible evaluations:", int(data.feasible.sum()))
    print("Original tensors unchanged.")
    print("Validation and test folds excluded.")
    print(f"Elapsed: {elapsed / 60:.2f} minutes")

    (output / "DONE.txt").write_text(
        f"Evaluations: {len(data)}\n"
        f"Elapsed seconds: {elapsed:.3f}\n"
    )

    print("DONE |", output)


if __name__ == "__main__":
    main()
