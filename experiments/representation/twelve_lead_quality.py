"""Audit twelve-lead TCG constraints and accelerated fitting."""

from pathlib import Path
from datetime import datetime
from time import perf_counter
from collections import Counter

import numpy as np
import pandas as pd

from experiments.commercial.train_multilabel_tcg import (
    load_cohort,
    load_targets,
)


ROOT = Path("results/hyp_twelve_lead_v1")
SOURCE = ROOT / "tensors"

OUTPUT = (
    Path("results/twelve_lead_quality_v1")
    / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

COMPONENTS = tuple(
    wave + sign
    for wave in "PQRST"
    for sign in ("+", "-")
)

FIELDS = (
    "weight_mV",
    "midpoint_ms",
    "spread_ms",
)

# Bounds follow the original signed ten-CDF parameterization.
LOWER = np.array([
    [0, -240, 3],
    [0, -240, 3],
    [0, -60, 2],
    [0, -60, 2],
    [0, -10, 2],
    [0, -10, 2],
    [0, 15, 2],
    [0, 15, 2],
    [-6, 110, 5],
    [-6, 110, 5],
], dtype=float)

UPPER = np.array([
    [3, -70, 45],
    [3, -70, 45],
    [3, -15, 25],
    [3, -15, 25],
    [10, 10, 25],
    [10, 10, 25],
    [5, 80, 30],
    [5, 80, 30],
    [6, 460, 120],
    [6, 460, 150],
], dtype=float)

TOLERANCES = {
    "strict": 0.0001,
    "primary": 0.001,
    "broad": 0.01,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def acceleration_audit():
    table = pd.read_csv(
        ROOT / "acceleration_validation.csv"
    )

    require(len(table) > 0, "Empty acceleration benchmark")

    print("\n=== ACCELERATED FITTING AGREEMENT ===")
    print("Paired fits:", len(table))
    print("ECGs:", table.ecg_id.nunique())

    print("\n=== CONVERGENCE ===")

    for column in ("base_converged", "A2_converged"):
        print(column)
        print(table[column].value_counts().to_string())

    difference = (
        table.A2_rmse_uV - table.base_rmse_uV
    )

    np.testing.assert_allclose(
        difference,
        table.rmse_delta_uV,
        atol=1e-6,
        rtol=1e-6,
    )

    table["absolute_rmse_delta_uV"] = difference.abs()

    columns = [
        "base_ms",
        "A2_ms",
        "speedup",
        "base_rmse_uV",
        "A2_rmse_uV",
        "rmse_delta_uV",
        "absolute_rmse_delta_uV",
        "wave_delta_uV",
    ]

    require(
        np.isfinite(table[columns].to_numpy()).all(),
        "Nonfinite acceleration benchmark values",
    )

    summary = table[columns].quantile(
        [0, 0.01, 0.25, 0.5, 0.75, 0.95, 0.99, 1]
    ).T

    print("\n=== ACCELERATION DISTRIBUTIONS ===")
    print(summary.round(6).to_string())

    by_lead = table.groupby("lead").agg(
        fits=("ecg_id", "size"),
        median_speedup=("speedup", "median"),
        median_base_rmse=("base_rmse_uV", "median"),
        median_A2_rmse=("A2_rmse_uV", "median"),
        median_delta=("rmse_delta_uV", "median"),
        median_wave_delta=("wave_delta_uV", "median"),
        p95_wave_delta=(
            "wave_delta_uV",
            lambda x: x.quantile(0.95),
        ),
        max_wave_delta=("wave_delta_uV", "max"),
    )

    print("\n=== ACCELERATION BY LEAD ===")
    print(by_lead.round(5).to_string())

    summary.to_csv(OUTPUT / "acceleration_summary.csv")
    by_lead.to_csv(OUTPUT / "acceleration_by_lead.csv")

    table.nlargest(25, "wave_delta_uV").to_csv(
        OUTPUT / "largest_fitter_disagreements.csv",
        index=False,
    )


def inspect_fallback():
    source = Path(
        "experiments/representation/hyp_twelve_lead.py"
    ).read_text().splitlines()

    print("\n=== SOLVER AND FALLBACK IMPLEMENTATION ===")

    selected = set()

    for i, line in enumerate(source):
        if any(
            term in line.lower()
            for term in (
                "fallback",
                "extraction_method",
                "not converged",
                "not success",
                "fit_a2",
                "fit_base",
            )
        ):
            selected.update(
                range(max(0, i - 2), min(len(source), i + 4))
            )

    for i in sorted(selected):
        print(f"{i + 1:4d} | {source[i]}")

    print(
        "\nExact fallback counts require preserved "
        "per-fit solver provenance."
    )


def main():
    start = perf_counter()

    require(
        (ROOT / "DONE.txt").exists(),
        "H5-A completion missing",
    )

    OUTPUT.mkdir(parents=True, exist_ok=False)

    print("=== H5-D TWELVE-LEAD QUALITY ===")
    print("Output:", OUTPUT)

    cohort, folds = load_cohort()
    targets, eligible = load_targets(cohort, folds)

    expected = cohort.ecg_id.to_numpy()

    require(len(expected) == 19228, "Unexpected cohort")
    require((folds <= 9).all(), "Fold 10 detected")

    acceleration_audit()
    inspect_fallback()

    counters = {
        key: np.zeros((12, 10, 3), dtype=np.int64)
        for key in TOLERANCES
    }

    lower_counts = np.zeros((12, 10, 3), dtype=np.int64)
    upper_counts = lower_counts.copy()

    methods = Counter()
    total_beats = 0
    failed = 0
    rows = []

    print("\n=== SCANNING TENSORS ===")

    for i, ecg_id in enumerate(expected):
        path = SOURCE / f"tcg12_{ecg_id}.npz"

        with np.load(path, allow_pickle=False) as z:
            require(
                int(z["ecg_id"].item()) == int(ecg_id),
                f"Identity mismatch: {path}",
            )

            np.testing.assert_array_equal(z["leads"], LEADS)
            np.testing.assert_array_equal(
                z["components"], COMPONENTS
            )
            np.testing.assert_array_equal(z["fields"], FIELDS)

            x = z["tensor"]
            base = z["baseline_mV"]
            rmse = z["rmse_mV"] * 1000
            converged = z["converged"]

            methods[str(z["extraction_method"].item())] += 1

        require(
            x.ndim == 4 and x.shape[:3] == (12, 10, 3),
            f"Invalid tensor dimensions: {path}",
        )

        beats = x.shape[-1]

        require(beats > 0, "Empty beat axis")

        require(
            base.shape == rmse.shape == converged.shape
            == (12, beats),
            f"Metadata shape error: {path}",
        )

        require(
            np.isfinite(x).all()
            and np.isfinite(base).all()
            and np.isfinite(rmse).all(),
            f"Nonfinite tensor: {path}",
        )

        require(
            (rmse >= 0).all(),
            f"Negative RMSE: {path}",
        )

        total_beats += beats
        failed += int((~converged.astype(bool)).sum())

        # Express distance from each boundary as a fraction
        # of that parameter's allowed interval.
        u = (
            (x - LOWER[None, :, :, None])
            / (UPPER - LOWER)[None, :, :, None]
        )

        require(
            u.min() >= -1e-6 and u.max() <= 1 + 1e-6,
            f"Parameter outside reference bounds: {path}",
        )

        for name, tolerance in TOLERANCES.items():
            bound = (
                (u <= tolerance)
                | (u >= 1 - tolerance)
            )

            counters[name] += bound.sum(axis=-1)

        tolerance = TOLERANCES["primary"]

        low = u <= tolerance
        high = u >= 1 - tolerance

        lower_counts += low.sum(axis=-1)
        upper_counts += high.sum(axis=-1)

        bound = low | high

        baseline_hit = np.abs(base) >= 5 - 10 * tolerance

        # Retain recording-level statistics for clustered analyses.
        for j, lead in enumerate(LEADS):
            rows.append((
                int(ecg_id),
                cohort.patient_id.iat[i],
                int(folds[i]),
                lead,
                beats,
                int(targets[i, 1]),
                bool(eligible[i, 1]),
                float(np.median(rmse[j])),
                float(np.max(rmse[j])),
                float(100 * bound[j].mean()),
                float(100 * bound[j, :2].mean()),
                float(100 * bound[j, 2:8].mean()),
                float(100 * bound[j, 8:].mean()),
                float(100 * baseline_hit[j].mean()),
            ))

        if (i + 1) % 1000 == 0:
            print(
                f"Verified {i + 1}/{len(expected)}",
                flush=True,
            )

    require(total_beats == 217001, "Unexpected beat count")

    records = pd.DataFrame(rows, columns=[
        "ecg_id",
        "patient_id",
        "fold",
        "lead",
        "beats",
        "HYP",
        "eligible_HYP",
        "median_rmse_uV",
        "max_rmse_uV",
        "bound_pct",
        "P_bound_pct",
        "QRS_bound_pct",
        "T_bound_pct",
        "baseline_bound_pct",
    ])

    records.to_csv(
        OUTPUT / "recording_quality.csv",
        index=False,
    )

    parameters = []

    for j, lead in enumerate(LEADS):
        for c, component in enumerate(COMPONENTS):
            for k, field in enumerate(FIELDS):
                parameters.append({
                    "lead": lead,
                    "component": component,
                    "field": field,
                    "lower_pct": (
                        100 * lower_counts[j, c, k] / total_beats
                    ),
                    "upper_pct": (
                        100 * upper_counts[j, c, k] / total_beats
                    ),
                    **{
                        name: (
                            100 * array[j, c, k] / total_beats
                        )
                        for name, array in counters.items()
                    },
                })

    parameters = pd.DataFrame(parameters)

    parameters.to_csv(
        OUTPUT / "parameter_saturation.csv",
        index=False,
    )

    print("\n=== MOST SATURATED PARAMETERS ===")

    print(
        parameters.nlargest(30, "primary")
        .round(4)
        .to_string(index=False)
    )

    print("\n=== SATURATION BY LEAD ===")

    sensitivity = parameters.groupby("lead")[
        list(TOLERANCES)
    ].mean().reindex(LEADS)

    print(sensitivity.round(4).to_string())

    sensitivity.to_csv(
        OUTPUT / "saturation_by_lead.csv"
    )

    val = records.loc[
        records.fold.eq(9) & records.eligible_HYP
    ].copy()

    columns = [
        "median_rmse_uV",
        "bound_pct",
        "P_bound_pct",
        "QRS_bound_pct",
        "T_bound_pct",
        "baseline_bound_pct",
    ]

    # Give each patient equal weight within each label stratum.
    patient = val.groupby(
        ["patient_id", "lead", "HYP"]
    )[columns].mean().reset_index()

    summary = patient.groupby(
        ["lead", "HYP"]
    )[columns].median()

    difference = (
        summary.xs(1, level="HYP")
        - summary.xs(0, level="HYP")
    ).reindex(LEADS)

    print("\n=== HYP POSITIVE MINUS NEGATIVE ===")
    print(difference.round(4).to_string())

    summary.to_csv(OUTPUT / "hyp_quality.csv")

    difference.to_csv(
        OUTPUT / "hyp_quality_difference.csv"
    )

    print("\n=== EXTRACTION METHODS ===")
    print(dict(methods))

    print("\n=== FINAL VERIFICATION ===")
    print("ECGs:", len(expected))
    print("Beats:", total_beats)
    print("Lead-beat fits:", total_beats * 12)
    print("Nonconverged fits:", failed)
    print("Fold 10 excluded.")
    print("Original archives unchanged.")

    elapsed = perf_counter() - start

    (OUTPUT / "DONE.txt").write_text(
        f"ECGs: {len(expected)}\n"
        f"Fits: {total_beats * 12}\n"
        f"Failed: {failed}\n"
        f"Elapsed seconds: {elapsed:.3f}\n"
    )

    print(f"Elapsed: {elapsed / 60:.2f} minutes")
    print("DONE |", OUTPUT)


if __name__ == "__main__":
    main()
