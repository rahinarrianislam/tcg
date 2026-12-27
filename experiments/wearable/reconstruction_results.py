"""Analyze wearable ECG reconstruction results."""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.wearable.reconstruction_benchmark import (
    RUN,
    RECORDINGS,
    CONDITIONS,
    SEEDS,
    WINDOW,
)


OUTPUT = RUN / "analysis"

METHODS = (
    "noisy",
    "lowpass",
    "bandpass",
    "nlms",
    "shifted_nlms",
    "tcg",
    "bandpass_tcg",
)

WINDOW_COUNTS = {
    "TRM107-RHC1": 118,
    "TRM127-RHC1": 338,
    "TRM170-RHC1": 275,
    "TRM170-RHC2": 478,
}

METRICS = [
    "rmse_uV",
    "mae_uV",
    "pearson_r",
    "r2",
    "snr_gain_db",
    "near_qrs_uV",
    "later_uV",
    "filtered_reference_uV",
]

KEYS = [
    "patient",
    "recording",
    "start",
    "condition",
    "seed",
]


def load_results():
    conditions = [(42, "clean")] + [
        (seed, f"{snr}dB")
        for snr in CONDITIONS
        for seed in SEEDS
    ]

    frames = []
    expected = set()
    missing = []

    for recording in RECORDINGS:
        n = WINDOW_COUNTS[recording]

        for seed, condition in conditions:
            for first in range(0, n, 25):
                path = RUN / (
                    f"{recording}_{condition}_"
                    f"seed{seed}_{first:05d}.csv"
                )

                expected.add(path.name)

                if not path.is_file():
                    missing.append(path.name)
                    continue

                d = pd.read_csv(path)

                if d.empty:
                    raise ValueError(f"Empty checkpoint: {path}")

                if not d.recording.eq(recording).all():
                    raise ValueError(f"Recording mismatch: {path}")

                if not d.patient.eq(recording.split("-")[0]).all():
                    raise ValueError(f"Patient mismatch: {path}")

                if not d.condition.eq(condition).all():
                    raise ValueError(f"Condition mismatch: {path}")

                if not d.seed.eq(seed).all():
                    raise ValueError(f"Seed mismatch: {path}")

                starts = np.arange(
                    first,
                    min(first + 25, n),
                ) * WINDOW

                np.testing.assert_array_equal(
                    np.sort(d.start.unique()),
                    starts,
                )

                frames.append(d)

    print(f"Expected checkpoints: {len(expected)}")
    print(f"Loaded checkpoints: {len(frames)}")
    print(f"Missing checkpoints: {len(missing)}")

    if missing:
        print("\n".join(missing[:20]))
        raise ValueError("Incomplete reconstruction benchmark.")

    d = pd.concat(frames, ignore_index=True)

    if d.duplicated(KEYS + ["method"]).any():
        raise ValueError("Duplicate window-method results.")

    valid_methods = set(METHODS) | {
        "detection_failure",
        "invalid_reference",
    }

    if not set(d.method).issubset(valid_methods):
        raise ValueError("Unexpected reconstruction method.")

    # require all methods or one explicit failure per window
    for key, group in d.groupby(KEYS, sort=False):
        methods = set(group.method)

        if methods == set(METHODS):
            if group.peak.nunique(dropna=False) != 1:
                raise ValueError(f"Peak mismatch: {key}")

        elif methods not in (
            {"detection_failure"},
            {"invalid_reference"},
        ):
            raise ValueError(f"Incomplete method set: {key}")

    n_windows = len(d[KEYS].drop_duplicates())

    if n_windows != 15717:
        raise ValueError(f"Unexpected evaluation count: {n_windows}")

    if not d.converged.isin([True, False]).all():
        raise ValueError("Invalid convergence flags.")

    print(f"Window-condition evaluations: {n_windows:,}")
    print(f"Total method rows: {len(d):,}")
    print(f"Patients: {d.patient.nunique()}")

    return d


def quality_summary(d):
    failures = d[
        d.method.isin([
            "detection_failure",
            "invalid_reference",
        ])
    ]

    print("\n=== DETECTION AND REFERENCE FAILURES ===")

    if failures.empty:
        print("None")
    else:
        print(
            failures.groupby(
                ["condition", "method"]
            ).size().to_string()
        )

    methods = d[d.method.isin(METHODS)]

    quality = methods.groupby(
        ["condition", "method"]
    ).agg(
        attempted=("converged", "size"),
        converged=("converged", "sum"),
    )

    quality["failed"] = (
        quality.attempted - quality.converged
    )

    quality["success_pct"] = (
        100 * quality.converged / quality.attempted
    )

    print("\n=== METHOD COMPLETION ===")
    print(quality.round(3).to_string())

    quality.to_csv(OUTPUT / "completion.csv")

    failures.to_csv(
        OUTPUT / "window_failures.csv",
        index=False,
    )


def matched_windows(d):
    successful = d[
        d.method.isin(METHODS)
        & d.converged.eq(True)
    ].copy()

    # compare all methods on identical successful windows
    count = successful.groupby(KEYS).method.transform(
        "nunique"
    )

    matched = successful[count.eq(len(METHODS))].copy()

    if matched.empty:
        raise ValueError("No complete matched windows.")

    required = [
        "rmse_uV",
        "mae_uV",
        "near_qrs_uV",
        "later_uV",
        "filtered_reference_uV",
    ]

    if not np.isfinite(
        matched[required].to_numpy()
    ).all():
        raise ValueError("Nonfinite reconstruction errors.")

    coverage = matched.groupby(
        ["condition", "patient"]
    ).size() // len(METHODS)

    print("\n=== MATCHED WINDOW-DRAWS ===")
    print(coverage.to_string())

    coverage.to_csv(OUTPUT / "matched_coverage.csv")

    return matched


def patient_summary(d):
    # aggregate repeated noise draws within each window
    windows = d.groupby(
        [
            "patient",
            "recording",
            "start",
            "condition",
            "method",
        ]
    )[METRICS].median()

    # give each patient equal weight in the final summary
    patients = windows.groupby(
        ["patient", "condition", "method"]
    ).median()

    summary = patients.groupby(
        ["condition", "method"]
    ).median()

    patients.to_csv(OUTPUT / "patient_metrics.csv")
    summary.to_csv(OUTPUT / "summary.csv")

    order = ["clean", "20dB", "10dB", "5dB", "0dB"]

    for metric in METRICS:
        table = summary[metric].unstack("condition")

        table = table.reindex(
            index=METHODS,
            columns=order,
        )

        print(f"\n=== {metric} ===")
        print(table.round(4).to_string())

    print("\n=== PER-PATIENT RMSE AT 10 dB ===")

    table = patients.xs(
        "10dB",
        level="condition",
    )["rmse_uV"].unstack("patient")

    print(table.round(3).to_string())


def paired_comparisons(d):
    comparisons = [
        ("tcg", "noisy"),
        ("tcg", "bandpass"),
        ("bandpass_tcg", "bandpass"),
        ("bandpass_tcg", "nlms"),
        ("bandpass_tcg", "tcg"),
        ("nlms", "shifted_nlms"),
    ]

    wide = d.pivot(
        index=KEYS,
        columns="method",
        values="rmse_uV",
    )

    rows = []

    for candidate, reference in comparisons:
        # positive differences favor the candidate
        delta = wide[reference] - wide[candidate]

        window = delta.groupby(
            level=[
                "patient",
                "recording",
                "start",
                "condition",
            ]
        ).median()

        patient = window.groupby(
            level=["patient", "condition"]
        ).median()

        for condition in (
            "clean",
            "20dB",
            "10dB",
            "5dB",
            "0dB",
        ):
            if condition not in patient.index.get_level_values(
                "condition"
            ):
                continue

            values = patient.xs(
                condition,
                level="condition",
            )

            rows.append({
                "candidate": candidate,
                "reference": reference,
                "condition": condition,
                "median_improvement_uV": values.median(),
                "patients_improved": int((values > 0).sum()),
                "patients": len(values),
                "minimum_uV": values.min(),
                "maximum_uV": values.max(),
            })

    results = pd.DataFrame(rows)

    print("\n=== PAIRED RMSE IMPROVEMENTS ===")
    print("Positive values favor the candidate.")
    print(results.round(3).to_string(index=False))

    results.to_csv(
        OUTPUT / "paired_improvements.csv",
        index=False,
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print(f"Reading {RUN}")

    d = load_results()

    quality_summary(d)

    matched = matched_windows(d)

    patient_summary(matched)
    paired_comparisons(matched)

    print(f"\nDONE | {OUTPUT}")


if __name__ == "__main__":
    main()