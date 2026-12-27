"""Analyze saturation of fitted TCG parameter bounds."""

import ast
import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


MANIFEST = Path("results/commercial/matched_cohort.csv")
FITTER = Path("preprocessing/10cdfmodel.py")

OUTPUT = (
    Path("results/boundary_saturation")
    / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

LEADS = ("II", "V1", "V5")

COMPONENTS = (
    "P+", "P-", "Q+", "Q-",
    "R+", "R-", "S+", "S-", "T+", "T-",
)

FIELDS = (
    "weight_mV",
    "midpoint_ms",
    "spread_ms",
)

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

TOLERANCES = {
    "strict": 1e-6,
    "primary": 1e-3,
    "broad": 1e-2,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_bounds():
    # Recover the actual fitting bounds from the original implementation.
    source = FITTER.read_text()
    tree = ast.parse(source)

    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "fit_10cdf_beat"
    ]

    require(len(functions) == 1, "Cannot identify 10-CDF fitter")

    bounds = {}

    for node in functions[0].body:
        if not isinstance(node, ast.Assign):
            continue

        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue

            if target.id in {"lower", "upper"}:
                require(
                    target.id not in bounds,
                    f"Repeated bound assignment: {target.id}",
                )

                bounds[target.id] = np.asarray(
                    ast.literal_eval(node.value),
                    dtype=float,
                )

    require(
        set(bounds) == {"lower", "upper"},
        "Missing optimization bounds",
    )

    lower = bounds["lower"]
    upper = bounds["upper"]

    require(lower.shape == (31,), "Unexpected lower bounds")
    require(upper.shape == (31,), "Unexpected upper bounds")
    require(np.all(upper > lower), "Invalid parameter bounds")

    def unpack(values):
        # Convert solver parameter ordering into component-major tensor ordering.
        waves = values[:30].reshape(5, 6)

        result = np.empty((10, 3))

        result[0::2] = waves[:, [0, 2, 4]]
        result[1::2] = waves[:, [1, 3, 5]]

        return np.r_[result.ravel(), values[30]]

    return (
        unpack(lower),
        unpack(upper),
        hashlib.sha256(source.encode()).hexdigest(),
    )


def load_cohort():
    # Restrict the audit to the designated training and validation recordings.
    cohort = pd.read_csv(MANIFEST)

    cohort = cohort.loc[
        cohort["split"].isin(["train", "validation"])
    ].copy()

    cohort = cohort.sort_values("ecg_id").reset_index(drop=True)

    require(len(cohort) == 19228, "Unexpected cohort size")
    require(cohort.ecg_id.is_unique, "Duplicate ECG IDs")

    require(
        cohort.patient_id.notna().all(),
        "Missing patient IDs",
    )

    require(
        cohort.label.isin(CLASSES).all(),
        "Unexpected diagnostic class",
    )

    require(
        cohort.strat_fold.between(1, 9).all(),
        "Unexpected fold",
    )

    require(
        cohort["split"].eq("validation").sum() == 2146,
        "Unexpected validation size",
    )

    require(
        cohort.groupby("patient_id").strat_fold.nunique().max() == 1,
        "Patient crosses folds",
    )

    expected = np.where(
        cohort.strat_fold.eq(9),
        "validation",
        "train",
    )

    np.testing.assert_array_equal(
        cohort["split"].to_numpy(),
        expected,
    )

    return cohort


def load_tensor(ecg_id):
    # Validate archive identity, axis ordering and sampling metadata.
    path = Path(f"tcg_tensor_{ecg_id}.npz")

    with np.load(path, allow_pickle=False) as z:
        require(z["ecg_id"].item() == ecg_id, "ECG ID mismatch")
        require(tuple(z["leads"]) == LEADS, "Lead mismatch")
        require(tuple(z["components"]) == COMPONENTS, "Component mismatch")
        require(tuple(z["fields"]) == FIELDS, "Field mismatch")
        require(z["sampling_hz"].item() == 360, "Sampling mismatch")

        tensor = z["tensor"]
        baseline = z["baseline_mV"]
        rmse = z["rmse_mV"]
        converged = z["converged"]

    require(tensor.ndim == 4, f"Invalid tensor dimensions: {ecg_id}")
    require(tensor.shape[:3] == (3, 10, 3), "Tensor shape mismatch")

    n = tensor.shape[-1]

    require(n > 0, "No beats")
    require(baseline.shape == (3, n), "Baseline shape mismatch")
    require(rmse.shape == (3, n), "RMSE shape mismatch")
    require(converged.shape == (3, n), "Convergence shape mismatch")

    require(np.isfinite(tensor).all(), "Nonfinite tensor")
    require(np.isfinite(baseline).all(), "Nonfinite baseline")
    require(np.isfinite(rmse).all(), "Nonfinite RMSE")
    require((rmse >= 0).all(), "Negative RMSE")
    require(converged.all(), f"Unconverged fit: {ecg_id}")

    # Lead × beat × fitted parameter
    values = tensor.transpose(0, 3, 1, 2).reshape(3, n, 30)

    values = np.concatenate(
        [values, baseline[:, :, None]],
        axis=2,
    )

    return values, rmse * 1000


def main():
    # Measure parameter saturation relative to the original fitting constraints.
    OUTPUT.mkdir(parents=True, exist_ok=False)

    lower, upper, fingerprint = read_bounds()
    width = upper - lower

    cohort = load_cohort()

    names = [
        (component, field)
        for component in COMPONENTS
        for field in FIELDS
    ]

    names.append(("baseline", "baseline_mV"))

    bounds = pd.DataFrame({
        "component": [x[0] for x in names],
        "field": [x[1] for x in names],
        "lower": lower,
        "upper": upper,
    })

    bounds.to_csv(OUTPUT / "parameter_bounds.csv", index=False)

    (OUTPUT / "fitter_sha256.txt").write_text(
        fingerprint + "\n"
    )

    print("=== PARAMETER BOUNDARY SATURATION ===")
    print(f"ECGs: {len(cohort):,}")
    print(f"Patients: {cohort.patient_id.nunique():,}")
    print(f"Fitter SHA256: {fingerprint}")
    print(f"Output: {OUTPUT}")

    counts = np.zeros(
        (len(TOLERANCES), 3, 31, 2),
        dtype=np.int64,
    )

    denominators = np.zeros(3, dtype=np.int64)

    class_hits = np.zeros(
        (len(CLASSES), 3, 31),
        dtype=np.int64,
    )

    class_denominators = np.zeros(
        (len(CLASSES), 3),
        dtype=np.int64,
    )

    rows = []
    outliers = []

    for i, row in enumerate(cohort.itertuples(index=False), 1):
        eid = int(row.ecg_id)

        values, rmse = load_tensor(eid)

        n = values.shape[1]

        distance_lower = (values - lower) / width
        distance_upper = (upper - values) / width

        require(
            distance_lower.min() >= -1e-7
            and distance_upper.min() >= -1e-7,
            f"Parameter outside configured bounds: {eid}",
        )

        denominators += n

        for t, tolerance in enumerate(TOLERANCES.values()):
            counts[t, :, :, 0] += (
                distance_lower <= tolerance
            ).sum(axis=1)

            counts[t, :, :, 1] += (
                distance_upper <= tolerance
            ).sum(axis=1)

        near = (
            np.minimum(distance_lower, distance_upper)
            <= TOLERANCES["primary"]
        )

        k = CLASSES.index(row.label)

        class_hits[k] += near.sum(axis=1)
        class_denominators[k] += n

        for lead_index, lead in enumerate(LEADS):
            hits = near[lead_index]
            errors = rmse[lead_index]

            n_hits = hits.sum(axis=1)

            record = {
                "ecg_id": eid,
                "patient_id": row.patient_id,
                "split": row.split,
                "fold": row.strat_fold,
                "label": row.label,
                "lead": lead,
                "beats": n,
                "median_rmse_uV": np.median(errors),
                "max_rmse_uV": errors.max(),
                "mean_bound_count": n_hits.mean(),
                "any_bound_pct": 100 * (n_hits > 0).mean(),
                "bound_parameter_pct": 100 * hits.mean(),
                "P_bound_pct": 100 * hits[:, :6].mean(),
                "QRS_bound_pct": 100 * hits[:, 6:24].mean(),
                "T_bound_pct": 100 * hits[:, 24:30].mean(),
                "baseline_bound_pct": 100 * hits[:, 30].mean(),
            }

            rows.append(record)

            worst = int(np.argmax(errors))

            outliers.append({
                "ecg_id": eid,
                "patient_id": row.patient_id,
                "split": row.split,
                "label": row.label,
                "lead": lead,
                "beat_index": worst,
                "rmse_uV": errors[worst],
                "bound_count": int(n_hits[worst]),
                "bound_parameters": "|".join(
                    f"{names[j][0]}_{names[j][1]}"
                    for j in np.flatnonzero(hits[worst])
                ),
            })

        if i % 1000 == 0 or i == len(cohort):
            print(
                f"Processed {i:,}/{len(cohort):,}",
                flush=True,
            )

    summary_rows = []
    diagnostic_rows = []

    for t, (level, tolerance) in enumerate(TOLERANCES.items()):
        for l, lead in enumerate(LEADS):
            for j, (component, field) in enumerate(names):
                low, high = counts[t, l, j]

                summary_rows.append({
                    "tolerance": level,
                    "relative_distance": tolerance,
                    "lead": lead,
                    "component": component,
                    "field": field,
                    "fits": denominators[l],
                    "lower_hits": low,
                    "upper_hits": high,
                    "lower_pct": 100 * low / denominators[l],
                    "upper_pct": 100 * high / denominators[l],
                    "either_pct": 100 * (low + high) / denominators[l],
                })

    for k, label in enumerate(CLASSES):
        for l, lead in enumerate(LEADS):
            for j, (component, field) in enumerate(names):
                diagnostic_rows.append({
                    "label": label,
                    "lead": lead,
                    "component": component,
                    "field": field,
                    "fits": class_denominators[k, l],
                    "bound_hits": class_hits[k, l, j],
                    "bound_pct": (
                        100 * class_hits[k, l, j]
                        / class_denominators[k, l]
                    ),
                })

    summary = pd.DataFrame(summary_rows)
    diagnostic = pd.DataFrame(diagnostic_rows)
    records = pd.DataFrame(rows)

    worst = pd.DataFrame(outliers).sort_values(
        "rmse_uV",
        ascending=False,
    )

    require(
        len(records) == 3 * len(cohort),
        "Unexpected ECG-lead count",
    )

    require(
        int(denominators.sum()) == 651003,
        "Fit count differs from archive audit",
    )

    summary.to_csv(
        OUTPUT / "boundary_frequency.csv",
        index=False,
    )

    diagnostic.to_csv(
        OUTPUT / "boundary_by_class.csv",
        index=False,
    )

    records.to_csv(
        OUTPUT / "ecg_lead_quality.csv",
        index=False,
    )

    worst.to_csv(
        OUTPUT / "worst_fits.csv",
        index=False,
    )

    primary = summary.loc[
        summary.tolerance.eq("primary")
    ].copy()

    print("\n=== MOST FREQUENT PARAMETER BOUNDARIES ===")

    print(
        primary.nlargest(25, "either_pct")[
            [
                "lead", "component", "field",
                "lower_pct", "upper_pct", "either_pct",
            ]
        ].round(3).to_string(index=False)
    )

    print("\n=== T-WAVE BOUNDARIES ===")

    print(
        primary.loc[
            primary.component.isin(["T+", "T-"]),
            [
                "lead", "component", "field",
                "lower_pct", "upper_pct", "either_pct",
            ],
        ].round(3).to_string(index=False)
    )

    quality_metrics = [
        "median_rmse_uV",
        "mean_bound_count",
        "any_bound_pct",
        "bound_parameter_pct",
        "P_bound_pct",
        "QRS_bound_pct",
        "T_bound_pct",
        "baseline_bound_pct",
    ]

    # Equal patient weighting within each assigned class
    patient = records.groupby(
        ["patient_id", "label", "lead"],
        as_index=False,
    )[quality_metrics].median()

    by_class = patient.groupby(
        ["label", "lead"]
    )[quality_metrics].median()

    by_class.to_csv(OUTPUT / "patient_weighted_quality.csv")

    print("\n=== PATIENT-WEIGHTED QUALITY BY CLASS AND LEAD ===")
    print(by_class.round(3).to_string())

    print("\n=== BOUNDARY SATURATION AND RECONSTRUCTION ERROR ===")

    associations = []

    for lead in LEADS:
        subset = records.loc[records.lead.eq(lead)]

        per_patient = subset.groupby(
            "patient_id"
        )[quality_metrics].median()

        for metric in [
            "mean_bound_count",
            "P_bound_pct",
            "QRS_bound_pct",
            "T_bound_pct",
        ]:
            rho = per_patient[metric].corr(
                per_patient["median_rmse_uV"],
                method="spearman",
            )

            associations.append({
                "lead": lead,
                "metric": metric,
                "patients": len(per_patient),
                "spearman_rho": rho,
            })

    associations = pd.DataFrame(associations)

    associations.to_csv(
        OUTPUT / "error_associations.csv",
        index=False,
    )

    print(associations.round(4).to_string(index=False))

    print("\n=== SENSITIVITY TO BOUNDARY DEFINITION ===")

    sensitivity = summary.groupby(
        ["tolerance", "lead"]
    ).either_pct.mean().unstack()

    print(sensitivity.round(4).to_string())

    sensitivity.to_csv(
        OUTPUT / "tolerance_sensitivity.csv"
    )

    print("\n=== 15 WORST INDIVIDUAL FITS ===")

    print(
        worst.head(15)[
            [
                "ecg_id", "label", "lead",
                "beat_index", "rmse_uV", "bound_count",
            ]
        ].round(3).to_string(index=False)
    )

    print(f"\nVerified lead-beat fits: {denominators.sum():,}")
    print(f"DONE | {OUTPUT}")


if __name__ == "__main__":
    main()