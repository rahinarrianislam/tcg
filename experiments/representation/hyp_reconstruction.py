"""Investigate associations between reconstruction fidelity and HYP detection."""


from pathlib import Path
from datetime import datetime
from time import perf_counter
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


PREDICTIONS = Path(
    "results/multilabel_tcg_v1/fde6526b2f1c287abd14"
)

QUALITY = Path(
    "results/boundary_saturation/"
    "20261223_203913_326476/ecg_lead_quality.csv"
)

OUTPUT = (
    Path("results/hyp_reconstruction")
    / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

LEADS = ("II", "V1", "V5")
CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

METRICS = (
    "median_rmse_uV",
    "max_rmse_uV",
    "mean_bound_count",
    "P_bound_pct",
    "QRS_bound_pct",
    "T_bound_pct",
)

N_BOOT = 10000
SEED = 42


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def load_data():
    config = json.loads(
        (PREDICTIONS / "configuration.json").read_text()
    )

    require(config["representation"] == "qrs_t", "Wrong representation")
    require(config["validation_fold"] == 9, "Wrong validation fold")
    require(config["threshold"] == 0.5, "Unexpected threshold")

    with np.load(
        PREDICTIONS / "ensemble_predictions.npz",
        allow_pickle=False,
    ) as z:
        ids = z["ecg_id"]
        patients = z["patient_id"]
        y = z["actual"]
        eligible = z["eligible"]
        probabilities = z["probabilities"]
        classes = z["classes"]

    np.testing.assert_array_equal(classes, CLASSES)

    require(ids.shape == (2146,), "Unexpected ECG count")
    require(patients.shape == (2146,), "Patient shape mismatch")

    require(
        y.shape == eligible.shape
        == probabilities.shape == (2146, 5),
        "Prediction dimensions mismatch",
    )

    require(np.unique(ids).size == 2146, "Duplicate ECG IDs")
    require(np.unique(patients).size == 1917, "Patient count mismatch")
    require(np.isfinite(patients).all(), "Invalid patient IDs")
    require(np.isfinite(probabilities).all(), "Invalid predictions")

    require(
        ((probabilities >= 0) & (probabilities <= 1)).all(),
        "Probabilities outside valid range",
    )

    require(
        np.isin(eligible, [0, 1]).all(),
        "Invalid eligibility mask",
    )

    eligible = eligible.astype(bool)

    require(
        np.isin(y[eligible], [0, 1]).all(),
        "Invalid eligible targets",
    )

    hyp = CLASSES.index("HYP")
    valid = eligible[:, hyp]

    predictions = pd.DataFrame({
        "ecg_id": ids[valid],
        "patient_id": patients[valid],
        "hyp_actual": y[valid, hyp].astype(int),
        "hyp_probability": probabilities[valid, hyp],
        "positive_classes": (
            (y[valid] == 1) & eligible[valid]
        ).sum(axis=1),
    })

    predictions["hyp_predicted"] = (
        predictions.hyp_probability >= config["threshold"]
    ).astype(int)

    predictions["outcome"] = np.select(
        [
            predictions.hyp_actual.eq(1)
            & predictions.hyp_predicted.eq(1),

            predictions.hyp_actual.eq(1)
            & predictions.hyp_predicted.eq(0),

            predictions.hyp_actual.eq(0)
            & predictions.hyp_predicted.eq(1),

            predictions.hyp_actual.eq(0)
            & predictions.hyp_predicted.eq(0),
        ],
        ["TP", "FN", "FP", "TN"],
        default="invalid",
    )

    expected = {
        "TP": 89,
        "FN": 179,
        "FP": 35,
        "TN": 1842,
    }

    require(
        predictions.outcome.value_counts().to_dict() == expected,
        "Historical HYP confusion matrix mismatch",
    )

    quality = pd.read_csv(QUALITY)

    quality = quality.loc[
        quality["split"].eq("validation")
    ].copy()

    require(len(quality) == 2146 * 3, "Quality count mismatch")
    require(set(quality.lead) == set(LEADS), "Lead mismatch")
    require(quality.fold.eq(9).all(), "Unexpected quality fold")

    require(
        not quality.duplicated(["ecg_id", "lead"]).any(),
        "Duplicate ECG-lead rows",
    )

    require(
        quality.groupby("ecg_id").lead.nunique().eq(3).all(),
        "Incomplete lead coverage",
    )

    require(
        np.isfinite(quality[list(METRICS)].to_numpy()).all(),
        "Nonfinite quality metrics",
    )

    merged = predictions.merge(
        quality,
        on=["ecg_id", "patient_id"],
        how="inner",
        validate="one_to_many",
    )

    require(
        len(merged) == len(predictions) * 3,
        "Prediction and quality alignment failed",
    )

    require(
        merged.groupby("ecg_id").size().eq(3).all(),
        "Unexpected matched lead count",
    )

    return predictions, merged


def describe_outcomes(data):
    patient = data.groupby(
        ["patient_id", "lead", "outcome"],
        as_index=False,
    )[list(METRICS)].median()

    summary = patient.groupby(
        ["lead", "outcome"]
    )[list(METRICS)].median()

    summary.to_csv(OUTPUT / "quality_by_outcome.csv")

    print("\n=== PATIENT-WEIGHTED QUALITY BY OUTCOME ===")
    print(summary.round(4).to_string())


def bootstrap_quality(data):
    positive = data.loc[data.hyp_actual.eq(1)].copy()

    patient = positive.groupby(
        ["patient_id", "lead", "outcome"],
        as_index=False,
    )[list(METRICS)].median()

    ids = np.sort(patient.patient_id.unique())
    n = len(ids)

    require(n > 1, "Insufficient patients")

    columns = pd.MultiIndex.from_product(
        [METRICS, LEADS]
    )

    arrays = {}

    for outcome in ("TP", "FN"):
        subset = patient.loc[patient.outcome.eq(outcome)]

        table = subset.pivot(
            index="patient_id",
            columns="lead",
            values=list(METRICS),
        )

        arrays[outcome] = table.reindex(
            index=ids,
            columns=columns,
        ).to_numpy(dtype=float)

    tp = arrays["TP"]
    fn = arrays["FN"]

    require(np.isfinite(tp).any(axis=0).all(), "Missing TP group")
    require(np.isfinite(fn).any(axis=0).all(), "Missing FN group")

    tp_median = np.nanmedian(tp, axis=0)
    fn_median = np.nanmedian(fn, axis=0)

    observed = fn_median - tp_median

    rng = np.random.default_rng(SEED)

    draws = np.empty(
        (N_BOOT, observed.size),
        dtype=float,
    )

    # Resample complete patient clusters, retaining both outcomes
    # if a patient has multiple recordings with different calls.
    for start in range(0, N_BOOT, 100):
        stop = min(start + 100, N_BOOT)

        sample = rng.integers(
            0, n,
            size=(stop - start, n),
        )

        draws[start:stop] = (
            np.nanmedian(fn[sample], axis=1)
            - np.nanmedian(tp[sample], axis=1)
        )

        if stop % 1000 == 0:
            print(
                f"Bootstrap {stop}/{N_BOOT}",
                flush=True,
            )

    require(np.isfinite(draws).all(), "Invalid bootstrap draws")

    lo, hi = np.quantile(
        draws,
        [0.025, 0.975],
        axis=0,
    )

    # Family-wise adjustment across 18 quality comparisons.
    tail = 0.025 / observed.size

    adjusted_lo, adjusted_hi = np.quantile(
        draws,
        [tail, 1 - tail],
        axis=0,
    )

    rows = []

    for i, (metric, lead) in enumerate(columns):
        rows.append({
            "lead": lead,
            "metric": metric,
            "TP_patients": int(np.isfinite(tp[:, i]).sum()),
            "FN_patients": int(np.isfinite(fn[:, i]).sum()),
            "TP_median": tp_median[i],
            "FN_median": fn_median[i],
            "FN_minus_TP": observed[i],
            "lower_95": lo[i],
            "upper_95": hi[i],
            "adjusted_lower": adjusted_lo[i],
            "adjusted_upper": adjusted_hi[i],
            "adjusted_excludes_zero": (
                adjusted_lo[i] > 0
                or adjusted_hi[i] < 0
            ),
        })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT / "patient_cluster_bootstrap.csv",
        index=False,
    )

    np.savez_compressed(
        OUTPUT / "bootstrap_draws.npz",
        draws=draws,
        metrics=np.asarray([m for m, l in columns]),
        leads=np.asarray([l for m, l in columns]),
    )

    print("\n=== FALSE NEGATIVES MINUS TRUE POSITIVES ===")
    print("Positive differences indicate greater error or saturation in misses.")
    print(result.round(5).to_string(index=False))


def probability_associations(data):
    positive = data.loc[data.hyp_actual.eq(1)].copy()

    patient = positive.groupby(
        ["patient_id", "lead"],
        as_index=False,
    )[list(METRICS) + ["hyp_probability"]].median()

    rows = []

    for lead in LEADS:
        subset = patient.loc[patient.lead.eq(lead)]

        for metric in METRICS:
            if subset[metric].nunique() < 2:
                rho = np.nan
                p_value = np.nan
            else:
                result = spearmanr(
                    subset[metric],
                    subset.hyp_probability,
                )

                rho = result.statistic
                p_value = result.pvalue

            rows.append({
                "lead": lead,
                "metric": metric,
                "patients": len(subset),
                "spearman_rho": rho,
                "p_value": p_value,
            })

    result = pd.DataFrame(rows)

    result["adjusted_p"] = np.minimum(
        result.p_value * len(result),
        1.0,
    )

    result.to_csv(
        OUTPUT / "probability_associations.csv",
        index=False,
    )

    print("\n=== HYP PROBABILITY ASSOCIATIONS ===")
    print(result.round(6).to_string(index=False))


def quality_quartiles(data):
    positive = data.loc[data.hyp_actual.eq(1)].copy()

    patient = positive.groupby(
        ["patient_id", "lead"],
        as_index=False,
    ).agg(
        median_rmse_uV=("median_rmse_uV", "median"),
        mean_bound_count=("mean_bound_count", "median"),
        QRS_bound_pct=("QRS_bound_pct", "median"),
        T_bound_pct=("T_bound_pct", "median"),
        hyp_probability=("hyp_probability", "median"),
        detection_fraction=("hyp_predicted", "mean"),
    )

    rows = []

    for lead in LEADS:
        for metric in [
            "median_rmse_uV",
            "mean_bound_count",
            "QRS_bound_pct",
            "T_bound_pct",
        ]:
            subset = patient.loc[
                patient.lead.eq(lead)
            ].copy()

            subset["quartile"] = pd.qcut(
                subset[metric],
                q=4,
                labels=False,
                duplicates="drop",
            )

            for quartile, group in subset.groupby("quartile"):
                rows.append({
                    "lead": lead,
                    "metric": metric,
                    "quartile": int(quartile) + 1,
                    "patients": len(group),
                    "metric_min": group[metric].min(),
                    "metric_median": group[metric].median(),
                    "metric_max": group[metric].max(),
                    "mean_detection_fraction": (
                        group.detection_fraction.mean()
                    ),
                    "median_hyp_probability": (
                        group.hyp_probability.median()
                    ),
                })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT / "quality_quartiles.csv",
        index=False,
    )

    print("\n=== HYP DETECTION BY RECONSTRUCTION ERROR ===")

    print(
        result.loc[result.metric.eq("median_rmse_uV")]
        .round(5)
        .to_string(index=False)
    )


def label_complexity(predictions):
    positive = predictions.loc[
        predictions.hyp_actual.eq(1)
    ].copy()

    positive["label_group"] = np.where(
        positive.positive_classes.eq(1),
        "HYP_only",
        "HYP_with_other_classes",
    )

    result = positive.groupby("label_group").agg(
        ECGs=("ecg_id", "size"),
        patients=("patient_id", "nunique"),
        detected=("hyp_predicted", "sum"),
        recall=("hyp_predicted", "mean"),
        median_probability=("hyp_probability", "median"),
    )

    result.to_csv(OUTPUT / "label_complexity.csv")

    print("\n=== HYP LABEL COMPLEXITY ===")
    print(result.round(5).to_string())


def main():
    start = perf_counter()

    predictions, data = load_data()

    OUTPUT.mkdir(parents=True, exist_ok=False)

    config = {
        "prediction_file": str(PREDICTIONS / "ensemble_predictions.npz"),
        "quality_file": str(QUALITY),
        "prediction_sha256": digest(
            PREDICTIONS / "ensemble_predictions.npz"
        ),
        "quality_sha256": digest(QUALITY),
        "source_sha256": digest(__file__),
        "bootstrap_draws": N_BOOT,
        "seed": SEED,
        "threshold": 0.5,
        "validation_fold": 9,
        "classes": CLASSES,
        "metrics": METRICS,
    }

    (OUTPUT / "configuration.json").write_text(
        json.dumps(config, indent=2)
    )

    print("=== HYP RECONSTRUCTION INVESTIGATION ===")
    print(f"Eligible ECGs: {len(predictions):,}")
    print(f"Patients: {predictions.patient_id.nunique():,}")
    print(f"Positive ECGs: {predictions.hyp_actual.sum():,}")
    print(f"Aligned ECG-lead rows: {len(data):,}")
    print(f"Output: {OUTPUT}")

    print("\n=== VERIFIED CONFUSION COUNTS ===")
    print(predictions.outcome.value_counts().to_string())

    data.to_csv(
        OUTPUT / "aligned_reconstruction_quality.csv",
        index=False,
    )

    describe_outcomes(data)
    label_complexity(predictions)
    probability_associations(data)
    quality_quartiles(data)
    bootstrap_quality(data)

    elapsed = perf_counter() - start

    (OUTPUT / "DONE.txt").write_text(
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed:.2f} seconds")
    print(f"DONE | {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
