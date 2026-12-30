"""Validate frozen diagnostic queries against conventional ECG measurements."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score

from reproducibility.provenance import run

ROOT = Path("results/u6d_measurement_validation_v1")
SOURCE = Path(
    "results/u6a_native_queries_v1/"
    "20261228_203611_561511/development_predictions.npz"
)
DATA = Path("ptbxl_plus/features")

CODES = ("1AVB", "LAO/LAE", "LVH")
MODELS = ("frozen_ssl", "parent_control", "native_query")
PROVIDERS = ("GE_12SL", "Glasgow")
FILES = {
    "GE_12SL": DATA / "12sl_features.csv",
    "Glasgow": DATA / "unig_features.csv",
    "ECGDeli": DATA / "ecgdeli_features.csv",
}

PRIMARY = (
    ("1AVB", "PR_global"),
    ("LAO/LAE", "P_duration_II"),
    ("LVH", "Sokolow_Lyon"),
)

SEED = 20261229
DRAWS = 20000
FAMILY = 30
CHUNK = 256


def correlations(z):
    """Spearman correlations with the first column, including ties."""
    ranks = rankdata(z, axis=-2)
    ranks -= ranks.mean(axis=-2, keepdims=True)

    x = ranks[..., :1]
    y = ranks[..., 1:]

    numerator = (x * y).sum(axis=-2)
    denominator = np.sqrt(
        (x * x).sum(axis=-2)
        * (y * y).sum(axis=-2)
    )

    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > 0,
    )


def verify_statistics():
    rng = np.random.default_rng(42)

    for _ in range(100):
        z = rng.integers(-5, 6, size=(40, 6)).astype(float)

        expected = np.array([
            spearmanr(z[:, 0], z[:, j]).statistic
            for j in range(1, z.shape[1])
        ])

        np.testing.assert_allclose(
            correlations(z), expected, atol=1e-12
        )

    z = rng.normal(size=(100, 6))
    z[:, 3] = z[:, 0]

    assert abs(correlations(z)[2] - 1) < 1e-12

    print("PASS | 100 tied-rank correlation checks")


def load_predictions():
    with np.load(SOURCE, allow_pickle=False) as z:
        ids = z["ecg_id"]
        patient = z["patient_id"]
        y = z["actual"].astype(bool)
        eligible = z["eligible"].astype(bool)

        np.testing.assert_array_equal(z["codes"], CODES)

        predictions = {
            name: z[name].astype(np.float64)
            for name in MODELS
        }

    assert len(ids) == 2129
    assert len(set(ids)) == len(ids)
    assert pd.notna(patient).all()
    assert y.shape == eligible.shape == (2129, 3)

    np.testing.assert_array_equal(
        (y & eligible).sum(axis=0),
        [80, 43, 213],
    )

    for model, p in predictions.items():
        assert p.shape == y.shape
        assert np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()

    expected = {
        "frozen_ssl": (
            [0.855850, 0.785190, 0.941383],
            [0.176864, 0.065402, 0.750276],
        ),
        "parent_control": (
            [0.863696, 0.776283, 0.936242],
            [0.207553, 0.064116, 0.751599],
        ),
        "native_query": (
            [0.950018, 0.821189, 0.953228],
            [0.484333, 0.121285, 0.759583],
        ),
    }

    for model, p in predictions.items():
        auc, ap = [], []

        for j in range(3):
            m = eligible[:, j]

            auc.append(
                roc_auc_score(y[m, j], p[m, j])
            )

            ap.append(
                average_precision_score(y[m, j], p[m, j])
            )

        np.testing.assert_allclose(
            auc, expected[model][0],
            atol=2e-6, rtol=0,
        )
        np.testing.assert_allclose(
            ap, expected[model][1],
            atol=2e-6, rtol=0,
        )

    print("PASS | All original U6-A diagnostic rankings reproduced")

    return ids, patient, y, eligible, predictions


def load_table(provider, ids, columns):
    df = pd.read_csv(
        FILES[provider],
        usecols=["ecg_id"] + list(columns),
    ).set_index("ecg_id")

    assert df.index.is_unique
    assert set(ids).issubset(df.index)

    df = df.loc[ids].apply(
        pd.to_numeric, errors="coerce"
    )

    return df.replace([np.inf, -np.inf], np.nan)


def positive_duration(frame, column):
    x = frame[column].to_numpy(dtype=float)
    return np.where(x > 0, x, np.nan)


def voltage_index(frame, r_columns, s_column):
    r = frame[list(r_columns)].to_numpy(dtype=float)
    s = frame[s_column].to_numpy(dtype=float)

    valid = (
        np.isfinite(r).all(axis=1)
        & np.isfinite(s)
        & (r >= 0).all(axis=1)
        & (s <= 0)
    )

    value = np.max(r, axis=1) - s

    return np.where(valid, value, np.nan)


def measurements(ids):
    data = {}

    for provider in PROVIDERS:
        columns = [
            "PR_Int_Global",
            "P_DurFull_II",
            "P_DurFull_V1",
            "P_Area_II",
            "R_Amp_V5",
            "R_Amp_V6",
            "S_Amp_V1",
            "R_Amp_aVL",
            "S_Amp_V3",
        ]

        v1_area = (
            "P_AreaFull_V1"
            if provider == "GE_12SL"
            else "P_Area_V1"
        )

        columns.append(v1_area)
        df = load_table(provider, ids, columns)

        data[provider] = {
            "PR_global": positive_duration(
                df, "PR_Int_Global"
            ),
            "P_duration_II": positive_duration(
                df, "P_DurFull_II"
            ),
            "P_duration_V1": positive_duration(
                df, "P_DurFull_V1"
            ),
            "P_area_II": df.P_Area_II.to_numpy(),
            "P_area_V1_provider_specific": (
                df[v1_area].to_numpy()
            ),
            "Sokolow_Lyon": voltage_index(
                df,
                ["R_Amp_V5", "R_Amp_V6"],
                "S_Amp_V1",
            ),
            "Cornell": voltage_index(
                df, ["R_Amp_aVL"], "S_Amp_V3"
            ),
        }

    df = load_table(
        "ECGDeli", ids,
        [
            "PQ_Int_II",
            "P_DurFull_II",
            "R_Amp_V5",
        ],
    )

    data["ECGDeli"] = {
        "PQ_II": positive_duration(df, "PQ_Int_II"),
        "P_duration_II": positive_duration(
            df, "P_DurFull_II"
        ),
        "R_V5_signed": df.R_Amp_V5.to_numpy(),
    }

    return data


def patient_matrix(patient, mask, measurement, p, target):
    others = [j for j in range(3) if j != target]

    arrays = [
        measurement,
        p["frozen_ssl"][:, target],
        p["parent_control"][:, target],
        p["native_query"][:, target],
        p["native_query"][:, others[0]],
        p["native_query"][:, others[1]],
    ]

    z = np.column_stack(arrays)

    mask = mask & np.isfinite(z).all(axis=1)

    frame = pd.DataFrame(z[mask])
    frame["patient"] = patient[mask]

    grouped = frame.groupby("patient").median()

    return grouped.to_numpy(), int(mask.sum())


def contrast_values(r):
    native = r[..., 2]

    return np.stack([
        native,
        native - r[..., 0],
        native - r[..., 1],
        native - r[..., 3],
        native - r[..., 4],
    ], axis=-1)


def bootstrap(z, rng):
    n = len(z)
    draws = []

    for start in range(0, DRAWS, CHUNK):
        count = min(CHUNK, DRAWS - start)

        sampled = rng.integers(
            0, n, size=(count, n)
        )

        draws.append(
            contrast_values(correlations(z[sampled]))
        )

    draws = np.concatenate(draws)
    complete = np.isfinite(draws).all(axis=1)
    draws = draws[complete]

    assert len(draws) >= int(DRAWS * 0.99)

    alpha = 0.05 / FAMILY

    intervals = np.quantile(
        draws, [alpha / 2, 1 - alpha / 2],
        axis=0,
    )

    return intervals, len(draws)


def evaluate(out):
    verify_statistics()

    ids, patient, y, eligible, p = load_predictions()
    data = measurements(ids)

    rng = np.random.default_rng(SEED)

    coverage, descriptive, primary, agreement = [], [], [], []

    print("\n=== U6-D | MEASUREMENT AVAILABILITY ===")

    for provider, items in data.items():
        for name, x in items.items():
            valid = np.isfinite(x)

            coverage.append({
                "provider": provider,
                "measurement": name,
                "available": int(valid.sum()),
                "missing": int((~valid).sum()),
                "median": np.median(x[valid]),
            })

    coverage = pd.DataFrame(coverage)
    print(coverage.round(5).to_string(index=False))

    # Compare common measurement definitions before association analysis.
    for code, endpoint in PRIMARY:
        left = data["GE_12SL"][endpoint]
        right = data["Glasgow"][endpoint]

        mask = (
            eligible[:, CODES.index(code)]
            & np.isfinite(left)
            & np.isfinite(right)
        )

        pairs = pd.DataFrame({
            "patient": patient[mask],
            "ge": left[mask],
            "glasgow": right[mask],
        }).groupby("patient").median()

        agreement.append({
            "diagnosis": code,
            "measurement": endpoint,
            "patients": len(pairs),
            "spearman": spearmanr(
                pairs["ge"], pairs["glasgow"]
            ).statistic,
            "median_difference": np.median(
                pairs["ge"] - pairs["glasgow"]
            ),
            "median_absolute_difference": np.median(
                np.abs(pairs["ge"] - pairs["glasgow"])
            ),
        })

    secondary = {
        "GE_12SL": (
            ("LVH", "Cornell"),
            ("LAO/LAE", "P_duration_V1"),
            ("LAO/LAE", "P_area_II"),
            ("LAO/LAE", "P_area_V1_provider_specific"),
        ),
        "Glasgow": (
            ("LVH", "Cornell"),
            ("LAO/LAE", "P_duration_V1"),
            ("LAO/LAE", "P_area_II"),
            ("LAO/LAE", "P_area_V1_provider_specific"),
        ),
        "ECGDeli": (
            ("1AVB", "PQ_II"),
            ("LAO/LAE", "P_duration_II"),
            ("LVH", "R_V5_signed"),
        ),
    }

    for provider in data:
        endpoints = (
            list(PRIMARY) + list(secondary[provider])
            if provider in PROVIDERS
            else list(secondary[provider])
        )

        for code, endpoint in endpoints:
            j = CODES.index(code)
            other = [CODES[k] for k in range(3) if k != j]

            x = data[provider][endpoint]

            is_primary = (
                provider in PROVIDERS
                and (code, endpoint) in PRIMARY
            )

            common = np.isfinite(x)

            if is_primary:
                common &= np.isfinite(
                    data["GE_12SL"][endpoint]
                )
                common &= np.isfinite(
                    data["Glasgow"][endpoint]
                )

            strata = {
                "all": eligible[:, j],
                "positive": eligible[:, j] & y[:, j],
                "negative": eligible[:, j] & ~y[:, j],
            }

            for stratum, mask in strata.items():
                z, records = patient_matrix(
                    patient,
                    mask & common,
                    x,
                    p,
                    j,
                )

                assert len(z) >= 10

                r = correlations(z)

                descriptive.append({
                    "provider": provider,
                    "diagnosis": code,
                    "measurement": endpoint,
                    "primary_measurement": is_primary,
                    "stratum": stratum,
                    "recordings": records,
                    "patients": len(z),
                    "frozen_rho": r[0],
                    "parent_rho": r[1],
                    "native_rho": r[2],
                    "other_1": other[0],
                    "other_1_rho": r[3],
                    "other_2": other[1],
                    "other_2_rho": r[4],
                })

                if is_primary and stratum == "positive":
                    assert np.isfinite(r).all()

                    intervals, valid_draws = bootstrap(z, rng)

                    names = [
                        "native_rho",
                        "native_minus_frozen",
                        "native_minus_parent",
                        f"native_minus_{other[0]}",
                        f"native_minus_{other[1]}",
                    ]

                    effects = contrast_values(r)

                    for k, name in enumerate(names):
                        primary.append({
                            "provider": provider,
                            "diagnosis": code,
                            "measurement": endpoint,
                            "patients": len(z),
                            "contrast": name,
                            "difference": effects[k],
                            "adjusted_lower": intervals[0, k],
                            "adjusted_upper": intervals[1, k],
                            "valid_draws": valid_draws,
                        })

                    print(
                        f"BOOTSTRAP | {provider} | "
                        f"{code} | {endpoint}"
                    )

    results = pd.DataFrame(descriptive)
    primary = pd.DataFrame(primary)
    agreement = pd.DataFrame(agreement)

    assert len(primary) == FAMILY

    out.mkdir(parents=True, exist_ok=False)

    coverage.to_csv(out / "coverage.csv", index=False)
    results.to_csv(out / "associations.csv", index=False)
    primary.to_csv(out / "primary_contrasts.csv", index=False)
    agreement.to_csv(out / "provider_agreement.csv", index=False)

    columns = [
        "provider", "diagnosis", "measurement",
        "stratum", "patients",
        "frozen_rho", "parent_rho", "native_rho",
    ]

    print("\n=== U6-D | CROSS-PROVIDER AGREEMENT ===")
    print(agreement.round(5).to_string(index=False))

    print("\n=== PRIMARY MEASUREMENT ASSOCIATIONS ===")
    print(
        results.loc[
            results.primary_measurement, columns
        ].round(5).to_string(index=False)
    )

    print("\n=== WITHIN-POSITIVE PRIMARY CONTRASTS ===")
    print(primary.round(5).to_string(index=False))

    print("\n=== SECONDARY POSITIVE ASSOCIATIONS ===")
    print(
        results.loc[
            ~results.primary_measurement
            & results.stratum.eq("positive"),
            columns,
        ].round(5).to_string(index=False)
    )

    print("PASS | 30 adjusted primary contrasts")
    print("PASS | No model fitting or prediction modifications")
    print("PASS | Fold 8 only")
    print("DONE |", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out:
        evaluate(args.out)
        return

    output = ROOT / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    inputs = [
        SOURCE,
        *FILES.values(),
        DATA / "feature_description.csv",
        Path("experiments/explainability/protocols/U6D.md"),
    ]

    record = run(
        Path.cwd(),
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.explainability.u6d_measurement_validation",
            "--out", str(output),
        ],
        inputs=inputs,
        outputs=[output],
        manifest_dir=Path("results/_provenance/u6d"),
        seeds=[SEED],
    )

    assert record["status"] == "completed", record["status"]


if __name__ == "__main__":
    main()
