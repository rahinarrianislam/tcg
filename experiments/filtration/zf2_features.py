"""ZF2: Matched diagnostic filtration representations."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/commercial_benchmarks"))

import waveform_ablation as wa
import matched_multilabel as mm

OUT = ROOT / "results/zscore_diagnostic_v1"
OUT.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [2.0, 2.5, 3.0, 3.5, 4.0]

cohort, folds = mm.ml.load_cohort()
targets, eligible = mm.ml.load_targets(cohort, folds)

mm.verify_cohort(cohort, folds, targets, eligible)

stats = np.load(
    OUT / "development_statistics.npz"
)

variants = [("A", "none", 0, 0)]

for t in THRESHOLDS:
    variants.extend([
        (f"B_{t}", "error_standard", t, 0),
        (f"C_{t}", "error_robust", t, 0),
        (f"D_{t}", "rr_standard", t, 0),
        (f"E_{t}", "rr_robust", t, 0),
        (f"F_{t}", "parameter_standard", t, 0),
        (f"H_{t}", "multiple", t, 0),
        (f"I_{t}", "mask", t, 0),
        (f"J_{t}", "weighted", t, 0),
        (f"K_{t}", "combined", t, 0),
    ])

    for floor in [0.1, 0.25, 0.5]:
        variants.append((
            f"G_{t}_{floor}",
            "regularized",
            t,
            floor,
        ))

variants.append(("L", "converged", 0, 0))

original_variants = list(variants)

variants.extend([
    (name + "_conv", mode, t, floor)
    for name, mode, t, floor in original_variants
    if name not in {"A", "L"}
])

names = [v[0] for v in variants]

# Disk-backed matrices avoid keeping every variant in RAM.
matrices = np.lib.format.open_memmap(
    OUT / "features.npy",
    mode="w+",
    dtype=np.float64,
    shape=(len(variants), len(cohort), 191),
)

fallback = np.zeros(
    (len(variants), len(cohort)),
    dtype=np.int8,
)


retained = np.zeros(
    (len(variants), len(cohort)), dtype=np.int16
)

restored_features = np.zeros(
    (len(variants), len(cohort)), dtype=np.int16
)

original_beats = np.zeros(
    len(cohort), dtype=np.int16
)


def zscore(x, target, method, floor=0):
    center = stats[f"{target}_{method}_center"]
    scale = stats[f"{target}_{method}_scale"]

    if floor:
        scale = np.maximum(
            scale,
            floor * stats[f"{target}_standard_scale"],
        )

    return (x - center) / np.maximum(scale, 1e-10)


def curves_from_tensor(tensor):
    def wave(i, grid):
        k, m, s = (
            tensor[:, i:i+2]
            .transpose(2, 0, 1, 3)[..., None]
        )

        args = (
            k[:, 0], k[:, 1],
            m[:, 0], m[:, 1],
            s[:, 0], s[:, 1],
        )

        if i == 8:
            return wa.cdf_repol(grid, *args, 0.0)

        return wa.cdf_depol(grid, *args)

    return np.concatenate([
        wave(0, wa.P_GRID),
        -wave(2, wa.QRS_GRID)
        + wave(4, wa.QRS_GRID)
        - wave(6, wa.QRS_GRID),
        wave(8, wa.T_GRID),
    ], axis=2)


def summarize(x, weights=None):
    if weights is None:
        return np.median(x, axis=0), np.std(x, axis=0)

    weights = np.asarray(weights, dtype=float)

    assert np.isfinite(weights).all()
    assert (weights >= 0).all()
    assert weights.sum() > 0

    # Exact reduction to the ordinary aggregation control.
    if np.all(weights == weights[0]):
        return np.median(x, axis=0), np.std(x, axis=0)

    order = np.argsort(x, axis=0)
    sorted_x = np.take_along_axis(x, order, axis=0)

    w = np.broadcast_to(weights[:, None], x.shape)
    sorted_w = np.take_along_axis(w, order, axis=0)

    cumulative = np.cumsum(sorted_w, axis=0)
    half = sorted_w.sum(axis=0) * 0.5

    index = (cumulative >= half).argmax(axis=0)
    columns = np.arange(x.shape[1])

    median = sorted_x[index, columns].copy()

    # Average adjacent values at an exact half-weight boundary.
    tied = np.isclose(
        cumulative[index, columns],
        half,
        rtol=1e-12,
        atol=1e-15,
    ) & (index < len(x) - 1)

    median[tied] = 0.5 * (
        median[tied]
        + sorted_x[index[tied] + 1, columns[tied]]
    )

    mean = np.average(x, axis=0, weights=weights)

    std = np.sqrt(np.average(
        (x - mean) ** 2,
        axis=0,
        weights=weights,
    ))

    return median, std


# Verify odd and even beat counts under uniform weights.
rng = np.random.default_rng(42)

for n_test in range(1, 34):
    sample = rng.normal(size=(n_test, 31))

    expected = summarize(sample)
    actual = summarize(sample, np.ones(n_test))

    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])

print("PASS: weighted aggregation control")


print("=== ZF2 FEATURE GENERATION ===")
print("Variants:", len(variants))
print("ECGs:", len(cohort))

for i, ecg_id in enumerate(cohort.ecg_id):
    ecg_id = int(ecg_id)

    with np.load(
        ROOT / f"tcg_tensor_{ecg_id}.npz"
    ) as z:
        tensor = z["tensor"]
        baseline = z["baseline_mV"].T
        error = z["rmse_mV"].T * 1000
        converged = z["converged"].T
        qrs = z["qrs_samples"]

    n = len(qrs)
    original_beats[i] = n

    p = tensor.transpose(3, 0, 1, 2)
    p = p.reshape(n, 3, 30)

    full = np.concatenate(
        [p, baseline[..., None]],
        axis=-1,
    )

    curves = curves_from_tensor(tensor)
    curves = curves.transpose(1, 0, 2)

    # Preserve raw P parameters and sampled QRS/T.
    hybrid = np.concatenate([
        p[:, :, :6],
        curves[:, :, 6:],
        baseline[..., None],
    ], axis=-1)

    raw = wa.extract_one(ecg_id)
    rhythm = raw[-5:]

    zp = np.abs(zscore(
        full, "parameter", "standard"
    ))

    ze = zscore(error, "error", "standard")
    zer = zscore(error, "error", "robust")

    rr = np.diff(qrs) * 1000 / 360

    rr_standard = np.r_[
        0, np.abs(zscore(rr, "rr", "standard"))
    ]

    rr_robust = np.r_[
        0, np.abs(zscore(rr, "rr", "robust"))
    ]

    for j, (name, mode, t, floor) in enumerate(variants):

        keep = np.ones((n, 3), dtype=bool)
        values = hybrid
        weights = None

        if mode == "error_standard":
            keep[:] = ~(ze > t).any(axis=1)[:, None]

        elif mode == "error_robust":
            keep[:] = ~(zer > t).any(axis=1)[:, None]

        elif mode == "rr_standard":
            keep[:] = (rr_standard <= t)[:, None]

        elif mode == "rr_robust":
            keep[:] = (rr_robust <= t)[:, None]

        elif mode == "parameter_standard":
            keep[:] = ~(zp > t).any(
                axis=(1, 2)
            )[:, None]

        elif mode == "regularized":
            zr = np.abs(zscore(
                full, "parameter", "robust", floor
            ))
            keep[:] = ~(zr > t).any(
                axis=(1, 2)
            )[:, None]

        elif mode == "multiple":
            keep[:] = (
                (zp > t).sum(axis=(1, 2)) < 3
            )[:, None]

        elif mode == "mask":
            # Mask only the directly represented P
            # parameters and baseline, not CDF inputs.
            values = hybrid.copy()
            values[:, :, :6] = np.where(
                zp[:, :, :6] > t,
                np.nan,
                values[:, :, :6],
            )
            values[:, :, 30] = np.where(
                zp[:, :, 30] > t,
                np.nan,
                values[:, :, 30],
            )

        elif mode == "weighted":
            excess = np.maximum(ze - t, 0)
            weights = 1 / (1 + excess ** 2)

        elif mode == "combined":
            keep[:] = (
                (ze <= t).all(axis=1)
                & (rr_standard <= t)
            )[:, None]

        elif mode == "converged":
            keep = converged.copy()

        if name.endswith("_conv"):
            keep &= converged

        retained[j, i] = int(keep.sum())

        med = np.empty((3, 31))
        std = np.empty((3, 31))

        for lead in range(3):
            mask = keep[:, lead]

            if not mask.any():
                if name.endswith("_conv") and converged[:, lead].any():
                    mask = converged[:, lead].copy()
                else:
                    mask = np.ones(n, dtype=bool)

                fallback[j, i] += 1

            x = values[mask, lead]

            if mode == "mask":
                # Restore original feature if every
                # observation of that feature is masked.
                missing = np.isnan(x).all(axis=0)

                if missing.any():
                    restored_features[j, i] += int(missing.sum())
                    x[:, missing] = hybrid[
                        mask, lead
                    ][:, missing]

                med[lead] = np.nanmedian(x, axis=0)
                std[lead] = np.nanstd(x, axis=0)

            else:
                w = (
                    None if weights is None
                    else weights[mask, lead]
                )

                med[lead], std[lead] = summarize(x, w)

        feature = np.concatenate([
            med[:, :30].reshape(-1),
            std[:, :30].reshape(-1),
            med[:, 30],
            std[:, 30],
            rhythm,
        ])

        assert feature.shape == (191,)
        assert not np.isinf(feature).any()

        matrices[j, i] = feature

    # Verify the control against the original pipeline.
    if True:
        expected = raw.copy()
        block = expected[:180].reshape(2, 3, 30)

        block[:, :, 6:] = wa.grouped_waves(
            ecg_id
        )[:, :, 6:]

        np.testing.assert_allclose(
            matrices[0, i],
            expected,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    if (i + 1) % 1000 == 0:
        matrices.flush()
        print(f"Prepared {i+1}/{len(cohort)}", flush=True)

matrices.flush()

np.savez_compressed(
    OUT / "metadata.npz",
    variants=np.array(names),
    ecg_id=cohort.ecg_id.to_numpy(),
    patient_id=cohort.patient_id.to_numpy(),
    folds=folds,
    targets=targets,
    eligible=eligible,
    fallback=fallback,
    retained_lead_beats=retained,
    restored_features=restored_features,
    original_beats=original_beats,
)

validation = folds == 9

summary = pd.DataFrame({
    "variant": names,
    "validation_fallback_ecgs":
        (fallback[:, validation] > 0).sum(axis=1),
    "validation_fallback_leads":
        fallback[:, validation].sum(axis=1),
})

summary["validation_lead_beat_retention_pct"] = (
    100 * retained[:, validation].sum(axis=1)
    / (3 * original_beats[validation].sum())
)

summary["validation_restored_features"] = (
    restored_features[:, validation].sum(axis=1)
)

summary.to_csv(
    OUT / "fallback_summary.csv",
    index=False,
)

print("\n=== FALLBACK SUMMARY ===")
print(summary.to_string(index=False))

print("\n=== ZF2 FEATURES COMPLETE ===")
print("Matrix shape:", matrices.shape)
print("Matrix size GB:", matrices.nbytes / 1e9)
print("Original tensors unchanged.")
print("Fold 10 untouched.")
