"""H5-B/C: matched lead coverage and representation validation."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import wfdb

from scipy.signal import resample_poly, iirnotch, butter, filtfilt

from experiments.commercial_benchmarks import matched_multilabel as m
from experiments.decoder_geometry.geometry import decode, T
from preprocessing.tcg_tensor import model

SOURCE = Path("results/hyp_twelve_lead_v1/tensors")
OUT = Path("results/hyp_lead_comparison_v1")

LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
)

THREE = np.array([LEADS.index(x) for x in ("II", "V1", "V5")])
TWELVE = np.arange(12)

CLASSES = m.CLASSES
SEEDS = m.SEEDS

MODELS = (
    "A_measured_3",
    "B_reconstructed_3",
    "C_parameters_3",
    "D_invariant_3",
    "E_measured_12",
    "F_reconstructed_12",
    "G_parameters_12",
    "H_invariant_12",
)

QUALITY = (
    "median_rmse_uV",
    "p95_rmse_uV",
    "median_PRD_pct",
    "median_PRDN_pct",
    "median_SNR_dB",
    "median_max_error_uV",
)

N_BOOT = 10000
BATCH = 32
CHUNK = 128

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def read_signal(filename):
    # Reproduce the original TCG preprocessing.
    x, header = wfdb.rdsamp(str(model.DATA / filename))

    require(int(header["fs"]) == 500, "Unexpected sampling rate")

    names = [v.upper() for v in header["sig_name"]]
    cols = [names.index(v.upper()) for v in LEADS]

    x = resample_poly(x[:, cols], 18, 25, axis=0)

    b, a = iirnotch(50.0, 30.0, 360)
    x = filtfilt(b, a, x, axis=0)

    b, a = butter(
        1, [0.5 / 180, 45 / 180], btype="bandpass"
    )
    return filtfilt(b, a, x, axis=0)

def load_record(ecg_id, filename):
    path = SOURCE / f"tcg12_{ecg_id}.npz"

    with np.load(path, allow_pickle=False) as z:
        require(int(z["ecg_id"]) == ecg_id, "ECG ID mismatch")
        require(int(z["sampling_hz"]) == 360, "Sampling mismatch")

        np.testing.assert_array_equal(
            np.char.upper(z["leads"].astype(str)),
            np.char.upper(np.asarray(LEADS)),
        )

        np.testing.assert_array_equal(
            z["components"],
            [a+b for a in "PQRST" for b in "+-"],
        )

        np.testing.assert_array_equal(
            z["fields"],
            ["weight_mV", "midpoint_ms", "spread_ms"],
        )

        p = z["tensor"]
        base = z["baseline_mV"]
        qrs = z["qrs_samples"]
        archived = z["rmse_mV"]
        converged = z["converged"]

    B = len(qrs)

    require(B > 0, f"No beats: {ecg_id}")
    require(np.all(np.diff(qrs) > 0), "Invalid QRS order")
    require(p.shape == (12, 10, 3, B), "Invalid tensor shape")
    require(base.shape == (12, B), "Invalid baseline shape")
    require(archived.shape == (12, B), "Invalid RMSE shape")
    require(converged.shape == (12, B), "Invalid convergence shape")
    require(converged.all(), f"Nonconverged archive: {ecg_id}")
    require(np.isfinite(p).all(), "Nonfinite tensor")
    require(np.isfinite(base).all(), "Nonfinite baseline")
    require(np.isfinite(archived).all(), "Nonfinite RMSE")
    require((p[:, :, 2, :] > 0).all(), "Invalid CDF spread")

    # Verify that H5-A preserved the original three-lead tensors.
    with np.load(f"tcg_tensor_{ecg_id}.npz", allow_pickle=False) as old:
        np.testing.assert_array_equal(qrs, old["qrs_samples"])
        np.testing.assert_array_equal(p[THREE], old["tensor"])
        np.testing.assert_array_equal(base[THREE], old["baseline_mV"])

    x = read_signal(filename)

    require(
        ((qrs >= 90) & (qrs + 198 <= len(x))).all(),
        "Incomplete waveform window",
    )

    measured = np.stack(
        [x[int(q)-90:int(q)+198].T for q in qrs],
        axis=1,
    )

    theta = np.concatenate(
        [
            p.transpose(0, 3, 1, 2).reshape(12, B, 30),
            base[..., None],
        ],
        axis=-1,
    )

    reconstructed = decode(theta)

    require(np.isfinite(measured).all(), "Invalid measured waveform")
    require(np.isfinite(reconstructed).all(), "Invalid reconstruction")

    # Verify reconstructed waveforms against archived fit errors.
    current_rmse = np.sqrt(
        np.mean((measured - reconstructed)**2, axis=-1)
    )

    np.testing.assert_allclose(
        current_rmse,
        archived,
        atol=1e-5,
        rtol=1e-5,
        err_msg=f"Archive alignment failure: {ecg_id}",
    )

    discrepancy = float(
        np.max(np.abs(current_rmse - archived)) * 1000
    )

    return p, base, qrs, measured, reconstructed, discrepancy

def ratio(numerator, denominator):
    out = np.full_like(numerator, np.nan, dtype=float)
    return np.divide(
        numerator, denominator,
        out=out, where=denominator > 0
    )

def quality(measured, reconstructed):
    error = measured - reconstructed

    energy = np.sum(error**2, axis=-1)
    raw = np.sum(measured**2, axis=-1)

    centered = measured - measured.mean(axis=-1, keepdims=True)
    centered_energy = np.sum(centered**2, axis=-1)

    rmse = np.sqrt(np.mean(error**2, axis=-1)) * 1000

    prd = 100 * np.sqrt(ratio(energy, raw))
    prdn = 100 * np.sqrt(ratio(energy, centered_energy))

    snr_ratio = ratio(centered_energy, energy)
    snr = np.full_like(snr_ratio, np.nan)
    valid = snr_ratio > 0
    snr[valid] = 10 * np.log10(snr_ratio[valid])

    max_error = np.max(np.abs(error), axis=-1) * 1000

    return np.column_stack([
        np.median(rmse, axis=1),
        np.quantile(rmse, .95, axis=1),
        np.nanmedian(prd, axis=1),
        np.nanmedian(prdn, axis=1),
        np.nanmedian(snr, axis=1),
        np.median(max_error, axis=1),
    ])

def rr_features(qrs):
    rr = np.diff(qrs) * 1000 / 360

    if len(rr) == 0:
        return np.array([len(qrs), np.nan, np.nan, np.nan, np.nan])

    return np.array([
        len(qrs), rr.mean(), rr.std(), rr.min(), rr.max()
    ])

def parameter_features(p, base, qrs):
    # Same aggregation and ordering as the existing TCG baseline.
    return np.concatenate([
        np.median(p, axis=3).ravel(),
        np.std(p, axis=3).ravel(),
        np.median(base, axis=1),
        np.std(base, axis=1),
        rr_features(qrs),
    ])

def waveform_features(x, qrs):
    # Identical 72-bin waveform encoding for measured and reconstructed signals.
    L, B, _ = x.shape
    grid = x.reshape(L, B, 72, 4).mean(axis=-1)

    return np.concatenate([
        np.median(grid, axis=1).ravel(),
        np.std(grid, axis=1).ravel(),
        rr_features(qrs),
    ])

def morphology_features(x, leads):
    # These are fixed-window morphology proxies, not clinical delineations.
    reference = np.median(
        x[..., (T >= -75) & (T <= -55)],
        axis=-1,
        keepdims=True,
    )
    x = x - reference

    regions = (
        (-220, -70),
        (-80, 80),
        (80, 120),
        (100, 350),
    )

    blocks = []

    for lo, hi in regions:
        v = x[..., (T >= lo) & (T <= hi)]

        blocks.extend([
            v.min(axis=-1),
            v.max(axis=-1),
            np.ptp(v, axis=-1),
            v.mean(axis=-1),
            np.sqrt(np.mean(v**2, axis=-1)),
            np.mean(np.abs(v), axis=-1),
        ])

    q = x[..., (T >= -80) & (T <= 80)]
    r = np.maximum(q.max(axis=-1), 0)
    s = np.maximum(-q.min(axis=-1), 0)

    blocks.append(r)
    blocks.append(s)
    blocks.append(r - s)

    values = np.stack(blocks, axis=-1)

    output = [
        np.median(values, axis=1).ravel(),
        (
            np.quantile(values, .75, axis=1)
            - np.quantile(values, .25, axis=1)
        ).ravel(),
    ]

    idx = {lead: i for i, lead in enumerate(leads)}

    # Cross-lead voltage proxies relevant to ventricular morphology.
    cross = [s[idx["V1"]] + r[idx["V5"]]]

    if "V6" in idx:
        cross.extend([
            s[idx["V1"]] + np.maximum(
                r[idx["V5"]], r[idx["V6"]]
            ),
            r[idx["aVL"]] + s[idx["V3"]],
            q[idx["I"]].mean(axis=-1),
            q[idx["aVF"]].mean(axis=-1),
            r[idx["V6"]] - r[idx["V1"]],
        ])

        # Precordial R-wave progression.
        for a, b in zip(
            ("V1", "V2", "V3", "V4", "V5"),
            ("V2", "V3", "V4", "V5", "V6"),
        ):
            cross.append(r[idx[b]] - r[idx[a]])

    cross = np.stack(cross)

    output.extend([
        np.median(cross, axis=1),
        np.quantile(cross, .75, axis=1)
        - np.quantile(cross, .25, axis=1),
    ])

    return np.concatenate(output)

def record_features(ecg_id, filename):
    p, base, qrs, a, b, discrepancy = load_record(
        ecg_id, filename
    )

    features = {}

    for offset, indices in ((0, THREE), (4, TWELVE)):
        leads = tuple(LEADS[i] for i in indices)

        measured = waveform_features(a[indices], qrs)
        reconstructed = waveform_features(b[indices], qrs)

        parameters = parameter_features(
            p[indices], base[indices], qrs
        )

        invariant = np.concatenate([
            reconstructed,
            morphology_features(b[indices], leads),
        ])

        for j, vector in enumerate(
            (measured, reconstructed, parameters, invariant)
        ):
            require(not np.isinf(vector).any(), "Infinite feature")
            features[MODELS[offset+j]] = vector

    return features, quality(a, b), len(qrs), discrepancy

def configuration(cohort, folds, targets, eligible, metadata):
    # Fingerprint input files and source to prevent stale cache reuse.
    h = hashlib.sha256()

    for ecg_id in cohort.ecg_id:
        i = int(ecg_id)
        raw = model.DATA / metadata.loc[i, "filename_hr"]

        paths = (
            SOURCE / f"tcg12_{i}.npz",
            Path(f"tcg_tensor_{i}.npz"),
            Path(str(raw) + ".hea"),
            Path(str(raw) + ".dat"),
        )

        for path in paths:
            stat = path.stat()
            h.update(
                f"{path}|{stat.st_size}|{stat.st_mtime_ns}\n".encode()
            )

    return {
        "models": list(MODELS),
        "classes": list(CLASSES),
        "seeds": list(SEEDS),
        "bootstrap": N_BOOT,
        "training_parameters": m.PARAMETERS,
        "cohort": m.digest_array(
            cohort[["ecg_id", "patient_id"]].to_numpy()
        ),
        "folds": m.digest_array(folds),
        "targets": m.digest_array(targets),
        "eligibility": m.digest_array(eligible),
        "input_manifest": h.hexdigest(),
        "source_hashes": {
            str(path): m.digest_file(path)
            for path in (
                Path(__file__),
                Path(m.__file__),
                Path(m.ml.__file__),
                Path("experiments/decoder_geometry/geometry.py"),
                Path("preprocessing/fit.py"),
            )
        },
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "wfdb": wfdb.__version__,
            "lightgbm": m.lgb.__version__,
        },
    }

def build_features(cohort, metadata):
    cache = OUT / "feature_chunks"
    cache.mkdir(exist_ok=True)

    matrices = {name: [] for name in MODELS}
    qualities = []
    beat_counts = []
    differences = []

    ids = cohort.ecg_id.to_numpy()

    for start in range(0, len(ids), CHUNK):
        end = min(start + CHUNK, len(ids))
        batch_ids = ids[start:end]

        path = cache / f"chunk_{start:05d}.npz"

        if not path.exists():
            rows = {name: [] for name in MODELS}
            qrows, brows, drows = [], [], []

            for i in batch_ids:
                i = int(i)

                features, q, B, d = record_features(
                    i, metadata.loc[i, "filename_hr"]
                )

                for name in MODELS:
                    rows[name].append(features[name])

                qrows.append(q)
                brows.append(B)
                drows.append(d)

            m.atomic_npz(
                path,
                ecg_id=batch_ids,
                quality=np.stack(qrows),
                beats=np.asarray(brows),
                discrepancies=np.asarray(drows),
                **{
                    name: np.stack(rows[name])
                    for name in MODELS
                },
            )

            status = "SAVED"
        else:
            status = "REUSED"

        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ecg_id"], batch_ids)

            for name in MODELS:
                matrices[name].append(z[name])

            qualities.append(z["quality"])
            beat_counts.append(z["beats"])
            differences.append(z["discrepancies"])

        if end % 1024 == 0 or end == len(ids):
            print(
                f"{status} | prepared {end}/{len(ids)}",
                flush=True
            )

    matrices = {
        name: np.concatenate(rows, axis=0)
        for name, rows in matrices.items()
    }

    q = np.concatenate(qualities, axis=0)
    beats = np.concatenate(beat_counts)
    differences = np.concatenate(differences)

    require(beats.sum() == 217001, "H5-A beat count mismatch")
    require(12 * beats.sum() == 2604012, "H5-A fit count mismatch")

    require(matrices[MODELS[2]].shape[1] == 191, "3-lead schema")
    require(matrices[MODELS[6]].shape[1] == 749, "12-lead schema")

    for name, x in matrices.items():
        require(x.shape[0] == len(ids), "Feature count mismatch")
        require(not np.isinf(x).any(), "Infinite feature matrix")

    print("\n=== FEATURE DIMENSIONS ===")

    details = []

    for name, x in matrices.items():
        details.append({
            "model": name,
            "recordings": len(x),
            "features": x.shape[1],
            "missing_pct": 100 * np.isnan(x).mean(),
            "matrix_hash": m.digest_array(x),
        })

    details = pd.DataFrame(details)
    details.to_csv(OUT / "feature_details.csv", index=False)

    print(
        details.drop(columns="matrix_hash")
        .round(5).to_string(index=False)
    )

    print(f"\nVerified recordings: {len(ids)}")
    print(f"Verified beats: {beats.sum()}")
    print(f"Verified lead-beat fits: {12 * beats.sum()}")
    print(f"Maximum RMSE disagreement (uV): {differences.max():.9f}")

    m.atomic_npz(
        OUT / "features.npz",
        ecg_id=ids,
        patient_id=cohort.patient_id.to_numpy(),
        **matrices,
    )

    return matrices, q, beats

def audit_quality(cohort, folds, targets, eligible, q, beats):
    require(q.shape == (len(cohort), 12, len(QUALITY)), "Audit schema")

    frame = pd.DataFrame(
        q.reshape(-1, len(QUALITY)),
        columns=QUALITY,
    )

    frame.insert(0, "lead", np.tile(LEADS, len(cohort)))
    frame.insert(0, "ecg_id", np.repeat(cohort.ecg_id.to_numpy(), 12))
    frame.insert(1, "patient_id", np.repeat(cohort.patient_id.to_numpy(), 12))
    frame["fold"] = np.repeat(folds, 12)
    frame["beats"] = np.repeat(beats, 12)

    frame.to_csv(OUT / "reconstruction_quality.csv", index=False)

    rows = []

    groups = [
        ("all", np.ones(len(cohort), dtype=bool))
    ]

    groups += [
        (label, (targets[:, c] == 1) & eligible[:, c])
        for c, label in enumerate(CLASSES)
    ]

    for split, splitmask in (
        ("development", folds <= 7),
        ("stopping", folds == 8),
        ("validation", folds == 9),
    ):
        for label, classmask in groups:
            mask = splitmask & classmask

            for j, lead in enumerate(LEADS):
                values = q[mask, j]

                row = {
                    "split": split,
                    "class": label,
                    "lead": lead,
                    "recordings": int(mask.sum()),
                    "patients": cohort.loc[mask, "patient_id"].nunique(),
                    "lead_beats": int(beats[mask].sum()),
                }

                for k, metric in enumerate(QUALITY):
                    v = values[:, k]
                    good = np.isfinite(v)

                    row[metric] = (
                        np.median(v[good]) if good.any() else np.nan
                    )
                    row[f"{metric}_valid"] = int(good.sum())

                rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "quality_summary.csv", index=False)

    print("\n=== H5-B: VALIDATION RECONSTRUCTION QUALITY ===")

    print(
        summary.loc[
            (summary.split == "validation") &
            (summary["class"] == "all"),
            [
                "lead", "recordings", "median_rmse_uV",
                "median_PRD_pct", "median_PRDN_pct",
                "median_SNR_dB",
            ],
        ].round(5).to_string(index=False)
    )

    print("\n=== H5-B: HYP RECONSTRUCTION QUALITY ===")

    print(
        summary.loc[
            (summary.split == "validation") &
            (summary["class"] == "HYP"),
            [
                "lead", "recordings", "median_rmse_uV",
                "median_PRDN_pct", "median_SNR_dB",
            ],
        ].round(5).to_string(index=False)
    )

    (OUT / "H5B_DONE.txt").write_text(
        "All archived fits verified; no CDF refitting performed.\n"
    )

def load_features(cohort):
    require((OUT / "H5B_DONE.txt").exists(), "Complete H5-B first")

    with np.load(OUT / "features.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ecg_id"], cohort.ecg_id)
        np.testing.assert_array_equal(z["patient_id"], cohort.patient_id)

        matrices = {name: z[name] for name in MODELS}

    details = pd.read_csv(
        OUT / "feature_details.csv"
    ).set_index("model")

    for name, x in matrices.items():
        require(
            m.digest_array(x) == details.loc[name, "matrix_hash"],
            f"Feature cache mismatch: {name}",
        )

    return matrices


def train_models(matrices, cohort, folds, targets, eligible):
    validation = folds == 9
    y = targets[validation]
    e = eligible[validation]

    predictions = {}
    overall, per_class, individual, fit_details = [], [], [], []
    completed = 0

    total = len(MODELS) * len(CLASSES) * len(SEEDS)

    for name in MODELS:
        x = matrices[name]
        digest = m.digest_array(x)

        folder = OUT / "checkpoints" / name
        folder.mkdir(parents=True, exist_ok=True)

        seed_predictions = []

        print(f"\n=== {name}: {x.shape} ===")

        for seed in SEEDS:
            p = np.empty((validation.sum(), len(CLASSES)))

            for c, label in enumerate(CLASSES):
                scores, best, count, reused = m.checkpoint(
                    folder, name, x, digest, cohort, folds,
                    targets, eligible, c, seed,
                )

                p[:, c] = scores
                completed += 1

                fit_details.append({
                    "model": name,
                    "class": label,
                    "seed": seed,
                    "best_iteration": best,
                    "features": count,
                    "reused": reused,
                })

                mask = e[:, c]

                individual.append({
                    "model": name,
                    "seed": seed,
                    "class": label,
                    **m.ml.binary_metrics(y[mask, c], scores[mask]),
                })

                status = "REUSED" if reused else "SAVED"

                print(
                    f"{status} {completed}/{total} | "
                    f"{name} | {label} | seed {seed} | iteration {best}",
                    flush=True,
                )

            seed_predictions.append(p)

        ensemble = np.mean(seed_predictions, axis=0)
        predictions[name] = ensemble

        m.atomic_npz(
            OUT / f"{name}_ensemble.npz",
            ecg_id=cohort.ecg_id.to_numpy()[validation],
            patient_id=cohort.patient_id.to_numpy()[validation],
            actual=y,
            eligible=e,
            probabilities=ensemble,
            seed_probabilities=np.stack(seed_predictions),
            seeds=np.asarray(SEEDS),
            classes=np.asarray(CLASSES),
        )

        pc, summary = m.ml.evaluate(name, y, e, ensemble, OUT)

        per_class.append(pc)
        overall.append(summary)

        pd.DataFrame(overall).to_csv(
            OUT / "ensemble_results.csv", index=False
        )

        pd.concat(per_class).to_csv(
            OUT / "per_class_results.csv", index=False
        )

        pd.DataFrame(fit_details).to_csv(
            OUT / "fit_details.csv", index=False
        )

        print(
            f"{name} | macro-AUROC={summary['macro_AUROC']:.6f} | "
            f"macro-AP={summary['macro_AP']:.6f} | "
            f"HYP-AP={pc.loc[pc['class']=='HYP', 'AP'].iloc[0]:.6f}",
            flush=True,
        )

    require(completed == 200, "Incomplete training")

    seed_frame = pd.DataFrame(individual)

    seed_frame.to_csv(
        OUT / "individual_seed_results.csv", index=False
    )

    stability = seed_frame.groupby(["model", "class"])[
        ["AUROC", "AP", "F1", "recall"]
    ].agg(["mean", "std"])

    stability.to_csv(OUT / "seed_stability.csv")

    return predictions

PAIRS = (
    # Effect of adding nine leads.
    (4, 0, "lead_coverage"),
    (5, 1, "lead_coverage"),
    (6, 2, "lead_coverage"),
    (7, 3, "lead_coverage"),

    # Effect of analytical reconstruction.
    (1, 0, "reconstruction"),
    (5, 4, "reconstruction"),

    # Raw parameters versus reconstructed waveform.
    (2, 1, "parameter_representation"),
    (6, 5, "parameter_representation"),

    # Invariant representation versus raw parameters.
    (3, 2, "invariant_vs_parameter"),
    (7, 6, "invariant_vs_parameter"),

    # Added morphology features versus waveform samples alone.
    (3, 1, "added_morphology"),
    (7, 5, "added_morphology"),
)

def paired_bootstrap(cohort, folds, targets, eligible, predictions):
    validation = folds == 9

    patients = cohort.patient_id.to_numpy()[validation]
    y = targets[validation]
    e = eligible[validation]

    groups, unique = pd.factorize(patients)
    n = len(unique)

    require(n == 1917, "Unexpected validation patient count")

    plans = {
        name: [
            m.ranking_plan(
                y[:, c], predictions[name][:, c], e[:, c]
            )
            for c in range(len(CLASSES))
        ]
        for name in MODELS
    }

    metrics = ("AUROC", "AP", "F1")
    endpoints = (*CLASSES, "MACRO")

    def calculate(weights):
        all_models = []

        for name in MODELS:
            each = np.stack([
                m.weighted_scores(weights, plan)
                for plan in plans[name]
            ], axis=1)

            macro = each.mean(axis=1, keepdims=True)

            all_models.append(
                np.concatenate([each, macro], axis=1)
            )

        return np.stack(all_models, axis=1)

    base = calculate(np.ones((1, len(patients))))[0]

    # Verify all weighted metric implementations against sklearn.
    for j, name in enumerate(MODELS):
        for c in range(len(CLASSES)):
            mask = e[:, c]

            reference = m.ml.binary_metrics(
                y[mask, c], predictions[name][mask, c]
            )

            np.testing.assert_allclose(
                base[j, c],
                [reference[k] for k in metrics],
                atol=1e-10,
                rtol=1e-10,
            )

    print("\nPASS | Bootstrap scores verified against sklearn")
    print("=== PATIENT-CLUSTERED PAIRED BOOTSTRAP ===")

    draws = np.empty((
        N_BOOT, len(MODELS), len(endpoints), len(metrics)
    ))

    rng = np.random.default_rng(42)

    for start in range(0, N_BOOT, BATCH):
        end = min(start + BATCH, N_BOOT)

        counts = np.stack([
            np.bincount(
                rng.integers(n, size=n), minlength=n
            )
            for _ in range(end-start)
        ]).astype(float)

        # Every model receives exactly the same patient resample.
        draws[start:end] = calculate(counts[:, groups])

        if start // 500 != end // 500 or end == N_BOOT:
            print(f"Bootstrap {end}/{N_BOOT}", flush=True)

    m.atomic_npz(
        OUT / "bootstrap_draws.npz",
        draws=draws,
        base=base,
        models=np.asarray(MODELS),
        endpoints=np.asarray(endpoints),
        metrics=np.asarray(metrics),
    )

    point = np.stack([
        base[a] - base[b] for a, b, _ in PAIRS
    ])

    paired = np.stack([
        draws[:, a] - draws[:, b] for a, b, _ in PAIRS
    ], axis=1)

    # Joint max-standardized bootstrap confidence intervals.
    # Correction covers all 216 predeclared pair/endpoint/metric tests.
    se = paired.std(axis=0, ddof=1)

    centered = paired - point[None, ...]

    require(
        np.all(np.abs(centered[:, se == 0]) < 1e-12),
        "Unexpected degenerate bootstrap",
    )

    standardized = np.divide(
        centered,
        se[None, ...],
        out=np.zeros_like(centered),
        where=se[None, ...] > 0,
    )

    max_statistics = np.max(
        np.abs(standardized).reshape(N_BOOT, -1),
        axis=1,
    )

    critical = np.quantile(max_statistics, .95)

    lo, hi = np.quantile(paired, [.025, .975], axis=0)

    adj_lo = np.maximum(-1, point - critical * se)
    adj_hi = np.minimum(1, point + critical * se)

    rows = []

    for j, (a, b, question) in enumerate(PAIRS):
        for c, endpoint in enumerate(endpoints):
            for k, metric in enumerate(metrics):
                l = adj_lo[j, c, k]
                u = adj_hi[j, c, k]

                rows.append({
                    "candidate": MODELS[a],
                    "reference": MODELS[b],
                    "question": question,
                    "endpoint": endpoint,
                    "metric": metric,
                    "difference": point[j, c, k],
                    "lower_95": lo[j, c, k],
                    "upper_95": hi[j, c, k],
                    "adjusted_lower": l,
                    "adjusted_upper": u,
                    "adjusted_excludes_zero": bool(l > 0 or u < 0),
                    "hyp_primary_endpoint": endpoint == "HYP" and metric == "AP",
                    "family_size": point.size,
                })

    results = pd.DataFrame(rows)

    results.to_csv(
        OUT / "paired_comparisons.csv", index=False
    )

    print(f"Multiplicity family size: {point.size}")
    print(f"Simultaneous critical value: {critical:.5f}")

    print("\n=== HYP AVERAGE PRECISION: PAIRED COMPARISONS ===")

    print(
        results.loc[
            results.hyp_primary_endpoint,
            [
                "candidate", "reference", "difference",
                "adjusted_lower", "adjusted_upper",
                "adjusted_excludes_zero",
            ],
        ].round(6).to_string(index=False)
    )

def report():
    print("\n=== FINAL H5 MODEL COMPARISON ===")

    overall = pd.read_csv(OUT / "ensemble_results.csv")

    print(
        overall[
            ["model", "macro_AUROC", "macro_AP", "macro_F1"]
        ].round(6).to_string(index=False)
    )

    classes = pd.read_csv(OUT / "per_class_results.csv")

    for metric in ("AUROC", "AP", "recall", "F1"):
        print(f"\n=== PER-CLASS {metric} ===")

        print(
            classes.pivot(
                index="model", columns="class", values=metric
            ).round(6).to_string()
        )

    print("\n=== HYP PERFORMANCE ===")

    print(
        classes.loc[
            classes["class"] == "HYP",
            [
                "model", "AUROC", "AP", "recall",
                "precision", "specificity", "F1",
                "TP", "FP", "TN", "FN",
            ],
        ].round(6).to_string(index=False)
    )

def run(stage):
    cohort, folds = m.ml.load_cohort()
    targets, eligible = m.ml.load_targets(cohort, folds)

    distribution = m.verify_cohort(
        cohort, folds, targets, eligible
    )

    metadata = pd.read_csv(
        model.DATA / "ptbxl_database.csv",
        index_col="ecg_id",
        usecols=["ecg_id", "filename_hr"],
    )

    if stage == "smoke":
        indices = np.linspace(
            0, len(cohort)-1, 6, dtype=int
        )

        for j in indices:
            i = int(cohort.ecg_id.iloc[j])

            features, q, beats, d = record_features(
                i, metadata.loc[i, "filename_hr"]
            )

            print(
                f"PASS | ECG {i} | {beats} beats | "
                f"RMSE disagreement {d:.9f} uV"
            )

        print("\n=== VERIFIED FEATURE DIMENSIONS ===")

        for name, vector in features.items():
            print(f"{name:25s} {len(vector)}")

        print("\nPASS | Source compatibility and reconstruction")
        return

    config = configuration(
        cohort, folds, targets, eligible, metadata
    )

    path = OUT / "configuration.json"
    serialized = json.dumps(config, sort_keys=True, indent=2)

    if path.exists():
        require(
            path.read_text() == serialized,
            "Inputs or experiment source changed; "
            "refusing stale-cache reuse.",
        )
    else:
        path.write_text(serialized)

    distribution.to_csv(
        OUT / "target_distribution.csv", index=False
    )

    if stage in ("audit", "all"):
        if not (OUT / "H5B_DONE.txt").exists():
            matrices, q, beats = build_features(cohort, metadata)

            audit_quality(
                cohort, folds, targets, eligible, q, beats
            )

            del matrices, q, beats
        else:
            print("REUSED | Completed H5-B audit")

    if stage in ("train", "all"):
        if not (OUT / "H5C_DONE.txt").exists():
            matrices = load_features(cohort)

            predictions = train_models(
                matrices, cohort, folds, targets, eligible
            )

            del matrices

            paired_bootstrap(
                cohort, folds, targets, eligible, predictions
            )

            (OUT / "H5C_DONE.txt").write_text(
                "200 classifiers; 10000 patient bootstrap replicates.\n"
            )

        report()

    print(f"\nDONE | {OUT}")
    print("Original tensors unchanged. Fold 10 excluded.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=("smoke", "audit", "train", "all"),
        default="all",
    )

    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.stage)

if __name__ == "__main__":
    main()
