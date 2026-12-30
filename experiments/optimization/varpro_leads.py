"""Benchmark variable projection and analytical limb-lead reconstruction."""

import json
import re
import sys
from datetime import datetime
from importlib import import_module
from math import gcd
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy
import wfdb

from scipy.optimize import least_squares, lsq_linear
from scipy.signal import butter, filtfilt, iirnotch, resample_poly
from scipy.special import ndtr


ROOT = Path("results/hyp_twelve_lead_v1/tensors")
MANIFEST = Path("tensor_cohort_full_manifest.csv")

LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

INDEPENDENT = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")
DERIVED = ("III", "aVR", "aVL", "aVF")

SEED = 42
PATIENTS_PER_CLASS = 6
BOOTSTRAPS = 10000

model = import_module("preprocessing.cdf10_model")
T = np.asarray(model.fit.T_AX, dtype=float)
N = len(T)

# Partition the original parameter vector into linear and nonlinear terms.
AIDX = np.r_[np.arange(0, 30, 6), np.arange(1, 30, 6), 30]
MIDX = np.r_[np.arange(2, 30, 6), np.arange(3, 30, 6)]
SIDX = np.r_[np.arange(4, 30, 6), np.arange(5, 30, 6)]
NIDX = np.r_[MIDX, SIDX]

SIGN = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1])
DIRECTION = np.tile([1, 1, 1, 1, -1], 2)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def design(theta):
    """Construct the CDF design matrix and its nonlinear derivatives."""
    midpoint, spread = theta.reshape(2, 10)

    z = (T[:, None] - midpoint) * DIRECTION / spread

    # Fit ten CDF amplitudes and one constant baseline
    A = np.zeros((N + 5, 11))
    A[:N, :10] = SIGN * ndtr(z)
    A[:N, 10] = 1.0

    # Retain the original amplitude-pair penalty.
    A[N:, :5] = 10 * np.eye(5)
    A[N:, 5:10] = -10 * np.eye(5)

    common = (
        -SIGN
        * np.exp(-0.5 * z ** 2)
        / np.sqrt(2 * np.pi)
        / spread
    )

    # Order derivatives by midpoint first, then spread
    D = np.zeros((N + 5, 20))
    D[:N, :10] = common * DIRECTION
    D[:N, 10:] = common * z

    return A, D


def decode(p):
    A, _ = design(p[NIDX])
    return (A @ p[AIDX])[:N]


def get_original_problem(beat):
    """Read initialization, bounds and objective from the existing fitter."""
    captured = {}

    def capture(fun, x0, **kwargs):
        captured["fun"] = fun
        captured["x0"] = np.asarray(x0, dtype=float)
        captured["lower"] = np.asarray(kwargs["bounds"][0], dtype=float)
        captured["upper"] = np.asarray(kwargs["bounds"][1], dtype=float)

        return SimpleNamespace(
            x=captured["x0"],
            success=True,
        )

    with patch.object(model, "least_squares", capture):
        model.fit_10cdf_beat(beat)

    if not captured:
        raise RuntimeError("Could not capture the original fitting problem.")

    return captured


def solve(beat, problem, reduced):
    """Fit the matched objective with full or reduced nonlinear optimization."""
    x0 = problem["x0"]
    lo = problem["lower"]
    hi = problem["upper"]

    b = np.r_[beat, np.zeros(5)]

    options = dict(
        ftol=1e-5,
        xtol=1e-5,
        x_scale="jac",
        max_nfev=500,
    )

    if not reduced:

        def residual(p):
            A, _ = design(p[NIDX])
            return A @ p[AIDX] - b

        def jacobian(p):
            A, D = design(p[NIDX])

            J = np.empty((N + 5, 31))
            J[:, AIDX] = A
            J[:, NIDX] = D * np.tile(p[AIDX[:10]], 2)

            return J

        result = least_squares(
            residual,
            x0,
            jac=jacobian,
            bounds=(lo, hi),
            **options,
        )

        return result.x, result.success, result.nfev, 0

    cached = None
    inner_count = 0

    def evaluate(theta):
        nonlocal cached, inner_count

        # Share the inner solve between residual and Jacobian calls
        if cached is not None and np.array_equal(theta, cached[0]):
            return cached

        A, D = design(theta)

        # Optimize amplitudes and baseline conditionally.
        inner = lsq_linear(
            A,
            b,
            bounds=(lo[AIDX], hi[AIDX]),
            method="bvls",
            tol=1e-10,
        )

        inner_count += 1

        if not inner.success:
            raise RuntimeError(f"Bounded linear solve failed: {inner.message}")

        c = inner.x
        error = A @ c - b
        # Treat coefficients at active bounds as locally fixed
        free = inner.active_mask == 0

        cached = (
            theta.copy(),
            A,
            D,
            c,
            error,
            free,
        )

        return cached

    def residual(theta):
        return evaluate(theta)[4]

    def jacobian(theta):
        _, A, D, c, error, free = evaluate(theta)

        # Weight both derivative blocks by the fitted CDF amplitudes
        V = D * np.tile(c[:10], 2)
        F = A[:, free]

        # Only direct waveform derivatives remain when all coefficients are fixed
        if not F.shape[1]:
            return V

        # Differentiate the conditional least-squares solution
        # on the current free-variable subspace.
        P = np.linalg.pinv(F, rcond=1e-12)

        B = np.zeros((11, 20))
        B[np.tile(np.arange(10), 2), np.arange(20)] = D.T @ error

        # Remove the free-column projection and include the residual correction
        return V - F @ (P @ V) - P.T @ B[free]

    result = least_squares(
        residual,
        x0[NIDX],
        jac=jacobian,
        bounds=(lo[NIDX], hi[NIDX]),
        **options,
    )

    _, _, _, amplitudes, _, _ = evaluate(result.x)

    p = np.empty(31)
    # Restore the original 31-parameter ordering for comparison
    p[NIDX] = result.x
    p[AIDX] = amplitudes

    return p, result.success, result.nfev, inner_count


def verify_solver():
    """Verify equivalence to the existing decoder and fitting objective."""
    problem = get_original_problem(np.zeros(N))
    rng = np.random.default_rng(SEED)

    for _ in range(20):
        p = rng.uniform(problem["lower"], problem["upper"])

        expected = model.model_10cdf(T, p)
        np.testing.assert_allclose(
            decode(p),
            expected,
            atol=1e-11,
            rtol=1e-11,
        )

        A, D = design(p[NIDX])

        np.testing.assert_allclose(
            A @ p[AIDX],
            problem["fun"](p),
            atol=1e-10,
            rtol=1e-10,
        )

        J = np.empty((N + 5, 31))
        J[:, AIDX] = A
        J[:, NIDX] = D * np.tile(p[AIDX[:10]], 2)

        direction = rng.normal(size=31)
        direction /= np.linalg.norm(direction)

        eps = 1e-5

        numerical = (
            problem["fun"](p + eps * direction)
            - problem["fun"](p - eps * direction)
        ) / (2 * eps)

        np.testing.assert_allclose(
            J @ direction,
            numerical,
            atol=1e-6,
            rtol=1e-5,
        )

    print("PASS | Original decoder equivalence")
    print("PASS | Original regularized objective equivalence")
    print("PASS | Analytical Jacobian verification")


def derived_leads(x):
    """Derive four redundant limb leads from leads I and II."""
    i = x[..., LEADS.index("I")]
    ii = x[..., LEADS.index("II")]

    return {
        "III": ii - i,
        "aVR": -(i + ii) / 2,
        "aVL": i - ii / 2,
        "aVF": ii - i / 2,
    }


def read_signal(filename):
    """Reproduce the historical tensor preprocessing."""
    x, header = wfdb.rdsamp(str(model.DATA / filename))

    names = [name.strip().casefold() for name in header["sig_name"]]

    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate normalized lead names: {names}")

    lookup = {name: i for i, name in enumerate(names)}
    missing = [lead for lead in LEADS if lead.casefold() not in lookup]

    if missing:
        raise ValueError(f"Missing leads: {missing}; available: {names}")

    columns = [lookup[lead.casefold()] for lead in LEADS]
    raw = np.asarray(x[:, columns], dtype=float)

    source_hz = int(header["fs"])
    target_hz = model.fit.FS

    divisor = gcd(source_hz, target_hz)

    x = resample_poly(
        raw,
        target_hz // divisor,
        source_hz // divisor,
        axis=0,
    )

    b, a = iirnotch(50.0, 30.0, target_hz)
    x = filtfilt(b, a, x, axis=0)

    b, a = butter(
        1,
        [0.5 / (target_hz / 2), 45.0 / (target_hz / 2)],
        btype="bandpass",
    )

    return raw, filtfilt(b, a, x, axis=0)


def unpack(tensor, baseline, lead, beat):
    """Convert archived tensor coordinates to the original parameter order."""
    components = tensor[lead, :, :, beat]

    p = np.empty(31)

    p[:30] = np.column_stack([
        components[0::2, 0],
        components[1::2, 0],
        components[0::2, 1],
        components[1::2, 1],
        components[0::2, 2],
        components[1::2, 2],
    ]).ravel()

    p[30] = baseline[lead, beat]

    return p


def select_patients(cohort):
    """Select diagnostic-stratified development patients without replacement."""
    rng = np.random.default_rng(SEED)

    selected = []
    used = set()

    for label in CLASSES:
        group = cohort.loc[
            cohort["label"].eq(label)
            & cohort["strat_fold"].between(1, 7)
        ]

        count = 0

        for idx in rng.permutation(len(group)):
            row = group.iloc[idx]

            if row["patient_id"] in used:
                continue

            selected.append(row)
            used.add(row["patient_id"])

            count += 1

            if count == PATIENTS_PER_CLASS:
                break

        if count != PATIENTS_PER_CLASS:
            raise RuntimeError(f"Insufficient development patients: {label}")

    return pd.DataFrame(selected).reset_index(drop=True)


def patient_bootstrap(table, metric):
    """Bootstrap patient-level median outcomes."""
    values = (
        table.groupby("patient_id")[metric]
        .median()
        .to_numpy(dtype=float)
    )

    rng = np.random.default_rng(SEED)

    draws = np.median(
        rng.choice(
            values,
            size=(BOOTSTRAPS, len(values)),
            replace=True,
        ),
        axis=1,
    )

    return (
        float(np.median(values)),
        *np.quantile(draws, [0.025, 0.975]),
    )


def main():
    start = perf_counter()

    print("=== A3/L1: VARIABLE PROJECTION AND LEAD GEOMETRY ===")
    print("Full nonlinear parameters: 31")
    print("Reduced nonlinear parameters: 20")
    print("Conditionally optimized linear parameters: 11")

    verify_solver()

    if not ROOT.is_dir():
        raise FileNotFoundError(ROOT)

    cohort = pd.read_csv(MANIFEST)
    records = pd.read_csv(
        model.DATA / "ptbxl_database.csv",
        index_col="ecg_id",
    )

    sample = select_patients(cohort)

    assert sample["patient_id"].is_unique
    assert sample["strat_fold"].between(1, 7).all()

    # Resolve archive filenames without assuming their prefixes.
    archives = {}

    for path in ROOT.glob("*.npz"):
        match = re.search(r"(\d+)$", path.stem)

        if match:
            ecg_id = int(match.group(1))

            if ecg_id in archives:
                raise RuntimeError(f"Duplicate archive ID: {ecg_id}")

            archives[ecg_id] = path

    missing = set(sample["ecg_id"].astype(int)) - archives.keys()

    if missing:
        raise RuntimeError(f"Missing selected archives: {sorted(missing)}")

    out = Path("results/variable_projection_leads")

    out.mkdir(parents=True)

    configuration = {
        "seed": SEED,
        "patients_per_class": PATIENTS_PER_CLASS,
        "development_folds": list(range(1, 8)),
        "independent_leads": list(INDEPENDENT),
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }

    (out / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    sample.to_csv(out / "cohort.csv", index=False)

    print("\n=== VERIFIED COHORT ===")
    print(sample.groupby("label").size())
    print("Patients:", sample["patient_id"].nunique())
    print("Fold 10 excluded.")
    print("Output:", out)

    rng = np.random.default_rng(SEED)

    fitting_rows = []
    geometry_rows = []
    identity_rows = []

    for number, row in enumerate(sample.itertuples(), start=1):
        ecg_id = int(row.ecg_id)

        raw, x = read_signal(records.loc[ecg_id, "filename_hr"])

        with np.load(archives[ecg_id], allow_pickle=False) as saved:
            assert int(saved["ecg_id"]) == ecg_id
            assert tuple(saved["leads"]) == LEADS
            assert int(saved["sampling_hz"]) == model.fit.FS

            tensor = saved["tensor"]
            baseline = saved["baseline_mV"]
            stored_rmse = saved["rmse_mV"]
            peaks = saved["qrs_samples"].astype(int)

        for stage, signal in (("raw", raw), ("filtered", x)):
            for lead, prediction in derived_leads(signal).items():
                identity_rows.append({
                    "ecg_id": ecg_id,
                    "patient_id": row.patient_id,
                    "label": row.label,
                    "stage": stage,
                    "lead": lead,
                    "identity_rmse_uV": 1000 * rmse(
                        signal[:, LEADS.index(lead)],
                        prediction,
                    ),
                })

        selected_beat = int(rng.integers(len(peaks)))

        # Compare analytical and independent reconstructions on every beat.
        for beat_index, peak in enumerate(peaks):
            measured = x[
                peak - model.fit.PRE:
                peak + model.fit.POST
            ]

            assert measured.shape == (N, 12)

            reconstructed = np.column_stack([
                decode(unpack(
                    tensor, baseline, j, beat_index
                ))
                for j in range(12)
            ])

            actual_rmse = np.sqrt(
                np.mean((measured - reconstructed) ** 2, axis=0)
            )

            np.testing.assert_allclose(
                actual_rmse,
                stored_rmse[:, beat_index],
                atol=1e-8,
                rtol=1e-6,
                err_msg=f"Historical waveform alignment failed: {ecg_id}",
            )

            for lead, prediction in derived_leads(reconstructed).items():
                j = LEADS.index(lead)

                old_error = 1000 * rmse(
                    measured[:, j], reconstructed[:, j]
                )

                derived_error = 1000 * rmse(
                    measured[:, j], prediction
                )

                geometry_rows.append({
                    "ecg_id": ecg_id,
                    "patient_id": row.patient_id,
                    "label": row.label,
                    "beat": beat_index,
                    "lead": lead,
                    "independent_rmse_uV": old_error,
                    "derived_rmse_uV": derived_error,
                    "delta_uV": derived_error - old_error,
                    "wave_difference_uV": 1000 * rmse(
                        reconstructed[:, j], prediction
                    ),
                })

        peak = peaks[selected_beat]

        # Compare both solvers on exactly the same eight independent leads.
        for lead in INDEPENDENT:
            j = LEADS.index(lead)

            beat = x[
                peak - model.fit.PRE:
                peak + model.fit.POST,
                j,
            ]

            problem = get_original_problem(beat)

            outcomes = {}

            # Alternate timing order to reduce systematic timing bias.
            for reduced in rng.permutation([False, True]):
                method = "A3" if reduced else "control"
                timer = perf_counter()

                try:
                    p, converged, nfev, inner_count = solve(
                        beat, problem, reduced
                    )

                    elapsed = 1000 * (perf_counter() - timer)

                    waveform = decode(p)
                    objective = problem["fun"](p)

                    outcomes[method] = dict(
                        ms=elapsed,
                        converged=bool(converged),
                        nfev=nfev,
                        inner_solves=inner_count,
                        rmse_uV=1000 * rmse(beat, waveform),
                        objective=float(objective @ objective),
                        waveform=waveform,
                        error="",
                    )

                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    outcomes[method] = dict(
                        ms=1000 * (perf_counter() - timer),
                        converged=False,
                        nfev=np.nan,
                        inner_solves=np.nan,
                        rmse_uV=np.nan,
                        objective=np.nan,
                        waveform=np.full(N, np.nan),
                        error=str(exc),
                    )

            a = outcomes["control"]
            b = outcomes["A3"]

            result = dict(
                ecg_id=ecg_id,
                patient_id=row.patient_id,
                label=row.label,
                lead=lead,
                beat=selected_beat,
            )

            for method, values in outcomes.items():
                for key, value in values.items():
                    if key != "waveform":
                        result[f"{method}_{key}"] = value

            result["speedup"] = a["ms"] / b["ms"]
            result["rmse_delta_uV"] = b["rmse_uV"] - a["rmse_uV"]

            result["objective_delta"] = b["objective"] - a["objective"]

            result["wave_difference_uV"] = 1000 * rmse(
                a["waveform"], b["waveform"]
            )

            fitting_rows.append(result)

        # Preserve results after each patient.
        pd.DataFrame(fitting_rows).to_csv(
            out / "fitting_comparison.csv", index=False
        )

        pd.DataFrame(geometry_rows).to_csv(
            out / "derived_reconstruction.csv", index=False
        )

        pd.DataFrame(identity_rows).to_csv(
            out / "lead_identities.csv", index=False
        )

        elapsed = (perf_counter() - start) / 60

        print(
            f"SAVED {number}/{len(sample)} | "
            f"{row.label} | {len(fitting_rows)} paired fits | "
            f"{elapsed:.2f} min",
            flush=True,
        )

    fits = pd.DataFrame(fitting_rows)
    geometry = pd.DataFrame(geometry_rows)
    identities = pd.DataFrame(identity_rows)

    paired = fits.loc[
        fits["control_converged"] & fits["A3_converged"]
    ]

    print("\n=== A3: OPTIMIZER CONVERGENCE ===")
    print("Attempted pairs:", len(fits))
    print("Control converged:", int(fits["control_converged"].sum()))
    print("A3 converged:", int(fits["A3_converged"].sum()))
    print("Both converged:", len(paired))

    if paired.empty:
        raise RuntimeError("No converged paired fits.")

    metrics = [
        "control_ms",
        "A3_ms",
        "speedup",
        "control_rmse_uV",
        "A3_rmse_uV",
        "rmse_delta_uV",
        "objective_delta",
        "wave_difference_uV",
        "control_nfev",
        "A3_nfev",
    ]

    print("\n=== A3: PAIRED OPTIMIZER DISTRIBUTIONS ===")
    print(
        paired[metrics]
        .quantile([0, 0.25, 0.5, 0.75, 0.95, 0.99, 1])
        .T.round(6)
        .to_string()
    )

    print("\n=== A3: RESULTS BY DIAGNOSTIC CLASS ===")
    print(
        paired.groupby("label")[
            ["speedup", "rmse_delta_uV", "wave_difference_uV"]
        ].median().round(6).to_string()
    )

    print("\n=== A3: PATIENT BOOTSTRAP ===")

    for metric in (
        "speedup",
        "rmse_delta_uV",
        "wave_difference_uV",
    ):
        median, low, high = patient_bootstrap(paired, metric)

        print(
            f"{metric}: {median:.6f} "
            f"| 95% CI [{low:.6f}, {high:.6f}]"
        )

    print("\n=== A3: QUALITY WARNINGS ===")

    print(
        "A3 objective > 1% above control:",
        int((
            paired["A3_objective"]
            > 1.01 * paired["control_objective"]
        ).sum()),
    )

    print(
        "A3 RMSE > 2 uV above control:",
        int((paired["rmse_delta_uV"] > 2).sum()),
    )

    print("\n=== L1: MEASURED LEAD IDENTITIES ===")
    print(
        identities.groupby(["stage", "lead"])["identity_rmse_uV"]
        .agg(["median", "max"])
        .round(6)
        .to_string()
    )

    print("\n=== L1: DERIVED RECONSTRUCTION QUALITY ===")
    print(
        geometry.groupby("lead")[
            [
                "independent_rmse_uV",
                "derived_rmse_uV",
                "delta_uV",
                "wave_difference_uV",
            ]
        ].median().round(6).to_string()
    )

    print("\n=== L1: PATIENT BOOTSTRAP BY LEAD ===")

    for lead in DERIVED:
        subset = geometry.loc[geometry["lead"].eq(lead)]

        median, low, high = patient_bootstrap(subset, "delta_uV")

        print(
            f"{lead}: {median:.6f} uV "
            f"| 95% CI [{low:.6f}, {high:.6f}]"
        )

    print("\n=== L1: THEORETICAL EXTRACTION REDUCTION ===")
    print("Current fitted lead-beats: 2,604,012")
    print("Eight-lead fitted lead-beats: 1,736,008")
    print("Potential fits eliminated: 868,004")
    print("Potential reduction: 33.33%")

    elapsed = (perf_counter() - start) / 60

    (out / "DONE.txt").write_text(
        f"Patients: {len(sample)}\n"
        f"Paired fits: {len(fits)}\n"
        f"Derived evaluations: {len(geometry)}\n"
        f"Elapsed minutes: {elapsed:.4f}\n"
    )

    print("\n=== COMPLETION ===")
    print("Patients:", len(sample))
    print("Paired fits:", len(fits))
    print("Derived evaluations:", len(geometry))
    print(f"Elapsed: {elapsed:.2f} minutes")
    print("Original tensors unchanged.")
    print("DONE |", out)


if __name__ == "__main__":
    main()
