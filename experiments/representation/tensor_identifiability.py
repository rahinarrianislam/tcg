"""Measure practical identifiability of fitted TCG parameters."""

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from scipy.optimize import least_squares
from scipy.stats import spearmanr

from experiments.optimization import varpro_leads as v


ROOT = Path("results/tensor_identifiability_v1")
SOURCE = Path("results/hyp_twelve_lead_v1/tensors")

SEED = 42
PATIENTS_PER_CLASS = 20
RESTARTS = 4
PROFILE_PATIENTS_PER_CLASS = 3
PROFILE_POINTS = 9
MAX_NFEV = 350

CLASSES = v.CLASSES
LEADS = v.LEADS

PROFILE_LEADS = ("II", "V1", "V5", "V6")
PROFILE_PARAMETERS = (17, 23, 26, 28, 29)

FIELDS = (
    "weight_pos",
    "weight_neg",
    "midpoint_pos",
    "midpoint_neg",
    "spread_pos",
    "spread_neg",
)

NAMES = tuple(
    f"{wave}_{field}"
    for wave in ("P", "Q", "R", "S", "T")
    for field in FIELDS
) + ("baseline",)

RANK_TOLERANCES = (1e-3, 1e-5, 1e-7)
N = len(v.T)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def waveform(p):
    return v.decode(p)


def residual(p, beat):
    A, _ = v.design(p[v.NIDX])
    return A @ p[v.AIDX] - np.r_[beat, np.zeros(5)]


def jacobian(p):
    A, D = v.design(p[v.NIDX])

    J = np.empty((N + 5, 31))
    J[:, v.AIDX] = A
    J[:, v.NIDX] = D * np.tile(p[v.AIDX[:10]], 2)

    return J


def rms_uv(a, b):
    return 1000 * np.sqrt(np.mean((a - b) ** 2))


def objective(p, beat):
    r = residual(p, beat)
    return float(r @ r)


def swap_t(p):
    """Exchange signed T components without changing the waveform."""
    q = p.copy()

    q[24] = -p[25]
    q[25] = -p[24]
    q[26] = p[27]
    q[27] = p[26]
    q[28] = p[29]
    q[29] = p[28]

    return q


def align_symmetry(p, reference, lo, hi):
    scale = hi - lo
    q = swap_t(p)

    if np.any(q < lo) or np.any(q > hi):
        return p, False

    original_distance = np.linalg.norm(
        (p - reference) / scale
    )

    swapped_distance = np.linalg.norm(
        (q - reference) / scale
    )

    if swapped_distance < original_distance:
        return q, True

    return p, False


def verify_math():
    v.verify_solver()

    problem = v.get_original_problem(np.zeros(N))
    lo = problem["lower"]
    hi = problem["upper"]

    rng = np.random.default_rng(SEED)

    for _ in range(20):
        p = rng.uniform(lo, hi)

        direction = rng.normal(size=31)
        direction /= np.linalg.norm(direction)

        eps = 1e-5

        numerical = (
            residual(p + eps * direction, np.zeros(N))
            - residual(p - eps * direction, np.zeros(N))
        ) / (2 * eps)

        np.testing.assert_allclose(
            jacobian(p) @ direction,
            numerical,
            atol=1e-6,
            rtol=1e-5,
        )

        np.testing.assert_allclose(
            waveform(p),
            waveform(swap_t(p)),
            atol=1e-10,
            rtol=1e-10,
        )

        np.testing.assert_allclose(
            swap_t(swap_t(p)),
            p,
            atol=1e-12,
        )

    print("PASS | Full analytical Jacobian")
    print("PASS | Exact T-component symmetry")
    print("PASS | Symmetry involution")


def select_cohort():
    cohort = pd.read_csv(v.MANIFEST)

    cohort = cohort.loc[
        cohort.strat_fold.between(1, 7)
    ].copy()

    rng = np.random.default_rng(SEED)
    selected = []
    used = set()

    for label in CLASSES:
        group = cohort.loc[cohort.label.eq(label)]
        count = 0

        for i in rng.permutation(len(group)):
            row = group.iloc[i]

            if row.patient_id in used:
                continue

            item = row.to_dict()

            item["profile"] = (
                count < PROFILE_PATIENTS_PER_CLASS
            )

            selected.append(item)
            used.add(row.patient_id)
            count += 1

            if count == PATIENTS_PER_CLASS:
                break

        require(
            count == PATIENTS_PER_CLASS,
            f"Insufficient patients for {label}",
        )

    result = pd.DataFrame(selected)

    require(result.patient_id.is_unique, "Duplicate patient.")
    require(result.ecg_id.is_unique, "Duplicate ECG.")
    require(
        result.strat_fold.between(1, 7).all(),
        "Invalid development fold.",
    )

    return result


def analyze_geometry(p, lo, hi):
    """Measure scaled decoder and regularized Jacobian geometry."""
    scale = hi - lo
    J = jacobian(p)

    # Normalize coordinates by their permitted parameter ranges.
    decoder = J[:N] * scale[None, :]
    regularized = J * scale[None, :]

    _, singular, vt = np.linalg.svd(
        decoder,
        full_matrices=False,
    )

    reg_singular = np.linalg.svd(
        regularized,
        compute_uv=False,
    )

    relative = singular / max(singular[0], 1e-15)

    weak = relative < 1e-5

    weak_loading = (
        np.sum(vt[weak] ** 2, axis=0)
        if weak.any()
        else np.zeros(31)
    )

    sensitivity = np.linalg.norm(
        decoder, axis=0
    ) / np.sqrt(N)

    normalized = (p - lo) / scale

    boundary = (
        (normalized <= 1e-3)
        | (normalized >= 1 - 1e-3)
    )

    result = {
        "condition_number": (
            singular[0] / max(singular[-1], 1e-15)
        ),
        "regularized_condition_number": (
            reg_singular[0] / max(reg_singular[-1], 1e-15)
        ),
        "largest_singular": singular[0],
        "smallest_singular": singular[-1],
        "boundary_count": int(boundary.sum()),
        "weak_directions": int(weak.sum()),
    }

    for tol in RANK_TOLERANCES:
        result[f"rank_{tol:.0e}"] = int(
            (relative > tol).sum()
        )

        result[f"regularized_rank_{tol:.0e}"] = int(
            (reg_singular > reg_singular[0] * tol).sum()
        )

    return result, sensitivity, weak_loading, boundary, singular


def optimize(initial, beat, lo, hi):
    return least_squares(
        lambda p: residual(p, beat),
        np.clip(initial, lo, hi),
        jac=jacobian,
        bounds=(lo, hi),
        x_scale="jac",
        ftol=1e-7,
        xtol=1e-7,
        gtol=1e-8,
        max_nfev=MAX_NFEV,
    )


def multistart(p, beat, problem, rng):
    """Refit the same measured beat from multiple initializations."""
    lo = problem["lower"]
    hi = problem["upper"]

    scale = hi - lo

    starts = [
        ("archive", p.copy()),
        ("heuristic", problem["x0"].copy()),
    ]

    for value in (0.02, 0.10, 0.30, 0.50)[:RESTARTS]:
        candidate = p + rng.normal(
            size=31
        ) * scale * value

        starts.append((
            f"perturb_{value}",
            np.clip(candidate, lo, hi),
        ))

    fitted = []

    for name, initial in starts:
        result = optimize(initial, beat, lo, hi)

        fitted.append({
            "name": name,
            "params": result.x,
            "success": bool(result.success),
            "nfev": result.nfev,
            "objective": objective(result.x, beat),
        })

    successful = [f for f in fitted if f["success"]]

    # Include the archived fit as a candidate reference.
    reference = min(
        successful + [{
            "params": p,
            "objective": objective(p, beat),
        }],
        key=lambda f: f["objective"],
    )

    best = reference["params"]
    best_wave = waveform(best)
    best_objective = reference["objective"]

    rows = []
    parameter_rows = []

    for f in fitted:
        q = f["params"]

        aligned, swapped = align_symmetry(
            q, best, lo, hi
        )

        raw_difference = np.abs(q - best) / scale
        difference = np.abs(aligned - best) / scale

        wave_difference = rms_uv(
            waveform(q), best_wave
        )

        near = (
            f["success"]
            and wave_difference <= 2.0
        )

        rows.append({
            "initialization": f["name"],
            "converged": f["success"],
            "nfev": f["nfev"],
            "objective": f["objective"],
            "objective_delta": (
                f["objective"] - best_objective
            ),
            "wave_difference_uV": wave_difference,
            "raw_parameter_rms_pct": (
                100 * np.sqrt(np.mean(raw_difference ** 2))
            ),
            "aligned_parameter_rms_pct": (
                100 * np.sqrt(np.mean(difference ** 2))
            ),
            "maximum_parameter_change_pct": (
                100 * difference.max()
            ),
            "symmetry_corrected": swapped,
            "near_equivalent_2uV": near,
            "near_equivalent_5uV": (
                f["success"] and wave_difference <= 5
            ),
        })

        for j, name in enumerate(NAMES):
            parameter_rows.append({
                "parameter": name,
                "initialization": f["name"],
                "converged": f["success"],
                "near_equivalent_2uV": near,
                "wave_difference_uV": wave_difference,
                "normalized_change_pct": (
                    100 * difference[j]
                ),
                "absolute_change": abs(
                    aligned[j] - best[j]
                ),
            })

    return best, rows, parameter_rows


def profile_parameter(p, beat, lo, hi, j):
    """Refit the remaining coordinates with one parameter fixed."""
    free = np.arange(31) != j

    grid = np.unique(np.r_[
        np.linspace(lo[j], hi[j], PROFILE_POINTS),
        p[j],
    ])

    baseline_objective = objective(p, beat)
    baseline_wave = waveform(p)
    baseline_rmse = rms_uv(baseline_wave, beat)

    rows = []

    for value in grid:
        fixed = p.copy()
        fixed[j] = value

        def expand(z):
            q = fixed.copy()
            q[free] = z
            return q

        def fun(z):
            return residual(expand(z), beat)

        def jac(z):
            return jacobian(expand(z))[:, free]

        result = least_squares(
            fun,
            p[free],
            jac=jac,
            bounds=(lo[free], hi[free]),
            x_scale="jac",
            ftol=1e-7,
            xtol=1e-7,
            gtol=1e-8,
            max_nfev=MAX_NFEV,
        )

        q = expand(result.x)
        reconstructed = waveform(q)

        rows.append({
            "parameter": NAMES[j],
            "reference_value": p[j],
            "fixed_value": value,
            "normalized_value": (
                (value - lo[j]) / (hi[j] - lo[j])
            ),
            "converged": bool(result.success),
            "objective_delta": (
                objective(q, beat) - baseline_objective
            ),
            "rmse_delta_uV": (
                rms_uv(reconstructed, beat) - baseline_rmse
            ),
            "wave_difference_uV": rms_uv(
                reconstructed, baseline_wave
            ),
        })

    return rows


def analyze_record(row, path, metadata):
    ecg_id = int(row.ecg_id)

    rng = np.random.default_rng(SEED + ecg_id)

    _, signal = v.read_signal(
        metadata.loc[ecg_id, "filename_hr"]
    )

    with np.load(path, allow_pickle=False) as z:
        require(int(z["ecg_id"]) == ecg_id, "ECG mismatch.")
        require(tuple(z["leads"]) == LEADS, "Lead mismatch.")
        require(z["converged"].all(), "Archived failed fit.")
        require(
            int(z["sampling_hz"]) == v.model.fit.FS,
            "Sampling mismatch.",
        )

        tensor = z["tensor"]
        baseline = z["baseline_mV"]
        peaks = z["qrs_samples"]
        saved_rmse = z["rmse_mV"]

    beat_index = int(rng.integers(len(peaks)))
    peak = int(peaks[beat_index])

    measured = signal[
        peak - v.model.fit.PRE:
        peak + v.model.fit.POST
    ]

    require(measured.shape == (N, 12), "Window mismatch.")

    geometry = []
    parameters = []
    restarts = []
    changes = []
    profiles = []

    for lead_idx, lead in enumerate(LEADS):
        beat = measured[:, lead_idx]

        p = v.unpack(
            tensor, baseline, lead_idx, beat_index
        )

        problem = v.get_original_problem(beat)
        lo = problem["lower"]
        hi = problem["upper"]

        np.testing.assert_allclose(
            rms_uv(waveform(p), beat),
            saved_rmse[lead_idx, beat_index] * 1000,
            atol=1e-5,
            rtol=1e-6,
        )

        base = {
            "ecg_id": ecg_id,
            "patient_id": row.patient_id,
            "label": row.label,
            "lead": lead,
            "beat": beat_index,
        }

        stats, sensitivity, loading, boundary, singular = (
            analyze_geometry(p, lo, hi)
        )

        geometry.append({
            **base,
            **stats,
            "rmse_uV": rms_uv(waveform(p), beat),
            **{
                f"singular_{j + 1}": value
                for j, value in enumerate(singular)
            },
        })

        for j, name in enumerate(NAMES):
            parameters.append({
                **base,
                "parameter": name,
                "value": p[j],
                "sensitivity": sensitivity[j],
                "weak_loading": loading[j],
                "boundary": boundary[j],
            })

        # Restrict repeated fitting to representative leads.
        if lead in PROFILE_LEADS:
            best, rr, cc = multistart(
                p, beat, problem, rng
            )

            restarts.extend({**base, **r} for r in rr)
            changes.extend({**base, **r} for r in cc)

            if row.profile:
                for j in PROFILE_PARAMETERS:
                    pp = profile_parameter(
                        best, beat, lo, hi, j
                    )

                    profiles.extend(
                        {**base, **r} for r in pp
                    )

    return {
        "geometry": geometry,
        "parameters": parameters,
        "restarts": restarts,
        "changes": changes,
        "profiles": profiles,
    }


def summarize(out, tables):
    geometry = tables["geometry"]
    parameters = tables["parameters"]
    restarts = tables["restarts"]
    changes = tables["changes"]
    profiles = tables["profiles"]

    print("\n=== EFFECTIVE PARAMETER RANK ===")

    for tol in RANK_TOLERANCES:
        column = f"rank_{tol:.0e}"
        regularized = f"regularized_rank_{tol:.0e}"

        print(
            f"Tolerance {tol:.0e} | "
            f"Median rank {geometry[column].median():.1f}/31 | "
            f"Below full rank "
            f"{100 * geometry[column].lt(31).mean():.2f}% | "
            f"Regularized median rank "
            f"{geometry[regularized].median():.1f}/31"
        )

    print("\n=== GEOMETRY DISTRIBUTIONS ===")

    print(
        geometry[[
            "condition_number",
            "regularized_condition_number",
            "boundary_count",
            "weak_directions",
            "rmse_uV",
        ]]
        .quantile([0, 0.25, 0.5, 0.75, 0.95, 0.99, 1])
        .T.to_string()
    )

    print("\n=== GEOMETRY BY LEAD ===")

    by_lead = geometry.groupby("lead")[[
        "rank_1e-05",
        "weak_directions",
        "condition_number",
        "boundary_count",
        "rmse_uV",
    ]].median()

    print(by_lead.round(5).to_string())
    by_lead.to_csv(out / "geometry_by_lead.csv")

    print("\n=== GEOMETRY BY CLASS ===")

    print(
        geometry.groupby("label")[[
            "rank_1e-05",
            "weak_directions",
            "condition_number",
            "boundary_count",
            "rmse_uV",
        ]].median().round(5).to_string()
    )

    print("\n=== WEAKEST PARAMETER DIRECTIONS ===")

    ranking = parameters.groupby("parameter").agg(
        median_sensitivity=("sensitivity", "median"),
        mean_weak_loading=("weak_loading", "mean"),
        boundary_rate=("boundary", "mean"),
    )

    ranking["boundary_rate"] *= 100

    ranking = ranking.sort_values(
        "mean_weak_loading", ascending=False
    )

    print(ranking.round(6).to_string())
    ranking.to_csv(out / "parameter_ranking.csv")

    print("\n=== MULTISTART OPTIMIZATION ===")

    print(
        restarts.groupby("initialization").agg(
            attempts=("converged", "size"),
            convergence=("converged", "mean"),
            median_wave_uV=("wave_difference_uV", "median"),
            median_raw_pct=("raw_parameter_rms_pct", "median"),
            median_aligned_pct=(
                "aligned_parameter_rms_pct", "median"
            ),
        ).round(6).to_string()
    )

    print("\n=== WAVEFORM-EQUIVALENT PARAMETER VARIATION ===")

    successful = restarts.loc[
        restarts["converged"]
    ].copy()

    for threshold in (0.5, 1, 2, 5, 10):
        subset = successful.loc[
            successful.wave_difference_uV.le(threshold)
        ]

        if subset.empty:
            continue

        substantial = subset.maximum_parameter_change_pct.ge(10)

        print(
            f"Within {threshold} uV | "
            f"Fits: {len(subset)} | "
            f"Parameters changing >=10% of range: "
            f"{int(substantial.sum())} "
            f"({100 * substantial.mean():.2f}%)"
        )

    close = changes.loc[
        changes["near_equivalent_2uV"]
    ]

    if not close.empty:
        variability = close.groupby("parameter").agg(
            median_change_pct=("normalized_change_pct", "median"),
            p95_change_pct=(
                "normalized_change_pct",
                lambda x: x.quantile(0.95),
            ),
            maximum_change_pct=("normalized_change_pct", "max"),
        ).sort_values("p95_change_pct", ascending=False)

        print("\n=== PARAMETER INSTABILITY WITHIN 2 uV ===")
        print(variability.round(5).to_string())

        variability.to_csv(
            out / "near_equivalent_instability.csv"
        )

    if not profiles.empty:
        print("\n=== PARAMETER PROFILE ANALYSIS ===")

        valid = profiles.loc[
            profiles.converged
            & profiles.wave_difference_uV.le(5)
        ]

        if not valid.empty:
            ranges = valid.groupby([
                "ecg_id", "lead", "parameter"
            ])["normalized_value"].agg(["min", "max"])

            ranges["span_pct"] = (
                100 * (ranges["max"] - ranges["min"])
            )

            print(
                ranges.groupby("parameter")["span_pct"]
                .agg(["count", "median", "mean", "max"])
                .round(5).to_string()
            )

            ranges.to_csv(out / "profile_spans.csv")

        print(
            "Profile convergence:",
            round(100 * profiles.converged.mean(), 3),
            "%",
        )

        print(
            "Profiles finding a lower objective:",
            int(profiles.objective_delta.lt(-1e-7).sum()),
        )

    print("\n=== PATIENT-LEVEL ASSOCIATIONS ===")

    patient = geometry.groupby("patient_id")[[
        "condition_number",
        "boundary_count",
        "rmse_uV",
        "weak_directions",
    ]].median()

    for metric in (
        "condition_number",
        "boundary_count",
        "weak_directions",
    ):
        rho, p_value = spearmanr(
            patient[metric], patient["rmse_uV"]
        )

        print(
            f"{metric} versus RMSE | "
            f"rho={rho:.5f} | "
            f"exploratory p={p_value:.6g}"
        )


def main():
    start = time.perf_counter()

    print("=== G1: TCG PARAMETER IDENTIFIABILITY ===")
    verify_math()

    cohort = select_cohort()

    metadata = pd.read_csv(
        v.model.DATA / "ptbxl_database.csv",
        index_col="ecg_id",
    )

    np.testing.assert_array_equal(
        metadata.loc[cohort.ecg_id, "patient_id"].to_numpy(),
        cohort.patient_id.to_numpy(),
    )

    np.testing.assert_array_equal(
        metadata.loc[cohort.ecg_id, "strat_fold"].to_numpy(),
        cohort.strat_fold.to_numpy(),
    )

    archives = {}

    for path in SOURCE.glob("*.npz"):
        match = re.search(r"(\d+)$", path.stem)

        if match:
            ecg_id = int(match.group(1))

            require(
                ecg_id not in archives,
                f"Duplicate tensor: {ecg_id}",
            )

            archives[ecg_id] = path

    require(
        set(cohort.ecg_id.astype(int)).issubset(archives),
        "Missing tensor archives.",
    )

    digest = hashlib.sha256()

    digest.update(Path(__file__).read_bytes())
    digest.update(Path(v.__file__).read_bytes())
    digest.update(cohort.to_csv(index=False).encode())

    for ecg_id in cohort.ecg_id.astype(int):
        digest.update(archives[ecg_id].read_bytes())

    from experiments.output_directory import output_directory
    out = output_directory('tensor_identifiability', digest.hexdigest()[:20])
    checkpoints = out / "checkpoints"

    checkpoints.mkdir(parents=True, exist_ok=True)

    cohort.to_csv(out / "cohort.csv", index=False)

    (out / "configuration.json").write_text(
        json.dumps({
            "seed": SEED,
            "patients": len(cohort),
            "profile_parameters": [
                NAMES[j] for j in PROFILE_PARAMETERS
            ],
            "profile_leads": PROFILE_LEADS,
            "restarts": RESTARTS,
            "profile_points": PROFILE_POINTS,
            "rank_tolerances": RANK_TOLERANCES,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        }, indent=2)
    )

    print("\n=== COHORT ===")
    print(cohort.groupby("label").size())
    print("Patients:", cohort.patient_id.nunique())
    print("Lead-beat geometry evaluations:", len(cohort) * 12)
    print("Multistart fitting attempts:", len(cohort) * 4 * 6)
    print("Profile patients:", int(cohort.profile.sum()))
    print("Development folds 1-7 only.")
    print("Output:", out)

    def convert(value):
        if isinstance(value, np.generic):
            return value.item()

        raise TypeError(str(type(value)))

    completed = 0
    new = 0

    for row in cohort.itertuples(index=False):
        ecg_id = int(row.ecg_id)
        path = checkpoints / f"{ecg_id}.json"

        if path.exists():
            completed += 1
            continue

        result = analyze_record(
            row, archives[ecg_id], metadata
        )

        temporary = path.with_suffix(".tmp")

        temporary.write_text(
            json.dumps(
                result,
                default=convert,
                allow_nan=False,
            )
        )

        temporary.replace(path)

        completed += 1
        new += 1

        elapsed = (time.perf_counter() - start) / 60
        eta = elapsed / new * (len(cohort) - completed)

        print(
            f"SAVED {completed}/{len(cohort)} | "
            f"{row.label} | "
            f"elapsed={elapsed:.2f} min | "
            f"ETA={eta:.2f} min",
            flush=True,
        )

    tables = {}

    for name in (
        "geometry",
        "parameters",
        "restarts",
        "changes",
        "profiles",
    ):
        rows = []

        for ecg_id in cohort.ecg_id.astype(int):
            path = checkpoints / f"{ecg_id}.json"
            rows.extend(json.loads(path.read_text())[name])

        tables[name] = pd.DataFrame(rows)

        tables[name].to_csv(
            out / f"{name}.csv", index=False
        )

    require(
        len(tables["geometry"]) == len(cohort) * 12,
        "Incomplete geometry results.",
    )

    require(
        len(tables["restarts"]) == len(cohort) * 4 * 6,
        "Incomplete multistart results.",
    )

    summarize(out, tables)

    elapsed = (time.perf_counter() - start) / 60

    print("\n=== FINAL VERIFICATION ===")
    print("Patients:", len(cohort))
    print("Geometry evaluations:", len(tables["geometry"]))
    print("Multistart fits:", len(tables["restarts"]))
    print("Profile fits:", len(tables["profiles"]))
    print("Original tensors unchanged.")
    print("Validation and test folds excluded.")
    print(f"Elapsed: {elapsed:.2f} minutes")

    (out / "DONE.txt").write_text(
        f"Patients: {len(cohort)}\n"
        f"Elapsed minutes: {elapsed:.3f}\n"
    )

    print("DONE |", out)


if __name__ == "__main__":
    main()
