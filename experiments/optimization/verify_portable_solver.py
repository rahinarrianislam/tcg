"""Screen conditioning and regularization strategies for portable nonlinear TCG fitting."""

import hashlib
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

PLATFORMS = ("macos", "arm64", "amd64")

CANDIDATES = {
    "analytic_original": None,
    "normalized": 0.0,
    "ridge_1e-6": 1e-6,
    "ridge_1e-4": 1e-4,
    "ridge_1e-3": 1e-3,
    "ridge_1e-2": 1e-2,
}

SCREEN = {
    "maximum_normalized_parameter_drift": 1e-5,
    "maximum_paired_waveform_rmse_uV": 1.0,
    "p95_fit_rmse_degradation_uV": 0.1,
    "maximum_fit_rmse_degradation_uV": 1.0,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(
            handle, "sha256"
        ).hexdigest()


def save(path, report):
    with path.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


def initialization(ac, beat):
    captured = {}

    def capture(function, x0, **kwargs):
        captured["initial"] = np.asarray(x0).copy()

        captured["lower"] = np.asarray(
            kwargs["bounds"][0]
        ).copy()

        captured["upper"] = np.asarray(
            kwargs["bounds"][1]
        ).copy()

        return SimpleNamespace(
            x=captured["initial"],
            success=True,
        )

    with patch.object(ac.model, "least_squares", capture):
        ac.model.fit_10cdf_beat(beat)

    require(len(captured) == 3, "Original initialization capture")

    return (
        captured["initial"],
        captured["lower"],
        captured["upper"],
    )


def solve(ac, beat, p0, lower, upper, strength):
    from scipy.optimize import least_squares

    span = upper - lower

    if strength is None:
        result = least_squares(
            lambda p: ac.residual(p, beat),
            p0,
            jac=ac.jacobian,
            bounds=(lower, upper),
            x_scale="jac",
            ftol=1e-5,
            xtol=1e-5,
        )

        return result.x, result

    z0 = (p0 - lower) / span
    alpha = np.sqrt(strength)

    def physical(z):
        return lower + span * z

    def residual(z):
        r = ac.residual(physical(z), beat)

        if strength:
            return np.concatenate([
                r,
                alpha * (z-z0),
            ])

        return r

    def jacobian(z):
        J = ac.jacobian(physical(z)) * span[None, :]

        if strength:
            return np.vstack([
                J,
                alpha * np.eye(31),
            ])

        return J

    result = least_squares(
        residual,
        z0,
        jac=jacobian,
        bounds=(np.zeros(31), np.ones(31)),
        x_scale=1.0,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        max_nfev=2000,
    )

    return physical(result.x), result


def replay(diag, destination, label):
    from experiments.optimization import extraction_compression as ac

    fixture = diag / "identical_input_cases.npz"

    localization = json.loads(
        (diag / "localization.json").read_text()
    )

    require(
        digest(fixture) == localization["identical_input_sha256"],
        "Frozen solver fixture changed",
    )

    with np.load(fixture, allow_pickle=False) as z:
        windows = z["windows"]
        ids = z["ecg_id"]
        leads = z["lead"]
        beats = z["beat_index"]

    baseline_path = diag / f"solver_{label}.npz"

    with np.load(baseline_path, allow_pickle=False) as z:
        require(
            str(z["input_sha256"].item()) == digest(fixture),
            "Historical solver input alignment",
        )

        require(
            str(z["solver_sha256"].item()) == digest(ac.__file__),
            "Historical solver source integrity",
        )

        require(z["converged"].all(), "Historical fit convergence")

        baseline = z["parameters"]
        baseline_waveform = z["waveform"]

    reference_rmse = np.sqrt(
        np.mean((baseline_waveform-windows)**2, axis=-1)
    ) * 1000

    initializations = [
        initialization(ac, beat)
        for beat in windows
    ]

    spans = np.stack([
        upper-lower
        for _, lower, upper in initializations
    ])

    print(f"=== {label.upper()} ORIGINAL JACOBIAN CONDITIONING ===")

    singular_ratios = []
    numerical_ranks = []

    for p, span in zip(baseline, spans):
        J = ac.jacobian(p) * span[None, :]

        singular = np.linalg.svd(
            J, compute_uv=False
        )

        ratio = float(singular[-1] / singular[0])

        singular_ratios.append(ratio)

        numerical_ranks.append(
            int(np.count_nonzero(singular > singular[0]*1e-8))
        )

    print("Minimum scaled singular-value ratio:", min(singular_ratios))
    print("Median scaled singular-value ratio:", np.median(singular_ratios))
    print("Minimum numerical rank:", min(numerical_ranks), "/31")

    for name, strength in CANDIDATES.items():
        print(f"\n=== {label.upper()} | {name} ===", flush=True)

        parameters = []
        waveform = []
        converged = []
        rmse = []
        objective = []
        evaluations = []

        for i, (beat, bounds) in enumerate(
            zip(windows, initializations), 1
        ):
            p0, lower, upper = bounds

            try:
                p, result = solve(
                    ac, beat, p0, lower, upper, strength
                )

                fitted = ac.waveform(p)

                require(np.isfinite(p).all(), "Nonfinite parameters")
                require(np.isfinite(fitted).all(), "Nonfinite waveform")

                require(
                    (p >= lower-1e-10).all() and
                    (p <= upper+1e-10).all(),
                    "Parameter bounds violated",
                )

                r = ac.residual(p, beat)

                value = float(np.sqrt(
                    np.mean((fitted-beat)**2)
                ) * 1000)

                cost = float(np.dot(r, r))
                ok = bool(result.success)
                nfev = int(result.nfev)

            except Exception as error:
                print(f"FAIL | Case {i}: {error}", flush=True)

                p = np.full(31, np.nan)
                fitted = np.full(288, np.nan)

                value = cost = np.nan
                ok = False
                nfev = -1

            parameters.append(p)
            waveform.append(fitted)
            converged.append(ok)
            rmse.append(value)
            objective.append(cost)
            evaluations.append(nfev)

            if i % 10 == 0 or i == len(windows):
                print(
                    f"{label} | {name} | {i}/{len(windows)}",
                    flush=True,
                )

        path = destination / f"{label}_{name}.npz"

        with path.open("xb") as handle:
            np.savez_compressed(
                handle,
                ecg_id=ids,
                lead=leads,
                beat_index=beats,
                parameters=np.stack(parameters),
                waveform=np.stack(waveform),
                converged=np.asarray(converged),
                rmse_uV=np.asarray(rmse),
                reference_rmse_uV=reference_rmse,
                objective=np.asarray(objective),
                nfev=np.asarray(evaluations),
                span=spans,
                initial=np.stack([
                    bounds[0] for bounds in initializations
                ]),
                singular_ratios=np.asarray(singular_ratios),
                numerical_ranks=np.asarray(numerical_ranks),
                input_sha256=np.asarray(digest(fixture)),
                source_sha256=np.asarray(digest(__file__)),
                solver_sha256=np.asarray(digest(ac.__file__)),
            )

        print("Converged:", sum(converged), "/", len(windows))


def compare(destination):
    results = {}
    eligible = []

    for name in CANDIDATES:
        print(f"\n=== CANDIDATE SCREEN | {name} ===")

        arrays = {}

        for platform in PLATFORMS:
            with np.load(
                destination / f"{platform}_{name}.npz",
                allow_pickle=False,
            ) as z:
                arrays[platform] = {
                    key: z[key] for key in z.files
                }

        convergence = {
            platform: int(data["converged"].sum())
            for platform, data in arrays.items()
        }

        print("Converged per platform:", convergence)

        full_convergence = all(
            data["converged"].all()
            for data in arrays.values()
        )

        pair_results = {}

        max_parameter = 0.0
        max_waveform = 0.0

        for left, right in itertools.combinations(PLATFORMS, 2):
            a, b = arrays[left], arrays[right]

            for key in (
                "ecg_id", "lead", "beat_index",
                "input_sha256", "source_sha256",
                "solver_sha256", "span", "initial",
            ):
                np.testing.assert_array_equal(a[key], b[key])

            valid = a["converged"] & b["converged"]

            if not valid.any():
                full_convergence = False

                pair_results[f"{left}_vs_{right}"] = {
                    "paired_converged": 0
                }

                continue

            delta = (
                a["parameters"][valid] -
                b["parameters"][valid]
            )

            normalized = np.abs(
                delta / a["span"][valid]
            )

            wave = (
                a["waveform"][valid] -
                b["waveform"][valid]
            )

            rms = np.sqrt(
                np.mean(wave**2, axis=-1)
            ) * 1000

            parameter_max = float(normalized.max())
            waveform_max = float(rms.max())

            pair_results[f"{left}_vs_{right}"] = {
                "paired_converged": int(valid.sum()),
                "maximum_normalized_parameter_drift": parameter_max,
                "maximum_waveform_rmse_uV": waveform_max,
                "p95_waveform_rmse_uV": float(np.quantile(rms, .95)),
                "exact_parameter_fraction": float(
                    np.mean(delta == 0)
                ),
            }

            max_parameter = max(max_parameter, parameter_max)
            max_waveform = max(max_waveform, waveform_max)

        degradation = []

        for data in arrays.values():
            valid = data["converged"]

            degradation.extend((
                data["rmse_uV"][valid] -
                data["reference_rmse_uV"][valid]
            ).tolist())

        p95_degradation = (
            float(np.quantile(degradation, .95))
            if degradation else None
        )

        max_degradation = (
            float(max(degradation))
            if degradation else None
        )

        checks = {
            "full_convergence": full_convergence,

            "parameter_stability": max_parameter <=
            SCREEN["maximum_normalized_parameter_drift"],

            "waveform_stability": max_waveform <=
            SCREEN["maximum_paired_waveform_rmse_uV"],

            "p95_fit_quality": p95_degradation is not None and
            p95_degradation <= SCREEN["p95_fit_rmse_degradation_uV"],

            "maximum_fit_quality": max_degradation is not None and
            max_degradation <= SCREEN["maximum_fit_rmse_degradation_uV"],
        }

        passed = all(checks.values())

        if passed:
            eligible.append(name)

        print("Maximum normalized parameter drift:", max_parameter)
        print("Maximum paired waveform RMSE (uV):", max_waveform)
        print("P95 fitting degradation (uV):", p95_degradation)
        print("Maximum fitting degradation (uV):", max_degradation)

        for key, ok in checks.items():
            print("PASS" if ok else "FAIL", "|", key)

        results[name] = {
            "convergence": convergence,
            "pairs": pair_results,
            "p95_fit_rmse_degradation_uV": p95_degradation,
            "maximum_fit_rmse_degradation_uV": max_degradation,
            "checks": checks,
            "eligible_for_confirmation": passed,
        }

    path = destination / "solver_stabilization_screen.json"

    save(path, {
        "screening_criteria": SCREEN,
        "candidates": results,
        "eligible_for_confirmation": eligible,
        "targeted_diagnostic_screen_only": True,
        "production_solver_promoted": False,
    })

    print("\n=== STABILIZATION SCREEN SUMMARY ===")
    print("Eligible candidates:", eligible)
    print("Report:", path)

    if not eligible:
        print("No solver candidate passed all screening criteria.")
    else:
        print("Independent confirmation required before promotion.")


if __name__ == "__main__":
    mode = sys.argv[1]

    if mode == "replay":
        replay(
            Path(sys.argv[2]),
            Path(sys.argv[3]),
            sys.argv[4],
        )
    elif mode == "compare":
        compare(Path(sys.argv[2]))
    else:
        raise ValueError(mode)
