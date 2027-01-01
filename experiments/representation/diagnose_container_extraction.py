"""Localize cross-platform extraction instability through feature interventions and identical-input solver replay."""

import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

PLATFORMS = ("macos", "arm64", "amd64")

GROUPS = (
    "morphology",
    "timing",
    "qrs",
    "atrial",
    "rhythm",
)

LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)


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


def analyze(root, source, destination):
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)

    sys.path.insert(0, str(root / "model"))

    from tcg import TCGModel
    from modeling_tcg import (
        collate,
        measurements,
        read_record,
    )

    cohort = json.loads(
        (source / "cohort.json").read_text()
    )

    ids = [row["ecg_id"] for row in cohort["records"]]

    require(len(ids) == len(set(ids)) == 32, "ECG inventory")

    model = TCGModel.from_pretrained(root / "model")
    ensemble = model._ensemble
    codes = tuple(model.codes)

    features = {}
    tensors = {}
    waveforms = {}
    original = {}

    print("=== FROZEN EXTRACTION ARTIFACTS ===")

    for label in PLATFORMS:
        directory = source / label

        report = json.loads(
            (directory / "report.json").read_text()
        )

        require(report["successful_records"] == 32, label)

        prediction_path = directory / "predictions.npz"

        require(
            digest(prediction_path) == report["predictions_sha256"],
            "Prediction provenance",
        )

        with np.load(prediction_path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ecg_id"], ids)
            np.testing.assert_array_equal(z["codes"], codes)

            original[label] = {
                name: z[name]
                for name in ("enhanced", "members")
            }

        receipts = {
            row["ecg_id"]: row
            for row in report["receipts"]
        }

        features[label] = []
        tensors[label] = {}
        waveforms[label] = {}

        for ecg in ids:
            path = directory / "recovered" / f"tcg12_{ecg}.npz"
            waveform = directory / "waveforms" / f"{ecg}.npz"

            receipt = receipts[ecg]

            require(
                digest(path) == receipt["tensor_sha256"],
                "Tensor provenance",
            )

            require(
                digest(waveform) == receipt["waveform_sha256"],
                "Waveform provenance",
            )

            record = read_record(path, expected_id=ecg)

            features[label].append(
                measurements(record, ensemble.stats)
            )

            tensors[label][ecg] = record

            with np.load(waveform, allow_pickle=False) as z:
                waveforms[label][ecg] = {
                    "filtered": z["filtered"],
                    "fitted": z["fitted"],
                }

        print("PASS |", label, "32 verified ECGs", flush=True)

    def predict(rows):
        blocks = []

        for start in range(0, len(rows), 24):
            batch = collate(rows[start:start+24])

            outputs = [
                member(*batch)[3]
                for member in ensemble.members
            ]

            blocks.append(np.stack(outputs))

        return np.concatenate(blocks, axis=1)

    print("\n=== CANONICAL BACKEND REPLAY ===")

    canonical = {}

    for label in PLATFORMS:
        p = predict(features[label])
        canonical[label] = p

        member_error = float(np.max(np.abs(
            p - original[label]["members"]
        )))

        ensemble_error = float(np.max(np.abs(
            p.mean(axis=0) - original[label]["enhanced"]
        )))

        require(
            max(member_error, ensemble_error) <= 1e-6,
            f"Fixed tensor portability failed: {label}",
        )

        print(
            "PASS |", label,
            "| fixed-input member error:", member_error,
            "| ensemble error:", ensemble_error,
            flush=True,
        )

    results = {}
    candidates = []
    selected = set()

    for left, right in itertools.combinations(PLATFORMS, 2):
        label = f"{left}_vs_{right}"

        print(f"\n=== FEATURE INTERVENTIONS | {label} ===")

        maxima = dict.fromkeys(GROUPS, 0.0)
        missingness = dict.fromkeys(GROUPS, 0)

        for a, b in zip(features[left], features[right]):
            for name, x, y in zip(GROUPS, a, b):

                require(x.shape == y.shape, f"Shape mismatch: {name}")

                missingness[name] += int(np.count_nonzero(
                    np.isfinite(x) != np.isfinite(y)
                ))

                valid = np.isfinite(x) & np.isfinite(y)

                if valid.any():
                    maxima[name] = max(
                        maxima[name],
                        float(np.abs(x[valid] - y[valid]).max()),
                    )

        # Evaluate all 2^5 combinations on the same model backend.
        values = []

        for mask in range(32):
            rows = [
                tuple(
                    b[j] if mask & (1 << j) else a[j]
                    for j in range(5)
                )
                for a, b in zip(features[left], features[right])
            ]

            values.append(predict(rows))

        np.testing.assert_array_equal(values[0], canonical[left])
        np.testing.assert_array_equal(values[31], canonical[right])

        phi = np.zeros((5,) + values[0].shape, dtype=np.float64)

        for j in range(5):
            for mask in range(32):

                if mask & (1 << j):
                    continue

                k = mask.bit_count()

                weight = (
                    math.factorial(k) *
                    math.factorial(4-k) /
                    math.factorial(5)
                )

                phi[j] += weight * (
                    values[mask | (1 << j)] - values[mask]
                )

        difference = values[31] - values[0]

        residual = float(np.max(np.abs(
            phi.sum(axis=0) - difference
        )))

        require(residual <= 1e-12, "Shapley completeness")

        ensemble_delta = difference.mean(axis=0)

        record_i, statement_i = np.unravel_index(
            np.abs(ensemble_delta).argmax(),
            ensemble_delta.shape,
        )

        worst = {
            "ecg_id": ids[record_i],
            "statement": codes[statement_i],
            "left_probability": float(
                values[0][:, record_i, statement_i].mean()
            ),
            "right_probability": float(
                values[31][:, record_i, statement_i].mean()
            ),
            "probability_delta": float(
                ensemble_delta[record_i, statement_i]
            ),
            "contributions": {
                name: float(phi[j, :, record_i, statement_i].mean())
                for j, name in enumerate(GROUPS)
            },
        }

        contribution = {}

        for j, name in enumerate(GROUPS):
            contribution[name] = {
                "maximum_absolute_contribution": float(
                    np.abs(phi[j]).max()
                ),
                "mean_absolute_contribution": float(
                    np.abs(phi[j]).mean()
                ),
                "maximum_input_difference": maxima[name],
                "missingness_differences": missingness[name],
            }

            print(
                name,
                "| maximum contribution:",
                contribution[name]["maximum_absolute_contribution"],
                "| mean contribution:",
                contribution[name]["mean_absolute_contribution"],
                flush=True,
            )

        print("Worst ensemble displacement:", worst)
        print("PASS | Exact Shapley completeness:", residual)

        np.savez_compressed(
            destination / f"{label}_interventions.npz",
            ecg_id=np.asarray(ids),
            codes=np.asarray(codes),
            groups=np.asarray(GROUPS),
            seeds=np.asarray([44, 45, 46]),
            left=values[0],
            right=values[31],
            shapley=phi,
        )

        results[label] = {
            "feature_contributions": contribution,
            "worst_ensemble_displacement": worst,
            "completeness_residual": residual,
            "maximum_member_probability_drift": float(
                np.abs(difference).max()
            ),
            "maximum_ensemble_probability_drift": float(
                np.abs(ensemble_delta).max()
            ),
        }

        pair_cases = []

        for ecg in ids:
            ar = tensors[left][ecg]
            br = tensors[right][ecg]

            np.testing.assert_array_equal(ar[3], br[3])

            parameter_delta = np.abs(
                ar[1] - br[1]
            ).max(axis=1)

            fitted_delta = (
                waveforms[left][ecg]["fitted"] -
                waveforms[right][ecg]["fitted"]
            )

            waveform_rmse = np.sqrt(
                np.mean(fitted_delta**2, axis=-1)
            ) * 1000

            for lead in range(12):
                for beat in range(len(ar[3])):
                    pair_cases.append({
                        "ecg": ecg,
                        "lead": lead,
                        "beat": beat,
                        "waveform": float(waveform_rmse[lead, beat]),
                        "weight": float(parameter_delta[lead, 0, beat]),
                        "midpoint": float(parameter_delta[lead, 1, beat]),
                        "spread": float(parameter_delta[lead, 2, beat]),
                    })

        candidates.extend(pair_cases)

        # Include outliers in each distinct physical coordinate.
        for metric in ("waveform", "weight", "midpoint", "spread"):
            top = sorted(
                pair_cases,
                key=lambda case: case[metric],
                reverse=True,
            )[:6]

            selected.update(
                (c["ecg"], c["lead"], c["beat"])
                for c in top
            )

        # Also include the largest fitting discrepancy from
        # each of the three largest probability-drift recordings.
        drift = np.abs(ensemble_delta).max(axis=1)

        for index in np.argsort(drift)[-3:]:
            ecg = ids[index]

            pool = [
                c for c in pair_cases if c["ecg"] == ecg
            ]

            for metric in ("waveform", "weight", "midpoint"):
                case = max(pool, key=lambda c: c[metric])

                selected.add(
                    (case["ecg"], case["lead"], case["beat"])
                )

    # Add deterministic randomly selected control lead-beats.
    rng = np.random.default_rng(42)

    pool = sorted({
        (c["ecg"], c["lead"], c["beat"])
        for c in candidates
    })

    for index in rng.choice(len(pool), 8, replace=False):
        selected.add(pool[index])

    windows = []
    case_ids = []
    lead_names = []
    beat_indices = []
    modes = []

    for ecg, lead, beat in sorted(selected):
        record = tensors["macos"][ecg]
        peak = int(record[3][beat])

        window = waveforms["macos"][ecg]["filtered"][
            peak-90:peak+198, lead
        ]

        require(window.shape == (288,), "Heartbeat window shape")

        windows.append(window)
        case_ids.append(ecg)
        lead_names.append(LEADS[lead])
        beat_indices.append(beat)

        modes.append(
            "base" if LEADS[lead] in ("II", "V1", "V5") else "A2"
        )

    path = destination / "identical_input_cases.npz"

    np.savez_compressed(
        path,
        windows=np.stack(windows),
        ecg_id=np.asarray(case_ids),
        lead=np.asarray(lead_names),
        beat_index=np.asarray(beat_indices),
        mode=np.asarray(modes),
    )

    save(destination / "localization.json", {
        "extraction_report_sha256": digest(
            source / "extraction_equivalence.json"
        ),
        "comparisons": results,
        "identical_input_sha256": digest(path),
        "solver_cases": len(windows),
        "selection": "Targeted drift outliers and random controls",
    })

    print("\n=== IDENTICAL-INPUT SOLVER FIXTURE ===")
    print("Lead-beat cases:", len(windows))
    print("PASS | Frozen identical heartbeat windows")


def solver_replay(destination, label):
    from experiments.optimization import extraction_compression as ac

    path = destination / "identical_input_cases.npz"

    report = json.loads(
        (destination / "localization.json").read_text()
    )

    require(
        digest(path) == report["identical_input_sha256"],
        "Identical-input fixture changed",
    )

    with np.load(path, allow_pickle=False) as z:
        windows = z["windows"]
        modes = z["mode"]

    parameters = []
    fitted = []
    converged = []
    fallback = []

    print(f"\n=== {label.upper()} IDENTICAL-INPUT SOLVER REPLAY ===")

    for i, (beat, mode) in enumerate(zip(windows, modes), 1):
        try:
            _, result = ac.timed_fit(beat, str(mode))

            used_fallback = (
                mode == "A2" and not result["converged"]
            )

            if used_fallback:
                _, result = ac.timed_fit(beat, "base")

            ok = bool(result["converged"])

            p = np.asarray(result["params"])
            wave = np.asarray(result["fitted_mV"])

            require(p.shape == (31,), "Parameter shape")
            require(wave.shape == (288,), "Waveform shape")

            require(np.isfinite(p).all(), "Nonfinite parameters")
            require(np.isfinite(wave).all(), "Nonfinite waveform")

        except Exception as error:
            print(f"FAIL | Case {i}: {error}", flush=True)

            ok = False
            used_fallback = False
            p = np.full(31, np.nan)
            wave = np.full(288, np.nan)

        parameters.append(p)
        fitted.append(wave)
        converged.append(ok)
        fallback.append(used_fallback)

        if i % 10 == 0 or i == len(windows):
            print(f"{label} | {i}/{len(windows)}", flush=True)

    output = destination / f"solver_{label}.npz"

    with output.open("xb") as handle:
        np.savez_compressed(
            handle,
            parameters=np.stack(parameters),
            waveform=np.stack(fitted),
            converged=np.asarray(converged),
            fallback=np.asarray(fallback),
            input_sha256=np.asarray(digest(path)),
            solver_sha256=np.asarray(digest(ac.__file__)),
        )

    print("Converged:", sum(converged), "/", len(windows))


def compare(destination):
    results = {}

    for left, right in itertools.combinations(PLATFORMS, 2):
        with np.load(
            destination / f"solver_{left}.npz"
        ) as a, np.load(
            destination / f"solver_{right}.npz"
        ) as b:

            require(
                a["input_sha256"] == b["input_sha256"],
                "Different solver inputs",
            )

            require(
                a["solver_sha256"] == b["solver_sha256"],
                "Different solver source",
            )

            valid = a["converged"] & b["converged"]

            p = np.abs(
                a["parameters"][valid] -
                b["parameters"][valid]
            )

            d = (
                a["waveform"][valid] -
                b["waveform"][valid]
            )

            require(valid.any(), "No paired converged fits")

            rms = np.sqrt(np.mean(d**2, axis=-1)) * 1000

            coordinates = p[:, :30].reshape(-1, 5, 3, 2)

            result = {
                "paired_converged": int(valid.sum()),
                "convergence_disagreements": int(np.count_nonzero(
                    a["converged"] != b["converged"]
                )),
                "fallback_disagreements": int(np.count_nonzero(
                    a["fallback"] != b["fallback"]
                )),
                "maximum_weight_difference_mV": float(
                    coordinates[:, :, 0].max()
                ),
                "maximum_midpoint_difference_ms": float(
                    coordinates[:, :, 1].max()
                ),
                "maximum_spread_difference_ms": float(
                    coordinates[:, :, 2].max()
                ),
                "maximum_baseline_difference_mV": float(
                    p[:, 30].max()
                ),
                "waveform_p95_rmse_uV": float(np.quantile(rms, 0.95)),
                "waveform_max_rmse_uV": float(rms.max()),
                "parameter_exact_agreement": float(
                    np.mean(p == 0)
                ),
            }

            label = f"{left}_vs_{right}"
            results[label] = result

            print(f"\n=== {label.upper()} ===")

            for name, value in result.items():
                print(f"{name}: {value}")

    save(destination / "identical_input_solver_diagnostics.json", results)

    print("\nPASS | DIAGNOSTIC CASE EXECUTION COMPLETE")
    print("NOTE | This is not an extraction equivalence acceptance pass")


if __name__ == "__main__":
    mode = sys.argv[1]

    if mode == "analyze":
        analyze(
            Path(sys.argv[2]),
            Path(sys.argv[3]),
            Path(sys.argv[4]),
        )
    elif mode == "solver":
        solver_replay(Path(sys.argv[2]), sys.argv[3])
    elif mode == "compare":
        compare(Path(sys.argv[2]))
    else:
        raise ValueError(mode)
