"""Verify full-cohort reconstruction and independent raw ECG extraction across CPU platforms."""

import hashlib
import itertools
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

MANIFEST_SHA = (
    "4fbe90f4fad1851d3c51266510e66ec6ca"
    "753984aeb5dcfc2ffacf6a7af75005"
)

PLATFORMS = ("macos", "arm64", "amd64")

TOLERANCES = {
    "frozen_waveform_max_mV": 1e-9,
    "preprocessing_max_mV": 1e-9,
    "refit_waveform_p95_rmse_uV": 1.0,
    "refit_waveform_max_rmse_uV": 10.0,
    "refit_median_rmse_delta_uV": 0.1,
    "end_to_end_probability_max": 1e-3,
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def manifest(root):
    path = root / "manifest.json"

    require(digest(path) == MANIFEST_SHA, "Manifest changed")

    records = json.loads(path.read_text())["records"]

    require(len(records) == 2173, "ECG inventory")
    require(
        len({r["patient_id"] for r in records}) == 1881,
        "Patient inventory",
    )

    return records


def prepare(root, destination, data):
    import wfdb

    entries = manifest(root)

    rng = np.random.default_rng(42)

    unique = []
    patients = set()

    for index in rng.permutation(len(entries)):
        row = entries[index]
        patient = row["patient_id"]

        if patient not in patients:
            unique.append(row)
            patients.add(patient)

    unique.sort(
        key=lambda row: (
            len(row["qrs_samples"]), row["ecg_id"]
        )
    )

    selected = []

    for indices in np.array_split(np.arange(len(unique)), 4):
        picks = rng.choice(indices, 8, replace=False)
        selected.extend(unique[i] for i in picks)

    require(
        len({r["patient_id"] for r in selected}) == 32,
        "Pilot patient overlap",
    )

    metadata = pd.read_csv(
        data / "ptbxl_database.csv",
        usecols=[
            "ecg_id", "patient_id",
            "strat_fold", "filename_hr",
        ],
    ).set_index("ecg_id")

    input_root = destination / "input"
    input_root.mkdir()

    files = {}
    rows = []

    for entry in selected:
        i = entry["ecg_id"]
        row = metadata.loc[i]

        require(int(row.strat_fold) == 8, "Nondevelopment ECG")
        require(
            int(row.patient_id) == entry["patient_id"],
            "Patient identity mismatch",
        )

        relative = Path(row.filename_hr)

        base = (data / relative).resolve()
        base.relative_to(data.resolve())

        header = wfdb.rdheader(str(base))

        sources = {base.with_suffix(".hea")}

        for name in set(header.file_name):
            path = (base.parent / name).resolve()
            path.relative_to(data.resolve())
            sources.add(path)

        for source in sorted(sources):
            name = source.relative_to(data.resolve())
            target = input_root / name

            target.parent.mkdir(parents=True, exist_ok=True)

            if not target.exists():
                shutil.copyfile(source, target)

            expected = digest(source)

            require(digest(target) == expected, "Source copy mismatch")
            files[str(name)] = expected

        rows.append({
            "ecg_id": i,
            "patient_id": entry["patient_id"],
            "strat_fold": 8,
            "filename_hr": str(relative),
            "role": "recovery",
            "original_beat_count": len(entry["qrs_samples"]),
        })

    save_json(destination / "cohort.json", {
        "manifest_sha256": MANIFEST_SHA,
        "files": files,
        "records": rows,
        "seed": 42,
        "selection": "Eight unique patients per beat-count quartile",
        "tolerances": TOLERANCES,
    })

    print("PASS | 32 unique development patients")
    print("PASS | Four beat-count strata")
    print("PASS | Frozen raw ECG inputs")
    print("PASS | No held-out recording access")


def check_inputs(root, destination):
    entries = manifest(root)

    cohort = json.loads(
        (destination / "cohort.json").read_text()
    )

    require(
        cohort["manifest_sha256"] == MANIFEST_SHA,
        "Cohort provenance",
    )

    require(cohort["tolerances"] == TOLERANCES, "Tolerance change")
    require(len(cohort["records"]) == 32, "Pilot size")

    for name, expected in cohort["files"].items():
        require(
            digest(destination / "input" / name) == expected,
            f"Raw recording changed: {name}",
        )

    return entries, cohort


def replay(root, destination, label):
    from experiments.representation import (
        u8b_recovery as recovery,
        hyp_twelve_lead as h5,
        raw_tensor_compression as raw,
    )

    import torch

    started = time.monotonic()

    expected = {
        "macos": ("Darwin", "arm64"),
        "arm64": ("Linux", "aarch64"),
        "amd64": ("Linux", "x86_64"),
    }

    require(
        (platform.system(), platform.machine()) == expected[label],
        "Unexpected execution platform",
    )

    entries, cohort = check_inputs(root, destination)

    output = destination / label
    output.mkdir()

    (output / "recovered").mkdir()
    (output / "waveforms").mkdir()

    sources = {
        name: digest(module.__file__)
        for name, module in {
            "recovery": recovery,
            "preprocessing": h5,
            "solver": h5.ac,
            "decoder": raw.ac.geo,
            "reconstruction": raw,
        }.items()
    }

    print(f"=== {label.upper()} FULL FROZEN RECONSTRUCTION ===")

    frozen_path = output / "frozen_waveforms.npy"

    frozen = np.lib.format.open_memmap(
        frozen_path,
        mode="w+",
        dtype=np.float64,
        shape=(24626, 12, 288),
    )

    offset = 0

    for i, entry in enumerate(entries, 1):
        path = root / "records" / Path(entry["file"]).name

        require(
            digest(path) == entry["sha256"],
            f"Frozen archive changed: {entry['ecg_id']}",
        )

        tensor, baseline = raw.read_tensor(path)
        waveform = raw.reconstruct(tensor, baseline)

        require(np.isfinite(waveform).all(), "Nonfinite waveform")

        n = tensor.shape[1]

        require(
            n == len(entry["qrs_samples"]),
            "Frozen beat alignment",
        )

        frozen[offset:offset+n] = waveform.transpose(1, 0, 2)
        offset += n

        if i % 250 == 0 or i == len(entries):
            print(f"Frozen reconstruction | {i}/2173", flush=True)

    require(offset == 24626, "Full reconstruction inventory")

    frozen.flush()
    del frozen

    print("PASS | All 85,107,456 frozen voltage coordinates")

    print(f"\n=== {label.upper()} INDEPENDENT RAW EXTRACTION ===")

    recovery.DATA = destination / "input"
    h5.ac.model.DATA = destination / "input"

    recovery.self_test()

    receipts = []
    successful = []

    for i, row in enumerate(cohort["records"], 1):
        ecg = row["ecg_id"]

        filtered = h5.read_record(row["filename_hr"])

        result = recovery.extract((dict(row), output))

        receipt = {
            "ecg_id": ecg,
            "status": result["status"],
            "error": result.get("error", ""),
            "completed_fits": int(result.get("completed_fits", 0)),
            "fallbacks": int(result.get("fallbacks", 0)),
            "seconds": float(result["seconds"]),
        }

        if result["status"] == "success":
            path = output / "recovered" / f"tcg12_{ecg}.npz"

            tensor, baseline = raw.read_tensor(path)
            waveform = raw.reconstruct(tensor, baseline)

            artifact = output / "waveforms" / f"{ecg}.npz"

            np.savez_compressed(
                artifact,
                filtered=filtered,
                fitted=waveform,
            )

            receipt["tensor_sha256"] = digest(path)
            receipt["waveform_sha256"] = digest(artifact)

            successful.append(path)

        receipts.append(receipt)

        print(
            f"{label} | {i}/32 | ECG {ecg} | "
            f"{receipt['status']} | "
            f"{receipt['seconds']:.2f}s",
            flush=True,
        )

        if receipt["status"] != "success":
            print(receipt["error"], flush=True)

    check_inputs(root, destination)

    report = {
        "platform": platform.platform(),
        "source_sha256": digest(__file__),
        "sources": sources,
        "cohort_sha256": digest(destination / "cohort.json"),
        "frozen_waveform_sha256": digest(frozen_path),
        "receipts": receipts,
        "successful_records": len(successful),
        "elapsed_seconds": time.monotonic() - started,
    }

    save_json(output / "extraction_report.json", report)

    print("PASS | Extraction checkpoint saved", flush=True)
    print("Successful raw ECGs:", len(successful), "/32", flush=True)


def finalize(root, destination, label):
    import torch

    _, cohort = check_inputs(root, destination)

    output = destination / label
    checkpoint = output / "extraction_report.json"

    if not checkpoint.exists():
        require(label == "macos", "Missing extraction checkpoint")

        print(
            "Recovering completed native extraction artifacts",
            flush=True,
        )

        repo = Path(__file__).resolve().parents[2]

        source_paths = {
            "recovery": "experiments/representation/u8b_recovery.py",
            "preprocessing": "experiments/representation/hyp_twelve_lead.py",
            "solver": "experiments/optimization/extraction_compression.py",
            "decoder": "experiments/representation/ac14_geometry.py",
            "reconstruction": "experiments/representation/raw_tensor_compression.py",
        }

        receipts = []

        for row in cohort["records"]:
            ecg = row["ecg_id"]

            path = output / "recovered" / f"tcg12_{ecg}.npz"
            waveform = output / "waveforms" / f"{ecg}.npz"

            require(path.is_file(), f"Missing tensor: {ecg}")
            require(waveform.is_file(), f"Missing waveform: {ecg}")

            with np.load(path, allow_pickle=False) as z:
                require(int(z["ecg_id"]) == ecg, "ECG identity")
                require(z["converged"].all(), "Fit convergence")
                require(np.isfinite(z["tensor"]).all(), "Fit finiteness")

                n = len(z["qrs_samples"])

                require(z["tensor"].shape == (12, 10, 3, n), "Tensor shape")
                require(z["baseline_mV"].shape == (12, n), "Baseline shape")

                fits = int(z["converged"].sum())
                fallbacks = int(z["fallback"].sum())

            with np.load(waveform, allow_pickle=False) as z:
                require(z["fitted"].shape == (12, n, 288), "Waveform shape")
                require(np.isfinite(z["fitted"]).all(), "Waveform finiteness")
                require(np.isfinite(z["filtered"]).all(), "Filtered finiteness")

            receipts.append({
                "ecg_id": ecg,
                "status": "success",
                "completed_fits": fits,
                "fallbacks": fallbacks,
                "tensor_sha256": digest(path),
                "waveform_sha256": digest(waveform),
            })

        frozen_path = output / "frozen_waveforms.npy"

        wave = np.load(frozen_path, mmap_mode="r")

        require(wave.shape == (24626, 12, 288), "Frozen waveform inventory")

        for start in range(0, len(wave), 128):
            require(
                np.isfinite(wave[start:start+128]).all(),
                "Frozen waveform finiteness",
            )

        del wave

        report = {
            "platform": platform.platform(),
            "source_sha256": digest(__file__),
            "original_verifier_sha256": digest(
                destination / "original_verifier.py"
            ),
            "sources": {
                name: digest(repo / path)
                for name, path in source_paths.items()
            },
            "cohort_sha256": digest(destination / "cohort.json"),
            "frozen_waveform_sha256": digest(frozen_path),
            "receipts": receipts,
            "successful_records": len(receipts),
            "recovered_from_completed_artifacts": True,
            "elapsed_seconds": None,
        }

        save_json(checkpoint, report)

        print("PASS | Recovered all 32 native fitted ECGs", flush=True)

    report = json.loads(checkpoint.read_text())

    require(
        report["source_sha256"] == digest(__file__),
        "Verifier integrity",
    )

    require(
        report["cohort_sha256"] == digest(destination / "cohort.json"),
        "Cohort integrity",
    )

    require(
        report["frozen_waveform_sha256"] ==
        digest(output / "frozen_waveforms.npy"),
        "Frozen waveform integrity",
    )

    paths = []
    ids = []

    for receipt in report["receipts"]:
        if receipt["status"] != "success":
            continue

        ecg = receipt["ecg_id"]

        tensor = output / "recovered" / f"tcg12_{ecg}.npz"
        waveform = output / "waveforms" / f"{ecg}.npz"

        require(
            digest(tensor) == receipt["tensor_sha256"],
            "Recovered tensor integrity",
        )

        require(
            digest(waveform) == receipt["waveform_sha256"],
            "Recovered waveform integrity",
        )

        paths.append(tensor)
        ids.append(ecg)

    require(len(paths) > 0, "No successful raw extraction")

    print("=== STANDALONE TRANSFORMER INFERENCE ===", flush=True)

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)

    sys.path.insert(0, str(root / "model"))

    from tcg import TCGModel

    print("Initializing pretrained model", flush=True)

    model = TCGModel.from_pretrained(root / "model")

    print("PASS | Model initialization", flush=True)

    result = model.predict_batch(paths, batch_size=24)

    np.testing.assert_array_equal(result["ecg_id"], ids)

    predictions = output / "predictions.npz"

    with predictions.open("xb") as handle:
        np.savez_compressed(
            handle,
            ecg_id=result["ecg_id"],
            codes=np.asarray(result["codes"]),
            enhanced=result["probabilities"],
            members=result["member_probabilities"],
        )

    report["predictions_sha256"] = digest(predictions)

    save_json(output / "report.json", report)

    print(f"PASS | Inference on {len(paths)} newly extracted ECGs", flush=True)
    print("PASS | Final platform report", flush=True)


def compare(root, destination):
    _, cohort = check_inputs(root, destination)

    reports = {
        label: json.loads(
            (destination / label / "report.json").read_text()
        )
        for label in PLATFORMS
    }

    results = {}
    overall_pass = True

    for label, report in reports.items():
        require(report["source_sha256"] == digest(__file__), label)

        require(
            digest(destination / label / "frozen_waveforms.npy") ==
            report["frozen_waveform_sha256"],
            "Frozen waveform archive changed",
        )

        require(
            digest(destination / label / "predictions.npz") ==
            report["predictions_sha256"],
            "Prediction archive changed",
        )

    for left, right in itertools.combinations(PLATFORMS, 2):
        print(f"\n=== {left.upper()} VS {right.upper()} ===")

        require(
            reports[left]["sources"] == reports[right]["sources"],
            "Extraction source mismatch",
        )

        a_dir = destination / left
        b_dir = destination / right

        a = np.load(a_dir / "frozen_waveforms.npy", mmap_mode="r")
        b = np.load(b_dir / "frozen_waveforms.npy", mmap_mode="r")

        require(a.shape == b.shape == (24626, 12, 288), "Waveform shape")

        frozen_max = 0.0
        frozen_squared = 0.0

        for start in range(0, len(a), 128):
            error = np.abs(a[start:start+128] - b[start:start+128])

            frozen_max = max(frozen_max, float(error.max()))
            frozen_squared += float(np.sum(error**2))

        frozen_rmse = (frozen_squared / a.size) ** 0.5

        print("Frozen waveform maximum error (mV):", frozen_max)
        print("Frozen waveform RMSE (mV):", frozen_rmse)

        del a, b

        maxima = np.zeros(3)
        baseline_max = 0.0
        filtered_max = 0.0

        wave_rms = []
        residual_deltas = []
        missing = []
        anchor_mismatch = []
        fallback_mismatches = 0

        for row in cohort["records"]:
            ecg = row["ecg_id"]

            ap = a_dir / "recovered" / f"tcg12_{ecg}.npz"
            bp = b_dir / "recovered" / f"tcg12_{ecg}.npz"

            if not ap.exists() or not bp.exists():
                missing.append(ecg)
                continue

            with np.load(ap, allow_pickle=False) as x, \
                 np.load(bp, allow_pickle=False) as y:

                require(
                    x["converged"].all() and y["converged"].all(),
                    "Nonconverged extraction",
                )

                if not np.array_equal(
                    x["qrs_samples"], y["qrs_samples"]
                ):
                    anchor_mismatch.append(ecg)
                    continue

                delta = np.abs(x["tensor"] - y["tensor"])

                maxima = np.maximum(
                    maxima,
                    delta.max(axis=(0, 1, 3)),
                )

                baseline_max = max(
                    baseline_max,
                    float(np.abs(
                        x["baseline_mV"] - y["baseline_mV"]
                    ).max()),
                )

                fallback_mismatches += int(np.count_nonzero(
                    x["fallback"] != y["fallback"]
                ))

                residual_deltas.extend(
                    np.abs(
                        x["rmse_mV"] - y["rmse_mV"]
                    ).ravel() * 1000
                )

            with np.load(
                a_dir / "waveforms" / f"{ecg}.npz"
            ) as x, np.load(
                b_dir / "waveforms" / f"{ecg}.npz"
            ) as y:

                filtered_max = max(
                    filtered_max,
                    float(np.abs(
                        x["filtered"] - y["filtered"]
                    ).max()),
                )

                difference = x["fitted"] - y["fitted"]

                wave_rms.extend(
                    np.sqrt(
                        np.mean(difference**2, axis=-1)
                    ).ravel() * 1000
                )

        waveform_p95 = (
            float(np.quantile(wave_rms, 0.95))
            if wave_rms else None
        )

        waveform_max = float(max(wave_rms)) if wave_rms else None

        residual_median = (
            float(np.median(residual_deltas))
            if residual_deltas else None
        )

        with np.load(a_dir / "predictions.npz") as a, \
             np.load(b_dir / "predictions.npz") as b:

            aligned = np.array_equal(a["ecg_id"], b["ecg_id"])

            probability_max = None
            decision_mismatches = None

            if aligned:
                np.testing.assert_array_equal(a["codes"], b["codes"])

                probability_max = max(
                    float(np.abs(a[name] - b[name]).max())
                    for name in ("members", "enhanced")
                )

                decision_mismatches = sum(
                    int(np.count_nonzero(
                        (a[name] >= 0.5) != (b[name] >= 0.5)
                    ))
                    for name in ("members", "enhanced")
                )

        checks = {
            "frozen_waveform": frozen_max <=
            TOLERANCES["frozen_waveform_max_mV"],

            "complete_raw_extraction": not missing,

            "exact_qrs_anchors": not anchor_mismatch,

            "exact_solver_fallback_history": fallback_mismatches == 0,

            "preprocessing": filtered_max <=
            TOLERANCES["preprocessing_max_mV"],

            "refit_waveform_p95": waveform_p95 is not None and
            waveform_p95 <= TOLERANCES["refit_waveform_p95_rmse_uV"],

            "refit_waveform_maximum": waveform_max is not None and
            waveform_max <= TOLERANCES["refit_waveform_max_rmse_uV"],

            "refit_rmse_agreement": residual_median is not None and
            residual_median <=
            TOLERANCES["refit_median_rmse_delta_uV"],

            "end_to_end_probability": probability_max is not None and
            probability_max <= TOLERANCES["end_to_end_probability_max"],

            "end_to_end_decisions": decision_mismatches == 0,
        }

        for name, passed in checks.items():
            print("PASS" if passed else "FAIL", "|", name)

        print("Refit waveform p95 RMSE (uV):", waveform_p95)
        print("Refit waveform maximum RMSE (uV):", waveform_max)
        print("Median fitting RMSE delta (uV):", residual_median)
        print("Maximum parameter differences:", maxima.tolist())
        print("End-to-end probability error:", probability_max)
        print("Decision mismatches:", decision_mismatches)

        passed = all(checks.values())
        overall_pass = overall_pass and passed

        results[f"{left}_vs_{right}"] = {
            "checks": checks,
            "frozen_waveform_max_mV": frozen_max,
            "frozen_waveform_rmse_mV": frozen_rmse,
            "preprocessing_max_mV": filtered_max,
            "refit_waveform_p95_rmse_uV": waveform_p95,
            "refit_waveform_max_rmse_uV": waveform_max,
            "refit_median_rmse_delta_uV": residual_median,
            "maximum_parameter_differences": {
                "weight_mV": float(maxima[0]),
                "midpoint_ms": float(maxima[1]),
                "spread_ms": float(maxima[2]),
                "baseline_mV": baseline_max,
            },
            "missing_records": missing,
            "qrs_anchor_mismatches": anchor_mismatch,
            "fallback_mismatches": fallback_mismatches,
            "probability_max": probability_max,
            "decision_mismatches": decision_mismatches,
            "passed": passed,
        }

    path = destination / "extraction_equivalence.json"

    save_json(path, {
        "tolerances": TOLERANCES,
        "platforms": reports,
        "comparisons": results,
        "passed": overall_pass,
    })

    print("\nReport:", path)

    require(overall_pass, "Extraction portability acceptance failed")

    print("PASS | FULL RECONSTRUCTION AND RAW EXTRACTION EQUIVALENCE")


if __name__ == "__main__":
    mode = sys.argv[1]
    root = Path(sys.argv[2]).resolve()
    destination = Path(sys.argv[3]).resolve()

    if mode == "prepare":
        prepare(root, destination, Path(sys.argv[4]).resolve())
    elif mode == "replay":
        replay(root, destination, sys.argv[4])
    elif mode == "finalize":
        finalize(root, destination, sys.argv[4])
    elif mode == "compare":
        compare(root, destination)
    else:
        raise ValueError(mode)
