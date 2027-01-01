"""Verify frozen adaptive compression and reconstruction across CPU platforms."""

import hashlib
import itertools
import json
import platform
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

MANIFEST_SHA = (
    "4fbe90f4fad1851d3c51266510e66ec6ca"
    "753984aeb5dcfc2ffacf6a7af75005"
)

POLICIES = tuple(
    f"{name}_{bits}"
    for bits in (8, 10)
    for name in ("uniform", "waveform", "diagnostic", "joint")
)

PLATFORMS = ("macos", "arm64", "amd64")
WAVEFORM_TOLERANCE = 1e-9


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def array_digest(array):
    return sha(
        np.ascontiguousarray(array, dtype="<f8").tobytes()
    )


def save(path, result):
    with path.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


def load_inputs(root, destination):
    manifest_path = root / "manifest.json"

    require(
        digest(manifest_path) == MANIFEST_SHA,
        "Frozen manifest changed",
    )

    records = json.loads(manifest_path.read_text())["records"]

    require(len(records) == 2173, "ECG count")
    require(
        len({r["patient_id"] for r in records}) == 1881,
        "Patient count",
    )

    policy_path = destination / "locked_allocations.csv"
    frame = pd.read_csv(policy_path)

    np.testing.assert_array_equal(frame["field"], np.arange(31))

    policies = {}

    for name in POLICIES:
        values = frame[name].to_numpy()
        budget = int(name.split("_")[-1])

        require(
            np.isin(values, np.arange(4, 17)).all(),
            f"Invalid bit width: {name}",
        )

        widths = values.astype(np.int64)

        require(
            widths.sum() == 31 * budget,
            f"Invalid total budget: {name}",
        )

        if name.startswith("uniform"):
            require((widths == budget).all(), name)

        policies[name] = widths

    return records, policies, digest(policy_path)


def replay(root, destination, label):
    from experiments.representation import (
        adaptive_tensor_compression as adaptive,
        raw_tensor_compression as raw,
        compression_bitpacking as bitpacking,
    )

    started = time.monotonic()

    expected_platform = {
        "macos": ("Darwin", "arm64"),
        "arm64": ("Linux", "aarch64"),
        "amd64": ("Linux", "x86_64"),
    }

    require(
        (platform.system(), platform.machine()) ==
        expected_platform[label],
        "Unexpected execution platform",
    )

    records, allocations, policy_sha = load_inputs(
        root, destination
    )

    sources = {
        "adaptive_codec": digest(adaptive.__file__),
        "raw_codec": digest(raw.__file__),
        "bitpacking": digest(bitpacking.__file__),
        "waveform_decoder": digest(raw.ac.geo.__file__),
        "original_solver": digest(raw.ext.__file__),
    }

    print(f"=== {label.upper()} COMPRESSION REPLAY ===")
    print("Platform:", platform.platform())
    print("NumPy:", np.__version__)
    print("zlib:", zlib.ZLIB_RUNTIME_VERSION)

    adaptive.verify_codec()
    bitpacking.verify_codec()

    print("PASS | Existing codec unit verification")
    print("PASS | Eight locked policies")

    rows = []

    maximum_error = dict.fromkeys(POLICIES, 0.0)
    maximum_waveform_error = dict.fromkeys(POLICIES, 0.0)

    beats = 0

    for i, entry in enumerate(records, 1):
        path = root / "records" / Path(entry["file"]).name

        require(
            digest(path) == entry["sha256"],
            f"Archive changed: {entry['ecg_id']}",
        )

        tensor, baseline = raw.read_tensor(path)

        beats += tensor.shape[1]

        values = raw.raw_parameters(tensor, baseline)
        original_waveform = raw.reconstruct(tensor, baseline)

        require(
            np.isfinite(original_waveform).all(),
            "Nonfinite original reconstruction",
        )

        raw.verify_waveform(tensor, baseline)

        lower = values.min(axis=(0, 1))
        upper = values.max(axis=(0, 1))
        constant = upper == lower

        for name, widths in allocations.items():
            packet = adaptive.encode(values, widths)
            decoded = adaptive.decode(packet)

            require(decoded.shape == values.shape, "Decoded shape")
            require(np.isfinite(decoded).all(), "Decoded finite values")

            # Verify deterministic serialization.
            require(
                adaptive.encode(values, widths) == packet,
                "Nondeterministic packet",
            )

            # Verify lossless entropy transport.
            compressed = zlib.compress(packet, level=6)

            require(
                zlib.decompress(compressed) == packet,
                "Entropy transport failure",
            )

            # Verify the field-specific quantization error bound.
            steps = (
                (upper - lower) /
                (2.0 ** widths - 1)
            )

            error = np.abs(decoded - values)

            rounding_allowance = (
                16 * np.finfo(np.float64).eps *
                (np.abs(values) + np.abs(decoded) + 1)
            )

            require(
                (
                    error <= steps / 2 + rounding_allowance
                ).all(),
                f"Quantization bound exceeded: {name}",
            )

            require(
                np.array_equal(
                    decoded[..., constant],
                    values[..., constant],
                ),
                "Constant field recovery",
            )

            restored, restored_baseline = raw.restore_parameters(
                decoded
            )

            np.testing.assert_array_equal(
                raw.raw_parameters(restored, restored_baseline),
                decoded,
            )

            reconstructed = raw.reconstruct(
                restored, restored_baseline
            )

            require(
                reconstructed.shape == original_waveform.shape,
                "Reconstruction shape",
            )

            require(
                np.isfinite(reconstructed).all(),
                "Nonfinite reconstructed waveform",
            )

            wave_error = reconstructed - original_waveform

            maximum = float(error.max())
            waveform_max = float(np.abs(wave_error).max())
            waveform_rmse = float(np.sqrt(np.mean(wave_error**2)))

            maximum_error[name] = max(
                maximum_error[name], maximum
            )

            maximum_waveform_error[name] = max(
                maximum_waveform_error[name], waveform_max
            )

            rows.append({
                "ecg_id": entry["ecg_id"],
                "policy": name,
                "packet_sha256": sha(packet),
                "decoded_sha256": array_digest(decoded),
                "entropy_sha256": sha(compressed),
                "packet_bytes": len(packet),
                "entropy_bytes": len(compressed),
                "waveform_rmse_mV": waveform_rmse,
                "waveform_max_error_mV": waveform_max,
            })

        if i == 1 or i % 100 == 0 or i == len(records):
            print(f"{label} | {i}/{len(records)}", flush=True)

    require(len(rows) == 17384, "Packet count")
    require(beats == 24626, "Heartbeat inventory")

    csv_path = destination / f"{label}.csv"

    require(not csv_path.exists(), "Existing output protected")

    pd.DataFrame(rows).to_csv(csv_path, index=False)

    _, _, final_policy_sha = load_inputs(root, destination)

    require(final_policy_sha == policy_sha, "Policy changed")

    report = {
        "platform": platform.platform(),
        "numpy": np.__version__,
        "zlib": zlib.ZLIB_RUNTIME_VERSION,
        "source_sha256": digest(__file__),
        "codec_sources": sources,
        "policy_sha256": policy_sha,
        "manifest_sha256": MANIFEST_SHA,
        "output_sha256": digest(csv_path),
        "ecgs": len(records),
        "beats": beats,
        "packets": len(rows),
        "maximum_parameter_error": maximum_error,
        "maximum_waveform_error_mV": maximum_waveform_error,
        "elapsed_seconds": time.monotonic() - started,
        "passed": True,
    }

    save(destination / f"{label}.json", report)

    print("PASS | All 17,384 packets")
    print("PASS | Deterministic serialization")
    print("PASS | Field-specific quantization error bounds")
    print("PASS | Exact constant field recovery")
    print("PASS | Lossless entropy transport")
    print("PASS | Waveform reconstruction")
    print("PASS | Frozen policy integrity")
    print("Elapsed seconds:", report["elapsed_seconds"])


def compare(root, destination):
    _, _, policy_sha = load_inputs(root, destination)

    reports = {}
    frames = {}

    for label in PLATFORMS:
        report = json.loads(
            (destination / f"{label}.json").read_text()
        )

        path = destination / f"{label}.csv"

        require(report["passed"], label)
        require(report["policy_sha256"] == policy_sha, label)
        require(report["source_sha256"] == digest(__file__), label)
        require(report["output_sha256"] == digest(path), label)

        reports[label] = report
        frames[label] = pd.read_csv(path)

    results = {}

    for left, right in itertools.combinations(PLATFORMS, 2):
        print(f"\n=== {left.upper()} VS {right.upper()} ===")

        a, b = frames[left], frames[right]

        require(
            reports[left]["codec_sources"] ==
            reports[right]["codec_sources"],
            "Codec source mismatch",
        )

        for column in (
            "ecg_id",
            "policy",
            "packet_sha256",
            "decoded_sha256",
            "packet_bytes",
        ):
            np.testing.assert_array_equal(a[column], b[column])
            print(f"PASS | Exact {column} agreement")

        errors = {}

        for name in (
            "waveform_rmse_mV",
            "waveform_max_error_mV",
        ):
            error = float(np.abs(a[name] - b[name]).max())

            require(
                error <= WAVEFORM_TOLERANCE,
                f"Waveform metric drift: {name}",
            )

            errors[name] = error
            print(f"PASS | {name}: {error:.12g}")

        entropy_mismatches = int(np.count_nonzero(
            a["entropy_sha256"] != b["entropy_sha256"]
        ))

        print("Entropy-wrapper differences:", entropy_mismatches)

        results[f"{left}_vs_{right}"] = {
            "packet_byte_agreement": True,
            "decoded_byte_agreement": True,
            "waveform_metric_errors": errors,
            "entropy_wrapper_mismatches": entropy_mismatches,
            "packets_compared": len(a),
        }

    report = {
        "platforms": reports,
        "comparisons": results,
        "waveform_metric_tolerance_mV": WAVEFORM_TOLERANCE,
        "passed": True,
    }

    path = destination / "compression_equivalence.json"

    save(path, report)

    print("\n=== FINAL COMPRESSION VERIFICATION ===")
    print("Report:", path)
    print("SHA256:", digest(path))
    print("PASS | 52,152 pairwise packet comparisons")
    print("PASS | Byte-exact encoded packets")
    print("PASS | Byte-exact decoded physical parameters")
    print("PASS | Reconstruction metric equivalence")
    print("PASS | FULL CROSS-PLATFORM CODEC EQUIVALENCE")


if __name__ == "__main__":
    mode = sys.argv[1]
    root = Path(sys.argv[2]).resolve()
    destination = Path(sys.argv[3]).resolve()

    if mode == "replay":
        replay(root, destination, sys.argv[4])
    elif mode == "compare":
        compare(root, destination)
    else:
        raise ValueError(mode)
