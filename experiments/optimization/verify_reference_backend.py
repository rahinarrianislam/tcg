"""Verify independent executions of the historical solver within a fixed container backend."""

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


original = Path(sys.argv[1])
destination = Path(sys.argv[2])
image = sys.argv[3]

paths = {
    "original": original,
    "repeat_1": destination / "repeat_1/solver_amd64.npz",
    "repeat_2": destination / "repeat_2/solver_amd64.npz",
}

arrays = {}

for label, path in paths.items():
    with np.load(path, allow_pickle=False) as z:
        arrays[label] = {
            name: z[name]
            for name in z.files
        }

    assert arrays[label]["converged"].shape == (37,)
    assert arrays[label]["converged"].all()

results = {}
passed = True

for left, right in itertools.combinations(paths, 2):
    a, b = arrays[left], arrays[right]

    np.testing.assert_array_equal(
        a["input_sha256"], b["input_sha256"]
    )

    np.testing.assert_array_equal(
        a["solver_sha256"], b["solver_sha256"]
    )

    checks = {}

    print(f"\n=== {left.upper()} VS {right.upper()} ===")

    for name in (
        "parameters", "waveform", "converged", "fallback"
    ):
        equal = (
            a[name].dtype == b[name].dtype
            and a[name].shape == b[name].shape
            and a[name].tobytes() == b[name].tobytes()
        )

        checks[name] = bool(equal)
        passed = passed and equal

        print(
            "PASS" if equal else "FAIL",
            "| Byte-exact", name,
        )

    results[f"{left}_vs_{right}"] = {
        "checks": checks,
        "maximum_parameter_difference": float(
            np.abs(a["parameters"]-b["parameters"]).max()
        ),
        "maximum_waveform_difference_mV": float(
            np.abs(a["waveform"]-b["waveform"]).max()
        ),
    }

report = {
    "reference_platform": "linux/amd64",
    "image_id": image,
    "input_cases": 37,
    "pairwise_case_comparisons": 111,
    "artifacts": {
        name: digest(path)
        for name, path in paths.items()
    },
    "results": results,
    "native_amd64_hardware_confirmed": False,
    "passed": passed,
}

path = destination / "reference_backend_verification.json"

with path.open("x") as handle:
    json.dump(report, handle, indent=2)
    handle.write("\n")

print("\nReport:", path)

if not passed:
    raise RuntimeError("Reference backend repeatability failed")

print("PASS | FIXED REFERENCE BACKEND REPEATABILITY")
