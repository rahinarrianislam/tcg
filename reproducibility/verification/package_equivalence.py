"""Verify installed TCG inference against frozen predictions."""

from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import torch

root = Path(sys.argv[1])
work = Path(sys.argv[2])
mode = sys.argv[3]

if mode == "wheel":
    sys.path.insert(0, str(work / "wheel_test"))
    expected = work / "wheel_test/tcg/__init__.py"
else:
    expected = work / "tcg/tcg/__init__.py"

import tcg
from tcg import TCGModel

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

require(
    Path(tcg.__file__).resolve() == expected.resolve(),
    "Incorrect package import",
)

print("PASS | Import location:", tcg.__file__)

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.manual_seed(42)
torch.use_deterministic_algorithms(True)

reference_hash = (
    "a32ecc7731df106ca525c38fce456ebdbe4ce0a3b66812eca926038aa32c3ab3"
)

reference = next(
    (
        p for p in root.rglob("*.npz")
        if p.stat().st_size == 54646362
        and digest(p) == reference_hash
    ),
    None,
)

require(reference is not None, "Frozen reference unavailable")
print("PASS | Original prediction integrity")

manifest = json.loads((root / "manifest.json").read_text())
entries = manifest["records"]

require(len(entries) == 2173, "Cohort size")

paths = []

for entry in entries:
    path = root / "records" / entry["file"]
    require(digest(path) == entry["sha256"], str(path))
    paths.append(path)

print("PASS | All 2173 frozen ECG archives")

model = TCGModel.from_pretrained(root / "model")

require(len(model.codes) == 92, "Vocabulary")
require(len(model._ensemble.members) == 3, "Ensemble")

print("PASS | Model restoration")

start = time.monotonic()

with torch.inference_mode():
    result = model.predict_batch(paths, batch_size=24)

mapping = {
    "ecg_id": "ecg_id",
    "codes": "codes",
    "probabilities": "enhanced",
    "member_probabilities": "members",
    "native_logits": "native_logits",
    "corrections": "corrections",
    "acute": "acute",
}

failures = []
report = {}

with np.load(reference, allow_pickle=False) as frozen:
    for current, original in mapping.items():
        a = np.asarray(result[current])
        b = frozen[original]

        require(a.shape == b.shape, current + " shape")

        exact = (
            a.dtype == b.dtype
            and a.tobytes() == b.tobytes()
        )

        report[current] = {"byte_exact": exact}

        if np.issubdtype(a.dtype, np.number):
            require(np.isfinite(a).all(), current)
            error = float(np.max(np.abs(a - b)))
            report[current]["maximum_error"] = error
            print(current, "| max error:", error, "| exact:", exact)
        else:
            print(current, "| exact:", exact)

        if not exact:
            failures.append(current)

    expected_std = frozen["members"].std(axis=0)

    require(
        np.array_equal(result["ensemble_disagreement"], expected_std),
        "Ensemble disagreement mismatch",
    )

    mismatches = int(np.count_nonzero(
        (result["probabilities"] >= 0.5)
        != (frozen["enhanced"] >= 0.5)
    ))

print("Decision mismatches:", mismatches)
print("Elapsed seconds:", round(time.monotonic() - start, 2))

report["decision_mismatches"] = mismatches
report["reference_sha256"] = reference_hash
report["records"] = len(entries)

out = work / f"{mode}_equivalence.json"
out.write_text(json.dumps(report, indent=2))

require(not failures, f"Numerical differences: {failures}")
require(mismatches == 0, "Decision disagreement")

print("PASS | Exact prediction equivalence")
print("PASS | All 199,916 ensemble probabilities")
print("PASS | All 599,748 member probabilities")
