"""Audit Georgia ECG recordings before independent validation."""

from collections import Counter
from datetime import datetime
from pathlib import Path
from scipy.io import loadmat
import fcntl
import time
import numpy as np
import pandas as pd

from experiments.external_validation.georgia_acquisition import ROOT as DATA

ROOT = Path("results/georgia_readiness_v1")
ROOT.mkdir(parents=True, exist_ok=True)

lock = (ROOT / ".lock").open("a")
fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

OUT = ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
OUT.mkdir()

manifest = DATA / "verified_manifest.csv"

print("=== GEORGIA EXTERNAL VALIDATION READINESS ===")
print("Dataset:", DATA)
print("Output:", OUT)

# Wait for the acquisition module's atomic manifest creation.
deadline = time.monotonic() + 12 * 3600

while not manifest.exists():
    if time.monotonic() > deadline:
        raise TimeoutError("Acquisition manifest unavailable")

    print("Waiting for acquisition completion...", flush=True)
    time.sleep(120)

table = pd.read_csv(manifest, dtype={"diagnoses": str})

assert len(table) == 10344
assert table.diagnoses.notna().all()

headers = sorted(DATA.rglob("E*.hea"))
assert len(headers) == 10344
assert len({h.stem for h in headers}) == len(headers)

expected = {
    "I", "II", "III", "AVR", "AVL", "AVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
}

rows = []
failures = []
codes = Counter()

for i, header in enumerate(headers, 1):
    try:
        lines = header.read_text().splitlines()
        first = lines[0].split()

        count = int(first[1])
        fs = float(first[2].split("/")[0])
        samples = int(first[3])

        leads = [
            line.split()[-1].upper()
            for line in lines[1:count + 1]
        ]

        if count != 12 or set(leads) != expected:
            raise ValueError("Unexpected lead configuration")

        signal = loadmat(
            header.with_suffix(".mat"),
            variable_names=["val"],
        )["val"]

        if signal.shape != (count, samples):
            raise ValueError(f"Unexpected shape {signal.shape}")

        if not np.isfinite(signal).all():
            raise ValueError("Nonfinite waveform")

        # Identify constant channels without silently excluding records.
        flat = int(np.sum(
            np.ptp(signal.astype(float), axis=1) == 0
        ))

        dx = [
            line.split(":", 1)[1].strip()
            for line in lines
            if (line.lstrip().startswith("#") and line.partition(":")[0].lstrip()[1:].strip().casefold() == "dx" and bool(line.partition(":")[2].strip()))
        ]

        if len(dx) != 1 or not dx[0]:
            raise ValueError("Missing diagnostic codes")

        diagnoses = {
            v.strip() for v in dx[0].split(",")
            if v.strip()
        }

        codes.update(diagnoses)

        rows.append({
            "record": header.stem,
            "sampling_hz": fs,
            "samples": samples,
            "duration_seconds": samples / fs,
            "flat_channels": flat,
            "lead_order": ",".join(leads),
            "diagnosis_count": len(diagnoses),
            "diagnoses": ",".join(sorted(diagnoses)),
        })

    except Exception as exc:
        failures.append({
            "record": header.stem,
            "error": str(exc),
        })

    if i % 500 == 0:
        print(f"Verified {i}/{len(headers)}", flush=True)

frame = pd.DataFrame(rows)

inventory = pd.DataFrame(
    codes.most_common(),
    columns=["snomed_code", "recordings"],
)

frame.to_csv(OUT / "recordings.csv", index=False)
inventory.to_csv(OUT / "diagnostic_inventory.csv", index=False)

pd.DataFrame(
    failures, columns=["record", "error"]
).to_csv(OUT / "failures.csv", index=False)

print("\n=== DATASET SUMMARY ===")
print("Recordings:", len(frame))
print("Failures:", len(failures))
print("Distinct diagnostic codes:", len(codes))

if len(frame):
    print("Flat-channel recordings:", (frame.flat_channels > 0).sum())

    print("\n=== SAMPLING RATES ===")
    print(frame.sampling_hz.value_counts().to_string())

    print("\n=== LEAD CONFIGURATIONS ===")
    print(frame.lead_order.value_counts().to_string())

    print("\n=== RECORDING DURATIONS ===")
    print(frame.duration_seconds.describe().to_string())

    print("\n=== DIAGNOSTIC INVENTORY ===")
    print(inventory.head(60).to_string(index=False))

if failures:
    print(pd.DataFrame(failures).head(10).to_string(index=False))
    raise RuntimeError("Georgia integrity audit incomplete")

(OUT / "DONE.txt").write_text("Integrity audit completed\n")

print("Original data unchanged.")
print("No diagnostic mapping assumed.")
print("DONE |", OUT)
