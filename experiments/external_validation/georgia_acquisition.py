"""Acquire and audit the independent Georgia ECG cohort."""

import re
import time
import urllib.request

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


VERSION = "1.0.3"

BASE = (
    "https://physionet.org/"
    f"files/challenge-2021/{VERSION}/training/georgia/"
)

INDEX = (
    "https://physionet.org/"
    f"content/challenge-2021/{VERSION}/training/georgia/"
)

ROOT = (
    Path.home()
    / "tcg-data/physionet/challenge-2021"
    / VERSION / "training/georgia"
)


def fetch(url, destination):
    """Download one official dataset file with resumable storage."""

    if destination.is_file():
        return

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    temporary = destination.with_suffix(
        destination.suffix + ".partial"
    )

    for attempt in range(4):
        try:
            with urllib.request.urlopen(
                url, timeout=90
            ) as response:
                temporary.write_bytes(response.read())

            if temporary.stat().st_size == 0:
                raise RuntimeError("Empty download.")

            temporary.replace(destination)
            return

        except Exception:
            if attempt == 3:
                raise

            time.sleep(2 ** attempt)


def acquire(item):
    """Validate each recording against its published header."""

    group, name = item

    directory = ROOT / group

    header = directory / f"{name}.hea"
    waveform = directory / f"{name}.mat"

    fetch(
        BASE + f"{group}/{name}.hea",
        header,
    )

    lines = header.read_text().splitlines()
    first = lines[0].split()

    if first[0] != name or int(first[1]) != 12:
        raise ValueError(f"Invalid header: {header}")

    fs = float(first[2])
    samples = int(first[3])

    diagnoses = [
        line.split(":", 1)[1].strip()
        for line in lines
        if (line.lstrip().startswith("#") and line.partition(":")[0].lstrip()[1:].strip().casefold() == "dx" and bool(line.partition(":")[2].strip()))
    ]

    if not diagnoses:
        raise ValueError(f"Missing diagnoses: {header}")

    fetch(
        BASE + f"{group}/{name}.mat",
        waveform,
    )

    signal = loadmat(waveform)["val"]

    assert signal.shape == (12, samples)
    assert np.isfinite(signal).all()

    return {
        "record": name,
        "relative_path": f"{group}/{name}",
        "sampling_hz": fs,
        "samples": samples,
        "diagnoses": diagnoses[0],
    }


def main():
    ROOT.mkdir(parents=True, exist_ok=True)

    print("=== E1 GEORGIA EXTERNAL COHORT ===")
    print("Dataset:", ROOT)

    manifest = ROOT / "verified_manifest.csv"

    if manifest.exists():
        existing = pd.read_csv(manifest)

        if len(existing) == 10344:
            print("Verified manifest already exists.")
            print("DONE |", ROOT)
            return

    inventory = []

    # Enumerate the official directory index before downloading.
    for group in range(1, 12):
        key = f"g{group}"

        with urllib.request.urlopen(
            INDEX + key + "/", timeout=90
        ) as response:
            html = response.read().decode("utf-8")

        names = sorted(set(
            re.findall(r"\b(E\d+)\.hea\b", html)
        ))

        print(key, "recordings:", len(names))

        inventory.extend(
            (key, name) for name in names
        )

    assert len(inventory) == 10344
    assert len({name for _, name in inventory}) == 10344

    print("PASS | Official recording inventory")

    rows = []

    # Use limited concurrency for individual file transfers.
    with ThreadPoolExecutor(max_workers=3) as pool:
        for number, row in enumerate(
            pool.map(acquire, inventory), start=1
        ):
            rows.append(row)

            if number % 100 == 0:
                print(
                    f"Verified {number}/{len(inventory)}",
                    flush=True,
                )

    frame = pd.DataFrame(rows)

    temporary = manifest.with_suffix(".partial")
    frame.to_csv(temporary, index=False)
    temporary.replace(manifest)

    counts = Counter()

    for diagnoses in frame.diagnoses:
        counts.update(
            set(str(diagnoses).split(","))
        )

    codes = pd.DataFrame(
        counts.most_common(),
        columns=["snomed_code", "recordings"],
    )

    codes.to_csv(
        ROOT / "diagnostic_code_inventory.csv",
        index=False,
    )

    print("\n=== SAMPLING RATES ===")
    print(frame.sampling_hz.value_counts().to_string())

    print("\n=== DIAGNOSTIC CODES ===")
    print(codes.to_string(index=False))

    print("Verified recordings:", len(frame))

    # No diagnostic label crosswalk or model fitting is
    # performed until the independent evaluation is defined.
    print("DONE |", ROOT)


if __name__ == "__main__":
    main()
