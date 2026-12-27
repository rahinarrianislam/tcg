"""Load and validate multi-device simulator ECG recordings."""

from pathlib import Path

import numpy as np
import wfdb

ROOT = (
    Path.home()
    / "tcg-data/physionet/ecg-capable-smartwatches/1.0.1"
)

DEVICES = {
    "applewatch_serie9": 512,
    "samsunggalaxy6": 500,
    "fitbitsense2": 250,
    "withingsscanwatch": 300,
    "philips_tc30": 500,
}


def load_record(path):
    """Return calibrated Lead I voltage and acquisition metadata."""

    path = Path(path)
    relative = path.relative_to(ROOT)
    device = relative.parts[0]

    if device not in DEVICES:
        raise ValueError(f"Unknown device: {device}")

    record = str(path.with_suffix(""))
    physical = wfdb.rdrecord(record, physical=True)

    fs = float(physical.fs)

    if fs != DEVICES[device]:
        raise ValueError(f"Sampling frequency mismatch: {path}")

    # Select the corresponding Lead I channel across devices.
    names = [
        str(name).strip().upper().replace(" ", "")
        for name in physical.sig_name
    ]

    candidates = [
        i for i, name in enumerate(names)
        if name in {"I", "LEADI", "ECGI"}
    ]

    if len(candidates) == 1:
        channel = candidates[0]
    elif physical.n_sig == 1 and device != "philips_tc30":
        channel = 0
    else:
        raise ValueError(f"Ambiguous Lead I: {path} | {names}")

    x = physical.p_signal[:, channel].astype(
        np.float64, copy=True
    )

    original_length = len(x)
    missing = np.flatnonzero(~np.isfinite(x))
    trimmed = False

    # Accept only the independently audited Samsung endpoint pattern.
    if device == "samsunggalaxy6" and len(missing):
        digital = wfdb.rdrecord(record, physical=False)

        sentinel = np.flatnonzero(
            digital.d_signal[:, channel] == -32768
        )

        if not (
            len(x) == 15001
            and fs == 500
            and missing.tolist() == [15000]
            and sentinel.tolist() == [15000]
        ):
            raise ValueError(f"Unexpected Samsung missingness: {path}")

        x = x[:-1]
        trimmed = True

    if not np.isfinite(x).all():
        raise ValueError(f"Unresolved nonfinite samples: {path}")

    if device == "samsunggalaxy6" and len(x) != 15000:
        raise ValueError(f"Unexpected Samsung duration: {path}")

    # Convert all physical amplitudes to millivolts.
    unit = str(physical.units[channel]).strip().lower()
    unit = unit.replace("μ", "u").replace("µ", "u")

    factors = {"mv": 1.0, "uv": 0.001, "v": 1000.0}

    if unit not in factors:
        raise ValueError(f"Unknown voltage unit: {unit}")

    x *= factors[unit]

    if not len(x) or np.ptp(x) == 0:
        raise ValueError(f"Empty or constant recording: {path}")

    return {
        "device": device,
        "test": relative.parts[1],
        "condition": str(Path(*relative.parts[1:]).with_suffix("")),
        "signal_mV": x,
        "fs": fs,
        "duration_s": len(x) / fs,
        "original_samples": original_length,
        "samples": len(x),
        "trimmed": trimmed,
        "lead": physical.sig_name[channel],
    }


def inventory():
    """Enumerate device recordings in reproducible order."""

    return sorted(
        path
        for device in DEVICES
        for path in (ROOT / device).rglob("*.hea")
    )
