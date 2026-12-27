"""W3-R: isolate simulator high-rate QRS detection errors."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from wfdb.processing import XQRS, xqrs_detect
from experiments.wearable import w3_device_benchmark as w3

ROOT = Path("results/w3_rate_detection_v1")

SOURCE = Path(
    "results/w3_device_benchmark_v1/"
    "20261227_023417_603916/recordings.csv"
)

VARIANTS = {
    "original": {},
    "hr_max_360": {"hr_max": 360},
    "refractory_150ms": {"ref_period": 0.15},
    "combined": {
        "hr_max": 360,
        "ref_period": 0.15,
    },
}


def record_metrics(peaks, rate, fs):
    peaks = np.asarray(peaks, dtype=int)

    assert peaks.ndim == 1
    assert (np.diff(peaks) > 0).all()

    rr = np.diff(peaks) / fs

    bpm = 60 / np.median(rr) if len(rr) else np.nan

    mean_bpm = 60 / np.mean(rr) if len(rr) else np.nan

    regular = (
        np.mean(np.abs(rr / (60 / rate) - 1) <= 0.1)
        if len(rr) else 0.
    )

    return {
        "peaks": len(peaks),
        "bpm": bpm,
        "mean_interval_bpm": mean_bpm,
        "absolute_error": abs(bpm - rate),
        "within_5": bool(
            np.isfinite(bpm) and abs(bpm - rate) <= 5
        ),
        "rr_within_10pct": regular,
    }


def main():
    start = datetime.now()

    out = ROOT / start.strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)

    old = pd.read_csv(SOURCE)
    old = old[old["test"] == "freq_test"].copy()

    assert len(old) == 375

    keys = ["device", "condition"]
    assert not old.duplicated(keys).any()

    print("=== W3-R RATE DETECTION ABLATION ===")
    print("Default configuration:", vars(XQRS.Conf()))

    rows = []
    files = w3.inventory()

    assert len(files) == 900

    # Simulator settings are used only for evaluation.
    # No expected heart rate is passed to the detector.
    for path in files:
        record = w3.load_record(path)

        if record["test"] != "freq_test":
            continue

        _, _, rate, _, _ = w3.describe_condition(
            record["condition"]
        )

        assert np.isfinite(rate) and rate > 0

        signal = w3.preprocess(
            record["signal_mV"],
            record["fs"],
        )

        for name, config in VARIANTS.items():
            conf = (
                XQRS.Conf(**config)
                if config else None
            )

            peaks = xqrs_detect(
                sig=signal,
                fs=w3.FS,
                conf=conf,
                verbose=False,
            )

            rows.append({
                "device": record["device"],
                "condition": record["condition"],
                "expected_bpm": rate,
                "variant": name,
                **record_metrics(peaks, rate, w3.FS),
            })

    data = pd.DataFrame(rows)

    assert len(data) == 375 * len(VARIANTS)
    assert not data.duplicated(keys + ["variant"]).any()

    data.to_csv(out / "recordings.csv", index=False)

    # Reproduce the original W3 detector before comparisons.
    baseline = data[data.variant == "original"]

    joined = old.merge(
        baseline,
        on=keys,
        validate="one_to_one",
    )

    assert len(joined) == 375

    np.testing.assert_array_equal(
        joined.expected_bpm_x,
        joined.expected_bpm_y,
    )

    np.testing.assert_array_equal(
        joined.detected_peaks,
        joined.peaks,
    )

    np.testing.assert_allclose(
        joined.detected_bpm,
        joined.bpm,
        rtol=1e-8,
        atol=1e-8,
        equal_nan=True,
    )

    print("PASS | Original W3 detector reproduced")

    summary = data.groupby(
        ["variant", "expected_bpm"]
    ).agg(
        recordings=("bpm", "size"),
        valid=("bpm", "count"),
        detected_median=("bpm", "median"),
        within_5=("within_5", "sum"),
        median_abs_error=("absolute_error", "median"),
        median_rr_agreement=("rr_within_10pct", "median"),
    ).reset_index()

    print("\n=== ACCURATE RECORDINGS BY SIMULATOR RATE ===")

    print(summary.pivot(
        index="expected_bpm",
        columns="variant",
        values="within_5",
    ).to_string())

    print("\n=== 300 BPM DETECTION ===")

    print(
        data[data.expected_bpm == 300]
        .groupby(["variant", "device"])
        .agg(
            bpm=("bpm", "median"),
            within_5=("within_5", "sum"),
            rr_agreement=("rr_within_10pct", "median"),
        )
        .round(3)
        .to_string()
    )

    print("\n=== OVERALL RATE PERFORMANCE ===")

    print(data.groupby("variant").agg(
        accurate=("within_5", "sum"),
        total=("within_5", "size"),
        median_error=("absolute_error", "median"),
    ).round(4).to_string())

    summary.to_csv(out / "summary.csv", index=False)

    print(
        "Elapsed seconds:",
        (datetime.now() - start).total_seconds()
    )

    print("PASS | No waveform fits or original recordings changed")
    print("DONE |", out)


if __name__ == "__main__":
    main()
