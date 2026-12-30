"""Construct masked beat-aligned temporal representations."""

import argparse
import hashlib
import json
import sys

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from reproducibility.provenance import run

ROOT = Path(__file__).resolve().parents[2]

REG = ROOT / (
    "results/u8d_inventory_v1/"
    "20261229_010507_230280"
)

DOC = ROOT / "experiments/representation/protocols/U9B.md"

NAMES = (
    "previous_rr_s",
    "following_rr_s",
    "delta_rr_s",
    "median_rr_s",
    "log_previous_relative_rr",
    "anchor_position_s"
)


def check(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def temporal(peaks):
    peaks = np.asarray(peaks)

    check(
        peaks.ndim == 1
        and len(peaks) > 0
        and np.issubdtype(peaks.dtype, np.integer)
        and peaks[0] >= 90
        and peaks[-1] <= 3402
        and np.all(np.diff(peaks.astype(np.int64)) > 0),
        "Invalid QRS sequence"
    )

    n = len(peaks)
    t = peaks.astype(np.float64) / 360

    x = np.full((n, len(NAMES)), np.nan)
    x[:, 5] = t

    if n > 1:
        rr = np.diff(peaks.astype(np.int64)) / 360
        median = np.median(rr)

        x[1:, 0] = rr
        x[:-1, 1] = rr
        x[:, 3] = median
        x[1:, 4] = np.log(rr / median)

    if n > 2:
        x[1:-1, 2] = np.diff(rr)

    return x


def verify():
    single = temporal(np.array([360]))

    check(
        np.isnan(single[0, :5]).all()
        and single[0, 5] == 1,
        "Single-beat masking failed"
    )

    x = temporal(np.array([360, 720, 900, 1260]))

    np.testing.assert_allclose(
        x[1:, 0], [1, .5, 1]
    )

    np.testing.assert_allclose(
        x[:-1, 1], [1, .5, 1]
    )

    np.testing.assert_allclose(
        x[1:-1, 2], [-.5, .5]
    )

    check(
        np.isnan(x[0, 0])
        and np.isnan(x[-1, 1]),
        "Boundary mask failure"
    )

    for invalid in (
        [360, 360], [720, 360], [20], [3500]
    ):
        try:
            temporal(np.array(invalid))
        except ValueError:
            continue
        raise ValueError("Invalid anchors accepted")

    print("PASS | RR values, missingness and boundary tests")


def registry():
    summary = json.loads(
        (REG / "summary.json").read_text()
    )

    check(
        digest(REG / "registry.csv")
        == summary["registry_sha256"],
        "Registry hash mismatch"
    )

    frame = pd.read_csv(REG / "registry.csv")

    check(
        pd.api.types.is_bool_dtype(frame.available),
        "Availability flag invalid"
    )

    frame = frame.loc[
        frame.available
        & frame.strat_fold.between(1, 8)
    ].copy()

    frame = frame.sort_values("ecg_id").reset_index(drop=True)

    check(
        len(frame) == 17412
        and frame.ecg_id.is_unique,
        "Unexpected cohort"
    )

    check(
        frame.groupby("patient_id").strat_fold.nunique().max() == 1,
        "Patient leakage"
    )

    check(
        (frame.strat_fold <= 7).sum() == 15239
        and (frame.strat_fold == 8).sum() == 2173,
        "Split mismatch"
    )

    return frame


def evaluate(out):
    verify()
    frame = registry()

    out.mkdir(parents=True, exist_ok=False)

    chunks = []
    anchors = []
    offsets = [0]

    for i, row in enumerate(frame.itertuples(index=False), 1):
        path = ROOT / row.archive

        check(
            digest(path) == row.sha256,
            f"Archive hash mismatch: {row.ecg_id}"
        )

        with np.load(path, allow_pickle=False) as z:
            check(
                int(z["ecg_id"].item()) == int(row.ecg_id)
                and int(z["sampling_hz"].item()) == 360,
                "Identity or sampling mismatch"
            )

            q = z["qrs_samples"]

            check(
                len(q) == int(row.beats),
                "Beat count mismatch"
            )

            x = temporal(q)

            chunks.append(x)
            anchors.append(q.astype(np.int64))
            offsets.append(offsets[-1] + len(q))

        if i % 2000 == 0:
            print(f"Processed {i}/{len(frame)}", flush=True)

    offsets = np.asarray(offsets, dtype=np.int64)
    q = np.concatenate(anchors)
    x = np.concatenate(chunks)

    mask = np.isfinite(x)

    training = np.repeat(
        frame.strat_fold.to_numpy() <= 7,
        np.diff(offsets)
    )

    centers = []
    scales = []
    methods = []

    for j in range(x.shape[1]):
        observed = x[
            training & mask[:, j], j
        ]

        check(len(observed) > 0, "Missing training evidence")

        center = np.median(observed)
        scale = np.ptp(np.quantile(observed, [.25, .75]))
        method = "IQR"

        if scale <= 1e-12:
            scale = np.std(observed)
            method = "STD"

        if scale <= 1e-12:
            scale = 1.0
            method = "constant"

        centers.append(center)
        scales.append(scale)
        methods.append(method)

    centers = np.asarray(centers)
    scales = np.asarray(scales)

    normalized = np.where(
        mask, (x-centers)/scales, 0.0
    ).astype(np.float32)

    check(
        np.isfinite(normalized).all()
        and np.all(normalized[~mask] == 0),
        "Invalid normalized features"
    )

    restored = normalized.astype(float)*scales + centers

    np.testing.assert_allclose(
        restored[mask], x[mask],
        atol=1e-5, rtol=1e-5
    )

    np.testing.assert_array_equal(
        np.diff(offsets),
        frame.beats.to_numpy(dtype=int)
    )

    payload = dict(
        ecg_id=frame.ecg_id.to_numpy(dtype=np.int64),
        patient_id=frame.patient_id.to_numpy(dtype=np.int64),
        fold=frame.strat_fold.to_numpy(dtype=np.int16),
        offsets=offsets,
        qrs_samples=q,
        feature_names=np.asarray(NAMES),
        physical=x,
        observed=mask,
        normalized=normalized,
        center=centers,
        scale=scales,
        scale_method=np.asarray(methods)
    )

    path = out / "timing_features.npz"
    np.savez_compressed(path, **payload)

    with np.load(path, allow_pickle=False) as z:
        for key, value in payload.items():
            np.testing.assert_array_equal(z[key], value)

    rows = []

    for name, selection in (
        ("train", training),
        ("development", ~training)
    ):
        for j, feature in enumerate(NAMES):
            values = x[selection & mask[:, j], j]

            rows.append(dict(
                split=name,
                feature=feature,
                observed=len(values),
                missing=int(selection.sum()-len(values)),
                p01=np.quantile(values, .01),
                median=np.median(values),
                p99=np.quantile(values, .99)
            ))

    stats = pd.DataFrame(rows)
    stats.to_csv(out / "timing_summary.csv", index=False)

    print("=== U9-B | TEMPORAL FEATURES ===")
    print(stats.round(5).to_string(index=False))

    print("Total ECGs:", len(frame))
    print("Total beats:", len(q))
    print("Single-beat ECGs:", int((np.diff(offsets)==1).sum()))
    print("Maximum beats:", int(np.diff(offsets).max()))
    print("SHA256:", digest(path))

    print("PASS | Exact recording offsets")
    print("PASS | Training-only normalization")
    print("PASS | Masked missing intervals")
    print("PASS | Archive round trip")
    print("PASS | No diagnostic labels accessed")
    print("DONE |", out.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    if args.verify:
        verify()
        return

    if args.out is not None:
        evaluate(args.out)
        return

    frame = registry()

    out = (
        ROOT / "results/u9b_timing_v1"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    inputs = [
        DOC,
        REG / "registry.csv",
        REG / "summary.json"
    ]

    inputs += [
        ROOT / path for path in frame.archive
    ]

    record = run(
        ROOT,
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u9b_timing",
            "--out", str(out)
        ],
        inputs=inputs,
        outputs=[out],
        manifest_dir=ROOT / "results/_provenance/u9b",
        seeds=[]
    )

    check(record["status"] == "completed", record["status"])


if __name__ == "__main__":
    main()
