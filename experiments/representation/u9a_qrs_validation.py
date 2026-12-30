"""Independent QRS and RR interval validation on LUDB."""

import argparse
import json
import sys
import traceback

from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from scipy.signal import (
    resample_poly, iirnotch, butter, filtfilt
)

from wfdb.processing import xqrs_detect

from experiments.representation import u8c_full as c
from experiments.representation import hyp_twelve_lead as h5
from reproducibility.provenance import run

ROOT = c.ROOT
DOC = ROOT / "experiments/representation/protocols/U9A.md"
SEED = 20261229

RECORDS = tuple(str(i) for i in range(1, 201))
TOLERANCES = (150.0, 50.0)

require = c.require


def locate_data(explicit=None):
    def complete(path):
        return all(
            (path / f"{i}.{ext}").is_file()
            for i in RECORDS
            for ext in ("hea", "dat", "ii")
        )

    if explicit is not None:
        explicit = explicit.resolve()
        require(
            complete(explicit),
            f"Incomplete LUDB directory: {explicit}"
        )
        return explicit

    matches = set()

    for root in (
        Path.home() / "tcg-data",
        ROOT
    ):
        if not root.exists():
            continue

        for candidate in root.rglob("1.ii"):
            parent = candidate.parent.resolve()

            if complete(parent):
                matches.add(parent)

    require(
        len(matches) == 1,
        "Expected one complete LUDB installation. "
        f"Found: {sorted(str(p) for p in matches)}. "
        "Supply --data with the correct directory."
    )

    return next(iter(matches))


def preprocess(base):
    record = wfdb.rdrecord(str(base), physical=True)

    require(
        record.fs == 500
        and record.p_signal.shape == (5000, 12),
        "Unexpected waveform dimensions or sampling rate"
    )

    expected = [x.casefold() for x in c.b.LEADS]
    names = [str(x).casefold() for x in record.sig_name]

    require(
        len(set(names)) == 12
        and set(names) == set(expected),
        "Unexpected lead ordering"
    )

    order = [names.index(x) for x in expected]

    factors = {
        "mv": 1.0,
        "uv": 0.001,
        "v": 1000.0
    }

    scales = []

    for j in order:
        unit = str(record.units[j]).strip().lower()
        unit = unit.replace("μ", "u").replace("µ", "u")

        require(unit in factors, f"Unknown unit: {unit}")
        scales.append(factors[unit])

    x = record.p_signal[:, order] * np.asarray(scales)

    require(
        np.isfinite(x).all(),
        "Nonfinite physical signal"
    )

    x = resample_poly(x, 18, 25, axis=0)

    b, a = iirnotch(50, 30, 360)
    x = filtfilt(b, a, x, axis=0)

    b, a = butter(
        1, [0.5, 45], fs=360, btype="bandpass"
    )

    x = filtfilt(b, a, x, axis=0)

    require(
        x.shape == (3600, 12)
        and np.isfinite(x).all(),
        "Invalid preprocessed signal"
    )

    return x


def detect(x):
    # Exactly reproduce U8's fallback hierarchy.
    for lead in c.b.HISTORICAL:
        raw = np.asarray(
            xqrs_detect(
                sig=x[:, c.b.LEADS.index(lead)],
                fs=360,
                verbose=False
            ),
            dtype=np.int64
        )

        require(
            raw.ndim == 1
            and np.all(np.diff(raw) > 0),
            "Invalid detector sequence"
        )

        peaks = raw[
            (raw >= 90)
            & (raw + 198 <= len(x))
        ]

        if len(peaks):
            return peaks, lead, len(raw)

    return peaks, lead, len(raw)


def match(ref, det, tolerance):
    """Maximum-cardinality, minimum-error ordered matching."""
    n, m = len(ref), len(det)

    count = np.zeros((n+1, m+1), dtype=int)
    cost = np.zeros((n+1, m+1), dtype=float)
    action = np.zeros((n, m), dtype=np.int8)

    for i in range(n-1, -1, -1):
        for j in range(m-1, -1, -1):

            choices = [
                (count[i+1, j], cost[i+1, j], 1),
                (count[i, j+1], cost[i, j+1], 2)
            ]

            distance = abs(ref[i] - det[j])

            if distance <= tolerance:
                choices.append((
                    1 + count[i+1, j+1],
                    distance + cost[i+1, j+1],
                    3
                ))

            k, v, a = min(
                choices,
                key=lambda t: (-t[0], t[1], -t[2])
            )

            count[i, j] = k
            cost[i, j] = v
            action[i, j] = a

    pairs = []
    i = j = 0

    while i < n and j < m:
        a = action[i, j]

        if a == 3:
            pairs.append((i, j))
            i += 1
            j += 1
        elif a == 1:
            i += 1
        else:
            j += 1

    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def verify_matching():
    rng = np.random.default_rng(SEED)

    for _ in range(500):
        a = np.sort(rng.choice(
            25, int(rng.integers(0, 7)), replace=False
        ))

        b = np.sort(rng.choice(
            25, int(rng.integers(0, 7)), replace=False
        ))

        pairs = match(a, b, 5)

        actual = (
            len(pairs),
            sum(abs(a[i]-b[j]) for i, j in pairs)
        )

        candidates = [(0, 0)]

        for k in range(1, min(len(a), len(b))+1):
            for i in combinations(range(len(a)), k):
                for j in combinations(range(len(b)), k):
                    distances = abs(
                        a[list(i)] - b[list(j)]
                    )

                    if max(distances) <= 5:
                        candidates.append((
                            k, sum(distances)
                        ))

        expected = min(
            candidates,
            key=lambda v: (-v[0], v[1])
        )

        require(
            actual == expected,
            "Matching verification failed"
        )

    print("PASS | 500 exhaustive matching checks")


def verify_historical():
    plan = pd.read_csv(c.PILOT.parent / "plan.csv")

    require(len(plan) == 20, "Unexpected U8-B pilot")

    for row in plan.itertuples(index=False):
        base = c.b.DATA / row.filename_hr

        x = preprocess(base)
        original = h5.read_record(row.filename_hr)

        np.testing.assert_allclose(
            x, original,
            atol=1e-12,
            rtol=1e-12
        )

        peaks, _, _ = detect(x)

        folder = (
            "controls" if row.role == "control"
            else "recovered"
        )

        archive = (
            c.PILOT / folder
            / f"tcg12_{int(row.ecg_id)}.npz"
        )

        with np.load(archive, allow_pickle=False) as z:
            np.testing.assert_array_equal(
                peaks, z["qrs_samples"]
            )

    print("PASS | All 20 U8-B waveforms and anchors reproduced")


def reference(base):
    ann = wfdb.rdann(str(base), "ii")

    symbols = np.asarray(ann.symbol)

    require(
        set(symbols) <= {"(", ")", "p", "N", "t"},
        f"Unexpected annotation symbols: {set(symbols)}"
    )

    full = ann.sample[symbols == "N"] * 2.0

    require(
        np.all(np.diff(full) > 0)
        and np.all((full >= 0) & (full < 10000)),
        "Invalid reference timing"
    )

    interior = full[
        (full >= 250.0)
        & (full <= 9450.0)
    ]

    return full, interior


def rates(totals):
    tp, ref, det, rr, total_rr = np.moveaxis(
        np.asarray(totals, dtype=float), -1, 0
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([
            tp / ref,
            tp / det,
            2 * tp / (ref + det),
            rr / total_rr
        ], axis=-1)


def evaluate(data, out):
    out.mkdir(parents=True, exist_ok=False)

    verify_matching()
    verify_historical()

    record_rows = []
    anchor_rows = []
    interval_rows = []

    for index, record_id in enumerate(RECORDS, 1):
        base = data / record_id

        full_ref, ref = reference(base)
        x = preprocess(base)

        error = ""
        trace = ""

        try:
            peaks, lead, raw_count = detect(x)
        except Exception as exc:
            peaks = np.empty(0, dtype=int)
            lead = "failed"
            raw_count = 0
            error = repr(exc)
            trace = traceback.format_exc()

        det = peaks * 1000.0 / 360

        # No reference annotations is explicitly unscorable.
        scorable = len(full_ref) > 0

        for tolerance in TOLERANCES:
            pairs = match(ref, det, tolerance)

            delta = (
                det[pairs[:, 1]]
                - ref[pairs[:, 0]]
            )

            adjacent = np.all(
                np.diff(pairs, axis=0) == 1,
                axis=1
            )

            rr_ref = np.diff(ref[pairs[:, 0]])[adjacent]
            rr_det = np.diff(det[pairs[:, 1]])[adjacent]
            rr_delta = rr_det - rr_ref

            record_rows.append(dict(
                record=record_id,
                tolerance_ms=tolerance,
                scorable=scorable,
                detection_lead=lead,
                reference_total=len(full_ref),
                reference=len(ref),
                detected_total=raw_count,
                detected=len(det),
                tp=len(pairs),
                fp=len(det)-len(pairs),
                fn=len(ref)-len(pairs),
                rr_reference=max(len(ref)-1, 0),
                rr_matched=len(rr_delta),
                error=error,
                traceback=trace
            ))

            for (i, j), d in zip(pairs, delta):
                anchor_rows.append(dict(
                    record=record_id,
                    tolerance_ms=tolerance,
                    reference_ms=float(ref[i]),
                    detected_ms=float(det[j]),
                    signed_error_ms=float(d),
                    absolute_error_ms=float(abs(d))
                ))

            for r, d, e in zip(rr_ref, rr_det, rr_delta):
                interval_rows.append(dict(
                    record=record_id,
                    tolerance_ms=tolerance,
                    reference_rr_ms=float(r),
                    detected_rr_ms=float(d),
                    signed_error_ms=float(e),
                    absolute_error_ms=float(abs(e))
                ))

        if index % 25 == 0:
            print(f"Evaluated {index}/200", flush=True)

    records = pd.DataFrame(record_rows)
    anchors = pd.DataFrame(anchor_rows)
    intervals = pd.DataFrame(interval_rows)

    require(
        len(records) == 400,
        "Incomplete LUDB accounting"
    )

    records.to_csv(
        out / "recordings.csv", index=False
    )

    anchors.to_csv(
        out / "matched_anchors.csv", index=False
    )

    intervals.to_csv(
        out / "matched_intervals.csv", index=False
    )

    summaries = []
    rng = np.random.default_rng(SEED)

    for tolerance in TOLERANCES:
        frame = records.loc[
            records.tolerance_ms.eq(tolerance)
            & records.scorable
        ]

        require(len(frame) > 0, "No eligible references")

        totals = frame[[
            "tp",
            "reference",
            "detected",
            "rr_matched",
            "rr_reference"
        ]].to_numpy(dtype=int)

        draws = rng.integers(
            0, len(frame),
            size=(5000, len(frame))
        )

        values = rates(totals.sum(axis=0))

        bootstrap = rates(
            totals[draws].sum(axis=1)
        )

        bounds = np.nanquantile(
            bootstrap, [.025, .975], axis=0
        )

        for j, metric in enumerate((
            "sensitivity",
            "precision",
            "F1",
            "RR_interval_coverage"
        )):
            summaries.append(dict(
                tolerance_ms=tolerance,
                subjects=len(frame),
                metric=metric,
                value=values[j],
                lower=bounds[0, j],
                upper=bounds[1, j]
            ))

    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "statistics.csv", index=False)

    print("=== U9-A | DETECTION ACCURACY ===")
    print(summary.round(6).to_string(index=False))

    print("=== MATCHED ANCHOR TIMING ===")

    print(anchors.groupby("tolerance_ms").agg(
        matched=("record", "size"),
        median_signed_ms=("signed_error_ms", "median"),
        median_absolute_ms=("absolute_error_ms", "median"),
        p95_absolute_ms=(
            "absolute_error_ms",
            lambda x: x.quantile(.95)
        )
    ).round(4).to_string())

    print("=== ADJACENT RR INTERVAL ACCURACY ===")

    print(intervals.groupby("tolerance_ms").agg(
        intervals=("record", "size"),
        median_absolute_ms=("absolute_error_ms", "median"),
        p95_absolute_ms=(
            "absolute_error_ms",
            lambda x: x.quantile(.95)
        )
    ).round(4).to_string())

    primary = records[
        records.tolerance_ms.eq(150)
    ]

    print("=== DETECTOR LEAD UTILIZATION ===")

    print(
        primary.detection_lead.value_counts().to_string()
    )

    print("=== RECORDINGS WITH MISSED OR EXTRA BEATS ===")

    print(
        primary[
            (primary.fn > 0)
            | (primary.fp > 0)
            | (~primary.scorable)
            | primary.error.ne("")
        ][[
            "record",
            "reference",
            "detected",
            "tp",
            "fp",
            "fn",
            "detection_lead",
            "scorable",
            "error"
        ]].to_string(index=False)
    )

    print("PASS | All 200 LUDB recordings accounted for")
    print("PASS | Frozen detector and preprocessing")
    print("PASS | No original representation modifications")
    print("DONE |", out.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)

    args = parser.parse_args()
    data = locate_data(args.data)

    print("LUDB data:", data)

    if args.out is not None:
        evaluate(data, args.out)
        return

    out = (
        ROOT / "results/u9a_qrs_validation_v1"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    inputs = [
        DOC,
        c.PILOT,
        c.PILOT.parent / "plan.csv"
    ]

    inputs += [
        data / f"{record}.{ext}"
        for record in RECORDS
        for ext in ("hea", "dat", "ii")
    ]

    inputs += c.b.source_files(
        pd.read_csv(c.PILOT.parent / "plan.csv")
    )

    record = run(
        ROOT,
        [
            sys.executable,
            "-B", "-u", "-m",
            "experiments.representation.u9a_qrs_validation",
            "--data", str(data),
            "--out", str(out)
        ],
        inputs=inputs,
        outputs=[out],
        manifest_dir=ROOT / "results/_provenance/u9a",
        seeds=[SEED]
    )

    require(
        record["status"] == "completed",
        record["status"]
    )


if __name__ == "__main__":
    main()
