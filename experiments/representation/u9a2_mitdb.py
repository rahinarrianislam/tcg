"""Frozen short-window QRS detection on MIT-BIH."""

import argparse
import sys

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from scipy.signal import butter, filtfilt, iirnotch
from wfdb.processing import xqrs_detect

from experiments.representation import u9a_qrs_validation as u
from reproducibility.provenance import run

ROOT = u.ROOT
DOC = ROOT / "experiments/representation/protocols/U9A2.md"
SEED = 20261231

IDS = """
100 101 102 103 104 105 106 107 108 109
111 112 113 114 115 116 117 118 119 121
122 123 124 200 201 202 203 205 207 208
209 210 212 213 214 215 217 219 220 221
222 223 228 230 231 232 233 234
""".split()

BEATS = set("NLRBAaJSVrFejnE/fQ")

require = u.require


def locate():
    matches = set()

    for folder in (Path.home() / "tcg-data", ROOT):
        if not folder.exists():
            continue

        for item in folder.rglob("100.atr"):
            directory = item.parent.resolve()

            if all(
                (directory / f"{i}.{ext}").is_file()
                for i in IDS
                for ext in ("hea", "dat", "atr")
            ):
                matches.add(directory)

    require(
        len(matches) == 1,
        f"Expected one complete MIT-BIH database: {matches}"
    )

    return next(iter(matches))


def detect(signal):
    b, a = iirnotch(50, 30, 360)
    signal = filtfilt(b, a, signal)

    b, a = butter(
        1, [.5, 45], fs=360, btype="bandpass"
    )

    signal = filtfilt(b, a, signal)

    q = np.asarray(
        xqrs_detect(
            sig=signal, fs=360, verbose=False
        ),
        dtype=np.int64
    )

    return q[(q >= 90) & (q <= 3402)]


def flutter_intervals(ann, length):
    intervals = []
    start = None

    for sample, symbol in zip(ann.sample, ann.symbol):
        if symbol == "[":
            require(start is None, "Nested flutter annotation")
            start = int(sample)

        elif symbol == "]":
            require(start is not None, "Unpaired flutter annotation")
            intervals.append((start, int(sample)))
            start = None

    if start is not None:
        intervals.append((start, length))

    return intervals


def evaluate(data, out):
    out.mkdir(parents=True, exist_ok=False)

    u.verify_matching()

    rows = []
    beat_rows = []
    timing = []
    inventory = []

    for number, name in enumerate(IDS, 1):
        base = str(data / name)

        record = wfdb.rdrecord(base, physical=True)
        ann = wfdb.rdann(base, "atr")

        require(
            record.fs == 360 and record.n_sig == 2,
            "Unexpected MIT-BIH format"
        )

        require(
            str(record.units[0]).lower() == "mv",
            "Unexpected voltage units"
        )

        x = record.p_signal[:, 0].astype(float)

        require(
            np.isfinite(x).all(),
            f"Nonfinite recording: {name}"
        )

        samples = np.asarray(ann.sample)
        symbols = np.asarray(ann.symbol)
        is_beat = np.isin(symbols, list(BEATS))

        flutter = flutter_intervals(ann, len(x))
        windows = len(x) // 3600

        subject = "201" if name == "202" else name

        inventory.append(dict(
            record=name,
            subject=subject,
            lead=record.sig_name[0],
            windows=windows,
            trailing_samples=len(x) % 3600,
            reference_beats=int(is_beat.sum())
        ))

        for w in range(windows):
            start = w * 3600
            stop = start + 3600

            excluded = any(
                a < stop and b > start
                for a, b in flutter
            )

            select = (
                is_beat
                & (samples >= start+90)
                & (samples <= start+3402)
            )

            ref = samples[select] - start
            codes = symbols[select]

            error = ""

            try:
                det = detect(x[start:stop])
            except Exception as exc:
                det = np.array([], dtype=np.int64)
                error = repr(exc)

            for tolerance, radius in ((150, 54), (50, 18)):
                pairs = u.match(ref, det, radius)

                tp = len(pairs)

                adjacent = np.all(
                    np.diff(pairs, axis=0) == 1,
                    axis=1
                )

                d = (
                    det[pairs[:, 1]]
                    - ref[pairs[:, 0]]
                )

                rr_errors = np.diff(d)[adjacent]

                rows.append(dict(
                    record=name,
                    subject=subject,
                    lead=record.sig_name[0],
                    window=w,
                    tolerance_ms=tolerance,
                    flutter=excluded,
                    reference=len(ref),
                    detected=len(det),
                    tp=tp,
                    fp=len(det)-tp,
                    fn=len(ref)-tp,
                    rr_reference=max(len(ref)-1, 0),
                    rr_matched=len(rr_errors),
                    error=error
                ))

                if excluded:
                    continue

                hit = np.zeros(len(ref), dtype=bool)
                hit[pairs[:, 0]] = True

                for code in np.unique(codes):
                    take = codes == code

                    beat_rows.append(dict(
                        record=name,
                        tolerance_ms=tolerance,
                        symbol=code,
                        reference=int(take.sum()),
                        detected=int(hit[take].sum())
                    ))

                for kind, values in (
                    ("anchor", d),
                    ("RR", rr_errors)
                ):
                    timing.extend(
                        (name, tolerance, kind, abs(float(v))*1000/360)
                        for v in values
                    )

        print(
            f"{number}/48 | {name} | "
            f"{record.sig_name[0]} | {windows} windows",
            flush=True
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(out / "windows.csv", index=False)

    inventory = pd.DataFrame(inventory)
    inventory.to_csv(out / "inventory.csv", index=False)

    require(
        inventory.subject.nunique() == 47,
        "Subject accounting failed"
    )

    beats = pd.DataFrame(beat_rows)
    beats.to_csv(out / "beat_counts.csv", index=False)

    errors = pd.DataFrame(
        timing,
        columns=[
            "record", "tolerance_ms", "kind", "absolute_ms"
        ]
    )

    errors.to_csv(out / "timing_errors.csv", index=False)

    print("=== EXCLUSIONS AND DETECTOR FAILURES ===")

    first = frame[frame.tolerance_ms.eq(150)]

    print("Total windows:", len(first))
    print("Flutter windows:", int(first.flutter.sum()))
    print("Detector exceptions:", int(first.error.ne("").sum()))
    print("Trailing samples:", int(inventory.trailing_samples.sum()))

    if first.error.ne("").any():
        print(first.loc[first.error.ne(""), "error"].value_counts())

    valid = frame[~frame.flutter]

    rng = np.random.default_rng(SEED)
    summaries = []

    for tol in (150, 50):
        group = valid[valid.tolerance_ms.eq(tol)]

        counts = group.groupby("subject")[[
            "tp", "reference", "detected",
            "rr_matched", "rr_reference"
        ]].sum().to_numpy()

        require(len(counts) == 47, "Subject loss")

        estimate = u.rates(counts.sum(axis=0))

        draws = rng.integers(
            0, len(counts), size=(5000, len(counts))
        )

        bootstrap = u.rates(
            counts[draws].sum(axis=1)
        )

        require(
            np.isfinite(bootstrap).all(),
            "Undefined bootstrap metrics"
        )

        limits = np.quantile(
            bootstrap, [.025, .975], axis=0
        )

        for j, metric in enumerate((
            "sensitivity", "precision", "F1",
            "RR_interval_coverage"
        )):
            summaries.append(dict(
                tolerance_ms=tol,
                metric=metric,
                value=estimate[j],
                lower=limits[0, j],
                upper=limits[1, j]
            ))

    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "statistics.csv", index=False)

    print("=== MIT-BIH DETECTION PERFORMANCE ===")
    print(summary.round(6).to_string(index=False))

    grouped = beats.groupby([
        "tolerance_ms", "symbol"
    ])[["reference", "detected"]].sum().reset_index()

    grouped["sensitivity"] = (
        grouped.detected / grouped.reference
    )

    grouped.to_csv(out / "beat_summary.csv", index=False)

    print("=== BEAT-SPECIFIC SENSITIVITY ===")
    print(
        grouped[grouped.tolerance_ms.eq(150)]
        .round(5).to_string(index=False)
    )

    print("=== TIMING ACCURACY ===")
    print(
        errors.groupby(["tolerance_ms", "kind"]).agg(
            count=("absolute_ms", "size"),
            median_ms=("absolute_ms", "median"),
            p95_ms=("absolute_ms", lambda x: x.quantile(.95))
        ).round(4).to_string()
    )

    print("PASS | All 48 recordings accounted for")
    print("PASS | 47-subject clustered bootstrap")
    print("PASS | Frozen detection configuration")
    print("DONE |", out.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    if args.verify:
        require(len(set(IDS)) == 48, "Record list mismatch")
        u.verify_matching()
        return

    data = args.data.resolve() if args.data else locate()

    print("MIT-BIH directory:", data)

    if args.out is not None:
        evaluate(data, args.out)
        return

    out = (
        ROOT / "results/u9a2_mitdb_v1"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    inputs = [DOC]

    inputs += [
        data / f"{name}.{ext}"
        for name in IDS
        for ext in ("hea", "dat", "atr")
    ]

    record = run(
        ROOT,
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u9a2_mitdb",
            "--data", str(data),
            "--out", str(out)
        ],
        inputs=inputs,
        outputs=[out],
        manifest_dir=ROOT / "results/_provenance/u9a2",
        seeds=[SEED]
    )

    require(record["status"] == "completed", record["status"])


if __name__ == "__main__":
    main()
