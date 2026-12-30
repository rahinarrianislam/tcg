"""Audit incomplete LUDB boundary annotations and QRS misses."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from wfdb.processing import xqrs_detect

from experiments.representation import u9a_qrs_validation as u
from reproducibility.provenance import run

ROOT = u.ROOT
SEED = 20261230

OLD = ROOT / (
    "results/u9a_qrs_validation_v1/"
    "20261229_011224_763804"
)

DATA = (
    Path.home()
    / "tcg-data/physionet/ludb/1.0.1/data"
)

DOC = ROOT / "experiments/representation/protocols/U9A1.md"

require = u.require


def score(ref, det, tol):
    pairs = u.match(ref, det, tol)

    used = np.zeros(len(det), dtype=bool)
    used[pairs[:, 1]] = True

    left = ref[0] - tol
    right = ref[-1] + tol

    before = det < left
    after = det > right
    interior = ~(before | after)

    require(
        not np.any(used & ~interior),
        "Matched detection outside supported interval"
    )

    restricted = u.match(ref, det[interior], tol)

    require(
        len(restricted) == len(pairs),
        "Boundary restriction changed match count"
    )

    return dict(
        reference=len(ref),
        detected=len(det),
        tp=len(pairs),
        fn=len(ref)-len(pairs),
        fp=len(det)-len(pairs),
        before=int(before.sum()),
        after=int(after.sum()),
        interior_fp=int((~used & interior).sum()),
        supported_detected=int(interior.sum())
    )


def metrics(x):
    tp, ref, det = np.moveaxis(
        np.asarray(x, dtype=float), -1, 0
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([
            tp/ref,
            tp/det,
            2*tp/(ref+det)
        ], axis=-1)


def verify():
    ref = np.array([1000., 2000., 3000.])

    det = np.array([
        400., 1002., 1500., 2004., 3002., 3700.
    ])

    result = score(ref, det, 150.)

    require(
        result["tp"] == 3
        and result["fp"] == 3
        and result["before"] == 1
        and result["after"] == 1
        and result["interior_fp"] == 1,
        "Boundary classification failed"
    )

    empty = score(ref, np.array([]), 150.)

    require(
        empty["fn"] == 3
        and empty["tp"] == 0,
        "Empty detector test failed"
    )

    edge = score(
        ref,
        np.array([850., 2000., 3150.]),
        150.
    )

    require(
        edge["tp"] == 3
        and edge["interior_fp"] == 0,
        "Inclusive tolerance test failed"
    )

    print("PASS | Boundary, empty and tolerance tests")


def evaluate(out):
    out.mkdir(parents=True, exist_ok=False)

    verify()

    original = pd.read_csv(OLD / "recordings.csv")
    original["record"] = original.record.astype(int)

    original = original.set_index([
        "record", "tolerance_ms"
    ])

    require(
        original.index.is_unique
        and len(original) == 400,
        "Original recording inventory mismatch"
    )

    rows = []
    failures = []
    discrepancies = []

    for number in range(1, 201):
        base = DATA / str(number)

        _, ref = u.reference(base)

        require(
            len(ref) > 0,
            f"No eligible reference peaks: {number}"
        )

        x = u.preprocess(base)

        peaks, lead, raw = u.detect(x)
        det = peaks * 1000.0 / 360

        for tol in u.TOLERANCES:
            result = score(ref, det, tol)
            old = original.loc[(number, tol)]

            for key in (
                "reference", "detected", "tp", "fp", "fn"
            ):
                require(
                    result[key] == int(old[key]),
                    f"U9-A reproduction failed: {number} {key}"
                )

            require(
                lead == old["detection_lead"],
                "Detection lead mismatch"
            )

            require(
                result["fp"] == (
                    result["before"]
                    + result["after"]
                    + result["interior_fp"]
                ),
                "Discrepancy decomposition failed"
            )

            rows.append(dict(
                record=number,
                lead=lead,
                tolerance_ms=tol,
                **result
            ))

            pairs = u.match(ref, det, tol)
            matched = set(pairs[:, 1].tolist())

            for j, time_ms in enumerate(det):
                if j in matched:
                    continue

                location = (
                    "before" if time_ms < ref[0]-tol
                    else "after" if time_ms > ref[-1]+tol
                    else "interior"
                )

                discrepancies.append(dict(
                    record=number,
                    tolerance_ms=tol,
                    detection_ms=time_ms,
                    first_reference_ms=ref[0],
                    last_reference_ms=ref[-1],
                    nearest_reference_ms=float(
                        np.min(abs(ref-time_ms))
                    ),
                    location=location
                ))

            if tol == 150 and result["fn"] > 0:
                for alternative in u.c.b.HISTORICAL:
                    signal = x[
                        :, u.c.b.LEADS.index(alternative)
                    ]

                    try:
                        q = np.asarray(
                            xqrs_detect(
                                sig=signal,
                                fs=360,
                                verbose=False
                            ),
                            dtype=int
                        )

                        q = q[
                            (q >= 90)
                            & (q + 198 <= len(x))
                        ]

                        alt = score(
                            ref, q*1000.0/360, tol
                        )

                        failures.append(dict(
                            record=number,
                            lead=alternative,
                            error="",
                            **alt
                        ))

                    except Exception as exc:
                        failures.append(dict(
                            record=number,
                            lead=alternative,
                            error=repr(exc)
                        ))

        if number % 50 == 0:
            print(
                f"Audited {number}/200",
                flush=True
            )

    frame = pd.DataFrame(rows)

    frame.to_csv(
        out / "recordings.csv", index=False
    )

    pd.DataFrame(discrepancies).to_csv(
        out / "unmatched_detections.csv",
        index=False
    )

    alternatives = pd.DataFrame(failures)

    alternatives.to_csv(
        out / "missed_recordings.csv",
        index=False
    )

    primary = frame[frame.tolerance_ms.eq(150)]

    require(
        primary.tp.sum() == 1814
        and primary.fp.sum() == 244
        and primary.fn.sum() == 15,
        "Original totals not reproduced"
    )

    print("PASS | Original 200-record U9-A counts reproduced")

    print("=== UNMATCHED DETECTION DECOMPOSITION ===")

    print(
        frame.groupby("tolerance_ms")[[
            "tp", "fn", "fp", "before",
            "after", "interior_fp"
        ]].sum().to_string()
    )

    rng = np.random.default_rng(SEED)
    summaries = []

    for tol in u.TOLERANCES:
        group = frame[
            frame.tolerance_ms.eq(tol)
        ].reset_index(drop=True)

        draws = rng.integers(
            0, len(group),
            size=(5000, len(group))
        )

        for name, column in (
            ("original", "detected"),
            ("annotation_supported", "supported_detected")
        ):
            counts = group[
                ["tp", "reference", column]
            ].to_numpy(dtype=int)

            estimate = metrics(counts.sum(axis=0))

            boot = metrics(
                counts[draws].sum(axis=1)
            )

            require(
                np.isfinite(boot).all(),
                "Undefined bootstrap metric"
            )

            bounds = np.quantile(
                boot, [.025, .975], axis=0
            )

            for j, metric in enumerate((
                "sensitivity", "precision", "F1"
            )):
                summaries.append(dict(
                    tolerance_ms=tol,
                    evaluation=name,
                    metric=metric,
                    estimate=estimate[j],
                    lower=bounds[0, j],
                    upper=bounds[1, j]
                ))

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        out / "statistics.csv", index=False
    )

    print("=== ORIGINAL AND ANNOTATION-SUPPORTED RESULTS ===")
    print(summary.round(6).to_string(index=False))

    print("=== MISSED BEATS | LEAD COMPARISON ===")

    print(
        alternatives[[
            "record", "lead", "reference", "detected",
            "tp", "fn", "interior_fp", "error"
        ]].to_string(index=False)
    )

    print("=== INTERIOR UNMATCHED DETECTIONS ===")

    print(
        primary.loc[
            primary.interior_fp.gt(0),
            [
                "record", "reference", "detected",
                "tp", "fn", "interior_fp"
            ]
        ].to_string(index=False)
    )

    print("PASS | Frozen detector retained")
    print("PASS | Original results unchanged")
    print("PASS | Post hoc sensitivity analysis")
    print("DONE |", out.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out is not None:
        evaluate(args.out)
        return

    out = (
        ROOT / "results/u9a1_boundary_audit_v1"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    inputs = [
        DOC,
        OLD / "recordings.csv",
        OLD / "statistics.csv"
    ]

    inputs += [
        DATA / f"{i}.{ext}"
        for i in range(1, 201)
        for ext in ("hea", "dat", "ii")
    ]

    record = run(
        ROOT,
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u9a1_boundary_audit",
            "--out", str(out)
        ],
        inputs=inputs,
        outputs=[out],
        manifest_dir=ROOT / "results/_provenance/u9a1",
        seeds=[SEED]
    )

    require(
        record["status"] == "completed",
        record["status"]
    )


if __name__ == "__main__":
    main()
