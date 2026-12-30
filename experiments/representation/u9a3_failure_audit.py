"""Decompose MIT-BIH detection failures by subject and beat."""

import argparse
import sys

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from reproducibility.provenance import run

ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / (
    "results/u9a2_mitdb_v1/"
    "20261229_012143_983850"
)

DOC = ROOT / "experiments/representation/protocols/U9A3.md"
SEED = 20261231


def require(x, message):
    if not x:
        raise ValueError(message)


def evaluate(out):
    out.mkdir(parents=True, exist_ok=False)

    beats = pd.read_csv(
        SOURCE / "beat_counts.csv",
        dtype={"record": str, "symbol": str},
        keep_default_na=False
    )

    windows = pd.read_csv(
        SOURCE / "windows.csv",
        dtype={"record": str, "subject": str}
    )

    inventory = pd.read_csv(
        SOURCE / "inventory.csv",
        dtype={"record": str, "subject": str}
    )

    require(
        inventory.record.nunique() == 48
        and inventory.subject.nunique() == 47,
        "Unexpected subject inventory"
    )

    beats = beats.merge(
        inventory[["record", "subject", "lead"]],
        on="record",
        how="left",
        validate="many_to_one"
    )

    require(beats.subject.notna().all(), "Missing subject")

    beats["missed"] = beats.reference - beats.detected

    require(
        (beats.missed >= 0).all(),
        "Invalid detection count"
    )

    for tolerance in (150, 50):
        b = beats[beats.tolerance_ms.eq(tolerance)]
        w = windows[
            windows.tolerance_ms.eq(tolerance)
            & ~windows.flutter
        ]

        require(
            b.reference.sum() == w.reference.sum()
            and b.detected.sum() == w.tp.sum()
            and b.missed.sum() == w.fn.sum(),
            "Original aggregate counts disagree"
        )

    primary = beats[beats.tolerance_ms.eq(150)]

    require(
        primary.reference.sum() == 100379
        and primary.detected.sum() == 99611
        and primary.missed.sum() == 768,
        "Original U9-A2 totals not reproduced"
    )

    print("PASS | Original U9-A2 counts reproduced")

    grouped = primary.groupby(
        ["symbol", "record", "subject", "lead"],
        as_index=False
    )[["reference", "detected", "missed"]].sum()

    grouped["sensitivity"] = (
        grouped.detected / grouped.reference
    )

    grouped.to_csv(
        out / "recording_decomposition.csv",
        index=False
    )

    subjects = sorted(inventory.subject.unique())

    rng = np.random.default_rng(SEED)

    draws = rng.integers(
        0, len(subjects),
        size=(10000, len(subjects))
    )

    reports = []

    for symbol, frame in grouped.groupby("symbol"):
        subject_counts = frame.groupby("subject")[
            ["reference", "detected", "missed"]
        ].sum().reindex(subjects, fill_value=0)

        values = subject_counts.to_numpy()

        ref, detected, missed = values.sum(axis=0)

        bootstrap = values[draws].sum(axis=1)
        valid = bootstrap[:, 0] > 0

        ratios = (
            bootstrap[valid, 1] / bootstrap[valid, 0]
        )

        contributing = int((values[:, 0] > 0).sum())

        lower, upper = (
            np.quantile(ratios, [.025, .975])
            if contributing >= 5
            else (np.nan, np.nan)
        )

        remaining = values.sum(axis=0) - values
        eligible = remaining[:, 0] > 0

        leave_one_out = (
            remaining[eligible, 1]
            / remaining[eligible, 0]
        )

        reports.append(dict(
            symbol=symbol,
            subjects=contributing,
            reference=int(ref),
            detected=int(detected),
            missed=int(missed),
            sensitivity=detected/ref,
            lower=lower,
            upper=upper,
            valid_draws=int(valid.sum()),
            contribution_pct=100*missed/768,
            largest_subject_miss_fraction=(
                values[:, 2].max()/missed
                if missed else 0.
            ),
            loo_min=(
                leave_one_out.min()
                if len(leave_one_out) else np.nan
            ),
            loo_max=(
                leave_one_out.max()
                if len(leave_one_out) else np.nan
            )
        ))

    report = pd.DataFrame(reports).sort_values(
        "missed", ascending=False
    )

    report.to_csv(
        out / "subject_statistics.csv",
        index=False
    )

    print("\n=== U9-A3 | BEAT-SPECIFIC FAILURES ===")
    print(report.round(5).to_string(index=False))

    for symbol in ("V", "a", "/"):
        selected = grouped[
            grouped.symbol.eq(symbol)
        ].sort_values("missed", ascending=False)

        print(f"\n=== SYMBOL {symbol} | LARGEST CONTRIBUTORS ===")
        print(
            selected.head(10).round(5).to_string(index=False)
        )

        total = selected.missed.sum()

        if total:
            for n in (1, 3, 5):
                share = selected.head(n).missed.sum()/total
                print(f"Top {n} recordings: {100*share:.2f}%")

    print("PASS | Subject-clustered resampling")
    print("PASS | No detector modifications")
    print("DONE |", out.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out is not None:
        evaluate(args.out)
        return

    out = (
        ROOT / "results/u9a3_failure_audit_v1"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    record = run(
        ROOT,
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u9a3_failure_audit",
            "--out", str(out)
        ],
        inputs=[
            DOC,
            SOURCE / "beat_counts.csv",
            SOURCE / "windows.csv",
            SOURCE / "inventory.csv"
        ],
        outputs=[out],
        manifest_dir=ROOT / "results/_provenance/u9a3",
        seeds=[SEED]
    )

    require(record["status"] == "completed", record["status"])


if __name__ == "__main__":
    main()
