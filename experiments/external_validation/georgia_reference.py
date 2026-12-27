"""Freeze GEV3 reference labels by ECG ID before external scoring."""

import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

ROOT = (
    Path.home()
    / "tcg-data/physionet/challenge-2021/1.0.3/training/georgia"
)

RULES = [
    (
        "CD",
        "270492004 59118001 713426002 164909002 "
        "698252002 445118002 6374002 251120003 "
        "233917008 713427006 445211001 195042002 "
        "27885002 74390002",
        "195060002",
    ),
    (
        "HYP",
        "164873001 67741000119109 89792004 "
        "266249003 195126007",
        "253352002 253339007",
    ),
    (
        "STTC",
        "428750005 111975006 425623009 "
        "425419005 426434006 413444003",
        "164934002 164930006 59931005 "
        "164931005 429622005 55930002",
    ),
]


def main():
    records = {}
    counts = Counter()

    for path in sorted(ROOT.rglob("*.hea")):
        lines = path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

        dx = [
            s.split(":", 1)[1]
            for s in lines
            if re.match(r"^\s*#\s*Dx\s*:", s, re.I)
        ]

        rid = path.stem

        if (
            len(dx) != 1
            or rid in records
            or lines[0].split()[0] != rid
        ):
            raise ValueError(path)

        codes = {c.strip() for c in dx[0].split(",")}
        counts.update(codes)

        # Positive diagnoses override ambiguous findings.
        # -1 denotes endpoint-specific exclusion.
        records[rid] = [
            1 if codes.intersection(p.split())
            else -1 if codes.intersection(u.split())
            else 0
            for _, p, u in RULES
        ]

    digest = hashlib.sha256(
        str(sorted(counts.items())).encode()
    ).hexdigest()

    expected_digest = (
        "53cd7470356def225179375fc55dbcec"
        "60cc7158aa8614c2bb8ce4d31d2fc57f"
    )

    if len(records) != 10344 or digest != expected_digest:
        raise ValueError(
            "Georgia cohort or code frequencies changed"
        )

    print("PASS | All 10,344 ECGs and 67 code frequencies")

    expected_counts = [
        (2236, 8106, 2),
        (2145, 8128, 71),
        (4071, 5333, 940),
    ]

    for j, expected in enumerate(expected_counts):
        c = Counter(row[j] for row in records.values())

        if (c[1], c[0], c[-1]) != expected:
            raise ValueError((RULES[j][0], c))

        print(
            f"PASS | {RULES[j][0]} | "
            f"Positive={c[1]} "
            f"Negative={c[0]} "
            f"Masked={c[-1]}"
        )

    out = Path("results/gev5_reference_v1")
    out.mkdir(parents=True, exist_ok=True)

    file = out / "reference.csv"

    # Prevent accidental replacement of the frozen cohort.
    with file.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["record_id", "CD", "HYP", "STTC"])

        for rid in sorted(records):
            writer.writerow([rid, *records[rid]])

    print("SHA256:", hashlib.sha256(file.read_bytes()).hexdigest())
    print("PASS | No prediction files accessed")
    print("DONE |", file)


if __name__ == "__main__":
    main()
