"""GEV8-D: exact native subtype AUROC decomposition."""

import argparse
import hashlib
import json
import re
import sys

from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.external_validation import georgia_evaluation as ev
from experiments.external_validation import georgia_reference as ref
from experiments.external_validation.georgia_comparator_statistics import archive
from reproducibility.provenance import run


SOURCE = Path(
    "results/gev8b_comparators_v1/"
    "20261228_200022_984491"
)
TCG = Path(
    "results/gev7_coverage_v1/"
    "20261228_193828_814937/inference/predictions.npz"
)

FILES = {
    "TCG_SSL": TCG,
    "XResNet101": SOURCE / "xresnet101_12lead.npz",
    "Inception1D": SOURCE / "inception1d_12lead.npz",
    "DeepECG_SL": SOURCE / "DeepECG_SL.npz",
}

EXPECTED = {
    "TCG_SSL": [0.891510, 0.807852, 0.826143],
    "XResNet101": [0.905913, 0.845616, 0.837123],
    "Inception1D": [0.895914, 0.825915, 0.833552],
    "DeepECG_SL": [0.947683, 0.955964],
}


def score(y, p):
    return ev.metric(
        ev.prepare(y, p),
        np.ones(len(y), dtype=float),
    )[0]


def native_labels():
    records = {}
    counts = Counter()

    for path in sorted(ref.ROOT.rglob("*.hea")):
        lines = path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

        dx = [
            line.split(":", 1)[1]
            for line in lines
            if re.match(r"^\s*#\s*Dx\s*:", line, re.I)
        ]

        assert len(dx) == 1, path
        assert path.stem not in records
        assert lines[0].split()[0] == path.stem

        codes = {
            code.strip()
            for code in dx[0].split(",")
        }

        records[path.stem] = codes
        counts.update(codes)

    digest = hashlib.sha256(
        str(sorted(counts.items())).encode()
    ).hexdigest()

    assert len(records) == 10344
    assert len(counts) == 67
    assert digest == (
        "53cd7470356def225179375fc55dbcec"
        "60cc7158aa8614c2bb8ce4d31d2fc57f"
    )

    return records


def evaluate(out):
    ev.self_test()

    full_ids, full_y = ev.read_reference()
    native = native_labels()

    assert set(native) == set(full_ids)

    # Independently reproduce the frozen reference.
    for j, (_, positive, ambiguous) in enumerate(ref.RULES):
        positive = set(positive.split())
        ambiguous = set(ambiguous.split())

        observed = np.array([
            1 if native[rid] & positive
            else -1 if native[rid] & ambiguous
            else 0
            for rid in full_ids
        ])

        np.testing.assert_array_equal(
            observed, full_y[:, j]
        )

    print("PASS | Frozen reference and native codes reproduced")

    cohort = json.loads(
        (SOURCE / "cohort.json").read_text()
    )

    ids = [str(rid) for rid in cohort["record_ids"]]

    assert len(ids) == len(set(ids)) == 10281

    lookup = {
        rid: i for i, rid in enumerate(full_ids)
    }

    y = full_y[[lookup[rid] for rid in ids]]

    predictions = {}

    for model, path in FILES.items():
        tasks = (
            ev.TASKS[:2]
            if model == "DeepECG_SL"
            else ev.TASKS
        )

        if model == "TCG_SSL":
            # Validate the complete original archive before
            # selecting the previously locked common cohort.
            with np.load(path, allow_pickle=False) as z:
                original_ids = z["record_id"].astype(str).tolist()

            assert len(original_ids) == 10333
            assert len(set(original_ids)) == 10333
            assert set(original_ids).issubset(set(full_ids))
            assert set(ids).issubset(set(original_ids))
            assert len(set(original_ids) - set(ids)) == 52

            original = archive(
                path, "record_id", original_ids, tasks
            )

            original_index = {
                rid: i for i, rid in enumerate(original_ids)
            }

            order = np.array([
                original_index[rid] for rid in ids
            ])

            predictions[model] = {
                task: original[task][order]
                for task in tasks
            }

            print("PASS | TCG 10333-to-10281 ID alignment")

        else:
            predictions[model] = archive(
                path, "record_id", ids, tasks
            )

        aucs = [
            score(y[:, j], predictions[model][task])
            for j, task in enumerate(tasks)
        ]

        np.testing.assert_allclose(
            aucs, EXPECTED[model],
            atol=1e-6, rtol=0
        )

        print("PASS | GEV8-C AUROC reproduced", model)

    rows = []
    closure = []

    for j, (task, codes, _) in enumerate(ref.RULES):
        positive_codes = set(codes.split())

        labels = y[:, j]
        positive = labels == 1
        negative = labels == 0

        partitions = np.array([
            "|".join(sorted(native[rid] & positive_codes))
            for rid in ids
        ])

        assert np.all(partitions[positive] != "")

        total = int(positive.sum())
        tcg = predictions["TCG_SSL"][task]

        for model, model_scores in predictions.items():
            if model == "TCG_SSL" or task not in model_scores:
                continue

            comparator = model_scores[task]
            contributions = []

            for group in sorted(set(partitions[positive])):
                selected = positive & (partitions == group)
                n = int(selected.sum())

                # Other positive subtypes are excluded,
                # never incorrectly treated as negatives.
                subgroup_y = np.where(
                    selected, 1,
                    np.where(negative, 0, -1)
                )

                a = score(subgroup_y, tcg)
                b = score(subgroup_y, comparator)

                delta = b - a
                contribution = n / total * delta

                rows.append({
                    "class": task,
                    "reference": model,
                    "native_codes": group,
                    "positive": n,
                    "negative": int(negative.sum()),
                    "TCG_AUROC": a,
                    "reference_AUROC": b,
                    "reference_minus_TCG": delta,
                    "contribution": contribution,
                })

                contributions.append(contribution)

            full_difference = (
                score(labels, comparator)
                - score(labels, tcg)
            )

            reconstructed = sum(contributions)

            np.testing.assert_allclose(
                reconstructed,
                full_difference,
                atol=1e-12,
                rtol=0,
            )

            closure.append({
                "class": task,
                "reference": model,
                "full_difference": full_difference,
                "reconstructed_difference": reconstructed,
            })

    df = pd.DataFrame(rows)
    checks = pd.DataFrame(closure)

    out.mkdir(parents=True, exist_ok=False)

    df.to_csv(
        out / "subtype_contributions.csv", index=False
    )
    checks.to_csv(
        out / "decomposition_verification.csv", index=False
    )

    print("\n=== EXACT DECOMPOSITION ===")
    print(checks.to_string(index=False))

    for task in ev.TASKS:
        print(f"\n=== {task} | LARGEST DEFICIT CONTRIBUTIONS ===")

        subset = df[df["class"] == task]

        for model in subset["reference"].unique():
            table = (
                subset[subset["reference"] == model]
                .sort_values("contribution", ascending=False)
                .head(6)
            )

            print(f"\nREFERENCE: {model}")
            print(table[[
                "native_codes",
                "positive",
                "TCG_AUROC",
                "reference_AUROC",
                "contribution",
            ]].to_string(index=False, float_format="%.6f"))

    print("\nPASS | Identical negative reference populations")
    print("PASS | Every subtype contribution closes exactly")
    print("PASS | No model or threshold modifications")
    print("DONE |", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out is not None:
        evaluate(args.out)
        return

    out = (
        Path("results/gev8d_subtype_comparison_v1")
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    record = run(
        Path.cwd(),
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.external_validation.georgia_subtype_comparison",
            "--out", str(out),
        ],
        inputs=[
            *FILES.values(),
            SOURCE / "cohort.json",
            ev.REF,
            Path("experiments/external_validation/protocols/GEV8D.md"),
            *sorted(ref.ROOT.rglob("*.hea")),
        ],
        outputs=[out],
        manifest_dir=Path("results/_provenance/gev8d"),
        seeds=[],
    )

    assert record["status"] == "completed", record["status"]


if __name__ == "__main__":
    main()
