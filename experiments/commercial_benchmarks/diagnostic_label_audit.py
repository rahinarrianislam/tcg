"""Audit overlapping diagnoses and tied PTB-XL labels."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.commercial_benchmarks.matched_statistics import (
    CLASSES,
    MODELS,
    load_predictions,
)


DATA = Path("ptb-xl/1.0.3")
MATCHED = Path("results/commercial/matched_cohort.csv")
OUTPUT = Path("results/diagnostic_label_audit")


def parse_codes(raw, mapping):
    codes = ast.literal_eval(raw)

    mapped = {
        code: float(score)
        for code, score in codes.items()
        if code in mapping
    }

    if not mapped:
        raise ValueError("No mapped diagnostic statement.")

    if not all(np.isfinite(list(mapped.values()))):
        raise ValueError("Nonfinite diagnostic likelihood.")

    if not all(0 <= s <= 100 for s in mapped.values()):
        raise ValueError("Unexpected diagnostic likelihood.")

    # reproduce the original single-label assignment
    winner = max(mapped, key=mapped.get)
    maximum = mapped[winner]

    # A documented statement can have zero likelihood and thus lack positive support.
    documented = {
        mapping[code] for code in mapped
    }

    positive = {
        mapping[code]
        for code, score in mapped.items()
        if score > 0
    }

    highest = {
        mapping[code]
        for code, score in mapped.items()
        if score == maximum
    }

    hyp_codes = {
        code for code in mapped
        if mapping[code] == "HYP"
    }

    positive_hyp = {
        code for code, score in mapped.items()
        if mapping[code] == "HYP" and score > 0
    }

    return {
        "winner_code": winner,
        "reconstructed_label": mapping[winner],
        "maximum_likelihood": maximum,
        "n_statements": len(mapped),
        "n_classes": len(documented),
        "n_positive_classes": len(positive),
        "n_highest_classes": len(highest),
        "multiple_classes": len(documented) > 1,
        "multiple_positive_classes": len(positive) > 1,
        "cross_class_tie": len(highest) > 1,
        "positive_cross_class_tie": (
            maximum > 0 and len(highest) > 1
        ),
        "all_unknown": maximum == 0,
        "documented": "|".join(sorted(documented)),
        "positive": "|".join(sorted(positive)),
        "highest": "|".join(sorted(highest)),
        "hyp_codes": "|".join(sorted(hyp_codes)),
        "positive_hyp_codes": "|".join(sorted(positive_hyp)),
    }


def build_audit():
    cohort = pd.read_csv(MATCHED)

    if not cohort.ecg_id.is_unique:
        raise ValueError("Duplicate ECG IDs.")

    if len(cohort) != 21386:
        raise ValueError("Unexpected matched cohort size.")

    meta = pd.read_csv(
        DATA / "ptbxl_database.csv",
        index_col="ecg_id",
        usecols=[
            "ecg_id",
            "patient_id",
            "strat_fold",
            "scp_codes",
        ],
    )

    if not meta.index.is_unique:
        raise ValueError("Duplicate metadata IDs.")

    meta = meta.loc[cohort.ecg_id]

    np.testing.assert_array_equal(
        meta.patient_id.to_numpy(),
        cohort.patient_id.to_numpy(),
    )

    np.testing.assert_array_equal(
        meta.strat_fold.to_numpy(),
        cohort.strat_fold.to_numpy(),
    )

    statements = pd.read_csv(
        DATA / "scp_statements.csv",
        index_col=0,
    )

    mapping = statements.loc[
        statements.diagnostic.eq(1),
        "diagnostic_class",
    ].dropna().to_dict()

    if set(mapping.values()) != set(CLASSES):
        raise ValueError("Unexpected diagnostic superclasses.")

    rows = [
        parse_codes(raw, mapping)
        for raw in meta.scp_codes
    ]

    # Align the audit to the cohort before comparing assigned and recovered labels.
    audit = pd.concat(
        [
            cohort.reset_index(drop=True),
            pd.DataFrame(rows),
        ],
        axis=1,
    )

    # verify that the original label rule is reproduced exactly
    np.testing.assert_array_equal(
        audit.label.to_numpy(),
        audit.reconstructed_label.to_numpy(),
    )

    audit.to_csv(
        OUTPUT / "recording_label_audit.csv",
        index=False,
    )

    print(
        f"Original labels reproduced for "
        f"{len(audit):,}/{len(audit):,} ECGs."
    )

    return audit, statements


def summarize_labels(audit):
    fields = [
        "multiple_classes",
        "multiple_positive_classes",
        "cross_class_tie",
        "positive_cross_class_tie",
        "all_unknown",
    ]

    rows = []

    for split, group in audit.groupby("split"):
        row = {
            "split": split,
            "ECGs": len(group),
        }

        for field in fields:
            row[field] = int(group[field].sum())

        rows.append(row)

    summary = pd.DataFrame(rows).set_index("split")

    print("\n=== DIAGNOSTIC LABEL AUDIT ===")
    print(summary.to_string())

    summary.to_csv(OUTPUT / "label_summary.csv")

    validation = audit[audit.split.eq("validation")]

    by_class = validation.groupby("label").agg(
        ECGs=("ecg_id", "size"),
        multiple=("multiple_classes", "sum"),
        multiple_positive=("multiple_positive_classes", "sum"),
        tied=("cross_class_tie", "sum"),
        positive_tied=("positive_cross_class_tie", "sum"),
        unknown=("all_unknown", "sum"),
    )

    by_class["multiple_pct"] = (
        100 * by_class.multiple / by_class.ECGs
    )

    by_class["tied_pct"] = (
        100 * by_class.tied / by_class.ECGs
    )

    print("\n=== FOLD 9 AMBIGUITY BY ASSIGNED CLASS ===")
    print(by_class.round(2).to_string())

    by_class.to_csv(OUTPUT / "ambiguity_by_class.csv")

    print("\n=== MOST COMMON HYP COMBINATIONS ===")

    hyp = validation[validation.label.eq("HYP")]

    print(
        hyp.documented.value_counts()
        .head(20)
        .to_string()
    )


def membership(series, labels):
    sets = [
        set(value.split("|")) if value else set()
        for value in series
    ]

    return np.array([
        label in codes
        for label, codes in zip(labels, sets, strict=True)
    ])


def compare_predictions(audit):
    ids, patients, y, predictions = load_predictions()

    validation = audit.set_index("ecg_id").loc[ids]

    if not validation.strat_fold.eq(9).all():
        raise ValueError("Unexpected evaluation fold.")

    np.testing.assert_array_equal(
        validation.patient_id.to_numpy(),
        patients,
    )

    np.testing.assert_array_equal(
        validation.label.to_numpy(),
        CLASSES[y],
    )

    rows = []
    subsets = []
    hyp_rows = []

    groups = {
        "all": np.ones(len(y), dtype=bool),
        "one_documented_class": (
            validation.n_classes.eq(1)
            & ~validation.all_unknown
        ).to_numpy(),
        "multiple_documented_classes": (
            validation.multiple_classes.to_numpy()
        ),
        "unique_positive_maximum": (
            ~validation.cross_class_tie
            & ~validation.all_unknown
        ).to_numpy(),
        "positive_cross_class_tie": (
            validation.positive_cross_class_tie.to_numpy()
        ),
        "all_unknown": validation.all_unknown.to_numpy(),
    }

    assigned_hyp = validation.label.eq("HYP").to_numpy()

    for model in MODELS:
        p = predictions[model]

        # Inspect the runner-up to capture additional supported diagnoses.
        order = np.argsort(
            -p,
            axis=1,
            kind="stable",
        )

        pred = CLASSES[order[:, 0]]
        second = CLASSES[order[:, 1]]

        correct = pred == CLASSES[y]
        incorrect = ~correct

        documented = membership(
            validation.documented,
            pred,
        )

        positive = membership(
            validation.positive,
            pred,
        )

        highest = membership(
            validation.highest,
            pred,
        )

        second_positive = membership(
            validation.positive,
            second,
        )

        known = ~validation.all_unknown.to_numpy()

        rows.append({
            "model": model,
            "correct": int(correct.sum()),
            "errors": int(incorrect.sum()),
            "other_documented": int(
                (incorrect & documented).sum()
            ),
            "other_positive": int(
                (incorrect & positive).sum()
            ),
            "other_tied_maximum": int(
                (incorrect & highest & known).sum()
            ),
            "other_positive_pct_errors": (
                100 * (incorrect & positive).sum()
                / incorrect.sum()
                if incorrect.any() else np.nan
            ),
            "second_is_additional_positive": int(
                (
                    second_positive
                    & (second != CLASSES[y])
                ).sum()
            ),
        })

        for name, mask in groups.items():
            if not mask.any():
                continue

            recalls = []

            for label in CLASSES:
                actual = mask & (CLASSES[y] == label)

                if actual.any():
                    recalls.append(correct[actual].mean())

            subsets.append({
                "model": model,
                "subset": name,
                "ECGs": int(mask.sum()),
                "accuracy": correct[mask].mean(),
                "classes_present": len(recalls),
                "balanced_acc": (
                    np.mean(recalls)
                    if len(recalls) == len(CLASSES)
                    else np.nan
                ),
            })

        for label in CLASSES:
            if label == "HYP":
                continue

            mask = assigned_hyp & (pred == label)

            hyp_rows.append({
                "model": model,
                "predicted": label,
                "errors": int(mask.sum()),
                "also_documented": int(
                    (mask & documented).sum()
                ),
                "also_positive": int(
                    (mask & positive).sum()
                ),
                "also_tied_maximum": int(
                    (mask & highest & known).sum()
                ),
            })

    comparison = pd.DataFrame(rows).set_index("model")
    subsets = pd.DataFrame(subsets)
    hyp_errors = pd.DataFrame(hyp_rows)

    print("\n=== APPARENT ERRORS WITH OTHER LABELS ===")
    print(comparison.round(2).to_string())

    print("\n=== ACCURACY BY LABEL SUBSET ===")

    print(
        subsets.pivot(
            index="model",
            columns="subset",
            values="accuracy",
        ).round(4).to_string()
    )

    print("\n=== TCG HYP ERRORS ===")

    print(
        hyp_errors[
            hyp_errors.model.eq("TCG_QRS_T")
        ].to_string(index=False)
    )

    comparison.to_csv(
        OUTPUT / "alternative_label_agreement.csv"
    )

    subsets.to_csv(
        OUTPUT / "performance_by_label_subset.csv",
        index=False,
    )

    hyp_errors.to_csv(
        OUTPUT / "hyp_error_audit.csv",
        index=False,
    )

    return validation, predictions


def hyp_subtypes(validation, predictions, statements):
    hyp_codes = statements.index[
        statements.diagnostic.eq(1)
        & statements.diagnostic_class.eq("HYP")
    ]

    rows = []

    assigned = validation.label.eq("HYP").to_numpy()

    # Subtype counts overlap when an ECG carries multiple hypertrophy codes.
    for code in hyp_codes:
        present = validation.hyp_codes.map(
            lambda value: code in value.split("|")
        ).to_numpy()

        known = validation.positive_hyp_codes.map(
            lambda value: code in value.split("|")
        ).to_numpy()

        for model in MODELS:
            p = predictions[model]
            pred = CLASSES[p.argmax(axis=1)]

            group = assigned & present

            rows.append({
                "model": model,
                "code": code,
                "documented": int(present.sum()),
                "positive_likelihood": int(known.sum()),
                "assigned_HYP": int(group.sum()),
                "correct_HYP": int(
                    (group & (pred == "HYP")).sum()
                ),
                "predicted_NORM": int(
                    (group & (pred == "NORM")).sum()
                ),
                "HYP_recall": (
                    (pred[group] == "HYP").mean()
                    if group.any() else np.nan
                ),
                "mean_HYP_probability": (
                    p[group, list(CLASSES).index("HYP")].mean()
                    if group.any() else np.nan
                ),
            })

    results = pd.DataFrame(rows)

    print("\n=== HYP SUBTYPE DISTRIBUTION ===")

    print(
        results[
            results.model.eq("TCG_QRS_T")
        ][
            [
                "code",
                "documented",
                "positive_likelihood",
                "assigned_HYP",
                "correct_HYP",
                "predicted_NORM",
                "HYP_recall",
            ]
        ].round(4).to_string(index=False)
    )

    print("\n=== HYP RECALL BY SUBTYPE ===")

    print(
        results.pivot(
            index="model",
            columns="code",
            values="HYP_recall",
        ).round(4).to_string()
    )

    results.to_csv(
        OUTPUT / "hyp_subtype_results.csv",
        index=False,
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    audit, statements = build_audit()

    summarize_labels(audit)

    validation, predictions = compare_predictions(audit)

    hyp_subtypes(
        validation,
        predictions,
        statements,
    )

    print(f"\nDONE | {OUTPUT}")


if __name__ == "__main__":
    main()