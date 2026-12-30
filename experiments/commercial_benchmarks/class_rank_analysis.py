"""Measure reference class ranks and prediction margins."""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.commercial_benchmarks.matched_statistics import (
    CLASSES,
    MODELS,
    load_predictions,
)


OUTPUT = Path("results/class_rank_analysis")

GAPS = (0.05, 0.10, 0.20)


def analyze(model, y, p):
    n = len(y)
    rows = np.arange(n)

    # retain deterministic class order for tied probabilities
    order = np.argsort(-p, axis=1, kind="stable")

    pred = order[:, 0]
    second = order[:, 1]

    np.testing.assert_array_equal(
        pred,
        p.argmax(axis=1),
    )

    rank = np.argmax(
        order == y[:, None],
        axis=1,
    ) + 1

    true_score = p[rows, y]
    winning_score = p[rows, pred]
    second_score = p[rows, second]

    # The deficit uses the reference score. The margin uses the runner-up.
    deficit = winning_score - true_score
    margin = winning_score - second_score

    np.testing.assert_array_equal(
        rank == 1,
        pred == y,
    )

    if not ((rank >= 1) & (rank <= len(CLASSES))).all():
        raise ValueError("Invalid class ranking.")

    if not (deficit >= -1e-12).all():
        raise ValueError("Negative reference-score deficit.")

    # smallest multiplier needed to reach the winning score
    # A zero reference score cannot overtake the winner by finite rescaling.
    required_multiplier = np.divide(
        winning_score,
        true_score,
        out=np.full(n, np.inf),
        where=true_score > 0,
    )

    summary = []
    errors = []

    for i, label in enumerate(CLASSES):
        actual = y == i
        incorrect = actual & (pred != i)

        support = int(actual.sum())
        missed = int(incorrect.sum())

        ranks = np.bincount(
            rank[actual],
            minlength=len(CLASSES) + 1,
        )[1:]

        if ranks.sum() != support:
            raise ValueError("Rank count mismatch.")

        record = {
            "model": model,
            "class": label,
            "support": support,
            "correct": int(ranks[0]),
            "missed": missed,
            "top1": (rank[actual] == 1).mean(),
            "top2": (rank[actual] <= 2).mean(),
            "top3": (rank[actual] <= 3).mean(),
            "mean_rank": rank[actual].mean(),
            "mean_reciprocal_rank": (
                1 / rank[actual]
            ).mean(),
            "median_reference_score": np.median(
                true_score[actual]
            ),
            "median_error_deficit": (
                np.median(deficit[incorrect])
                if missed else np.nan
            ),
            "median_required_multiplier": (
                np.median(required_multiplier[incorrect])
                if missed else np.nan
            ),
        }

        for j, count in enumerate(ranks, 1):
            record[f"rank_{j}"] = int(count)

        for gap in GAPS:
            record[f"within_{int(gap * 100)}pp"] = int(
                (deficit[incorrect] <= gap).sum()
            )

        summary.append(record)

        # characterize each direction of misclassification
        for j, predicted_label in enumerate(CLASSES):
            if i == j:
                continue

            mask = actual & (pred == j)

            if not mask.any():
                continue

            errors.append({
                "model": model,
                "reference": label,
                "predicted": predicted_label,
                "count": int(mask.sum()),
                "reference_rank_2": int(
                    (rank[mask] == 2).sum()
                ),
                "median_reference_score": np.median(
                    true_score[mask]
                ),
                "median_winning_score": np.median(
                    winning_score[mask]
                ),
                "median_deficit": np.median(
                    deficit[mask]
                ),
            })

    details = pd.DataFrame({
        "model": model,
        "reference": CLASSES[y],
        "predicted": CLASSES[pred],
        "second_prediction": CLASSES[second],
        "reference_rank": rank,
        "reference_score": true_score,
        "winning_score": winning_score,
        "second_score": second_score,
        "winning_margin": margin,
        "reference_deficit": deficit,
        "required_multiplier": required_multiplier,
    })

    return summary, errors, details


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    ids, patients, y, predictions = load_predictions()

    print(
        f"Matched cohort: {len(ids):,} ECGs | "
        f"{len(np.unique(patients)):,} patients"
    )

    summaries = []
    errors = []
    details = []

    for model in MODELS:
        summary, error, detail = analyze(
            model,
            y,
            predictions[model],
        )

        detail.insert(0, "ecg_id", ids)
        detail.insert(1, "patient_id", patients)

        summaries.extend(summary)
        errors.extend(error)
        details.append(detail)

    summary = pd.DataFrame(summaries)
    errors = pd.DataFrame(errors)
    details = pd.concat(details, ignore_index=True)

    summary.to_csv(
        OUTPUT / "class_rank_summary.csv",
        index=False,
    )

    errors.to_csv(
        OUTPUT / "misclassification_directions.csv",
        index=False,
    )

    details.to_csv(
        OUTPUT / "per_ecg_rankings.csv",
        index=False,
    )

    tcg = summary[
        summary.model.eq("TCG_QRS_T")
    ].set_index("class")

    print("\n=== TCG REFERENCE CLASS RANKINGS ===")

    print(
        tcg[
            [
                "support",
                "rank_1",
                "rank_2",
                "rank_3",
                "rank_4",
                "rank_5",
            ]
        ].to_string()
    )

    print("\n=== TCG TOP-K PERFORMANCE ===")

    print(
        tcg[
            [
                "top1",
                "top2",
                "top3",
                "mean_rank",
                "mean_reciprocal_rank",
            ]
        ].round(4).to_string()
    )

    print("\n=== TCG ERROR PROXIMITY ===")

    print(
        tcg[
            [
                "missed",
                "within_5pp",
                "within_10pp",
                "within_20pp",
                "median_error_deficit",
                "median_required_multiplier",
            ]
        ].round(4).to_string()
    )

    print("\n=== HYP COMPARISON ACROSS METHODS ===")

    hyp = summary[
        summary["class"].eq("HYP")
    ].set_index("model")

    print(
        hyp[
            [
                "rank_1",
                "rank_2",
                "rank_3",
                "rank_4",
                "rank_5",
                "top2",
                "median_error_deficit",
            ]
        ].round(4).to_string()
    )

    print("\n=== TCG HYP MISCLASSIFICATIONS ===")

    hyp_errors = errors[
        errors.model.eq("TCG_QRS_T")
        & errors.reference.eq("HYP")
    ]

    print(
        hyp_errors[
            [
                "predicted",
                "count",
                "reference_rank_2",
                "median_reference_score",
                "median_winning_score",
                "median_deficit",
            ]
        ].round(4).to_string(index=False)
    )

    print("\n=== MACRO TOP-K COMPARISON ===")

    macro = summary.groupby("model")[
        [
            "top1",
            "top2",
            "top3",
            "mean_reciprocal_rank",
        ]
    ].mean()

    print(macro.round(5).to_string())

    macro.to_csv(OUTPUT / "macro_rank_metrics.csv")

    print(f"\nDONE | {OUTPUT}")


if __name__ == "__main__":
    main()