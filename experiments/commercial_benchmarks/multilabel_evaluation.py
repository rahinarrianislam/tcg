"""Evaluate predictions against overlapping diagnostic labels."""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

from experiments.commercial_benchmarks.matched_statistics import (
    CLASSES,
    MODELS,
    load_predictions,
)


AUDIT = Path(
    "results/diagnostic_label_audit/recording_label_audit.csv"
)

OUTPUT = Path("results/multilabel_evaluation")

N_BOOT = 10000
NORMAL = list(CLASSES).index("NORM")
HYP = list(CLASSES).index("HYP")


def membership(series, classes):
    sets = [
        set(value.split("|")) if value else set()
        for value in series
    ]

    return np.array([
        [label in labels for label in classes]
        for labels in sets
    ], dtype=bool)


def load_data():
    ids, patients, y, predictions = load_predictions()

    audit = pd.read_csv(
        AUDIT,
        keep_default_na=False,
    )

    if not audit.ecg_id.is_unique:
        raise ValueError("Duplicate audit IDs.")

    audit = audit.set_index("ecg_id").loc[ids]

    np.testing.assert_array_equal(
        audit.patient_id.to_numpy(),
        patients,
    )

    np.testing.assert_array_equal(
        audit.label.to_numpy(),
        CLASSES[y],
    )

    if not audit.strat_fold.eq(9).all():
        raise ValueError("Unexpected evaluation fold.")

    positive = membership(audit.positive, CLASSES)
    highest = membership(audit.highest, CLASSES)
    documented = membership(audit.documented, CLASSES)

    known = audit.maximum_likelihood.to_numpy() > 0

    np.testing.assert_array_equal(
        positive.any(axis=1),
        known,
    )

    rows = np.arange(len(y))

    # The assigned label must be among the maximum-likelihood alternatives.
    if not highest[rows, y].all():
        raise ValueError("Invalid original label assignment.")

    if not positive[rows[known], y[known]].all():
        raise ValueError("Missing positive assigned label.")

    np.testing.assert_equal(known.sum(), 2145)

    np.testing.assert_equal(
        ((highest.sum(axis=1) > 1) & known).sum(),
        300,
    )

    np.testing.assert_equal(
        (positive.sum(axis=1) > 1).sum(),
        502,
    )

    return (
        audit,
        patients,
        y,
        predictions,
        positive,
        highest,
        documented,
        known,
    )


def macro_recall(y, pred, mask, classes):
    recalls = []

    # Restrict each recall denominator to reference cases inside this subset.
    for c in classes:
        selected = mask & (y == c)

        if not selected.any():
            return np.nan

        recalls.append(
            (pred[selected] == c).mean()
        )

    return np.mean(recalls)


def agreement_analysis(
    y,
    predictions,
    positive,
    highest,
    known,
):
    rows = np.arange(len(y))
    results = []
    hits = {}

    for model in MODELS:
        p = predictions[model]
        pred = p.argmax(axis=1)

        original = pred == y

        # accept any class tied for the highest positive likelihood
        tied = highest[rows, pred] & known
        alternative = positive[rows, pred]

        if not (tied <= alternative).all():
            raise ValueError("Invalid label membership.")

        hits[model] = tied[known]

        results.append({
            "model": model,
            "ECGs": int(known.sum()),
            "original_correct": int(original[known].sum()),
            "tie_aware_correct": int(tied.sum()),
            "any_positive_correct": int(alternative.sum()),
            "original_agreement": original[known].mean(),
            "tie_aware_agreement": tied[known].mean(),
            "any_positive_agreement": alternative[known].mean(),
            "additional_tied": int(
                (tied & ~original).sum()
            ),
            "additional_positive": int(
                (alternative & ~original).sum()
            ),
        })

    results = pd.DataFrame(results).set_index("model")

    print("\n=== LABEL AGREEMENT ===")
    print(results.round(5).to_string())

    results.to_csv(OUTPUT / "label_agreement.csv")

    return hits


def subset_analysis(
    y,
    predictions,
    positive,
    highest,
    documented,
    known,
):
    disease = y != NORMAL

    disease_classes = [
        i for i in range(len(CLASSES))
        if i != NORMAL
    ]

    groups = {
        "all_known": known,
        "one_documented": (
            known & (documented.sum(axis=1) == 1)
        ),
        "multiple_positive": (
            positive.sum(axis=1) > 1
        ),
        "unique_maximum": (
            known & (highest.sum(axis=1) == 1)
        ),
        "tied_maximum": (
            known & (highest.sum(axis=1) > 1)
        ),
    }

    results = []

    for model in MODELS:
        pred = predictions[model].argmax(axis=1)

        for name, mask in groups.items():
            abnormal = mask & disease

            results.append({
                "model": model,
                "subset": name,
                "ECGs": int(mask.sum()),
                "disease_ECGs": int(abnormal.sum()),
                "accuracy": (
                    pred[mask] == y[mask]
                ).mean(),
                "balanced_accuracy": macro_recall(
                    y,
                    pred,
                    mask,
                    range(len(CLASSES)),
                ),
                "disease_exact_accuracy": (
                    pred[abnormal] == y[abnormal]
                ).mean(),
                "disease_macro_recall": macro_recall(
                    y,
                    pred,
                    abnormal,
                    disease_classes,
                ),
                "disease_called_normal": (
                    pred[abnormal] == NORMAL
                ).mean(),
            })

    results = pd.DataFrame(results)

    results.to_csv(
        OUTPUT / "subset_performance.csv",
        index=False,
    )

    for metric in (
        "balanced_accuracy",
        "disease_exact_accuracy",
        "disease_macro_recall",
        "disease_called_normal",
    ):
        print(f"\n=== {metric.upper()} ===")

        print(
            results.pivot(
                index="model",
                columns="subset",
                values=metric,
            ).round(4).to_string()
        )


def multilabel_ranking(
    predictions,
    positive,
    documented,
    known,
):
    results = []

    # Rank classes within each ECG to assess coverage of additional diagnoses.
    for model in MODELS:
        p = predictions[model]

        for c, label in enumerate(CLASSES):
            # exclude class-specific unknown-only statements
            eligible = known & (
                positive[:, c] | ~documented[:, c]
            )

            target = positive[eligible, c]
            scores = p[eligible, c]

            if np.unique(target).size != 2:
                raise ValueError(
                    f"Missing binary outcome for {label}"
                )

            results.append({
                "model": model,
                "class": label,
                "eligible": int(eligible.sum()),
                "positive": int(target.sum()),
                "prevalence": target.mean(),
                "AUROC": roc_auc_score(
                    target,
                    scores,
                ),
                "AP": average_precision_score(
                    target,
                    scores,
                ),
            })

    results = pd.DataFrame(results)

    results.to_csv(
        OUTPUT / "multilabel_ranking.csv",
        index=False,
    )

    print("\n=== MULTILABEL RANKING AUROC ===")

    print(
        results.pivot(
            index="model",
            columns="class",
            values="AUROC",
        ).round(5).to_string()
    )

    print("\n=== MULTILABEL RANKING AP ===")

    print(
        results.pivot(
            index="model",
            columns="class",
            values="AP",
        ).round(5).to_string()
    )

    macro = results.groupby("model")[
        ["AUROC", "AP"]
    ].mean()

    print("\n=== MULTILABEL MACRO RANKING ===")
    print(macro.round(5).to_string())

    macro.to_csv(OUTPUT / "multilabel_macro.csv")


def hypertrophy_analysis(
    audit,
    y,
    predictions,
    positive,
):
    lvh = audit.positive_hyp_codes.map(
        lambda value: "LVH" in value.split("|")
    ).to_numpy()

    hyp = positive[:, HYP]

    np.testing.assert_equal(lvh.sum(), 210)

    groups = {
        "assigned_HYP": y == HYP,
        "all_positive_HYP": hyp,
        "all_positive_LVH": lvh,
        "LVH_assigned_HYP": lvh & (y == HYP),
        "LVH_assigned_other": lvh & (y != HYP),
    }

    results = []

    for model in MODELS:
        p = predictions[model]

        order = np.argsort(
            -p,
            axis=1,
            kind="stable",
        )

        pred = order[:, 0]

        for name, mask in groups.items():
            if not mask.any():
                continue

            results.append({
                "model": model,
                "group": name,
                "ECGs": int(mask.sum()),
                "called_HYP": int(
                    (pred[mask] == HYP).sum()
                ),
                "called_NORM": int(
                    (pred[mask] == NORMAL).sum()
                ),
                "HYP_top1": (
                    pred[mask] == HYP
                ).mean(),
                "HYP_top2": (
                    order[mask, :2] == HYP
                ).any(axis=1).mean(),
                "median_HYP_score": np.median(
                    p[mask, HYP]
                ),
            })

    results = pd.DataFrame(results)

    results.to_csv(
        OUTPUT / "hypertrophy_detection.csv",
        index=False,
    )

    print("\n=== TCG HYPERTROPHY DETECTION ===")

    print(
        results[
            results.model.eq("TCG_QRS_T")
        ].round(4).to_string(index=False)
    )

    print("\n=== HYP TOP-1 RATE ON ALL LVH RECORDINGS ===")

    print(
        results[
            results.group.eq("all_positive_LVH")
        ].round(4).to_string(index=False)
    )


def paired_bootstrap(patients, hits):
    group, unique = pd.factorize(patients)

    if group.min() < 0:
        raise ValueError("Missing patient IDs.")

    n = len(unique)
    counts = np.bincount(group)

    rng = np.random.default_rng(42)

    competitors = [
        model for model in MODELS
        if model != "TCG_QRS_T"
    ]

    reference = hits["TCG_QRS_T"].astype(float)

    # retain complete ECG histories when resampling patients
    # Compute paired differences before grouping repeated ECGs by patient.
    differences = np.column_stack([
        reference - hits[model].astype(float)
        for model in competitors
    ])

    # Preserve both the gain and the number of recordings contributed by each patient.
    totals = np.column_stack([
        np.bincount(
            group,
            weights=differences[:, j],
            minlength=n,
        )
        for j in range(len(competitors))
    ])

    samples = np.empty(
        (N_BOOT, len(competitors))
    )

    for first in range(0, N_BOOT, 100):
        size = min(100, N_BOOT - first)

        draw = rng.integers(
            n,
            size=(size, n),
        )

        samples[first:first + size] = (
            totals[draw].sum(axis=1)
            / counts[draw].sum(axis=1)[:, None]
        )

        if (first + size) % 1000 == 0:
            print(
                f"Bootstrap {first + size}/{N_BOOT}",
                flush=True,
            )

    # Bonferroni adjustment across six comparisons
    tail = 0.025 / len(competitors)

    rows = []

    for j, competitor in enumerate(competitors):
        lo, hi = np.quantile(
            samples[:, j],
            [0.025, 0.975],
        )

        adjusted_lo, adjusted_hi = np.quantile(
            samples[:, j],
            [tail, 1 - tail],
        )

        rows.append({
            "competitor": competitor,
            "difference_pp": 100 * differences[:, j].mean(),
            "lower_95_pp": 100 * lo,
            "upper_95_pp": 100 * hi,
            "adjusted_lower_pp": 100 * adjusted_lo,
            "adjusted_upper_pp": 100 * adjusted_hi,
            "adjusted_excludes_zero": (
                adjusted_lo > 0 or adjusted_hi < 0
            ),
        })

    results = pd.DataFrame(rows)

    print("\n=== PAIRED TIE-AWARE AGREEMENT ===")
    print("Positive differences favor TCG.")

    print(
        results.round(4).to_string(index=False)
    )

    results.to_csv(
        OUTPUT / "tie_aware_bootstrap.csv",
        index=False,
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    (
        audit,
        patients,
        y,
        predictions,
        positive,
        highest,
        documented,
        known,
    ) = load_data()

    print(
        f"Fold 9: {len(y):,} ECGs | "
        f"{len(np.unique(patients)):,} patients"
    )

    print(
        f"Known diagnostic likelihood: "
        f"{known.sum():,} ECGs"
    )

    hits = agreement_analysis(
        y,
        predictions,
        positive,
        highest,
        known,
    )

    subset_analysis(
        y,
        predictions,
        positive,
        highest,
        documented,
        known,
    )

    multilabel_ranking(
        predictions,
        positive,
        documented,
        known,
    )

    hypertrophy_analysis(
        audit,
        y,
        predictions,
        positive,
    )

    paired_bootstrap(
        patients[known],
        hits,
    )

    print(f"\nDONE | {OUTPUT}")


if __name__ == "__main__":
    main()