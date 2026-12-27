"""Compare TCG classifications against native GE interpretations."""

from pathlib import Path
from time import perf_counter
from datetime import datetime

import ast
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


M1 = Path(
    "results/matched_multilabel_v1/5447dcf584a2d1c821ac"
)

GE_FILE = Path(
    "ptbxl_plus/12sl_statements.csv"
)

METADATA = Path(
    "ptb-xl/1.0.3/ptbxl_database.csv"
)

OUTPUT = (
    Path("results/ge_direct_comparison_v1")
    / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

CLASSES = (
    "CD",
    "HYP",
    "MI",
    "NORM",
    "STTC",
)

MODELS = (
    "TCG_QRS_T",
    "TCG_ALL_GROUPED",
    "TCG_ALL_HYBRID",
)

NORMAL = CLASSES.index("NORM")

OVERALL_CODES = {
    "NML",
    "ABR",
    "BORDE",
    "AB",
}

RULES = {
    "strict": {"NML"},
    "inclusive": {"NML", "ABR"},
}

THRESHOLD = 0.5
N_BOOT = 10000
BATCH = 128
SEED = 42

METRICS = (
    "accuracy",
    "balanced_accuracy",
    "normal_F1",
    "normal_precision",
    "normal_recall",
    "abnormal_recall",
    "false_normal_rate",
    "false_abnormal_rate",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def parse_report(value):
    # Preserve missing interpretations separately from parsed diagnostic statements.
    if pd.isna(value) or not str(value).strip():
        return []

    pairs = ast.literal_eval(str(value))

    require(
        isinstance(pairs, (list, tuple)),
        "Unexpected GE statement structure.",
    )

    parsed = []

    for pair in pairs:
        require(
            isinstance(pair, (list, tuple))
            and len(pair) == 2,
            f"Invalid GE statement: {pair}",
        )

        code, score = pair

        score = float(score)

        require(
            np.isfinite(score),
            "Nonfinite GE statement score.",
        )

        parsed.append(
            (str(code).strip(), score)
        )

    return parsed


def load_predictions():
    # Recover saved model predictions for matched-recording comparisons.
    reference = None
    predictions = {}

    for name in MODELS:
        path = M1 / f"{name}_ensemble.npz"

        require(
            path.exists(),
            f"Missing prediction archive: {path}",
        )

        with np.load(path, allow_pickle=False) as z:
            ids = z["ecg_id"].copy()
            patients = z["patient_id"].copy()
            actual = z["actual"].copy()
            eligible = z["eligible"].copy()
            probabilities = z["probabilities"].copy()
            classes = z["classes"].copy()

        np.testing.assert_array_equal(
            classes,
            CLASSES,
        )

        require(
            probabilities.shape == (2146, 5),
            f"Unexpected shape: {name}",
        )

        require(
            actual.shape == probabilities.shape
            and eligible.shape == probabilities.shape,
            "Target shape mismatch.",
        )

        require(
            np.unique(ids).size == 2146,
            "Duplicate ECG IDs.",
        )

        require(
            np.unique(patients).size == 1917,
            "Unexpected patient count.",
        )

        require(
            np.isfinite(probabilities).all(),
            f"Nonfinite scores: {name}",
        )

        require(
            (
                (probabilities >= 0)
                & (probabilities <= 1)
            ).all(),
            f"Invalid probabilities: {name}",
        )

        order = np.argsort(ids)

        ids = ids[order]
        patients = patients[order]
        actual = actual[order]
        eligible = eligible[order]
        probabilities = probabilities[order]

        if reference is None:
            reference = (
                ids,
                patients,
                actual,
                eligible,
            )

        for observed, expected in zip(
            (ids, patients, actual, eligible),
            reference,
        ):
            np.testing.assert_array_equal(
                observed,
                expected,
            )

        predictions[name] = probabilities

        print(f"PASS | {name}")

    ids, patients, actual, eligible = reference

    require(
        int(eligible[:, NORMAL].sum()) == 2145,
        "Unexpected NORM eligibility.",
    )

    require(
        int(actual[:, NORMAL].sum()) == 955,
        "Unexpected NORM positive count.",
    )

    return (
        ids,
        patients,
        actual,
        eligible,
        predictions,
    )


def load_ge(ids, patients):
    # Align native GE interpretations with ECG and patient identifiers.
    metadata = pd.read_csv(
        METADATA,
        index_col="ecg_id",
        usecols=[
            "ecg_id",
            "patient_id",
            "strat_fold",
        ],
    )

    require(
        metadata.index.is_unique,
        "Duplicate PTB-XL metadata IDs.",
    )

    matched = metadata.loc[ids]

    np.testing.assert_array_equal(
        matched.patient_id.to_numpy(),
        patients,
    )

    require(
        matched.strat_fold.eq(9).all(),
        "Non-validation ECG detected.",
    )

    ge = pd.read_csv(
        GE_FILE,
        low_memory=False,
    ).set_index("ecg_id")

    require(
        ge.index.is_unique,
        "Duplicate GE report IDs.",
    )

    require(
        "statements_ext" in ge.columns,
        "Missing GE interpretation field.",
    )

    rows = []

    for ecg_id in ids:
        if ecg_id not in ge.index:
            rows.append({
                "ecg_id": ecg_id,
                "status": "missing_report",
                "overall": "",
                "statement_count": 0,
            })

            continue

        report = parse_report(
            ge.loc[ecg_id, "statements_ext"]
        )

        explicit = {
            code
            for code, score in report
            if score == 100
        }

        overall = explicit & OVERALL_CODES

        if not report:
            status = "empty_report"

        elif len(overall) == 0:
            status = "no_overall_code"

        elif len(overall) > 1:
            status = "conflicting_overall_codes"

        else:
            status = "mapped"

        rows.append({
            "ecg_id": ecg_id,
            "status": status,
            "overall": "|".join(sorted(overall)),
            "statement_count": len(report),
        })

    frame = pd.DataFrame(rows)

    np.testing.assert_array_equal(
        frame.ecg_id.to_numpy(),
        ids,
    )

    return frame


def metrics(y, pred):
    # Derive binary classification metrics from a fixed confusion matrix ordering.
    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    require(
        tp + fn > 0 and tn + fp > 0,
        "Missing reference outcome.",
    )

    return {
        "ECGs": len(y),
        "reference_normal": int(tp + fn),
        "reference_non_normal": int(tn + fp),
        "predicted_normal": int(tp + fp),

        "accuracy": accuracy_score(
            y,
            pred,
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y,
            pred,
        ),

        "normal_F1": f1_score(
            y,
            pred,
            zero_division=0,
        ),

        "normal_precision": precision_score(
            y,
            pred,
            zero_division=0,
        ),

        "normal_recall": recall_score(
            y,
            pred,
            zero_division=0,
        ),

        "abnormal_recall": tn / (tn + fp),

        "false_normal_rate": fp / (tn + fp),

        "false_abnormal_rate": fn / (tp + fn),

        "correct_normal": int(tp),
        "correct_non_normal": int(tn),
        "false_normal": int(fp),
        "false_abnormal": int(fn),
    }


def calculate(counts):
    # Compute metrics from aggregated counts for repeated statistical calculations.
    tp = counts[..., 0]
    fp = counts[..., 1]
    fn = counts[..., 2]
    tn = counts[..., 3]

    total = tp + fp + fn + tn

    require(
        ((tp + fn) > 0).all()
        and ((tn + fp) > 0).all(),
        "Bootstrap draw missing an outcome.",
    )

    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    precision = np.divide(
        tp,
        tp + fp,
        out=np.zeros_like(tp),
        where=(tp + fp) > 0,
    )

    f1 = np.divide(
        2 * tp,
        2 * tp + fp + fn,
        out=np.zeros_like(tp),
        where=(2 * tp + fp + fn) > 0,
    )

    return np.stack(
        [
            (tp + tn) / total,
            (sensitivity + specificity) / 2,
            f1,
            precision,
            sensitivity,
            specificity,
            fp / (tn + fp),
            fn / (tp + fn),
        ],
        axis=-1,
    )


def bootstrap(y, patients, predictions, rule):
    # Keep model comparisons paired through patient-level resampling.
    names = list(predictions)

    pred = np.stack(
        [predictions[name] for name in names],
        axis=1,
    ).astype(bool)

    truth = y.astype(bool)[:, None]

    counts = np.stack(
        [
            pred & truth,
            pred & ~truth,
            ~pred & truth,
            ~pred & ~truth,
        ],
        axis=-1,
    )

    group, unique = pd.factorize(patients)

    n = len(unique)

    aggregated = np.zeros(
        (n, len(names), 4),
        dtype=np.float64,
    )

    np.add.at(
        aggregated,
        group,
        counts,
    )

    base = calculate(
        aggregated.sum(axis=0)
    )

    for j, name in enumerate(names):
        expected = metrics(
            y,
            predictions[name],
        )

        np.testing.assert_allclose(
            base[j],
            [expected[k] for k in METRICS],
            atol=1e-12,
            rtol=1e-12,
        )

    print(f"PASS | {rule} bootstrap verification")

    rng = np.random.default_rng(SEED)

    draws = np.empty(
        (N_BOOT, len(names), len(METRICS))
    )

    flat = aggregated.reshape(n, -1)

    for start in range(0, N_BOOT, BATCH):
        stop = min(start + BATCH, N_BOOT)

        weights = rng.multinomial(
            n,
            np.full(n, 1 / n),
            size=stop - start,
        )

        sampled = (weights @ flat).reshape(
            stop - start,
            len(names),
            4,
        )

        draws[start:stop] = calculate(sampled)

    ge_index = names.index("GE_12SL")

    rows = []

    # Adjust across models, mapping rules and metrics.
    family_size = (
        len(MODELS)
        * len(RULES)
        * len(METRICS)
    )

    tail = 0.025 / family_size

    for name in MODELS:
        j = names.index(name)

        for k, metric in enumerate(METRICS):
            difference = (
                base[j, k]
                - base[ge_index, k]
            )

            delta = (
                draws[:, j, k]
                - draws[:, ge_index, k]
            )

            lo, hi, adj_lo, adj_hi = np.quantile(
                delta,
                [
                    0.025,
                    0.975,
                    tail,
                    1 - tail,
                ],
            )

            lower_better = metric in (
                "false_normal_rate",
                "false_abnormal_rate",
            )

            rows.append({
                "rule": rule,
                "model": name,
                "metric": metric,
                "TCG_minus_GE": difference,
                "lower_95": lo,
                "upper_95": hi,
                "adjusted_lower": adj_lo,
                "adjusted_upper": adj_hi,
                "family_size": family_size,
                "adjusted_excludes_zero": (
                    adj_lo > 0 or adj_hi < 0
                ),
                "significantly_favors_TCG": (
                    adj_hi < 0
                    if lower_better
                    else adj_lo > 0
                ),
            })

    return pd.DataFrame(rows)


def main():
    started = perf_counter()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== M5A DIRECT GE 12SL COMPARISON ===")

    ids, patients, actual, eligible, scores = (
        load_predictions()
    )

    ge = load_ge(ids, patients)

    print("\n=== GE REPORT COVERAGE ===")
    print(ge.status.value_counts().to_string())

    print("\n=== GE OVERALL INTERPRETATIONS ===")

    print(
        ge.overall.replace(
            "",
            "(unmapped)",
        ).value_counts().to_string()
    )

    ge.to_csv(
        OUTPUT / "ge_report_coverage.csv",
        index=False,
    )

    mask = (
        ge.status.eq("mapped").to_numpy()
        & eligible[:, NORMAL].astype(bool)
    )

    require(
        mask.any(),
        "No evaluable GE reports.",
    )

    y = actual[mask, NORMAL].astype(bool)

    selected_patients = patients[mask]

    print("\n=== MATCHED EVALUATION COHORT ===")
    print(f"Fold 9 ECGs: {len(ids):,}")
    print(f"Evaluable ECGs: {mask.sum():,}")
    print(f"Excluded ECGs: {(~mask).sum():,}")

    print(
        f"Patients: "
        f"{np.unique(selected_patients).size:,}"
    )

    print(f"Reference NORM: {y.sum():,}")
    print(f"Reference non-NORM: {(~y).sum():,}")

    all_metrics = []
    all_bootstrap = []
    all_errors = []
    all_discordance = []

    for rule, normal_codes in RULES.items():
        print(f"\n=== {rule.upper()} GE MAPPING ===")

        ge_pred = (
            ge.overall.isin(normal_codes)
            .to_numpy()[mask]
        )

        predictions = {
            "GE_12SL": ge_pred,
        }

        for name, p in scores.items():
            predictions[name] = (
                p[mask, NORMAL] >= THRESHOLD
            )

        rows = []

        for name, pred in predictions.items():
            rows.append({
                "rule": rule,
                "model": name,
                **metrics(y, pred),
            })

        table = pd.DataFrame(rows)

        print(
            table.round(6).to_string(index=False)
        )

        all_metrics.extend(rows)

        for name in MODELS:
            pred = predictions[name]

            ge_correct = ge_pred == y
            tcg_correct = pred == y

            all_discordance.append({
                "rule": rule,
                "model": name,

                "both_correct": int(
                    (ge_correct & tcg_correct).sum()
                ),

                "TCG_only_correct": int(
                    (tcg_correct & ~ge_correct).sum()
                ),

                "GE_only_correct": int(
                    (ge_correct & ~tcg_correct).sum()
                ),

                "both_wrong": int(
                    (~ge_correct & ~tcg_correct).sum()
                ),

                "GE_false_normal_rescued_by_TCG": int(
                    (
                        ~y
                        & ge_pred
                        & ~pred
                    ).sum()
                ),

                "TCG_false_normal_rescued_by_GE": int(
                    (
                        ~y
                        & pred
                        & ~ge_pred
                    ).sum()
                ),
            })

            for c, label in enumerate(CLASSES):
                if c == NORMAL:
                    continue

                positive = (
                    actual[mask, c].astype(bool)
                    & eligible[mask, c].astype(bool)
                    & ~y
                )

                support = int(positive.sum())

                if support == 0:
                    continue

                all_errors.append({
                    "rule": rule,
                    "model": name,
                    "class": label,
                    "positive_ECGs": support,

                    "GE_false_normal": int(
                        ge_pred[positive].sum()
                    ),

                    "TCG_false_normal": int(
                        pred[positive].sum()
                    ),

                    "GE_false_normal_pct": (
                        100 * ge_pred[positive].mean()
                    ),

                    "TCG_false_normal_pct": (
                        100 * pred[positive].mean()
                    ),
                })

        print("\nRunning 10,000 patient-bootstrap draws...")

        comparison = bootstrap(
            y,
            selected_patients,
            predictions,
            rule,
        )

        all_bootstrap.append(comparison)

    overall = pd.DataFrame(all_metrics)

    results = pd.concat(
        all_bootstrap,
        ignore_index=True,
    )

    errors = pd.DataFrame(all_errors)

    discordance = pd.DataFrame(all_discordance)

    overall.to_csv(
        OUTPUT / "overall_results.csv",
        index=False,
    )

    results.to_csv(
        OUTPUT / "paired_bootstrap.csv",
        index=False,
    )

    errors.to_csv(
        OUTPUT / "false_normal_by_class.csv",
        index=False,
    )

    discordance.to_csv(
        OUTPUT / "discordance.csv",
        index=False,
    )

    print("\n=== DISCORDANT PREDICTIONS ===")

    print(
        discordance.to_string(index=False)
    )

    print("\n=== FALSE NORMAL BY CLASS ===")

    print(
        errors.round(4).to_string(index=False)
    )

    print("\n=== PRIMARY COMPARISONS ===")

    primary = results[
        results.metric.isin([
            "accuracy",
            "balanced_accuracy",
            "normal_F1",
            "false_normal_rate",
        ])
    ]

    print(
        primary.round(6).to_string(index=False)
    )

    print("\n=== ADJUSTED DIFFERENCES FAVORING TCG ===")

    significant = results[
        results.significantly_favors_TCG
    ]

    if significant.empty:
        print("None")

    else:
        print(
            significant.round(6).to_string(
                index=False
            )
        )

    configuration = {
        "validation_fold": 9,
        "threshold": THRESHOLD,
        "models": MODELS,
        "bootstrap_draws": N_BOOT,
        "seed": SEED,
        "normal_reference": "PTB-XL multilabel NORM",
        "GE_mapping": {
            rule: sorted(codes)
            for rule, codes in RULES.items()
        },
        "cohort_size": int(mask.sum()),
        "patient_count": int(
            np.unique(selected_patients).size
        ),
    }

    (OUTPUT / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    elapsed = perf_counter() - started

    (OUTPUT / "DONE.txt").write_text(
        f"Evaluable ECGs: {mask.sum()}\n"
        f"Bootstrap draws per rule: {N_BOOT}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed:.2f} seconds")
    print(f"DONE | {OUTPUT}")


if __name__ == "__main__":
    main()