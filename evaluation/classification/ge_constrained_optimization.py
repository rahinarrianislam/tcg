"""Optimize classification decisions under GE comparison constraints."""

from pathlib import Path
from time import perf_counter

import ast
import hashlib
import json
import fcntl

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)

from experiments.commercial_benchmarks import train_multilabel_tcg as ml


SOURCE = Path(
    'results/representation_multilabel/predictions'
)

GE_FILE = Path(
    "ptbxl_plus/12sl_statements.csv"
)

ROOT = Path(
    "results/ge_constrained_optimization_v1"
)

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

VIEWS = (
    "qrs_t",
    "all_grouped",
    "all_hybrid",
)

NORMAL = CLASSES.index("NORM")
HYP = CLASSES.index("HYP")

OTHER = [
    CLASSES.index(c)
    for c in ("CD", "MI", "STTC")
]

RULES = {
    "strict": {"NML"},
    "inclusive": {"NML", "ABR"},
}

GE_CODES = {
    "NML", "ABR", "BORDE", "AB"
}

GRID = np.round(
    np.arange(0.10, 0.501, 0.025),
    6,
)

STRATEGIES = (
    "baseline",
    "constrained",
    "disease_veto",
    "hyp_veto",
    "joint_veto",
)

METRICS = (
    "accuracy",
    "balanced_accuracy",
    "normal_recall",
    "abnormal_recall",
    "normal_F1",
)

BOOTSTRAPS = 50000
BATCH = 128
SEED = 42


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def load_ge(ids):
    ge = pd.read_csv(
        GE_FILE,
        low_memory=False,
    ).set_index("ecg_id")

    require(
        ge.index.is_unique,
        "Duplicate GE reports.",
    )

    codes = []

    for ecg_id in ids:
        if ecg_id not in ge.index:
            codes.append("")
            continue

        value = ge.loc[
            ecg_id, "statements_ext"
        ]

        if pd.isna(value) or not str(value).strip():
            codes.append("")
            continue

        pairs = ast.literal_eval(str(value))

        overall = {
            str(code).strip()
            for code, score in pairs
            if float(score) == 100
        } & GE_CODES

        codes.append(
            next(iter(overall))
            if len(overall) == 1
            else ""
        )

    return np.asarray(codes)


def load_predictions(
    view,
    development,
    cohort,
    folds,
    targets,
    eligible,
):
    suffix = "_oof" if development else ""

    path = SOURCE / (
        f"{view}_binary_multilabel{suffix}.npz"
    )

    mask = (
        folds <= 7
        if development
        else folds == 9
    )

    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(
            z["ecg_id"],
            cohort.ecg_id.to_numpy()[mask],
        )

        np.testing.assert_array_equal(
            z["patient_id"],
            cohort.patient_id.to_numpy()[mask],
        )

        np.testing.assert_array_equal(
            z["actual"],
            targets[mask],
        )

        np.testing.assert_array_equal(
            z["eligible"],
            eligible[mask],
        )

        np.testing.assert_array_equal(
            z["classes"],
            CLASSES,
        )

        if development:
            np.testing.assert_array_equal(
                z["fold"],
                folds[mask],
            )

        else:
            np.testing.assert_array_equal(
                z["seeds"],
                np.arange(42, 52),
            )

            np.testing.assert_allclose(
                z["seed_probabilities"].mean(axis=0),
                z["probabilities"],
                atol=1e-12,
                rtol=1e-12,
            )

        p = z["probabilities"].copy()

    require(
        p.shape == (int(mask.sum()), 5),
        f"Shape mismatch: {path}",
    )

    require(
        np.isfinite(p).all()
        and ((p >= 0) & (p <= 1)).all(),
        f"Invalid probabilities: {path}",
    )

    return p


def evaluate(y, pred):
    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(
            y, pred
        ),
        "normal_recall": tp / (tp + fn),
        "abnormal_recall": tn / (tn + fp),
        "normal_F1": f1_score(
            y,
            pred,
            zero_division=0,
        ),
        "false_normal_rate": fp / (tn + fp),
        "false_abnormal_rate": fn / (tp + fn),
        "false_normal": int(fp),
        "false_abnormal": int(fn),
        "correct_normal": int(tp),
        "correct_abnormal": int(tn),
    }


def optimize_normal_threshold(scores, y, cap):
    # Exact search over all unique normality scores.
    order = np.argsort(
        -scores,
        kind="stable",
    )

    values = scores[order]
    truth = y[order]

    ends = np.r_[
        np.flatnonzero(np.diff(values)),
        len(values) - 1,
    ]

    tp = truth.cumsum()[ends]
    fp = (~truth).cumsum()[ends]

    valid = (
        (values[ends] >= 0)
        & (fp <= cap)
    )

    # Accuracy differs from the all-negative
    # rule by the number of TP minus FP.
    gains = np.where(
        valid,
        tp - fp,
        -1,
    )

    best = int(np.argmax(gains))

    if gains[best] <= 0:
        return 1.1, 0

    return (
        float(values[ends[best]]),
        int(gains[best]),
    )


def decision(p, normal, hyp, disease):
    return (
        (p[:, NORMAL] >= normal)
        & (p[:, HYP] < hyp)
        & (p[:, OTHER].max(axis=1) < disease)
    )


def optimize(p, y, ge_pred, strategy):
    # Match GE's development false-normal count.
    cap = int((ge_pred & ~y).sum())

    if strategy == "baseline":
        return {
            "normal": 0.5,
            "hyp": 1.1,
            "disease": 1.1,
            "candidates": 1,
        }

    if strategy == "constrained":
        candidates = [(1.1, 1.1)]

    elif strategy == "disease_veto":
        candidates = [
            (v, v)
            for v in GRID
        ]

    elif strategy == "hyp_veto":
        candidates = [
            (v, 1.1)
            for v in GRID
        ]

    elif strategy == "joint_veto":
        candidates = [
            (h, d)
            for h in GRID
            for d in GRID
        ]

    else:
        raise ValueError(strategy)

    normal_scores = p[:, NORMAL]
    hyp_scores = p[:, HYP]
    other_scores = p[:, OTHER].max(axis=1)

    best_key = None
    selected = None

    for h, d in candidates:
        allowed = (
            (hyp_scores < h)
            & (other_scores < d)
        )

        scores = np.where(
            allowed,
            normal_scores,
            -1.0,
        )

        threshold, gain = optimize_normal_threshold(
            scores,
            y,
            cap,
        )

        pred = (
            allowed
            & (normal_scores >= threshold)
        )

        fp = int((pred & ~y).sum())

        require(
            fp <= cap,
            "Sensitivity constraint violated.",
        )

        require(
            int((pred & y).sum()) - fp == gain,
            "Threshold optimization mismatch.",
        )

        # Break accuracy ties by reducing false-normal calls.
        key = (
            gain,
            -fp,
            float(threshold),
            float(h),
            float(d),
        )

        if best_key is None or key > best_key:
            best_key = key

            selected = {
                "normal": threshold,
                "hyp": float(h),
                "disease": float(d),
                "candidates": len(candidates),
            }

    return selected


def weighted_metrics(counts):
    tp = counts[..., 0]
    fp = counts[..., 1]
    fn = counts[..., 2]
    tn = counts[..., 3]

    require(
        ((tp + fn) > 0).all()
        and ((tn + fp) > 0).all(),
        "Bootstrap sample missing a class.",
    )

    accuracy = (
        (tp + tn)
        / (tp + fp + fn + tn)
    )

    normal = tp / (tp + fn)
    abnormal = tn / (tn + fp)

    balanced = (normal + abnormal) / 2

    f1 = 2 * tp / (2 * tp + fp + fn)

    return np.stack(
        [
            accuracy,
            balanced,
            normal,
            abnormal,
            f1,
        ],
        axis=-1,
    )


def bootstrap(y, patients, predictions, rule):
    names = list(predictions)

    calls = np.stack(
        [predictions[name] for name in names],
        axis=1,
    ).astype(bool)

    truth = y[:, None].astype(bool)

    counts = np.stack(
        [
            calls & truth,
            calls & ~truth,
            ~calls & truth,
            ~calls & ~truth,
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

    base = weighted_metrics(
        aggregated.sum(axis=0)
    )

    for j, name in enumerate(names):
        expected = evaluate(
            y,
            predictions[name],
        )

        np.testing.assert_allclose(
            base[j],
            [expected[k] for k in METRICS],
            atol=1e-12,
            rtol=1e-12,
        )

    print(
        f"PASS | {rule} patient-bootstrap verification"
    )

    rng = np.random.default_rng(SEED)

    draws = np.empty(
        (BOOTSTRAPS, len(names), len(METRICS))
    )

    flat = aggregated.reshape(n, -1)

    for start in range(0, BOOTSTRAPS, BATCH):
        stop = min(start + BATCH, BOOTSTRAPS)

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

        draws[start:stop] = weighted_metrics(
            sampled
        )

        if start // 5000 != stop // 5000:
            print(
                f"Bootstrap {stop}/{BOOTSTRAPS}",
                flush=True,
            )

    comparisons = []

    for view in VIEWS:
        for strategy in STRATEGIES:
            candidate = f"{view}__{strategy}"

            comparisons.append((
                candidate,
                "GE_12SL",
            ))

            if strategy != "baseline":
                comparisons.append((
                    candidate,
                    f"{view}__baseline",
                ))

    rows = []

    # Adjust across comparisons and GE definitions
    # separately for each performance metric.
    family_size = (
        len(comparisons) * len(RULES)
    )

    tail = 0.025 / family_size

    for candidate, reference in comparisons:
        a = names.index(candidate)
        b = names.index(reference)

        for k, metric in enumerate(METRICS):
            delta = (
                draws[:, a, k]
                - draws[:, b, k]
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

            rows.append({
                "rule": rule,
                "candidate": candidate,
                "reference": reference,
                "metric": metric,
                "difference": (
                    base[a, k] - base[b, k]
                ),
                "lower_95": lo,
                "upper_95": hi,
                "adjusted_lower": adj_lo,
                "adjusted_upper": adj_hi,
                "family_size": family_size,
                "adjusted_excludes_zero": (
                    adj_lo > 0 or adj_hi < 0
                ),
                "adjusted_favors_candidate": (
                    adj_lo > 0
                ),
                "bootstrap_se": delta.std(ddof=1),
            })

    return pd.DataFrame(rows)


def run():
    started = perf_counter()

    print("=== M5D + M5E ===")
    print("Sensitivity-constrained optimization")
    print("Joint diagnostic decision analysis")
    print(f"Bootstrap draws per rule: {BOOTSTRAPS}")
    print("Fold 10 excluded.")

    cohort, folds = ml.load_cohort()

    targets, eligible = ml.load_targets(
        cohort,
        folds,
    )

    development = folds <= 7
    validation = folds == 9

    ids = cohort.ecg_id.to_numpy()

    patients = cohort.patient_id.to_numpy()

    require(
        not set(patients[development]).intersection(
            patients[validation]
        ),
        "Patient overlap detected.",
    )

    ge = load_ge(ids)

    dev_mask = (
        eligible[development, NORMAL]
        & (ge[development] != "")
    )

    val_mask = (
        eligible[validation, NORMAL]
        & (ge[validation] != "")
    )

    yd = targets[
        development, NORMAL
    ][dev_mask].astype(bool)

    yv = targets[
        validation, NORMAL
    ][val_mask].astype(bool)

    pv = patients[validation][val_mask]

    require(
        len(yv) == 2145,
        "Unexpected validation cohort.",
    )

    require(
        yv.sum() == 955,
        "Unexpected reference NORM count.",
    )

    require(
        len(np.unique(pv)) == 1916,
        "Unexpected validation patient count.",
    )

    config = {
        "views": VIEWS,
        "strategies": STRATEGIES,
        "grid": GRID.tolist(),
        "bootstrap": BOOTSTRAPS,
        "seed": SEED,
        "source": digest(Path(__file__)),
        "ge_file": digest(GE_FILE),
        "prediction_files": {
            path.name: digest(path)
            for view in VIEWS
            for path in (
                SOURCE / f"{view}_binary_multilabel.npz",
                SOURCE / f"{view}_binary_multilabel_oof.npz",
            )
        },
    }

    fingerprint = hashlib.sha256(
        json.dumps(
            config,
            sort_keys=True,
        ).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('ge_constrained_optimization', fingerprint)
    output.mkdir(parents=True, exist_ok=True)

    if (output / "DONE.txt").exists():
        print(f"Already completed | {output}")
        return

    (output / "configuration.json").write_text(
        json.dumps(config, indent=2)
    )

    print(f"\nOutput: {output}")
    print(f"Development ECGs: {len(yd):,}")
    print(f"Validation ECGs: {len(yv):,}")
    print(f"Validation patients: {len(np.unique(pv)):,}")

    dev_scores = {}
    val_scores = {}

    for view in VIEWS:
        dev_scores[view] = load_predictions(
            view,
            True,
            cohort,
            folds,
            targets,
            eligible,
        )[dev_mask]

        val_scores[view] = load_predictions(
            view,
            False,
            cohort,
            folds,
            targets,
            eligible,
        )[val_mask]

        print(f"PASS | {view}")

    locked_rows = []
    result_rows = []
    bootstrap_tables = []

    disease_classes = [
        i for i in range(5)
        if i != NORMAL
    ]

    for rule, normal_codes in RULES.items():
        print(f"\n=== {rule.upper()} ===")

        ge_dev = np.isin(
            ge[development][dev_mask],
            list(normal_codes),
        )

        ge_val = np.isin(
            ge[validation][val_mask],
            list(normal_codes),
        )

        development_ge = evaluate(
            yd,
            ge_dev,
        )

        validation_ge = evaluate(
            yv,
            ge_val,
        )

        expected_fp = (
            104 if rule == "strict" else 152
        )

        require(
            validation_ge["false_normal"] == expected_fp,
            "GE benchmark differs from M5A.",
        )

        print(
            "Development GE non-normal recall: "
            f"{development_ge['abnormal_recall']:.6f}"
        )

        predictions = {
            "GE_12SL": ge_val,
        }

        result_rows.append({
            "rule": rule,
            "view": "GE_12SL",
            "strategy": "reference",
            **validation_ge,
        })

        for view in VIEWS:
            pdv = dev_scores[view]
            pva = val_scores[view]

            for strategy in STRATEGIES:
                selected = optimize(
                    pdv,
                    yd,
                    ge_dev,
                    strategy,
                )

                normal = selected["normal"]
                hyp = selected["hyp"]
                disease = selected["disease"]

                dev_pred = decision(
                    pdv,
                    normal,
                    hyp,
                    disease,
                )

                dev_metrics = evaluate(
                    yd,
                    dev_pred,
                )

                if strategy != "baseline":
                    require(
                        dev_metrics["false_normal"]
                        <= development_ge["false_normal"],
                        "Development constraint violated.",
                    )

                locked_rows.append({
                    "rule": rule,
                    "view": view,
                    "strategy": strategy,
                    **selected,
                    **dev_metrics,
                })

                # Apply the development-selected rule unchanged.
                pred = decision(
                    pva,
                    normal,
                    hyp,
                    disease,
                )

                name = f"{view}__{strategy}"

                predictions[name] = pred

                stats = evaluate(
                    yv,
                    pred,
                )

                disease_call = (
                    pva[:, disease_classes] >= 0.5
                ).any(axis=1)

                contradictions = int(
                    (pred & disease_call).sum()
                )

                if strategy in (
                    "disease_veto",
                    "joint_veto",
                ):
                    require(
                        contradictions == 0,
                        "Contradictory calls remain.",
                    )

                hyp_positive = (
                    targets[validation, HYP][val_mask]
                    .astype(bool)
                    & eligible[validation, HYP][val_mask]
                    & ~yv
                )

                result_rows.append({
                    "rule": rule,
                    "view": view,
                    "strategy": strategy,
                    **stats,

                    "normal_and_disease": contradictions,

                    "HYP_false_normal": int(
                        (pred & hyp_positive).sum()
                    ),

                    "HYP_positive_non_normal": int(
                        hyp_positive.sum()
                    ),

                    "meets_GE_validation_sensitivity": (
                        stats["abnormal_recall"]
                        >= validation_ge["abnormal_recall"]
                    ),

                    "accuracy_difference_vs_GE": (
                        stats["accuracy"]
                        - validation_ge["accuracy"]
                    ),
                })

                print(
                    f"{name} | "
                    f"acc={stats['accuracy']:.5f} | "
                    f"non-normal recall="
                    f"{stats['abnormal_recall']:.5f} | "
                    f"false normals="
                    f"{stats['false_normal']}",
                    flush=True,
                )

        pd.DataFrame(locked_rows).to_csv(
            output / "locked_rules.csv",
            index=False,
        )

        pd.DataFrame(result_rows).to_csv(
            output / "validation_results.csv",
            index=False,
        )

        np.savez_compressed(
            output / f"{rule}_predictions.npz",
            ecg_id=ids[validation][val_mask],
            patient_id=pv,
            actual=yv,
            **predictions,
        )

        stats = bootstrap(
            yv,
            pv,
            predictions,
            rule,
        )

        bootstrap_tables.append(stats)

        stats.to_csv(
            output / f"{rule}_bootstrap.csv",
            index=False,
        )

    results = pd.DataFrame(result_rows)

    comparisons = pd.concat(
        bootstrap_tables,
        ignore_index=True,
    )

    comparisons.to_csv(
        output / "paired_bootstrap.csv",
        index=False,
    )

    for rule in RULES:
        print(
            f"\n=== {rule.upper()} "
            "VALIDATION RANKINGS ==="
        )

        table = results[
            results.rule.eq(rule)
        ].sort_values(
            "accuracy",
            ascending=False,
        )

        print(
            table[[
                "view",
                "strategy",
                "accuracy",
                "balanced_accuracy",
                "normal_F1",
                "normal_recall",
                "abnormal_recall",
                "false_normal",
                "false_abnormal",
                "normal_and_disease",
                "HYP_false_normal",
                "meets_GE_validation_sensitivity",
            ]].round(5).to_string(index=False)
        )

    print("\n=== HIGHER ACCURACY WITH MATCHED OR ===")
    print("=== HIGHER GE NON-NORMAL RECALL ===")

    candidates = results[
        results["meets_GE_validation_sensitivity"].eq(True)
        & results["accuracy_difference_vs_GE"].gt(0)
    ]

    if candidates.empty:
        print("No qualifying operating points.")

    else:
        print(
            candidates[[
                "rule",
                "view",
                "strategy",
                "accuracy",
                "abnormal_recall",
                "false_normal",
                "false_abnormal",
                "accuracy_difference_vs_GE",
            ]].round(6).to_string(index=False)
        )

    print("\n=== INCLUSIVE GE PAIRED COMPARISONS ===")

    selected = comparisons[
        comparisons.rule.eq("inclusive")
        & comparisons.reference.eq("GE_12SL")
        & comparisons.metric.isin([
            "accuracy",
            "abnormal_recall",
        ])
    ]

    print(
        selected.round(6).to_string(index=False)
    )

    elapsed = perf_counter() - started

    (output / "DONE.txt").write_text(
        f"Development ECGs: {len(yd)}\n"
        f"Validation ECGs: {len(yv)}\n"
        f"Bootstrap draws per rule: {BOOTSTRAPS}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")
    print(f"DONE | {output}")


def main():
    ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    with (ROOT / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(
                lock,
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )

        except BlockingIOError:
            print("M5D/M5E already running.")
            return

        run()


if __name__ == "__main__":
    main()