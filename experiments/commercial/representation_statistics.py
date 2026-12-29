"""Evaluate statistical differences between ECG representations."""

from hashlib import sha256
from pathlib import Path
import argparse
import json
import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path("results/representation_multilabel_v1")

DEFAULT_RUN = "representation_multilabel"

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

VIEWS = (
    "qrs_t",
    "original",
    "all_grouped",
    "all_hybrid",
    "qrs",
    "t",
    "p_qrs",
    "p_t",
    "p",
)

STRATEGIES = (
    "multiclass",
    "binary_assigned",
    "binary_multilabel",
)

SEEDS = tuple(range(42, 52))
FOLDS = (1, 2, 3, 4, 5, 6, 7, 9)

EXPECTED_POSITIVES = np.array([495, 268, 540, 955, 515])
EXPECTED_ELIGIBLE = np.array([2145, 2145, 2145, 2145, 2133])

N_BOOT = 10000
BOOT_SEED = 42

METRICS = (
    "macro_AUROC",
    "macro_AP",
    "macro_F1",
    "micro_F1",
    "macro_recall",
    "macro_precision",
    "macro_Brier",
)

N_CLASSES = len(CLASSES)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_csv(frame, path):
    temporary = path.with_suffix(".tmp.csv")

    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def file_digest(path):
    digest = sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def check_probabilities(p):
    require(np.isfinite(p).all(), "Nonfinite scores.")

    require(
        ((p >= 0) & (p <= 1)).all(),
        "Scores outside [0, 1].",
    )


def check_configuration(run):
    require(run.is_dir(), f"Missing run directory: {run}")

    require(
        (run / "DONE.txt").is_file(),
        "Training is incomplete. Wait for DONE.txt.",
    )

    config = json.loads(
        (run / "configuration.json").read_text()
    )

    fingerprint = config["fingerprint"]

    require(
        isinstance(fingerprint, str)
        and len(fingerprint) >= 20
        and all(c in "0123456789abcdef" for c in fingerprint),
        "Invalid configuration fingerprint.",
    )

    require(
        config["fingerprint"] in (run / "DONE.txt").read_text(),
        "Completion marker fingerprint mismatch.",
    )

    require(tuple(config["classes"]) == CLASSES, "Class mismatch.")
    require(tuple(config["views"]) == VIEWS, "View mismatch.")

    require(
        tuple(config["strategies"]) == STRATEGIES,
        "Strategy mismatch.",
    )

    require(tuple(config["seeds"]) == SEEDS, "Seed mismatch.")
    require(tuple(config["held_folds"]) == FOLDS, "Fold mismatch.")

    require(
        config["planned_fits"] == 7920,
        "Unexpected planned fit count.",
    )

    require(
        config["training_folds"] == list(range(1, 8)),
        "Unexpected training folds.",
    )

    require(config["stopping_fold"] == 8, "Stopping fold mismatch.")
    require(config["validation_fold"] == 9, "Validation fold mismatch.")

    return config


def load_arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def validate_reference(d, validation):
    n = 2146 if validation else 14953

    require(d["ecg_id"].shape == (n,), "Unexpected ECG dimensions.")
    require(d["patient_id"].shape == (n,), "Unexpected patient dimensions.")

    require(
        np.unique(d["ecg_id"]).size == n,
        "Duplicate ECG identifiers.",
    )

    require(
        np.isfinite(d["patient_id"]).all(),
        "Missing patient identifiers.",
    )

    np.testing.assert_array_equal(d["classes"], CLASSES)

    y = d["actual"]
    valid = d["eligible"]

    require(y.shape == (n, N_CLASSES), "Unexpected target shape.")
    require(valid.shape == y.shape, "Unexpected eligibility shape.")
    require(valid.dtype == np.bool_, "Eligibility must be boolean.")

    require(
        np.isin(y, [0, 1]).all(),
        "Nonbinary targets.",
    )

    require(
        not ((y == 1) & ~valid).any(),
        "Positive target marked ineligible.",
    )

    assigned = d["assigned"]

    require(assigned.shape == (n,), "Unexpected assigned label shape.")

    require(
        np.isin(assigned, np.arange(N_CLASSES)).all(),
        "Invalid assigned diagnosis.",
    )

    known = valid.any(axis=1)

    require(
        y[np.flatnonzero(known), assigned[known]].all(),
        "Assigned diagnosis missing from positive targets.",
    )

    if validation:
        require(
            np.unique(d["patient_id"]).size == 1917,
            "Unexpected validation patient count.",
        )

        require(
            np.unique(d["patient_id"][known]).size == 1916,
            "Unexpected evaluable patient count.",
        )

        np.testing.assert_array_equal(
            y.sum(axis=0),
            EXPECTED_POSITIVES,
        )

        np.testing.assert_array_equal(
            valid.sum(axis=0),
            EXPECTED_ELIGIBLE,
        )

        np.testing.assert_array_equal(d["seeds"], SEEDS)

    else:
        require(
            set(np.unique(d["fold"])) == set(range(1, 8)),
            "Unexpected out-of-fold partitions.",
        )

        frame = pd.DataFrame({
            "patient": d["patient_id"],
            "fold": d["fold"],
        })

        require(
            frame.groupby("patient").fold.nunique().max() == 1,
            "Patient shared across development folds.",
        )


def compare_reference(d, reference, validation):
    fields = [
        "ecg_id",
        "patient_id",
        "actual",
        "eligible",
        "assigned",
        "classes",
    ]

    if not validation:
        fields.append("fold")

    for field in fields:
        np.testing.assert_array_equal(
            d[field],
            reference[field],
            err_msg=f"Reference mismatch: {field}",
        )


def verify_thresholds(oof, thresholds):
    y = oof["actual"]
    valid = oof["eligible"]
    p = oof["probabilities"]

    require(
        thresholds.shape == (N_CLASSES,),
        "Unexpected threshold dimensions.",
    )

    check_probabilities(thresholds)

    for c in range(N_CLASSES):
        mask = valid[:, c]

        precision, recall, candidates = precision_recall_curve(
            y[mask, c],
            p[mask, c],
        )

        precision = precision[:-1]
        recall = recall[:-1]

        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(precision),
            where=(precision + recall) > 0,
        )

        # reproduce the training script's higher-threshold tie break
        best = np.flatnonzero(
            np.isclose(
                f1,
                f1.max(),
                atol=1e-12,
                rtol=0,
            )
        )[-1]

        np.testing.assert_allclose(
            thresholds[c],
            candidates[best],
            atol=1e-12,
            rtol=0,
            err_msg=f"Threshold mismatch: {CLASSES[c]}",
        )


def verify_checkpoints(run, view, strategy, validation, oof):
    folder = run / "checkpoints" / view / strategy

    multiclass = strategy == "multiclass"

    labels = ("all",) if multiclass else CLASSES

    count = 0

    for held in FOLDS:
        source = validation if held == 9 else oof

        if held == 9:
            mask = np.ones(len(source["ecg_id"]), dtype=bool)
        else:
            mask = source["fold"] == held

        n = int(mask.sum())

        combined = np.empty(
            (len(SEEDS), n, N_CLASSES),
            dtype=float,
        )

        for j, seed in enumerate(SEEDS):
            for label in labels:
                path = folder / (
                    f"{label}_fold{held}_seed{seed}.npz"
                )

                require(path.is_file(), f"Missing checkpoint: {path}")

                d = load_arrays(path)

                for field in ("ecg_id", "patient_id"):
                    np.testing.assert_array_equal(
                        d[field],
                        source[field][mask],
                        err_msg=str(path),
                    )

                np.testing.assert_array_equal(d["classes"], CLASSES)

                require(d["seed"].item() == seed, str(path))
                require(d["held"].item() == held, str(path))
                require(d["label"].item() == label, str(path))
                require(d["view"].item() == view, str(path))

                require(
                    d["strategy"].item() == strategy,
                    str(path),
                )

                require(
                    1 <= d["best_iteration"].item() <= 2000,
                    f"Invalid iteration: {path}",
                )

                maximum = 371 if view == "all_hybrid" else 191

                require(
                    0 < d["features"].item() <= maximum,
                    f"Invalid feature count: {path}",
                )

                p = d["probabilities"]
                check_probabilities(p)

                if multiclass:
                    expected_y = source["assigned"][mask]
                    expected_valid = source["eligible"][mask].any(axis=1)

                    require(p.shape == (n, N_CLASSES), str(path))

                    np.testing.assert_allclose(
                        p.sum(axis=1),
                        1,
                        atol=1e-6,
                        rtol=0,
                    )

                    combined[j] = p

                else:
                    c = CLASSES.index(label)

                    expected_valid = source["eligible"][mask, c]

                    if strategy == "binary_assigned":
                        expected_y = (
                            source["assigned"][mask] == c
                        ).astype(np.int8)
                    else:
                        expected_y = source["actual"][mask, c]

                    require(p.shape == (n,), str(path))

                    combined[j, :, c] = p

                np.testing.assert_array_equal(
                    d["actual"], expected_y
                )

                np.testing.assert_array_equal(
                    d["usable"], expected_valid
                )

                count += 1

        # verify every saved ensemble against its individual seeds
        np.testing.assert_allclose(
            combined.mean(axis=0),
            source["probabilities"][mask],
            atol=1e-12,
            rtol=0,
        )

        if held == 9:
            np.testing.assert_allclose(
                combined,
                validation["seed_probabilities"],
                atol=1e-12,
                rtol=0,
            )

    return count


def load_experiment(run):
    predictions = {}
    reference = None
    development = None
    inventory = []

    completed = 0

    for view in VIEWS:
        for strategy in STRATEGIES:
            name = f"{view}_{strategy}"

            path = run / "predictions" / f"{name}.npz"

            oof_path = (
                run / "predictions" / f"{name}_oof.npz"
            )

            d = load_arrays(path)
            oof = load_arrays(oof_path)

            if reference is None:
                validate_reference(d, True)
                validate_reference(oof, False)

                reference = d
                development = oof

                require(
                    not np.intersect1d(
                        d["patient_id"],
                        oof["patient_id"],
                    ).size,
                    "Development and validation patient overlap.",
                )

                require(
                    not np.intersect1d(
                        d["ecg_id"],
                        oof["ecg_id"],
                    ).size,
                    "Development and validation ECG overlap.",
                )

            else:
                compare_reference(d, reference, True)
                compare_reference(oof, development, False)

            p = d["probabilities"]
            seed_p = d["seed_probabilities"]

            require(p.shape == (2146, 5), name)
            require(seed_p.shape == (10, 2146, 5), name)

            require(
                oof["probabilities"].shape == (14953, 5),
                name,
            )

            check_probabilities(p)
            check_probabilities(seed_p)
            check_probabilities(oof["probabilities"])

            np.testing.assert_allclose(
                seed_p.mean(axis=0),
                p,
                atol=1e-12,
                rtol=0,
            )

            verify_thresholds(oof, d["thresholds"])

            count = verify_checkpoints(
                run, view, strategy, d, oof
            )

            completed += count

            predictions[(view, strategy)] = {
                "p": p,
                "seed_p": seed_p,
                "thresholds": d["thresholds"],
            }

            inventory.append({
                "view": view,
                "strategy": strategy,
                "checkpoints": count,
                "validation_sha256": file_digest(path),
                "oof_sha256": file_digest(oof_path),
            })

            print(
                f"VERIFIED {completed}/7920 | "
                f"{view} | {strategy}",
                flush=True,
            )

    require(completed == 7920, "Checkpoint count mismatch.")

    return reference, predictions, pd.DataFrame(inventory)


def standard_metrics(y, valid, p, thresholds):
    called = p >= thresholds
    rows = []

    for c in range(N_CLASSES):
        mask = valid[:, c]

        target = y[mask, c]
        score = p[mask, c]
        pred = called[mask, c]

        rows.append({
            "AUROC": roc_auc_score(target, score),
            "AP": average_precision_score(target, score),
            "F1": f1_score(target, pred, zero_division=0),
            "recall": recall_score(target, pred, zero_division=0),
            "precision": precision_score(
                target, pred, zero_division=0
            ),
            "Brier": np.mean((score - target) ** 2),
        })

    frame = pd.DataFrame(rows)

    return {
        "macro_AUROC": frame.AUROC.mean(),
        "macro_AP": frame.AP.mean(),
        "macro_F1": frame.F1.mean(),
        "micro_F1": f1_score(
            y[valid], called[valid], zero_division=0
        ),
        "macro_recall": frame.recall.mean(),
        "macro_precision": frame.precision.mean(),
        "macro_Brier": frame.Brier.mean(),
    }


def verify_reported_results(run, reference, predictions):
    reported = pd.read_csv(
        run / "ensemble_results.csv"
    ).set_index(["view", "strategy", "rule"])

    require(len(reported) == 54, "Incomplete ensemble table.")
    require(reported.index.is_unique, "Duplicate ensemble rows.")

    rows = []

    for (view, strategy), model in predictions.items():
        rules = {
            "fixed": np.full(N_CLASSES, 0.5),
            "optimized": model["thresholds"],
        }

        for rule, thresholds in rules.items():
            metrics = standard_metrics(
                reference["actual"],
                reference["eligible"],
                model["p"],
                thresholds,
            )

            for metric, value in metrics.items():
                np.testing.assert_allclose(
                    value,
                    reported.loc[(view, strategy, rule), metric],
                    atol=1e-10,
                    rtol=0,
                    err_msg=f"{view}/{strategy}/{rule}/{metric}",
                )

            rows.append({
                "view": view,
                "strategy": strategy,
                "rule": rule,
                **metrics,
            })

    print("All 54 ensemble evaluations verified.")

    return pd.DataFrame(rows)


def seed_analysis(reference, predictions):
    rows = []

    for (view, strategy), model in predictions.items():
        for j, seed in enumerate(SEEDS):
            # use the same OOF ensemble thresholds across seeds
            metrics = standard_metrics(
                reference["actual"],
                reference["eligible"],
                model["seed_p"][j],
                model["thresholds"],
            )

            rows.append({
                "view": view,
                "strategy": strategy,
                "seed": seed,
                **metrics,
            })

    frame = pd.DataFrame(rows)

    summary = frame.groupby(
        ["view", "strategy"]
    )[list(METRICS)].agg(["mean", "std", "min", "max"])

    return frame, summary


def ranking_plan(y, valid, p):
    plans = []

    for c in range(N_CLASSES):
        indexes = np.flatnonzero(valid[:, c])

        order = indexes[
            np.argsort(-p[indexes, c], kind="stable")
        ]

        scores = p[order, c]

        # retain equal scores as a single ranking group
        starts = np.r_[
            0,
            1 + np.flatnonzero(np.diff(scores)),
        ]

        plans.append((
            order,
            starts,
            y[order, c].astype(bool),
        ))

    return plans


def weighted_ranking(weights, plans):
    auc = np.empty(N_CLASSES)
    ap = np.empty(N_CLASSES)

    for c, (order, starts, positive) in enumerate(plans):
        w = weights[order]

        pos = np.add.reduceat(
            w * positive,
            starts,
        )

        neg = np.add.reduceat(
            w * ~positive,
            starts,
        )

        n_pos = pos.sum()
        n_neg = neg.sum()

        require(
            n_pos > 0 and n_neg > 0,
            "Bootstrap draw missing a class outcome.",
        )

        # descending ranks, with half credit for tied pairs
        below = n_neg - np.cumsum(neg)

        auc[c] = (
            pos @ (below + 0.5 * neg)
        ) / (n_pos * n_neg)

        cumulative_positive = np.cumsum(pos)
        cumulative_total = np.cumsum(pos + neg)

        precision = np.divide(
            cumulative_positive,
            cumulative_total,
            out=np.zeros_like(
                cumulative_positive,
                dtype=float,
            ),
            where=cumulative_total > 0,
        )

        ap[c] = (pos @ precision) / n_pos

    return auc, ap


def classification_plan(y, valid, p, thresholds):
    pred = p >= thresholds

    positive = y.astype(bool)

    return np.concatenate([
        valid & positive & pred,
        valid & ~positive & pred,
        valid & positive & ~pred,
        valid,
        valid * np.square(p - y),
    ], axis=1).astype(float)


def weighted_classification(weights, plan):
    values = weights @ plan

    tp, fp, fn, total, error = values.reshape(5, N_CLASSES)

    require((tp + fn > 0).all(), "Missing positive class.")
    require((total > 0).all(), "Missing eligible class.")

    recall = tp / (tp + fn)

    precision = np.divide(
        tp,
        tp + fp,
        out=np.zeros(N_CLASSES),
        where=(tp + fp) > 0,
    )

    f1 = 2 * tp / (2 * tp + fp + fn)

    micro_f1 = (
        2 * tp.sum()
        / (2 * tp.sum() + fp.sum() + fn.sum())
    )

    return {
        "macro_F1": f1.mean(),
        "micro_F1": micro_f1,
        "macro_recall": recall.mean(),
        "macro_precision": precision.mean(),
        "macro_Brier": (error / total).mean(),
        "class_F1": f1,
        "class_recall": recall,
        "class_precision": precision,
    }


def build_plans(reference, predictions):
    known = reference["eligible"].any(axis=1)

    y = reference["actual"][known]
    valid = reference["eligible"][known]

    plans = {}

    for key, model in predictions.items():
        p = model["p"][known]

        plans[key] = {
            "ranking": ranking_plan(y, valid, p),
            "optimized": classification_plan(
                y, valid, p, model["thresholds"]
            ),
            "fixed": classification_plan(
                y, valid, p, np.full(N_CLASSES, 0.5)
            ),
        }

    return plans, known


def calculate(weights, plans):
    results = {}

    for key, plan in plans.items():
        auc, ap = weighted_ranking(
            weights,
            plan["ranking"],
        )

        optimized = weighted_classification(
            weights,
            plan["optimized"],
        )

        fixed = weighted_classification(
            weights,
            plan["fixed"],
        )

        results[key] = {
            **optimized,
            "macro_AUROC": auc.mean(),
            "macro_AP": ap.mean(),
            "class_AUROC": auc,
            "class_AP": ap,
            "fixed_F1": fixed["macro_F1"],
        }

    return results


def verify_fast_metrics(base, ensemble):
    for (view, strategy), values in base.items():
        rows = ensemble[
            (ensemble.view == view)
            & (ensemble.strategy == strategy)
        ]

        optimized = rows[rows.rule == "optimized"].iloc[0]
        fixed = rows[rows.rule == "fixed"].iloc[0]

        for metric in METRICS:
            np.testing.assert_allclose(
                values[metric],
                optimized[metric],
                atol=1e-10,
                rtol=0,
                err_msg=f"{view}/{strategy}/{metric}",
            )

        np.testing.assert_allclose(
            values["fixed_F1"],
            fixed["macro_F1"],
            atol=1e-10,
            rtol=0,
        )

    print("Optimized bootstrap calculations verified.")


def contrasts(results):
    rows = []

    multi = "binary_multilabel"
    assigned = "binary_assigned"
    conventional = "multiclass"

    def add(family, comparison, metric, value):
        rows.append((
            family,
            comparison,
            metric,
            float(value),
        ))

    # primary supervision contrast
    add(
        "primary",
        "QRS+T multilabel minus binary assigned",
        "macro_AUROC",
        results["qrs_t", multi]["macro_AUROC"]
        - results["qrs_t", assigned]["macro_AUROC"],
    )

    comparisons = [
        (
            "QRS+T minus original",
            ("qrs_t", multi),
            ("original", multi),
        ),
        (
            "All grouped minus original",
            ("all_grouped", multi),
            ("original", multi),
        ),
        (
            "All grouped minus QRS+T",
            ("all_grouped", multi),
            ("qrs_t", multi),
        ),
        (
            "Hybrid minus all grouped",
            ("all_hybrid", multi),
            ("all_grouped", multi),
        ),
        (
            "Hybrid minus QRS+T",
            ("all_hybrid", multi),
            ("qrs_t", multi),
        ),
        (
            "QRS+T minus QRS",
            ("qrs_t", multi),
            ("qrs", multi),
        ),
        (
            "QRS+T minus T",
            ("qrs_t", multi),
            ("t", multi),
        ),
        (
            "Binary assigned minus multiclass",
            ("qrs_t", assigned),
            ("qrs_t", conventional),
        ),
        (
            "Multilabel minus multiclass",
            ("qrs_t", multi),
            ("qrs_t", conventional),
        ),
    ]

    for name, left, right in comparisons:
        for metric in METRICS:
            add(
                f"comparisons_{metric}",
                name,
                metric,
                results[left][metric] - results[right][metric],
            )

    # quantify supervision effects within every representation
    for view in VIEWS:
        for metric in METRICS:
            add(
                f"supervision_{metric}",
                f"{view}: multilabel minus assigned",
                metric,
                results[view, multi][metric]
                - results[view, assigned][metric],
            )

    # estimate the main effect of grouping each waveform
    for strategy in STRATEGIES:
        for metric in ("macro_AUROC", "macro_AP", "macro_F1"):
            values = {
                view: results[view, strategy][metric]
                for view in VIEWS
            }

            o = values["original"]
            p = values["p"]
            q = values["qrs"]
            t = values["t"]
            pq = values["p_qrs"]
            pt = values["p_t"]
            qt = values["qrs_t"]
            a = values["all_grouped"]

            effects = {
                "P": (p-o + pq-q + pt-t + a-qt) / 4,
                "QRS": (q-o + pq-p + qt-t + a-pt) / 4,
                "T": (t-o + pt-p + qt-q + a-pq) / 4,
            }

            for component, effect in effects.items():
                add(
                    f"factorial_{metric}",
                    f"{strategy}: {component} grouping",
                    metric,
                    effect,
                )

    # difference-in-differences for grouping and supervision
    for view in ("qrs_t", "all_grouped", "all_hybrid"):
        for metric in ("macro_AUROC", "macro_AP", "macro_F1"):
            grouped_effect = (
                results[view, multi][metric]
                - results["original", multi][metric]
            )

            assigned_effect = (
                results[view, assigned][metric]
                - results["original", assigned][metric]
            )

            add(
                f"interaction_{metric}",
                f"{view}: representation x supervision",
                metric,
                grouped_effect - assigned_effect,
            )

    for view in VIEWS:
        for strategy in STRATEGIES:
            item = results[view, strategy]

            add(
                "threshold_F1",
                f"{view}: {strategy}",
                "macro_F1",
                item["macro_F1"] - item["fixed_F1"],
            )

    class_comparisons = [
        (
            "QRS+T minus original",
            ("qrs_t", multi),
            ("original", multi),
        ),
        (
            "All grouped minus QRS+T",
            ("all_grouped", multi),
            ("qrs_t", multi),
        ),
        (
            "Multilabel minus assigned",
            ("qrs_t", multi),
            ("qrs_t", assigned),
        ),
    ]

    for name, left, right in class_comparisons:
        for metric in (
            "class_AUROC",
            "class_AP",
            "class_F1",
            "class_recall",
            "class_precision",
        ):
            for c, label in enumerate(CLASSES):
                add(
                    f"diagnostic_{metric}",
                    f"{label}: {name}",
                    metric,
                    results[left][metric][c]
                    - results[right][metric][c],
                )

    return rows


def bootstrap(reference, predictions, ensemble, output):
    plans, known = build_plans(reference, predictions)

    patients = reference["patient_id"][known]

    group, unique = pd.factorize(patients)

    n = len(unique)

    require(n == 1916, "Unexpected bootstrap patient count.")
    require(group.min() >= 0, "Invalid patient grouping.")

    base = calculate(
        np.ones(len(patients), dtype=float),
        plans,
    )

    verify_fast_metrics(base, ensemble)

    original = contrasts(base)

    draws = np.empty(
        (N_BOOT, len(original)),
        dtype=np.float64,
    )

    rng = np.random.default_rng(BOOT_SEED)

    print(
        f"\nBootstrap: {n} patients | "
        f"{len(original)} contrasts | "
        f"{N_BOOT} draws",
        flush=True,
    )

    started = time.monotonic()

    for i in range(N_BOOT):
        # draw patients jointly for every model and endpoint
        counts = np.bincount(
            rng.integers(n, size=n),
            minlength=n,
        )

        weights = counts[group].astype(float)

        sample = calculate(weights, plans)

        draws[i] = [
            row[3] for row in contrasts(sample)
        ]

        if (i + 1) % 250 == 0:
            elapsed = time.monotonic() - started

            remaining = (
                elapsed / (i + 1)
                * (N_BOOT - i - 1)
            )

            print(
                f"Bootstrap {i + 1}/{N_BOOT} | "
                f"{elapsed / 60:.1f} min | "
                f"ETA {remaining / 60:.1f} min",
                flush=True,
            )

    require(
        np.isfinite(draws).all(),
        "Nonfinite bootstrap result.",
    )

    families = pd.Series([
        row[0] for row in original
    ]).value_counts()

    rows = []

    for j, (family, comparison, metric, estimate) in enumerate(original):
        values = draws[:, j]

        lower, upper = np.quantile(
            values,
            [0.025, 0.975],
        )

        family_size = int(families[family])

        # Bonferroni adjustment within each declared family
        tail = 0.025 / family_size

        adjusted_lower, adjusted_upper = np.quantile(
            values,
            [tail, 1 - tail],
        )

        rows.append({
            "family": family,
            "comparison": comparison,
            "metric": metric,
            "difference": estimate,
            "lower_95": lower,
            "upper_95": upper,
            "family_size": family_size,
            "adjusted_lower": adjusted_lower,
            "adjusted_upper": adjusted_upper,
            "adjusted_excludes_zero": (
                adjusted_lower > 0 or adjusted_upper < 0
            ),
            "bootstrap_se": values.std(ddof=1),
            "bootstrap_draws": N_BOOT,
        })

    frame = pd.DataFrame(rows)

    save_csv(frame, output / "paired_bootstrap.csv")

    np.savez_compressed(
        output / "bootstrap_distributions.npz",
        draws=draws,
        family=frame.family.to_numpy(dtype=str),
        comparison=frame.comparison.to_numpy(dtype=str),
        metric=frame.metric.to_numpy(dtype=str),
    )

    return frame


import sklearn


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run",
        default=DEFAULT_RUN,
    )

    args = parser.parse_args()

    started = time.monotonic()

    run = (
        Path("results") / DEFAULT_RUN
        if args.run == DEFAULT_RUN
        else ROOT / args.run
    )

    config = check_configuration(run)

    print("=== REPRESENTATION STATISTICS ===")
    print(f"Run: {run}")
    print("Verifying all prediction checkpoints...", flush=True)

    reference, predictions, inventory = load_experiment(run)

    output = (
        Path("results/reproduction/representation_statistics")
        / run.name
    )
    output.mkdir(parents=True, exist_ok=True)

    save_csv(
        inventory,
        output / "prediction_inventory.csv",
    )

    ensemble = verify_reported_results(
        run,
        reference,
        predictions,
    )

    save_csv(
        ensemble,
        output / "verified_ensemble_metrics.csv",
    )

    individual, summary = seed_analysis(
        reference,
        predictions,
    )

    save_csv(
        individual,
        output / "verified_seed_metrics.csv",
    )

    summary.to_csv(output / "seed_sensitivity.csv")

    optimized = ensemble[
        ensemble.rule == "optimized"
    ]

    print("\n=== OPTIMIZED MULTILABEL REPRESENTATIONS ===")

    print(
        optimized[
            optimized.strategy == "binary_multilabel"
        ].set_index("view")[list(METRICS)]
        .sort_values("macro_AUROC", ascending=False)
        .round(5)
        .to_string()
    )

    analysis_config = {
        "training_fingerprint": config["fingerprint"],
        "analysis_sha256": file_digest(Path(__file__)),
        "bootstrap_draws": N_BOOT,
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_unit": "patient",
        "estimate_unit": "ECG with eligible class targets",
        "validation_ECGs": 2146,
        "evaluable_ECGs": 2145,
        "evaluable_patients": 1916,
        "adjustment": "Bonferroni within declared families",
        "primary_metric": "macro_AUROC",
        "primary_comparison": (
            "QRS+T multilabel minus binary assigned"
        ),
        "thresholds": "locked out-of-fold thresholds",
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
    }

    (output / "analysis_configuration.json").write_text(
        json.dumps(analysis_config, indent=2)
    )

    results = bootstrap(
        reference,
        predictions,
        ensemble,
        output,
    )

    display = [
        "comparison",
        "difference",
        "lower_95",
        "upper_95",
        "adjusted_lower",
        "adjusted_upper",
        "adjusted_excludes_zero",
    ]

    for family in (
        "primary",
        "comparisons_macro_AUROC",
        "factorial_macro_AUROC",
        "interaction_macro_AUROC",
        "comparisons_macro_F1",
        "diagnostic_class_AUROC",
    ):
        print(f"\n=== {family.upper()} ===")

        print(
            results.loc[
                results.family == family,
                display,
            ].round(6).to_string(index=False)
        )

    elapsed = (time.monotonic() - started) / 60

    print("\n=== COMPLETION ===")
    print("Verified prediction checkpoints: 7920")
    print("Verified ensemble configurations: 54")
    print(f"Statistical contrasts: {len(results)}")
    print(f"Bootstrap draws: {N_BOOT}")
    print(f"Elapsed: {elapsed:.2f} minutes")
    print(f"DONE | {output}")


if __name__ == "__main__":
    main()