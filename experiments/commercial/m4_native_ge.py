"""Compare mapped GE 12SL interpretations with TCG classifiers."""

from pathlib import Path
from datetime import datetime
import fcntl
import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
)

from experiments.commercial import (
    train_multilabel_tcg as ml,
    m3_paired as m3,
)


ROOT = Path("results/m4_native_ge_v1")
AUDIT = Path("ge_mapping_audit/fold9_ge_mapping.csv")

CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]

SYSTEMS = [
    "GE_12SL_native",
    "H5_invariant",
    "AC15_physiological",
]

RULES = ["strict", "extended", "full"]

METRICS = [
    "F1",
    "sensitivity",
    "specificity",
    "precision",
]


def membership(series):
    # Preserve multiple simultaneous diagnostic statements.
    sets = [
        set(str(value).split("|")) - {""}
        for value in series
    ]

    unknown = set().union(*sets) - set(CLASSES)

    if unknown:
        raise ValueError(f"Unknown classes: {unknown}")

    return np.asarray([
        [label in values for label in CLASSES]
        for values in sets
    ], dtype=bool)


def counts(y, valid, p, idx):
    # Aggregate confusion counts within patients before resampling.
    a = np.stack([
        valid & y & p,
        valid & ~y & p,
        valid & y & ~p,
        valid & ~y & ~p,
    ], axis=-1)

    z = np.zeros((idx.max() + 1, *a.shape[1:]))
    np.add.at(z, idx, a)

    return z


def metrics(z):
    tp, fp, fn, tn = np.moveaxis(z, -1, 0)

    def ratio(a, b):
        return np.divide(
            a,
            b,
            out=np.zeros_like(a, dtype=float),
            where=b > 0,
        )

    return np.stack([
        ratio(2 * tp, 2 * tp + fp + fn),
        ratio(tp, tp + fn),
        ratio(tn, tn + fp),
        ratio(tp, tp + fp),
    ], axis=-1)


def contrast(z):
    # Primary endpoint is the paired difference in macro-F1.
    a = metrics(z)[..., 0].mean(-1)

    return (
        a[..., 1:] - a[..., 0:1]
    ).reshape(len(z), -1)


def bootstrap(z):
    rng = np.random.default_rng(42)
    n = len(z)

    d = contrast(
        z.sum(0, keepdims=True)
    )[0]

    draws = []

    for batch in range(100):
        # Each sampled patient contributes all associated ECGs.
        w = rng.multinomial(
            n,
            np.full(n, 1 / n),
            100,
        )

        a = (
            w @ z.reshape(n, -1)
        ).reshape(100, *z.shape[1:])

        draws.append(contrast(a))

        if (batch + 1) % 10 == 0:
            print(f"Bootstrap {(batch + 1) * 100}/10000")

    draws = np.vstack(draws)
    se = draws.std(0, ddof=1)

    if np.any(se <= 0):
        raise ValueError("Degenerate bootstrap contrast.")

    # Adjust jointly across both models and all mapping rules.
    q = np.quantile(
        np.max(
            np.abs((draws - d) / se),
            axis=1,
        ),
        .95,
    )

    print("Simultaneous critical value:", round(q, 6))

    return np.stack([
        d,
        d - q * se,
        d + q * se,
    ], axis=1), draws


def main():
    start = time.monotonic()

    print("=== M4 NATIVE GE 12SL COMPARISON ===")

    cohort, folds = ml.load_cohort()
    y, eligible = ml.load_targets(cohort, folds)

    assert list(ml.CLASSES) == CLASSES

    validation = np.asarray(folds) == 9

    ids = cohort.ecg_id.to_numpy()[validation]
    pid = cohort.patient_id.to_numpy()[validation]

    y = y[validation].astype(bool)
    eligible = eligible[validation].astype(bool)

    patients, idx = np.unique(
        pid,
        return_inverse=True,
    )

    assert len(ids) == 2146
    assert len(patients) == 1917

    assert not (
        set(pid)
        & set(cohort.patient_id.to_numpy()[~validation])
    )

    print("ECGs:", len(ids))
    print("Patients:", len(patients))
    print("PASS | Patient separation")
    print("PASS | Fold 10 excluded")

    audit = pd.read_csv(
        AUDIT,
        keep_default_na=False,
    )

    assert audit.ecg_id.is_unique
    assert len(audit) == len(ids)

    audit = audit.set_index("ecg_id").loc[ids]

    np.testing.assert_array_equal(
        audit.patient_id.to_numpy(),
        pid,
    )

    # Verify the previously audited interpretation distribution.
    expected = {
        "one definite disease class": 764,
        "multiple definite disease classes": 240,
        "explicit normal": 641,
        "otherwise normal": 235,
        "no definite 5-class mapping": 189,
        "uncertain disease class only": 77,
    }

    observed = audit.mapping_bucket.value_counts().to_dict()

    if observed != expected:
        raise ValueError(
            f"Unexpected mapping distribution: {observed}"
        )

    print("\n=== GE INTERPRETATION COVERAGE ===")
    print(audit.mapping_bucket.value_counts().to_string())

    definite = membership(
        audit.ge_definite_disease_classes
    )

    uncertain = membership(
        audit.ge_uncertain_disease_classes
    )

    normal = CLASSES.index("NORM")

    strict = audit.mapping_bucket.isin([
        "one definite disease class",
        "multiple definite disease classes",
        "explicit normal",
    ]).to_numpy()

    otherwise = audit.mapping_bucket.eq(
        "otherwise normal"
    ).to_numpy()

    extended = strict | otherwise

    full = np.ones(len(ids), dtype=bool)

    assert strict.sum() == 1645
    assert extended.sum() == 1880

    selection = np.stack([
        strict,
        extended,
        full,
    ], axis=1)

    # Keep unmapped reports visible in the sensitivity analysis.
    ge_strict = definite.copy()

    ge_strict[:, normal] = audit.mapping_bucket.eq(
        "explicit normal"
    ).to_numpy()

    ge_extended = ge_strict.copy()
    ge_extended[otherwise, normal] = True

    ge_full = ge_extended | uncertain

    # Prevent simultaneous normal and disease calls in this rule.
    disease = [0, 1, 2, 4]

    ge_full[:, normal] &= ~ge_full[:, disease].any(1)

    ge = np.stack([
        ge_strict,
        ge_extended,
        ge_full,
    ], axis=1)

    print("\n=== NATIVE GE MAPPING ===")

    for i, rule in enumerate(RULES):
        selected = selection[:, i]

        print(
            rule,
            "| ECGs:", selected.sum(),
            "| patients:", len(np.unique(pid[selected])),
            "| no mapped prediction:",
            (~ge[selected, i].any(1)).sum(),
        )

    print("\n=== TCG PREDICTIONS ===")

    h5 = m3.load(
        m3.H,
        "H_invariant_12",
        ids,
        pid,
        y,
        eligible,
    )

    ac15 = m3.load(
        m3.A,
        "H_physiological",
        ids,
        pid,
        y,
        eligible,
    )

    predictions = np.stack([
        ge,
        np.repeat(
            (h5 >= .5)[:, None, :],
            len(RULES),
            axis=1,
        ),
        np.repeat(
            (ac15 >= .5)[:, None, :],
            len(RULES),
            axis=1,
        ),
    ], axis=2)

    valid = (
        selection[:, :, None, None]
        & eligible[:, None, None, :]
    )

    z = counts(
        y[:, None, None, :],
        valid,
        predictions,
        idx,
    )

    total = z.sum(0)
    scores = metrics(total)

    print("PASS | Matched prediction identities")
    print("PASS | Shared eligibility masks")
    print("TCG threshold: 0.5")

    # Independently validate all classwise metric calculations.
    records = []

    for i, rule in enumerate(RULES):
        for j, system in enumerate(SYSTEMS):
            for c, label in enumerate(CLASSES):
                use = valid[:, i, 0, c]

                truth = y[use, c]
                pred = predictions[use, i, j, c]

                reference = [
                    f1_score(
                        truth,
                        pred,
                        zero_division=0,
                    ),
                    recall_score(
                        truth,
                        pred,
                        zero_division=0,
                    ),
                    recall_score(
                        ~truth,
                        ~pred,
                        zero_division=0,
                    ),
                    precision_score(
                        truth,
                        pred,
                        zero_division=0,
                    ),
                ]

                np.testing.assert_allclose(
                    scores[i, j, c],
                    reference,
                    atol=1e-12,
                    rtol=0,
                )

                tp, fp, fn, tn = total[i, j, c]

                records.append({
                    "rule": rule,
                    "system": system,
                    "class": label,
                    "eligible": int(use.sum()),
                    "positive": int(truth.sum()),
                    "TP": int(tp),
                    "FP": int(fp),
                    "FN": int(fn),
                    "TN": int(tn),
                    **dict(zip(
                        METRICS,
                        scores[i, j, c],
                    )),
                })

    print("PASS | Metrics verified against sklearn")

    frame = pd.DataFrame(records)

    overall = frame.groupby(
        ["rule", "system"],
        sort=False,
    )[METRICS].mean()

    print("\n=== MACRO RESULTS ===")
    print(overall.round(6).to_string())

    for metric in METRICS:
        print(f"\n=== STRICT {metric.upper()} ===")

        print(
            frame.loc[frame.rule == "strict"]
            .pivot(
                index="system",
                columns="class",
                values=metric,
            )
            .round(6)
            .to_string()
        )

    print("\n=== HYP PERFORMANCE ===")

    print(
        frame.loc[frame["class"] == "HYP"]
        .round(6)
        .to_string(index=False)
    )

    print("\n=== NORMAL INTERPRETATION PERFORMANCE ===")

    print(
        frame.loc[frame["class"] == "NORM"]
        .round(6)
        .to_string(index=False)
    )

    print("\n=== PATIENT-CLUSTERED PAIRED BOOTSTRAP ===")

    differences, draws = bootstrap(z)

    summary = pd.DataFrame([
        {
            "rule": rule,
            "candidate": system,
            "reference": SYSTEMS[0],
            "metric": "macro_F1",
        }
        for rule in RULES
        for system in SYSTEMS[1:]
    ])

    summary["difference"] = differences[:, 0]
    summary["adjusted_lower"] = differences[:, 1]
    summary["adjusted_upper"] = differences[:, 2]

    summary["outcome"] = np.select(
        [
            summary.adjusted_lower > 0,
            summary.adjusted_upper < 0,
        ],
        [
            "TCG higher",
            "GE higher",
        ],
        "inconclusive",
    )

    print("\n=== TCG MINUS NATIVE GE ===")
    print("Positive differences favor TCG.")
    print(summary.round(6).to_string(index=False))

    out = ROOT / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    out.mkdir(parents=True, exist_ok=False)

    frame.to_csv(
        out / "per_class_results.csv",
        index=False,
    )

    overall.to_csv(
        out / "overall_results.csv",
    )

    summary.to_csv(
        out / "paired_comparisons.csv",
        index=False,
    )

    np.savez_compressed(
        out / "bootstrap.npz",
        draws=draws,
        differences=differences,
    )

    pd.Series(
        observed,
        name="ECGs",
    ).to_csv(out / "mapping_coverage.csv")

    elapsed = time.monotonic() - start

    print("\n=== FINAL VERIFICATION ===")
    print("ECGs:", len(ids))
    print("Patients:", len(patients))
    print("Systems:", len(SYSTEMS))
    print("Mapping rules:", len(RULES))
    print("Bootstrap draws:", len(draws))
    print("Statistical contrasts:", len(summary))
    print("Original predictions unchanged.")
    print("Fold 10 excluded.")
    print(f"Elapsed: {elapsed:.2f} seconds")

    (out / "DONE.txt").write_text(
        f"Completed in {elapsed:.2f} seconds\n"
    )

    print("DONE |", out)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)

    with (ROOT / "run.lock").open("a") as lock:
        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
        main()
