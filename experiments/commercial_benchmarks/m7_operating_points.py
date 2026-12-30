"""Compare frozen TCG-SSL at native GE operating points."""

from datetime import datetime
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from reproducibility.provenance import run, sha256


SOURCE = Path(
    'results/native_ssl_comparison'
)
ARCHIVE = SOURCE / "matched_predictions.npz"
MACRO = SOURCE / "macro.csv"

ROOT = Path("results/m7_native_operating_points_v1")
RULES = ("strict", "extended", "full")
CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")
METRICS = (
    "sensitivity_at_GE_specificity",
    "specificity_at_GE_sensitivity",
)

DRAWS = 10000
BATCH = 32
SEED = 20261228


def verify_source():
    targets = (ARCHIVE, MACRO)
    root = Path.cwd().resolve()

    for path in targets:
        if not path.is_file():
            raise FileNotFoundError(path)

    hashes = {
        path.resolve(): sha256(path)
        for path in targets
    }

    for path in sorted(
        Path("results/_provenance").glob("*.json")
    ):
        record = json.loads(path.read_text())

        if record.get("status") != "completed":
            continue

        outputs = {
            (root / key).resolve(): value
            for key, value in record.get(
                "outputs_after", {}
            ).items()
        }

        if all(
            outputs.get(key, {}).get("sha256") == digest
            for key, digest in hashes.items()
        ):
            print("PASS | M6 historical artifacts")
            return

    raise RuntimeError(
        "No completed M6 record matches both inputs"
    )


def sorted_data(scores, y, ge, indices):
    order = np.argsort(-scores[indices], kind="stable")
    idx = indices[order]

    s = scores[idx]
    y = y[idx].astype(bool)
    ge = ge[idx].astype(bool)

    ends = np.flatnonzero(
        np.r_[s[1:] != s[:-1], True]
    )
    thresholds = np.r_[np.inf, s[ends]]

    return idx, s, y, ge, ends, thresholds


def operating_points(data, weights):
    _, _, y, ge, ends, thresholds = data

    weights = np.asarray(weights)
    positive = weights * y
    negative = weights * ~y

    npos = positive.sum(axis=1)
    nneg = negative.sum(axis=1)

    assert np.all(npos > 0)
    assert np.all(nneg > 0)

    ge_tp = (positive * ge).sum(axis=1)
    ge_fp = (negative * ge).sum(axis=1)

    zeros = np.zeros((len(weights), 1))

    tp = np.concatenate(
        [zeros, np.cumsum(positive, axis=1)[:, ends]],
        axis=1,
    )
    fp = np.concatenate(
        [zeros, np.cumsum(negative, axis=1)[:, ends]],
        axis=1,
    )

    # Highest sensitivity within GE's false-positive count.
    i = (fp <= ge_fp[:, None]).sum(axis=1) - 1

    # Lowest false-positive count reaching GE's TP count.
    j = (tp >= ge_tp[:, None]).argmax(axis=1)

    row = np.arange(len(weights))

    base = np.column_stack((
        ge_tp / npos,
        1 - ge_fp / nneg,
    ))

    matched = np.stack((
        np.column_stack((
            tp[row, i] / npos,
            1 - fp[row, i] / nneg,
        )),
        np.column_stack((
            tp[row, j] / npos,
            1 - fp[row, j] / nneg,
        )),
    ), axis=1)

    delta = np.column_stack((
        matched[:, 0, 0] - base[:, 0],
        matched[:, 1, 1] - base[:, 1],
    ))

    cutoffs = thresholds[np.column_stack((i, j))]

    return base, matched, delta, cutoffs


def selftest():
    rng = np.random.default_rng(42)

    for _ in range(100):
        n = 80
        s = rng.integers(0, 10, n) / 10
        y = rng.random(n) < 0.35
        ge = rng.random(n) < 0.30
        w = rng.integers(1, 5, n)

        data = sorted_data(s, y, ge, np.arange(n))

        base, matched, delta, _ = operating_points(
            data, w[data[0]][None, :]
        )

        fpr, tpr, _ = roc_curve(
            y, s,
            sample_weight=w,
            drop_intermediate=False,
        )

        ge_tpr, ge_spec = base[0]

        expected_sens = tpr[
            fpr <= 1 - ge_spec + 1e-12
        ].max()

        expected_spec = (
            1 - fpr[tpr >= ge_tpr - 1e-12].min()
        )

        np.testing.assert_allclose(
            matched[0, 0, 0], expected_sens,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            matched[0, 1, 1], expected_spec,
            atol=1e-12,
        )

    print("PASS | 100 weighted ROC tests, including ties")


def rates(y, prediction):
    return np.array([
        prediction[y].mean(),
        (~prediction[~y]).mean(),
    ])


def crossfit(scores, y, ge, idx, patient_fold):
    prediction = np.zeros((len(idx), 2), dtype=bool)
    assigned = np.zeros(len(idx), dtype=bool)

    thresholds = []

    for fold in range(5):
        test = patient_fold[idx] == fold

        train_idx = idx[~test]
        test_idx = idx[test]

        data = sorted_data(scores, y, ge, train_idx)

        _, _, _, cutoff = operating_points(
            data,
            np.ones((1, len(train_idx)), dtype=np.int64),
        )

        cutoff = cutoff[0]

        prediction[test] = (
            scores[test_idx, None] >= cutoff[None, :]
        )
        assigned[test] = True

        thresholds.append(cutoff)

    assert assigned.all()

    return np.stack([
        rates(y[idx], prediction[:, j])
        for j in range(2)
    ]), thresholds


def worker(out):
    verify_source()
    selftest()

    with np.load(ARCHIVE, allow_pickle=False) as z:
        ecg = z["ecg_id"]
        patient = z["patient_id"]
        actual = z["actual"]
        eligible = z["eligible"].astype(bool)
        scores = z["probabilities"]
        native = z["native_ge"].astype(bool)
        selected = z["selected"].astype(bool)

        assert tuple(z["classes"]) == CLASSES
        assert tuple(z["rules"]) == RULES

    n = len(ecg)

    assert n == 2146
    assert len(np.unique(ecg)) == n
    assert np.isfinite(patient).all()
    assert scores.shape == actual.shape == (n, 5)
    assert eligible.shape == (n, 5)
    assert native.shape == (n, 3, 5)
    assert selected.shape == (n, 3)
    assert np.isfinite(scores).all()
    assert np.all((scores >= 0) & (scores <= 1))

    patients, patient_index = np.unique(
        patient, return_inverse=True
    )
    assert len(patients) == 1917

    rng = np.random.default_rng(SEED)

    fold_by_patient = np.empty(
        len(patients), dtype=int
    )
    fold_by_patient[rng.permutation(len(patients))] = (
        np.arange(len(patients)) % 5
    )
    patient_fold = fold_by_patient[patient_index]

    old = pd.read_csv(MACRO)

    cases = {}
    observed = np.zeros((3, 6, 2))
    rows = []
    cf_rows = []
    threshold_rows = []

    for r, rule in enumerate(RULES):
        native_rates = []
        ssl_rates = []

        for c, cls in enumerate(CLASSES):
            idx = np.flatnonzero(
                selected[:, r] & eligible[:, c]
            )

            assert np.isin(
                actual[idx, c], [0, 1]
            ).all()

            y = actual[:, c] == 1
            s = scores[:, c]
            ge = native[:, r, c]

            data = sorted_data(s, y, ge, idx)
            cases[r, c] = data

            base, matched, delta, cutoff = operating_points(
                data,
                np.ones((1, len(idx)), dtype=np.int64),
            )

            observed[r, c] = delta[0]

            native_rates.append(rates(y[idx], ge[idx]))

            ssl_rates.append(
                rates(y[idx], s[idx] >= 0.5)
            )

            cf, thresholds = crossfit(
                s, y, ge, idx, patient_fold
            )

            for j, metric in enumerate(METRICS):
                rows.append({
                    "rule": rule,
                    "class": cls,
                    "metric": metric,
                    "GE_sensitivity": base[0, 0],
                    "GE_specificity": base[0, 1],
                    "TCG_sensitivity": matched[0, j, 0],
                    "TCG_specificity": matched[0, j, 1],
                    "threshold": cutoff[0, j],
                })

                cf_rows.append({
                    "rule": rule,
                    "class": cls,
                    "metric": metric,
                    "GE_sensitivity": base[0, 0],
                    "GE_specificity": base[0, 1],
                    "TCG_sensitivity": cf[j, 0],
                    "TCG_specificity": cf[j, 1],
                })

                for fold, cuts in enumerate(thresholds):
                    threshold_rows.append({
                        "rule": rule,
                        "class": cls,
                        "metric": metric,
                        "calibration_fold_held_out": fold,
                        "threshold": cuts[j],
                    })

        for system, values in (
            ("GE_12SL_native", native_rates),
            ("TCG_SSL", ssl_rates),
        ):
            reference = old.loc[
                (old.rule == rule) &
                (old.system == system),
                ["sensitivity", "specificity"],
            ].to_numpy()[0]

            np.testing.assert_allclose(
                np.mean(values, axis=0),
                reference,
                atol=1e-6,
                rtol=0,
            )

    print("PASS | All M6 macro operating points reproduced")

    observed[:, 5] = observed[:, :5].mean(axis=1)

    boot = np.empty((DRAWS, 3, 6, 2))

    probabilities = np.full(
        len(patients), 1 / len(patients)
    )

    for start in range(0, DRAWS, BATCH):
        count = min(BATCH, DRAWS - start)

        weights = rng.multinomial(
            len(patients), probabilities, size=count
        )

        block = boot[start:start + count]

        for (r, c), data in cases.items():
            w = weights[:, patient_index[data[0]]]

            _, _, delta, _ = operating_points(data, w)

            block[:, r, c] = delta

        block[:, :, 5] = block[:, :, :5].mean(axis=2)

        if start % 1024 == 0:
            print("Bootstrap", start + count, "/", DRAWS)

    assert np.isfinite(boot).all()

    sd = boot.std(axis=0, ddof=1)

    standardized = np.divide(
        np.abs(boot - observed),
        sd,
        out=np.zeros_like(boot),
        where=sd > 0,
    )

    critical = np.quantile(
        standardized.reshape(DRAWS, -1).max(axis=1),
        0.95,
    )

    results = []

    for r, rule in enumerate(RULES):
        for c, cls in enumerate((*CLASSES, "MACRO")):
            for j, metric in enumerate(METRICS):
                d = observed[r, c, j]
                margin = critical * sd[r, c, j]

                results.append({
                    "rule": rule,
                    "class": cls,
                    "metric": metric,
                    "difference": d,
                    "adjusted_lower": d - margin,
                    "adjusted_upper": d + margin,
                })

    contrasts = pd.DataFrame(results)
    contrasts["superior"] = contrasts.adjusted_lower > 0

    operating = pd.DataFrame(rows)
    cf = pd.DataFrame(cf_rows)

    rate_cols = [
        "GE_sensitivity",
        "GE_specificity",
        "TCG_sensitivity",
        "TCG_specificity",
    ]

    cf_macro = (
        cf.groupby(["rule", "metric"])[rate_cols]
        .mean().reset_index()
    )

    cf_macro["delta_sensitivity"] = (
        cf_macro.TCG_sensitivity -
        cf_macro.GE_sensitivity
    )
    cf_macro["delta_specificity"] = (
        cf_macro.TCG_specificity -
        cf_macro.GE_specificity
    )

    out.mkdir(parents=True, exist_ok=False)

    contrasts.to_csv(
        out / "paired_comparisons.csv", index=False
    )
    operating.to_csv(
        out / "operating_points.csv", index=False
    )
    cf.to_csv(
        out / "crossfit_operating_points.csv",
        index=False,
    )
    cf_macro.to_csv(
        out / "crossfit_macro.csv", index=False
    )
    pd.DataFrame(threshold_rows).to_csv(
        out / "crossfit_thresholds.csv", index=False
    )

    np.savez_compressed(
        out / "bootstrap.npz",
        draws=boot,
        observed=observed,
        classes=np.array((*CLASSES, "MACRO")),
        rules=np.array(RULES),
        metrics=np.array(METRICS),
    )

    pd.DataFrame({
        "ecg_id": ecg,
        "patient_id": patient,
        "held_out_fold": patient_fold,
    }).to_csv(out / "crossfit_assignment.csv", index=False)

    print("=== M7 | MACRO EMPIRICAL ROC ===")
    print(
        contrasts.loc[contrasts["class"] == "MACRO"]
        .round(6).to_string(index=False)
    )

    print("=== M7 | STRICT CLASSWISE ===")
    print(
        contrasts.loc[
            (contrasts.rule == "strict") &
            (contrasts["class"] != "MACRO")
        ].round(6).to_string(index=False)
    )

    print("=== M7 | CROSS-FITTED MACRO ===")
    print(cf_macro.round(6).to_string(index=False))

    print("PASS | 36 jointly adjusted contrasts")
    print("PASS | Patient-separated threshold estimation")
    print("PASS | Original predictions unchanged")
    print("DONE |", out)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        worker(Path(sys.argv[1]))
    else:
        out = Path("results/native_operating_points")

        record = run(
            Path.cwd(),
            [
                sys.executable, "-B", "-u",
                "-m", __spec__.name, str(out),
            ],
            [ARCHIVE, MACRO],
            [out],
            "results/_provenance",
            seeds=[SEED],
        )

        assert record["status"] == "completed"
