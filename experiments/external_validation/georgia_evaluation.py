"""GEV6: external evaluation of frozen SSL predictions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

TASKS = ("CD", "HYP", "STTC")
METRICS = ("AUROC", "AP", "Brier")
REF = Path("results/gev5_reference_v1/reference.csv")
REF_SHA = (
    "7f615a5c7973c13a5c09a8ea9776f739a"
    "58633b4559a07b3ba2684718c4630a8"
)
PTB = Path(
    "results/ssl_morphology_v1/"
    "d87089eb724fc6f9569a/C_ssl_ensemble.npz"
)
N_BOOT = 2000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_reference():
    require(
        hashlib.sha256(REF.read_bytes()).hexdigest() == REF_SHA,
        "Frozen reference checksum mismatch",
    )

    with REF.open() as f:
        rows = list(csv.DictReader(f))

    ids = [r["record_id"] for r in rows]
    y = np.array([[int(r[t]) for t in TASKS] for r in rows])

    require(len(ids) == len(set(ids)) == 10344, "Invalid IDs")
    require(np.isin(y, [-1, 0, 1]).all(), "Invalid labels")

    expected = [
        (2236, 8106, 2),
        (2145, 8128, 71),
        (4071, 5333, 940),
    ]

    actual = [
        (
            int((col == 1).sum()),
            int((col == 0).sum()),
            int((col == -1).sum()),
        )
        for col in y.T
    ]

    require(actual == expected, "Eligibility counts differ")
    return ids, y


def predictions(z, n):
    require(
        z["classes"].tolist()
        == ["CD", "HYP", "MI", "NORM", "STTC"],
        "Unexpected class order",
    )
    require(
        z["seeds"].tolist() == list(range(42, 47)),
        "Unexpected seeds",
    )

    p = z["probabilities"].astype(float)

    require(p.shape == (n, 5), "Unexpected prediction shape")
    require(
        np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(),
        "Invalid probabilities",
    )

    return p[:, [0, 1, 4]]


def read_ptb():
    with np.load(PTB, allow_pickle=False) as z:
        p = predictions(z, 2146)
        cols = [0, 1, 4]
        y = np.where(
            z["eligible"][:, cols],
            z["actual"][:, cols],
            -1,
        )
        patients = z["patient_id"]
        require(len(np.unique(z["ecg_id"])) == 2146,
                "Duplicate ECG IDs")

    require(
        y.shape == p.shape and np.isin(y, [-1, 0, 1]).all(),
        "Invalid PTB-XL targets",
    )
    require(
        patients.shape == (2146,)
        and np.isfinite(patients).all()
        and len(np.unique(patients)) == 1917,
        "Invalid patient identifiers",
    )

    return y, p, patients


def read_georgia(path, ids):
    with np.load(path, allow_pickle=False) as z:
        keys = z["record_id"].astype(str).tolist()

        require(
            len(keys) == len(set(keys)) == len(ids)
            and set(keys) == set(ids),
            "Prediction/reference ID mismatch",
        )

        p = predictions(z, len(ids))
        clipped = z["feature_clipped_fraction"].astype(float)

        require(
            clipped.shape == (len(ids),)
            and np.isfinite(clipped).all()
            and ((clipped >= 0) & (clipped <= 1)).all(),
            "Invalid clipping data",
        )

    index = {key: i for i, key in enumerate(keys)}

    return p[[index[key] for key in ids]], {
        "median": float(np.median(clipped)),
        "p95": float(np.percentile(clipped, 95)),
        "fraction_nonzero": float(np.mean(clipped > 0)),
    }


def prepare(y, p):
    # Preserve exact tied-score handling across bootstrap draws.
    idx = np.flatnonzero(y >= 0)
    idx = idx[np.argsort(-p[idx], kind="stable")]

    require(len(idx) > 0, "Empty endpoint")

    ends = np.r_[
        np.flatnonzero(np.diff(p[idx])),
        len(idx) - 1,
    ]

    return idx, y[idx], ends, (p[idx] - y[idx]) ** 2


def metric(prepared, weights):
    idx, y, ends, sq = prepared
    w = weights[idx]

    tp = np.cumsum(w * y)[ends]
    n = np.cumsum(w)[ends]
    fp = n - tp

    if not tp[-1] or not fp[-1]:
        return np.full(3, np.nan)

    auc = np.sum(
        np.diff(np.r_[0, fp]) * (tp + np.r_[0, tp[:-1]])
    )
    auc /= 2.0 * tp[-1] * fp[-1]

    ap = np.sum(
        np.diff(np.r_[0, tp]) * tp / np.maximum(n, 1)
    ) / tp[-1]

    return np.array([
        auc,
        ap,
        np.sum(w * sq) / n[-1],
    ])


def bootstrap(y, p, groups, seed):
    prepared = [
        prepare(y[:, j], p[:, j])
        for j in range(3)
    ]

    def score(w):
        m = np.array([metric(v, w) for v in prepared])
        return np.vstack([m, m.mean(axis=0)])

    point = score(np.ones(len(y)))

    require(np.isfinite(point).all(), "Undefined metric")

    _, g = np.unique(groups, return_inverse=True)
    k = int(g.max()) + 1
    rng = np.random.default_rng(seed)

    draws = np.array([
        score(
            np.bincount(
                rng.integers(k, size=k),
                minlength=k,
            )[g]
        )
        for _ in range(N_BOOT)
    ])

    return point, draws


def summarize(point, draws):
    out = {}

    for i, task in enumerate((*TASKS, "Macro")):
        out[task] = {}

        for j, name in enumerate(METRICS):
            valid = draws[:, i, j]
            valid = valid[np.isfinite(valid)]

            ci = (
                np.percentile(valid, [2.5, 97.5]).tolist()
                if len(valid) >= 0.95 * N_BOOT
                else None
            )

            value = float(point[i, j])

            out[task][name] = {
                "estimate": value,
                "ci95": ci,
                "valid_draws": len(valid),
            }

            print(f"{task:5s} {name:5s} {value:.6f} CI {ci}")

    return out


def self_test():
    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        brier_score_loss,
    )

    rng = np.random.default_rng(42)

    for _ in range(100):
        y = rng.integers(-1, 2, 200)
        p = rng.random(200).round(1)
        w = rng.integers(0, 4, 200).astype(float)

        i = (y >= 0) & (w > 0)

        expected = [
            fn(y[i], p[i], sample_weight=w[i])
            for fn in (
                roc_auc_score,
                average_precision_score,
                brier_score_loss,
            )
        ]

        np.testing.assert_allclose(
            metric(prepare(y, p), w),
            expected,
            atol=1e-12,
        )

    print("PASS | 100 weighted metric tests against scikit-learn")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--pred", type=Path)
    parser.add_argument("--patients", type=Path)
    args = parser.parse_args()

    if args.self_test:
        self_test()

    ids, gy = read_reference()
    py, pp, patients = read_ptb()

    print("PASS | Reference checksum and PTB-XL schema")

    pt, pb = bootstrap(py, pp, patients, 20261227)

    np.testing.assert_allclose(
        pt[:, 0],
        [.9362, .9116, .9415, .9298],
        atol=.00006,
        rtol=0,
    )

    print("=== PTB-XL FOLD 9 ===")
    internal = summarize(pt, pb)

    if args.pred is None:
        print("PASS | GEV4 reproduced; no external predictions read")
        return

    out = args.pred.parent / "gev6_metrics.json"
    require(not out.exists(), "Evaluation output already exists")

    gp, clipping = read_georgia(args.pred, ids)
    groups = ids

    if args.patients:
        with args.patients.open() as f:
            rows = list(csv.DictReader(f))

        mapping = {
            r["record_id"]: r["patient_id"].strip()
            for r in rows
        }

        require(
            len(rows) == len(ids)
            and set(mapping) == set(ids)
            and all(mapping.values()),
            "Invalid Georgia patient map",
        )

        groups = [mapping[key] for key in ids]

    unit = "patient" if args.patients else "recording"

    result = {
        "reference_sha256": REF_SHA,
        "prediction_sha256": hashlib.sha256(
            args.pred.read_bytes()
        ).hexdigest(),
        "bootstrap_replicates": N_BOOT,
        "georgia_unit": unit,
        "georgia_clusters": len(set(groups)),
        "ptbxl": internal,
        "clipping": clipping,
    }

    print("Georgia resampling unit:", unit)

    # Independent cohort resampling for generalization differences.
    for mode, labels in [
        ("primary", gy),
        ("expanded", np.abs(gy)),
    ]:
        print(f"=== GEORGIA {mode.upper()} ===")

        gt, gb = bootstrap(labels, gp, groups, 20261228)
        stats = summarize(gt, gb)

        print("=== GEORGIA MINUS PTB-XL ===")

        result[mode] = {
            "metrics": stats,
            "difference": summarize(gt - pt, gb - pb),
            "counts": {
                t: {
                    "eligible": int((labels[:, j] >= 0).sum()),
                    "positive": int((labels[:, j] == 1).sum()),
                }
                for j, t in enumerate(TASKS)
            },
        }

    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)

    print("DONE |", out)


if __name__ == "__main__":
    main()
