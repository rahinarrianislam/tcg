"""Compare TCG, commercial features and waveform classifiers."""

import hashlib
import os
import time
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


C = "CD HYP MI NORM STTC".split()

R = Path("results")
M = R / 'matched_diagnostic_benchmark'
W = R / 'matched_waveform_benchmark'
H = R / "hyp_lead_comparison_v1"
A = R / 'physiological_transformer'

JOBS = [
    (H, "H_invariant_12"),
    (A, "H_physiological"),
    (M, "GE_12SL_all"),
    (M, "Glasgow_all"),
    (M, "ECGDeli_all"),
    (W, "xresnet101_12lead"),
    (W, "inception1d_12lead"),
    (H, "D_invariant_3"),
    (M, "GE_12SL_3lead"),
    (M, "Glasgow_3lead"),
    (M, "ECGDeli_3lead"),
    (W, "xresnet101_3lead"),
    (W, "inception1d_3lead"),
]

NAMES = [name for _, name in JOBS]
B = 10000


def get(z, *keys):
    for key in keys:
        if key in z:
            return z[key]

    raise KeyError(
        f"Need {keys}, available fields: {z.files}"
    )


def load(root, name, ids, pid, y, mask):
    files = list(root.rglob("*.npz"))

    allowed = {
        name.lower(),
        name.lower() + "_ensemble",
        "ensemble_" + name.lower(),
        name.lower() + "_predictions",
    }

    hits = [
        p for p in files
        if p.stem.lower() in allowed
    ]

    if len(hits) > 1:
        hits = [
            p for p in hits
            if "ensemble" in p.stem.lower()
        ]

    if len(hits) != 1:
        print("Directory:", root)

        examples = [
            str(p.relative_to(root))
            for p in files
            if "seed" not in p.name.lower()
        ]

        print("Available archives:", examples[:20])

        raise ValueError(
            f"{name}: expected one ensemble archive, found {len(hits)}"
        )

    with np.load(hits[0], allow_pickle=False) as z:
        # Reorder by ECG identity before matching predictions.
        e = get(z, "ecg_id", "ecg_ids", "ids")
        i = np.argsort(e)

        np.testing.assert_array_equal(e[i], ids)

        np.testing.assert_array_equal(
            get(
                z,
                "patient_id",
                "patient_ids",
                "patients",
            )[i],
            pid,
        )

        labels = list(
            get(z, "classes", "class_names").astype(str)
        )

        if sorted(labels) != sorted(C):
            raise ValueError(f"Unexpected classes: {labels}")

        j = [labels.index(k) for k in C]

        np.testing.assert_array_equal(
            get(
                z,
                "eligible",
                "usable",
                "mask",
            )[i][:, j],
            mask,
        )

        np.testing.assert_array_equal(
            get(
                z,
                "actual",
                "targets",
                "y",
                "y_true",
            )[i][:, j],
            y,
        )

        a = get(
            z,
            "probabilities",
            "probs",
            "predictions",
            "scores",
        )

        if a.shape != y.shape:
            raise ValueError(
                f"Unexpected prediction shape: {a.shape}"
            )

        # Confirm the saved ensemble equals the seed average.
        if "seed_probabilities" in z:
            np.testing.assert_allclose(
                a,
                z["seed_probabilities"].mean(0),
                atol=1e-6,
            )

        p = a[i][:, j].astype(float)

        if not np.isfinite(p[mask]).all():
            raise ValueError("Nonfinite eligible predictions.")

        if not np.all(
            (p[mask] >= 0) & (p[mask] <= 1)
        ):
            raise ValueError("Invalid probability range.")

        print("PASS |", name, "|", hits[0].name)

        return p


def prepare(p, y, mask, idx):
    # Cache sorted observations and tied-score boundaries.
    plans = []

    for a in p:
        for c in range(5):
            i = np.flatnonzero(mask[:, c])
            i = i[np.argsort(-a[i, c])]

            s = a[i, c]

            ends = np.r_[
                np.flatnonzero(np.diff(s)),
                len(i) - 1,
            ]

            plans.append((
                idx[i],
                y[i, c].astype(float),
                ends,
            ))

    return plans


def score(plans, w):
    out = []

    for ids, t, ends in plans:
        u = w[:, ids]

        tp = np.cumsum(
            u * t,
            axis=1,
        )[:, ends]

        n = np.cumsum(
            u,
            axis=1,
        )[:, ends]

        fp = n - tp

        pos = tp[:, -1]
        neg = fp[:, -1]

        if min(pos.min(), neg.min()) <= 0:
            raise ValueError(
                "Single-class bootstrap sample."
            )

        d = np.diff(
            tp,
            axis=1,
            prepend=0,
        )

        # Give tied positive-negative pairs half credit.
        auc = (
            d * (
                neg[:, None]
                - fp
                + .5 * np.diff(
                    fp,
                    axis=1,
                    prepend=0,
                )
            )
        ).sum(1) / (pos * neg)

        # Weighted stepwise average precision.
        ap = (
            d * tp / np.maximum(n, 1)
        ).sum(1) / pos

        out.append(np.stack([auc, ap], 1))

    return np.stack(out, 1).reshape(
        len(w), -1, 5, 2
    )


def check(p, y, mask, idx, plans):
    # Verify ordinary and patient-weighted scores independently.
    weights = (
        np.ones(idx.max() + 1),
        np.random.default_rng(7).integers(
            0, 4, idx.max() + 1
        ),
    )

    for w in weights:
        a = score(plans, w[None])[0]

        for k, v in enumerate(p):
            for c in range(5):
                m = mask[:, c]

                reference = [
                    fn(
                        y[m, c],
                        v[m, c],
                        sample_weight=w[idx[m]],
                    )
                    for fn in (
                        roc_auc_score,
                        average_precision_score,
                    )
                ]

                np.testing.assert_allclose(
                    a[k, c],
                    reference,
                    atol=1e-11,
                    rtol=0,
                )


def main():
    from experiments.commercial_benchmarks import (
        train_multilabel_tcg as ml,
    )

    print("=== M3 MATCHED ECG BENCHMARK ===")
    print("Models:", len(JOBS))
    print("Bootstrap draws:", B)

    cohort, folds = ml.load_cohort()

    y, mask = ml.load_targets(
        cohort,
        folds,
    )

    assert list(ml.CLASSES) == C

    m = np.asarray(folds) == 9

    ids = cohort.ecg_id.to_numpy()[m]
    pid = cohort.patient_id.to_numpy()[m]

    assert not (
        set(pid)
        & set(cohort.patient_id.to_numpy()[~m])
    )

    patients, idx = np.unique(
        pid,
        return_inverse=True,
    )

    assert len(ids) == 2146
    assert len(patients) == 1917
    assert np.all(np.diff(ids) > 0)

    y = y[m]
    mask = mask[m].astype(bool)

    assert np.isin(y[mask], [0, 1]).all()

    print("\n=== COHORT ===")
    print("ECGs:", len(ids))
    print("Patients:", len(patients))
    print("Classes:", C)
    print("Eligible:", mask.sum(0))
    print("Positive:", (y * mask).sum(0))
    print("PASS | Patient separation")
    print("PASS | Fold 10 excluded")

    print("\n=== PREDICTION VERIFICATION ===")

    models = []

    for root, name in JOBS:
        try:
            models.append(
                load(root, name, ids, pid, y, mask)
            )
        except Exception as exc:
            print(
                "BLOCKED |",
                name,
                "|",
                str(exc)[:400],
            )

    if len(models) != len(JOBS):
        raise RuntimeError(
            "Missing or incompatible prediction archives. "
            "No comparisons made."
        )

    p = np.stack(models)

    plans = prepare(p, y, mask, idx)

    check(p, y, mask, idx, plans)

    print("PASS | Weighted sklearn verification")
    print("PASS | Exact matched cohort")
    print("PASS | All prediction archives")

    # Fingerprint the implementation and all comparison inputs.
    digest = hashlib.sha256(
        Path(__file__).read_bytes()
    )

    for a in (ids, pid, y, mask, p):
        digest.update(a.tobytes())

    from experiments.output_directory import output_directory
    out = output_directory('paired_commercial_statistics', digest.hexdigest()[:20])
    out.mkdir(parents=True, exist_ok=True)

    print("Output:", out)

    base = score(
        plans,
        np.ones((1, len(patients))),
    )[0]

    totals = pd.DataFrame(
        base.mean(1),
        index=NAMES,
        columns=["AUROC", "AP"],
    )

    print("\n=== MACRO PERFORMANCE ===")
    print(
        totals.sort_values(
            "AUROC", ascending=False
        ).round(6).to_string()
    )

    totals.to_csv(out / "macro.csv")

    per_class = pd.DataFrame(
        base.reshape(-1, 2),
        index=pd.MultiIndex.from_product(
            [NAMES, C],
            names=["model", "class"],
        ),
        columns=["AUROC", "AP"],
    )

    per_class.to_csv(out / "classes.csv")

    print("\n=== CLASSWISE AUROC ===")
    print(
        per_class["AUROC"]
        .unstack()
        .round(6)
        .to_string()
    )

    print("\n=== CLASSWISE AP ===")
    print(
        per_class["AP"]
        .unstack()
        .round(6)
        .to_string()
    )

    # Reproduce previously reported H5 and AC15 results.
    np.testing.assert_allclose(
        base.mean(1)[:2],
        [
            [.935043, .829843],
            [.932475, .826826],
        ],
        atol=2e-6,
        rtol=0,
    )

    print("PASS | H5 and AC15 metrics reproduced")

    pairs = (
        [
            (i, j)
            for i in (0, 1)
            for j in range(2, 7)
        ]
        + [(1, 0)]
        + [(7, j) for j in range(8, 13)]
    )

    def delta(a):
        b = a.mean(2)

        return np.stack([
            b[:, i] - b[:, j]
            for i, j in pairs
        ], 1).reshape(len(a), -1)

    d = delta(base[None])[0]

    print("\n=== PAIRED PATIENT BOOTSTRAP ===")
    print("Statistical contrasts:", len(d))

    start = time.monotonic()
    chunks = []

    for k in range(0, B, 250):
        file = out / f"batch{k}.npy"

        if not file.exists():
            rng = np.random.default_rng([2026, k])

            # Apply identical patient multiplicities to every model.
            rows = []

            for _ in range(5):
                w = rng.multinomial(
                    len(patients),
                    np.full(
                        len(patients),
                        1 / len(patients),
                    ),
                    50,
                )

                rows.append(delta(score(plans, w)))

            np.save(
                out / "temp.npy",
                np.vstack(rows),
            )

            os.replace(out / "temp.npy", file)

        a = np.load(file, allow_pickle=False)

        assert a.shape == (250, len(d))
        assert np.isfinite(a).all()

        chunks.append(a)

        elapsed = (time.monotonic() - start) / 60

        print(
            f"Bootstrap {k + 250}/{B} "
            f"| {elapsed:.2f} min"
        )

    draws = np.vstack(chunks)

    se = draws.std(0, ddof=1)
    assert np.all(se > 0)

    # Simultaneous intervals from maximum standardized deviations.
    critical = np.quantile(
        np.max(
            np.abs((draws - d) / se),
            axis=1,
        ),
        .95,
    )

    table = pd.DataFrame(
        [
            (NAMES[i], NAMES[j], metric)
            for i, j in pairs
            for metric in ("AUROC", "AP")
        ],
        columns=["model", "reference", "metric"],
    )

    table["delta"] = d
    table["low"] = d - critical * se
    table["high"] = d + critical * se

    table["outcome"] = np.select(
        [
            table.low > 0,
            table.high < 0,
        ],
        [
            "higher",
            "lower",
        ],
        "unclear",
    )

    table.to_csv(out / "paired.csv", index=False)

    print("\n=== SIMULTANEOUS 95% INTERVALS ===")
    print("Positive differences favor the candidate.")
    print("Critical value:", round(critical, 6))

    print(table.round(6).to_string(index=False))

    print("\n=== FINAL SUMMARY ===")
    print("Models:", len(NAMES))
    print("Patients:", len(patients))
    print("Statistical contrasts:", len(d))
    print("Bootstrap draws:", len(draws))
    print(table.outcome.value_counts().to_string())

    elapsed = (time.monotonic() - start) / 60

    (out / "DONE.txt").write_text(
        f"{B} draws, {len(d)} contrasts, "
        f"critical={critical}\n"
    )

    print("Original predictions unchanged.")
    print(f"Bootstrap elapsed: {elapsed:.2f} minutes")
    print("DONE |", out)


if __name__ == "__main__":
    lock = (R / ".m3.lock").open("a")

    fcntl.flock(
        lock,
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    main()
