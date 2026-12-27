"""Evaluate conditional HYP detection and adaptive tensor compression."""

from pathlib import Path
from datetime import datetime
import traceback
import fcntl

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

R = Path("results")
ROOT = R / "priority_statistics_v1"
ROOT.mkdir(parents=True, exist_ok=True)

lock = (ROOT / ".lock").open("a")
fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

OUT = ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
OUT.mkdir()

print("Output:", OUT)

MODELS = [
    "C_ssl",
    "H_physiological",
    "H_invariant_12",
    "GE_12SL_all",
    "Glasgow_all",
    "ECGDeli_all",
    "xresnet101_12lead",
    "inception1d_12lead",
]


def report(ids, names, score, filename):
    """Estimate simultaneous patient-bootstrap intervals."""

    rng = np.random.default_rng(42)
    patients, ix = np.unique(ids, return_inverse=True)
    n = len(patients)

    print("Patient clusters:", n)

    # Preserve all ECGs belonging to each sampled patient.
    point = score(np.ones((1, len(ids)), dtype=int))[0]
    draws = []

    for j in range(200):
        weights = rng.multinomial(
            n, np.full(n, 1 / n), size=50
        )

        draws.append(score(weights[:, ix]))

        if (j + 1) % 20 == 0:
            print(f"Bootstrap {(j + 1) * 50}/10000")

    d = np.vstack(draws)

    if not np.isfinite(d).all():
        raise ValueError("Nonfinite bootstrap estimates")

    # Adjust jointly for the contrasts within this analysis.
    sd = d.std(axis=0, ddof=1)
    z = np.abs(d - point) / np.where(sd > 0, sd, 1)
    critical = np.quantile(z.max(axis=1), 0.95)
    half = critical * sd

    table = pd.DataFrame({
        "comparison": names,
        "estimate": point,
        "adjusted_lower": point - half,
        "adjusted_upper": point + half,
        "bootstrap_sd": sd,
        "excludes_zero": (
            ((point - half > 0) | (point + half < 0))
            & (sd > 0)
        ),
    })

    # A constant bootstrap statistic cannot establish uncertainty.
    table.loc[
        sd == 0, ["adjusted_lower", "adjusted_upper"]
    ] = np.nan

    table.to_csv(OUT / filename, index=False)

    print("Critical value:", round(critical, 6))
    print(table.round(6).to_string(index=False))


def hyp():
    """Compare HYP sensitivity at matched specificity."""

    print("\n=== U1-E MATCHED SPECIFICITY ===")

    scores = []

    for name in MODELS:
        paths = list(R.rglob(name + "_ensemble.npz"))

        if len(paths) != 1:
            raise ValueError(
                f"Expected one archive for {name}: {paths}"
            )

        with np.load(paths[0], allow_pickle=False) as a:
            i = a["ecg_id"].argsort()

            keys = [
                a[k][i] for k in (
                    "ecg_id", "patient_id", "actual", "eligible"
                )
            ]

            if not scores:
                ref = keys

            # Enforce matched recordings, patients and labels.
            for x, b in zip(keys, ref):
                np.testing.assert_array_equal(x, b)

            np.testing.assert_array_equal(
                a["classes"],
                ["CD", "HYP", "MI", "NORM", "STTC"],
            )

            scores.append(a["probabilities"][i, 1])

        print("PASS |", name)

    ids, pid, y, eligible = ref

    assert len(np.unique(ids)) == 2146
    assert len(np.unique(pid)) == 1917
    assert np.isfinite(scores).all()

    # Require interpretable labels for both diagnostic classes.
    ok = eligible[:, 1] & eligible[:, 4]

    groups = [
        ok & (y[:, 4] == s) for s in (0, 1)
    ]

    assert [
        (int(g.sum()), int(y[g, 1].sum()))
        for g in groups
    ] == [(1618, 136), (515, 129)]

    print("PASS | Original U1-D cohort reproduced")

    # Characterize the full high-specificity operating region.
    rows = []

    for label, g in zip(
        ["STTC_absent", "STTC_present"], groups
    ):
        for name, p in zip(MODELS, scores):
            fpr, tpr, thresholds = roc_curve(
                y[g, 1],
                p[g],
                drop_intermediate=False,
            )

            for specificity in [90, 95, 97, 98, 99]:
                feasible = np.flatnonzero(
                    fpr <= (100 - specificity) / 100
                )

                j = feasible[np.argmax(tpr[feasible])]

                rows.append({
                    "model": name,
                    "group": label,
                    "target_specificity": specificity,
                    "achieved_specificity": 1 - fpr[j],
                    "sensitivity": tpr[j],
                    "threshold": thresholds[j],
                })

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "specificity_curves.csv", index=False)

    print("\n=== SENSITIVITY BY SPECIFICITY ===")

    print(
        table.pivot(
            index=["group", "model"],
            columns="target_specificity",
            values="sensitivity",
        ).round(5).to_string()
    )

    # Cache score order to accelerate patient resampling.
    plans = []

    for g in groups:
        pos = np.flatnonzero(g & (y[:, 1] == 1))
        neg = np.flatnonzero(g & (y[:, 1] == 0))

        for p in scores:
            order = neg[np.argsort(-p[neg])]
            plans.append((pos, order, p))

    def score(w):
        rows = []

        for pos, neg, p in plans:
            cumulative = w[:, neg].cumsum(axis=1)

            # Exclude the tied score exceeding the 2% FPR budget.
            k = (
                100 * cumulative <= 2 * cumulative[:, -1:]
            ).sum(axis=1)

            cut = p[neg[k]]

            sensitivity = (
                (p[pos] > cut[:, None]) * w[:, pos]
            ).sum(axis=1) / w[:, pos].sum(axis=1)

            rows.append(sensitivity)

        a, b = np.split(np.array(rows), 2)

        return np.vstack([
            a,
            b,
            b[0] - a[0],
            a[0] - a[1:],
        ]).T

    # Independently verify operating points against sklearn.
    reference = table.loc[
        table.target_specificity == 98, "sensitivity"
    ].to_numpy()

    calculated = score(
        np.ones((1, len(ids)), dtype=int)
    )[0, :16]

    np.testing.assert_allclose(
        reference, calculated, atol=1e-12
    )

    print("PASS | Matched specificity verified")

    labels = [
        s + m for s in ("absent ", "present ")
        for m in MODELS
    ]

    print("\n=== 98% SPECIFICITY STATISTICS ===")

    report(
        pid,
        labels
        + ["SSL present minus absent"]
        + ["SSL absent minus " + m for m in MODELS[1:]],
        score,
        "hyp_statistics.csv",
    )


def compression():
    """Compare adaptive compression against uniform allocation."""

    print("\n=== C3-S COMPRESSION STATISTICS ===")

    root = (
        R / "adaptive_tensor_compression_v1"
        / "20261227_022453_777919"
    )

    df = pd.read_csv(root / "waveforms.csv")

    ref = (
        R / "raw_tensor_compression_v1"
        / "20261227_015849_446887"
        / "predictions_32bit.npz"
    )

    with np.load(ref, allow_pickle=False) as a:
        ids, pid, p, e = [
            a[k] for k in (
                "ecg_id", "patient_id",
                "probabilities", "eligible"
            )
        ]

        actual = a["actual"]
        classes = a["classes"]

    assert len(np.unique(ids)) == len(ids) == 2146

    diffs, labels, summary = [], [], []

    for bits in (8, 10):
        for mode in (
            "uniform", "joint", "diagnostic", "waveform"
        ):
            name = f"{mode}_{bits}"

            t = (
                df[df.variant == name]
                .set_index("ecg_id", verify_integrity=True)
                .loc[ids]
            )

            np.testing.assert_array_equal(t.patient_id, pid)

            with np.load(
                root / (name + ".npz"),
                allow_pickle=False
            ) as a:
                for k, v in [
                    ("ecg_id", ids),
                    ("patient_id", pid),
                    ("eligible", e),
                    ("actual", actual),
                    ("classes", classes),
                ]:
                    np.testing.assert_array_equal(a[k], v)

                q = a["probabilities"]

            # Measure distortion relative to frozen AC15 predictions.
            err = np.abs(q - p)
            flips = ((q >= 0.5) != (p >= 0.5)) & e

            x = np.column_stack([
                t.rmse_uV,
                (err * e).sum(axis=1),
                flips.sum(axis=1),
            ])

            assert np.isfinite(x).all()

            summary.append({
                "variant": name,
                "mean_rmse_uV": t.rmse_uV.mean(),
                "median_rmse_uV": t.rmse_uV.median(),
                "probability_MAE": err[e].mean(),
                "decision_flips": int(flips.sum()),
                "ECGs_changed": int(flips.any(axis=1).sum()),
                "HYP_flips": int(flips[:, 1].sum()),
            })

            print("PASS |", name, "| flips:", flips.sum())

            if mode == "uniform":
                base = x
                sizes = t.packed_bytes
            else:
                # Compare allocations at identical packed byte counts.
                np.testing.assert_array_equal(
                    sizes, t.packed_bytes
                )

                diffs.append(x - base)

                labels.extend([
                    name + " " + k for k in (
                        "mean_RMSE_uV",
                        "probability_MAE_pp",
                        "decision_flips_pp",
                    )
                ])

    table = pd.DataFrame(summary)
    table.to_csv(OUT / "compression_summary.csv", index=False)

    print("\n=== COMPRESSION SUMMARY ===")
    print(table.round(7).to_string(index=False))

    combined = np.hstack(diffs)
    decisions = e.sum(axis=1)

    def score(w):
        # Use all eligible decisions as the probability denominator.
        count = w @ decisions

        den = np.column_stack([
            w.sum(axis=1),
            count / 100,
            count / 100,
        ])

        return (w @ combined) / np.tile(
            den, (1, len(diffs))
        )

    print("\n=== ADAPTIVE MINUS UNIFORM ===")
    print("Negative differences favor adaptive allocation.")

    report(
        pid,
        labels,
        score,
        "compression_statistics.csv",
    )


failed = []

# Keep independent analyses running if one input is unavailable.
for job in (hyp, compression):
    print("\nSTART |", job.__name__)

    try:
        job()
        print("PASS |", job.__name__)
    except Exception:
        failed.append(job.__name__)
        traceback.print_exc()

print("\n=== FINAL VERIFICATION ===")
print("Failed stages:", failed)
print("Original predictions unchanged.")
print("No training performed.")
print("Output:", OUT)

if failed:
    raise SystemExit(1)

print("DONE |", OUT)
