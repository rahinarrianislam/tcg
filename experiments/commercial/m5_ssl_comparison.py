"""Benchmark self-supervised TCG against matched ECG classifiers."""

import fcntl
from pathlib import Path
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.commercial import m3_paired as m
from experiments.commercial import train_multilabel_tcg as ml

SSL = Path("results/ssl_morphology_v1/d87089eb724fc6f9569a")
ROOT = Path("results/m5_ssl_comparison_v1")

JOBS = [
    (SSL, "C_ssl"),
    (m.H, "H_invariant_12"),
    (m.A, "H_physiological"),
    (m.M, "GE_12SL_all"),
    (m.M, "Glasgow_all"),
    (m.M, "ECGDeli_all"),
    (m.W, "xresnet101_12lead"),
    (m.W, "inception1d_12lead"),
]

NAMES = [name for _, name in JOBS]
DRAWS = 10000


def audit_controls():
    """Check whether supervised controls selected identical checkpoints."""

    print("\n=== SUPERVISED CONTROL AUDIT ===")

    for seed in range(42, 47):
        histories = []
        probabilities = []

        for strategy in ("A_scratch", "B_long_supervised"):
            tag = f"{strategy}_seed{seed}"

            history = pd.read_csv(
                SSL / f"{tag}_history.csv"
            )

            histories.append(history)

            with np.load(SSL / f"{tag}.npz") as z:
                probabilities.append(z["probabilities"])

        a, b = histories

        # Compare early training trajectories and selected stopping epochs.
        common = min(len(a), len(b))

        history_delta = np.max(np.abs(
            a.stopping.to_numpy()[:common]
            - b.stopping.to_numpy()[:common]
        ))

        prediction_delta = np.max(np.abs(
            probabilities[0] - probabilities[1]
        ))

        print(
            f"Seed {seed} | "
            f"scratch best={int(a.loc[a.stopping.idxmin(), 'epoch'])} | "
            f"long best={int(b.loc[b.stopping.idxmin(), 'epoch'])} | "
            f"history delta={history_delta:.10g} | "
            f"prediction delta={prediction_delta:.10g}"
        )


def main():
    """Estimate paired performance differences across frozen models."""

    started = perf_counter()

    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / ".lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    out = ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir()

    print("=== M5 SELF-SUPERVISED CLINICAL BENCHMARK ===")
    print("Output:", out)

    audit_controls()

    # Reconstruct the existing matched validation cohort.
    cohort, folds = ml.load_cohort()
    y, eligible = ml.load_targets(cohort, folds)

    assert list(ml.CLASSES) == m.C

    validation = np.asarray(folds) == 9

    ids = cohort.ecg_id.to_numpy()[validation]
    pid = cohort.patient_id.to_numpy()[validation]

    assert len(ids) == 2146
    assert np.all(np.diff(ids) > 0)

    assert set(pid).isdisjoint(
        cohort.patient_id.to_numpy()[~validation]
    )

    y = y[validation]
    eligible = eligible[validation].astype(bool)

    patients, inverse = np.unique(pid, return_inverse=True)

    assert len(patients) == 1917

    # Verify identities, eligibility masks and ensemble predictions.
    predictions = np.stack([
        m.load(root, name, ids, pid, y, eligible)
        for root, name in JOBS
    ])

    plans = m.prepare(predictions, y, eligible, inverse)

    m.check(predictions, y, eligible, inverse, plans)

    print("PASS | Metrics verified against sklearn")
    print("PASS | Patient separation")
    print("PASS | Fold 10 excluded")

    point = m.score(
        plans, np.ones((1, len(patients)))
    )[0]

    rows = []

    for j, name in enumerate(NAMES):
        for c, label in enumerate(m.C):
            rows.append({
                "model": name,
                "class": label,
                "AUROC": point[j, c, 0],
                "AP": point[j, c, 1],
            })

        rows.append({
            "model": name,
            "class": "MACRO",
            "AUROC": point[j, :, 0].mean(),
            "AP": point[j, :, 1].mean(),
        })

    results = pd.DataFrame(rows)
    results.to_csv(out / "classification.csv", index=False)

    print("\n=== MACRO RESULTS ===")
    print(
        results[results["class"] == "MACRO"]
        .sort_values("AP", ascending=False)
        .round(6).to_string(index=False)
    )

    print("\n=== HYP RESULTS ===")
    print(
        results[results["class"] == "HYP"]
        .sort_values("AP", ascending=False)
        .round(6).to_string(index=False)
    )

    hyp = m.C.index("HYP")

    def contrast(scores):
        # Compare the same SSL ensemble against every reference.
        macro = scores.mean(axis=2)
        hypertrophy = scores[:, :, hyp, :]

        endpoints = np.concatenate(
            [macro, hypertrophy], axis=-1
        )

        return endpoints[:, :1] - endpoints[:, 1:]

    delta = contrast(point[None])[0]

    rng = np.random.default_rng(57)
    draws = []

    print("\n=== PATIENT-CLUSTERED PAIRED BOOTSTRAP ===")

    for start in range(0, DRAWS, 40):
        weights = rng.multinomial(
            len(patients),
            np.full(len(patients), 1 / len(patients)),
            size=min(40, DRAWS - start),
        )

        draws.append(contrast(m.score(plans, weights)))

        if (start + len(weights)) % 1000 == 0:
            print(f"Bootstrap {start + len(weights)}/{DRAWS}")

    draws = np.concatenate(draws)

    # Adjust all macro and HYP comparisons simultaneously.
    se = draws.std(axis=0, ddof=1)

    if np.any(se <= 0):
        raise RuntimeError("Degenerate bootstrap contrast.")

    maximum = np.abs(
        (draws - delta) / se
    ).reshape(DRAWS, -1).max(axis=1)

    critical = np.quantile(maximum, .95)

    comparisons = []

    metrics = (
        "macro_AUROC",
        "macro_AP",
        "HYP_AUROC",
        "HYP_AP",
    )

    for j, name in enumerate(NAMES[1:]):
        for k, metric in enumerate(metrics):
            d = delta[j, k]

            low = d - critical * se[j, k]
            high = d + critical * se[j, k]

            comparisons.append({
                "candidate": "C_ssl",
                "reference": name,
                "metric": metric,
                "difference": d,
                "adjusted_lower": low,
                "adjusted_upper": high,
                "outcome": (
                    "higher" if low > 0
                    else "lower" if high < 0
                    else "unclear"
                ),
            })

    table = pd.DataFrame(comparisons)

    table.to_csv(out / "paired_comparisons.csv", index=False)

    np.savez_compressed(
        out / "bootstrap.npz",
        differences=draws,
        references=np.array(NAMES[1:]),
        metrics=np.array(metrics),
    )

    print("\n=== SELF-SUPERVISION MINUS REFERENCE ===")
    print(table.round(6).to_string(index=False))

    print("\n=== FINAL VERIFICATION ===")
    print("Models:", len(NAMES))
    print("Patients:", len(patients))
    print("Bootstrap draws:", DRAWS)
    print("Contrasts:", len(table))
    print("Critical value:", round(critical, 6))
    print(table.outcome.value_counts().to_string())

    elapsed = (perf_counter() - started) / 60

    (out / "DONE.txt").write_text(
        f"Contrasts: {len(table)}\n"
        f"Elapsed minutes: {elapsed:.3f}\n"
    )

    print("Original predictions unchanged.")
    print(f"Elapsed: {elapsed:.2f} minutes")
    print("DONE |", out)


if __name__ == "__main__":
    main()
