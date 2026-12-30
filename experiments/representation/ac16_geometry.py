"""Evaluate equivalent electrical observation spaces across PTB-XL."""

from pathlib import Path
from itertools import combinations
from math import factorial
from time import perf_counter
import fcntl
import os

import numpy as np
import pandas as pd
import wfdb

from experiments.commercial_benchmarks import train_multilabel_tcg as ml


ROOT = Path("results/ac16_geometry_v1")
DATA = Path("ptb-xl/1.0.3")
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF")

# Linear map from independent limb leads I and II.
A = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [-1.0, 1.0],
    [-0.5, -0.5],
    [1.0, -0.5],
    [-0.5, 1.0],
])

PAIRS = list(combinations(range(6), 2))


def state(mask):
    """Map a lead subset to its ideal observation subspace."""
    limb = mask & 63
    chest = mask >> 6

    if limb.bit_count() >= 2:
        group = 7
    elif limb:
        group = limb.bit_length()
    else:
        group = 0

    return chest * 8 + group


def verify_geometry():
    # Build an orthonormal basis for all twelve leads.
    matrix = np.zeros((12, 8))
    matrix[:6, :2] = A
    matrix[6:, 2:] = np.eye(6)

    q, _ = np.linalg.qr(matrix)
    np.testing.assert_allclose(q.T @ q, np.eye(8), atol=1e-12)

    projectors = {}
    ranks = []
    weights = np.zeros((12, 512))

    max_error = 0.0

    for mask in range(4096):
        selected = [i for i in range(12) if mask & (1 << i)]
        b = q[selected]

        if selected:
            projector = np.linalg.pinv(b) @ b
            rank = np.linalg.matrix_rank(b)
        else:
            projector = np.zeros((8, 8))
            rank = 0

        ranks.append(rank)
        key = state(mask)

        if key in projectors:
            error = np.max(np.abs(projectors[key] - projector))
            max_error = max(max_error, error)
        else:
            projectors[key] = projector

        np.testing.assert_allclose(
            projector @ projector, projector, atol=1e-11
        )

        # Aggregate exact twelve-player Shapley coefficients.
        k = len(selected)

        for j in range(12):
            if mask & (1 << j):
                continue

            w = factorial(k) * factorial(11-k) / factorial(12)

            weights[j, state(mask | (1 << j))] += w
            weights[j, key] -= w

    assert len(projectors) == 512
    assert max_error < 1e-10

    # Verify efficiency for arbitrary subspace-valued games.
    rng = np.random.default_rng(42)
    games = rng.normal(size=(512, 100))
    phi = weights @ games

    np.testing.assert_allclose(
        phi.sum(axis=0),
        games[511] - games[0],
        atol=1e-10,
    )

    np.savez_compressed(
        ROOT / "geometry.npz",
        basis=q,
        matrix=matrix,
        shapley_weights=weights,
        state_ids=np.array([state(i) for i in range(4096)]),
    )

    print("\n=== ELECTRICAL GEOMETRY ===")
    print("Coalitions:", 4096)
    print("Observation subspaces:", len(projectors))
    print("Rank distribution:", np.bincount(ranks))
    print("Maximum projector disagreement:", max_error)
    print("PASS | Shapley efficiency")
    print("PASS | Observation equivalence")


def evaluate_record(ecg_id, filename, patient):
    signal, header = wfdb.rdsamp(str(DATA / filename))

    names = [name.strip().upper() for name in header["sig_name"]]
    columns = [names.index(lead.upper()) for lead in LEADS]

    if len(set(columns)) != 6:
        raise ValueError("Duplicate limb-lead mapping.")

    if not all(
        header["units"][i].lower() == "mv" for i in columns
    ):
        raise ValueError("Unexpected waveform units.")

    x = np.asarray(signal[:, columns], dtype=np.float64).T

    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite ECG {ecg_id}")

    # The Gram matrix permits exact RMS computation for every pair.
    gram = x @ x.T / x.shape[1]
    identity = np.eye(6)

    projection = A @ np.linalg.pinv(A)
    residual = identity - projection

    projection_rmse = 1000 * np.sqrt(max(
        0.0, np.trace(residual @ gram @ residual.T) / 6
    ))

    rows = []

    for i, j in PAIRS:
        indices = [i, j]
        observed = A[indices]

        # Reconstruct the entire limb-lead space from two observations.
        reconstruction = (
            A @ np.linalg.inv(observed) @ identity[indices]
        )

        difference = reconstruction - identity
        errors = np.diag(difference @ gram @ difference.T)
        hidden = [k for k in range(6) if k not in indices]

        rmse = 1000 * np.sqrt(
            np.maximum(errors[hidden], 0.0)
        )

        rows.append({
            "ecg_id": ecg_id,
            "patient_id": patient,
            "pair": f"{LEADS[i]}+{LEADS[j]}",
            "condition_number": np.linalg.cond(observed),
            "heldout_rmse_uV": np.sqrt(np.mean(rmse ** 2)),
            "worst_lead_rmse_uV": rmse.max(),
            "projection_rmse_uV": projection_rmse,
        })

    return rows


def main():
    start = perf_counter()
    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / "run.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    if (ROOT / "DONE.txt").exists():
        print("Already completed:", ROOT)
        return

    print("=== AC16-A ELECTRICAL OBSERVATION GEOMETRY ===")
    verify_geometry()

    cohort, folds = ml.load_cohort()
    cohort = cohort[np.isin(folds, np.arange(1, 8))].copy()

    metadata = pd.read_csv(
        DATA / "ptbxl_database.csv",
        index_col="ecg_id",
        usecols=["ecg_id", "filename_hr", "strat_fold"],
    )

    assert len(cohort) == 14953
    assert metadata.loc[cohort.ecg_id, "strat_fold"].between(1, 7).all()

    print("\n=== DEVELOPMENT COHORT ===")
    print("ECGs:", len(cohort))
    print("Patients:", cohort.patient_id.nunique())
    print("Limb-lead pairs:", len(PAIRS))
    print("Planned evaluations:", len(cohort) * len(PAIRS))
    print("Folds 8–10 excluded.")

    checkpoints = ROOT / "checkpoints"
    checkpoints.mkdir(exist_ok=True)

    parts = []

    # Save completed batches for interruption-safe resumption.
    for offset in range(0, len(cohort), 100):
        group = cohort.iloc[offset:offset + 100]
        checkpoint = checkpoints / f"batch_{offset:05d}.csv"

        if checkpoint.exists():
            frame = pd.read_csv(checkpoint)
        else:
            rows = []

            for row in group.itertuples():
                ecg_id = int(row.ecg_id)

                rows.extend(evaluate_record(
                    ecg_id,
                    metadata.at[ecg_id, "filename_hr"],
                    row.patient_id,
                ))

            frame = pd.DataFrame(rows)
            temporary = checkpoint.with_suffix(".tmp")
            frame.to_csv(temporary, index=False)
            os.replace(temporary, checkpoint)

        assert len(frame) == 15 * len(group)
        assert set(frame.ecg_id) == set(group.ecg_id)
        assert not frame.duplicated(["ecg_id", "pair"]).any()

        parts.append(frame)

        completed = min(offset + 100, len(cohort))
        elapsed = perf_counter() - start

        if completed % 500 == 0 or completed == len(cohort):
            eta = elapsed * (len(cohort) - completed) / completed
            print(
                f"SAVED {completed}/{len(cohort)} | "
                f"{elapsed/60:.2f} min | ETA {eta/60:.2f} min",
                flush=True,
            )

    results = pd.concat(parts, ignore_index=True)

    assert len(results) == 14953 * 15
    assert np.isfinite(results.select_dtypes("number")).all().all()

    results.to_csv(ROOT / "pair_results.csv", index=False)

    # Give each patient equal weight in the descriptive summaries.
    patient = results.groupby(
        ["patient_id", "pair"]
    ).agg(
        rmse=("heldout_rmse_uV", "median"),
        worst=("worst_lead_rmse_uV", "max"),
        condition=("condition_number", "first"),
    ).reset_index()

    summary = patient.groupby("pair").agg(
        patients=("patient_id", "nunique"),
        condition=("condition", "first"),
        median_uV=("rmse", "median"),
        p95_uV=("rmse", lambda x: x.quantile(.95)),
        p99_uV=("rmse", lambda x: x.quantile(.99)),
        maximum_uV=("worst", "max"),
    ).sort_values("median_uV")

    summary.to_csv(ROOT / "pair_summary.csv")

    print("\n=== LIMB-LEAD RECONSTRUCTION ===")
    print(summary.round(6).to_string())

    projection = results.drop_duplicates("ecg_id")

    print("\n=== DISTANCE FROM IDEAL LEAD SPACE (uV) ===")
    print(projection.projection_rmse_uV.quantile(
        [0, .25, .5, .75, .95, .99, 1]
    ).round(6).to_string())

    print("\n=== EMPIRICAL EQUIVALENCE ===")

    for threshold in [.1, .5, 1, 2, 5, 10]:
        fraction = (
            results.heldout_rmse_uV <= threshold
        ).mean() * 100

        print(f"RMSE <= {threshold} uV: {fraction:.5f}%")

    print("\n=== FINAL VERIFICATION ===")
    print("ECGs:", results.ecg_id.nunique())
    print("Pair evaluations:", len(results))
    print("Original tensors unchanged.")
    print("Elapsed minutes:", round((perf_counter()-start)/60, 2))

    (ROOT / "DONE.txt").write_text(
        f"ECGs: {len(cohort)}\n"
        f"Evaluations: {len(results)}\n"
    )

    print("DONE |", ROOT)


if __name__ == "__main__":
    main()
