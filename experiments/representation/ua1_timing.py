"""Prepare aligned, label-free timing inputs for the TCG architecture."""

from datetime import datetime
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path("results/ua1_timing_v1")
TENSORS = Path("results/hyp_twelve_lead_v1/tensors")
AC15 = Path("results/ac15_hierarchical_v1")
SSL = Path('results/self_supervised_learning/C_ssl_ensemble.npz')
META = Path("ptb-xl/1.0.3/ptbxl_database.csv")

SEEDS = (42, 43, 44, 45, 46)

FIELDS = (
    "elapsed_s",
    "log_previous_RR_s",
    "log_next_RR_s",
    "has_previous_RR",
    "has_next_RR",
)


def timing(qrs, hz):
    """Build relative time and aligned adjacent intervals."""
    qrs = np.asarray(qrs)

    assert qrs.ndim == 1 and len(qrs) >= 1
    assert np.isfinite(qrs).all()
    assert np.all(qrs == np.floor(qrs))
    assert np.all(qrs >= 0)
    assert np.isfinite(hz) and hz > 0

    qrs = qrs.astype(np.int64)
    rr = np.diff(qrs) / hz

    assert (rr > 0).all()

    raw = np.zeros((len(qrs), 3), dtype=np.float64)
    valid = np.ones_like(raw, dtype=bool)

    raw[:, 0] = (qrs - qrs[0]) / hz
    raw[1:, 1] = rr
    raw[:-1, 2] = rr

    valid[0, 1] = False
    valid[-1, 2] = False

    return raw, valid


def verify():
    raw, mask = timing([120, 420, 1020], 300)

    np.testing.assert_allclose(
        raw, [[0, 0, 1], [1, 1, 2], [3, 2, 0]]
    )

    np.testing.assert_array_equal(
        mask, [[1, 0, 1], [1, 1, 1], [1, 1, 0]]
    )

    moved, moved_mask = timing([1020, 1320, 1920], 300)

    np.testing.assert_array_equal(raw, moved)
    np.testing.assert_array_equal(mask, moved_mask)

    single, single_mask = timing([120], 300)

    np.testing.assert_array_equal(single, [[0, 0, 0]])
    np.testing.assert_array_equal(single_mask, [[1, 0, 0]])

    print("PASS | Irregular RR, time-origin invariance and one-beat tests")


def find_cache():
    candidates = []

    for f in AC15.rglob("H_physiological_ensemble.npz"):
        parent = f.parent

        required = [parent / "beat_features.npz"]

        for seed in SEEDS:
            required += [
                parent / f"H_physiological_seed{seed}.pt",
                parent / f"H_physiological_seed{seed}.npz",
            ]

        if all(p.is_file() for p in required):
            candidates.append(parent / "beat_features.npz")

    if len(candidates) != 1:
        raise RuntimeError(f"Expected one completed AC15 cache: {candidates}")

    return candidates[0]


def main():
    verify()
    cache = find_cache()

    # Read only identifiers and offsets, not the morphology feature array.
    with np.load(cache, allow_pickle=False) as z:
        ids = z["ecg_id"]
        offsets = z["offsets"].astype(np.int64)

    assert len(ids) == len(np.unique(ids)) == 19228
    assert offsets.shape == (len(ids) + 1,)
    assert offsets[0] == 0 and offsets[-1] == 217001
    assert np.all((np.diff(offsets) >= 1) & (np.diff(offsets) <= 33))

    meta = pd.read_csv(
        META,
        usecols=["ecg_id", "patient_id", "strat_fold"],
    )

    assert meta.ecg_id.is_unique

    meta = meta.set_index("ecg_id").loc[ids]

    folds = meta.strat_fold.to_numpy()
    patients = meta.patient_id.to_numpy()

    assert np.isin(folds, np.arange(1, 10)).all()
    assert np.isfinite(patients).all()

    assert (
        int((folds <= 7).sum()),
        int((folds == 8).sum()),
        int((folds == 9).sum()),
    ) == (14953, 2129, 2146)

    assert meta.groupby("patient_id").strat_fold.nunique().max() == 1

    with np.load(SSL, allow_pickle=False) as z:
        np.testing.assert_array_equal(ids[folds == 9], z["ecg_id"])
        np.testing.assert_array_equal(patients[folds == 9], z["patient_id"])

    print("PASS | Frozen SSL cohort and exact beat offsets")
    print("Morphology cache:", cache)

    paths = {}

    for path in TENSORS.glob("*.npz"):
        match = re.search(r"(\d+)$", path.stem)

        if match is None:
            continue

        ecg = int(match.group(1))

        assert ecg not in paths
        paths[ecg] = path

    assert all(int(i) in paths for i in ids)

    raw = np.zeros((offsets[-1], 3), dtype=np.float64)
    valid = np.zeros_like(raw, dtype=bool)

    qrs_all = np.empty(offsets[-1], dtype=np.int64)
    sampling_hz = np.empty(len(ids), dtype=np.float64)

    for i, ecg in enumerate(ids):
        with np.load(paths[int(ecg)], allow_pickle=False) as z:
            assert int(z["ecg_id"].item()) == int(ecg)
            qrs = z["qrs_samples"]
            hz = float(z["sampling_hz"].item())

        start, end = offsets[i:i+2]

        assert len(qrs) == end - start, f"Beat mismatch: {ecg}"

        r, v = timing(qrs, hz)

        raw[start:end] = r
        valid[start:end] = v

        qrs_all[start:end] = qrs
        sampling_hz[i] = hz

        if (i + 1) % 2000 == 0 or i + 1 == len(ids):
            print(f"Aligned {i+1}/{len(ids)} ECGs")

    # Log-transform RR without treating absent intervals as observations.
    values = raw.copy()

    for j in (1, 2):
        values[valid[:, j], j] = np.log(raw[valid[:, j], j])

    beat_folds = np.repeat(folds, np.diff(offsets))
    train = beat_folds <= 7

    center = np.empty(3)
    scale = np.empty(3)

    for j in range(3):
        a = values[train & valid[:, j], j]

        assert len(a) > 0

        center[j] = a.mean()
        scale[j] = max(a.std(), 1e-7)

    standardized = (values - center) / scale
    clipped = valid & (np.abs(standardized) > 10)

    normalized = np.where(
        valid,
        np.clip(standardized, -10, 10),
        0,
    )

    features = np.column_stack([
        normalized, valid[:, 1:],
    ]).astype(np.float32)

    assert features.shape == (217001, 5)
    assert np.isfinite(features).all()

    assert (
        valid[:, 1].sum()
        == valid[:, 2].sum()
        == len(raw) - len(ids)
    )

    print("PASS | Timing aligned for every beat")
    print("PASS | Normalization fitted exclusively on folds 1-7")

    for name, mask in (
        ("train", train),
        ("stop", beat_folds == 8),
        ("validation", beat_folds == 9),
    ):
        print(
            f"{name}: beats={mask.sum()} clipped_fraction="
            f"{clipped[mask].sum()/valid[mask].sum():.8f}"
        )

    print(
        "RR seconds percentiles:",
        np.round(
            np.percentile(raw[valid[:, 1], 1], [1, 5, 50, 95, 99]),
            6,
        ),
    )

    print("Sampling Hz:", np.unique(sampling_hz))

    digest = sha256()

    for a in (ids, offsets, folds, qrs_all, sampling_hz):
        digest.update(np.ascontiguousarray(a).tobytes())

    out = Path("results/physiological_timing")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Results already exist: {out}")
    out.mkdir(parents=True)

    np.savez_compressed(
        out / "timing_features.npz",
        ecg_id=ids,
        patient_id=patients,
        folds=folds,
        offsets=offsets,
        timing_features=features,
        raw_seconds=raw.astype(np.float32),
        available=valid,
        qrs_samples=qrs_all,
        sampling_hz=sampling_hz,
        center=center,
        scale=scale,
        fields=np.array(FIELDS),
        source_cache=np.array(str(cache)),
        timing_sha256=np.array(digest.hexdigest()),
    )

    print("Timing SHA256:", digest.hexdigest())
    print("Original tensors and models unchanged; no diagnostic labels read.")
    print("DONE |", out / "timing_features.npz")


if __name__ == "__main__":
    main()
