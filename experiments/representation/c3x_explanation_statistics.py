"""Quantify Shapley attribution preservation under adaptive compression."""

from pathlib import Path
from datetime import datetime
import fcntl
import numpy as np
import pandas as pd

SOURCE = Path(
    "results/adaptive_tensor_compression_v1/"
    "20261227_022453_777919"
)

REFERENCE = Path(
    "results/raw_tensor_compression_v1/"
    "20261227_015849_446887"
)

ROOT = Path("results/c3x_explanation_statistics_v1")
ROOT.mkdir(parents=True, exist_ok=True)

lock = (ROOT / ".lock").open("a")
fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

OUT = ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
OUT.mkdir()

print("=== C3-X EXPLANATION PRESERVATION ===")
print("Output:", OUT)


def distances(reference, candidate):
    """Measure attribution distortion independently per ECG and class."""

    numerator = np.sum(reference * candidate, axis=-1)

    denominator = (
        np.linalg.norm(reference, axis=-1)
        * np.linalg.norm(candidate, axis=-1)
    )

    ref_l1 = np.sum(np.abs(reference), axis=-1)

    # Exclude undefined attribution directions.
    valid = (denominator > 1e-15) & (ref_l1 > 1e-12)

    cosine = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=float),
        where=valid,
    )

    relative = np.divide(
        np.sum(np.abs(reference - candidate), axis=-1),
        ref_l1,
        out=np.full_like(ref_l1, np.nan, dtype=float),
        where=valid,
    )

    top_change = (
        np.argmax(np.abs(reference), axis=-1)
        != np.argmax(np.abs(candidate), axis=-1)
    ).astype(float)

    top_change[~valid] = np.nan

    return np.stack([
        1 - np.clip(cosine, -1, 1),
        relative,
        top_change,
    ], axis=-1)


with np.load(
    REFERENCE / "shapley_32bit.npz",
    allow_pickle=False,
) as z:
    ids = z["ecg_id"]
    patients = z["patient_id"]
    phi = z["shapley"].astype(float)
    classes = z["classes"]

assert len(ids) == 128
assert len(np.unique(patients)) == 128
assert phi.shape == (128, 5, 12)
assert np.isfinite(phi).all()

print("PASS | Reference Shapley archive")
print("Patients:", len(patients))

values = {}
summary = []
reference_mask = None

for bits in (8, 10):
    for mode in ("uniform", "joint", "diagnostic", "waveform"):
        name = f"{mode}_{bits}"

        with np.load(
            SOURCE / f"{name}.npz",
            allow_pickle=False,
        ) as z:
            idx = z["explanation_indices"].astype(int)

            np.testing.assert_array_equal(
                z["ecg_id"][idx], ids
            )

            np.testing.assert_array_equal(
                z["patient_id"][idx], patients
            )

            np.testing.assert_array_equal(
                z["classes"], classes
            )

            candidate = z["shapley"].astype(float)
            eligible = z["eligible"][idx].astype(bool)

            if reference_mask is None:
                reference_mask = eligible.copy()

            np.testing.assert_array_equal(
                eligible, reference_mask
            )

        assert candidate.shape == phi.shape
        assert np.isfinite(candidate).all()

        d = distances(phi, candidate)
        d[~eligible] = np.nan

        values[name] = d

        summary.append({
            "variant": name,
            "cosine": 1 - np.nanmean(d[:, :, 0]),
            "relative_L1": np.nanmean(d[:, :, 1]),
            "top_lead_agreement": 1 - np.nanmean(d[:, :, 2]),
        })

        print("PASS |", name)

frame = pd.DataFrame(summary)
frame.to_csv(OUT / "summary.csv", index=False)

print("\n=== EXPLANATION SUMMARY ===")
print(frame.round(7).to_string(index=False))

names = []
contrasts = []

# Test adaptive methods against uniform allocation and each other.
for bits in (8, 10):
    for candidate, reference in (
        ("joint", "uniform"),
        ("diagnostic", "uniform"),
        ("waveform", "uniform"),
        ("joint", "diagnostic"),
        ("joint", "waveform"),
    ):
        a = values[f"{candidate}_{bits}"]
        b = values[f"{reference}_{bits}"]

        delta = a - b

        for j, metric in enumerate((
            "cosine_error",
            "relative_L1",
            "top_lead_disagreement",
        )):
            # Weight each sampled patient equally.
            patient_delta = np.nanmean(delta[:, :, j], axis=1)

            if not np.isfinite(patient_delta).all():
                raise RuntimeError("Undefined patient attribution")

            contrasts.append(patient_delta)
            names.append(f"{bits} {candidate}-{reference} {metric}")

x = np.column_stack(contrasts)
point = x.mean(axis=0)

rng = np.random.default_rng(42)
draws = []

print("\n=== PATIENT BOOTSTRAP ===")

for i in range(100):
    weights = rng.multinomial(
        len(x), np.full(len(x), 1 / len(x)), size=100
    )

    draws.append(weights @ x / len(x))

    if (i + 1) % 10 == 0:
        print("Bootstrap", (i + 1) * 100, "/10000")

d = np.vstack(draws)
sd = d.std(axis=0, ddof=1)

# Control multiplicity jointly across attribution endpoints.
z = np.abs(d - point) / np.where(sd > 0, sd, 1)
critical = np.quantile(z.max(axis=1), 0.95)

lo = point - critical * sd
hi = point + critical * sd

result = pd.DataFrame({
    "comparison": names,
    "difference": point,
    "adjusted_lower": lo,
    "adjusted_upper": hi,
    "significant_improvement": (hi < 0) & (sd > 0),
    "significant_loss": (lo > 0) & (sd > 0),
})

result.loc[
    sd == 0, ["adjusted_lower", "adjusted_upper"]
] = np.nan

result.to_csv(OUT / "paired_statistics.csv", index=False)

print("\n=== ADJUSTED COMPARISONS ===")
print("Negative differences favor the candidate.")
print(result.round(7).to_string(index=False))

print("\n=== FINAL VERIFICATION ===")
print("Patient clusters:", len(x))
print("Contrasts:", len(names))
print("Critical value:", round(critical, 6))
print("Significant improvements:", result.significant_improvement.sum())
print("Significant losses:", result.significant_loss.sum())

(OUT / "DONE.txt").write_text("Completed\n")

print("Original explanations unchanged.")
print("DONE |", OUT)
