"""Evaluate quantile-based explainability analysis on LUDB."""

from pathlib import Path
from itertools import product
import json
import numpy as np
import pandas as pd

from experiments.explainability import ludb_physiology as old

RUN = Path(
    'results/physiological_validation'
)
OUT = Path("results/ludb_e2a_quantiles_v1")

SEED = 42
N_BOOT = 10000
QUANTILES = np.array([
    0.0005, 0.001, 0.0025, 0.005,
    0.01, 0.02, 0.025, 0.05
])
WAVES = ("P", "QRS", "T")
KEY = ["record", "lead", "beat", "wave"]
BEAT_KEY = ["record", "lead", "beat"]

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

require(not OUT.exists(), f"Output already exists: {OUT}")

obs = pd.read_csv(RUN / "landmark_observations.csv")
intervals = pd.read_csv(RUN / "interval_observations.csv")

files = sorted((RUN / "parameters").glob("*.csv"))
require(len(files) == 200, "Incomplete parameter cache")

params = pd.concat(
    [pd.read_csv(p) for p in files],
    ignore_index=True
)

require(len(params) == 6174, "Unexpected fit count")
require(
    not params.duplicated(BEAT_KEY).any(),
    "Duplicate parameter rows"
)

columns = [f"p{i}" for i in range(31)]

require(
    np.isfinite(params[columns].to_numpy()).all(),
    "Nonfinite cached parameters"
)

records = np.sort(params.record.unique())
require(len(records) == 200, "Unexpected record count")

rng = np.random.default_rng(SEED)
shuffled = rng.permutation(records)
development = set(shuffled[:120])
evaluation = set(shuffled[120:])

require(not development & evaluation, "Split leakage")
require(
    development | evaluation == set(records),
    "Incomplete subject partition"
)

print("=== E2-A COHORT ===")
print("Cached fits:", len(params))
print("Development subjects:", len(development))
print("Evaluation subjects:", len(evaluation))

# Reconstruct the original balanced components.
rows = []

for row in params.itertuples(index=False):
    p = np.array([getattr(row, c) for c in columns])
    groups = old.reconstruct_groups(p)

    for wave in WAVES:
        x = np.asarray(groups[wave])
        energy = x ** 2
        total = energy.sum()

        if not np.isfinite(total) or total <= 1e-12:
            continue

        if np.max(np.abs(x)) < 0.005:
            continue

        cumulative = np.cumsum(energy) / total
        peak_index = int(np.argmax(np.abs(x)))

        item = {
            "record": row.record,
            "lead": row.lead,
            "beat": row.beat,
            "wave": wave,
            "peak_index": peak_index,
            "anchor_ms": row.anchor_ms
        }

        for i, q in enumerate(QUANTILES):
            item[f"on_{i}"] = int(
                np.searchsorted(cumulative, q)
            )
            item[f"off_{i}"] = int(
                np.searchsorted(cumulative, 1 - q)
            )

        rows.append(item)

cache = pd.DataFrame(rows)

require(
    not cache.duplicated(KEY).any(),
    "Duplicate reconstructed waves"
)

reference = obs.pivot(
    index=KEY,
    columns="landmark",
    values="reference_ms"
).reset_index().rename(columns={
    "onset": "reference_onset",
    "offset": "reference_offset",
    "peak": "reference_peak"
})

original = obs.pivot(
    index=KEY,
    columns="landmark",
    values="estimated_ms"
).reset_index().rename(columns={
    "onset": "original_onset",
    "offset": "original_offset",
    "peak": "original_peak"
})

data = reference.merge(
    original, on=KEY, validate="one_to_one"
).merge(
    cache, on=KEY, validate="one_to_one"
)

require(
    len(data) == len(reference),
    "Missing cached parameters for matched landmarks"
)

required_columns = {
    "reference_onset",
    "reference_offset",
    "reference_peak",
    "original_onset",
    "original_offset",
    "original_peak",
    "peak_index",
    "anchor_ms"
}

require(
    required_columns.issubset(data.columns),
    f"Missing columns: {required_columns - set(data.columns)}"
)

require(
    not any(
        str(c).endswith(("_x", "_y"))
        for c in data.columns
    ),
    "Unexpected merge column collision"
)

print("PASS | Cache alignment and merge schema")
print("Matched waves:", len(data))

T = np.asarray(old.T)

baseline = int(np.flatnonzero(
    np.isclose(QUANTILES, 0.025)
)[0])

def predictions(frame, i, j):
    on = frame[f"on_{i}"].to_numpy(dtype=int)
    off = frame[f"off_{j}"].to_numpy(dtype=int)
    peak = frame["peak_index"].to_numpy(dtype=int)

    valid = (
        (on > 0)
        & (off < len(T) - 1)
        & (on <= peak)
        & (peak <= off)
    )

    anchor = frame["anchor_ms"].to_numpy()

    onset = anchor + T[np.clip(on, 0, len(T)-1)]
    offset = anchor + T[np.clip(off, 0, len(T)-1)]

    return onset, offset, valid

# Verify exact reproduction of archived landmarks.
on, off, valid = predictions(data, baseline, baseline)

require(valid.all(), "Original validity mismatch")

np.testing.assert_allclose(
    on,
    data["original_onset"],
    atol=1e-6,
    rtol=0
)

np.testing.assert_allclose(
    off,
    data["original_offset"],
    atol=1e-6,
    rtol=0
)

np.testing.assert_allclose(
    data["anchor_ms"].to_numpy()
    + T[data["peak_index"].to_numpy(dtype=int)],
    data["original_peak"],
    atol=1e-6,
    rtol=0
)

print("PASS | Original landmark reproduction")

# Select thresholds exclusively on development subjects.
selected = {}
search = []

for wave in WAVES:
    dev = data.loc[
        data.record.isin(development)
        & data.wave.eq(wave)
    ].copy()

    candidates = []

    for i, j in product(
        range(len(QUANTILES)),
        repeat=2
    ):
        on, off, valid = predictions(dev, i, j)

        if not valid.all():
            continue

        onset_error = np.abs(
            on - dev["reference_onset"]
        )
        offset_error = np.abs(
            off - dev["reference_offset"]
        )

        score = (
            (onset_error + offset_error) / 2
        ).groupby(dev.record).mean().mean()

        item = {
            "wave": wave,
            "on_index": i,
            "off_index": j,
            "on_quantile": float(QUANTILES[i]),
            "off_quantile": float(1 - QUANTILES[j]),
            "development_mae": float(score)
        }

        candidates.append(item)
        search.append(item)

    require(candidates, f"No valid candidates: {wave}")

    best = min(
        candidates,
        key=lambda x: x["development_mae"]
    )

    selected[wave] = best

    print(
        f"LOCKED | {wave} | "
        f"{best['on_quantile']:.4f} - "
        f"{best['off_quantile']:.4f} | "
        f"dev MAE={best['development_mae']:.3f} ms | "
        f"valid candidates={len(candidates)}"
    )

# Persist the locked configuration before evaluation.
OUT.mkdir(parents=True, exist_ok=False)

(OUT / "locked_thresholds.json").write_text(
    json.dumps(selected, indent=2)
)

pd.DataFrame({
    "record": records,
    "split": [
        "development" if r in development else "evaluation"
        for r in records
    ]
}).to_csv(OUT / "split.csv", index=False)

pd.DataFrame(search).to_csv(
    OUT / "development_search.csv",
    index=False
)

held = data.loc[
    data.record.isin(evaluation)
].copy()

held["new_onset"] = np.nan
held["new_offset"] = np.nan
held["valid"] = False

for wave, choice in selected.items():
    mask = held.wave.eq(wave)
    frame = held.loc[mask]

    on, off, valid = predictions(
        frame,
        choice["on_index"],
        choice["off_index"]
    )

    held.loc[mask, "new_onset"] = np.where(
        valid, on, np.nan
    )
    held.loc[mask, "new_offset"] = np.where(
        valid, off, np.nan
    )
    held.loc[mask, "valid"] = valid

def summarize(
    frame, reference, baseline, candidate, label
):
    matched = frame.dropna(
        subset=[reference, baseline, candidate]
    ).copy()

    require(len(matched) > 0, f"No matches: {label}")

    e0 = matched[baseline] - matched[reference]
    e1 = matched[candidate] - matched[reference]

    improvement = (
        e0.abs() - e1.abs()
    ).groupby(matched.record).mean().to_numpy()

    boot_rng = np.random.default_rng(SEED)

    indices = boot_rng.integers(
        0,
        len(improvement),
        size=(N_BOOT, len(improvement))
    )

    draws = improvement[indices].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])

    return {
        "endpoint": label,
        "records": len(improvement),
        "eligible": len(frame),
        "matched": len(matched),
        "coverage_pct": 100 * len(matched) / len(frame),
        "baseline_median": e0.abs().median(),
        "candidate_median": e1.abs().median(),
        "baseline_mae": e0.abs().mean(),
        "candidate_mae": e1.abs().mean(),
        "baseline_bias": e0.mean(),
        "candidate_bias": e1.mean(),
        "subject_mean_gain": improvement.mean(),
        "ci_low": lo,
        "ci_high": hi
    }

results = []

for wave in WAVES:
    frame = held.loc[held.wave.eq(wave)]

    for boundary in ("onset", "offset"):
        results.append(summarize(
            frame,
            f"reference_{boundary}",
            f"original_{boundary}",
            f"new_{boundary}",
            f"{wave}_{boundary}"
        ))

# Reconstruct intervals from the selected boundaries.
wide = held.pivot(
    index=BEAT_KEY,
    columns="wave",
    values=[
        "new_onset",
        "new_offset",
        "original_onset",
        "original_offset"
    ]
)

definitions = {
    "PR": (
        ("onset", "QRS"),
        ("onset", "P")
    ),
    "P_duration": (
        ("offset", "P"),
        ("onset", "P")
    ),
    "QRS_duration": (
        ("offset", "QRS"),
        ("onset", "QRS")
    ),
    "QT": (
        ("offset", "T"),
        ("onset", "QRS")
    ),
    "T_duration": (
        ("offset", "T"),
        ("onset", "T")
    )
}

for name, (end, start) in definitions.items():
    original_interval = (
        wide[(f"original_{end[0]}", end[1])]
        - wide[(f"original_{start[0]}", start[1])]
    ).rename("reproduced_ms")

    candidate_interval = (
        wide[(f"new_{end[0]}", end[1])]
        - wide[(f"new_{start[0]}", start[1])]
    ).rename("candidate_ms")

    calculated = pd.concat(
        [original_interval, candidate_interval],
        axis=1
    ).reset_index()

    frame = intervals.loc[
        intervals.record.isin(evaluation)
        & intervals.interval.eq(name)
    ].merge(
        calculated,
        on=BEAT_KEY,
        how="left",
        validate="one_to_one"
    )

    require(
        frame["reproduced_ms"].notna().all(),
        f"Missing baseline interval: {name}"
    )

    np.testing.assert_allclose(
        frame["reproduced_ms"],
        frame["estimated_ms"],
        atol=1e-6,
        rtol=0
    )

    print(f"PASS | Original {name} reproduction")

    results.append(summarize(
        frame,
        "reference_ms",
        "estimated_ms",
        "candidate_ms",
        name
    ))

summary = pd.DataFrame(results)

held.to_csv(
    OUT / "heldout_landmarks.csv",
    index=False
)

summary.to_csv(
    OUT / "evaluation_summary.csv",
    index=False
)

print("\n=== HELD-OUT BOUNDARY AND INTERVAL RESULTS ===")
print(summary.round(3).to_string(index=False))

print("\n=== MATCHED-WAVE COVERAGE ===")
print(
    held.groupby("wave").valid
    .agg(["sum", "count", "mean"])
    .round(5).to_string()
)

print("\n=== E2-A ENDPOINT SUMMARY ===")

improved = summary.ci_low.gt(0)
worsened = summary.ci_high.lt(0)
inconclusive = ~(improved | worsened)

print("Improved:", int(improved.sum()))
print("Worsened:", int(worsened.sum()))
print("Inconclusive:", int(inconclusive.sum()))

print("\nPositive subject_mean_gain favors E2-A.")
print("Confidence intervals are pointwise, unadjusted.")
print("Evaluation is conditional on original matched waves.")

(OUT / "DONE.txt").write_text("E2-A completed\n")

print(f"\nDONE | {OUT}")
