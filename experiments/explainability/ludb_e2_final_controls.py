"""Evaluate final explainability controls on LUDB."""

from pathlib import Path
from itertools import combinations
import json
import warnings
import numpy as np
import pandas as pd
import neurokit2 as nk

from experiments.explainability import ludb_physiology as old

RUN = Path('results/physiological_validation')
E2A = Path("results/ludb_e2a_quantiles_v1")
E2C = Path("results/ludb_e2c_dwt_v1")
FOLLOW = Path("results/ludb_e2c_followup_v1")
OUT = Path("results/ludb_e2_final_controls_v1")

FS = old.FS
SEED = 42
N_BOOT = 10000
RADII = (10, 20, 40)
KEY = ["record", "lead", "beat"]
WKEY = KEY + ["wave"]
LKEY = WKEY + ["landmark"]
COLS = [f"p{i}" for i in range(31)]

DWT_KEYS = {
    ("P", "onset"): "ECG_P_Onsets",
    ("P", "offset"): "ECG_P_Offsets",
    ("QRS", "onset"): "ECG_R_Onsets",
    ("QRS", "offset"): "ECG_R_Offsets",
    ("T", "onset"): "ECG_T_Onsets",
    ("T", "offset"): "ECG_T_Offsets"
}

INTERVALS = {
    "PR": (
        ("QRS", "onset"), ("P", "onset")
    ),
    "P_duration": (
        ("P", "offset"), ("P", "onset")
    ),
    "QRS_duration": (
        ("QRS", "offset"), ("QRS", "onset")
    ),
    "QT": (
        ("T", "offset"), ("QRS", "onset")
    ),
    "T_duration": (
        ("T", "offset"), ("T", "onset")
    )
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

for source in (RUN, E2A, E2C, FOLLOW):
    require(
        (source / "DONE.txt").exists(),
        f"Incomplete source: {source}"
    )

require(not OUT.exists(), f"Output exists: {OUT}")

split = pd.read_csv(E2A / "split.csv")
evaluation = set(
    split.loc[split.split.eq("evaluation"), "record"]
)

require(len(evaluation) == 80, "Evaluation split mismatch")

refs = pd.read_csv(RUN / "landmark_observations.csv")
refs = refs.loc[refs.record.isin(evaluation)].copy()

refs = refs.loc[
    refs.landmark.isin(["onset", "offset"])
].copy()

e2a = pd.read_csv(E2A / "heldout_landmarks.csv")

e2c = pd.read_csv(E2C / "landmark_observations.csv")
e2c = e2c.loc[e2c.record.isin(evaluation)].copy()

paths = {
    int(p.stem): p
    for p in old.locate_records()
}

require(
    evaluation.issubset(paths),
    "Missing evaluation recordings"
)

OUT.mkdir(parents=True, exist_ok=False)

config = {
    "evaluation_subjects": 80,
    "seed": SEED,
    "bootstrap_draws": N_BOOT,
    "boundary_radii_ms": RADII,
    "substitution_taper_ms": 25,
    "substitution_method": "single_beat",
    "neurokit_version": nk.__version__,
    "primary_coverage_margin_ms": 100
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2)
)

print("=== FINAL LUDB NUMERICAL CONTROLS ===")
print("Evaluation subjects:", len(evaluation))
print("NeuroKit2:", nk.__version__)

def rmse(x, y):
    return float(np.sqrt(np.mean((x - y) ** 2)))

def corr(x, y):
    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])

def holm(values):
    p = np.asarray(values, dtype=float)
    out = np.full(len(p), np.nan)

    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]

    if len(order):
        adjusted = np.maximum.accumulate(
            p[order] * np.arange(len(order), 0, -1)
        )
        out[order] = np.minimum(adjusted, 1)

    return out

def paired_stats(frame, first, second):
    paired = frame.dropna(
        subset=[first, second, "reference_ms"]
    )

    if paired.empty:
        return {"paired": 0, "subjects": 0}

    e0 = (paired[first] - paired.reference_ms).abs()
    e1 = (paired[second] - paired.reference_ms).abs()

    effects = (
        e1 - e0
    ).groupby(paired.record).mean().to_numpy()

    rng = np.random.default_rng(SEED)

    draws = effects[
        rng.integers(
            0, len(effects),
            size=(N_BOOT, len(effects))
        )
    ].mean(axis=1)

    lo, hi = np.quantile(draws, [0.025, 0.975])

    p = (
        1 + np.sum(
            np.abs(draws - effects.mean())
            >= abs(effects.mean())
        )
    ) / (N_BOOT + 1)

    return {
        "paired": len(paired),
        "subjects": len(effects),
        "first_median": e0.median(),
        "second_median": e1.median(),
        "subject_mean_penalty": effects.mean(),
        "ci_low": lo,
        "ci_high": hi,
        "p_bootstrap": p
    }

# E2-A2: Reuse archived results for matched comparisons.
print("\n=== E2-A2: MATCHED METHOD COMPARISON ===")

calibrated = e2a.melt(
    id_vars=WKEY,
    value_vars=["new_onset", "new_offset"],
    var_name="landmark",
    value_name="calibrated_ms"
)

calibrated["landmark"] = (
    calibrated.landmark.str.replace(
        "new_", "", regex=False
    )
)

matched = refs[
    LKEY + ["reference_ms", "estimated_ms"]
].rename(columns={
    "estimated_ms": "original_ms"
}).merge(
    calibrated,
    on=LKEY,
    validate="one_to_one"
).merge(
    e2c[
        LKEY + [
            "reference_ms",
            "measured_ms",
            "reconstructed_ms",
            "fully_covered"
        ]
    ].rename(columns={
        "reference_ms": "dwt_reference_ms"
    }),
    on=LKEY,
    validate="one_to_one"
)

require(
    len(matched) == len(refs),
    "Matched landmark count mismatch"
)

np.testing.assert_allclose(
    matched.reference_ms,
    matched.dwt_reference_ms,
    atol=1e-6,
    rtol=0
)

METHODS = [
    "original_ms",
    "calibrated_ms",
    "measured_ms",
    "reconstructed_ms"
]

def make_intervals(frame, fields):
    rows = []

    for keys, group in frame.groupby(KEY):
        lookup = {
            (r.wave, r.landmark): r
            for r in group.itertuples(index=False)
        }

        for name, (end, start) in INTERVALS.items():
            if end not in lookup or start not in lookup:
                continue

            a, b = lookup[end], lookup[start]

            item = dict(zip(KEY, keys))
            item["endpoint"] = name
            item["fully_covered"] = bool(
                a.fully_covered and b.fully_covered
            )

            for field in fields:
                value = (
                    getattr(a, field) - getattr(b, field)
                )

                if field != "reference_ms" and value <= 0:
                    value = np.nan

                item[field] = value

            rows.append(item)

    return pd.DataFrame(rows)

intervals = make_intervals(
    matched, ["reference_ms", *METHODS]
)

matched["endpoint"] = (
    matched.wave + "_" + matched.landmark
)

combined = pd.concat(
    [matched, intervals],
    ignore_index=True
)

method_results = []
method_tests = []

for endpoint, group in combined.groupby("endpoint"):
    eligible = group.loc[group.fully_covered]

    common = eligible.dropna(
        subset=["reference_ms", *METHODS]
    )

    if common.empty:
        continue

    for method in METHODS:
        error = common[method] - common.reference_ms

        method_results.append({
            "endpoint": endpoint,
            "method": method,
            "reference_count": len(group),
            "eligible": len(eligible),
            "common_count": len(common),
            "subjects": common.record.nunique(),
            "median_absolute_ms": error.abs().median(),
            "mean_absolute_ms": error.abs().mean(),
            "bias_ms": error.mean()
        })

    for first, second in combinations(METHODS, 2):
        item = {
            "endpoint": endpoint,
            "first": first,
            "second": second
        }

        item.update(
            paired_stats(common, first, second)
        )

        method_tests.append(item)

method_results = pd.DataFrame(method_results)
method_tests = pd.DataFrame(method_tests)

method_tests["p_holm"] = holm(
    method_tests.p_bootstrap
)

method_results.to_csv(
    OUT / "matched_method_summary.csv", index=False
)

method_tests.to_csv(
    OUT / "matched_method_statistics.csv", index=False
)

combined.to_csv(
    OUT / "matched_method_observations.csv", index=False
)

print(
    method_results.pivot(
        index="endpoint",
        columns="method",
        values="median_absolute_ms"
    ).round(3).to_string()
)

# E2-A statistics on its original evaluation population.
a2_tests = []

for endpoint, group in combined.groupby("endpoint"):
    item = {"endpoint": endpoint}

    item.update(
        paired_stats(
            group, "original_ms", "calibrated_ms"
        )
    )

    a2_tests.append(item)

a2_tests = pd.DataFrame(a2_tests)

a2_tests["p_holm"] = holm(
    a2_tests.p_bootstrap
)

a2_tests.to_csv(
    OUT / "e2a_adjusted_statistics.csv", index=False
)

print("\n=== E2-A MULTIPLICITY CORRECTION ===")

print(
    a2_tests[[
        "endpoint", "paired",
        "subject_mean_penalty",
        "ci_low", "ci_high", "p_holm"
    ]].round(4).to_string(index=False)
)

# E2-C6 and E2-C7: Reuse individual cached reconstructions.
boundary_rows = []
substitution_rows = []
failures = []

length = old.PRE + old.POST
taper_samples = int(round(0.025 * FS))

taper = np.ones(length)

ramp = 0.5 - 0.5 * np.cos(
    np.linspace(0, np.pi, taper_samples)
)

taper[:taper_samples] = ramp
taper[-taper_samples:] = ramp[::-1]

def delineate(x, peaks):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        _, waves = nk.ecg_delineate(
            x,
            rpeaks=peaks,
            sampling_rate=FS,
            method="dwt",
            show=False
        )

    result = {}

    for name in set(DWT_KEYS.values()):
        require(name in waves, f"Missing DWT field: {name}")

        values = np.asarray(waves[name], dtype=float)

        require(
            len(values) == len(peaks),
            f"DWT alignment mismatch: {name}"
        )

        result[name] = values

    return result

def estimate(result, field, beat, n):
    if result is None:
        return np.nan

    value = result[field][beat]

    if not np.isfinite(value) or not 0 <= value < n:
        return np.nan

    return float(value * 1000 / FS)

print("\n=== E2-C6 / E2-C7: BOUNDARY AND SUBSTITUTION ===")

for count, record in enumerate(
    sorted(evaluation), start=1
):
    signal = old.load_signal(paths[record])
    peaks, detection_lead = old.detect_beats(signal)

    params = pd.read_csv(
        RUN / "parameters" / f"{record}.csv"
    )

    require(
        not params.duplicated(KEY).any(),
        f"Duplicate fits: {record}"
    )

    record_refs = refs.loc[refs.record.eq(record)]

    for row in params.itertuples(index=False):
        lead = row.lead
        beat = int(row.beat)
        j = old.LEADS.index(lead)

        anchor = int(round(row.anchor_ms * FS / 1000))

        require(
            0 <= beat < len(peaks),
            "Invalid beat index"
        )

        require(
            anchor == peaks[beat],
            "Cached anchor mismatch"
        )

        start = anchor - old.PRE
        stop = anchor + old.POST

        measured = signal[:, j]

        require(
            start >= 0 and stop <= len(measured),
            "Invalid fit window"
        )

        x = measured[start:stop]

        p = np.array([
            getattr(row, c) for c in COLS
        ])

        y = np.asarray(
            old.model.model_10cdf(old.T, p),
            dtype=float
        )

        require(
            y.shape == x.shape,
            "Reconstruction shape mismatch"
        )

        require(
            np.isfinite(y).all(),
            "Nonfinite reconstruction"
        )

        beat_refs = record_refs.loc[
            record_refs.lead.eq(lead)
            & record_refs.beat.eq(beat)
        ]

        if beat_refs.empty:
            continue

        # Measure local errors around annotated boundaries.
        for ref in beat_refs.itertuples(index=False):
            center = int(round(
                ref.reference_ms * FS / 1000
            )) - start

            for radius_ms in RADII:
                radius = int(round(radius_ms * FS / 1000))

                a = center - radius
                b = center + radius + 1

                if a < 0 or b > len(x) or b-a < 5:
                    continue

                for order in (0, 1, 2):
                    dx = np.diff(x[a:b], n=order) * FS**order
                    dy = np.diff(y[a:b], n=order) * FS**order

                    scale = np.sqrt(np.mean(dx**2))
                    scale_y = np.sqrt(np.mean(dy**2))

                    boundary_rows.append({
                        "record": record,
                        "lead": lead,
                        "beat": beat,
                        "wave": ref.wave,
                        "landmark": ref.landmark,
                        "radius_ms": radius_ms,
                        "order": order,
                        "rmse": rmse(dx, dy),
                        "normalized_rmse": (
                            rmse(dx, dy) / scale
                            if scale > 1e-12 else np.nan
                        ),
                        "energy_ratio": (
                            (scale_y / scale)**2
                            if scale > 1e-12 else np.nan
                        ),
                        "correlation": corr(dx, dy)
                    })

        # Replace only this beat, tapering the two edges.
        substituted = measured.copy()

        substituted[start:stop] = (
            x + taper * (y - x)
        )

        result = None

        if len(peaks) >= 2:
            try:
                result = delineate(substituted, peaks)

            except Exception as exc:
                failures.append({
                    "record": record,
                    "lead": lead,
                    "beat": beat,
                    "error": str(exc)
                })
        else:
            failures.append({
                "record": record,
                "lead": lead,
                "beat": beat,
                "error": "Fewer than two QRS anchors"
            })

        for ref in beat_refs.itertuples(index=False):
            landmark = (ref.wave, ref.landmark)

            if landmark not in DWT_KEYS:
                continue

            center = int(round(
                ref.reference_ms * FS / 1000
            )) - start

            substitution_rows.append({
                "record": record,
                "lead": lead,
                "beat": beat,
                "wave": ref.wave,
                "landmark": ref.landmark,
                "reference_ms": ref.reference_ms,
                "substituted_ms": estimate(
                    result,
                    DWT_KEYS[landmark],
                    beat,
                    len(measured)
                ),
                "inside_untapered_region": bool(
                    taper_samples <= center
                    < length-taper_samples
                )
            })

    if count % 5 == 0 or count == len(evaluation):
        print(
            f"Processed {count}/{len(evaluation)} | "
            f"substitution failures={len(failures)}"
        )

boundary = pd.DataFrame(boundary_rows)
substitution = pd.DataFrame(substitution_rows)

boundary.to_csv(
    OUT / "boundary_derivative_observations.csv",
    index=False
)

substitution.to_csv(
    OUT / "single_beat_observations.csv",
    index=False
)

pd.DataFrame(
    failures,
    columns=["record", "lead", "beat", "error"]
).to_csv(
    OUT / "single_beat_failures.csv",
    index=False
)

metrics = [
    "normalized_rmse",
    "energy_ratio",
    "correlation"
]

group_cols = [
    "wave", "landmark", "radius_ms", "order"
]

boundary_summary = (
    boundary.groupby(
        ["record", *group_cols]
    )[metrics].median().reset_index()
    .groupby(group_cols)[metrics]
    .median().reset_index()
)

boundary_summary.to_csv(
    OUT / "boundary_derivative_summary.csv",
    index=False
)

boundary_by_lead = (
    boundary.groupby(
        ["record", "lead", *group_cols]
    )[metrics].median().reset_index()
    .groupby(["lead", *group_cols])[metrics]
    .median().reset_index()
)

boundary_by_lead.to_csv(
    OUT / "boundary_derivative_by_lead.csv",
    index=False
)

print("\n=== E2-C6: LOCAL BOUNDARY PRESERVATION ===")

print(
    boundary_summary.loc[
        boundary_summary.radius_ms.eq(20)
    ].round(4).to_string(index=False)
)

# Compare substitution and continuous reconstruction
# on the same observations.
sub = substitution.merge(
    e2c[
        LKEY + [
            "reference_ms",
            "measured_ms",
            "reconstructed_ms",
            "fully_covered"
        ]
    ].rename(columns={
        "reference_ms": "archived_reference_ms"
    }),
    on=LKEY,
    validate="one_to_one"
)

require(
    len(sub) == len(substitution),
    "Substitution alignment mismatch"
)

np.testing.assert_allclose(
    sub.reference_ms,
    sub.archived_reference_ms,
    atol=1e-6,
    rtol=0
)

sub["fully_covered"] = (
    sub.fully_covered
    & sub.inside_untapered_region
)

SUB_METHODS = [
    "measured_ms",
    "reconstructed_ms",
    "substituted_ms"
]

sub_intervals = make_intervals(
    sub, ["reference_ms", *SUB_METHODS]
)

sub["endpoint"] = (
    sub.wave + "_" + sub.landmark
)

sub_combined = pd.concat(
    [sub, sub_intervals],
    ignore_index=True
)

sub_results = []
sub_tests = []

for endpoint, group in sub_combined.groupby("endpoint"):
    eligible = group.loc[group.fully_covered]

    common = eligible.dropna(
        subset=["reference_ms", *SUB_METHODS]
    )

    if common.empty:
        continue

    for method in SUB_METHODS:
        error = common[method] - common.reference_ms

        sub_results.append({
            "endpoint": endpoint,
            "method": method,
            "reference_count": len(group),
            "eligible": len(eligible),
            "common_count": len(common),
            "subjects": common.record.nunique(),
            "detection_pct": (
                100 * eligible[method].notna().mean()
            ),
            "median_absolute_ms": error.abs().median(),
            "mean_absolute_ms": error.abs().mean()
        })

    for first, second in combinations(SUB_METHODS, 2):
        item = {
            "endpoint": endpoint,
            "first": first,
            "second": second
        }

        item.update(
            paired_stats(common, first, second)
        )

        sub_tests.append(item)

sub_results = pd.DataFrame(sub_results)
sub_tests = pd.DataFrame(sub_tests)

sub_tests["p_holm"] = holm(
    sub_tests.p_bootstrap
)

sub_results.to_csv(
    OUT / "single_beat_summary.csv", index=False
)

sub_tests.to_csv(
    OUT / "single_beat_statistics.csv", index=False
)

sub_combined.to_csv(
    OUT / "single_beat_matched_observations.csv",
    index=False
)

print("\n=== E2-C7: SINGLE-BEAT SUBSTITUTION ===")

print(
    sub_results.pivot(
        index="endpoint",
        columns="method",
        values="median_absolute_ms"
    ).round(3).to_string()
)

print("\n=== E2-C7: ADJUSTED PAIRED STATISTICS ===")

print(
    sub_tests[[
        "endpoint", "first", "second",
        "paired", "subject_mean_penalty",
        "ci_low", "ci_high", "p_holm"
    ]].round(4).to_string(index=False)
)

# E2-C8: Audit record 74 without changing the original detector.
print("\n=== E2-C8: RECORD 74 DETECTOR AUDIT ===")

signal = old.load_signal(paths[74])
original_peaks, original_lead = old.detect_beats(signal)

print("Original detection lead:", original_lead)
print("Original usable anchors:", original_peaks.tolist())

detector_rows = []

for j, lead in enumerate(old.LEADS):
    try:
        peaks = np.asarray(
            old.processing.xqrs_detect(
                sig=signal[:, j],
                fs=FS,
                verbose=False
            ),
            dtype=int
        )

        usable = peaks[
            (peaks >= old.PRE)
            & (peaks + old.POST <= len(signal))
        ]

        detector_rows.append({
            "lead": lead,
            "detected": len(peaks),
            "usable": len(usable),
            "excluded_by_window": len(peaks)-len(usable),
            "peaks": peaks.tolist(),
            "usable_peaks": usable.tolist(),
            "rr_ms": (
                np.diff(peaks)*1000/FS
            ).tolist()
        })

    except Exception as exc:
        detector_rows.append({
            "lead": lead,
            "error": str(exc)
        })

print(json.dumps(detector_rows, indent=2))

(OUT / "record_74_detector_audit.json").write_text(
    json.dumps(detector_rows, indent=2)
)

print("\n=== FINAL CONTROL STATUS ===")
print("Boundary observations:", len(boundary))
print("Substitution observations:", len(substitution))
print("Substitution failures:", len(failures))
print("Matched method tests:", len(method_tests))
print("Substitution tests:", len(sub_tests))
print("Positive penalty means the second method is worse.")
print("Holm correction applied within each analysis family.")
print("Confidence intervals remain pointwise.")

(OUT / "DONE.txt").write_text(
    "Final LUDB numerical controls completed\n"
)

print(f"\nDONE | {OUT}")
