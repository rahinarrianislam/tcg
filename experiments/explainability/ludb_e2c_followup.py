"""Conduct follow-up explainability experiments on LUDB."""

from pathlib import Path
import json
import traceback
import warnings
import numpy as np
import pandas as pd
import neurokit2 as nk

from experiments.explainability import ludb_physiology as old

RUN = Path('results/physiological_validation')
E2A = Path("results/ludb_e2a_quantiles_v1")
E2C = Path("results/ludb_e2c_dwt_v1")
OUT = Path("results/ludb_e2c_followup_v1")

FS = old.FS
SEED = 42
N_BOOT = 10000
MARGINS = (0, 25, 50, 100)
COLS = [f"p{i}" for i in range(31)]
KEY = ["record", "lead", "beat"]
LENGTH = old.PRE + old.POST

LANDMARKS = {
    ("P", "onset"): "ECG_P_Onsets",
    ("P", "peak"): "ECG_P_Peaks",
    ("P", "offset"): "ECG_P_Offsets",
    ("QRS", "onset"): "ECG_R_Onsets",
    ("QRS", "offset"): "ECG_R_Offsets",
    ("T", "onset"): "ECG_T_Onsets",
    ("T", "peak"): "ECG_T_Peaks",
    ("T", "offset"): "ECG_T_Offsets"
}

INTERVALS = {
    "PR": (("QRS", "onset"), ("P", "onset")),
    "P_duration": (("P", "offset"), ("P", "onset")),
    "QRS_duration": (("QRS", "offset"), ("QRS", "onset")),
    "QT": (("T", "offset"), ("QRS", "onset")),
    "T_duration": (("T", "offset"), ("T", "onset"))
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

require(not OUT.exists(), f"Output exists: {OUT}")

for folder in (RUN, E2A, E2C):
    require(
        (folder / "DONE.txt").exists(),
        f"Incomplete source: {folder}"
    )

reference = pd.read_csv(
    RUN / "landmark_observations.csv"
)

archived = pd.read_csv(
    E2C / "landmark_observations.csv"
)

split = pd.read_csv(E2A / "split.csv")

evaluation = set(
    split.loc[split.split.eq("evaluation"), "record"]
)

require(len(evaluation) == 80, "Split mismatch")

paths = sorted(
    old.locate_records(),
    key=lambda p: int(p.stem)
)

require(len(paths) == 200, "Incomplete cohort")

OUT.mkdir(parents=True, exist_ok=False)

config = {
    "seed": SEED,
    "bootstrap_draws": N_BOOT,
    "neurokit_version": nk.__version__,
    "margins_ms": MARGINS,
    "primary_margin_ms": 100,
    "primary_cohort": "E2A_evaluation",
    "assembly_methods": ["hann", "nearest"],
    "uncovered_samples": "measured_fallback",
    "derivatives": "finite_difference",
    "multiplicity": "Holm"
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2)
)

print("=== E2-C FOLLOW-UP ===")
print("Evaluation subjects:", len(evaluation))
print("Coverage margins:", MARGINS)
print("NeuroKit2:", nk.__version__)

weights = np.hanning(LENGTH + 2)[1:-1]

observations = []
derivatives = []
failures = []
diagnostics = []
assembly_quality = []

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

    for name in set(LANDMARKS.values()):
        require(name in waves, f"Missing {name}")

        values = np.asarray(waves[name], dtype=float)

        require(
            len(values) == len(peaks),
            f"Alignment mismatch: {name}"
        )

        result[name] = values

    return result

def estimate(result, key, beat, n):
    if result is None:
        return np.nan

    value = result[key][beat]

    if not np.isfinite(value) or not 0 <= value < n:
        return np.nan

    return float(value * 1000 / FS)

def rmse(x, y):
    return float(np.sqrt(np.mean((x - y) ** 2)))

def correlation(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    return float(np.corrcoef(x, y)[0, 1])

for count, path in enumerate(paths, start=1):
    record = int(path.stem)

    signal = old.load_signal(path)
    peaks, detection_lead = old.detect_beats(signal)

    params = pd.read_csv(
        RUN / "parameters" / f"{record}.csv"
    )

    refs = reference.loc[
        reference.record.eq(record)
    ]

    require(
        not params.duplicated(KEY).any(),
        f"Duplicate fits: {record}"
    )

    for j, lead in enumerate(old.LEADS):
        measured = signal[:, j].copy()
        n = len(measured)

        numerator = np.zeros(n)
        denominator = np.zeros(n)
        nearest_distance = np.full(n, np.inf)
        nearest = measured.copy()
        overlap = np.zeros(n, dtype=int)

        decoded_beats = {}

        for row in params.loc[
            params.lead.eq(lead)
        ].itertuples(index=False):

            beat = int(row.beat)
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

            require(
                start >= 0 and stop <= n,
                "Invalid reconstruction window"
            )

            p = np.array([
                getattr(row, c) for c in COLS
            ])

            decoded = np.asarray(
                old.model.model_10cdf(old.T, p),
                dtype=float
            )

            require(
                decoded.shape == (LENGTH,),
                "Decoded shape mismatch"
            )

            require(
                np.isfinite(decoded).all(),
                "Nonfinite decoded waveform"
            )

            decoded_beats[beat] = (start, stop, decoded)

            numerator[start:stop] += weights * decoded
            denominator[start:stop] += weights
            overlap[start:stop] += 1

            indices = np.arange(start, stop)
            distance = np.abs(indices - anchor)

            replace = distance < nearest_distance[indices]

            selected = indices[replace]

            nearest[selected] = decoded[replace]
            nearest_distance[selected] = distance[replace]

        covered = denominator > 0

        require(
            np.array_equal(
                covered, np.isfinite(nearest_distance)
            ),
            "Assembly coverage mismatch"
        )

        hann = measured.copy()

        hann[covered] = (
            numerator[covered] / denominator[covered]
        )

        assembly_quality.append({
            "record": record,
            "lead": lead,
            "coverage_pct": 100 * covered.mean(),
            "overlap_pct": 100 * (overlap > 1).mean(),
            "assembly_difference_uV": (
                1000 * rmse(hann[covered], nearest[covered])
                if covered.any() else np.nan
            )
        })

        outputs = {}

        for condition, waveform in (
            ("measured", measured),
            ("hann", hann),
            ("nearest", nearest)
        ):
            try:
                outputs[condition] = delineate(
                    waveform, peaks
                )

            except Exception as exc:
                outputs[condition] = None

                failures.append({
                    "record": record,
                    "lead": lead,
                    "condition": condition,
                    "error": str(exc)
                })

                if record == 74:
                    diagnostics.append({
                        "record": record,
                        "lead": lead,
                        "condition": condition,
                        "signal_samples": n,
                        "peak_count": len(peaks),
                        "peaks": peaks.tolist(),
                        "rr_ms": (
                            np.diff(peaks) * 1000 / FS
                        ).tolist(),
                        "signal_finite": bool(
                            np.isfinite(waveform).all()
                        ),
                        "signal_std_mV": float(
                            np.std(waveform)
                        ),
                        "traceback": traceback.format_exc()
                    })

        lead_refs = refs.loc[refs.lead.eq(lead)]

        for (beat, wave), group in lead_refs.groupby(
            ["beat", "wave"]
        ):
            beat = int(beat)

            if beat not in decoded_beats:
                continue

            start, stop, decoded = decoded_beats[beat]

            wave_start = int(np.floor(
                group.reference_ms.min() * FS / 1000
            ))

            wave_stop = int(np.ceil(
                group.reference_ms.max() * FS / 1000
            )) + 1

            coverage = {}

            for margin_ms in MARGINS:
                margin = int(round(margin_ms * FS / 1000))
                a = wave_start - margin
                b = wave_stop + margin

                coverage[f"covered_{margin_ms}"] = bool(
                    a >= 0
                    and b <= n
                    and b > a
                    and covered[a:b].all()
                )

            for row in group.itertuples(index=False):
                landmark = (wave, row.landmark)

                if landmark not in LANDMARKS:
                    continue

                item = {
                    "record": record,
                    "lead": lead,
                    "beat": beat,
                    "wave": wave,
                    "landmark": row.landmark,
                    "reference_ms": row.reference_ms
                }

                item.update(coverage)

                for condition in outputs:
                    item[f"{condition}_ms"] = estimate(
                        outputs[condition],
                        LANDMARKS[landmark],
                        beat,
                        n
                    )

                observations.append(item)

            # Derivatives are evaluated on individual fitted beats,
            # avoiding continuous reconstruction stitching.
            if wave_start < start or wave_stop > stop:
                continue

            a = wave_start - start
            b = wave_stop - start

            x = measured[wave_start:wave_stop]
            y = decoded[a:b]

            if len(x) < 5:
                continue

            for order in (0, 1, 2):
                dx = np.diff(x, n=order) * FS ** order
                dy = np.diff(y, n=order) * FS ** order

                scale = np.sqrt(np.mean(dx ** 2))
                decoded_scale = np.sqrt(np.mean(dy ** 2))

                derivatives.append({
                    "record": record,
                    "lead": lead,
                    "beat": beat,
                    "wave": wave,
                    "order": order,
                    "samples": len(dx),
                    "rmse": rmse(dx, dy),
                    "normalized_rmse": (
                        rmse(dx, dy) / scale
                        if scale > 1e-12 else np.nan
                    ),
                    "energy_ratio": (
                        (decoded_scale / scale) ** 2
                        if scale > 1e-12 else np.nan
                    ),
                    "correlation": correlation(dx, dy)
                })

    if count % 10 == 0 or count == len(paths):
        print(
            f"Processed {count}/{len(paths)} | "
            f"failures={len(failures)}"
        )

obs = pd.DataFrame(observations)
deriv = pd.DataFrame(derivatives)
quality = pd.DataFrame(assembly_quality)

obs.to_csv(
    OUT / "landmark_observations.csv", index=False
)

deriv.to_csv(
    OUT / "derivative_observations.csv", index=False
)

quality.to_csv(
    OUT / "assembly_quality.csv", index=False
)

pd.DataFrame(failures).to_csv(
    OUT / "delineation_failures.csv", index=False
)

(OUT / "record_74_diagnostics.json").write_text(
    json.dumps(diagnostics, indent=2)
)

# Verify reproduction of E2-C before interpreting new results.
match_key = KEY + ["wave", "landmark"]

check = obs.merge(
    archived,
    on=match_key,
    suffixes=("", "_archived"),
    validate="one_to_one"
)

require(
    len(check) == len(archived) == len(obs),
    "E2-C landmark alignment mismatch"
)

for current, previous in (
    ("measured_ms", "measured_ms_archived"),
    ("hann_ms", "reconstructed_ms"),
    ("reference_ms", "reference_ms_archived")
):
    np.testing.assert_allclose(
        check[current],
        check[previous],
        atol=1e-6,
        rtol=0,
        equal_nan=True
    )

require(
    np.array_equal(
        check.covered_100,
        check.fully_covered
    ),
    "E2-C coverage reproduction mismatch"
)

print("\nPASS | Original E2-C reproduction")

# Build interval observations.
interval_rows = []

for keys, group in obs.groupby(KEY):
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

        for field in (
            "reference_ms",
            "measured_ms",
            "hann_ms",
            "nearest_ms"
        ):
            value = getattr(a, field) - getattr(b, field)

            if field != "reference_ms" and value <= 0:
                value = np.nan

            item[field] = value

        for margin in MARGINS:
            field = f"covered_{margin}"

            item[field] = bool(
                getattr(a, field) and getattr(b, field)
            )

        interval_rows.append(item)

intervals = pd.DataFrame(interval_rows)

intervals.to_csv(
    OUT / "interval_observations.csv", index=False
)

landmarks = obs.copy()

landmarks["endpoint"] = (
    landmarks.wave + "_" + landmarks.landmark
)

combined = pd.concat(
    [landmarks, intervals],
    ignore_index=True
)

held = combined.loc[
    combined.record.isin(evaluation)
].copy()

def paired_stats(frame, first, second):
    paired = frame.dropna(
        subset=[first, second, "reference_ms"]
    )

    if paired.empty:
        return {
            "paired": 0,
            "subjects": 0
        }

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

    # Centered bootstrap test of the zero-effect null.
    centered = draws - effects.mean()

    p = (
        1 + np.sum(
            np.abs(centered) >= abs(effects.mean())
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

def holm(values):
    p = np.asarray(values, dtype=float)
    result = np.full(len(p), np.nan)

    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]

    if len(order):
        adjusted = np.maximum.accumulate(
            p[order] * np.arange(len(order), 0, -1)
        )

        result[order] = np.minimum(adjusted, 1)

    return result

results = []

comparisons = (
    ("measured_ms", "hann_ms", "measured_vs_hann"),
    ("measured_ms", "nearest_ms", "measured_vs_nearest"),
    ("hann_ms", "nearest_ms", "hann_vs_nearest")
)

for margin in MARGINS:
    for lead in ("ALL", *old.LEADS):
        subset = (
            held if lead == "ALL"
            else held.loc[held.lead.eq(lead)]
        )

        for endpoint, group in subset.groupby("endpoint"):
            eligible = group.loc[
                group[f"covered_{margin}"]
            ]

            for first, second, comparison in comparisons:
                item = {
                    "margin_ms": margin,
                    "lead": lead,
                    "endpoint": endpoint,
                    "comparison": comparison,
                    "reference_count": len(group),
                    "eligible": len(eligible),
                    "eligible_pct": (
                        100 * len(eligible) / len(group)
                    ),
                    "first_detection_pct": (
                        100 * eligible[first].notna().mean()
                    ),
                    "second_detection_pct": (
                        100 * eligible[second].notna().mean()
                    )
                }

                item.update(
                    paired_stats(eligible, first, second)
                )

                results.append(item)

stats = pd.DataFrame(results)

stats["p_holm_family"] = (
    stats.groupby(
        ["margin_ms", "lead", "comparison"]
    )["p_bootstrap"].transform(holm)
)

primary_mask = (
    stats.margin_ms.eq(100)
    & stats.lead.eq("ALL")
)

stats["p_holm_primary"] = np.nan

stats.loc[
    primary_mask, "p_holm_primary"
] = holm(
    stats.loc[primary_mask, "p_bootstrap"]
)

stats.to_csv(
    OUT / "delineation_statistics.csv", index=False
)

# Subject-balanced derivative summaries.
deriv_held = deriv.loc[
    deriv.record.isin(evaluation)
]

metrics = [
    "normalized_rmse",
    "energy_ratio",
    "correlation"
]

subject_derivatives = (
    deriv_held.groupby(
        ["record", "wave", "order"]
    )[metrics].median().reset_index()
)

derivative_summary = (
    subject_derivatives.groupby(
        ["wave", "order"]
    )[metrics].median().reset_index()
)

derivative_summary.to_csv(
    OUT / "derivative_summary.csv", index=False
)

lead_derivatives = (
    deriv_held.groupby(
        ["record", "lead", "wave", "order"]
    )[metrics].median().reset_index()
    .groupby(["lead", "wave", "order"])[metrics]
    .median().reset_index()
)

lead_derivatives.to_csv(
    OUT / "derivative_by_lead.csv", index=False
)

print("\n=== E2-C2: ASSEMBLY DIFFERENCE ===")

print(
    quality.groupby("lead")[
        ["coverage_pct", "overlap_pct",
         "assembly_difference_uV"]
    ].median().round(4).to_string()
)

display = [
    "endpoint", "comparison", "paired",
    "first_median", "second_median",
    "subject_mean_penalty", "ci_low",
    "ci_high", "p_holm_primary"
]

print("\n=== PRIMARY ASSEMBLY COMPARISON ===")

print(
    stats.loc[
        primary_mask, display
    ].round(4).to_string(index=False)
)

print("\n=== COVERAGE MARGIN SENSITIVITY ===")

focus = [
    "P_onset", "PR", "QRS_onset",
    "QRS_duration", "QT", "T_duration"
]

sensitivity = stats.loc[
    stats.lead.eq("ALL")
    & stats.comparison.eq("measured_vs_hann")
    & stats.endpoint.isin(focus)
]

print(
    sensitivity[[
        "endpoint", "margin_ms",
        "eligible_pct", "paired",
        "subject_mean_penalty", "ci_low", "ci_high"
    ]].round(3).to_string(index=False)
)

print("\n=== E2-C3: DERIVATIVE PRESERVATION ===")
print("Order 0 = amplitude")
print("Order 1 = slope")
print("Order 2 = curvature")
print("Ideal energy ratio and correlation = 1")
print("Ideal normalized RMSE = 0")

print(
    derivative_summary.round(4).to_string(index=False)
)

print("\n=== E2-C4: MULTIPLICITY-ADJUSTED RESULTS ===")

significant = stats.loc[
    primary_mask & stats.p_holm_primary.lt(0.05)
]

print(
    significant[[
        "endpoint", "comparison",
        "subject_mean_penalty", "p_holm_primary"
    ]].round(4).to_string(index=False)
)

print("\n=== E2-C5: RECORD 74 ===")

if diagnostics:
    first = diagnostics[0]

    print("Peak count:", first["peak_count"])
    print("Peaks:", first["peaks"])
    print("RR intervals (ms):", first["rr_ms"])
    print("Finite signal:", first["signal_finite"])
    print(first["traceback"])
else:
    print("No record 74 failures reproduced.")

print("\nTotal delineation failures:", len(failures))

(OUT / "DONE.txt").write_text(
    "E2-C follow-up completed\n"
)

print(f"\nDONE | {OUT}")
