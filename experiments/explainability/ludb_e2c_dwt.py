"""Evaluate discrete wavelet transform analysis on LUDB."""

from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import neurokit2 as nk

from experiments.explainability import ludb_physiology as old

RUN = Path(
    'results/physiological_validation'
)
E2A = Path("results/ludb_e2a_quantiles_v1")
OUT = Path("results/ludb_e2c_dwt_v1")

SEED = 42
N_BOOT = 10000
FS = old.FS
COLUMNS = [f"p{i}" for i in range(31)]
KEY = ["record", "lead", "beat"]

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

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

require(not OUT.exists(), f"Output exists: {OUT}")
require((E2A / "DONE.txt").exists(), "E2-A incomplete")

reference = pd.read_csv(
    RUN / "landmark_observations.csv"
)

archived_intervals = pd.read_csv(
    RUN / "interval_observations.csv"
)

archived_fits = pd.read_csv(
    RUN / "fit_results.csv"
).drop_duplicates(KEY)

split = pd.read_csv(E2A / "split.csv")

evaluation = set(
    split.loc[split.split.eq("evaluation"), "record"]
)

development = set(
    split.loc[split.split.eq("development"), "record"]
)

require(len(evaluation) == 80, "Evaluation split mismatch")
require(len(development) == 120, "Development split mismatch")
require(not evaluation & development, "Split leakage")

paths = sorted(
    old.locate_records(),
    key=lambda p: int(p.stem)
)

require(len(paths) == 200, "Incomplete LUDB cohort")

OUT.mkdir(parents=True, exist_ok=False)

print("=== E2-C CONFIGURATION ===")
print("NeuroKit2:", nk.__version__)
print("Records:", len(paths))
print("Primary evaluation subjects:", len(evaluation))
print("Sampling rate:", FS)

config = {
    "neurokit_version": nk.__version__,
    "method": "dwt",
    "sampling_rate": FS,
    "seed": SEED,
    "bootstrap_draws": N_BOOT,
    "reconstruction": "weighted_overlap_add",
    "uncovered_samples": "measured_fallback",
    "primary_cohort": "E2A_evaluation",
    "rpeaks": "shared_original_anchors",
    "coverage_margin_ms": 100,
    "confidence_intervals": "pointwise"
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2)
)

# Positive taper reduces discontinuities between overlapping fits.
length = old.PRE + old.POST
weights = np.hanning(length + 2)[1:-1]

require(len(weights) == length, "Taper length mismatch")
require(np.all(weights > 0), "Invalid taper")

observations = []
quality = []
failures = []
max_rmse_discrepancy = 0.0

def delineate(signal, peaks):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        _, waves = nk.ecg_delineate(
            signal,
            rpeaks=peaks,
            sampling_rate=FS,
            method="dwt",
            show=False
        )

    result = {}

    for key in set(LANDMARKS.values()):
        require(key in waves, f"Missing DWT landmark: {key}")

        values = np.asarray(waves[key], dtype=float)

        require(
            len(values) == len(peaks),
            f"DWT alignment mismatch: {key}"
        )

        result[key] = values

    return result

def sample_to_ms(value, n):
    if not np.isfinite(value):
        return np.nan

    if value < 0 or value >= n:
        return np.nan

    return float(value * 1000 / FS)

for count, path in enumerate(paths, start=1):
    record = int(path.stem)

    signal = old.load_signal(path)
    peaks, detection_lead = old.detect_beats(signal)

    params = pd.read_csv(
        RUN / "parameters" / f"{record}.csv"
    )

    require(
        not params.duplicated(KEY).any(),
        f"Duplicate fits: {record}"
    )

    record_fits = archived_fits.loc[
        archived_fits.record.eq(record)
    ]

    record_reference = reference.loc[
        reference.record.eq(record)
    ]

    for j, lead in enumerate(old.LEADS):
        measured = signal[:, j].copy()
        n = len(measured)

        numerator = np.zeros(n)
        denominator = np.zeros(n)
        overlap = np.zeros(n, dtype=int)

        lead_params = params.loc[
            params.lead.eq(lead)
        ]

        for row in lead_params.itertuples(index=False):
            beat = int(row.beat)
            anchor = int(round(row.anchor_ms * FS / 1000))

            require(
                0 <= beat < len(peaks),
                f"Invalid beat index: {record}/{lead}/{beat}"
            )

            require(
                anchor == peaks[beat],
                f"Anchor mismatch: {record}/{lead}/{beat}"
            )

            start = anchor - old.PRE
            stop = anchor + old.POST

            require(
                start >= 0 and stop <= n,
                f"Invalid fit window: {record}/{lead}/{beat}"
            )

            p = np.array([
                getattr(row, c) for c in COLUMNS
            ])

            decoded = np.asarray(
                old.model.model_10cdf(old.T, p),
                dtype=float
            )

            require(
                decoded.shape == (length,),
                "Reconstruction shape mismatch"
            )

            require(
                np.isfinite(decoded).all(),
                "Nonfinite reconstruction"
            )

            rmse = 1000 * np.sqrt(np.mean(
                (measured[start:stop] - decoded) ** 2
            ))

            archived = record_fits.loc[
                record_fits.lead.eq(lead)
                & record_fits.beat.eq(beat),
                "rmse_uV"
            ]

            require(
                len(archived) == 1,
                "Archived fit lookup failed"
            )

            discrepancy = abs(
                rmse - float(archived.iloc[0])
            )

            max_rmse_discrepancy = max(
                max_rmse_discrepancy,
                discrepancy
            )

            require(
                discrepancy <= 1e-5,
                f"Archived RMSE mismatch: {record}/{lead}/{beat}"
            )

            numerator[start:stop] += weights * decoded
            denominator[start:stop] += weights
            overlap[start:stop] += 1

        covered = denominator > 0

        reconstructed = measured.copy()

        reconstructed[covered] = (
            numerator[covered] / denominator[covered]
        )

        covered_rmse = (
            1000 * np.sqrt(np.mean(
                (measured[covered]
                 - reconstructed[covered]) ** 2
            ))
            if covered.any() else np.nan
        )

        quality.append({
            "record": record,
            "lead": lead,
            "samples": n,
            "covered_samples": int(covered.sum()),
            "coverage_pct": 100 * covered.mean(),
            "overlap_pct": 100 * (overlap > 1).mean(),
            "covered_rmse_uV": covered_rmse
        })

        outputs = {}

        for condition, waveform in (
            ("measured", measured),
            ("reconstructed", reconstructed)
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

        lead_reference = record_reference.loc[
            record_reference.lead.eq(lead)
        ]

        for (beat, wave), group in lead_reference.groupby(
            ["beat", "wave"]
        ):
            beat = int(beat)

            # Require reconstructed coverage around the reference wave.
            margin = int(round(0.1 * FS))

            start = int(np.floor(
                group.reference_ms.min() * FS / 1000
            )) - margin

            stop = int(np.ceil(
                group.reference_ms.max() * FS / 1000
            )) + margin + 1

            fully_covered = bool(
                start >= 0
                and stop <= n
                and covered[start:stop].all()
            )

            for row in group.itertuples(index=False):
                landmark = (wave, row.landmark)

                if landmark not in LANDMARKS:
                    continue

                dwt_key = LANDMARKS[landmark]

                estimates = {}

                for condition in ("measured", "reconstructed"):
                    result = outputs[condition]

                    estimates[condition] = (
                        sample_to_ms(
                            result[dwt_key][beat], n
                        )
                        if result is not None
                        else np.nan
                    )

                observations.append({
                    "record": record,
                    "lead": lead,
                    "beat": beat,
                    "wave": wave,
                    "landmark": row.landmark,
                    "reference_ms": row.reference_ms,
                    "component_ms": row.estimated_ms,
                    "measured_ms": estimates["measured"],
                    "reconstructed_ms": estimates["reconstructed"],
                    "fully_covered": fully_covered,
                    "split": (
                        "evaluation"
                        if record in evaluation
                        else "development"
                    )
                })

    if count % 10 == 0 or count == len(paths):
        print(
            f"Processed {count}/{len(paths)} | "
            f"DWT failures={len(failures)}"
        )

print("\nPASS | Archived reconstruction verification")
print("Maximum RMSE discrepancy (uV):", max_rmse_discrepancy)

obs = pd.DataFrame(observations)
quality = pd.DataFrame(quality)

require(
    not obs.duplicated(
        KEY + ["wave", "landmark"]
    ).any(),
    "Duplicate landmark observations"
)

obs.to_csv(
    OUT / "landmark_observations.csv", index=False
)

quality.to_csv(
    OUT / "reconstruction_quality.csv", index=False
)

pd.DataFrame(
    failures,
    columns=["record", "lead", "condition", "error"]
).to_csv(
    OUT / "delineation_failures.csv", index=False
)

# Construct intervals from identical DWT landmark definitions.
interval_rows = []

definitions = {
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

for keys, group in obs.groupby(KEY):
    lookup = {
        (r.wave, r.landmark): r
        for r in group.itertuples(index=False)
    }

    for name, (end, start) in definitions.items():
        if end not in lookup or start not in lookup:
            continue

        a, b = lookup[end], lookup[start]

        item = dict(zip(KEY, keys))
        item["interval"] = name
        item["split"] = a.split

        item["fully_covered"] = bool(
            a.fully_covered and b.fully_covered
        )

        for field in (
            "reference_ms",
            "component_ms",
            "measured_ms",
            "reconstructed_ms"
        ):
            value = getattr(a, field) - getattr(b, field)

            if field != "reference_ms" and value <= 0:
                value = np.nan

            item[field] = value

        interval_rows.append(item)

intervals = pd.DataFrame(interval_rows)

check = intervals.merge(
    archived_intervals,
    on=KEY + ["interval"],
    suffixes=("", "_archived"),
    validate="one_to_one"
)

require(
    len(check) == len(archived_intervals),
    "Archived interval alignment mismatch"
)

np.testing.assert_allclose(
    check.reference_ms,
    check.reference_ms_archived,
    atol=1e-6,
    rtol=0
)

print("PASS | Archived interval reference reproduction")

intervals.to_csv(
    OUT / "interval_observations.csv", index=False
)

# Paired subject bootstrap: positive penalty means reconstruction is worse.
def summarize(frame, endpoint, cohort):
    eligible = frame.loc[
        frame.fully_covered
    ].copy()

    paired = eligible.dropna(
        subset=["measured_ms", "reconstructed_ms"]
    ).copy()

    result = {
        "cohort": cohort,
        "endpoint": endpoint,
        "reference_count": len(frame),
        "eligible": len(eligible),
        "paired": len(paired),
        "eligible_pct": (
            100 * len(eligible) / len(frame)
            if len(frame) else np.nan
        ),
        "measured_detection_pct": (
            100 * eligible.measured_ms.notna().mean()
        ),
        "reconstructed_detection_pct": (
            100 * eligible.reconstructed_ms.notna().mean()
        )
    }

    if paired.empty:
        return result

    e0 = paired.measured_ms - paired.reference_ms
    e1 = paired.reconstructed_ms - paired.reference_ms
    ec = paired.component_ms - paired.reference_ms

    penalty = (
        e1.abs() - e0.abs()
    ).groupby(paired.record).mean().to_numpy()

    rng = np.random.default_rng(SEED)

    draws = penalty[
        rng.integers(
            0, len(penalty),
            size=(N_BOOT, len(penalty))
        )
    ].mean(axis=1)

    lo, hi = np.quantile(draws, [0.025, 0.975])

    result.update({
        "subjects": len(penalty),
        "measured_median": e0.abs().median(),
        "reconstructed_median": e1.abs().median(),
        "component_median": ec.abs().median(),
        "measured_mae": e0.abs().mean(),
        "reconstructed_mae": e1.abs().mean(),
        "measured_bias": e0.mean(),
        "reconstructed_bias": e1.mean(),
        "subject_mean_penalty": penalty.mean(),
        "ci_low": lo,
        "ci_high": hi
    })

    return result

results = []

for cohort in ("evaluation", "all"):
    landmarks = (
        obs.loc[obs.split.eq("evaluation")]
        if cohort == "evaluation"
        else obs
    )

    durations = (
        intervals.loc[intervals.split.eq("evaluation")]
        if cohort == "evaluation"
        else intervals
    )

    for (wave, landmark), group in landmarks.groupby(
        ["wave", "landmark"]
    ):
        results.append(summarize(
            group,
            f"{wave}_{landmark}",
            cohort
        ))

    for name, group in durations.groupby("interval"):
        results.append(summarize(
            group, name, cohort
        ))

summary = pd.DataFrame(results)

summary.to_csv(
    OUT / "evaluation_summary.csv", index=False
)

print("\n=== CONTINUOUS RECONSTRUCTION QUALITY ===")
print(
    quality.groupby("lead")[
        ["coverage_pct", "overlap_pct", "covered_rmse_uV"]
    ].median().round(3).to_string()
)

print("\n=== PRIMARY EVALUATION: 80 SUBJECTS ===")

primary = summary.loc[
    summary.cohort.eq("evaluation")
]

display_columns = [
    "endpoint",
    "eligible",
    "paired",
    "eligible_pct",
    "measured_detection_pct",
    "reconstructed_detection_pct",
    "measured_median",
    "reconstructed_median",
    "component_median",
    "subject_mean_penalty",
    "ci_low",
    "ci_high"
]

print(
    primary[display_columns]
    .round(3).to_string(index=False)
)

print("\n=== DELINEATION FAILURES ===")
print("Total:", len(failures))

if failures:
    print(pd.DataFrame(failures).head(10).to_string(index=False))

print("\nPositive penalty indicates worse reconstructed DWT accuracy.")
print("Confidence intervals are pointwise and unadjusted.")
print("Primary analysis is conditional on covered, previously matched waves.")
print("Shared QRS anchors are supplied to both delineators.")

(OUT / "DONE.txt").write_text("E2-C completed\n")

print(f"\nDONE | {OUT}")
