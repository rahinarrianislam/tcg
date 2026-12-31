"""Matched analytical component-timing Transformer experiment."""

import json
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr, expit
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.unified_transformer import rhythm_summary_inference as s
from experiments.unified_transformer import rhythm_sequence_transformer as r
from experiments.unified_transformer import beat_variability_inference as c
from experiments.unified_transformer import cross_lead_geometry as g
from experiments.unified_transformer.archived_studies.v1.atrial_morphology import (
    u12a as atr,
)


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/conduction_timing/v1"

CODES = ("1AVB", "ABQRS", "IRBBB", "IVCD")

SEEDS = g.SEEDS
ARMS = g.ARMS

FEATURES = (
    "P_q05_ms",
    "P_q50_ms",
    "P_q95_ms",
    "P_width90_ms",
    "P_centroid_ms",
    "P_spread_ms",
    "QRS_q05_ms",
    "QRS_q50_ms",
    "QRS_q95_ms",
    "QRS_width90_ms",
    "QRS_centroid_ms",
    "QRS_spread_ms",
    "atrial_ventricular_q05_delay_ms",
    "atrial_ventricular_centroid_delay_ms",
    "P_temporal_asymmetry_ms",
    "QRS_temporal_asymmetry_ms",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def variation(wave, grid):
    """Temporal distribution of absolute fitted-waveform variation."""

    wave = np.asarray(wave, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)

    require(wave.shape[-1] == len(grid), "Grid mismatch")
    require(np.all(np.diff(grid) > 0), "Invalid temporal grid")

    mass = np.abs(np.diff(wave, axis=-1))

    cumulative = np.cumsum(mass, axis=-1)
    total = cumulative[..., -1]

    safe = np.maximum(total, 1e-12)

    mid = (grid[:-1] + grid[1:]) / 2

    centroid = np.sum(
        mass * mid, axis=-1
    ) / safe

    spread = np.sqrt(
        np.sum(
            mass * (mid - centroid[..., None]) ** 2,
            axis=-1,
        ) / safe
    )

    quantiles = []

    for probability in (0.05, 0.50, 0.95):
        desired = probability * total

        i = np.argmax(
            cumulative >= desired[..., None],
            axis=-1,
        )

        left = np.take_along_axis(
            cumulative,
            np.maximum(i - 1, 0)[..., None],
            axis=-1,
        )[..., 0]

        left = np.where(i > 0, left, 0)

        interval_mass = np.take_along_axis(
            mass, i[..., None], axis=-1
        )[..., 0]

        fraction = np.clip(
            (desired - left) / np.maximum(interval_mass, 1e-12),
            0, 1,
        )

        quantiles.append(
            grid[i] + fraction * (grid[i+1] - grid[i])
        )

    q05, q50, q95 = quantiles

    edge = (
        mass[..., :2].sum(axis=-1)
        + mass[..., -2:].sum(axis=-1)
    ) / safe

    # These are numerical observability conditions,
    # not clinical diagnostic thresholds.
    observed = (total >= 0.01) & (edge < 0.05)

    result = np.stack([
        q05,
        q50,
        q95,
        q95 - q05,
        centroid,
        spread,
    ], axis=-1)

    return np.where(
        observed[..., None], result, np.nan
    )


def isolated_waveform(block, grid, start, stop):
    """Decode isolated fitted components using the original decoder."""

    x = np.asarray(block, dtype=np.float64).copy()

    require(
        x.shape[-2:] == (10, 3),
        "Invalid component dimensions",
    )

    x[..., :start, 0] = 0
    x[..., stop:, 0] = 0

    _, waveform = atr.decode(x, grid)

    require(
        np.isfinite(waveform).all(),
        "Nonfinite isolated waveform",
    )

    return waveform



def verify_decoder(record, grid):
    block = record[1].transpose(3, 0, 1, 2)

    x = block[:2, :2]

    _, full = atr.decode(x, grid)

    p = isolated_waveform(x, grid, 0, 2)
    qrs = isolated_waveform(x, grid, 2, 8)
    t = isolated_waveform(x, grid, 8, 10)

    # Temporal variation is invariant to constant baseline offsets.
    actual = np.diff(p + qrs + t, axis=-1)
    expected = np.diff(full, axis=-1)

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-8,
        rtol=1e-7,
    )

    zero = x.copy()
    zero[..., 0] = 0

    _, empty = atr.decode(zero, grid)

    np.testing.assert_allclose(
        np.diff(empty, axis=-1),
        0,
        atol=1e-12,
        rtol=0,
    )

    print(
        "Maximum derivative decomposition error:",
        float(np.max(np.abs(actual - expected))),
    )

    print("PASS | Original decoder component isolation")
    print("PASS | P + QRS + T derivative additivity")
    print("PASS | Zero-component control")



def measure(record, grid):
    block = record[1].transpose(3, 0, 1, 2)

    require(
        block.shape[1:] == (12, 10, 3),
        "Fitted tensor layout",
    )

    p = isolated_waveform(block, grid, 0, 2)
    qrs = isolated_waveform(block, grid, 2, 8)

    p_time = variation(p, grid)
    q_time = variation(qrs, grid)

    beat = np.concatenate([
        p_time,
        q_time,

        (q_time[..., 0] - p_time[..., 0])[..., None],
        (q_time[..., 4] - p_time[..., 4])[..., None],

        (
            p_time[..., 2]
            - 2 * p_time[..., 1]
            + p_time[..., 0]
        )[..., None],

        (
            q_time[..., 2]
            - 2 * q_time[..., 1]
            + q_time[..., 0]
        )[..., None],

    ], axis=-1)

    require(
        beat.shape[1:] == (12, len(FEATURES)),
        "Temporal feature dimensions",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        lower, median, upper = np.nanquantile(
            beat, [0.25, 0.50, 0.75], axis=0
        )

    coverage = np.isfinite(beat).mean(axis=0)

    return np.concatenate([
        median,
        upper - lower,
        coverage,
    ], axis=-1)



def preflight():
    grid = np.linspace(-100, 100, 401)

    wave = ndtr(grid / 10)

    result = variation(wave, grid)

    np.testing.assert_allclose(
        result[[0, 2]],
        [-16.448536, 16.448536],
        atol=0.03,
        rtol=0,
    )

    np.testing.assert_allclose(
        result[4], 0, atol=1e-8
    )

    np.testing.assert_allclose(
        variation(-wave, grid),
        result,
        atol=1e-10,
        rtol=0,
    )

    shifted = variation(wave, grid + 17)

    np.testing.assert_allclose(
        shifted[[3, 5]],
        result[[3, 5]],
        atol=1e-10,
        rtol=0,
    )

    np.testing.assert_allclose(
        shifted[:3] - result[:3],
        17,
        atol=1e-10,
        rtol=0,
    )

    require(
        np.isnan(variation(np.zeros_like(grid), grid)).all(),
        "Missing-component control",
    )

    print("PASS | Analytical Gaussian quantile identity")
    print("PASS | Polarity invariance")
    print("PASS | Temporal translation controls")
    print("PASS | Missing-component masking")


def normalize(raw, train):
    """Fit measurement normalization strictly on training ECGs."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        lower, center, upper = np.nanquantile(
            raw[train, :, :32],
            [0.25, 0.50, 0.75],
            axis=0,
        )

    scale = upper - lower

    center = np.where(
        np.isfinite(center), center, 0
    )

    scale = np.where(
        np.isfinite(scale) & (scale > 1e-6),
        scale,
        1,
    )

    result = raw.copy()

    result[..., :32] = np.clip(
        (raw[..., :32] - center) / scale,
        -10, 10,
    )

    result = np.where(
        np.isfinite(result), result, 0
    ).astype(np.float32)

    return result, center, scale


def donors(indices, patient, seed):
    """Construct a patient-disjoint bijection within one split."""

    indices = np.asarray(indices, dtype=int)

    unique, inverse, counts = np.unique(
        patient[indices],
        return_inverse=True,
        return_counts=True,
    )

    rng = np.random.default_rng(seed)

    ranks = rng.permutation(len(unique))

    order = indices[
        np.argsort(ranks[inverse], kind="stable")
    ]

    shift = int(counts.max())

    require(
        2 * shift <= len(order),
        "No valid patient-disjoint rotation",
    )

    donor = np.roll(order, -shift)

    require(
        np.all(patient[order] != patient[donor]),
        "Patient overlap in permutation",
    )

    np.testing.assert_array_equal(
        np.sort(order),
        np.sort(donor),
    )

    return order, donor


def main():
    torch.set_num_threads(2)

    print("=== U22-B | ANALYTICAL CONDUCTION TIMING ===")

    preflight()

    require(not OUT.exists(), f"Output exists: {OUT}")

    components = [str(x).upper() for x in atr.COMP]

    require(
        [x[0] for x in components]
        == ["P", "P", "Q", "Q", "R", "R", "S", "S", "T", "T"],
        f"Unexpected component order: {components}",
    )

    grid = np.asarray(atr.T, dtype=np.float64)

    require(
        grid.ndim == 1
        and np.all(np.diff(grid) > 0)
        and grid[0] < -100
        and grid[-1] > 100,
        "Unexpected decoder time grid",
    )

    print("Components:", components)
    print("Parameter fields:", atr.FIELDS)
    print("Decoder grid:", grid[0], grid[-1], len(grid))

    paths = [
        s.verify_file(s.OUT, "predictions.npz"),
        s.verify_file(c.OUT, "physiological_model.pt"),
        s.verify_file(c.OUT, "variability_heads.pt"),
        Path(c.QRS),
    ]

    hashes = {
        str(path): s.digest(path)
        for path in paths
    }

    old = s.read(paths[0])

    (
        frame, ids, patient, fold, train, eligible_dev, dev,
        eligible, native_codes, _, target,
        sequence, neutral, context, valid,
        q, order, normalization,
    ) = r.prepare({})

    train = np.asarray(train, dtype=int)
    eligible_dev = np.asarray(eligible_dev, dtype=int)
    dev = np.asarray(dev, dtype=int)

    require(
        np.isin(fold, np.arange(1, 9)).all(),
        "Unexpected fold",
    )

    require(
        not set(patient[train]) & set(patient[dev]),
        "Patient overlap",
    )

    np.testing.assert_array_equal(
        ids[dev], old["ecg_id"]
    )

    np.testing.assert_array_equal(
        patient[dev], old["patient_id"]
    )

    np.testing.assert_array_equal(
        target[dev], old["target"][:, :71]
    )

    np.testing.assert_array_equal(
        eligible[dev], old["eligible"]
    )

    code_list = list(native_codes.astype(str))
    cols = np.array([code_list.index(k) for k in CODES])

    y = target[:, cols]

    n = len(ids)

    summary = np.zeros(
        (n, 12, 59), dtype=np.float32
    )

    summary[..., :11] = context[:, :132].reshape(
        n, 12, 11
    )

    del sequence, neutral, context, valid

    raw = np.full((n, 12, 48), np.nan, dtype=np.float64)

    base = np.full(
        (len(SEEDS), n, len(CODES)),
        np.nan,
        dtype=np.float64,
    )

    cohort = np.concatenate([train, eligible_dev])

    prior = c.IntegratedTransformer(c.OUT)

    print("\n=== COMPONENT TIMING AND LOGIT REPLAY ===")

    for start in range(0, len(cohort), 24):
        selected = cohort[start:start+24]

        records = []

        for i in selected:
            row = frame.iloc[i]
            path = Path(row.archive)

            require(
                s.digest(path) == row.sha256,
                f"Tensor integrity failure: {path}",
            )

            j = int(order[i])

            peaks = q["qrs_samples"][
                q["offsets"][j]:q["offsets"][j+1]
            ]

            record = c.read_record(
                path, int(ids[i]), peaks
            )

            if start == 0 and len(records) == 0:
                verify_decoder(record, grid)

            raw[i] = measure(record, grid)

            records.append(record)

        with torch.inference_mode():
            output = prior.base(records)

        logits = (
            output["native_logits"].astype(np.float64)
            + output["corrections"].astype(np.float64)
        )

        base[:, selected] = logits[:, :, cols]

        stop = min(start + 24, len(cohort))

        if stop % 1200 == 0 or stop == len(cohort):
            print(
                f"Measured and replayed {stop}/{len(cohort)}",
                flush=True,
            )

    del prior

    print("\n=== COMPONENT OBSERVABILITY ===")

    coverage = pd.DataFrame({
        "feature": FEATURES,
        "train_fraction": raw[train, :, 32:].mean(axis=(0, 1)),
        "development_fraction": raw[eligible_dev, :, 32:].mean(
            axis=(0, 1)
        ),
    })

    print(coverage.to_string(index=False))

    timing, center, scale = normalize(raw, train)

    print("PASS | Training-only temporal normalization")

    positions = np.searchsorted(dev, eligible_dev)

    np.testing.assert_array_equal(
        dev[positions], eligible_dev
    )

    np.testing.assert_allclose(
        expit(base[:, eligible_dev]),
        old["member_probabilities"][:, positions][:, :, cols],
        atol=3e-6,
        rtol=0,
    )

    print("PASS | Frozen U21 scores reproduced")

    real = summary.copy()
    real[..., 11:] = timing

    permuted = summary.copy()

    donor_ecg = np.full(n, -1, dtype=np.int64)

    for split, seed in ((train, 2211), (eligible_dev, 2212)):
        source, donor = donors(split, patient, seed)

        permuted[source, :, 11:] = timing[donor]
        donor_ecg[source] = ids[donor]

    print("PASS | Patient-disjoint timing permutation")

    inputs = {
        "summary": summary,
        "permuted": permuted,
        "real": real,
    }

    states = {}

    members = np.repeat(
        old["member_probabilities"][None],
        len(ARMS),
        axis=0,
    )

    probabilities = np.repeat(
        old["probabilities"][None],
        len(ARMS),
        axis=0,
    )

    print("\n=== MATCHED CONDUCTION HEADS ===")

    for si, seed in enumerate(SEEDS):
        states[seed] = {}

        for arm, name in enumerate(ARMS[1:], 1):
            print(f"\nSEED {seed} | {name}", flush=True)

            head = g.train_head(
                inputs[name],
                base[si],
                y,
                train,
                seed,
            )

            predicted = g.predict(
                head,
                inputs[name],
                base[si],
                eligible_dev,
            )

            members[arm, si][
                np.ix_(positions, cols)
            ] = predicted

            states[seed][name] = {
                key: value.detach().cpu()
                for key, value in head.state_dict().items()
            }

    for arm in range(1, len(ARMS)):
        probabilities[arm][np.ix_(positions, cols)] = (
            members[arm][:, positions][:, :, cols].mean(axis=0)
        )

    other = np.setdiff1d(np.arange(92), cols)

    for arm in range(len(ARMS)):
        np.testing.assert_array_equal(
            probabilities[arm][:, other],
            old["probabilities"][:, other],
        )

        np.testing.assert_array_equal(
            probabilities[arm][~old["eligible"]],
            old["probabilities"][~old["eligible"]],
        )

        s.hierarchy(
            probabilities[arm], old["codes"].tolist()
        )

        s.hierarchy(
            members[arm], old["codes"].tolist()
        )

    print("PASS | Other 88 native and expanded outputs unchanged")

    records = []

    for arm, name in enumerate(ARMS):
        for j, code in enumerate(CODES):
            yt = y[dev, j]
            scores = probabilities[arm, :, cols[j]]

            records.append({
                "arm": name,
                "statement": code,
                "positive": int(yt.sum()),
                "AUROC": roc_auc_score(yt, scores),
                "AP": average_precision_score(yt, scores),
            })

    results = pd.DataFrame(records)

    print("\n=== STATEMENT PERFORMANCE ===")
    print(results.to_string(index=False))

    print("\n=== MACRO CONDUCTION PERFORMANCE ===")
    print(
        results.groupby("arm")[["AUROC", "AP"]]
        .mean().to_string()
    )

    print("\n=== SIMULTANEOUS PATIENT STATISTICS ===")

    intervals, draws = g.statistics(
        y[dev],
        patient[dev],
        probabilities[:, :, cols],
    )

    criterion = intervals[
        intervals["contrast"].isin([
            "real-baseline",
            "real-summary",
            "real-permuted",
        ])
    ]

    require(len(criterion) == 3, "Missing integration contrasts")

    print("\n=== INTEGRATION CRITERION ===")

    if (criterion["lower"] > 0).all():
        print("PASS | Incremental analytical timing information")
        print("Proceed to U22 timing integration verification")
    else:
        print("INCONCLUSIVE | Preserve U21 integrated Transformer")

    for path, expected in hashes.items():
        require(s.digest(path) == expected, f"Input changed: {path}")

    OUT.mkdir(parents=True, exist_ok=False)

    torch.save({
        "format": "tcg-conduction-timing-v1",
        "codes": list(CODES),
        "features": list(FEATURES),
        "seeds": list(SEEDS),
        "states": states,
        "center": torch.from_numpy(center),
        "scale": torch.from_numpy(scale),
        "grid": torch.from_numpy(grid),
    }, OUT / "heads.pt")

    np.savez_compressed(
        OUT / "timing_features.npz",
        ecg_id=ids,
        patient_id=patient,
        fold=fold,
        eligible=eligible,
        features=np.array(FEATURES),
        physical=raw,
        donor_ecg=donor_ecg,
    )

    np.savez_compressed(
        OUT / "predictions.npz",
        ecg_id=old["ecg_id"],
        patient_id=old["patient_id"],
        codes=old["codes"],
        target=old["target"],
        eligible=old["eligible"],
        arms=np.array(ARMS),
        seeds=np.array(SEEDS),
        member_probabilities=members,
        probabilities=probabilities,
    )

    np.savez_compressed(
        OUT / "bootstrap.npz",
        draws=draws,
        contrasts=intervals["contrast"].to_numpy(dtype=str),
    )

    coverage.to_csv(OUT / "observability.csv", index=False)
    results.to_csv(OUT / "statement_metrics.csv", index=False)
    intervals.to_csv(OUT / "intervals.csv", index=False)

    manifest = {
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT, text=True,
        ).strip(),
        "source_sha256": s.digest(Path(__file__)),
        "architecture_sha256": s.digest(Path(g.__file__)),
        "inputs_sha256": hashes,
        "outputs_sha256": {
            file.name: s.digest(file)
            for file in OUT.iterdir()
        },
        "held_out_access": False,
    }

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print("PASS | Analytical component timing")
    print("PASS | Nine matched Transformer heads")
    print("PASS | Patient-clustered statistical evaluation")
    print("PASS | All 92 outputs retained")
    print("PASS | Original artifacts unchanged")
    print("PASS | No fold-9/10 evaluation")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
