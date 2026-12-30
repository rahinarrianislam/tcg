"""Test moment-preserving parameter compensation in fitted ECG tensors."""

from pathlib import Path
import fcntl
import hashlib
import os
import re
import time

import numpy as np
import pandas as pd
from scipy.special import ndtr


T = np.arange(-90, 198) * 1000 / 360

WAVES = "PQRST"

LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

SRC = Path("results/hyp_twelve_lead_v1/tensors")
ROOT = Path("results/g3_compensation_v1")

SEED = 42
DRAWS = 10000
BATCH = 50

BOUNDS = (
    (-240, -70, 3, 45, 3),
    (-60, -15, 2, 25, 3),
    (-10, 10, 2, 25, 10),
    (15, 80, 2, 30, 5),
    (110, 460, 5, 120, 6),
)

COLUMNS = (
    "total",
    "collision",
    "feasible",
    "active",
    "tested",
    "within_0_5",
    "within_2",
    "within_5",
    "control_within_2",
    "better",
    "within_2_peak_10",
    "balanced_within_2",
    "sum_error",
    "sum_control",
)


def test(x, j):
    # One row contains the original six optimizer parameters.
    p, n, m, l, s, t = x.T

    d = l - m
    a = d / 2

    k = (p + n) / 2
    c = (m + l) / 2
    v = (s * s + t * t) / 2

    # Exclude coincident midpoints from moment normalization.
    valid = np.abs(d) >= 1e-6

    u = (t * t - s * s) / (
        2 * np.where(valid, d, 1)
    )

    # Solve the monotone cubic preserving the third cumulant.
    w = u.copy()
    rhs = 2 * u**3 + d * d * u / 2

    # Use Newton updates to recover the transformed asymmetry
    for _ in range(12):
        residual = 2 * w**3 + a * a * w / 2 - rhs
        derivative = 6 * w * w + a * a / 2

        w -= residual / np.where(valid, derivative, 1)

    np.testing.assert_allclose(
        (2 * w**3 + a * a * w / 2)[valid],
        rhs[valid],
        rtol=1e-10,
        atol=1e-12,
    )

    # Avoid subtracting nearly identical asymmetry parameters.
    denominator = 4 * (w * w + w * u + u * u) + a * a

    shift = u * (d * d - a * a) / np.where(
        valid, denominator, 1
    )

    b = (
        v
        + (d * d - a * a) / 12
        + shift * (w + u)
    )

    # Recover the two component variances before converting to spreads
    positive_variance = b - a * w
    negative_variance = b + a * w

    # Scale common weight while preserving the weight mismatch.
    y = np.column_stack([
        p + k,
        n + k,
        c - shift - a / 2,
        c - shift + a / 2,
        np.sqrt(np.maximum(positive_variance, 0)),
        np.sqrt(np.maximum(negative_variance, 0)),
    ])

    np.testing.assert_allclose(
        y[:, 0] - y[:, 1],
        p - n,
        atol=1e-12,
    )

    # Matched control without moment-preserving spread correction.
    z = np.column_stack([
        p + k,
        n + k,
        c - a / 2,
        c + a / 2,
        s,
        t,
    ])

    low, high, lo, hi, cap = BOUNDS[j]
    floor = -6 if j == 4 else 0

    def inside(q):
        lower = [floor, floor, low, low, lo, lo]
        upper = [
            cap, cap, high, high, hi,
            150 if j == 4 else hi,
        ]

        return (
            (q >= lower) & (q <= upper)
        ).all(axis=1)

    if not inside(x).all():
        raise ValueError(
            f"Original {WAVES[j]} parameters outside bounds."
        )

    # Require positive variances and feasible parameters for both transformations
    ok = (
        valid
        & (positive_variance > 0)
        & (negative_variance > 0)
        & inside(y)
        & inside(z)
    )

    def decode(q):
        P, N, M, A, S, B = q.T[:, :, None]
        # Use the complementary Gaussian CDF for repolarization
        direction = -1 if j == 4 else 1

        return 1000 * (
            P * ndtr(direction * (T - M) / S)
            - N * ndtr(direction * (T - A) / B)
        )

    original = decode(x)

    # Exclude negligible components from the primary active-wave analysis.
    active = (
        (np.abs(k) >= 0.1)
        & (np.ptp(original, axis=1) >= 50)
    )

    delta = decode(y[ok]) - original[ok]

    def rms(r):
        return np.sqrt(np.mean(r * r, axis=1))

    err = np.full(len(x), np.nan)
    ctrl = err.copy()
    peak = err.copy()

    err[ok] = rms(delta)
    ctrl[ok] = rms(decode(z[ok]) - original[ok])
    peak[ok] = np.max(np.abs(delta), axis=1)

    return np.array([
        valid,
        ok,
        active,
        err,
        ctrl,
        peak,
        np.abs(k),
        np.abs(p - n),
    ])


def verify():
    # Validate against independently calculated R-wave examples.
    x = np.array([
        [2., 2., -4., 4., 8., 8.],
        [2., 2., 4., -4., 8., 8.],
        [2., 2., 0., 0., 8., 8.],
        [8., 8., -4., 4., 8., 8.],
    ])

    a = test(x, 2)

    np.testing.assert_array_equal(
        a[1], [1, 1, 0, 0]
    )

    np.testing.assert_allclose(
        a[3:6, 0],
        [0.0793575366, 2.76576074, 0.689531246],
        atol=1e-7,
    )

    np.testing.assert_allclose(
        a[3:6, 0],
        a[3:6, 1],
    )

    # Unequal-spread synthetic reference.
    asymmetric = test(
        np.array([[2., 2., -4., 4., 8.4, 7.6]]),
        2,
    )

    np.testing.assert_allclose(
        asymmetric[3, 0],
        0.11747086,
        atol=1e-7,
    )

    print("PASS | Synthetic waveform reference")
    print("PASS | Reversed midpoint ordering")
    print("PASS | Coincident midpoint exclusion")
    print("PASS | Parameter bounds")
    print("PASS | Unequal spread compensation")
    print("PASS | Weight-difference penalty preservation")


def analyze(path, eid):
    with np.load(path, allow_pickle=False) as f:
        assert int(f["ecg_id"].item()) == eid
        assert int(f["sampling_hz"].item()) == 360

        observed = tuple(
            str(x).upper() for x in f["leads"]
        )

        assert observed == tuple(
            x.upper() for x in LEADS
        )

        x = f["tensor"].astype(np.float64)

        assert x.shape == (
            12, 10, 3, len(f["qrs_samples"])
        )

        assert np.isfinite(x).all()
        assert f["converged"].all()

        if "fields" in f:
            assert tuple(f["fields"]) == (
                "weight_mV",
                "midpoint_ms",
                "spread_ms",
            )

        if "components" in f:
            assert tuple(f["components"]) == (
                "P+", "P-", "Q+", "Q-", "R+",
                "R-", "S+", "S-", "T+", "T-",
            )

    rows = []

    for j in range(5):
        # Convert tensor ordering into paired CDF optimizer ordering.
        q = (
            x[:, 2*j:2*j+2]
            .transpose(0, 3, 2, 1)
            .reshape(-1, 6)
        )

        a = test(q, j).reshape(8, 12, -1)

        valid, ok, active = a[:3].astype(bool)
        e, h, peak, k, gap = a[3:]

        use = ok & active

        # Retain all attempted transformations in the denominator.
        counts = np.stack([
            np.ones_like(e),
            ~valid,
            ok,
            active,
            use,
            use & (e <= 0.5),
            use & (e <= 2),
            use & (e <= 5),
            use & (h <= 2),
            use & (e < h),
            use & (e <= 2) & (peak <= 10),
            use & (e <= 2) & (gap <= 1e-10),
            np.where(use, e, 0),
            np.where(use, h, 0),
        ], axis=-1).sum(axis=1)

        rows.append(counts)

    return np.array(rows)


def table(x, labels):
    df = pd.DataFrame(x, index=labels, columns=COLUMNS)

    for key, denominator in (
        ("feasible", "total"),
        ("active", "total"),
        ("tested", "active"),
        ("within_0_5", "tested"),
        ("within_2", "total"),
        ("within_2", "active"),
        ("within_2", "tested"),
        ("within_5", "tested"),
        ("control_within_2", "tested"),
        ("better", "tested"),
        ("within_2_peak_10", "tested"),
    ):
        df[f"{key}_pct_{denominator}"] = (
            100 * df[key]
            / df[denominator].replace(0, np.nan)
        )

    df["mean_error_uV"] = (
        df.sum_error / df.tested.replace(0, np.nan)
    )

    df["mean_control_uV"] = (
        df.sum_control / df.tested.replace(0, np.nan)
    )

    return df


def bootstrap(a, dev, out):
    # Resample complete patients with paired transformation outcomes.
    difference = (
        a[:, :, :, 6].sum(axis=2)
        - a[:, :, :, 8].sum(axis=2)
    )

    denominator = a[:, :, :, 4].sum(axis=2)

    patients = pd.DataFrame(
        np.c_[difference, denominator]
    ).groupby(dev.patient_id.to_numpy()).sum().to_numpy()

    if np.any(denominator.sum(axis=0) == 0):
        raise ValueError("No eligible transformations for a component.")

    rng = np.random.default_rng(SEED)
    draws = []

    print("\n=== PATIENT-CLUSTERED BOOTSTRAP ===")
    print("Patients:", len(patients))

    for i in range(DRAWS // 50):
        selected = rng.integers(
            len(patients),
            size=(50, len(patients)),
        )

        z = patients[selected].sum(axis=1)

        if np.any(z[:, 5:] == 0):
            raise ValueError("Empty bootstrap denominator.")

        draws.append(100 * z[:, :5] / z[:, 5:])

        if (i + 1) % 20 == 0:
            print(f"Bootstrap {(i+1)*50}/{DRAWS}")

    distribution = np.vstack(draws)

    # Bonferroni adjustment over five waveform components.
    ci = np.quantile(
        distribution,
        [0.005, 0.995],
        axis=0,
    )

    ordinary = np.quantile(
        distribution,
        [0.025, 0.975],
        axis=0,
    )

    report = pd.DataFrame({
        "gain_pp": (
            100 * difference.sum(axis=0)
            / denominator.sum(axis=0)
        ),
        "lower_95": ordinary[0],
        "upper_95": ordinary[1],
        "adjusted_lower": ci[0],
        "adjusted_upper": ci[1],
        "adjusted_improvement": ci[0] > 0,
        "adjusted_degradation": ci[1] < 0,
    }, index=list(WAVES))

    report.to_csv(out / "paired_bootstrap.csv")

    np.savez_compressed(
        out / "bootstrap_distributions.npz",
        gain_pp=distribution,
        components=np.asarray(list(WAVES)),
    )

    print("\n=== PAIRED COMPENSATION ADVANTAGE ===")
    print("Positive values favor moment compensation.")
    print("Units: percentage points at 2 uV tolerance")
    print(report.round(5).to_string())


def main():
    from experiments.commercial_benchmarks import train_multilabel_tcg as ml

    started = time.monotonic()

    print("=== G3: MOMENT-PRESERVING DEGENERACY ===")
    print("Common weight scaling: 2x")
    print("Sampling rate: 360 Hz")
    print("Samples per beat: 288")

    verify()

    cohort, folds = ml.load_cohort()
    folds = np.asarray(folds)

    dev = cohort.loc[
        np.isin(folds, range(1, 8))
    ].sort_values("ecg_id")

    assert len(dev) == 14953
    assert dev.ecg_id.is_unique

    assert not (
        set(dev.patient_id)
        & set(cohort.loc[folds > 7, "patient_id"])
    )

    print("\n=== COHORT VERIFICATION ===")
    print("Development ECGs:", len(dev))
    print("Development patients:", dev.patient_id.nunique())
    print("PASS | Patient separation")
    print("PASS | Folds 8, 9 and 10 excluded")

    files = {}

    for path in SRC.glob("*.npz"):
        match = re.search(r"(\d+)$", path.stem)

        if match:
            key = int(match[1])

            if key in files:
                raise ValueError(f"Duplicate tensor ID: {key}")

            files[key] = path

    ids = dev.ecg_id.to_numpy(dtype=int)
    missing = set(ids) - files.keys()

    if missing:
        raise ValueError(
            f"Missing {len(missing)} development archives."
        )

    # Isolate results by source, cohort and archive metadata.
    digest = hashlib.sha256(Path(__file__).read_bytes())

    digest.update(
        dev[["ecg_id", "patient_id"]]
        .to_csv(index=False)
        .encode()
    )

    for i in ids:
        stat = files[i].stat()

        digest.update(
            f"{i}:{stat.st_size}:{stat.st_mtime_ns}\n".encode()
        )

    from experiments.output_directory import output_directory
    out = output_directory('moment_degeneracy', digest.hexdigest()[:20])
    out.mkdir(parents=True, exist_ok=True)

    print("PASS | All development archives located")
    print("Output:", out)

    existing = len(list(out.glob("batch_[0-9][0-9][0-9][0-9][0-9].npz")))
    print("Existing checkpoint batches:", existing)

    if (out / "DONE.txt").is_file():
        print("Experiment already complete.")
        print("DONE |", out)
        return

    chunks = []
    processed = 0

    for offset in range(0, len(ids), BATCH):
        batch = ids[offset:offset+BATCH]
        path = out / f"batch_{offset:05}.npz"

        if not path.exists():
            data = np.stack([
                analyze(files[i], i) for i in batch
            ])

            temporary = path.with_suffix(".tmp.npz")

            np.savez_compressed(
                temporary,
                ids=batch,
                counts=data,
            )

            os.replace(temporary, path)
            processed += len(batch)

        with np.load(path, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["ids"], batch)

            data = f["counts"]

            assert data.shape == (
                len(batch), 5, 12, len(COLUMNS)
            )

            assert np.isfinite(data).all()
            assert (data >= 0).all()

            chunks.append(data)

        done = offset + len(batch)

        if done == 50 or done % 250 == 0 or done == len(ids):
            elapsed = time.monotonic() - started

            eta = (
                elapsed / processed * (len(ids) - done)
                if processed else float("nan")
            )

            print(
                f"SAVED {done}/{len(ids)} | "
                f"{100*done/len(ids):.2f}% | "
                f"{elapsed/60:.2f} min | "
                f"ETA {eta/60:.2f} min",
                flush=True,
            )

    a = np.concatenate(chunks)
    assert len(a) == len(ids)

    by_wave = table(a.sum(axis=(0, 2)), list(WAVES))
    by_lead = table(a.sum(axis=(0, 1)), LEADS)

    details = table(
        a.sum(axis=0).reshape(60, len(COLUMNS)),
        [
            f"{wave}_{lead}"
            for wave in WAVES
            for lead in LEADS
        ],
    )

    by_wave.to_csv(out / "wave_results.csv")
    by_lead.to_csv(out / "lead_results.csv")
    details.to_csv(out / "wave_lead_results.csv")

    print("\n=== TRANSFORMATION FEASIBILITY ===")

    print(by_wave[[
        "total",
        "collision",
        "feasible",
        "active",
        "tested",
        "feasible_pct_total",
        "tested_pct_active",
    ]].round(4).to_string())

    print("\n=== MOMENT-PRESERVING DEGENERACY ===")

    print(by_wave[[
        "within_0_5_pct_tested",
        "within_2_pct_tested",
        "within_5_pct_tested",
        "within_2_pct_total",
        "within_2_peak_10_pct_tested",
    ]].round(5).to_string())

    print("\n=== CONTROL COMPARISON ===")

    print(by_wave[[
        "mean_error_uV",
        "mean_control_uV",
        "within_2_pct_tested",
        "control_within_2_pct_tested",
        "better_pct_tested",
    ]].round(5).to_string())

    print("\n=== DEGENERACY BY LEAD ===")

    print(by_lead[[
        "tested",
        "within_2_pct_total",
        "within_2_pct_tested",
        "mean_error_uV",
        "mean_control_uV",
    ]].round(5).to_string())

    print("\n=== MOST SUSCEPTIBLE COMPONENTS ===")

    print(
        details.sort_values(
            "within_2_pct_total",
            ascending=False,
        )[[
            "tested",
            "within_2_pct_total",
            "within_2_pct_tested",
            "mean_error_uV",
        ]].head(15).round(5).to_string()
    )

    bootstrap(a, dev, out)

    elapsed = time.monotonic() - started

    print("\n=== FINAL VERIFICATION ===")
    print("ECGs:", len(dev))
    print("Patients:", dev.patient_id.nunique())
    print("Lead-beat fits:", int(a[:, 0, :, 0].sum()))
    print("Component pairs:", int(a[:, :, :, 0].sum()))
    print("Active feasible pairs:", int(a[:, :, :, 4].sum()))
    print("Successful 2 uV transformations:", int(a[:, :, :, 6].sum()))
    print("Original archives unchanged.")
    print("Folds 8, 9 and 10 excluded.")
    print(f"Elapsed: {elapsed/60:.2f} minutes")

    (out / "DONE.txt").write_text(
        f"ECGs: {len(dev)}\n"
        f"Patients: {dev.patient_id.nunique()}\n"
        f"Bootstrap draws: {DRAWS}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print("DONE |", out)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)

    with (ROOT / "run.lock").open("a") as lock:
        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        main()
