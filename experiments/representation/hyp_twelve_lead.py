"""H5-A: accelerated twelve-lead TCG extraction."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import json
import time
import fcntl
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import wfdb

from scipy.signal import (
    resample_poly, iirnotch, butter, filtfilt
)

from experiments.optimization import extraction_compression as ac
from experiments.commercial_benchmarks import matched_multilabel as m

ROOT = Path("results/hyp_twelve_lead_v1")
WORKERS = 6

LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
)

EXISTING = ("II", "V1", "V5")
ADDITIONAL = tuple(l for l in LEADS if l not in EXISTING)

SEED = 42


def read_record(filename):
    # Map recorded channels into the canonical twelve-lead ordering.
    x, header = wfdb.rdsamp(
        str(ac.model.DATA / filename)
    )

    assert header["fs"] == 500

    names = [s.upper() for s in header["sig_name"]]
    columns = [names.index(l.upper()) for l in LEADS]

    x = resample_poly(x[:, columns], 18, 25, axis=0)

    b, a = iirnotch(50, 30, 360)
    x = filtfilt(b, a, x, axis=0)

    b, a = butter(
        1, [0.5, 45], fs=360, btype="bandpass"
    )

    return filtfilt(b, a, x, axis=0)


def load_original(i):
    # Reuse historical three-lead archives after checking their identity.
    with np.load(
        f"tcg_tensor_{i}.npz", allow_pickle=False
    ) as z:
        data = {k: z[k] for k in z.files}

    assert data["ecg_id"].item() == i
    assert tuple(data["leads"]) == EXISTING
    assert data["sampling_hz"].item() == 360
    assert data["converged"].all()

    return data


def verify_alignment(x, original):
    # Verify that historical QRS markers remain valid in the expanded recording.
    peaks = original["qrs_samples"]

    assert len(peaks) > 0
    assert peaks.min() >= 90
    assert peaks.max() + 198 <= len(x)

    p = ac.extract_parameters(original)

    columns = [LEADS.index(l) for l in EXISTING]

    beats = np.stack([
        x[q-90:q+198, columns].T
        for q in peaks
    ], axis=1).reshape(-1, 288)

    reconstructed = np.stack([
        ac.waveform(v) for v in p
    ])

    np.testing.assert_allclose(
        ac.rms(reconstructed - beats),
        original["rmse_mV"].ravel() * 1000,
        atol=0.01,
        rtol=1e-5,
    )


def benchmark(task):
    # Compare fitting methods on aligned beats from the same ECG.
    i, filename, label = task

    original = load_original(i)
    x = read_record(filename)
    verify_alignment(x, original)

    peaks = original["qrs_samples"]
    # Use a central annotated beat for the matched fitting benchmark.
    q = peaks[len(peaks) // 2]

    rows = []

    for lead in ADDITIONAL:
        j = LEADS.index(lead)
        beat = x[q-90:q+198, j]

        rng = np.random.default_rng([SEED, i, j])

        runs = {
            mode: ac.timed_fit(beat, mode)
            for mode in rng.permutation(["base", "A2"])
        }

        tb, base = runs["base"]
        ta, fast = runs["A2"]

        rows.append({
            "ecg_id": i,
            "label": label,
            "lead": lead,
            "base_ms": tb * 1000,
            "A2_ms": ta * 1000,
            "speedup": tb / ta,
            "base_converged": bool(base["converged"]),
            "A2_converged": bool(fast["converged"]),
            "base_rmse_uV": base["rmse_mV"] * 1000,
            "A2_rmse_uV": fast["rmse_mV"] * 1000,
            "rmse_delta_uV": (
                fast["rmse_mV"] - base["rmse_mV"]
            ) * 1000,
            "wave_delta_uV": float(ac.rms(
                fast["fitted_mV"] - base["fitted_mV"]
            )),
        })

    return rows


def extract(task):
    # Retain the original beat locations during twelve-lead tensor construction.
    i, filename = task

    path = ROOT / "tensors" / f"tcg12_{i}.npz"

    original = load_original(i)
    peaks = original["qrs_samples"]
    n = len(peaks)

    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            assert z["ecg_id"].item() == i
            assert tuple(z["leads"]) == LEADS
            assert z["tensor"].shape == (12, 10, 3, n)
            np.testing.assert_array_equal(
                z["qrs_samples"], peaks
            )
            assert np.isfinite(z["tensor"]).all()

            for k, lead in enumerate(EXISTING):
                j = LEADS.index(lead)
                for field in (
                    "tensor", "baseline_mV",
                    "rmse_mV", "converged"
                ):
                    np.testing.assert_array_equal(
                        z[field][j], original[field][k]
                    )

            return i, n, int(z["converged"].sum()), True

    x = read_record(filename)
    verify_alignment(x, original)

    tensor = np.empty((12, 10, 3, n))
    baseline = np.empty((12, n))
    rmse = np.empty((12, n))
    converged = np.zeros((12, n), dtype=bool)

    for k, lead in enumerate(EXISTING):
        j = LEADS.index(lead)

        tensor[j] = original["tensor"][k]
        baseline[j] = original["baseline_mV"][k]
        rmse[j] = original["rmse_mV"][k]
        converged[j] = original["converged"][k]

    for lead in ADDITIONAL:
        j = LEADS.index(lead)

        for b, q in enumerate(peaks):
            beat = x[q-90:q+198, j]

            _, result = ac.timed_fit(beat, "A2")

            if not result["converged"]:
                _, result = ac.timed_fit(beat, "base")

            p = np.asarray(result["params"])

            assert p.shape == (31,)
            assert np.isfinite(p).all()

            # Convert optimizer ordering to tensor ordering.
            tensor[j, :, :, b] = (
                p[:30].reshape(5, 3, 2)
                .transpose(0, 2, 1)
                .reshape(10, 3)
            )

            baseline[j, b] = p[30]
            rmse[j, b] = result["rmse_mV"]
            converged[j, b] = result["converged"]

            np.testing.assert_allclose(
                ac.rms(ac.waveform(p) - beat),
                rmse[j, b] * 1000,
                atol=0.01,
                rtol=1e-5,
            )

    assert np.isfinite(tensor).all()
    assert np.isfinite(baseline).all()
    assert np.isfinite(rmse).all()
    assert (tensor[:, :, 2] > 0).all()

    payload = dict(original)

    payload.update(
        tensor=tensor,
        baseline_mV=baseline,
        rmse_mV=rmse,
        converged=converged,
        leads=np.asarray(LEADS),
        extraction_method=np.asarray(
            "historical_3lead_plus_A2_with_base_fallback"
        ),
    )

    temp = path.with_suffix(".tmp")

    with temp.open("wb") as stream:
        np.savez_compressed(stream, **payload)

    os.replace(temp, path)

    return i, n, int(converged.sum()), False


def run():
    # Verify the mathematical implementation and cohort before full extraction.
    started = time.monotonic()

    ac.verify_mathematics()

    cohort, folds = m.ml.load_cohort()
    targets, eligible = m.ml.load_targets(cohort, folds)

    m.verify_cohort(cohort, folds, targets, eligible)

    assert len(cohort) == 19228
    assert np.all((folds >= 1) & (folds <= 9))

    metadata = pd.read_csv(
        ac.model.DATA / "ptbxl_database.csv",
        index_col="ecg_id"
    )

    ids = cohort.ecg_id.astype(int).tolist()

    config = {
        "ids": ids,
        "leads": LEADS,
        "seed": SEED,
        "source": ac.digest(__file__),
        "optimizer": ac.digest(ac.__file__),
        "fitter": ac.digest(ac.model.__file__),
        "waveform": ac.digest(ac.fit.__file__),
    }

    config = json.loads(json.dumps(config))

    config_path = ROOT / "configuration.json"

    if config_path.exists():
        assert json.loads(config_path.read_text()) == config
    else:
        config_path.write_text(json.dumps(config, indent=2))

    benchmark_path = ROOT / "acceleration_validation.csv"

    if not benchmark_path.exists():
        pilot = cohort.copy()
        pilot["fold"] = folds

        pilot = pilot[pilot.fold.between(1, 7)]

        sample = pd.concat([
            pilot[pilot.label.eq(label)]
            .drop_duplicates("patient_id")
            .sample(10, random_state=SEED)
            for label in m.CLASSES
        ])

        tasks = [
            (
                int(row.ecg_id),
                metadata.loc[row.ecg_id, "filename_hr"],
                row.label,
            )
            for row in sample.itertuples(index=False)
        ]

        print("\n=== NINE-LEAD A2 VALIDATION ===", flush=True)

        rows = []

        with ProcessPoolExecutor(
            max_workers=WORKERS
        ) as pool:
            for j, result in enumerate(
                pool.map(benchmark, tasks), 1
            ):
                rows.extend(result)
                print(f"Benchmark {j}/50", flush=True)

        report = pd.DataFrame(rows)

        temp = benchmark_path.with_suffix(".tmp")
        report.to_csv(temp, index=False)
        os.replace(temp, benchmark_path)

    else:
        report = pd.read_csv(benchmark_path)

    assert len(report) == 450

    print("\n=== BENCHMARK RESULTS ===")

    print(report.groupby("lead").agg(
        fits=("ecg_id", "size"),
        speedup=("speedup", "median"),
        base_rmse=("base_rmse_uV", "median"),
        A2_rmse=("A2_rmse_uV", "median"),
        A2_converged=("A2_converged", "sum"),
        wave_delta=("wave_delta_uV", "median"),
    ).round(5).to_string())

    print("Maximum absolute RMSE difference:",
          report.rmse_delta_uV.abs().max())

    print("95th percentile waveform difference:",
          report.wave_delta_uV.quantile(0.95))

    # Preliminary engineering gates, not equivalence tests.
    assert report.A2_converged.mean() >= 0.99
    assert report.rmse_delta_uV.abs().median() <= 2
    assert report.wave_delta_uV.quantile(0.95) <= 15

    print("\nPASS | Preliminary acceleration checks")
    print("=== FULL TWELVE-LEAD EXTRACTION ===")

    tasks = [
        (i, metadata.loc[i, "filename_hr"])
        for i in ids
    ]

    tasks.sort(key=lambda task: not (
        ROOT / "tensors" / f"tcg12_{task[0]}.npz"
    ).exists())

    rows = []
    new_beats = 0
    new_records = 0
    extraction_start = time.monotonic()

    with ProcessPoolExecutor(
        max_workers=WORKERS
    ) as pool:
        for j, result in enumerate(
            pool.map(extract, tasks, chunksize=1), 1
        ):
            i, beats, good, reused = result

            rows.append({
                "ecg_id": i,
                "beats": beats,
                "fits": 12 * beats,
                "converged": good,
            })

            if not reused:
                new_beats += beats
                new_records += 1

            if j % 25 == 0 or j == len(tasks):
                elapsed = time.monotonic() - extraction_start
                rate = new_beats * 9 / max(elapsed, 1e-6)

                print(
                    f"{j}/{len(tasks)} ECGs | "
                    f"{new_records} newly extracted | "
                    f"{rate:.1f} new fits/s | "
                    f"{elapsed / 60:.1f} min",
                    flush=True,
                )

                temp = ROOT / "progress.tmp"
                pd.DataFrame(rows).to_csv(temp, index=False)
                os.replace(temp, ROOT / "progress.csv")

    frame = pd.DataFrame(rows)

    assert len(frame) == len(ids)
    assert frame.ecg_id.is_unique
    assert set(frame.ecg_id) == set(ids)

    frame.to_csv(ROOT / "extraction_summary.csv", index=False)

    summary = {
        "recordings": len(frame),
        "beats": int(frame.beats.sum()),
        "total_fits": int(frame.fits.sum()),
        "converged": int(frame.converged.sum()),
        "convergence_pct": float(
            100 * frame.converged.sum() / frame.fits.sum()
        ),
        "elapsed_hours": (time.monotonic() - started) / 3600,
    }

    print("\n=== FINAL EXTRACTION SUMMARY ===")
    print(json.dumps(summary, indent=2))

    (ROOT / "DONE.txt").write_text(
        json.dumps(summary, indent=2)
    )


def main():
    # Protect twelve-lead extraction from concurrent writes.
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "tensors").mkdir(exist_ok=True)

    with (ROOT / ".lock").open("a") as lock:
        try:
            fcntl.flock(
                lock, fcntl.LOCK_EX | fcntl.LOCK_NB
            )
        except BlockingIOError:
            raise SystemExit("H5 extraction already running.")

        run()


if __name__ == "__main__":
    main()
