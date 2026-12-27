"""Extract Georgia ECG tensors using the frozen PTB-XL fitting protocol.

Preserve source recordings, historical tensors and model checkpoints.
Record solver convergence, reconstruction error and fallback provenance.
"""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"

import argparse
import fcntl
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import wfdb

from scipy.signal import resample_poly, iirnotch, butter, filtfilt
from wfdb.processing import xqrs_detect

from experiments.optimization import extraction_compression as ac

DATA = Path.home() / "tcg-data/physionet/challenge-2021/1.0.3/training/georgia"
ROOT = Path("results/georgia_extraction_v1")

LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
)

HISTORICAL = ("II", "V1", "V5")


def extract(path):
    """Construct and verify one twelve-lead ECG tensor."""

    started = time.perf_counter()
    record = path.stem
    output = ROOT / "tensors" / f"{record}.npz"

    try:
        # Resume previously completed tensor extraction.
        if output.exists():
            with np.load(output, allow_pickle=False) as z:
                assert z["record_id"].item() == record
                assert tuple(z["leads"]) == LEADS
                assert z["converged"].all()
                assert np.isfinite(z["tensor"]).all()
                assert np.isfinite(z["baseline_mV"]).all()

                return {
                    "record": record,
                    "status": "cached",
                    "beats": len(z["qrs_samples"]),
                    "fits": z["converged"].size,
                    "fallbacks": int(z["fallback"].sum()),
                    "median_rmse_uV": float(np.median(z["rmse_mV"]) * 1000),
                    "seconds": 0,
                }

        x, header = wfdb.rdsamp(str(path.with_suffix("")))

        assert header["fs"] == 500
        assert np.isfinite(x).all()

        names = [str(v).casefold() for v in header["sig_name"]]
        order = [names.index(v.casefold()) for v in LEADS]

        assert all(
            str(header["units"][j]).casefold() == "mv"
            for j in order
        )

        # Match the original resampling and filtering protocol.
        x = resample_poly(x[:, order], 18, 25, axis=0)

        b, a = iirnotch(50, 30, 360)
        x = filtfilt(b, a, x, axis=0)

        b, a = butter(1, [0.5, 45], fs=360, btype="bandpass")
        x = filtfilt(b, a, x, axis=0)

        # Preserve the historical QRS detection-lead hierarchy.
        peaks = np.array([], dtype=int)

        for lead in HISTORICAL:
            j = LEADS.index(lead)

            if np.ptp(x[:, j]) < 1e-10:
                continue

            peaks = np.asarray(
                xqrs_detect(x[:, j], fs=360, verbose=False),
                dtype=int
            )

            peaks = peaks[
                (peaks >= 90) & (peaks + 198 <= len(x))
            ]

            if len(peaks):
                break

        n = len(peaks)

        if not 1 <= n <= 33:
            raise ValueError(f"Unsupported beat count: {n}")

        tensor = np.empty((12, 10, 3, n))
        baseline = np.empty((12, n))
        rmse = np.empty((12, n))

        converged = np.zeros((12, n), dtype=bool)
        fallback = np.zeros((12, n), dtype=bool)

        # Match historical fitting on three leads and A2 on nine.
        for j, lead in enumerate(LEADS):
            method = "base" if lead in HISTORICAL else "A2"

            for k, peak in enumerate(peaks):
                beat = x[peak-90:peak+198, j]

                _, result = ac.timed_fit(beat, method)

                if not result["converged"] and method == "A2":
                    fallback[j, k] = True
                    _, result = ac.timed_fit(beat, "base")

                p = np.asarray(result["params"])

                assert p.shape == (31,)
                assert np.isfinite(p).all()

                tensor[j, :, :, k] = (
                    p[:30].reshape(5, 3, 2)
                    .transpose(0, 2, 1).reshape(10, 3)
                )

                baseline[j, k] = p[30]
                rmse[j, k] = result["rmse_mV"]
                converged[j, k] = result["converged"]

                # Independently verify reported reconstruction error.
                np.testing.assert_allclose(
                    ac.rms(ac.waveform(p) - beat),
                    rmse[j, k] * 1000,
                    atol=0.01,
                    rtol=1e-5,
                )

        assert np.isfinite(tensor).all()
        assert np.isfinite(baseline).all()
        assert np.isfinite(rmse).all()
        assert (tensor[:, :, 2] > 0).all()

        if not converged.all():
            raise RuntimeError(
                f"{(~converged).sum()} nonconverged fits"
            )

        # Save completed tensors atomically.
        temp = output.with_suffix(".tmp.npz")

        np.savez_compressed(
            temp,
            record_id=record,
            tensor=tensor,
            baseline_mV=baseline,
            rmse_mV=rmse,
            converged=converged,
            fallback=fallback,
            leads=np.asarray(LEADS),
            components=np.asarray([
                "P+", "P-", "Q+", "Q-", "R+",
                "R-", "S+", "S-", "T+", "T-"
            ]),
            fields=np.asarray([
                "weight_mV", "midpoint_ms", "spread_ms"
            ]),
            qrs_samples=peaks,
            sampling_hz=360,
            extraction_method="historical_3lead_plus_A2_with_base_fallback",
        )

        temp.replace(output)

        return {
            "record": record,
            "status": "success",
            "beats": n,
            "fits": 12 * n,
            "fallbacks": int(fallback.sum()),
            "median_rmse_uV": float(np.median(rmse) * 1000),
            "seconds": time.perf_counter() - started,
        }

    except Exception as error:
        return {
            "record": record,
            "status": "failed",
            "error": str(error),
        }


def main():
    """Run a label-blind pilot or full-cohort extraction."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "tensors").mkdir(exist_ok=True)

    lock = (ROOT / ".lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    headers = sorted(DATA.rglob("*.hea"))

    assert len(headers) == 10344
    assert len({p.stem for p in headers}) == len(headers)

    # Select the pilot randomly without inspecting disease labels.
    if args.pilot:
        rng = np.random.default_rng(42)
        indices = sorted(rng.choice(len(headers), 32, replace=False))
        headers = [headers[i] for i in indices]

    mode = "pilot" if args.pilot else "full"

    print("=== GEORGIA TENSOR EXTRACTION ===")
    print("Mode:", mode)
    print("Recordings:", len(headers))
    print("Workers:", args.workers)
    print("Labels not accessed.")

    rows = []
    started = time.perf_counter()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(
            pool.map(extract, headers, chunksize=1), 1
        ):
            rows.append(result)

            if result["status"] == "failed":
                print("FAILED |", result, flush=True)

            if i % 10 == 0 or i == len(headers):
                elapsed = time.perf_counter() - started
                eta = elapsed / i * (len(headers) - i)

                pd.DataFrame(rows).to_csv(
                    ROOT / f"{mode}_progress.csv",
                    index=False
                )

                print(
                    f"Processed {i}/{len(headers)} | "
                    f"ETA {eta / 60:.2f} min",
                    flush=True,
                )

    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / f"{mode}_summary.csv", index=False)

    print("\n=== EXTRACTION SUMMARY ===")
    print(frame.status.value_counts())

    good = frame[frame.status.ne("failed")]

    if len(good):
        print(good[[
            "beats", "fits", "fallbacks",
            "median_rmse_uV", "seconds"
        ]].describe().round(5))

        completed = good[good.seconds.gt(0)]

        if len(completed):
            print(
                "Estimated full extraction hours:",
                round(
                    completed.seconds.mean()
                    * 10344 / args.workers / 3600,
                    2,
                ),
            )

    if frame.status.eq("failed").any():
        raise RuntimeError("Extraction failures require review.")

    print("Original recordings unchanged.")
    print("DONE |", ROOT)


if __name__ == "__main__":
    main()
