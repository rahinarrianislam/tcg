"""R1: frozen SSL diagnostic reliability under ECG corruption."""

import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"

import argparse
import hashlib
import json
import fcntl
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import resample_poly

ROOT = Path("results/r1_diagnostic_reliability_v1")

NST = (
    Path.home()
    / "tcg-data/physionet/nstdb/1.0.0"
)

ARTIFACTS = ("bw", "em", "ma")
LEVELS = (24, 18, 12, 6, 0)
CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def corrupt(signal, noise_type, snr, ecg_id):
    if noise_type == "clean":
        return signal.copy(), None

    noise, header = wfdb.rdsamp(str(NST / noise_type))

    assert header["fs"] == 360
    assert np.isfinite(noise).all()

    noise = resample_poly(noise, 25, 18, axis=0)

    seed = int.from_bytes(
        hashlib.sha256(
            f"{ecg_id}:{noise_type}".encode()
        ).digest()[:8],
        "little",
    )

    rng = np.random.default_rng(seed)

    n, leads = signal.shape

    assert len(noise) > n
    assert leads == 12

    start = rng.integers(0, len(noise) - n)

    segment = noise[start:start + n]
    segment = segment[:, np.arange(leads) % segment.shape[1]]
    segment = segment - segment.mean(axis=0)

    centered = signal - signal.mean(axis=0)

    signal_power = np.mean(centered ** 2, axis=0)
    noise_power = np.mean(segment ** 2, axis=0)

    assert np.all(signal_power > 0)
    assert np.all(noise_power > 0)

    scale = np.sqrt(
        signal_power / noise_power / (10 ** (snr / 10))
    )

    artifact = segment * scale

    achieved = 10 * np.log10(
        signal_power / np.mean(artifact ** 2, axis=0)
    )

    np.testing.assert_allclose(
        achieved, snr, atol=1e-6
    )

    result = signal + artifact

    assert np.isfinite(result).all()

    return result, float(np.mean(achieved))


def extraction_job(job):
    from experiments.external_validation import (
        georgia_extraction as geo,
    )

    ecg_id, source, noise_type, snr, output = job

    output = Path(output)
    name = f"{ecg_id}_{noise_type}_{snr}"

    checkpoint = output / "extraction" / f"{name}.json"
    tensor_path = output / "tensors" / f"{name}.npz"

    if checkpoint.exists():
        previous = json.loads(checkpoint.read_text())

        if previous["status"] in ("success", "cached"):
            if tensor_path.exists():
                return previous
        else:
            return previous

    start = perf_counter()

    row = {
        "ecg_id": int(ecg_id),
        "artifact": noise_type,
        "snr_db": snr,
        "name": name,
    }

    try:
        signal, header = wfdb.rdsamp(source)

        assert header["fs"] == 500
        assert signal.shape[1] == 12
        assert np.isfinite(signal).all()

        noisy, achieved = corrupt(
            signal, noise_type, snr, ecg_id
        )

        # Isolate all writes from the active Georgia process.
        geo.ROOT = output

        synthetic = output / f"{name}.hea"

        # Inject the corrupted waveform without WFDB requantization.
        with patch.object(
            geo.wfdb,
            "rdsamp",
            return_value=(noisy, header),
        ):
            result = geo.extract(synthetic)

        row.update(result)
        row["achieved_snr_db"] = achieved

    except Exception as exc:
        row["status"] = "failed"
        row["error"] = f"{type(exc).__name__}: {exc}"

    row["wall_seconds"] = perf_counter() - start

    atomic_json(checkpoint, row)

    return row


def load_models():
    import torch

    from experiments.external_validation import (
        georgia_frozen_inference as frozen,
    )

    torch.set_num_threads(1)

    with np.load(
        frozen.SOURCE / "beat_features.npz",
        allow_pickle=False,
    ) as archive:
        center = archive["center"].copy()
        scale = archive["scale"].copy()

    assert center.shape == (12, 40)
    assert scale.shape == (12, 40)
    assert np.isfinite(center).all()
    assert np.isfinite(scale).all()
    assert (scale > 0).all()

    models = []
    hashes = {}

    for seed in frozen.SEEDS:
        path = frozen.SSL / f"C_ssl_seed{seed}.pt"

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        model = frozen.ac15.HierarchicalTransformer(
            "H_physiological"
        ).to(frozen.ac15.DEVICE)

        model.load_state_dict(
            checkpoint["state_dict"], strict=True
        )

        model.eval()
        models.append(model)

        hashes[str(seed)] = digest(path)

    return frozen, models, center, scale, hashes


def infer(row, output, runtime):
    frozen, models, center, scale, _ = runtime

    name = row["name"]
    checkpoint = output / "inference" / f"{name}.json"

    if checkpoint.exists():
        return json.loads(checkpoint.read_text())

    path = output / "tensors" / f"{name}.npz"

    start = perf_counter()

    features, clipped = frozen.external_features(
        path, center, scale
    )

    packed, offsets = frozen.pack([features])

    probabilities = []
    attentions = []

    for model in models:
        pred, attention = frozen.ac15.evaluate_model(
            model,
            packed,
            offsets,
            np.array([0]),
        )

        probabilities.append(np.asarray(pred)[0])
        attentions.append(np.asarray(attention)[0])

    probabilities = np.stack(probabilities)
    attentions = np.stack(attentions)

    assert probabilities.shape == (5, 5)
    assert attentions.shape == (5, 5, 12)

    assert np.isfinite(probabilities).all()
    assert np.isfinite(attentions).all()

    np.testing.assert_allclose(
        attentions.sum(axis=-1), 1,
        atol=1e-5,
    )

    result = {
        "name": name,
        "ecg_id": row["ecg_id"],
        "artifact": row["artifact"],
        "snr_db": row["snr_db"],
        "probabilities": probabilities.mean(axis=0).tolist(),
        "seed_probabilities": probabilities.tolist(),
        "attention": attentions.mean(axis=0).tolist(),
        "clipped_fraction": float(clipped),
        "inference_seconds": perf_counter() - start,
    }

    atomic_json(checkpoint, result)

    return result


def summarize(extraction, predictions, output):
    pd.DataFrame(extraction).to_csv(
        output / "extraction_results.csv", index=False
    )

    if not predictions:
        return

    clean = {
        r["ecg_id"]: r
        for r in predictions
        if r["artifact"] == "clean"
    }

    rows = []

    for result in predictions:
        if result["artifact"] == "clean":
            continue

        reference = clean.get(result["ecg_id"])

        if reference is None:
            continue

        p = np.asarray(result["probabilities"])
        q = np.asarray(reference["probabilities"])

        a = np.asarray(result["attention"])
        b = np.asarray(reference["attention"])

        cosine = np.sum(a * b, axis=-1) / np.maximum(
            np.linalg.norm(a, axis=-1)
            * np.linalg.norm(b, axis=-1),
            1e-12,
        )

        for i, label in enumerate(CLASSES):
            rows.append({
                "ecg_id": result["ecg_id"],
                "artifact": result["artifact"],
                "snr_db": result["snr_db"],
                "class": label,
                "clean_probability": q[i],
                "corrupted_probability": p[i],
                "absolute_probability_drift": abs(p[i] - q[i]),
                "attention_cosine": cosine[i],
                "attention_total_variation": (
                    0.5 * np.abs(a[i] - b[i]).sum()
                ),
                "inference_seconds": result["inference_seconds"],
            })

    data = pd.DataFrame(rows)

    data.to_csv(
        output / "paired_diagnostic_results.csv",
        index=False,
    )

    if not data.empty:
        summary = data.groupby(
            ["artifact", "snr_db", "class"]
        ).agg(
            paired_records=("ecg_id", "size"),
            median_probability_drift=(
                "absolute_probability_drift", "median"
            ),
            median_attention_cosine=(
                "attention_cosine", "median"
            ),
            median_attention_variation=(
                "attention_total_variation", "median"
            ),
        )

        summary.to_csv(output / "reliability_summary.csv")

        print(summary.round(5).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--patients", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")

    args = parser.parse_args()

    assert 1 <= args.workers <= 2
    assert args.patients > 0

    from experiments.optimization import (
        full_extraction_timing as timing,
    )

    data_root = timing.e.model.DATA

    metadata = pd.read_csv(
        data_root / "ptbxl_database.csv"
    )

    # Development-only cohort; exclude folds 9 and 10.
    cohort = (
        metadata[metadata.strat_fold == 8]
        .sort_values("ecg_id")
        .sample(frac=1, random_state=42)
        .drop_duplicates("patient_id")
    )

    count = 1 if args.smoke else args.patients
    cohort = cohort.head(count)

    assert len(cohort) == count

    conditions = [("clean", None)]

    if args.smoke:
        conditions.append(("em", 12))
    else:
        conditions.extend(
            (artifact, snr)
            for artifact in ARTIFACTS
            for snr in LEVELS
        )

    fingerprint = digest(Path(__file__))[:16]
    from experiments.output_directory import output_directory
    output = output_directory('diagnostic_reliability', fingerprint)

    for directory in ("extraction", "inference", "tensors"):
        (output / directory).mkdir(
            parents=True, exist_ok=True
        )

    lock = (output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    jobs = [
        (
            int(record.ecg_id),
            str(data_root / record.filename_hr),
            artifact,
            snr,
            str(output),
        )
        for record in cohort.itertuples()
        for artifact, snr in conditions
    ]

    print("=== R1 DIAGNOSTIC RELIABILITY ===")
    print("Patients:", count)
    print("Evaluations:", len(jobs))
    print("Workers:", args.workers)
    print("Output:", output)

    # Validate checkpoint loading before expensive extraction.
    runtime = load_models()

    atomic_json(
        output / "model_hashes.json",
        runtime[-1],
    )

    extraction = []
    predictions = []
    started = perf_counter()

    with ProcessPoolExecutor(
        max_workers=args.workers
    ) as pool:
        for i, row in enumerate(
            pool.map(extraction_job, jobs), 1
        ):
            extraction.append(row)

            if row["status"] in ("success", "cached"):
                try:
                    predictions.append(
                        infer(row, output, runtime)
                    )
                except Exception as exc:
                    row["inference_error"] = (
                        f"{type(exc).__name__}: {exc}"
                    )

                    if args.smoke:
                        raise

            elif args.smoke:
                raise RuntimeError(row)

            elapsed = (perf_counter() - started) / 60
            eta = elapsed / i * (len(jobs) - i)

            print(
                f"{i}/{len(jobs)} | "
                f"{row['name']} | {row['status']} | "
                f"ETA {eta:.2f} min",
                flush=True,
            )

            pd.DataFrame(extraction).to_csv(
                output / "extraction_results.csv",
                index=False,
            )

    summarize(extraction, predictions, output)

    print("Extraction evaluations:", len(extraction))
    print("Successful predictions:", len(predictions))

    if args.smoke:
        assert len(predictions) == 2
        print("PASS | R1 integration smoke test")
    else:
        print("DONE | R1 evaluation")

    print("Output:", output)


if __name__ == "__main__":
    main()
