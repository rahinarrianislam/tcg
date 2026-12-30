"""Measure Transformer stability under equivalent limb-lead reconstructions."""

from pathlib import Path
from itertools import combinations
from time import perf_counter
import hashlib
import fcntl
import os
import inspect
import json

import numpy as np
import pandas as pd
import torch
import wfdb

from scipy.signal import resample_poly, butter, filtfilt, iirnotch
from wfdb import processing

from experiments.optimization import extraction_compression as e
from experiments.commercial_benchmarks import train_multilabel_tcg as ml
from experiments.representation import ac15_hierarchical as ac


torch.set_num_threads(1)
ac.DEVICE = torch.device("cpu")

ROOT = Path("results/ac16_invariance_v1")
DATA = Path("ptb-xl/1.0.3")
AC15 = Path('results/physiological_transformer')

MODEL = "H_physiological"
SEEDS = (42, 43, 44, 45, 46)
CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

A = np.array([
    [1., 0.],
    [0., 1.],
    [-1., 1.],
    [-.5, -.5],
    [1., -.5],
    [-.5, 1.],
])

PAIRS = tuple(combinations(range(6), 2))
PER_CLASS = 20
RNG_SEED = 1642


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def locate(name):
    files = list(AC15.rglob(name))
    require(len(files) == 1, f"Expected one {name}, found {len(files)}")
    return files[0]


def load_models():
    models = []

    for seed in SEEDS:
        path = locate(f"{MODEL}_seed{seed}.pt")

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        state = checkpoint.get("state_dict", checkpoint)

        network = ac.HierarchicalTransformer(MODEL)
        network.load_state_dict(state, strict=True)
        network.cpu().eval()

        models.append(network)

    return models


@torch.inference_mode()
def predict(models, features):
    # Run every configuration with the same frozen ensemble.
    x = torch.as_tensor(features, dtype=torch.float32)

    require(x.ndim == 4, f"Invalid feature shape: {x.shape}")

    valid = torch.ones(
        x.shape[:2],
        dtype=torch.bool,
    )

    probabilities = []
    attention = []

    for network in models:
        logits, weights = network(x, valid)
        probabilities.append(torch.sigmoid(logits).numpy())
        attention.append(weights.numpy())

    p = np.asarray(probabilities, dtype=np.float64)
    w = np.asarray(attention, dtype=np.float64)

    require(np.isfinite(p).all(), "Nonfinite probabilities")
    require(np.isfinite(w).all(), "Nonfinite attention")

    np.testing.assert_allclose(
        w.sum(axis=-1), 1, atol=2e-5
    )

    return p, w


def load_cache():
    with np.load(locate("beat_features.npz")) as z:
        return {
            key: z[key]
            for key in (
                "ecg_id", "features", "offsets",
                "center", "scale",
            )
        }


def verify_predictions(models, cache, reference):
    # Confirm CPU inference reproduces saved AC15 predictions.
    positions = {
        int(k): i for i, k in enumerate(cache["ecg_id"])
    }

    errors = []
    attention_errors = []

    for j in range(24):
        ecg_id = int(reference["ecg_id"][j])
        k = positions[ecg_id]

        start, end = cache["offsets"][k:k+2]
        features = cache["features"][start:end]

        p, w = predict(models, features[None])

        errors.append(np.max(np.abs(
            p[:, 0] - reference["seed_probabilities"][:, j]
        )))

        attention_errors.append(np.max(np.abs(
            w[:, 0].mean(axis=0) - reference["attention"][j]
        )))

    print("Maximum probability disagreement:", max(errors))
    print("Maximum attention disagreement:", max(attention_errors))

    require(max(errors) < 5e-4, "AC15 probability mismatch")
    require(max(attention_errors) < 5e-4, "AC15 attention mismatch")


def archive_index():
    # Locate the original twelve-lead fitted archives.
    folder = Path("results/hyp_twelve_lead_v1/tensors")
    require(folder.exists(), f"Missing tensor directory: {folder}")

    import re
    index = {}

    for path in folder.rglob("*.npz"):
        match = re.search(r"(\d+)$", path.stem)

        if match:
            key = int(match.group(1))
            require(key not in index, f"Duplicate tensor: {key}")
            index[key] = path

    return index


def encode(raw, baseline):
    values = ac.encode_beats(raw, baseline)

    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()

    values = np.asarray(values, dtype=np.float64)

    expected = (raw.shape[1], 12, 40)

    require(
        values.shape == expected,
        f"Unexpected encoded shape {values.shape}; expected {expected}",
    )

    return values


def verify_encoding(cache, archives, development_ids):
    # Reproduce stored features before performing any new fits.
    positions = {
        int(k): i for i, k in enumerate(cache["ecg_id"])
    }

    center = cache["center"]
    scale = cache["scale"]

    require((scale > 0).all(), "Invalid normalization scales")

    examples = []

    for ecg_id in development_ids[:32]:
        ecg_id = int(ecg_id)

        with np.load(archives[ecg_id]) as z:
            tensor = z["tensor"].astype(np.float64)
            baseline = z["baseline_mV"].astype(np.float64)

            if "leads" in z:
                names = tuple(str(v).upper() for v in z["leads"])
                require(
                    names == tuple(v.upper() for v in LEADS),
                    f"Unexpected stored lead order: {names}",
                )

        raw = tensor.transpose(0, 3, 1, 2)
        encoded = encode(raw, baseline)

        k = positions[ecg_id]
        start, end = cache["offsets"][k:k+2]
        stored = cache["features"][start:end]

        examples.append((encoded, stored))

    candidates = {
        "raw": lambda x: x,
        "standard": lambda x: (x-center)/scale,
    }

    for cap in (4, 5, 6, 8, 10, 12, 15, 20, 25, 30):
        candidates[f"clip_{cap}"] = (
            lambda x, c=cap: np.clip((x-center)/scale, -c, c)
        )

    errors = {
        name: max(
            np.max(np.abs(fn(x).astype(np.float32)-stored))
            for x, stored in examples
        )
        for name, fn in candidates.items()
    }

    best = min(errors, key=errors.get)

    print("Normalization:", best)
    print("Maximum feature disagreement:", errors[best])

    require(
        errors[best] < 2e-4,
        "Cannot reproduce AC15 encoding. Inspect ac15.prepare.",
    )

    # Resolve equivalent clipping candidates using the full cache.
    maximum = float(np.max(np.abs(cache["features"])))

    for cap in (4, 5, 6, 8, 10, 12, 15, 20, 25, 30):
        name = f"clip_{cap}"
        if abs(maximum-cap) < 1e-6 and errors[name] < 2e-4:
            best = name

    print("Selected normalization:", best)

    return candidates[best], best


def read_record(filename):
    signal, header = wfdb.rdsamp(str(DATA / filename))

    names = [v.strip().upper() for v in header["sig_name"]]
    columns = [names.index(v.upper()) for v in LEADS]

    require(header["fs"] == 500, "Unexpected sampling rate")

    require(
        all(header["units"][i].lower() == "mv" for i in columns),
        "Unexpected signal units",
    )

    x = signal[:, columns].astype(np.float64)

    require(np.isfinite(x).all(), "Nonfinite signal")

    x = resample_poly(x, 18, 25, axis=0)

    b, a = iirnotch(50, 30, 360)
    x = filtfilt(b, a, x, axis=0)

    b, a = butter(1, [.5, 45], fs=360, btype="bandpass")
    x = filtfilt(b, a, x, axis=0)

    # Use unchanged chest leads to determine every configuration's beats.
    for lead in (6, 10, 7, 8, 9, 11):
        peaks = processing.xqrs_detect(
            sig=x[:, lead],
            fs=360,
            verbose=False,
        )

        peaks = np.asarray(peaks, dtype=int)
        peaks = peaks[(peaks >= 90) & (peaks+198 <= len(x))]

        if len(peaks):
            break

    require(len(peaks) > 0, "No complete chest-detected beats")

    return np.stack([
        x[q-90:q+198].T for q in peaks
    ]), peaks


def fit_one(beat):
    # Apply the same solver and fallback policy to all configurations.
    fallback = False

    try:
        _, result = e.timed_fit(beat, "A2")

        if (
            not result["converged"]
            or not np.isfinite(result["params"]).all()
            or not np.isfinite(result["fitted_mV"]).all()
        ):
            fallback = True

    except Exception:
        fallback = True

    if fallback:
        _, result = e.timed_fit(beat, "base")

    require(result["converged"], "Both fitting attempts failed")

    p = np.asarray(result["params"], dtype=float)

    require(p.shape == (31,), "Unexpected parameter shape")
    require(np.isfinite(p).all(), "Nonfinite fitted parameters")

    fields = p[:30].reshape(5, 6)
    tensor = np.empty((10, 3))

    tensor[0::2] = fields[:, [0, 2, 4]]
    tensor[1::2] = fields[:, [1, 3, 5]]

    return tensor, p[30], int(fallback)


def fit_leads(beats):
    count, leads, _ = beats.shape

    raw = np.empty((leads, count, 10, 3))
    baseline = np.empty((leads, count))
    fallbacks = 0

    for j in range(leads):
        for k in range(count):
            tensor, base, fallback = fit_one(beats[k, j])

            raw[j, k] = tensor
            baseline[j, k] = base
            fallbacks += fallback

    return raw, baseline, fallbacks


def process_record(row, filename, models, normalize):
    beats, peaks = read_record(filename)

    # Reuse identical precordial fits across all sixteen configurations.
    chest, chest_base, chest_fallback = fit_leads(beats[:, 6:])

    limbs = beats[:, :6]
    configurations = [limbs]
    names = ["measured"]

    for i, j in PAIRS:
        transform = A @ np.linalg.inv(A[[i, j]])

        derived = np.einsum(
            "ij,bjt->bit",
            transform,
            limbs[:, [i, j]],
        )

        np.testing.assert_allclose(
            derived[:, [i, j]],
            limbs[:, [i, j]],
            atol=1e-10,
        )

        configurations.append(derived)
        names.append(f"{LEADS[i]}+{LEADS[j]}")

    all_features = []
    waveform_errors = []
    fallback_counts = []

    for signal in configurations:
        limb, limb_base, count = fit_leads(signal)

        tensor = np.concatenate([limb, chest], axis=0)
        baseline = np.concatenate([limb_base, chest_base], axis=0)

        features = normalize(encode(tensor, baseline))

        require(np.isfinite(features).all(), "Nonfinite model input")

        all_features.append(features)
        fallback_counts.append(count)

        waveform_errors.append(
            1000*np.sqrt(np.mean((signal-limbs)**2))
        )

    all_features = np.asarray(all_features, dtype=np.float32)

    p, w = predict(models, all_features)

    ensemble = p.mean(axis=0)
    attention = w.mean(axis=0)

    rows = []

    for i in range(1, len(names)):
        feature_delta = np.sqrt(np.mean(
            (all_features[i, :, :6]-all_features[0, :, :6])**2
        ))

        for k, label in enumerate(CLASSES):
            original = ensemble[0, k]
            changed = ensemble[i, k]

            a = attention[0, k]
            b = attention[i, k]

            rows.append({
                "ecg_id": int(row.ecg_id),
                "patient_id": float(row.patient_id),
                "assigned_label": row.label,
                "pair": names[i],
                "class": label,
                "beats": len(peaks),
                "waveform_rmse_uV": waveform_errors[i],
                "feature_rms_delta": feature_delta,
                "original_probability": original,
                "derived_probability": changed,
                "probability_change": abs(changed-original),
                "decision_flip": int((original >= .5) != (changed >= .5)),
                "attention_TV": .5*np.abs(a-b).sum(),
                "top_lead_changed": int(a.argmax() != b.argmax()),
                "reference_limb_fallbacks": fallback_counts[0],
                "derived_limb_fallbacks": fallback_counts[i],
                "chest_fallbacks": chest_fallback,
                "seed_mean_change": np.abs(p[:, i, k]-p[:, 0, k]).mean(),
            })

    return pd.DataFrame(rows)


def summarize(data, output):
    metrics = data.groupby("class").agg(
        mean_probability_change=("probability_change", "mean"),
        median_probability_change=("probability_change", "median"),
        p95_probability_change=(
            "probability_change", lambda x: x.quantile(.95)
        ),
        max_probability_change=("probability_change", "max"),
        flips=("decision_flip", "sum"),
        flip_pct=("decision_flip", lambda x: 100*x.mean()),
        attention_TV=("attention_TV", "mean"),
        top_lead_change_pct=("top_lead_changed", lambda x: 100*x.mean()),
    )

    pairs = data.groupby("pair").agg(
        waveform_rmse_uV=("waveform_rmse_uV", "median"),
        feature_delta=("feature_rms_delta", "median"),
        mean_change=("probability_change", "mean"),
        max_change=("probability_change", "max"),
        flip_pct=("decision_flip", lambda x: 100*x.mean()),
        attention_TV=("attention_TV", "mean"),
        top_change_pct=("top_lead_changed", lambda x: 100*x.mean()),
    ).sort_values("mean_change", ascending=False)

    print("\n=== DIAGNOSTIC STABILITY ===")
    print(metrics.round(7).to_string())

    print("\n=== LEAD-PAIR STABILITY ===")
    print(pairs.round(7).to_string())

    metrics.to_csv(output / "class_summary.csv")
    pairs.to_csv(output / "pair_summary.csv")

    patient = data.groupby("patient_id").agg(
        mean_change=("probability_change", "mean"),
        any_flip=("decision_flip", "max"),
        max_change=("probability_change", "max"),
        attention_TV=("attention_TV", "mean"),
        top_change=("top_lead_changed", "mean"),
    )

    patient.to_csv(output / "patient_summary.csv")

    # Resample patients, preserving correlated lead-pair interventions.
    rng = np.random.default_rng(1642)
    values = patient.to_numpy()

    draws = np.empty((10000, values.shape[1]))

    for j in range(0, 10000, 500):
        indices = rng.integers(
            0, len(patient), size=(500, len(patient))
        )

        draws[j:j+500] = values[indices].mean(axis=1)

    report = pd.DataFrame({
        "estimate": values.mean(axis=0),
        "lower_95": np.quantile(draws, .025, axis=0),
        "upper_95": np.quantile(draws, .975, axis=0),
    }, index=patient.columns)

    print("\n=== DESCRIPTIVE PATIENT BOOTSTRAP ===")
    print(report.round(7).to_string())

    report.to_csv(output / "patient_bootstrap.csv")

    records = data.drop_duplicates("ecg_id")
    interventions = data.drop_duplicates(["ecg_id", "pair"])

    attempts = int(records.beats.sum()) * (6 + 16*6)

    fallbacks = int(
        records.chest_fallbacks.sum()
        + records.reference_limb_fallbacks.sum()
        + interventions.derived_limb_fallbacks.sum()
    )

    print("\n=== FITTING PROVENANCE ===")
    print("Fitting tasks:", attempts)
    print("Fallbacks:", fallbacks)
    print("Fallback percentage:", round(100*fallbacks/attempts, 6))


def main():
    start = perf_counter()
    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / "experiment.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    print("=== AC16-B ELECTRICAL REPRESENTATION INVARIANCE ===")
    print("Device: CPU")
    print("Frozen models:", SEEDS)

    cohort, folds = ml.load_cohort()

    development = cohort[np.isin(folds, range(1, 8))].copy()

    shuffled = development.sample(
        frac=1, random_state=RNG_SEED
    ).drop_duplicates("patient_id")

    sample = pd.concat([
        shuffled[shuffled.label == label].head(PER_CLASS)
        for label in CLASSES
    ], ignore_index=True).sample(
        frac=1, random_state=RNG_SEED
    ).reset_index(drop=True)

    require(len(sample) == 100, "Unexpected patient sample")
    require(sample.patient_id.nunique() == 100, "Duplicate patients")

    metadata = pd.read_csv(
        DATA / "ptbxl_database.csv",
        index_col="ecg_id",
    )

    require(
        metadata.loc[sample.ecg_id, "strat_fold"].between(1, 7).all(),
        "Nondevelopment ECG selected",
    )

    digest = hashlib.sha256()
    digest.update(Path(__file__).read_bytes())
    digest.update(Path(ac.__file__).read_bytes())
    digest.update(Path(e.__file__).read_bytes())
    digest.update(sample.ecg_id.to_numpy().tobytes())

    for seed in SEEDS:
        digest.update(locate(f"{MODEL}_seed{seed}.pt").read_bytes())

    from experiments.output_directory import output_directory
    output = output_directory('transformer_invariance', digest.hexdigest()[:20])
    output.mkdir(parents=True, exist_ok=True)

    print("Output:", output)

    if (output / "DONE.txt").exists():
        print("Already completed:", output)
        return

    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)

    print("\n=== COHORT ===")
    print(sample.label.value_counts().sort_index())
    print("Distinct patients:", sample.patient_id.nunique())
    print("Configurations per ECG: 16")
    print("Diagnostic comparisons: 7500")
    print("Development patients only.")

    models = load_models()
    print("PASS | Five model checkpoints")

    cache = load_cache()

    with np.load(locate(f"{MODEL}_ensemble.npz")) as z:
        reference = {
            key: z[key]
            for key in (
                "ecg_id", "seed_probabilities",
                "attention", "classes", "seeds",
            )
        }

    require(tuple(reference["classes"]) == CLASSES, "Class order")
    require(tuple(reference["seeds"]) == SEEDS, "Seed order")

    verify_predictions(models, cache, reference)
    print("PASS | Archived predictions reproduced")

    archives = archive_index()

    normalize, normalization = verify_encoding(
        cache,
        archives,
        sample.ecg_id.to_numpy(),
    )

    print("PASS | Original feature encoding reproduced")

    del cache

    e.verify_mathematics()
    print("PASS | Accelerated fitting mathematics")

    sample.to_csv(output / "cohort.csv", index=False)

    (output / "configuration.json").write_text(json.dumps({
        "normalization": normalization,
        "patients": len(sample),
        "seeds": SEEDS,
        "lead_order": LEADS,
        "ac15": str(AC15),
        "fixed_chest_detection": True,
        "threshold": .5,
    }, indent=2))

    parts = []
    failures = []
    new = 0
    started = perf_counter()

    for number, row in enumerate(sample.itertuples(), 1):
        path = checkpoints / f"{int(row.ecg_id)}.csv"

        if path.exists():
            frame = pd.read_csv(path)

        else:
            print(
                f"RUNNING {number}/{len(sample)} | "
                f"ECG {row.ecg_id} | {row.label}",
                flush=True,
            )

            try:
                frame = process_record(
                    row,
                    metadata.at[row.ecg_id, "filename_hr"],
                    models,
                    normalize,
                )

            except Exception as error:
                failures.append({
                    "ecg_id": row.ecg_id,
                    "exception": type(error).__name__,
                    "message": str(error),
                })

                pd.DataFrame(failures).to_csv(
                    output / "failures.csv", index=False
                )

                print("FAILED |", failures[-1], flush=True)

                if len(failures) >= 3:
                    raise RuntimeError("Three ECG failures. Inspect failures.csv")

                continue

            temporary = path.with_suffix(".tmp")
            frame.to_csv(temporary, index=False)
            os.replace(temporary, path)
            new += 1

        require(len(frame) == 75, "Incomplete checkpoint")
        require(frame.ecg_id.eq(row.ecg_id).all(), "Checkpoint mismatch")
        require(
            not frame.duplicated(["pair", "class"]).any(),
            "Duplicate intervention",
        )

        parts.append(frame)

        elapsed = perf_counter() - started
        eta = elapsed/max(new, 1)*(len(sample)-number)/60

        print(
            f"SAVED {len(parts)}/{len(sample)} | "
            f"elapsed={elapsed/60:.2f} min | "
            f"ETA={eta:.2f} min",
            flush=True,
        )

    require(not failures, "Incomplete experiment. Review failures.csv")

    results = pd.concat(parts, ignore_index=True)

    require(len(results) == 7500, "Unexpected comparison count")

    results.to_csv(output / "results.csv", index=False)

    summarize(results, output)

    elapsed = perf_counter() - start

    (output / "DONE.txt").write_text(
        f"Completed patients: {len(parts)}\n"
        f"Comparisons: {len(results)}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print("\nOriginal models and tensors unchanged.")
    print("Elapsed minutes:", round(elapsed/60, 2))
    print("DONE |", output)


if __name__ == "__main__":
    main()
