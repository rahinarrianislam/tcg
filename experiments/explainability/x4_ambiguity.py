"""Evaluate frozen SSL stability under analytical ambiguity."""

import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments.external_validation import (
    georgia_frozen_inference as frozen,
)
from experiments.representation import ac16_invariance as inv
from experiments.optimization import (
    g4e_observable_confirmation as g4,
)

SOURCE = Path(
    'results/observable_confirmation'
)

ROOT = Path("results/x4_ambiguity_v1")

WAVES = ("P", "Q", "R", "S", "T")
LEADS = tuple(frozen.LEADS)
CLASSES = tuple(frozen.CLASSES)

SEED = 271226
DRAWS = 10000
BATCH = 16

torch.set_num_threads(1)
frozen.ac15.DEVICE = torch.device("cpu")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def save_csv(frame, path):
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def load_models():
    models = []
    hashes = {}

    cache = frozen.SOURCE / "beat_features.npz"

    with np.load(cache, allow_pickle=False) as z:
        center = z["center"]
        scale = z["scale"]

    require(
        center.shape == scale.shape == (12, 40),
        "Invalid normalization dimensions",
    )

    require(
        np.isfinite(center).all()
        and np.isfinite(scale).all()
        and (scale > 0).all(),
        "Invalid normalization",
    )

    for seed in frozen.SEEDS:
        path = frozen.SSL / f"C_ssl_seed{seed}.pt"

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        model = frozen.ac15.HierarchicalTransformer(
            "H_physiological"
        ).to("cpu")

        model.load_state_dict(
            checkpoint["state_dict"],
            strict=True,
        )

        model.eval()
        models.append(model)
        hashes[path.name] = sha(path)

        print(f"PASS | Loaded SSL seed {seed}")

    hashes["normalization"] = sha(cache)

    return models, center, scale, hashes


def read_tensor(path):
    with np.load(path, allow_pickle=False) as z:
        raw = z["tensor"].astype(np.float64)
        baseline = z["baseline_mV"].astype(np.float64)

    raw = raw.transpose(0, 3, 1, 2)

    require(
        raw.shape[0] == 12
        and raw.shape[2:] == (10, 3),
        f"Invalid tensor shape: {path}",
    )

    require(
        baseline.shape == raw.shape[:2],
        "Invalid baseline shape",
    )

    require(
        np.isfinite(raw).all()
        and np.isfinite(baseline).all(),
        "Nonfinite tensor",
    )

    return raw, baseline


def decode_beat(raw, baseline):
    # Reuse the decoder used to validate the G4 witnesses.
    values = raw.reshape(1, 5, 2, 3)

    waveform = g4.g.wave(
        values,
        np.asarray([baseline]),
    )

    return np.asarray(waveform).reshape(-1)


def perturb(raw, baseline, witness):
    lead = LEADS.index(witness.lead)
    beat = int(witness.beat_index)

    require(
        0 <= beat < raw.shape[1],
        "Witness beat outside recording",
    )

    first = WAVES.index(witness.pair[0])
    second = WAVES.index(witness.pair[1])

    shifts = np.asarray([
        [
            witness.dw_first,
            witness.dm_first,
            witness.ds_first,
        ],
        [
            witness.dw_second,
            witness.dm_second,
            witness.ds_second,
        ],
    ], dtype=np.float64)

    original = raw[lead, beat].copy()
    equivalent = raw.copy()
    control = raw.copy()

    # Apply each G4 shift to both signed components.
    equivalent[
        lead, beat, 2*first:2*first+2
    ] += shifts[0]

    equivalent[
        lead, beat, 2*second:2*second+2
    ] += shifts[1]

    # Single-wave perturbation control.
    control[
        lead, beat, 2*first:2*first+2
    ] += shifts[0]

    for candidate in (equivalent, control):
        require(
            np.isfinite(candidate).all()
            and (candidate[..., 2] > 0).all(),
            "Invalid perturbed parameters",
        )

    base = baseline[lead, beat]

    y = decode_beat(original, base)

    z = decode_beat(
        equivalent[lead, beat], base
    )

    c = decode_beat(
        control[lead, beat], base
    )

    rms = float(np.sqrt(np.mean((z-y)**2)))
    control_rms = float(np.sqrt(np.mean((c-y)**2)))

    np.testing.assert_allclose(
        rms,
        witness.rms_uV,
        atol=1e-6,
        rtol=1e-6,
        err_msg="G4 witness reproduction failed",
    )

    return equivalent, control, rms, control_rms


def predict(models, pieces):
    features, offsets = frozen.pack(pieces)

    probabilities = []
    attention = []

    for model in models:
        with torch.inference_mode():
            p, a = frozen.ac15.evaluate_model(
                model,
                features,
                offsets,
                np.arange(len(pieces)),
            )

        probabilities.append(p)
        attention.append(a)

    p = np.stack(probabilities)
    a = np.stack(attention)

    require(
        np.isfinite(p).all()
        and np.isfinite(a).all(),
        "Nonfinite inference",
    )

    np.testing.assert_allclose(
        a.sum(axis=-1),
        1,
        atol=1e-5,
    )

    return p, a


def cosine(a, b):
    return float(
        np.dot(a, b)
        / max(
            np.linalg.norm(a)
            * np.linalg.norm(b),
            1e-15,
        )
    )


def select_witnesses(limit):
    w = pd.read_csv(SOURCE / "witnesses.csv")

    with np.load(
        SOURCE / "cohort.npz",
        allow_pickle=False,
    ) as z:
        cohort = pd.DataFrame({
            "ecg_id": z["ecg_id"],
            "patient_id": z["patient_id"],
        })

    require(
        cohort.patient_id.is_unique,
        "Repeated cohort patients",
    )

    w = w.merge(
        cohort,
        on="ecg_id",
        validate="many_to_one",
    )

    w = w[
        np.isfinite(w.rms_uV)
        & (w.rms_uV <= 2)
        & (w.peak_uV <= 10)
    ].copy()

    # Sample one eligible witness per patient.
    w = (
        w.sample(frac=1, random_state=SEED)
        .drop_duplicates("patient_id")
        .head(limit)
        .reset_index(drop=True)
    )

    require(len(w) > 0, "No eligible witnesses")

    return w


def summarize(rows, output):
    df = pd.DataFrame(rows)

    save_csv(
        df,
        output / "patient_results.csv",
    )

    metrics = [
        "equivalent_probability_drift",
        "control_probability_drift",
        "equivalent_attention_tv",
        "control_attention_tv",
        "equivalent_attention_cosine",
        "control_attention_cosine",
    ]

    summary = df.groupby("class")[metrics].median()

    summary.to_csv(
        output / "class_summary.csv"
    )

    rng = np.random.default_rng(SEED)
    statistics = []

    for name, group in df.groupby("class"):
        group = group.sort_values("patient_id")

        for metric in ("probability_drift", "attention_tv"):
            delta = (
                group[f"control_{metric}"]
                - group[f"equivalent_{metric}"]
            ).to_numpy()

            indices = rng.integers(
                0,
                len(delta),
                size=(DRAWS, len(delta)),
            )

            draws = np.median(
                delta[indices],
                axis=1,
            )

            statistics.append({
                "class": name,
                "metric": metric,
                "patients": len(delta),
                "median_control_minus_equivalent":
                    np.median(delta),
                "lower_95": np.quantile(draws, .025),
                "upper_95": np.quantile(draws, .975),
                "adjusted_lower": np.quantile(draws, .0025),
                "adjusted_upper": np.quantile(draws, .9975),
            })

    save_csv(
        pd.DataFrame(statistics),
        output / "paired_bootstrap.csv",
    )

    print("\n=== CLASS SUMMARY ===")
    print(summary.to_string())

    print("\n=== PAIRED BOOTSTRAP ===")
    print(pd.DataFrame(statistics).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--patients",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    limit = 2 if args.smoke else args.patients

    require(limit > 0, "Invalid patient count")

    start = perf_counter()

    models, center, scale, hashes = load_models()

    hashes["witnesses"] = sha(
        SOURCE / "witnesses.csv"
    )

    hashes["cohort"] = sha(
        SOURCE / "cohort.npz"
    )

    hashes["script"] = sha(Path(__file__))

    hashes["patients"] = limit

    fingerprint = hashlib.sha256(
        json.dumps(
            hashes,
            sort_keys=True,
        ).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('explanation_ambiguity', fingerprint)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    lock = (output / ".lock").open("a")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    if (output / "DONE.txt").exists():
        print("DONE | Existing completed run", output)
        return

    (output / "provenance.json").write_text(
        json.dumps(hashes, indent=2)
    )

    witnesses = select_witnesses(limit)

    save_csv(
        witnesses,
        output / "selected_witnesses.csv",
    )

    archives = inv.archive_index()

    rows = []

    print("\n=== X4-A | ANALYTICAL AMBIGUITY ===")
    print("Patients:", len(witnesses))
    print("Models:", len(models))
    print("Output:", output)

    for first in range(0, len(witnesses), BATCH):
        block = witnesses.iloc[first:first+BATCH]

        pieces = []
        metadata = []

        for witness in block.itertuples(index=False):
            eid = int(witness.ecg_id)

            raw, baseline = read_tensor(
                archives[eid]
            )

            equivalent, control, rms, crms = perturb(
                raw,
                baseline,
                witness,
            )

            for tensor in (
                raw,
                equivalent,
                control,
            ):
                features, _ = frozen.encode(
                    tensor,
                    baseline,
                    center,
                    scale,
                )

                pieces.append(features)

            metadata.append((
                witness,
                rms,
                crms,
            ))

        p, a = predict(models, pieces)

        p = p.mean(axis=0)
        a = a.mean(axis=0)

        for i, (w, rms, crms) in enumerate(metadata):
            j = 3*i

            for k, name in enumerate(CLASSES):
                original_p = p[j, k]
                equivalent_p = p[j+1, k]
                control_p = p[j+2, k]

                original_a = a[j, k]
                equivalent_a = a[j+1, k]
                control_a = a[j+2, k]

                rows.append({
                    "ecg_id": int(w.ecg_id),
                    "patient_id": w.patient_id,
                    "class": name,
                    "lead": w.lead,
                    "pair": w.pair,
                    "beat_index": w.beat_index,
                    "equivalent_rmse_uV": rms,
                    "control_rmse_uV": crms,
                    "original_probability": original_p,
                    "equivalent_probability": equivalent_p,
                    "control_probability": control_p,
                    "equivalent_probability_drift":
                        abs(equivalent_p-original_p),
                    "control_probability_drift":
                        abs(control_p-original_p),
                    "equivalent_attention_tv":
                        .5*np.abs(
                            equivalent_a-original_a
                        ).sum(),
                    "control_attention_tv":
                        .5*np.abs(
                            control_a-original_a
                        ).sum(),
                    "equivalent_attention_cosine":
                        cosine(original_a, equivalent_a),
                    "control_attention_cosine":
                        cosine(original_a, control_a),
                })

        save_csv(
            pd.DataFrame(rows),
            output / "patient_results.csv",
        )

        completed = first + len(block)
        elapsed = perf_counter() - start

        eta = (
            elapsed / completed
            * (len(witnesses)-completed)
        )

        print(
            f"PASS | {completed}/{len(witnesses)} "
            f"| ETA {eta/60:.2f} min",
            flush=True,
        )

    require(
        len(rows) == len(witnesses)*len(CLASSES),
        "Incomplete evaluation",
    )

    summarize(rows, output)

    (output / "DONE.txt").write_text(
        f"Patients: {len(witnesses)}\n"
        f"Rows: {len(rows)}\n"
        f"Elapsed seconds: "
        f"{perf_counter()-start:.2f}\n"
    )

    print("\nDONE | X4-A", output)


if __name__ == "__main__":
    main()
