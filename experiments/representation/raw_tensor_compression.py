"""Evaluate waveform, diagnostic and attribution preservation under TCG compression."""

import fcntl
import math
import struct
import json
import zlib
from pathlib import Path
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments.representation import ac15_hierarchical as ac
from experiments.representation import ac16_invariance as inv
from experiments.representation import compression_bitpacking as codec
from experiments.representation import unified_compression as uc
from experiments.optimization import extraction_compression as ext
from experiments.explainability import x3_combined as x3


SOURCE = Path(
    'results/physiological_transformer'
)

ROOT = Path("results/raw_tensor_compression_v1")

BITS = (32, 16, 12, 10, 8, 6, 4)
SHAPLEY_BITS = (32, 8, 6, 4)

SEEDS = (42, 43, 44, 45, 46)
NAME = "H_physiological"
SAMPLE = 128

# Limit memory and GPU contention with ongoing SSL training.
DEVICE = torch.device("cpu")
ac.DEVICE = DEVICE
x3.DEVICE = DEVICE
x3.BATCH = 512

torch.set_num_threads(2)


def raw_parameters(raw, baseline):
    """Construct the 31-field representation."""

    return np.concatenate(
        [
            raw.reshape(*baseline.shape, 30),
            baseline[..., None],
        ],
        axis=-1,
    )


def restore_parameters(values):
    """Recover the original tensor and baseline layout."""

    return (
        values[..., :30].reshape(
            *values.shape[:2], 10, 3
        ),
        values[..., 30],
    )


def encode(values, bits):
    """Pack affine-quantized physical parameters."""

    leads, beats, fields = values.shape

    header = struct.pack(
        "<HIBB", leads, beats, fields, bits
    )

    # Retain field-specific physical ranges.
    flat = values.reshape(-1, fields)

    lower = flat.min(axis=0).astype("<f8")
    upper = flat.max(axis=0).astype("<f8")

    limit = (1 << bits) - 1

    step = (upper - lower) / limit
    step[step == 0] = 1.0

    codes = np.clip(
        np.rint((values - lower) / step),
        0,
        limit,
    ).astype(np.uint16)

    return (
        header
        + lower.tobytes()
        + step.astype("<f8").tobytes()
        + codec.pack(codes, bits)
    )


def decode(packet):
    """Decode a self-contained raw tensor packet."""

    size = struct.calcsize("<HIBB")

    leads, beats, fields, bits = struct.unpack(
        "<HIBB", packet[:size]
    )

    lower = np.frombuffer(
        packet,
        dtype="<f8",
        count=fields,
        offset=size,
    )

    step = np.frombuffer(
        packet,
        dtype="<f8",
        count=fields,
        offset=size + fields * 8,
    )

    start = size + fields * 16

    codes = codec.unpack(
        packet[start:],
        leads * beats * fields,
        bits,
    )

    restored = (
        codes.reshape(leads, beats, fields)
        .astype(np.float64)
        * step
        + lower
    )

    return restored


def reconstruct(raw, baseline):
    """Decode fitted ECG windows in physical voltage units."""

    return (
        np.asarray(ac.geo.decode(raw), dtype=np.float64)
        + baseline[..., None]
    )


def verify_waveform(raw, baseline):
    """Verify the vectorized decoder against the original solver."""

    # Convert component ordering to the original solver ordering.
    p = (
        raw[0, 0]
        .reshape(5, 2, 3)
        .transpose(0, 2, 1)
        .reshape(30)
    )

    p = np.concatenate(
        [p, [baseline[0, 0]]]
    )

    expected = ext.waveform(p)
    actual = reconstruct(raw, baseline)[0, 0]

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-6,
        rtol=1e-6,
    )


def read_tensor(path):
    """Load an original twelve-lead tensor archive."""

    with np.load(path, allow_pickle=False) as z:
        raw = z["tensor"].astype(np.float64)
        raw = raw.transpose(0, 3, 1, 2)

        baseline = z["baseline_mV"].astype(
            np.float64
        )

    assert raw.ndim == 4
    assert raw.shape[0] == 12
    assert raw.shape[2:] == (10, 3)
    assert baseline.shape == raw.shape[:2]
    assert np.isfinite(raw).all()
    assert np.isfinite(baseline).all()

    return raw, baseline


def shapley_weights():
    """Construct exact twelve-lead Shapley coefficients."""

    leads = 12

    indices = np.arange(
        1 << leads, dtype=np.int64
    )

    bits = (
        (
            indices[:, None]
            >> np.arange(leads)
        ) & 1
    ).astype(bool)

    cardinality = bits.sum(axis=1)

    weights = np.zeros(
        (leads, len(indices)),
        dtype=np.float64,
    )

    for lead in range(leads):
        absent = indices[~bits[:, lead]]
        present = absent | (1 << lead)

        counts = cardinality[absent]

        w = np.array([
            1.0 / (
                leads * math.comb(leads - 1, int(k))
            )
            for k in counts
        ])

        weights[lead, absent] = -w
        weights[lead, present] = w

    np.testing.assert_allclose(
        weights.sum(axis=1),
        0,
        atol=1e-12,
    )

    return bits, weights


def shapley(model, original, donor, masks, weights):
    """Evaluate exact signed lead attributions."""

    results = []

    for start in range(0, len(original), 8):
        end = start + 8

        coalition = x3.coalitions(
            model,
            original[start:end],
            donor[start:end],
            masks,
        ).astype(np.float64)

        phi = np.einsum(
            "lm,nmc->ncl",
            weights,
            coalition,
        )

        np.testing.assert_allclose(
            phi.sum(axis=-1),
            coalition[:, -1] - coalition[:, 0],
            atol=2e-7,
            rtol=1e-6,
        )

        results.append(phi)

    return np.concatenate(results)


def main():
    """Run raw compression and exact explanation benchmarks."""

    start = perf_counter()

    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / ".lock").open("a")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    out = Path("results/raw_tensor_compression")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Results already exist: {out}")

    out.mkdir()

    print("=== C2 / X4-B RAW TENSOR COMPRESSION ===")
    print("Device:", DEVICE)
    print("Output:", out)

    codec.verify_codec()

    # Load frozen model references and cohort identifiers.
    with np.load(SOURCE / f"{NAME}_ensemble.npz") as z:
        ids = z["ecg_id"]
        patients = z["patient_id"]
        y = z["actual"]
        eligible = z["eligible"].astype(bool)
        classes = z["classes"]
        reference = z["seed_probabilities"]
        seeds = z["seeds"]

    assert tuple(seeds) == SEEDS
    assert len(np.unique(ids)) == len(ids)

    with np.load(SOURCE / "beat_features.npz") as z:
        all_ids = z["ecg_id"]
        old_offsets = z["offsets"]
        cache = z["features"]
        center = z["center"]
        scale = z["scale"]

    assert np.all(scale > 0)

    lookup = {
        int(k): i
        for i, k in enumerate(all_ids)
    }

    positions = np.array([
        lookup[int(k)] for k in ids
    ])

    lengths = (
        old_offsets[positions + 1]
        - old_offsets[positions]
    )

    offsets = np.r_[
        0,
        np.cumsum(lengths)
    ].astype(np.int64)

    archives = inv.archive_index()

    assert all(
        int(k) in archives for k in ids
    )

    # Select non-validation donor ECGs without diagnostic labels.
    rng = np.random.default_rng(42)

    nonvalidation = np.flatnonzero(
        ~np.isin(all_ids, ids)
    )

    donor_indices = rng.choice(
        nonvalidation,
        size=64,
        replace=False,
    )

    donor_blocks = [
        cache[
            old_offsets[i]:old_offsets[i + 1]
        ].copy()
        for i in donor_indices
    ]

    donor_offsets = np.r_[
        0,
        np.cumsum(list(map(len, donor_blocks)))
    ].astype(np.int64)

    donor_features = np.concatenate(donor_blocks)

    # Select one recording from each sampled patient.
    chosen_patients = rng.choice(
        np.unique(patients),
        size=min(SAMPLE, len(np.unique(patients))),
        replace=False,
    )

    sample_idx = np.sort(np.array([
        rng.choice(np.flatnonzero(patients == p))
        for p in chosen_patients
    ]))

    donor_assignment = rng.integers(
        0,
        len(donor_indices),
        size=len(sample_idx),
    )

    np.savez_compressed(
        out / "cohort.npz",
        ecg_id=ids,
        patient_id=patients,
        sample_idx=sample_idx,
        donor_ecg_id=all_ids[donor_indices],
        donor_assignment=donor_assignment,
        classes=classes,
    )

    # Store each precision on disk to constrain memory usage.
    arrays = {
        b: np.lib.format.open_memmap(
            out / f"features_{b}bit.npy",
            mode="w+",
            dtype=np.float32,
            shape=(int(offsets[-1]), 12, 40),
        )
        for b in BITS
    }

    rows = []
    maximum_disagreement = 0.0

    print("\n=== C2 WAVEFORM AND CODEC FIDELITY ===")

    for j, ecg in enumerate(ids):
        raw, baseline = read_tensor(
            archives[int(ecg)]
        )

        assert raw.shape[1] == lengths[j]

        if j < 5:
            verify_waveform(raw, baseline)

        original = raw_parameters(raw, baseline)
        waveform = reconstruct(raw, baseline)

        a, b = offsets[j:j + 2]

        old_a = old_offsets[positions[j]]
        old_b = old_offsets[positions[j] + 1]

        for precision in BITS:
            if precision == 32:
                values = original
                packed_bytes = original.size * 4
                entropy_bytes = packed_bytes
                encoding_ms = 0.0
                decoding_ms = 0.0
            else:
                t0 = perf_counter()

                packet = encode(original, precision)

                t1 = perf_counter()

                values = decode(packet)

                t2 = perf_counter()

                compressed = zlib.compress(
                    packet, level=6
                )

                assert (
                    zlib.decompress(compressed)
                    == packet
                )

                packed_bytes = len(packet)
                entropy_bytes = len(compressed)

                encoding_ms = 1000 * (t1 - t0)
                decoding_ms = 1000 * (t2 - t1)

            tensor, base = restore_parameters(values)

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Nonfinite parameters: {ecg}"
                )

            if np.any(tensor[..., 2] <= 0):
                raise ValueError(
                    f"Invalid component spread: {ecg}"
                )

            restored = reconstruct(tensor, base)

            delta = restored - waveform

            encoded = ac.encode_beats(
                tensor, base
            )

            normalized = np.clip(
                (encoded - center) / scale,
                -10,
                10,
            ).astype(np.float32)

            assert np.isfinite(normalized).all()

            if precision == 32:
                error = float(
                    np.max(np.abs(
                        normalized - cache[old_a:old_b]
                    ))
                )

                maximum_disagreement = max(
                    maximum_disagreement, error
                )

                if error > 2e-4:
                    raise RuntimeError(
                        f"AC15 feature mismatch: {ecg}, {error}"
                    )

            arrays[precision][a:b] = normalized

            rows.append({
                "ecg_id": int(ecg),
                "patient_id": patients[j],
                "bits": precision,
                "original_bytes": original.size * 4,
                "packed_bytes": packed_bytes,
                "entropy_bytes": entropy_bytes,
                "rmse_uV": 1000 * np.sqrt(
                    np.mean(delta ** 2)
                ),
                "max_error_uV": (
                    1000 * np.max(np.abs(delta))
                ),
                "PRD_pct": 100 * np.sqrt(
                    np.sum(delta ** 2)
                    / max(np.sum(waveform ** 2), 1e-20)
                ),
                "encoding_ms": encoding_ms,
                "decoding_ms": decoding_ms,
            })

        if (j + 1) % 250 == 0:
            print(
                f"Reconstructed {j + 1}/{len(ids)}"
                f" | {(perf_counter()-start)/60:.2f} min"
            )

    del cache

    for array in arrays.values():
        array.flush()

    data = pd.DataFrame(rows)

    data.to_csv(
        out / "waveform_results.csv",
        index=False,
    )

    summary = []

    for precision, group in data.groupby("bits"):
        summary.append({
            "bits": precision,
            "packed_ratio": (
                group.original_bytes.sum()
                / group.packed_bytes.sum()
            ),
            "entropy_ratio": (
                group.original_bytes.sum()
                / group.entropy_bytes.sum()
            ),
            "median_rmse_uV": group.rmse_uV.median(),
            "p95_rmse_uV": group.rmse_uV.quantile(.95),
            "maximum_rmse_uV": group.rmse_uV.max(),
            "median_PRD_pct": group.PRD_pct.median(),
            "median_encoding_ms": group.encoding_ms.median(),
            "median_decoding_ms": group.decoding_ms.median(),
        })

    summary = pd.DataFrame(summary)

    summary.to_csv(
        out / "waveform_summary.csv",
        index=False,
    )

    print("PASS | Original decoder agreement")
    print("PASS | Original feature reproduction")
    print("Maximum disagreement:", maximum_disagreement)

    print("\n=== WAVEFORM SUMMARY ===")
    print(summary.round(6).to_string(index=False))

    print("\n=== FROZEN CLASSIFICATION AND X4-B ===")

    masks, weights = shapley_weights()

    predictions = {b: [] for b in BITS}
    attributions = {b: [] for b in SHAPLEY_BITS}

    for seed_index, seed in enumerate(SEEDS):
        model = x3.model_for(SOURCE, seed)

        with torch.inference_mode():
            # Hold every reference donor fixed across precision levels.
            hidden_donor, _, _ = x3.extract(
                model,
                donor_features,
                donor_offsets,
                np.arange(len(donor_indices)),
            )

            donors = hidden_donor[donor_assignment]

            for precision in BITS:
                hidden, p, attention = x3.extract(
                    model,
                    arrays[precision],
                    offsets,
                    np.arange(len(ids)),
                )

                if precision == 32:
                    np.testing.assert_allclose(
                        p,
                        reference[seed_index],
                        atol=2e-4,
                        rtol=0,
                    )

                predictions[precision].append(p)

                if precision in SHAPLEY_BITS:
                    original = hidden[sample_idx]

                    # Verify the cached spatial inference interface.
                    tail_p, _ = x3.tail(
                        model,
                        torch.as_tensor(
                            original,
                            device=DEVICE,
                        ),
                    )

                    np.testing.assert_allclose(
                        tail_p.cpu().numpy(),
                        p[sample_idx],
                        atol=2e-4,
                        rtol=0,
                    )

                    phi = shapley(
                        model,
                        original,
                        donors,
                        masks,
                        weights,
                    )

                    attributions[precision].append(phi)

                print(
                    f"SAVED | seed {seed} | "
                    f"{precision} bits | "
                    f"{(perf_counter()-start)/60:.2f} min"
                )

        del model

    baseline_p = np.mean(
        predictions[32],
        axis=0,
        dtype=np.float64,
    )

    classification = []

    for precision in BITS:
        p = np.mean(
            predictions[precision],
            axis=0,
            dtype=np.float64,
        )

        table = uc.metrics(
            y, eligible, p, classes
        )

        table["bits"] = precision
        classification.append(table)

        np.savez_compressed(
            out / f"predictions_{precision}bit.npz",
            ecg_id=ids,
            patient_id=patients,
            actual=y,
            eligible=eligible,
            classes=classes,
            probabilities=p,
            seed_probabilities=np.stack(
                predictions[precision]
            ),
        )

        changed = (
            (p >= .5) != (baseline_p >= .5)
        ) & eligible

        print(
            precision,
            "bits | decision flips:",
            int(changed.sum()),
            "| mean probability delta:",
            np.abs(p-baseline_p)[eligible].mean(),
        )

    classification = pd.concat(classification)

    classification.to_csv(
        out / "classification_results.csv",
        index=False,
    )

    print("\n=== MACRO CLASSIFICATION ===")
    print(
        classification[
            classification["class"] == "MACRO"
        ].round(6).to_string(index=False)
    )

    # Average exact Shapley values across the frozen ensemble.
    phi0 = np.mean(
        attributions[32],
        axis=0,
    )

    explanation_rows = []

    for precision in SHAPLEY_BITS:
        phi = np.mean(
            attributions[precision],
            axis=0,
        )

        np.savez_compressed(
            out / f"shapley_{precision}bit.npz",
            ecg_id=ids[sample_idx],
            patient_id=patients[sample_idx],
            classes=classes,
            shapley=phi,
            seed_shapley=np.stack(
                attributions[precision]
            ),
        )

        for c, label in enumerate(classes):
            use = eligible[sample_idx, c]

            a = phi0[use, c]
            b = phi[use, c]

            numerator = np.abs(a-b).sum(axis=-1)
            denominator = np.abs(a).sum(axis=-1)

            similarity = (
                (a*b).sum(axis=-1)
                / np.maximum(
                    np.linalg.norm(a, axis=-1)
                    * np.linalg.norm(b, axis=-1),
                    1e-12,
                )
            )

            explanation_rows.append({
                "bits": precision,
                "class": str(label),
                "ECGs": len(a),
                "mean_absolute_attribution_delta": (
                    np.abs(a-b).mean()
                ),
                "relative_L1_delta": (
                    numerator.sum()
                    / max(denominator.sum(), 1e-12)
                ),
                "mean_cosine_similarity": (
                    similarity.mean()
                ),
                "top_lead_agreement_pct": 100 * (
                    np.abs(a).argmax(axis=-1)
                    == np.abs(b).argmax(axis=-1)
                ).mean(),
            })

    explanation = pd.DataFrame(explanation_rows)

    explanation.to_csv(
        out / "explanation_results.csv",
        index=False,
    )

    print("\n=== EXACT SHAPLEY PRESERVATION ===")
    print(explanation.round(6).to_string(index=False))

    elapsed = perf_counter() - start

    (out / "DONE.txt").write_text(
        f"ECGs: {len(ids)}\n"
        f"Explanation patients: {len(sample_idx)}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print("\nPASS | Exact coalition completeness")
    print("PASS | Frozen prediction reproduction")
    print("Original models and archives unchanged.")
    print(f"Elapsed: {elapsed/60:.2f} minutes")
    print("DONE |", out)


if __name__ == "__main__":
    main()
