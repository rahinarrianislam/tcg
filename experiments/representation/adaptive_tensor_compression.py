"""Evaluate sensitivity-guided compression of TCG parameters."""

import fcntl
import struct
import zlib

from pathlib import Path
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments.representation import raw_tensor_compression as r

ROOT = Path("results/adaptive_tensor_compression_v1")
C2 = Path('results/raw_tensor_compression')

FIELDS = 31
CALIBRATION = 256
BUDGETS = (8, 10)
MIN_BITS = 4
MAX_BITS = 16
SEED = 57

torch.set_num_threads(2)


def allocate(scores, budget):
    """Allocate integer precision under a fixed total bit budget."""

    scores = np.maximum(np.asarray(scores, dtype=float), 0)

    bits = np.full(FIELDS, MIN_BITS, dtype=int)

    # Assign each additional bit where it most reduces predicted distortion.
    for _ in range(FIELDS * (budget - MIN_BITS)):
        current = scores / (2.0 ** bits - 1) ** 2
        improved = scores / (2.0 ** (bits + 1) - 1) ** 2

        gain = current - improved
        gain[bits >= MAX_BITS] = -np.inf

        bits[np.argmax(gain)] += 1

    assert bits.sum() == FIELDS * budget

    return bits


def encode(values, widths):
    """Serialize mixed-precision physical parameters."""

    leads, beats, fields = values.shape

    flat = values.reshape(-1, fields)

    lower = flat.min(axis=0).astype("<f8")
    upper = flat.max(axis=0).astype("<f8")

    widths = np.asarray(widths, dtype=np.uint8)
    limits = 2.0 ** widths.astype(float) - 1

    step = (upper - lower) / limits
    step[step == 0] = 1.0

    codes = np.clip(
        np.rint((flat - lower) / step),
        0, limits
    ).astype(np.uint16)

    # Store one contiguous bitstream without per-field byte padding.
    pieces = []

    for field, width in enumerate(widths):
        shifts = np.arange(int(width), dtype=np.uint16)

        binary = (
            (codes[:, field, None] >> shifts) & 1
        ).astype(np.uint8)

        pieces.append(binary.ravel())

    payload = np.packbits(
        np.concatenate(pieces),
        bitorder="little",
    ).tobytes()

    return (
        struct.pack("<HIB", leads, beats, fields)
        + widths.tobytes()
        + lower.tobytes()
        + step.astype("<f8").tobytes()
        + payload
    )


def decode(packet):
    """Recover mixed-precision parameters from a standalone packet."""

    size = struct.calcsize("<HIB")
    leads, beats, fields = struct.unpack(
        "<HIB", packet[:size]
    )

    widths = np.frombuffer(
        packet, dtype=np.uint8,
        count=fields, offset=size,
    )

    lower = np.frombuffer(
        packet, dtype="<f8",
        count=fields, offset=size + fields,
    )

    step = np.frombuffer(
        packet, dtype="<f8",
        count=fields, offset=size + fields * 9,
    )

    count = leads * beats
    start = size + fields * 17

    binary = np.unpackbits(
        np.frombuffer(packet[start:], dtype=np.uint8),
        bitorder="little",
    )

    values = np.empty((count, fields), dtype=float)
    position = 0

    # Reconstruct each field using its independently stored precision.
    for field, width in enumerate(widths):
        width = int(width)
        end = position + count * width

        codes = (
            binary[position:end].reshape(count, width)
            .astype(np.uint32)
            @ (1 << np.arange(width, dtype=np.uint32))
        )

        values[:, field] = codes * step[field] + lower[field]
        position = end

    assert position <= len(binary)
    assert len(binary) - position < 8

    return values.reshape(leads, beats, fields)


def verify_codec():
    """Verify equal-budget serialization and uniform codec agreement."""

    rng = np.random.default_rng(SEED)
    values = rng.normal(size=(12, 7, FIELDS))

    for budget in BUDGETS:
        uniform = np.full(FIELDS, budget)
        adaptive = allocate(rng.uniform(size=FIELDS), budget)

        a = encode(values, uniform)
        b = encode(values, adaptive)

        assert len(a) == len(b)

        np.testing.assert_allclose(
            decode(a),
            r.decode(r.encode(values, budget)),
            atol=1e-12,
            rtol=0,
        )

        assert np.isfinite(decode(b)).all()

    print("PASS | Mixed-precision codec")
    print("PASS | Identical packed sizes at equal budgets")
    print("PASS | Original uniform codec agreement")


def features(values, center, scale):
    """Reproduce the frozen Transformer's normalized input."""

    raw, baseline = r.restore_parameters(values)

    assert np.all(raw[..., 2] > 0)

    return np.clip(
        (r.ac.encode_beats(raw, baseline) - center) / scale,
        -10, 10,
    ).astype(np.float32)


def waveform(values):
    """Reconstruct physical ECG voltage from parameters."""

    return r.reconstruct(*r.restore_parameters(values))


def quantize_field(values, field):
    """Apply an isolated eight-bit perturbation to one field."""

    result = values.copy()

    column = values[..., field]
    lower, upper = column.min(), column.max()

    step = (upper - lower) / 255

    if step > 0:
        result[..., field] = (
            np.rint((column - lower) / step)
            * step + lower
        )

    return result


def assemble(blocks):
    """Concatenate variable-length ECG feature blocks."""

    offsets = np.r_[0, np.cumsum(list(map(len, blocks)))]

    return np.concatenate(blocks), offsets


def load_values(ids, archives):
    """Read physical parameters without modifying tensor archives."""

    return [
        r.raw_parameters(*r.read_tensor(archives[int(i)]))
        for i in ids
    ]


def proxy(model, hidden, donors):
    """Estimate explanation sensitivity using fixed lead replacements."""

    # Compare the full prediction with each leave-one-lead-out prediction.
    masks = np.vstack([
        np.ones((1, 12), dtype=bool),
        ~np.eye(12, dtype=bool),
    ])

    p = r.x3.coalitions(model, hidden, donors, masks)

    return p[:, 0:1, :] - p[:, 1:, :]


def calibrate(values, donor_values, center, scale):
    """Estimate field-specific distortion on development patients."""

    baseline, offsets = assemble([
        features(v, center, scale) for v in values
    ])

    donor_features, donor_offsets = assemble([
        features(v, center, scale) for v in donor_values
    ])

    reference_waveforms = [waveform(v) for v in values]

    waveform_scores = np.zeros(FIELDS)
    diagnostic_scores = np.zeros(FIELDS)
    explanation_scores = np.zeros(FIELDS)

    rng = np.random.default_rng(SEED)

    assignment = rng.integers(
        0, len(donor_values), size=len(values)
    )

    # Cache one isolated quantization perturbation per parameter field.
    perturbed_features = []

    for field in range(FIELDS):
        blocks = []
        errors = []

        for original, reference in zip(
            values, reference_waveforms
        ):
            changed = quantize_field(original, field)

            blocks.append(features(changed, center, scale))

            errors.append(
                np.mean((waveform(changed) - reference) ** 2)
            )

        changed_features, changed_offsets = assemble(blocks)

        np.testing.assert_array_equal(offsets, changed_offsets)

        perturbed_features.append(changed_features)
        waveform_scores[field] = np.mean(errors)

        print(f"CALIBRATION | waveform field {field + 1}/{FIELDS}")

    # Estimate prediction and explanation sensitivity across frozen seeds.
    for seed in r.SEEDS:
        model = r.x3.model_for(r.SOURCE, seed)

        with torch.inference_mode():
            donor_hidden, _, _ = r.x3.extract(
                model,
                donor_features,
                donor_offsets,
                np.arange(len(donor_values)),
            )

            donors = donor_hidden[assignment]

            hidden, p0, _ = r.x3.extract(
                model, baseline, offsets,
                np.arange(len(values)),
            )

            e0 = proxy(model, hidden, donors)

            for field, changed in enumerate(perturbed_features):
                h, p, _ = r.x3.extract(
                    model, changed, offsets,
                    np.arange(len(values)),
                )

                e = proxy(model, h, donors)

                diagnostic_scores[field] += np.mean((p - p0) ** 2)
                explanation_scores[field] += np.mean((e - e0) ** 2)

            print("CALIBRATION | completed seed", seed)

        del model

    diagnostic_scores /= len(r.SEEDS)
    explanation_scores /= len(r.SEEDS)

    # Normalize objectives so their differing physical units do not dominate.
    score = np.stack([
        waveform_scores,
        diagnostic_scores,
        explanation_scores,
    ])

    normalized = score / np.maximum(
        score.sum(axis=1, keepdims=True), 1e-30
    )

    assert np.isfinite(normalized).all()

    return score, normalized


def main():
    """Evaluate frozen models at matched mixed-precision budgets."""

    started = perf_counter()

    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / ".lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    out = Path("results/adaptive_tensor_compression")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Results already exist: {out}")
    out.mkdir()

    print("=== C3 ADAPTIVE TCG COMPRESSION ===")
    print("Output:", out)

    verify_codec()

    archives = r.inv.archive_index()

    metadata = pd.read_csv(
        "ptb-xl/1.0.3/ptbxl_database.csv"
    ).set_index("ecg_id")

    with np.load(r.SOURCE / "beat_features.npz") as z:
        center = z["center"]
        scale = z["scale"]
        all_ids = z["ecg_id"]

    with np.load(C2 / "predictions_32bit.npz") as z:
        ids = z["ecg_id"]
        patients = z["patient_id"]
        y = z["actual"]
        eligible = z["eligible"].astype(bool)
        classes = z["classes"]
        p0 = z["probabilities"]
        seed_reference = z["seed_probabilities"]

    with np.load(C2 / "cohort.npz") as z:
        np.testing.assert_array_equal(z["ecg_id"], ids)
        sample = z["sample_idx"]
        donor_ids = z["donor_ecg_id"]
        assignment = z["donor_assignment"]

    with np.load(C2 / "shapley_32bit.npz") as z:
        np.testing.assert_array_equal(z["ecg_id"], ids[sample])
        phi0 = z["shapley"]

    # Isolate calibration patients from stopping and validation patients.
    development = metadata.loc[all_ids].copy()

    development = development[
        development.strat_fold.between(1, 7)
        & ~development.patient_id.isin(patients)
    ]

    development = development.sample(
        frac=1, random_state=SEED
    ).drop_duplicates("patient_id")

    calibration_ids = development.index[:CALIBRATION].to_numpy()

    calibration_donors = development.index[
        CALIBRATION:CALIBRATION + 64
    ].to_numpy()

    assert len(calibration_ids) == CALIBRATION
    assert len(calibration_donors) == 64
    assert not np.intersect1d(calibration_ids, ids).size

    assert set(metadata.loc[calibration_ids].patient_id).isdisjoint(
        metadata.loc[calibration_donors].patient_id
    )

    print("PASS | Development-only calibration")
    print("Calibration patients:", len(calibration_ids))

    values = load_values(calibration_ids, archives)
    donors = load_values(calibration_donors, archives)

    score, normalized = calibrate(values, donors, center, scale)

    pd.DataFrame({
        "field": np.arange(FIELDS),
        "waveform": score[0],
        "diagnostic": score[1],
        "explanation_proxy": score[2],
    }).to_csv(out / "calibration_scores.csv", index=False)

    del values, donors

    # Lock all allocation policies before evaluating validation ECGs.
    allocations = {}

    for budget in BUDGETS:
        allocations[f"uniform_{budget}"] = np.full(FIELDS, budget)
        allocations[f"waveform_{budget}"] = allocate(
            normalized[0], budget
        )
        allocations[f"diagnostic_{budget}"] = allocate(
            normalized[1], budget
        )
        allocations[f"joint_{budget}"] = allocate(
            normalized.mean(axis=0), budget
        )

    pd.DataFrame(allocations).to_csv(
        out / "locked_allocations.csv", index_label="field"
    )

    print("\n=== LOCKED BIT ALLOCATIONS ===")
    print(pd.DataFrame(allocations).T.to_string())

    # Reuse the exact C2 explanation donors and patient subset.
    donor_features, donor_offsets = assemble([
        features(v, center, scale)
        for v in load_values(donor_ids, archives)
    ])

    masks, weights = r.shapley_weights()

    waveform_rows = []
    predictions = []
    explanation_rows = []

    for name, widths in allocations.items():
        print(f"\n=== VALIDATION | {name} ===")

        blocks = []

        for j, ecg in enumerate(ids):
            original = r.raw_parameters(
                *r.read_tensor(archives[int(ecg)])
            )

            reference = waveform(original)

            packet = encode(original, widths)
            restored = decode(packet)

            entropy = zlib.compress(packet, level=6)
            assert zlib.decompress(entropy) == packet

            delta = waveform(restored) - reference

            blocks.append(features(restored, center, scale))

            waveform_rows.append({
                "variant": name,
                "ecg_id": int(ecg),
                "patient_id": patients[j],
                "average_bits": widths.mean(),
                "original_bytes": original.size * 4,
                "packed_bytes": len(packet),
                "entropy_bytes": len(entropy),
                "rmse_uV": 1000 * np.sqrt(np.mean(delta ** 2)),
                "PRD_pct": 100 * np.sqrt(
                    np.sum(delta ** 2)
                    / max(np.sum(reference ** 2), 1e-20)
                ),
            })

            if (j + 1) % 500 == 0:
                print(f"Encoded {j + 1}/{len(ids)}")

        x, offsets = assemble(blocks)
        del blocks

        probabilities = []
        attributions = []

        for seed in r.SEEDS:
            model = r.x3.model_for(r.SOURCE, seed)

            with torch.inference_mode():
                donor_hidden, _, _ = r.x3.extract(
                    model, donor_features, donor_offsets,
                    np.arange(len(donor_ids)),
                )

                hidden, p, _ = r.x3.extract(
                    model, x, offsets, np.arange(len(ids))
                )

                phi = r.shapley(
                    model,
                    hidden[sample],
                    donor_hidden[assignment],
                    masks,
                    weights,
                )

                probabilities.append(p)
                attributions.append(phi)

            del model

            print("EVALUATED |", name, "| seed", seed)

        del x

        p = np.mean(probabilities, axis=0, dtype=np.float64)
        phi = np.mean(attributions, axis=0)

        # Verify that new uniform controls reproduce the previous benchmark.
        if name.startswith("uniform_"):
            budget = int(name.split("_")[-1])

            with np.load(C2 / f"predictions_{budget}bit.npz") as z:
                np.testing.assert_array_equal(z["ecg_id"], ids)

                np.testing.assert_allclose(
                    p, z["probabilities"], atol=2e-4, rtol=0
                )

            if budget == 8:
                with np.load(C2 / "shapley_8bit.npz") as z:
                    np.testing.assert_allclose(
                        phi, z["shapley"], atol=2e-4, rtol=0
                    )

            print("PASS | Original uniform control reproduced")

        np.savez_compressed(
            out / f"{name}.npz",
            ecg_id=ids,
            patient_id=patients,
            actual=y,
            eligible=eligible,
            classes=classes,
            probabilities=p,
            seed_probabilities=np.stack(probabilities),
            explanation_indices=sample,
            shapley=phi,
            seed_shapley=np.stack(attributions),
        )

        table = r.uc.metrics(y, eligible, p, classes)
        table["variant"] = name

        predictions.append(table)

        for c, label in enumerate(classes):
            use = eligible[sample, c]

            a = phi0[use, c]
            b = phi[use, c]

            cosine = (a * b).sum(axis=-1) / np.maximum(
                np.linalg.norm(a, axis=-1)
                * np.linalg.norm(b, axis=-1),
                1e-12,
            )

            explanation_rows.append({
                "variant": name,
                "class": str(label),
                "cosine": cosine.mean(),
                "relative_L1": (
                    np.abs(a - b).sum()
                    / max(np.abs(a).sum(), 1e-12)
                ),
                "top_lead_agreement": np.mean(
                    np.abs(a).argmax(axis=-1)
                    == np.abs(b).argmax(axis=-1)
                ),
            })

        flips = (
            ((p >= .5) != (p0 >= .5)) & eligible
        ).sum()

        print("Decision flips:", flips)

        pd.DataFrame(waveform_rows).to_csv(
            out / "waveforms.csv", index=False
        )

        pd.concat(predictions).to_csv(
            out / "classification.csv", index=False
        )

        pd.DataFrame(explanation_rows).to_csv(
            out / "explanations.csv", index=False
        )

    data = pd.DataFrame(waveform_rows)

    # Compare all policies using actual serialized payload sizes.
    summary = []

    for name, group in data.groupby("variant"):
        summary.append({
            "variant": name,
            "compression": (
                group.original_bytes.sum() / group.packed_bytes.sum()
            ),
            "entropy_compression": (
                group.original_bytes.sum() / group.entropy_bytes.sum()
            ),
            "median_rmse_uV": group.rmse_uV.median(),
            "p95_rmse_uV": group.rmse_uV.quantile(.95),
            "median_PRD_pct": group.PRD_pct.median(),
        })

    summary = pd.DataFrame(summary)

    classification = pd.concat(predictions)
    macro = classification[classification["class"] == "MACRO"]

    explanation = pd.DataFrame(explanation_rows)

    combined = summary.merge(
        macro[["variant", "AUROC", "AP", "F1"]],
        on="variant",
    ).merge(
        explanation.groupby("variant")[
            ["cosine", "relative_L1", "top_lead_agreement"]
        ].mean().reset_index(),
        on="variant",
    )

    combined.to_csv(out / "joint_summary.csv", index=False)

    print("\n=== JOINT RATE-DISTORTION RESULTS ===")
    print(combined.round(6).to_string(index=False))

    elapsed = (perf_counter() - started) / 60

    (out / "DONE.txt").write_text(
        f"Validation ECGs: {len(ids)}\n"
        f"Calibration patients: {len(calibration_ids)}\n"
        f"Configurations: {len(allocations)}\n"
        f"Elapsed minutes: {elapsed:.3f}\n"
    )

    print("Original models and archives unchanged.")
    print(f"Elapsed: {elapsed:.2f} minutes")
    print("DONE |", out)


if __name__ == "__main__":
    main()
