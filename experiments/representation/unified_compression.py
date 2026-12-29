"""Evaluate compressed inputs in the unified TCG Transformer."""

from pathlib import Path
from datetime import datetime
from time import perf_counter
import fcntl
import json
import os

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)

from experiments.representation import ac15_hierarchical as ac15


# Use the previously trained physiological Transformer.
SOURCE = Path(
    'results/physiological_transformer'
)

ROOT = Path("results/unified_compression_v1")
MODEL = "H_physiological"

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

BATCH = 32
BITS = (16, 12, 10, 8, 6, 4)


class UnifiedTCG(torch.nn.Module):
    """Expose the frozen physiological Transformer through one interface."""

    def __init__(self, checkpoint):
        super().__init__()

        self.encoder = ac15.HierarchicalTransformer(MODEL)

        # Load only the locally generated model weights.
        saved = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
        )

        state = saved.get("state_dict", saved)
        self.encoder.load_state_dict(state, strict=True)

    def forward(self, x, valid):
        logits, attention = self.encoder(x, valid)

        return {
            "probabilities": torch.sigmoid(logits),
            "attention": attention,
        }


def compress(x, bits):
    """Simulate signed quantization with recording-specific scales."""

    if bits == 32:
        return x.copy(), 0.0

    if bits == 16:
        restored = x.astype(np.float16).astype(np.float32)
        return restored, 0.0

    # Estimate scales independently within each ECG and field.
    # No validation-population statistics are fitted.
    limit = (1 << (bits - 1)) - 1

    maximum = np.max(
        np.abs(x),
        axis=(0, 1),
        keepdims=True,
    )

    scale = np.maximum(maximum / limit, 1e-12)

    quantized = np.clip(
        np.rint(x / scale),
        -limit,
        limit,
    )

    restored = (quantized * scale).astype(np.float32)

    # Account for one float32 scale per input field.
    metadata_bits = scale.size * 32

    return restored, metadata_bits


def make_batch(recordings):
    """Pad variable-length beat sequences and construct valid masks."""

    size = len(recordings)
    longest = max(len(x) for x in recordings)

    batch = np.zeros(
        (size, longest, 12, 40),
        dtype=np.float32,
    )

    valid = np.zeros(
        (size, longest),
        dtype=bool,
    )

    for i, x in enumerate(recordings):
        batch[i, :len(x)] = x
        valid[i, :len(x)] = True

    return (
        torch.from_numpy(batch).to(DEVICE),
        torch.from_numpy(valid).to(DEVICE),
    )


@torch.inference_mode()
def predict(model, recordings):
    """Run frozen Transformer inference on compressed beat sequences."""

    probabilities = []
    attentions = []

    for start in range(0, len(recordings), BATCH):
        x, valid = make_batch(
            recordings[start:start + BATCH]
        )

        output = model(x, valid)

        probabilities.append(
            output["probabilities"].cpu().numpy()
        )

        attentions.append(
            output["attention"].cpu().numpy()
        )

    return (
        np.concatenate(probabilities),
        np.concatenate(attentions),
    )


def metrics(y, mask, probabilities, classes):
    """Compute class-specific and macro diagnostic metrics."""

    rows = []

    for c, label in enumerate(classes):
        use = mask[:, c]

        target = y[use, c]
        score = probabilities[use, c]

        if np.unique(target).size != 2:
            raise ValueError(f"Invalid eligible labels: {label}")

        decision = score >= 0.5

        rows.append({
            "class": str(label),
            "AUROC": roc_auc_score(target, score),
            "AP": average_precision_score(target, score),
            "F1": f1_score(
                target,
                decision,
                zero_division=0,
            ),
            "Brier": np.mean((target - score) ** 2),
            "recall": decision[target == 1].mean(),
        })

    table = pd.DataFrame(rows)

    macro = table.drop(columns="class").mean().to_dict()
    macro["class"] = "MACRO"

    return pd.concat(
        [table, pd.DataFrame([macro])],
        ignore_index=True,
    )


def main():
    """Compare precision levels using the same frozen ensemble."""

    start = perf_counter()

    ROOT.mkdir(parents=True, exist_ok=True)

    # Prevent duplicate benchmark launches.
    lock = (ROOT / ".lock").open("a")

    try:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError:
        print("ALREADY RUNNING")
        return

    output = Path("results/unified_compression")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Results already exist: {output}")
    output.mkdir()

    print("=== U1-A / C1 / X4-A ===")
    print("Device:", DEVICE)
    print("Output:", output)

    # Recover the exact AC15 validation cohort.
    with np.load(
        SOURCE / f"{MODEL}_ensemble.npz"
    ) as z:
        ids = z["ecg_id"]
        patients = z["patient_id"]
        y = z["actual"]
        mask = z["eligible"].astype(bool)
        classes = z["classes"]
        seeds = z["seeds"]
        reference_p = z["probabilities"]
        reference_a = z["attention"]
        reference_seeds = z["seed_probabilities"]

    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate ECG identifiers")

    if not np.isfinite(patients).all():
        raise ValueError("Invalid patient identifiers")

    with np.load(SOURCE / "beat_features.npz") as z:
        all_ids = z["ecg_id"]
        features = z["features"]
        offsets = z["offsets"]
        center = z["center"]
        scale = z["scale"]

    if len(np.unique(all_ids)) != len(all_ids):
        raise ValueError("Duplicate cache identifiers")

    if features.shape[1:] != (12, 40):
        raise ValueError("Unexpected feature dimensions")

    if (
        len(offsets) != len(all_ids) + 1
        or offsets[0] != 0
        or offsets[-1] != len(features)
        or np.any(np.diff(offsets) <= 0)
    ):
        raise ValueError("Invalid beat offsets")

    index = {
        int(ecg): i for i, ecg in enumerate(all_ids)
    }

    validation = np.array(
        [index[int(ecg)] for ecg in ids]
    )

    assert np.array_equal(all_ids[validation], ids)

    recordings = [
        features[offsets[i]:offsets[i + 1]].copy()
        for i in validation
    ]

    del features

    if not all(np.isfinite(x).all() for x in recordings):
        raise ValueError("Nonfinite cached features")

    print("Validation ECGs:", len(ids))
    print("Validation patients:", len(np.unique(patients)))
    print("Validation beats:", sum(map(len, recordings)))
    print("Seeds:", seeds.tolist())

    models = []

    for seed in seeds:
        checkpoint = SOURCE / f"{MODEL}_seed{seed}.pt"

        model = UnifiedTCG(checkpoint)
        model.to(DEVICE).eval()

        models.append(model)

    # Determine whether the cache already contains standardized inputs.
    # Reject any preprocessing that fails to reproduce saved predictions.
    probe = recordings[:16]

    candidates = {"stored": probe}

    if np.all(scale > 0):
        candidates["standardized"] = [
            ((x - center) / scale).astype(np.float32)
            for x in probe
        ]

    errors = {}

    for name, candidate in candidates.items():
        p, _ = predict(models[0], candidate)

        errors[name] = float(
            np.max(np.abs(p - reference_seeds[0, :16]))
        )

    normalization = min(errors, key=errors.get)

    print("Normalization errors:", errors)

    if errors[normalization] > 1e-4:
        raise RuntimeError(
            "AC15 preprocessing could not be reproduced"
        )

    if normalization == "standardized":
        recordings = [
            ((x - center) / scale).astype(np.float32)
            for x in recordings
        ]

    print("Normalization:", normalization)

    configuration = {
        "source": str(SOURCE),
        "model": MODEL,
        "seeds": seeds.tolist(),
        "normalization": normalization,
        "bits": list(BITS),
        "device": str(DEVICE),
        "compression_domain": "transformer_input_features",
        "decision_threshold": 0.5,
    }

    (output / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    summaries = []
    class_tables = []

    for bits in (32,) + BITS:
        print(f"\n=== {bits}-BIT INPUTS ===")

        restored = []
        total_bits = 0
        total_values = 0
        squared_error = 0.0

        for original in recordings:
            x, overhead = compress(original, bits)

            if not np.isfinite(x).all():
                raise ValueError(
                    f"Invalid compression at {bits} bits"
                )

            restored.append(x)

            total_values += original.size
            total_bits += original.size * bits + overhead

            squared_error += np.sum(
                (original.astype(np.float64) - x) ** 2
            )

        seed_p = []
        seed_a = []

        for j, (seed, model) in enumerate(zip(seeds, models)):
            p, attention = predict(model, restored)

            if not np.isfinite(p).all():
                raise ValueError("Nonfinite probabilities")

            if not np.isfinite(attention).all():
                raise ValueError("Nonfinite attention")

            if bits == 32:
                error = np.max(
                    np.abs(p - reference_seeds[j])
                )

                print(
                    f"Seed {seed} reproduction error: "
                    f"{error:.8f}"
                )

                if error > 1e-4:
                    raise RuntimeError(
                        "Frozen prediction mismatch"
                    )

            seed_p.append(p)
            seed_a.append(attention)

            print(f"Completed seed {seed} | {bits} bits")

        seed_p = np.stack(seed_p)
        seed_a = np.stack(seed_a)

        p = seed_p.mean(axis=0, dtype=np.float64)
        attention = seed_a.mean(axis=0, dtype=np.float64)

        if bits == 32:
            np.testing.assert_allclose(
                p,
                reference_p,
                atol=1e-4,
                rtol=0,
            )

            np.testing.assert_allclose(
                attention,
                reference_a,
                atol=1e-4,
                rtol=0,
            )

            # Use the reproduced baseline for paired comparisons.
            baseline_p = p.copy()
            baseline_a = attention.copy()

            print("PASS | Frozen ensemble reproduced")

        table = metrics(y, mask, p, classes)
        table["bits"] = bits
        class_tables.append(table)

        macro = table[
            table["class"] == "MACRO"
        ].iloc[0]

        hyp = table[
            table["class"] == "HYP"
        ].iloc[0]

        probability_delta = np.abs(p - baseline_p)

        changed = (
            (p >= 0.5) != (baseline_p >= 0.5)
        ) & mask

        # Attention preservation is a preliminary explanation metric.
        attention_tv = 0.5 * np.sum(
            np.abs(attention - baseline_a),
            axis=-1,
        )

        top_changed = (
            attention.argmax(axis=-1)
            != baseline_a.argmax(axis=-1)
        )

        row = {
            "bits": bits,
            "estimated_ratio": (
                32 * total_values / total_bits
            ),
            "input_rmse": np.sqrt(
                squared_error / total_values
            ),
            "macro_AUROC": macro["AUROC"],
            "macro_AP": macro["AP"],
            "macro_F1": macro["F1"],
            "macro_Brier": macro["Brier"],
            "HYP_AP": hyp["AP"],
            "HYP_recall": hyp["recall"],
            "mean_probability_change": (
                probability_delta[mask].mean()
            ),
            "p95_probability_change": np.quantile(
                probability_delta[mask], 0.95
            ),
            "maximum_probability_change": (
                probability_delta[mask].max()
            ),
            "decision_flips": int(changed.sum()),
            "decision_flip_pct": (
                100 * changed.sum() / mask.sum()
            ),
            "ECGs_changed": int(changed.any(axis=1).sum()),
            "attention_TV": attention_tv[mask].mean(),
            "top_lead_change_pct": (
                100 * top_changed[mask].mean()
            ),
        }

        summaries.append(row)

        # Preserve paired outputs for patient-clustered inference.
        np.savez_compressed(
            output / f"predictions_{bits}bit.npz",
            ecg_id=ids,
            patient_id=patients,
            actual=y,
            eligible=mask,
            classes=classes,
            probabilities=p,
            attention=attention,
            seed_probabilities=seed_p,
            seed_attention=seed_a,
        )

        pd.DataFrame(summaries).to_csv(
            output / "compression_results.csv",
            index=False,
        )

        pd.concat(class_tables).to_csv(
            output / "per_class_results.csv",
            index=False,
        )

        print(pd.Series(row).round(7).to_string())

    results = pd.DataFrame(summaries)

    print("\n=== COMPRESSION AND CLASSIFICATION ===")

    print(
        results[[
            "bits",
            "estimated_ratio",
            "macro_AUROC",
            "macro_AP",
            "macro_F1",
            "HYP_AP",
            "HYP_recall",
        ]].round(7).to_string(index=False)
    )

    print("\n=== PREDICTION AND ATTENTION STABILITY ===")

    print(
        results[[
            "bits",
            "mean_probability_change",
            "p95_probability_change",
            "decision_flip_pct",
            "ECGs_changed",
            "attention_TV",
            "top_lead_change_pct",
        ]].round(7).to_string(index=False)
    )

    elapsed = perf_counter() - start

    (output / "DONE.txt").write_text(
        f"Precision levels: {len(results)}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print("\nOriginal checkpoints unchanged.")
    print(f"Elapsed: {elapsed / 60:.2f} minutes")
    print("DONE |", output)


if __name__ == "__main__":
    main()