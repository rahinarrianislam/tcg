"""Reproduce frozen SSL inference and transfer its encoding to Georgia.

This module never fits normalization, trains models, reads Georgia
diagnostic labels, or changes existing ECG or model archives.
"""

import argparse
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.representation import ac15_hierarchical as ac15

SOURCE = Path("results/ac15_hierarchical_v1/514dfbf2741ce8cd41a8")
SSL = Path("results/ssl_morphology_v1/d87089eb724fc6f9569a")
TENSORS = Path("results/hyp_twelve_lead_v1/tensors")
GEORGIA = Path("results/georgia_extraction_v1")
DATA = Path.home() / "tcg-data/physionet/challenge-2021/1.0.3/training/georgia"
ROOT = Path("results/georgia_frozen_inference_v1")

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")
SEEDS = (42, 43, 44, 45, 46)
LEADS = tuple(ac15.ac.LEADS)
TOL = 2e-4


def sha(path):
    """Fingerprint the exact model or source used during inference."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack(pieces):
    """Concatenate variable-length recordings for the AC15 batch loader."""
    assert all(
        p.ndim == 3 and p.shape[1:] == (12, 40)
        and 1 <= len(p) <= ac15.MAX_BEATS
        and np.isfinite(p).all()
        for p in pieces
    )

    return (
        np.concatenate(pieces, axis=0),
        np.r_[0, np.cumsum([len(p) for p in pieces])].astype(np.int64),
    )


def encode(x, baseline, center, scale):
    """Apply the existing invariant encoder and frozen training statistics."""
    features = ac15.encode_beats(x, baseline)
    standardized = (features - center) / scale

    assert np.isfinite(standardized).all()

    clipped = np.mean(np.abs(standardized) > 10)

    return (
        np.clip(standardized, -10, 10).astype(np.float32),
        float(clipped)
    )


def verify():
    """Reproduce all fold-nine probabilities without inspecting labels."""

    with np.load(SSL / "C_ssl_ensemble.npz", allow_pickle=False) as z:
        ids = z["ecg_id"]

        assert len(ids) == 2146
        assert len(np.unique(ids)) == len(ids)
        assert tuple(z["classes"]) == CLASSES
        assert tuple(z["seeds"]) == SEEDS

        expected = z["seed_probabilities"]
        ensemble = z["probabilities"]

    with np.load(SOURCE / "beat_features.npz", allow_pickle=False) as z:
        cache_ids = z["ecg_id"]
        offsets = z["offsets"]
        center, scale = z["center"], z["scale"]

        assert center.shape == scale.shape == (12, 40)
        assert np.isfinite(center).all()
        assert np.isfinite(scale).all()
        assert (scale > 0).all()
        assert len(np.unique(cache_ids)) == len(cache_ids) == 19228
        assert len(offsets) == len(cache_ids) + 1

        lookup = {int(v): i for i, v in enumerate(cache_ids)}
        positions = [lookup[int(v)] for v in ids]

        stored = z["features"]

        assert stored.shape == (217001, 12, 40)
        assert offsets[0] == 0
        assert offsets[-1] == len(stored)
        assert (np.diff(offsets) > 0).all()

        # Keep only validation recordings in memory.
        features, val_offsets = pack([
            stored[offsets[i]:offsets[i+1]]
            for i in positions
        ])

        del stored

    # Verify raw tensor encoding against the original normalized cache.
    for j in np.linspace(0, len(ids)-1, 16, dtype=int):
        i = int(ids[j])

        x, baseline = ac15.geo.read_tensor(
            TENSORS / f"tcg12_{i}.npz", i
        )

        p, _ = encode(x, baseline, center, scale)

        np.testing.assert_allclose(
            p,
            features[val_offsets[j]:val_offsets[j+1]],
            atol=2e-5,
            rtol=1e-5
        )

    print("PASS | Original tensor encoding and normalization", flush=True)

    # Reuse the exact frozen architecture and trained checkpoints.
    models, reproduced, hashes = [], [], {}

    for k, seed in enumerate(SEEDS):
        path = SSL / f"C_ssl_seed{seed}.pt"

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        assert checkpoint["seed"] == seed
        assert checkpoint["strategy"] == "C_ssl"
        assert checkpoint["variant"] == "H_physiological"

        model = ac15.HierarchicalTransformer(
            "H_physiological"
        ).to(ac15.DEVICE)

        model.load_state_dict(
            checkpoint["state_dict"],
            strict=True
        )

        model.eval()

        p, _ = ac15.evaluate_model(
            model, features, val_offsets,
            np.arange(len(ids))
        )

        np.testing.assert_allclose(
            p, expected[k],
            atol=TOL, rtol=0
        )

        error = np.max(np.abs(p - expected[k]))

        print(
            f"PASS | Seed {seed} max error={error:.8g}",
            flush=True
        )

        models.append(model)
        reproduced.append(p)
        hashes[path.name] = sha(path)

    reproduced = np.stack(reproduced)

    np.testing.assert_allclose(
        reproduced.mean(axis=0),
        ensemble,
        atol=TOL,
        rtol=0
    )

    print(
        "PASS | Full 2,146-ECG SSL ensemble reproduced",
        flush=True
    )

    return models, center, scale, hashes


def external_features(path, center, scale):
    """Check external archive identity, dimensions and convergence."""

    with np.load(path, allow_pickle=False) as z:
        assert z["record_id"].item() == path.stem
        assert tuple(z["leads"]) == LEADS
        assert z["sampling_hz"].item() == 360

        assert tuple(z["components"]) == (
            "P+", "P-", "Q+", "Q-", "R+",
            "R-", "S+", "S-", "T+", "T-"
        )

        assert tuple(z["fields"]) == (
            "weight_mV", "midpoint_ms", "spread_ms"
        )

        assert z["extraction_method"].item() == (
            "historical_3lead_plus_A2_with_base_fallback"
        )

        x = z["tensor"]
        baseline = z["baseline_mV"]
        n = len(z["qrs_samples"])

        assert 1 <= n <= ac15.MAX_BEATS
        assert x.shape == (12, 10, 3, n)
        assert baseline.shape == z["converged"].shape == (12, n)
        assert np.isfinite(x).all()
        assert np.isfinite(baseline).all()
        assert (x[:, :, 2] > 0).all()
        assert z["converged"].all()

    return encode(
        x.transpose(0, 3, 1, 2),
        baseline, center, scale
    )


def external_ids(stage):
    """Require a completed extraction inventory before inference."""

    summary = pd.read_csv(
        GEORGIA / f"{stage}_summary.csv",
        dtype={"record": str}
    )

    expected = 32 if stage == "pilot" else 10344

    assert len(summary) == expected
    assert summary.record.is_unique
    assert summary.status.isin(["success", "cached"]).all()

    source = sorted(p.stem for p in DATA.rglob("*.hea"))

    assert len(source) == len(set(source)) == 10344

    if stage == "pilot":
        rng = np.random.default_rng(42)

        selected = sorted(
            rng.choice(len(source), 32, replace=False)
        )

        # Reproduce the extraction pilot's random selection.
        ordered = sorted(DATA.rglob("*.hea"))
        source = sorted(ordered[i].stem for i in selected)

    ids = sorted(summary.record)

    assert ids == source

    return ids


def main():
    """Run verification, followed optionally by external inference."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=("verify", "pilot", "full"),
        default="verify"
    )

    args = parser.parse_args()

    print("=== FROZEN SSL INFERENCE ===", flush=True)
    print("Device:", ac15.DEVICE, flush=True)

    models, center, scale, hashes = verify()

    out = ROOT / (
        args.stage + "_" +
        datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    out.mkdir(parents=True, exist_ok=False)

    metadata = {
        "stage": args.stage,
        "model_sha256": hashes,
        "encoder_sha256": sha(Path(ac15.__file__)),
        "geometry_sha256": sha(Path(ac15.geo.__file__)),
        "normalization_sha256": hashlib.sha256(
            center.tobytes() + scale.tobytes()
        ).hexdigest(),
        "training_cache": str(SOURCE / "beat_features.npz"),
        "ptbxl_validation_ecgs": 2146,
        "reproduction_tolerance": TOL,
        "external_labels_used": False,
    }

    if args.stage != "verify":
        ids = external_ids(args.stage)

        parts, attentions, clipped = [], [], []

        # Read each tensor once and bound memory use per batch.
        for start in range(0, len(ids), 64):
            batch = ids[start:start+64]

            values = [
                external_features(
                    GEORGIA / "tensors" / f"{i}.npz",
                    center, scale
                )
                for i in batch
            ]

            features, offsets = pack([
                v[0] for v in values
            ])

            clipped.extend(v[1] for v in values)

            p, a = [], []

            for model in models:
                pred, attention = ac15.evaluate_model(
                    model, features, offsets,
                    np.arange(len(batch))
                )

                assert pred.shape == (len(batch), 5)
                assert attention.shape == (len(batch), 5, 12)
                assert np.isfinite(pred).all()
                assert np.isfinite(attention).all()

                np.testing.assert_allclose(
                    attention.sum(axis=-1),
                    1, atol=1e-5
                )

                p.append(pred)
                a.append(attention)

            parts.append(np.stack(p))
            attentions.append(np.mean(a, axis=0))

            if (
                (start // 64) % 10 == 0
                or start + len(batch) == len(ids)
            ):
                print(
                    f"Inference {start+len(batch)}/{len(ids)}",
                    flush=True
                )

        probabilities = np.concatenate(parts, axis=1)

        np.savez_compressed(
            out / "predictions.npz",
            record_id=np.asarray(ids),
            classes=np.asarray(CLASSES),
            seeds=np.asarray(SEEDS),
            seed_probabilities=probabilities,
            probabilities=probabilities.mean(axis=0),
            attention=np.concatenate(attentions),
            feature_clipped_fraction=np.asarray(clipped),
        )

        metadata["external_ecgs"] = len(ids)

        print(
            "Median clipped-feature fraction:",
            np.median(clipped)
        )

        print("PASS | External inference complete; no labels read")

    (out / "configuration.json").write_text(
        json.dumps(metadata, indent=2)
    )

    (out / "DONE.txt").write_text("PASS\n")

    print("DONE |", out)


if __name__ == "__main__":
    main()
