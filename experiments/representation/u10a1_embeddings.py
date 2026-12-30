"""Construct expanded frozen SSL morphology embeddings."""

import argparse
import hashlib
import sys

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.representation import u6a_native_queries as u6
from experiments.representation import u4b_transformer_only as u4
from experiments.representation import ac15_hierarchical as ac
from experiments.representation import ac14_geometry as geo
from reproducibility.provenance import run

ROOT = Path(__file__).resolve().parents[2]

REG = ROOT / (
    "results/u8d_inventory_v1/"
    "20261229_010507_230280"
)

TIMING = ROOT / (
    "results/u9b_timing_v1/"
    "20261229_011822_773824/timing_features.npz"
)

CACHE = ROOT / u6.CACHE
CHECKPOINT = ROOT / u6.CHECKPOINT

DOC = ROOT / "experiments/representation/protocols/U10A1.md"

TIMING_HASH = (
    "28a71ebe99db613d656093e357070296"
    "757acf084549f1d8ec4b0c3dafcfa5e1"
)

SEED = 42


def require(x, message):
    if not x:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def load_registry():
    frame = pd.read_csv(REG / "registry.csv")

    require(
        pd.api.types.is_bool_dtype(frame.available),
        "Invalid registry availability"
    )

    frame = frame.loc[
        frame.available & frame.strat_fold.between(1, 8)
    ].copy()

    frame = frame.sort_values("ecg_id").reset_index(drop=True)

    require(
        len(frame) == 17412
        and frame.ecg_id.is_unique,
        "Unexpected expanded cohort"
    )

    require(
        frame.source.eq("historical").sum() == 17082
        and frame.source.eq("recovered").sum() == 330,
        "Unexpected source counts"
    )

    return frame


def build_features(row, center, scale):
    path = ROOT / row.archive

    require(
        digest(path) == row.sha256,
        f"Archive hash mismatch: {row.ecg_id}"
    )

    x, baseline = geo.read_tensor(path, int(row.ecg_id))

    features = ac.encode_beats(x, baseline)

    require(
        features.shape == (int(row.beats), 12, 40),
        "Encoded feature shape mismatch"
    )

    require(
        np.isfinite(features).all(),
        "Nonfinite encoded features"
    )

    raw = (features-center)/scale

    return (
        np.clip(raw, -10, 10).astype(np.float32),
        int((np.abs(raw) > 10).sum()),
        int(raw.size)
    )


def evaluate(out):
    out.mkdir(parents=True, exist_ok=False)

    frame = load_registry()

    require(
        digest(TIMING) == TIMING_HASH,
        "U9-B hash mismatch"
    )

    with np.load(TIMING, allow_pickle=False) as z:
        ids = z["ecg_id"]
        patients = z["patient_id"]
        folds = z["fold"]
        offsets = z["offsets"]

    np.testing.assert_array_equal(
        ids, frame.ecg_id.to_numpy()
    )

    np.testing.assert_array_equal(
        patients, frame.patient_id.to_numpy()
    )

    np.testing.assert_array_equal(
        folds, frame.strat_fold.to_numpy()
    )

    np.testing.assert_array_equal(
        np.diff(offsets), frame.beats.to_numpy()
    )

    require(
        offsets[-1] == 197012,
        "Unexpected beat total"
    )

    require(
        not np.intersect1d(
            patients[folds <= 7],
            patients[folds == 8]
        ).size,
        "Patient leakage"
    )

    print("=== U10-A1 | EXPANDED SSL ENCODING ===")
    print("Device:", u6.DEVICE)
    print("Recordings:", len(ids))
    print("Beats:", offsets[-1])

    with np.load(CACHE, allow_pickle=False) as z:
        old_ids = z["ecg_id"]
        old_offsets = z["offsets"]
        old_features = z["features"]
        center = z["center"]
        scale = z["scale"]

    require(
        len(np.unique(old_ids)) == len(old_ids),
        "Duplicate historical IDs"
    )

    old_lookup = pd.Index(old_ids)
    old_index = old_lookup.get_indexer(ids)

    historical = np.flatnonzero(old_index >= 0)
    recovered = np.flatnonzero(old_index < 0)

    require(
        len(historical) == 17082
        and len(recovered) == 330,
        "Historical membership mismatch"
    )

    np.testing.assert_array_equal(
        old_index >= 0,
        frame.source.eq("historical").to_numpy()
    )

    require(
        np.isfinite(center).all()
        and np.isfinite(scale).all()
        and np.all(scale > 0),
        "Invalid original normalization"
    )

    print("PASS | Historical normalization and cohort")

    # Confirm feature construction against cached controls.
    rng = np.random.default_rng(SEED)

    controls = np.sort(
        rng.choice(historical, 20, replace=False)
    )

    for i in controls:
        row = frame.iloc[i]

        features, _, _ = build_features(
            row, center, scale
        )

        j = old_index[i]
        a, b = old_offsets[j:j+2]

        np.testing.assert_allclose(
            features, old_features[a:b],
            atol=1e-5, rtol=1e-5
        )

    print("PASS | 20 historical feature controls")

    expanded = np.empty(
        (int(offsets[-1]), 12, 40),
        dtype=np.float32
    )

    for i in historical:
        j = old_index[i]

        a, b = old_offsets[j:j+2]
        left, right = offsets[i:i+2]

        require(
            b-a == right-left,
            "Historical beat count mismatch"
        )

        expanded[left:right] = old_features[a:b]

    print("PASS | Historical features populated")

    clipped = 0
    total = 0
    quality = []

    for number, i in enumerate(recovered, 1):
        row = frame.iloc[i]

        features, count, size = build_features(
            row, center, scale
        )

        left, right = offsets[i:i+2]
        expanded[left:right] = features

        clipped += count
        total += size

        quality.append(dict(
            ecg_id=int(row.ecg_id),
            fold=int(row.strat_fold),
            beats=int(row.beats),
            clipped_fraction=count/size
        ))

        if number % 50 == 0 or number == len(recovered):
            print(
                f"Encoded recovered {number}/{len(recovered)}",
                flush=True
            )

    pd.DataFrame(quality).to_csv(
        out / "recovered_quality.csv",
        index=False
    )

    print("Recovered clipping fraction:", clipped/total)

    require(
        np.isfinite(expanded).all(),
        "Nonfinite expanded cache"
    )

    encoder = ac.HierarchicalTransformer(
        "H_physiological"
    ).to(u6.DEVICE)

    state = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    encoder.load_state_dict(
        state["state_dict"], strict=True
    )

    encoder.eval()
    encoder.requires_grad_(False)

    require(
        not any(
            p.requires_grad for p in encoder.parameters()
        ),
        "Encoder is trainable"
    )

    # Compare original and expanded paths on identical IDs.
    original_tokens, original_logits = u4.embeddings(
        encoder,
        old_features,
        old_offsets,
        old_index[historical],
        "Original-SSL-42"
    )

    original_tokens = np.asarray(original_tokens)
    original_logits = np.asarray(original_logits)

    del old_features

    tokens, logits = u4.embeddings(
        encoder,
        expanded,
        offsets,
        np.arange(len(ids)),
        "Expanded-SSL-42"
    )

    tokens = np.asarray(tokens, dtype=np.float32)
    logits = np.asarray(logits, dtype=np.float32)

    require(
        tokens.shape == (17412, 12, 48)
        and logits.shape == (17412, 5),
        "Unexpected encoder output"
    )

    require(
        np.isfinite(tokens).all()
        and np.isfinite(logits).all(),
        "Nonfinite embeddings"
    )

    token_error = np.max(
        np.abs(tokens[historical]-original_tokens)
    )

    logit_error = np.max(
        np.abs(logits[historical]-original_logits)
    )

    print("Historical token maximum error:", token_error)
    print("Historical logit maximum error:", logit_error)

    np.testing.assert_allclose(
        tokens[historical], original_tokens,
        atol=2e-4, rtol=2e-4
    )

    np.testing.assert_allclose(
        logits[historical], original_logits,
        atol=2e-4, rtol=2e-4
    )

    print("PASS | 17,082 original SSL outputs reproduced")

    output = out / "morphology_seed42.npz"

    np.savez_compressed(
        output,
        ecg_id=ids,
        patient_id=patients,
        fold=folds,
        offsets=offsets,
        tokens=tokens,
        logits=logits,
        source=frame.source.to_numpy(dtype=str)
    )

    with np.load(output, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["tokens"], tokens)
        np.testing.assert_array_equal(z["ecg_id"], ids)

    print("\n=== EMBEDDING SUMMARY ===")

    for name, indices in (
        ("historical", historical),
        ("recovered", recovered)
    ):
        norms = np.linalg.norm(
            tokens[indices], axis=-1
        )

        print(
            name,
            "ECGs", len(indices),
            "median_norm", float(np.median(norms)),
            "p95_norm", float(np.quantile(norms, .95))
        )

    print("SHA256:", digest(output))
    print("PASS | Frozen SSL encoder")
    print("PASS | Original training normalization")
    print("PASS | No diagnostic target fitting")
    print("PASS | No fold-9/10 encoder evaluation")
    print("DONE |", out.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)

    args = parser.parse_args()

    if args.out is not None:
        evaluate(args.out)
        return

    frame = load_registry()

    historical = np.flatnonzero(
        frame.source.eq("historical").to_numpy()
    )

    controls = np.random.default_rng(SEED).choice(
        historical, 20, replace=False
    )

    selected = frame.source.eq("recovered").to_numpy()
    # Own the mask before adding historical controls.
    selected = selected.copy()
    selected[controls] = True

    inputs = [
        DOC,
        REG / "registry.csv",
        REG / "summary.json",
        TIMING,
        CACHE,
        CHECKPOINT
    ]

    inputs += [
        ROOT / path
        for path in frame.loc[selected, "archive"]
    ]

    out = (
        ROOT / "results/u10a1_embeddings_v1"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    record = run(
        ROOT,
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u10a1_embeddings",
            "--out", str(out)
        ],
        inputs=inputs,
        outputs=[out],
        manifest_dir=ROOT / "results/_provenance/u10a1",
        seeds=[SEED]
    )

    require(record["status"] == "completed", record["status"])


if __name__ == "__main__":
    main()
