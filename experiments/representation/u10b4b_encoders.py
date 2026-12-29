"""Independent frozen SSL encoder representation extraction."""

import gc
import json
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from experiments.representation import u10a1_embeddings as a1
from experiments.representation import u10a2_unified as a2
from experiments.representation import u10b34_audit as audit

ROOT = a1.ROOT
SEEDS = tuple(range(42, 47))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def linear_cka(x, y):
    """Compare representations independently of orthogonal rotations."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)

    numerator = np.linalg.norm(x.T @ y, "fro") ** 2

    denominator = (
        np.linalg.norm(x.T @ x, "fro")
        * np.linalg.norm(y.T @ y, "fro")
    )

    require(denominator > 0, "Degenerate CKA")

    return float(numerator / denominator)


def main():
    torch.set_num_threads(1)

    out = (
        ROOT / "results/u10b4b_encoders_v1"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    out.mkdir(parents=True, exist_ok=False)

    print("=== U10-B4B | INDEPENDENT SSL ENCODERS ===")
    print("RUN:", out, flush=True)

    paths = audit.encoder_paths()

    require(
        set(paths) == set(SEEDS),
        "Incomplete encoder inventory"
    )

    require(
        a1.digest(paths[42]) == a1.digest(a1.CHECKPOINT),
        "Seed-42 checkpoint mismatch"
    )

    hashes = {
        seed: a1.digest(path)
        for seed, path in paths.items()
    }

    require(
        a1.digest(a2.MORPH) == a2.MORPH_HASH,
        "Original morphology archive changed"
    )

    require(
        a1.digest(a1.TIMING) == a1.TIMING_HASH,
        "Timing archive changed"
    )

    frame = a1.load_registry()

    with np.load(a1.TIMING, allow_pickle=False) as z:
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
        len(ids) == 17412 and offsets[-1] == 197012,
        "Unexpected cohort dimensions"
    )

    require(
        np.all(np.isin(folds, np.arange(1, 9))),
        "Unexpected data partition"
    )

    require(
        not np.intersect1d(
            patients[folds <= 7],
            patients[folds == 8]
        ).size,
        "Patient leakage"
    )

    print("PASS | Cohort and patient alignment")

    # Reconstruct the shared normalized feature cache.
    with np.load(a1.CACHE, allow_pickle=False) as z:
        old_ids = z["ecg_id"]
        old_offsets = z["offsets"]
        center = z["center"]
        scale = z["scale"]
        old_features = z["features"]

    require(
        np.isfinite(center).all()
        and np.isfinite(scale).all()
        and np.all(scale > 0),
        "Invalid normalization"
    )

    require(
        len(np.unique(old_ids)) == len(old_ids),
        "Duplicate historical ECG IDs"
    )

    old_index = pd.Index(old_ids).get_indexer(ids)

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

    feature_path = out / "features.npy"

    expanded = np.lib.format.open_memmap(
        feature_path,
        mode="w+",
        dtype=np.float32,
        shape=(int(offsets[-1]), 12, 40)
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

    del old_features
    gc.collect()

    print("PASS | Historical features populated")

    for number, i in enumerate(recovered, 1):
        features, _, _ = a1.build_features(
            frame.iloc[i], center, scale
        )

        left, right = offsets[i:i+2]
        expanded[left:right] = features

        if number % 50 == 0 or number == len(recovered):
            print(
                f"Recovered {number}/{len(recovered)}",
                flush=True
            )

    expanded.flush()
    del expanded

    expanded = np.load(
        feature_path,
        mmap_mode="r",
        allow_pickle=False
    )

    for start in range(0, len(expanded), 4096):
        require(
            np.isfinite(expanded[start:start+4096]).all(),
            "Nonfinite expanded features"
        )

    print("PASS | Shared disk-backed feature cache")

    # Extract each frozen encoder using the existing interface.
    summaries = []

    for seed in SEEDS:
        print(f"\n=== ENCODER SEED {seed} ===", flush=True)

        model = a1.ac.HierarchicalTransformer(
            "H_physiological"
        ).to(a1.u6.DEVICE)

        state = torch.load(
            paths[seed],
            map_location="cpu",
            weights_only=True
        )

        require(
            int(state["seed"]) == seed,
            "Checkpoint seed mismatch"
        )

        model.load_state_dict(
            state["state_dict"], strict=True
        )

        model.eval()
        model.requires_grad_(False)

        with torch.no_grad():
            tokens, logits = a1.u4.embeddings(
                model,
                expanded,
                offsets,
                np.arange(len(ids)),
                f"SSL-{seed}"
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
            "Nonfinite encoder output"
        )

        # Reproduce the original complete seed-42 archive.
        if seed == 42:
            with np.load(
                a2.MORPH, allow_pickle=False
            ) as z:
                np.testing.assert_array_equal(
                    z["ecg_id"], ids
                )

                np.testing.assert_array_equal(
                    z["patient_id"], patients
                )

                np.testing.assert_array_equal(
                    z["fold"], folds
                )

                np.testing.assert_array_equal(
                    z["offsets"], offsets
                )

                ref_tokens = z["tokens"]
                ref_logits = z["logits"]

                print(
                    "Seed-42 token max error:",
                    np.max(np.abs(tokens-ref_tokens))
                )

                print(
                    "Seed-42 logit max error:",
                    np.max(np.abs(logits-ref_logits))
                )

                np.testing.assert_allclose(
                    tokens, ref_tokens,
                    atol=2e-4, rtol=2e-4
                )

                np.testing.assert_allclose(
                    logits, ref_logits,
                    atol=2e-4, rtol=2e-4
                )

                del ref_tokens, ref_logits

            print("PASS | Complete seed-42 reproduction")

        output = out / f"morphology_seed{seed}.npz"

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
            np.testing.assert_array_equal(
                z["tokens"], tokens
            )

            np.testing.assert_array_equal(
                z["logits"], logits
            )

        summaries.append(dict(
            seed=seed,
            checkpoint=str(paths[seed]),
            checkpoint_sha256=hashes[seed],
            archive=str(output),
            archive_sha256=a1.digest(output),
            recordings=len(ids),
            median_token_norm=float(
                np.median(
                    np.linalg.norm(tokens, axis=-1)
                )
            )
        ))

        print("PASS | Saved and verified", output.name)

        del model, state, tokens, logits
        gc.collect()

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    pd.DataFrame(summaries).to_csv(
        out / "encoder_summary.csv",
        index=False
    )

    # Compare representations on the development cohort.
    dev = np.flatnonzero(folds == 8)
    pairs = []

    for first in SEEDS:
        for second in SEEDS:
            if second <= first:
                continue

            with np.load(
                out / f"morphology_seed{first}.npz",
                allow_pickle=False
            ) as z:
                x = z["tokens"][dev]
                p = z["logits"][dev]

            with np.load(
                out / f"morphology_seed{second}.npz",
                allow_pickle=False
            ) as z:
                y = z["tokens"][dev]
                q = z["logits"][dev]

            lead_cka = [
                linear_cka(x[:, lead], y[:, lead])
                for lead in range(12)
            ]

            correlations = []

            for col in range(p.shape[1]):
                require(
                    np.std(p[:, col]) > 0
                    and np.std(q[:, col]) > 0,
                    "Degenerate base logits"
                )

                correlations.append(
                    np.corrcoef(
                        p[:, col], q[:, col]
                    )[0, 1]
                )

            pairs.append(dict(
                first=first,
                second=second,
                mean_lead_CKA=float(np.mean(lead_cka)),
                min_lead_CKA=float(np.min(lead_cka)),
                max_lead_CKA=float(np.max(lead_cka)),
                pooled_CKA=linear_cka(
                    x.reshape(len(dev), -1),
                    y.reshape(len(dev), -1)
                ),
                mean_logit_correlation=float(
                    np.mean(correlations)
                ),
                logit_RMSE=float(
                    np.sqrt(np.mean((p-q)**2))
                )
            ))

            del x, y, p, q
            gc.collect()

    comparison = pd.DataFrame(pairs)

    require(len(comparison) == 10, "Incomplete comparison")

    require(
        np.isfinite(
            comparison.select_dtypes(
                include=[np.number]
            ).to_numpy()
        ).all(),
        "Nonfinite functional comparison"
    )

    comparison.to_csv(
        out / "functional_diversity.csv",
        index=False
    )

    print("\n=== FUNCTIONAL ENCODER DIVERSITY ===")
    print(comparison.round(6).to_string(index=False))

    for seed, path in paths.items():
        require(
            a1.digest(path) == hashes[seed],
            "Checkpoint modified during extraction"
        )

    require(
        a1.digest(a2.MORPH) == a2.MORPH_HASH,
        "Original morphology archive modified"
    )

    require(
        a1.digest(a1.TIMING) == a1.TIMING_HASH,
        "Original timing archive modified"
    )

    report = dict(
        status="completed",
        seeds=list(SEEDS),
        recordings=len(ids),
        training=int((folds <= 7).sum()),
        development=len(dev),
        beats=int(offsets[-1]),
        encoder_pairs=len(comparison),
        seed42_reproduced=True,
        shared_normalization=True,
        heldout_evaluation=False
    )

    (out / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print("\n=== U10-B4B | SUMMARY ===")
    print(json.dumps(report, indent=2))

    print("PASS | All five encoder archives verified")
    print("PASS | Original checkpoints unchanged")
    print("PASS | No encoder training")
    print("PASS | No held-out evaluation")
    print("DONE |", out)


if __name__ == "__main__":
    main()
