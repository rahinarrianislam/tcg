"""Analyze population-level Transformer attention."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch

# Reuse the verified extraction functions without running
# the original example-selection and plotting routines.
source = Path("plots/plot_transformer_attention.py").read_text()
prefix = source.split("\nhooks = [", 1)[0]
exec(compile(prefix, "attention_extraction", "exec"))

DEST = Path("results/attention_population_v1")
DEST.mkdir(parents=True, exist_ok=True)

with np.load(RUN / "AC7_ensemble.npz") as z:
    ids = z["ecg_id"].copy()
    patients = z["patient_id"].copy()
    actual = z["actual"].copy()
    eligible = z["eligible"].copy()
    seeds = z["seeds"].copy()
    saved = z["seed_probabilities"].copy()

assert len(ids) == len(np.unique(ids))
assert np.isfinite(patients).all()

def concentration(p):
    """Normalized entropy deficit: zero means uniform."""
    n = p.shape[-1]
    if n <= 1:
        return np.zeros(p.shape[:-1])

    entropy = -np.sum(
        p * np.log(np.clip(p, 1e-12, 1)),
        axis=-1
    )
    return 1 - entropy / np.log(n)


for seed_index, seed in enumerate(seeds):
    destination = DEST / f"seed{seed}.npz"

    if destination.exists():
        with np.load(destination) as z:
            np.testing.assert_array_equal(z["ecg_id"], ids)
            assert z["lead"].shape == (len(ids), 4, 3, 3)
        print(f"SKIP | Seed {seed} already extracted")
        continue

    checkpoint = RUN / "models" / f"AC7_seed{seed}.pt"

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    model = tt.TensorClassifier(
        "AC7", state["mean"], state["std"]
    )

    model.load_state_dict(state, strict=True)
    model.eval()

    hooks = [
        model.lead_attention.register_forward_pre_hook(
            capture_lead
        ),
        model.pool_score.register_forward_hook(
            capture_pool
        )
    ]

    for i, layer in enumerate(model.temporal):
        hooks.append(
            layer.register_forward_pre_hook(
                temporal_hook(i),
                with_kwargs=True
            )
        )

    lead_results = []
    temporal_results = []
    pool_results = []
    specialization_results = []
    beat_counts = []
    errors = []

    print(f"\n=== SEED {seed} ===", flush=True)

    with torch.inference_mode():
        for i, ecg_id in enumerate(ids):
            x, times = tt.load_record(int(ecg_id))

            x = torch.from_numpy(x).unsqueeze(0)
            times = torch.from_numpy(times).unsqueeze(0)

            mask = torch.ones(
                (1, x.shape[1]),
                dtype=torch.bool
            )

            captured.clear()

            prediction = model(
                x, times, mask
            ).sigmoid().cpu().numpy()[0]

            error = np.max(
                np.abs(prediction - saved[seed_index, i])
            )

            if error > 5e-4:
                raise RuntimeError(
                    f"Seed {seed}, ECG {ecg_id}: "
                    f"prediction mismatch {error}"
                )

            lead = captured["lead"][0]

            temporal = np.stack([
                captured["temporal_0"][0],
                captured["temporal_1"][0]
            ])

            pool = captured["pool"][0]

            for array in [lead, temporal, pool]:
                assert np.isfinite(array).all()
                assert (array >= 0).all()

            np.testing.assert_allclose(
                lead.sum(axis=-1), 1, atol=1e-5
            )
            np.testing.assert_allclose(
                temporal.sum(axis=-1), 1, atol=1e-5
            )
            np.testing.assert_allclose(
                pool.sum(), 1, atol=1e-5
            )

            # Average beats within each recording.
            lead_results.append(lead.mean(axis=0))

            # Head-invariant temporal concentration.
            temporal_results.append(
                concentration(temporal).mean(axis=(1, 2))
            )

            pool_results.append([
                concentration(pool),
                pool.max(),
                pool.max() * len(pool)
            ])

            # Mean pairwise total variation between heads.
            # Invariant to permutations of head identities.
            pairs = [
                0.5 * np.abs(
                    lead[:, a] - lead[:, b]
                ).sum(axis=-1).mean()
                for a in range(4)
                for b in range(a+1, 4)
            ]

            specialization_results.append(np.mean(pairs))
            beat_counts.append(len(pool))
            errors.append(error)

            if (i+1) % 100 == 0 or i+1 == len(ids):
                print(
                    f"Seed {seed} | {i+1}/{len(ids)} | "
                    f"max prediction error={max(errors):.8f}",
                    flush=True
                )

    for hook in hooks:
        hook.remove()

    temporary = DEST / f"seed{seed}.tmp.npz"

    np.savez_compressed(
        temporary,
        ecg_id=ids,
        patient_id=patients,
        actual=actual,
        eligible=eligible,
        seed=seed,
        lead=np.asarray(lead_results),
        temporal=np.asarray(temporal_results),
        pooling=np.asarray(pool_results),
        specialization=np.asarray(specialization_results),
        beats=np.asarray(beat_counts),
        prediction_error=np.asarray(errors)
    )

    temporary.replace(destination)

    print(f"PASS | Saved seed {seed}", flush=True)


# Equal patient weighting within each eligible positive class.
def patient_mean(values, selected):
    p = patients[selected]
    v = values[selected]

    unique, inverse = np.unique(p, return_inverse=True)

    flat = v.reshape(len(v), -1)

    sums = np.zeros((len(unique), flat.shape[1]))
    np.add.at(sums, inverse, flat)

    counts = np.bincount(inverse)
    means = sums / counts[:, None]

    return means.mean(axis=0).reshape(v.shape[1:])


rows = []
matrix_rows = []

for seed in seeds:
    with np.load(DEST / f"seed{seed}.npz") as z:
        lead = z["lead"]
        temporal = z["temporal"]
        pooling = z["pooling"]
        specialization = z["specialization"]

        for j, label in enumerate(CLASSES):
            selected = (
                eligible[:, j]
                & (actual[:, j] == 1)
            )

            matrix = patient_mean(
                lead.mean(axis=1),
                selected
            )

            t = patient_mean(temporal, selected)
            p = patient_mean(pooling, selected)

            rows.append({
                "seed": seed,
                "class": label,
                "recordings": int(selected.sum()),
                "patients": len(np.unique(patients[selected])),
                "cross_lead_attention": (
                    1 - np.trace(matrix)/3
                ),
                "head_specialization": float(
                    patient_mean(specialization, selected)
                ),
                "temporal_layer1_concentration": t[0],
                "temporal_layer2_concentration": t[1],
                "pooling_concentration": p[0],
                "maximum_pooling_probability": p[1],
                "maximum_relative_pooling": p[2]
            })

            for q in range(3):
                for k in range(3):
                    matrix_rows.append({
                        "seed": seed,
                        "class": label,
                        "query": LEADS[q],
                        "key": LEADS[k],
                        "attention": matrix[q, k]
                    })

summary = pd.DataFrame(rows)
matrices = pd.DataFrame(matrix_rows)

summary.to_csv(
    DEST / "seed_summary.csv", index=False
)

matrices.to_csv(
    DEST / "class_attention_matrices.csv", index=False
)

print("\n=== POPULATION SUMMARY ===")
print(
    summary.groupby("class")
    .mean(numeric_only=True)
    .drop(columns="seed")
    .round(4)
    .to_string()
)

print("\n=== BETWEEN-SEED STANDARD DEVIATION ===")
print(
    summary.groupby("class")
    .std(numeric_only=True)
    .drop(columns="seed")
    .round(4)
    .to_string()
)

(DEST / "DONE.txt").write_text(
    "All five seeds extracted and predictions verified.\n"
)

print(f"\nDONE | {DEST}")
