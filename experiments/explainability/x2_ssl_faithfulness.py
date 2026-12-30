"""Evaluate explanation faithfulness in self-supervised representations."""

from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import torch

from experiments.representation import ssl_compression_transfer as s
from experiments.commercial_benchmarks import train_multilabel_tcg as ml

START = time.perf_counter()
SEED = 20261227
DRAWS = 10000
N_DONORS = 3
BATCH = 128

SOURCE = Path(
    'results/ssl_compression_transfer'
)

OUT = Path("results/x2_ssl_faithfulness_v1")
OUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(1)

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

raw = load(SOURCE / "raw.npz")
shap = load(SOURCE / "shapley_raw.npz")
c2 = load(s.C2 / "cohort.npz")
frozen = load(s.SSL / "C_ssl_ensemble.npz")

idx = raw["explanation_indices"]
ids = raw["ecg_id"][idx]
patients = raw["patient_id"][idx]
actual = raw["actual"][idx]
eligible = raw["eligible"][idx]
classes = raw["classes"]
hidden = raw["hidden"]
phi = shap["shapley"]

N = len(ids)

assert N == 128, "Unexpected attribution sample size"
assert len(np.unique(patients)) == N, "Duplicate validation patients"
assert hidden.shape == (5, N, 12, 48), "Hidden shape mismatch"
assert phi.shape == (N, 5, 12), "Shapley shape mismatch"
assert np.isfinite(hidden).all(), "Nonfinite hidden values"
assert np.isfinite(phi).all(), "Nonfinite Shapley values"

for key in [
    "ecg_id", "patient_id", "actual",
    "eligible", "classes", "seeds"
]:
    np.testing.assert_array_equal(
        raw[key], frozen[key],
        err_msg=f"Frozen archive mismatch: {key}"
    )

np.testing.assert_array_equal(
    raw["ecg_id"], c2["ecg_id"]
)
np.testing.assert_array_equal(
    raw["patient_id"], c2["patient_id"]
)
np.testing.assert_array_equal(
    idx, c2["sample_idx"]
)
np.testing.assert_array_equal(
    ids, shap["ecg_id"]
)
np.testing.assert_array_equal(
    patients, shap["patient_id"]
)
np.testing.assert_array_equal(
    classes, shap["classes"]
)
np.testing.assert_array_equal(
    raw["seeds"], shap["seeds"]
)
np.testing.assert_allclose(
    phi, shap["seed_shapley"].mean(axis=0),
    atol=1e-10, rtol=0
)

print("=== X2-SSL ATTRIBUTION FAITHFULNESS ===")
print("PASS | Cached attribution and cohort alignment")

# Select independent deletion donors.
cohort, folds = ml.load_cohort()

cohort_ids = cohort.ecg_id.to_numpy()
cohort_patients = cohort.patient_id.to_numpy()
folds = np.asarray(folds)

lookup = {
    int(ecg): i
    for i, ecg in enumerate(cohort_ids)
}

assert len(lookup) == len(cohort_ids), "Duplicate cohort ECG IDs"

original_donors = c2["donor_ecg_id"]

original_positions = np.array([
    lookup[int(ecg)] for ecg in original_donors
])

# Original attribution donors include Fold 8.
assert np.isin(
    folds[original_positions],
    np.arange(1, 9)
).all(), "Original attribution donors outside folds 1 �8"

assert not np.intersect1d(
    cohort_patients[original_positions],
    raw["patient_id"]
).size, "Original donor overlaps validation patients"

assert np.isfinite(
    cohort_patients[original_positions]
).all(), "Nonfinite original donor patient IDs"

print("PASS | Original attribution donor verification")

excluded_patients = np.unique(np.r_[
    raw["patient_id"],
    cohort_patients[original_positions]
])

# New deletion donors remain strictly within folds 1 �7.
development = np.flatnonzero(
    (folds >= 1)
    & (folds <= 7)
    & np.isfinite(cohort_patients)
    & ~np.isin(cohort_patients, excluded_patients)
)

archives = s.r.inv.archive_index()

development = np.array([
    i for i in development
    if int(cohort_ids[i]) in archives
], dtype=int)

rng = np.random.default_rng(SEED)

order = rng.permutation(development)
selected = []
seen = set()

for i in order:
    patient = cohort_patients[i]

    if patient not in seen:
        selected.append(i)
        seen.add(patient)

    if len(selected) == N * N_DONORS:
        break

assert len(selected) == N * N_DONORS, (
    f"Insufficient independent donors: {len(selected)}"
)

selected = np.array(selected)
donor_ids = cohort_ids[selected]
donor_patients = cohort_patients[selected]

assert not np.intersect1d(
    donor_patients, excluded_patients
).size, "Deletion donor overlaps excluded patients"

assert len(np.unique(donor_patients)) == len(donor_ids), (
    "Duplicate deletion donor patients"
)

assert np.isin(
    folds[selected], np.arange(1, 8)
).all(), "Deletion donors outside folds 1 �7"

print("PASS | Independent development donor patients")
print("Validation patients:", N)
print("Deletion donors:", len(donor_ids))

with np.load(
    s.AC15 / "beat_features.npz",
    allow_pickle=False
) as z:
    center = z["center"]
    scale = z["scale"]

donor_x, donor_offsets = s.c.assemble([
    s.c.features(v, center, scale)
    for v in s.c.load_values(donor_ids, archives)
])

assert np.isfinite(donor_x).all(), "Nonfinite donor features"

@torch.inference_mode()
def predict_hidden(model, values):
    results = []

    for start in range(0, len(values), BATCH):
        h = torch.as_tensor(
            values[start:start+BATCH],
            dtype=torch.float32
        )

        h = model.lead_attention(h)
        h = model.norm(h)

        queries = model.queries.expand(
            len(h), -1, -1
        )

        attended, _ = model.query_attention(
            queries, h, h,
            need_weights=True
        )

        attended = model.query_norm(
            attended + queries
        )

        logits = torch.cat([
            head(attended[:, j])
            for j, head in enumerate(model.classifiers)
        ], dim=1)

        results.append(
            torch.sigmoid(logits).cpu().numpy()
        )

    return np.concatenate(results)

original = []
replaced = []
reproduction = []

for j, seed in enumerate(s.SEEDS):
    model = s.load_model(seed)

    p = predict_hidden(model, hidden[j])
    expected = raw["seed_probabilities"][j, idx]

    error = float(np.max(np.abs(p - expected)))

    assert error <= 2e-4, (
        f"Seed {seed} prediction reproduction error: {error}"
    )

    reproduction.append({
        "seed": seed,
        "maximum_probability_error": error
    })

    print(
        f"PASS | Seed {seed} classification head "
        f"reproduction: {error:.8g}"
    )

    with torch.inference_mode():
        dh, dp, _ = s.r.x3.extract(
            model,
            donor_x,
            donor_offsets,
            np.arange(len(donor_ids))
        )

    np.testing.assert_allclose(
        predict_hidden(model, dh),
        dp,
        atol=2e-4, rtol=0,
        err_msg=f"Seed {seed} donor prediction mismatch"
    )

    dh = dh.reshape(N, N_DONORS, 12, 48)

    predictions = np.empty(
        (N, N_DONORS, 12, 5),
        dtype=np.float32
    )

    for d in range(N_DONORS):
        mixed = np.repeat(
            hidden[j][:, None, :, :],
            12, axis=1
        )

        for lead in range(12):
            mixed[:, lead, lead, :] = (
                dh[:, d, lead, :]
            )

        predictions[:, d] = predict_hidden(
            model,
            mixed.reshape(-1, 12, 48)
        ).reshape(N, 12, 5)

    original.append(p)
    replaced.append(predictions)

    print(
        f"COMPLETE | Seed {seed} | "
        f"{(time.perf_counter()-START)/60:.2f} min"
    )

original = np.stack(original)
replaced = np.stack(replaced)

assert np.isfinite(replaced).all(), "Nonfinite replacement predictions"

# Measure absolute changes in ensemble probabilities.
p0 = original.mean(axis=0, dtype=np.float64)
p1 = replaced.mean(axis=0, dtype=np.float64)

effects = np.abs(
    p0[:, None, None, :] - p1
).mean(axis=1)

effects = effects.transpose(0, 2, 1)

assert effects.shape == (N, 5, 12), "Effect shape mismatch"

importance = np.abs(phi)
top = importance.argmax(axis=-1)
bottom = importance.argmin(axis=-1)

strongest = np.take_along_axis(
    effects, top[..., None], axis=-1
).squeeze(-1)

weakest = np.take_along_axis(
    effects, bottom[..., None], axis=-1
).squeeze(-1)

random_expected = effects.mean(axis=-1)

# Bonferroni adjustment across ten comparisons.
alpha = 0.05 / 10

def bootstrap(values):
    rng = np.random.default_rng(SEED)
    draws = np.empty(DRAWS)
    n = len(values)

    for start in range(0, DRAWS, 200):
        size = min(200, DRAWS-start)

        sampled = rng.integers(
            0, n, size=(size, n)
        )

        draws[start:start+size] = (
            values[sampled].mean(axis=1)
        )

    return np.quantile(
        draws, [alpha/2, 1-alpha/2]
    )

rows = []
details = []
seed_rows = []

for k, label in enumerate(classes):
    keep = eligible[:, k]

    assert keep.any(), f"No eligible ECGs for {label}"

    a = strongest[keep, k]
    b = random_expected[keep, k]
    c = weakest[keep, k]

    for contrast, reference in [
        ("top_vs_random", b),
        ("top_vs_bottom", c)
    ]:
        delta = a - reference
        low, high = bootstrap(delta)

        rows.append({
            "class": label,
            "contrast": contrast,
            "patients": int(keep.sum()),
            "positive": int(actual[keep, k].sum()),
            "top_deletion": a.mean(),
            "reference_deletion": reference.mean(),
            "gain": delta.mean(),
            "adjusted_lower": low,
            "adjusted_upper": high,
            "significant": bool(low > 0 or high < 0),
            "favors_top": bool(low > 0),
            "win_pct": 100 * (delta > 0).mean()
        })

    for lead in range(12):
        details.append({
            "class": label,
            "lead_index": lead,
            "mean_abs_shapley": (
                importance[keep, k, lead].mean()
            ),
            "mean_abs_deletion": (
                effects[keep, k, lead].mean()
            ),
            "top_rank_pct": (
                100 * (top[keep, k] == lead).mean()
            )
        })

    for j, seed in enumerate(s.SEEDS):
        seed_effects = np.abs(
            original[j, :, None, None, :]
            - replaced[j]
        ).mean(axis=1).transpose(0, 2, 1)

        seed_top = np.abs(
            shap["seed_shapley"][j]
        ).argmax(axis=-1)

        selected_effect = np.take_along_axis(
            seed_effects,
            seed_top[..., None],
            axis=-1
        ).squeeze(-1)

        gain = (
            selected_effect[keep, k]
            - seed_effects[keep, k].mean(axis=-1)
        )

        seed_rows.append({
            "class": label,
            "seed": seed,
            "top_vs_random_gain": gain.mean()
        })

summary = pd.DataFrame(rows)
group_summary = pd.DataFrame(details)
seed_summary = pd.DataFrame(seed_rows)

summary.to_csv(
    OUT / "faithfulness.csv", index=False
)

group_summary.to_csv(
    OUT / "lead_attributions.csv", index=False
)

seed_summary.to_csv(
    OUT / "seed_sensitivity.csv", index=False
)

pd.DataFrame(reproduction).to_csv(
    OUT / "reproduction.csv", index=False
)

s.save(
    OUT / "deletion_observations.npz",
    ecg_id=ids,
    patient_id=patients,
    actual=actual,
    eligible=eligible,
    classes=classes,
    seeds=np.array(s.SEEDS),
    donor_ecg_id=donor_ids.reshape(N, N_DONORS),
    donor_patient_id=donor_patients.reshape(N, N_DONORS),
    shapley=phi,
    original_seed_probabilities=original,
    replaced_seed_probabilities=replaced,
    effects=effects,
    top=top,
    bottom=bottom
)

config = {
    "source": str(SOURCE),
    "model": str(s.SSL),
    "seed": SEED,
    "patients": N,
    "donors_per_patient": N_DONORS,
    "original_attribution_donor_folds": list(range(1, 9)),
    "deletion_donor_folds": list(range(1, 8)),
    "evaluation_fold": 9,
    "bootstrap_draws": DRAWS,
    "multiplicity": "Bonferroni",
    "comparisons": 10,
    "intervention": "pre-spatial lead embedding replacement",
    "estimand": "absolute ensemble probability change"
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2)
)

print("\n=== SSL ATTRIBUTION FAITHFULNESS ===")
print(summary.round(6).to_string(index=False))

print("\n=== SEED SENSITIVITY ===")
print(
    seed_summary.pivot(
        index="seed",
        columns="class",
        values="top_vs_random_gain"
    ).round(6).to_string()
)

print("\n=== SIGNIFICANT PRIMARY RESULTS ===")

primary = summary[
    summary.contrast == "top_vs_random"
]

print(
    f"{primary.favors_top.sum()}/5 classes "
    "significantly favor top-ranked replacement"
)

elapsed = (time.perf_counter()-START)/60

(OUT / "DONE.txt").write_text(
    f"Completed X2-SSL-A\n"
    f"Patients: {N}\n"
    f"Elapsed minutes: {elapsed:.3f}\n"
)

print(f"\nElapsed: {elapsed:.2f} minutes")
print("DONE:", OUT)
