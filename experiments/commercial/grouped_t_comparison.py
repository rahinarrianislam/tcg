"""Compare T-wave encodings with paired patient resampling."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path("results/grouped_t_features")
VIEWS = ("original", "grouped_t", "hybrid")
SEEDS = (42, 43, 44, 45, 46)
N_BOOT = 10000

predictions = {}
reference = None

for view in VIEWS:
    scores = []

    for seed in SEEDS:
        path = ROOT / f"{view}_seed{seed}.npz"

        with np.load(path, allow_pickle=False) as z:
            current = {
                key: z[key].copy()
                for key in ("ecg_id", "patient_id", "actual", "classes")
            }

            if reference is None:
                reference = current
            else:
                for key in reference:
                    np.testing.assert_array_equal(
                        current[key], reference[key]
                    )

            p = z["probabilities"]
            assert p.shape == (2146, 5)
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)

            scores.append(p)
        
    # Keep seeds separate until the ensemble calculation.
    predictions[view] = np.stack(scores)


y = reference["actual"]
ids = reference["ecg_id"]
patient_ids = reference["patient_id"]

assert len(np.unique(ids)) == 2146
assert pd.notna(patient_ids).all()

group, patients = pd.factorize(patient_ids)
assert len(patients) == 1917


def auroc(labels, p):
    return roc_auc_score(
        labels, p, multi_class="ovr", average="macro"
    )


print("=== INDIVIDUAL SEED COMPARISONS ===")

for i, seed in enumerate(SEEDS):
    a, b, c = [
        auroc(y, predictions[v][i]) for v in VIEWS
    ]

    print(
        f"Seed {seed} | original {a:.5f} "
        f"| grouped {b:.5f} ({b-a:+.5f}) "
        f"| hybrid {c:.5f} ({c-a:+.5f})"
    )


ensemble = {
    view: predictions[view].mean(axis=0)
    for view in VIEWS
}

point = {
    view: auroc(y, ensemble[view])
    for view in VIEWS
}

print("\n=== ENSEMBLE AUROC ====")
for view, score in point.items():
    print(f"{view}: {score:.5f}")



# preserve all recordings belonging to each sampled patient
blocks = [
    np.flatnonzero(group == i)
    for i in range(len(patients))
]

rng = np.random.default_rng(42)
samples = []

for i in range(N_BOOT):
    draw = rng.integers(len(patients), size=len(patients))
    # Draw a patient's recordings together to preserve within-patient dependence.
    idx = np.concatenate([blocks[j] for j in draw])

    assert len(np.unique(y[idx])) == 5

    samples.append([
        auroc(y[idx], ensemble[view][idx])
        for view in VIEWS
    ])

    if (i + 1) % 500 == 0:
        print(f"Bootstrap {i+1}/{N_BOOT}", flush=True)


samples = np.asarray(samples)
results = []

print("\n=== PAIRED PATIENT-BOOTSTRAP RESULTS ===")

for a, b in [(1, 0), (2, 0), (2, 1)]:
    delta = samples[:, a] - samples[:, b]
    lo, hi = np.percentile(delta, [2.5, 97.5])
    difference = point[VIEWS[a]] - point[VIEWS[b]]

    print(
        f"{VIEWS[a]} vs {VIEWS[b]} "
        f"| gain {difference:+.5f} "
        f"| 95% CI [{lo:+.5f}, {hi:+.5f}]"
    )

    results.append({
        "comparison": f"{VIEWS[a]} - {VIEWS[b]}",
        "auroc_difference": difference,
        "ci_lower": lo,
        "ci_upper": hi,
    })


pd.DataFrame(results).to_csv(
    ROOT / "paired_auroc.csv", index=False
)