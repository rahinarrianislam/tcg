"""Compare Transformer accuracy across beat representations."""

import numpy as np
import pandas as pd

d = pd.read_csv("beatview.csv")
classes = np.array(["CD", "HYP", "MI", "NORM", "STTC"])
y = d.label.to_numpy()
disease = y != "NORM"
assert len(d) == 2146 and d.ecg_id.is_unique and disease.sum() == 1218
assert d.patient_id.notna().all()

def correct(view):
    scores = []
    for seed in (0, 1):
        cols = [f"{view}_{seed}_p_{c}" for c in classes]
        scores.append(d[cols].to_numpy(dtype=np.float32))
    return classes[np.mean(scores, axis=0).argmax(1)] == y


a = correct("parameters")
b = correct("waveform")
assert (a.sum(), b.sum()) == (1439, 1526)
assert (a[disease].sum(), b[disease].sum()) == (594, 671)

print (f"Waveform fixed {(b & ~a).sum()} | lost {(a & ~b).sum()}")

# Each recording contributes a gain, loss or tie between the two views.
delta = b.astype(int) - a.astype(int)
group, patients = pd.factorize(d.patient_id)
n = len(patients)
assert n == 1917

for name, mask in [("Overall", np.ones(len(d), bool)), ("Exact disease", disease)]:
    # Aggregate by patient before sampling to keep repeated ECGs together.
    counts = np.bincount(group[mask], minlength=n)
    gains = np.bincount(group[mask], weights=delta[mask], minlength=n)
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(100):
        draw = rng.integers(n, size=(100, n))
        samples.extend(100 * gains[draw].sum(1) / counts[draw].sum(1))
    lo, hi = np.percentile(samples, [2.5, 97.5])
    print(f"{name} gain {100 * delta[mask].mean():+.2f} points"
          f" | 95% interval [{lo:+.2f}, {hi:+.2f}]")