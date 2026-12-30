"""Concentrate waveform samples around the QRS marker."""

import numpy as np
from . import beat_view as bv

t = np.asarray(bv.fit.T_AX)
peak = t[bv.fit.PRE]
assert t[0] < peak < t[-1]

# keep both endpoints, move interior samples toward QRS peak
offset = bv.GRID - peak
span = np.where(offset < 0, peak - t[0], t[-1] - peak)
# The scale rises from one half at the center to one at each endpoint.
bv.GRID = peak + offset * (0.5 + 0.5 * np.abs(offset) / span)

data, result = bv.prepare()
names = np.asarray(bv.CLASSES)
actual = result.label.to_numpy()
disease = actual != "NORM"
scores = []

for seed, baseline in enumerate((1513, 1528)):
    p = bv.run(data["waveform"], "qrs_sampling", seed)
    scores.append(p)
    correct = (names[p.argmax(1)] == actual).sum()
    print(f"Seed {seed} | change vs. uniform sampling {correct - baseline:+d}")
    for j, label in enumerate(names):
        result[f"seed{seed}_p_{label}"] = p[:, j]

# Vote on averaged probabilities rather than individual seed labels.
pred = names[np.mean(scores, axis=0).argmax(1)]
hit = pred == actual
result["predicted"] = pred
result.to_csv("qrs_sampling.csv", index=False)

print(f"Ensemble {hit.sum()}/2146 ({hit.mean():.2%}) | net {hit.sum()-1526:+d}")
print(f"Exact disease {hit[disease].sum()}/1218 | net {hit[disease].sum()-671:+d}")
print(f"Missed {(disease & (pred == 'NORM')).sum()} | baseline 236")
print(f"False alarms {(~disease & ~hit).sum()} | baseline 73")