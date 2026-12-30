from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from scipy.special import expit, logit
from scipy.optimize import brentq

OUT = Path(sys.argv[1])
CAL = Path.home() / "tcg-runs/u13ef.LpVx9a"

EPS = 1e-7
LAMBDA = 1.
SEED = 20261231
DRAWS = 10000

ARMS = [
    "raw",
    "prevalence",
    "shared",
    "independent",
    "partial",
]


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(z, y):
    require(z.shape == y.shape, "Fitting shape")
    require(np.isfinite(z).all(), "Nonfinite logits")
    require(0 < y.sum() < y.size, "Pooled support")

    shared = brentq(
        lambda b: expit(z+b).sum()-y.sum(),
        -60., 60.,
        xtol=1e-12,
    )

    def regularized(mu):
        return np.array([
            brentq(
                lambda b: (
                    expit(x+b).sum()-v.sum()
                    + LAMBDA*(b-mu)
                ),
                -60., 60.,
                xtol=1e-12,
            )
            for x, v in zip(z.T, y.T)
        ])

    independent = regularized(0.)
    partial = regularized(shared)

    for b, mu in [
        (independent, 0.),
        (partial, shared),
    ]:
        gradient = (
            expit(z+b).sum(0)-y.sum(0)
            + LAMBDA*(b-mu)
        )

        require(
            np.max(np.abs(gradient)) < 1e-7,
            "Stationarity failure",
        )

    return np.stack([
        np.full(z.shape[1], shared),
        independent,
        partial,
    ])


def losses(y, p):
    q = np.clip(p, EPS, 1-EPS)
    return (
        (p-y)**2,
        -(y*np.log(q)+(1-y)*np.log1p(-q)),
    )


def verify():
    rng = np.random.default_rng(SEED)

    for n in (10, 100, 500):
        z = rng.normal(size=(n, 8))
        y = (rng.random(z.shape) < .03).astype(float)

        y[:, 0] = 0.
        y[:, 1] = 1.
        y[0, 2] = 1.

        b = fit(z, y)

        require(b.shape == (3, 8), "Offset dimensions")
        require(np.isfinite(b).all(), "Finite offsets")

        for method in b:
            q = expit(z+method)
            require(np.isfinite(q).all(), "Finite predictions")

            for j in range(z.shape[1]):
                np.testing.assert_array_equal(
                    np.argsort(z[:, j]),
                    np.argsort(q[:, j]),
                )

    b, n = losses(
        np.array([0., 1.]),
        np.array([.5, .5]),
    )

    np.testing.assert_allclose(b, .25)
    np.testing.assert_allclose(n, np.log(2))

    print("PASS | Zero-positive and all-positive columns")
    print("PASS | Regularized likelihood stationarity")
    print("PASS | Monotonicity and proper scoring rules")


verify()

manifest = json.loads((CAL / "manifest.json").read_text())

for name, expected in manifest["outputs"].items():
    require(
        digest(CAL / name) == expected,
        f"Hash mismatch: {name}",
    )

print("PASS | U13-E/F source hashes")

with np.load(
    CAL / "crossfit_predictions.npz",
    allow_pickle=False,
) as a:
    ids = a["ecg_id"]
    patient = a["patient_id"].reshape(-1)
    all_codes = a["codes"].astype(str)
    full_y = a["target"].astype(float)
    raw71 = a["raw"].astype(float)
    prior71 = a["calibrated"].astype(float)
    group = a["group"].reshape(-1)

with np.load(
    CAL / "calibration_parameters.npz",
    allow_pickle=False,
) as a:
    np.testing.assert_array_equal(
        all_codes, a["codes"]
    )
    supported = a["supported"].astype(bool)

rare = ~supported

require(rare.sum() == 36, "Rare statement count")
require(supported.sum() == 35, "Supported statement count")
require(full_y.shape == (2173, 71), "Cohort shape")
require(len(np.unique(patient)) == 1881, "Patient count")
require(np.isin(full_y, [0, 1]).all(), "Binary labels")

np.testing.assert_array_equal(
    prior71[:, rare], raw71[:, rare]
)

np.testing.assert_array_equal(
    np.unique(group), np.arange(5)
)

codes = all_codes[rare]
y = full_y[:, rare]
raw = raw71[:, rare]
z = logit(np.clip(raw, EPS, 1-EPS))

positive = np.array([
    len(np.unique(patient[y[:, j] == 1]))
    for j in range(len(codes))
])

require((positive < 20).all(), "Rare support definition")

raw_b, raw_n = losses(y, raw)

np.testing.assert_allclose(
    [raw_b.mean(), raw_n.mean()],
    [.01511303, .07008724],
    atol=1e-7,
)

print("PASS | Original limited-support scores reproduced")
print("ECGs:", len(ids))
print("Patients:", len(np.unique(patient)))
print("Rare statements:", len(codes))

print("\n=== U14-B1 | CROSSFITTED CALIBRATION ===")

pred = np.zeros((5, *raw.shape))
pred[0] = raw

offsets = np.zeros((5, 3, len(codes)))
rows = []

for k in range(5):
    tr = group != k
    te = ~tr

    require(
        not np.intersect1d(
            patient[tr], patient[te]
        ).size,
        "Patient leakage",
    )

    b = fit(z[tr], y[tr])
    offsets[k] = b

    prevalence = (
        y[tr].sum(0)+.5
    )/(tr.sum()+1.)

    pred[1, te, :] = prevalence

    for arm in range(3):
        pred[arm+2, te, :] = expit(z[te]+b[arm])

    zero = int((y[tr].sum(0) == 0).sum())

    print(
        "Group", k+1,
        "train", tr.sum(),
        "evaluation", te.sum(),
        "shared offset", round(b[0, 0], 6),
        "zero-positive columns", zero,
        flush=True,
    )

    for j, code in enumerate(codes):
        rows.append({
            "fold": k,
            "code": code,
            "positive_train": int(y[tr, j].sum()),
            "positive_eval": int(y[te, j].sum()),
            "prevalence": prevalence[j],
            "shared": b[0, j],
            "independent": b[1, j],
            "partial": b[2, j],
        })

pd.DataFrame(rows).to_csv(
    OUT / "offsets.csv", index=False
)

require(np.isfinite(pred).all(), "Nonfinite predictions")
require(((pred >= 0) & (pred <= 1)).all(),
        "Probability bounds")

brier, nll = losses(y[None, :, :], pred)

print("\n=== RARE36 | PROPER SCORES ===")

summary = []

for i, arm in enumerate(ARMS):
    skill = 1-brier[i].mean(0)/brier[1].mean(0)

    summary.append({
        "arm": arm,
        "Brier": brier[i].mean(),
        "NLL": nll[i].mean(),
        "median_skill": np.median(skill),
        "positive_skill": int((skill > 0).sum()),
        "mean_probability": pred[i].mean(),
        "observed_prevalence": y.mean(),
    })

summary = pd.DataFrame(summary)

print(summary.round(8).to_string(index=False))

summary.to_csv(
    OUT / "macro_rare.csv", index=False
)

detail = pd.DataFrame({
    "code": codes,
    "positive_patients": positive,
    "positive_ECGs": y.sum(0).astype(int),
    "prevalence": y.mean(0),
    "raw_mean": raw.mean(0),
    "partial_mean": pred[4].mean(0),
    "raw_brier": brier[0].mean(0),
    "null_brier": brier[1].mean(0),
    "partial_brier": brier[4].mean(0),
    "raw_skill": 1-brier[0].mean(0)/brier[1].mean(0),
    "partial_skill": 1-brier[4].mean(0)/brier[1].mean(0),
    "partial_nll": nll[4].mean(0),
})

detail.to_csv(
    OUT / "statement_calibration.csv", index=False
)

print("\n=== ALL 36 LIMITED-SUPPORT STATEMENTS ===")

print(
    detail.sort_values(
        "partial_skill", ascending=False
    )[[
        "code", "positive_patients", "prevalence",
        "raw_mean", "partial_mean",
        "raw_skill", "partial_skill",
    ]].round(6).to_string(index=False)
)

print("\n=== SUPPORT STRATA ===")

for label, mask in [
    ("1-4 patients", positive <= 4),
    ("5-9 patients", (positive >= 5) & (positive <= 9)),
    ("10-19 patients", positive >= 10),
]:
    if not mask.any():
        continue

    print("\n", label, "statements", int(mask.sum()))

    for i, arm in enumerate(ARMS):
        print(
            arm,
            "Brier", round(brier[i][:, mask].mean(), 8),
            "NLL", round(nll[i][:, mask].mean(), 8),
        )

print("\n=== U14-B2 | PAIRED STATISTICAL COMPARISONS ===")

names = []
columns = []

for i in (0, 1, 2, 3):
    for label, matrix in [
        ("Brier", brier),
        ("NLL", nll),
    ]:
        names.append(f"partial-{ARMS[i]} {label}")
        columns.append(
            (matrix[4]-matrix[i]).mean(1)
        )

delta = np.column_stack(columns)

users, inv = np.unique(
    patient, return_inverse=True
)

inv = inv.reshape(-1)
counts = np.bincount(inv)

totals = np.zeros((len(users), delta.shape[1]))
np.add.at(totals, inv, delta)

observed = delta.mean(0)

np.testing.assert_allclose(
    totals.sum(0)/counts.sum(),
    observed,
    atol=1e-12,
)


def bootstrap(seed):
    rng = np.random.default_rng(seed)
    result = np.empty((DRAWS//2, delta.shape[1]))

    for start in range(0, len(result), 50):
        n = min(50, len(result)-start)

        draw = rng.integers(
            0, len(users), size=(n, len(users))
        )

        result[start:start+n] = (
            totals[draw].sum(1)
            / counts[draw].sum(1)[:, None]
        )

    return result


print("Running 10,000 paired patient draws", flush=True)

with ThreadPoolExecutor(max_workers=2) as executor:
    boot = np.concatenate(
        list(executor.map(
            bootstrap, [SEED+1, SEED+2]
        ))
    )

require(
    boot.shape == (DRAWS, 8),
    "Bootstrap dimensions",
)

require(np.isfinite(boot).all(), "Bootstrap finite")

se = boot.std(0, ddof=1)
active = se > 1e-14

require(active.any(), "Degenerate bootstrap")

critical = np.quantile(
    np.max(
        np.abs(
            (boot[:, active]-observed[active])
            / se[active]
        ),
        axis=1,
    ),
    .95,
)

lower = observed-critical*se
upper = observed+critical*se

stats = pd.DataFrame({
    "contrast": names,
    "difference": observed,
    "lower": lower,
    "upper": upper,
    "outcome": np.select(
        [upper < 0, lower > 0],
        ["partial_better", "partial_worse"],
        default="unclear",
    ),
})

print("Simultaneous critical value:", critical)
print(stats.round(9).to_string(index=False))

stats.to_csv(
    OUT / "paired_statistics.csv", index=False
)

print("\n=== ALL 71 | COUNTERFACTUAL CALIBRATION ===")

proposal = prior71.copy()
proposal[:, rare] = pred[4]

np.testing.assert_array_equal(
    proposal[:, supported],
    prior71[:, supported],
)

for label, matrix in [
    ("raw71", raw71),
    ("existing35", prior71),
    ("proposed71", proposal),
]:
    b, n = losses(full_y, matrix)

    print(
        label,
        "Brier", round(b.mean(), 9),
        "NLL", round(n.mean(), 9),
    )

final = fit(z, y)

np.savez_compressed(
    OUT / "rare_calibration.npz",
    ecg_id=ids,
    patient_id=patient,
    codes=codes,
    target=y,
    arms=np.asarray(ARMS, dtype=str),
    predictions=pred,
    offsets=offsets,
    final_offsets=final,
    group=group,
    bootstrap=boot,
    proposed71=proposal,
    codes71=all_codes,
)

with np.load(
    OUT / "rare_calibration.npz",
    allow_pickle=False,
) as a:
    np.testing.assert_array_equal(
        a["predictions"], pred
    )

    np.testing.assert_array_equal(
        a["proposed71"][:, supported],
        prior71[:, supported]
    )

for name, expected in manifest["outputs"].items():
    require(
        digest(CAL / name) == expected,
        f"Source changed: {name}",
    )

record = {
    "status": "development_exploratory",
    "source": str(CAL),
    "source_hashes": manifest["outputs"],
    "seed": SEED,
    "draws": DRAWS,
    "lambda": LAMBDA,
    "arms": ARMS,
    "method": "regularized offsets around pooled offset",
    "prevalence_reference": "Jeffreys smoothed",
    "supported_unchanged": 35,
    "rare_evaluated": 36,
    "candidate_promoted": False,
    "limitations": [
        "previously defined development support strata",
        "fixed OOF losses in bootstrap",
        "rare endpoint uncertainty",
        "no independent validation",
    ],
    "outputs": {
        p.name: digest(p)
        for p in OUT.iterdir()
        if p.suffix in (".csv", ".npz", ".py")
    },
}

(OUT / "manifest.json").write_text(
    json.dumps(record, indent=2)+"\n"
)

print("\nPASS | Five patient-disjoint calibration partitions")
print("PASS | Five calibration policies")
print("PASS | Eight simultaneous contrasts")
print("PASS | 10,000 patient-clustered draws")
print("PASS | All 35 supported predictions preserved")
print("PASS | Original candidate unchanged")
print("PASS | No neural training")
print("PASS | No held-out evaluation")
print("DONE |", OUT)
