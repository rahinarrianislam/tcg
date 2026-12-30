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
R = Path.home() / "tcg-runs"
B = R / "u14b12.Pq8cj7"
C = R / "u13ef.LpVx9a"

SEED = 20270101
DRAWS = 10000
EPS = 1e-7
W = 25.
FIXED = -np.log(W)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def losses(y, p):
    q = np.clip(p, EPS, 1-EPS)

    return (
        (p-y)**2,
        -(y*np.log(q)+(1-y)*np.log1p(-q)),
    )


def pooled(z, y):
    require(0 < y.sum() < y.size, "Pooled support")

    return brentq(
        lambda b: expit(z+b).sum()-y.sum(),
        -60., 60.,
        xtol=1e-12,
    )


def verify():
    rng = np.random.default_rng(SEED)

    for w in [1., 2., 5., 10., 25., 50.]:
        p = rng.uniform(.00001, .99999, 1000)
        q = w*p/(1-p+w*p)

        restored = expit(logit(q)-np.log(w))
        direct = q/(w-(w-1)*q)

        np.testing.assert_allclose(
            restored, p, atol=1e-12
        )

        np.testing.assert_allclose(
            direct, p, atol=1e-12
        )

        gradient = (
            (1-p)*q-w*p*(1-q)
        )

        np.testing.assert_allclose(
            gradient, 0., atol=1e-12
        )

    for _ in range(50):
        z = rng.normal(-2., 1., (100, 36))
        y = (rng.random(z.shape) < .005).astype(float)
        y[0, 0] = 1.

        b = pooled(z, y)

        np.testing.assert_allclose(
            expit(z+b).sum(),
            y.sum(),
            atol=1e-8,
        )

    print("PASS | 6,000 analytical inversion tests")
    print("PASS | Weighted BCE stationarity")
    print("PASS | 50 pooled offset tests")


verify()

inputs = {}

for folder in [B, C]:
    manifest = json.loads(
        (folder / "manifest.json").read_text()
    )

    for name, expected in manifest["outputs"].items():
        path = folder / name
        actual = digest(path)

        require(actual == expected, str(path))
        inputs[str(path)] = actual

print("PASS | U14-B1/B2 and U13-E/F source hashes")

with np.load(
    B / "rare_calibration.npz",
    allow_pickle=False,
) as a:
    ids = a["ecg_id"]
    patient = a["patient_id"].reshape(-1)
    codes = a["codes"].astype(str)
    y = a["target"].astype(float)
    group = a["group"].reshape(-1)
    arms = a["arms"].astype(str).tolist()
    previous = a["predictions"].astype(float)
    offsets = a["offsets"].astype(float)
    prior_proposal = a["proposed71"].astype(float)

with np.load(
    C / "crossfit_predictions.npz",
    allow_pickle=False,
) as a:
    np.testing.assert_array_equal(ids, a["ecg_id"])
    np.testing.assert_array_equal(patient, a["patient_id"])
    np.testing.assert_array_equal(group, a["group"])

    all_codes = a["codes"].astype(str)
    full_y = a["target"].astype(float)
    raw71 = a["raw"].astype(float)
    calibrated35 = a["calibrated"].astype(float)

with np.load(
    C / "calibration_parameters.npz",
    allow_pickle=False,
) as a:
    np.testing.assert_array_equal(all_codes, a["codes"])
    supported = a["supported"].astype(bool)
    supported_offsets = a["offset"].astype(float)

rare = ~supported

np.testing.assert_array_equal(
    all_codes[rare], codes
)

np.testing.assert_array_equal(
    full_y[:, rare], y
)

require(y.shape == (2173, 36), "Rare cohort shape")
require(full_y.shape == (2173, 71), "Full cohort shape")
require(len(np.unique(patient)) == 1881, "Patient count")

raw = previous[arms.index("raw")]
shared = previous[arms.index("shared")]
partial = previous[arms.index("partial")]
independent = previous[arms.index("independent")]
prevalence = previous[arms.index("prevalence")]

np.testing.assert_array_equal(raw71[:, rare], raw)

z = logit(np.clip(raw, EPS, 1-EPS))

analytical = expit(z+FIXED)

np.testing.assert_allclose(
    analytical,
    np.clip(raw, EPS, 1-EPS)
    / (W-(W-1)*np.clip(raw, EPS, 1-EPS)),
    atol=1e-12,
)

print("\n=== U14-B3 | OFFSET MECHANISM ===")
print("Analytical offset:", FIXED)

replay = np.zeros_like(shared)
offset_rows = []

for k in range(5):
    tr = group != k
    te = group == k

    require(
        not np.intersect1d(
            patient[tr], patient[te]
        ).size,
        "Patient leakage",
    )

    b = pooled(z[tr], y[tr])

    np.testing.assert_allclose(
        offsets[k, 0], b, atol=1e-9
    )

    replay[te] = expit(z[te]+b)

    offset_rows.append({
        "group": k,
        "offset": b,
        "analytical": FIXED,
        "difference": b-FIXED,
        "implied_weight": np.exp(-b),
    })

np.testing.assert_allclose(
    replay, shared, atol=1e-10
)

offset_table = pd.DataFrame(offset_rows)
print(offset_table.round(8).to_string(index=False))

offset_table.to_csv(
    OUT / "offset_audit.csv", index=False
)

print("PASS | Empirical shared calibration reproduced")
print("PASS | Analytical probability identity")

methods = {
    "raw": raw,
    "prevalence": prevalence,
    "analytical25": analytical,
    "shared": shared,
    "independent": independent,
    "partial": partial,
}

scores = {
    name: losses(y, p)
    for name, p in methods.items()
}

null = scores["prevalence"][0].mean(0)

summary = []
details = []

for name, p in methods.items():
    brier, nll = scores[name]
    skill = 1-brier.mean(0)/null

    summary.append({
        "method": name,
        "Brier": brier.mean(),
        "NLL": nll.mean(),
        "mean_probability": p.mean(),
        "prevalence": y.mean(),
        "median_skill": np.median(skill),
        "positive_skill": int((skill > 0).sum()),
    })

    for j, code in enumerate(codes):
        details.append({
            "method": name,
            "code": code,
            "positive_patients": len(
                np.unique(patient[y[:, j] == 1])
            ),
            "observed": y[:, j].mean(),
            "predicted": p[:, j].mean(),
            "Brier": brier[:, j].mean(),
            "NLL": nll[:, j].mean(),
            "skill": skill[j],
        })

summary = pd.DataFrame(summary)
details = pd.DataFrame(details)

print("\n=== RARE36 | ANALYTICAL COMPARISON ===")
print(summary.round(9).to_string(index=False))

summary.to_csv(
    OUT / "rare_summary.csv", index=False
)

details.to_csv(
    OUT / "rare_statements.csv", index=False
)

np.testing.assert_allclose(
    [
        scores["shared"][0].mean(),
        scores["shared"][1].mean(),
    ],
    [.003557, .017119],
    atol=1e-6,
)

print("\n=== RARE STATEMENT BRIER SKILL ===")

print(
    details.pivot(
        index="code",
        columns="method",
        values="skill",
    )[[
        "analytical25", "shared",
        "independent", "partial"
    ]].round(5).to_string()
)

print("\n=== U14-B4 | ALL 71 STATEMENTS ===")

candidate_shared = calibrated35.copy()
candidate_fixed = calibrated35.copy()

candidate_shared[:, rare] = shared
candidate_fixed[:, rare] = analytical

for matrix in [candidate_shared, candidate_fixed]:
    np.testing.assert_array_equal(
        matrix[:, supported],
        calibrated35[:, supported],
    )

full_methods = {
    "raw71": raw71,
    "existing35": calibrated35,
    "partial71": prior_proposal,
    "analytical71": candidate_fixed,
    "shared71": candidate_shared,
}

full_rows = []

for name, p in full_methods.items():
    brier, nll = losses(full_y, p)

    full_rows.append({
        "method": name,
        "Brier": brier.mean(),
        "NLL": nll.mean(),
    })

full = pd.DataFrame(full_rows)

print(full.round(10).to_string(index=False))

full.to_csv(
    OUT / "all71_summary.csv", index=False
)

np.testing.assert_allclose(
    full.loc[
        full.method == "partial71", ["Brier", "NLL"]
    ].to_numpy()[0],
    [.016032529, .059492009],
    atol=1e-8,
)

print("PASS | Prior all-71 proposal reproduced")

print("\n=== PAIRED PATIENT-CLUSTERED STATISTICS ===")

names = []
columns = []

for reference in [
    "raw", "prevalence", "analytical25",
    "independent", "partial",
]:
    for k, label in enumerate(["Brier", "NLL"]):
        columns.append(
            (
                scores["shared"][k]
                - scores[reference][k]
            ).mean(1)
        )

        names.append(f"shared-{reference} {label}")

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
    observed, atol=1e-12
)


def bootstrap(seed):
    rng = np.random.default_rng(seed)
    result = np.empty((DRAWS//2, delta.shape[1]))

    for start in range(0, len(result), 50):
        n = min(50, len(result)-start)

        draw = rng.integers(
            0, len(users),
            size=(n, len(users)),
        )

        result[start:start+n] = (
            totals[draw].sum(1)
            / counts[draw].sum(1)[:, None]
        )

    return result


print("Running 10,000 paired draws", flush=True)

with ThreadPoolExecutor(max_workers=2) as executor:
    boot = np.concatenate(
        list(executor.map(
            bootstrap,
            [SEED+1, SEED+2],
        ))
    )

require(boot.shape == (DRAWS, 10), "Bootstrap shape")
require(np.isfinite(boot).all(), "Nonfinite draws")

se = boot.std(0, ddof=1)
active = se > 1e-14

require(active.any(), "Degenerate bootstrap")

critical = np.quantile(
    np.max(
        np.abs(
            (boot[:, active]-observed[active])
            / se[active]
        ), axis=1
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
        ["shared_better", "shared_worse"],
        default="unclear",
    ),
})

print("Simultaneous critical value:", critical)
print(stats.round(10).to_string(index=False))

stats.to_csv(
    OUT / "paired_statistics.csv", index=False
)

final_shared = pooled(z, y)

offset_shared = supported_offsets.copy()
offset_fixed = supported_offsets.copy()

offset_shared[rare] = final_shared
offset_fixed[rare] = FIXED

print("\n=== FINAL DEVELOPMENT OFFSET PARAMETERS ===")
print("Shared fitted offset:", final_shared)
print("Implied positive weight:", np.exp(-final_shared))
print("Analytical reference:", FIXED)

np.savez_compressed(
    OUT / "candidate_calibration.npz",
    ecg_id=ids,
    patient_id=patient,
    codes=all_codes,
    supported=supported,
    target=full_y,
    raw=raw71,
    shared_oof=candidate_shared,
    analytical_oof=candidate_fixed,
    shared_offset=offset_shared,
    analytical_offset=offset_fixed,
    epsilon=EPS,
    group=group,
    bootstrap=boot,
)

with np.load(
    OUT / "candidate_calibration.npz",
    allow_pickle=False,
) as a:
    np.testing.assert_array_equal(
        a["shared_oof"], candidate_shared
    )

    np.testing.assert_array_equal(
        a["analytical_offset"], offset_fixed
    )

for path, expected in inputs.items():
    require(digest(Path(path)) == expected, path)

record = {
    "status": "development_exploratory",
    "inputs": inputs,
    "seed": SEED,
    "draws": DRAWS,
    "fixed_weight_reference": W,
    "shared_offset": float(final_shared),
    "supported": 35,
    "limited_support": 36,
    "candidate_promoted": False,
    "limitations": [
        "fixed out-of-fold prediction bootstrap",
        "post hoc analytical hypothesis",
        "individual training weights not independently verified",
        "rare endpoints remain limited support",
        "no external validation",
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

print("\nPASS | Analytical and empirical calibration")
print("PASS | Ten simultaneous contrasts")
print("PASS | All 71 statements accounted for")
print("PASS | All 35 supported predictions unchanged")
print("PASS | Original archives preserved")
print("PASS | No neural model fitting")
print("PASS | No fold-9/10 access")
print("DONE |", OUT)
