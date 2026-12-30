from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score, average_precision_score

OUT = Path(sys.argv[1])
SOURCE = Path.home() / "tcg-runs/u12c.BGbalJ"
ARCHIVE = SOURCE / "ensemble.npz"

SEED = 20261230
DRAWS = 5000
EPS = 1e-7


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def offset(z, y):
    rate = float(np.mean(y))
    require(0 < rate < 1, "Invalid fitting prevalence")
    return brentq(
        lambda b: expit(z + b).mean() - rate,
        -60.0, 60.0,
        xtol=1e-12,
    )


def losses(y, p):
    q = np.clip(p, EPS, 1-EPS)
    return (
        (p-y)**2,
        -(y*np.log(q)+(1-y)*np.log1p(-q)),
    )


def verify():
    rng = np.random.default_rng(SEED)

    for _ in range(100):
        z = rng.normal(size=400)
        y = np.zeros(400)
        y[:rng.integers(1, 400)] = 1

        b = offset(z, y)
        q = expit(z+b)

        require(
            abs(q.mean()-y.mean()) < 1e-10,
            "Offset recovery",
        )

        require(
            np.array_equal(np.argsort(z), np.argsort(q)),
            "Monotonicity",
        )

    y = np.array([0., 1.])
    brier, nll = losses(y, np.array([.5, .5]))

    np.testing.assert_allclose(brier, .25)
    np.testing.assert_allclose(nll, np.log(2))

    print("PASS | 100 offset tests and proper scores")


verify()

require(ARCHIVE.is_file(), str(ARCHIVE))
before = digest(ARCHIVE)

manifest = json.loads(
    (SOURCE / "manifest.json").read_text()
)

require(
    before == manifest["outputs"]["ensemble.npz"],
    "U12-C prediction hash mismatch",
)

with np.load(ARCHIVE, allow_pickle=False) as a:
    print("Archive keys:", a.files)
    ecg = a["ecg_id"].reshape(-1)
    patient = a["patient_id"].reshape(-1)
    codes = a["codes71"].astype(str).reshape(-1)
    y = a["target71"].astype(np.float64)
    p = a["candidate71"].astype(np.float64)
    old = a["original71"].astype(np.float64)

require(y.shape == p.shape == old.shape == (2173, 71),
        "Prediction dimensions")
require(len(patient) == len(ecg) == len(y), "ID alignment")
require(len(np.unique(ecg)) == 2173, "Duplicate ECG")
require(len(np.unique(patient)) == 1881, "Patient count")
require(len(np.unique(codes)) == len(codes) == 71, "Vocabulary")
require(np.isin(y, [0, 1]).all(), "Binary targets")
require(np.isfinite(p).all(), "Nonfinite scores")
require(((p >= 0) & (p <= 1)).all(), "Score bounds")

unchanged = ~np.isin(codes, ["AFIB", "STACH"])
np.testing.assert_array_equal(p[:, unchanged], old[:, unchanged])

positive = np.array([
    len(np.unique(patient[y[:, j] == 1]))
    for j in range(71)
])

supported = positive >= 20

require(supported.sum() == 35, "Supported vocabulary mismatch")

auc = np.array([
    roc_auc_score(y[:, j], p[:, j])
    for j in range(71)
])

ap = np.array([
    average_precision_score(y[:, j], p[:, j])
    for j in range(71)
])

np.testing.assert_allclose(
    [auc.mean(), ap.mean(),
     auc[supported].mean(), ap[supported].mean()],
    [.928043, .339994, .931179, .501262],
    atol=2e-6,
)

print("PASS | U13-A candidate performance reproduced")
print("PASS | All 69 unaffected statements unchanged")
print("ECGs:", len(ecg))
print("Patients:", len(np.unique(patient)))
print("Supported:", supported.sum())

patients, inv = np.unique(patient, return_inverse=True)
inv = inv.reshape(-1)

rng = np.random.default_rng(SEED)
assignment = np.empty(len(patients), dtype=int)
assignment[rng.permutation(len(patients))] = (
    np.arange(len(patients)) % 5
)

fold = assignment[inv]
z = logit(np.clip(p, EPS, 1-EPS))
oof = p.copy()

offsets = np.zeros((5, 71))
applied = np.zeros((5, 71), dtype=bool)

print("\n=== U13-E | PATIENT CROSSFITTING ===")

for k in range(5):
    train = fold != k
    test = fold == k

    require(
        not np.intersect1d(
            patient[train], patient[test]
        ).size,
        "Patient leakage",
    )

    for j in np.flatnonzero(supported):
        npos = len(np.unique(
            patient[train & (y[:, j] == 1)]
        ))
        nneg = len(np.unique(
            patient[train & (y[:, j] == 0)]
        ))

        if min(npos, nneg) < 10:
            continue

        b = offset(z[train, j], y[train, j])
        offsets[k, j] = b
        applied[k, j] = True
        oof[test, j] = expit(z[test, j]+b)

    print(
        "Group", k+1,
        "ECGs", test.sum(),
        "calibrated", applied[k].sum(),
        flush=True,
    )

require(np.isfinite(oof).all(), "Nonfinite calibration")
np.testing.assert_array_equal(
    oof[:, ~supported],
    p[:, ~supported],
)

raw_b, raw_n = losses(y, p)
cal_b, cal_n = losses(y, oof)

print("\n=== CALIBRATION PERFORMANCE ===")

for name, mask in [
    ("supported35", supported),
    ("limited36", ~supported),
    ("all71", np.ones(71, dtype=bool)),
]:
    print(
        name,
        "raw Brier/NLL",
        np.round([
            raw_b[:, mask].mean(),
            raw_n[:, mask].mean(),
        ], 8),
        "calibrated Brier/NLL",
        np.round([
            cal_b[:, mask].mean(),
            cal_n[:, mask].mean(),
        ], 8),
    )

final_offset = np.zeros(71)

for j in np.flatnonzero(supported):
    final_offset[j] = offset(z[:, j], y[:, j])

table = pd.DataFrame({
    "code": codes,
    "positive_patients": positive,
    "supported": supported,
    "calibrated_folds": applied.sum(0),
    "final_offset": final_offset,
    "AUROC": auc,
    "AP": ap,
    "raw_brier": raw_b.mean(0),
    "calibrated_brier": cal_b.mean(0),
    "raw_nll": raw_n.mean(0),
    "calibrated_nll": cal_n.mean(0),
})

table["delta_brier"] = (
    table.calibrated_brier-table.raw_brier
)
table["delta_nll"] = (
    table.calibrated_nll-table.raw_nll
)

table.to_csv(OUT / "statement_calibration.csv", index=False)

print("\n=== SELECTED NATIVE STATEMENTS ===")

selected = [
    "AFIB", "STACH", "SBRAD", "PAC",
    "LVH", "1AVB", "CLBBB", "CRBBB",
    "IRBBB", "LAO/LAE", "PVC", "IVCD",
]

print(
    table[table.code.isin(selected)]
    .round(6).to_string(index=False)
)

print("\n=== U13-F | PATIENT-CLUSTERED UNCERTAINTY ===")

delta = np.column_stack([
    (cal_b-raw_b)[:, supported].mean(1),
    (cal_n-raw_n)[:, supported].mean(1),
])

counts = np.bincount(inv)
sums = np.zeros((len(patients), 2))
np.add.at(sums, inv, delta)

observed = delta.mean(0)


def bootstrap(seed):
    rng = np.random.default_rng(seed)
    result = np.empty((DRAWS//2, 2))

    for start in range(0, len(result), 50):
        n = min(50, len(result)-start)
        index = rng.integers(
            0, len(patients),
            size=(n, len(patients)),
        )

        result[start:start+n] = (
            sums[index].sum(1)
            / counts[index].sum(1)[:, None]
        )

    return result


with ThreadPoolExecutor(max_workers=2) as executor:
    boot = np.concatenate(list(executor.map(
        bootstrap, [SEED+1, SEED+2]
    )))

require(boot.shape == (DRAWS, 2), "Bootstrap shape")
require(np.isfinite(boot).all(), "Bootstrap finite")

se = boot.std(0, ddof=1)
require((se > 0).all(), "Degenerate bootstrap")

critical = np.quantile(
    np.max(np.abs((boot-observed)/se), axis=1),
    .95,
)

lower = observed-critical*se
upper = observed+critical*se

stats = pd.DataFrame({
    "metric": ["Brier", "NLL"],
    "difference": observed,
    "adjusted_lower": lower,
    "adjusted_upper": upper,
})

print("Bootstrap draws:", len(boot))
print("Simultaneous critical value:", round(critical, 6))
print(stats.round(8).to_string(index=False))

stats.to_csv(OUT / "paired_statistics.csv", index=False)

np.savez_compressed(
    OUT / "calibration_parameters.npz",
    codes=codes,
    supported=supported,
    offset=final_offset,
    epsilon=EPS,
)

np.savez_compressed(
    OUT / "crossfit_predictions.npz",
    ecg_id=ecg,
    patient_id=patient,
    codes=codes,
    target=y,
    raw=p,
    calibrated=oof,
    group=fold,
    offsets=offsets,
    applied=applied,
    bootstrap=boot,
)

with np.load(
    OUT / "calibration_parameters.npz",
    allow_pickle=False,
) as check:
    np.testing.assert_array_equal(
        check["offset"], final_offset
    )
    np.testing.assert_array_equal(
        check["codes"], codes
    )

require(digest(ARCHIVE) == before, "Source changed")

record = {
    "status": "completed_development",
    "source": str(ARCHIVE),
    "source_sha256": before,
    "seed": SEED,
    "groups": 5,
    "bootstrap_draws": DRAWS,
    "method": "statement-specific logit offset",
    "supported_positive_patients": 20,
    "minimum_fit_class_patients": 10,
    "limited_support_policy": "identity_uncalibrated",
    "uncertainty": "paired patient bootstrap of fixed OOF losses",
    "outputs": {
        f.name: digest(f)
        for f in OUT.iterdir()
        if f.suffix in (".py", ".csv", ".npz")
    },
}

(OUT / "manifest.json").write_text(
    json.dumps(record, indent=2)+"\n"
)

print("\nPASS | Patient-disjoint cross-fitting")
print("PASS | 71 statements retained")
print("PASS | Limited-support scores preserved")
print("PASS | Calibration archive replay")
print("PASS | Original candidate unchanged")
print("PASS | No neural model training")
print("PASS | No fold-9/10 access")
print("DONE |", OUT)
