from pathlib import Path
import ast
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

OUT = Path(sys.argv[1])
R = Path.home() / "tcg-runs"

B1 = R / "u11b1-retry.6uorOK"
B2 = R / "u11b23.vezP2h"
U12 = R / "u12c.BGbalJ"
CAL = R / "u13ef.LpVx9a"

SEED = 20261231
DRAWS = 10000


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


inputs = {}


def load(path, keys):
    inputs[str(path)] = digest(path)
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in keys}


bm = json.loads((B1 / "manifest.json").read_text())
um = json.loads((U12 / "manifest.json").read_text())
cm = json.loads((CAL / "manifest.json").read_text())

require(
    digest(B1 / "paired_predictions.npz")
    == bm["output_sha256"],
    "Clinical archive hash",
)

require(
    digest(U12 / "ensemble.npz")
    == um["outputs"]["ensemble.npz"],
    "Candidate archive hash",
)

require(
    digest(CAL / "crossfit_predictions.npz")
    == cm["outputs"]["crossfit_predictions.npz"],
    "Calibration archive hash",
)

b = load(B1 / "paired_predictions.npz", [
    "ecg_id", "patient_id", "codes",
    "target", "ge_definite", "ge_any",
    "tcg_matched", "fold", "raw_score",
    "calibrated_score", "cuts",
])

u = load(U12 / "ensemble.npz", [
    "ecg_id", "patient_id", "codes71",
    "target71", "original71", "candidate71",
])

c = load(CAL / "crossfit_predictions.npz", [
    "ecg_id", "patient_id", "codes",
    "target", "raw", "calibrated",
])

for item in (u, c):
    for key in ("ecg_id", "patient_id"):
        np.testing.assert_array_equal(
            b[key], item[key]
        )

codes = b["codes"].astype(str)
all_codes = u["codes71"].astype(str)

np.testing.assert_array_equal(
    all_codes, c["codes"]
)

idx = np.array([
    list(all_codes).index(code)
    for code in codes
])

y = b["target"].astype(bool)
ge = b["ge_definite"].astype(bool)
ge_any = b["ge_any"].astype(bool)
old = b["tcg_matched"].astype(bool)
patients = b["patient_id"]
fold = b["fold"]

original = u["original71"][:, idx]
updated = u["candidate71"][:, idx]
calibrated = c["calibrated"][:, idx]

np.testing.assert_array_equal(
    y, u["target71"][:, idx]
)

np.testing.assert_array_equal(
    y, c["target"][:, idx]
)

np.testing.assert_allclose(
    updated, c["raw"][:, idx],
    atol=1e-9, rtol=1e-9,
)

require(y.shape == (2173, 12), "Cohort dimensions")
require(len(np.unique(patients)) == 1881,
        "Patient count")

same = ~np.isin(codes, ["AFIB", "STACH"])

np.testing.assert_array_equal(
    original[:, same], updated[:, same]
)

for k in np.unique(fold):
    require(
        np.intersect1d(
            patients[fold == k],
            patients[fold != k],
        ).size == 0,
        "Operating-point patient leakage",
    )

print("PASS | Original archive hashes")
print("PASS | All 12 clinical endpoints")
print("PASS | ECG and patient alignment")
print("PASS | Ten unaffected endpoints")
print("PASS | Historical fold isolation")

source = B2 / "analysis.py"
inputs[str(source)] = digest(source)

text = source.read_text()
tree = ast.parse(text)

wanted = {"check", "cutoff", "matched"}

nodes = [
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name in wanted
]

require(
    {n.name for n in nodes} == wanted,
    "Historical matching functions missing",
)

print("\n=== HISTORICAL MATCHING IMPLEMENTATION ===")

for node in nodes:
    print(ast.get_source_segment(text, node))

namespace = {
    "np": np,
    "pd": pd,
    "math": __import__("math"),
}

module = ast.Module(
    body=nodes,
    type_ignores=[],
)

exec(
    compile(module, str(source), "exec"),
    namespace,
)

matched = namespace["matched"]


def recover_decisions(value):
    if isinstance(value, dict):
        values = list(value.values())
    elif isinstance(value, (tuple, list)):
        values = list(value)
    else:
        values = [value]

    valid = []

    for item in values:
        arr = np.asarray(item)

        if (
            arr.shape == y.shape
            and np.isin(arr, [0, 1]).all()
        ):
            valid.append(arr.astype(bool))

    require(len(valid) == 1,
            "Expected one matched decision matrix")
    return valid[0]


replay = recover_decisions(
    matched(y, original, ge, fold)
)

np.testing.assert_array_equal(replay, old)

print("PASS | Historical clinical decisions reproduced")

new = recover_decisions(
    matched(y, updated, ge, fold)
)

np.testing.assert_array_equal(
    old[:, same], new[:, same]
)

print("PASS | Updated operating points")
print("PASS | Other ten decisions unchanged")


def metrics(y, pred):
    tp = (y & pred).sum(0)
    fn = (y & ~pred).sum(0)
    fp = (~y & pred).sum(0)
    tn = (~y & ~pred).sum(0)

    def divide(a, b):
        return np.divide(
            a, b,
            out=np.full(a.shape, np.nan, dtype=float),
            where=b > 0,
        )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "sensitivity": divide(tp, tp+fn),
        "specificity": divide(tn, tn+fp),
        "PPV": divide(tp, tp+fp),
        "F1": divide(2*tp, 2*tp+fp+fn),
    }


systems = {
    "GE_definite": ge,
    "GE_any": ge_any,
    "TCG_original": old,
    "TCG_updated": new,
}

rows = []

for name, pred in systems.items():
    values = metrics(y, pred)

    for j, code in enumerate(codes):
        rows.append({
            "system": name,
            "code": code,
            **{
                key: value[j]
                for key, value in values.items()
            },
        })

frame = pd.DataFrame(rows)

frame.to_csv(
    OUT / "clinical_operating_points.csv",
    index=False,
)

print("\n=== MACRO CLINICAL OPERATING POINTS ===")

summary = frame.groupby("system")[
    ["sensitivity", "specificity", "PPV", "F1"]
].mean()

print(summary.round(6).to_string())

summary.to_csv(OUT / "macro.csv")

np.testing.assert_allclose(
    summary.loc[
        "GE_definite", ["sensitivity", "specificity"]
    ].to_numpy(dtype=float),
    [.601203, .977558],
    atol=2e-6,
)

np.testing.assert_allclose(
    summary.loc[
        "TCG_original", ["sensitivity", "specificity"]
    ].to_numpy(dtype=float),
    [.545010, .976881],
    atol=2e-6,
)

print("PASS | Original macro comparison reproduced")

g = metrics(y, ge)
o = metrics(y, old)
n = metrics(y, new)

native = []

for j, code in enumerate(codes):
    native.append({
        "code": code,
        "positive": int(y[:, j].sum()),
        "AUROC": roc_auc_score(
            y[:, j], updated[:, j]
        ),
        "AP": average_precision_score(
            y[:, j], updated[:, j]
        ),
        "GE_TP": g["TP"][j],
        "old_TP": o["TP"][j],
        "new_TP": n["TP"][j],
        "GE_FP": g["FP"][j],
        "new_FP": n["FP"][j],
        "GE_sens": g["sensitivity"][j],
        "new_sens": n["sensitivity"][j],
        "delta_sens": (
            n["sensitivity"][j]
            - g["sensitivity"][j]
        ),
        "GE_spec": g["specificity"][j],
        "new_spec": n["specificity"][j],
    })

native = pd.DataFrame(native)

print("\n=== NATIVE DIAGNOSES ===")
print(native.round(5).to_string(index=False))

native.to_csv(
    OUT / "native_comparison.csv", index=False
)

print("\n=== CLINICAL DISAGREEMENT ===")

disagreement = []

for j, code in enumerate(codes):
    pos = y[:, j]

    disagreement.append({
        "code": code,
        "both_detected": int(
            (pos & ge[:, j] & new[:, j]).sum()
        ),
        "GE_only": int(
            (pos & ge[:, j] & ~new[:, j]).sum()
        ),
        "TCG_only": int(
            (pos & ~ge[:, j] & new[:, j]).sum()
        ),
        "both_missed": int(
            (pos & ~ge[:, j] & ~new[:, j]).sum()
        ),
    })

disagreement = pd.DataFrame(disagreement)

print(disagreement.to_string(index=False))

disagreement.to_csv(
    OUT / "disagreement.csv", index=False
)

print("\n=== PATIENT-CLUSTERED PAIRED STATISTICS ===")

users, inv = np.unique(
    patients, return_inverse=True
)
inv = inv.reshape(-1)

delta_ge = new.astype(float)-ge.astype(float)
delta_old = new.astype(float)-old.astype(float)

data = np.column_stack([
    y,
    ~y,
    delta_ge*y,
    -delta_ge*(~y),
    delta_old*y,
    -delta_old*(~y),
]).astype(float)

cluster = np.zeros((len(users), data.shape[1]))
np.add.at(cluster, inv, data)

np.testing.assert_allclose(
    cluster.sum(0), data.sum(0)
)


def contrasts(totals):
    pos, neg, gs, gp, os, op = np.split(
        totals, 6, axis=-1
    )

    require((pos > 0).all(), "Empty positive stratum")
    require((neg > 0).all(), "Empty negative stratum")

    sens = gs/pos
    spec = gp/neg

    return np.concatenate([
        sens.mean(-1, keepdims=True),
        spec.mean(-1, keepdims=True),
        (os/pos).mean(-1, keepdims=True),
        (op/neg).mean(-1, keepdims=True),
        sens,
        spec,
    ], axis=-1)


point = contrasts(cluster.sum(0))

rng = np.random.default_rng(SEED)

boot = np.empty((DRAWS, len(point)))

for start in range(0, DRAWS, 100):
    size = min(100, DRAWS-start)

    weights = rng.multinomial(
        len(users),
        np.full(len(users), 1/len(users)),
        size=size,
    ).astype(float)

    boot[start:start+size] = contrasts(
        weights @ cluster
    )

    if (start+size) % 1000 == 0:
        print(
            "Bootstrap", start+size, "/", DRAWS,
            flush=True,
        )

require(np.isfinite(boot).all(), "Nonfinite bootstrap")


def intervals(point, draws):
    se = draws.std(0, ddof=1)
    valid = se > 1e-14

    if valid.any():
        critical = np.quantile(
            np.max(
                np.abs(
                    (draws[:, valid]-point[valid])
                    / se[valid]
                ), axis=1
            ), .95
        )
    else:
        critical = 0.

    return (
        point-critical*se,
        point+critical*se,
        critical,
    )


low, high, critical = intervals(
    point[:4], boot[:, :4]
)

macro = pd.DataFrame({
    "comparison": [
        "updated-GE sensitivity",
        "updated-GE specificity",
        "updated-original sensitivity",
        "updated-original specificity",
    ],
    "difference": point[:4],
    "lower": low,
    "upper": high,
})

print("\n=== FOUR SIMULTANEOUS MACRO CONTRASTS ===")
print("Critical value:", critical)
print(macro.round(7).to_string(index=False))

macro.to_csv(
    OUT / "macro_contrasts.csv", index=False
)

lo, hi, crit = intervals(
    point[4:], boot[:, 4:]
)

native_stats = pd.DataFrame({
    "code": codes,
    "sens_delta": point[4:16],
    "sens_lower": lo[:12],
    "sens_upper": hi[:12],
    "spec_delta": point[16:28],
    "spec_lower": lo[12:],
    "spec_upper": hi[12:],
})

print("\n=== 24 SIMULTANEOUS NATIVE CONTRASTS ===")
print("Critical value:", crit)
print(native_stats.round(6).to_string(index=False))

native_stats.to_csv(
    OUT / "native_contrasts.csv", index=False
)

old_gap = (
    g["sensitivity"].mean()
    - o["sensitivity"].mean()
)

new_gap = (
    g["sensitivity"].mean()
    - n["sensitivity"].mean()
)

print("\n=== MACRO SENSITIVITY GAP ===")
print("Original gap pp:", round(100*old_gap, 5))
print("Updated gap pp:", round(100*new_gap, 5))

if old_gap > 0:
    print("Gap closed (%):",
          round(100*(old_gap-new_gap)/old_gap, 4))

print("\n=== UNWEIGHTED ENDPOINT COUNTS ===")
print("Higher sensitivity than GE:",
      int((native.delta_sens > 0).sum()))
print("Lower sensitivity than GE:",
      int((native.delta_sens < 0).sum()))

np.savez_compressed(
    OUT / "paired_predictions.npz",
    ecg_id=b["ecg_id"],
    patient_id=patients,
    codes=codes,
    target=y,
    ge=ge,
    ge_any=ge_any,
    original=old,
    updated=new,
    updated_score=updated,
    calibrated_score=calibrated,
    fold=fold,
    bootstrap=boot,
)

for name, expected in inputs.items():
    require(digest(Path(name)) == expected, name)

record = {
    "status": "completed_development",
    "inputs": inputs,
    "seed": SEED,
    "draws": DRAWS,
    "comparator": "GE 12SL definite",
    "matching": "historical U11-B2 cross-fitted FPR matching",
    "primary": "four paired macro contrasts",
    "secondary": "24 paired diagnosis contrasts",
    "limitations": [
        "development fold only",
        "PTB-XL annotation reference",
        "fixed cross-fitted decisions in bootstrap",
        "no independent clinical adjudication",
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

print("\nPASS | Historical comparison reproduced")
print("PASS | Updated 12-diagnosis comparison")
print("PASS | 10,000 paired patient draws")
print("PASS | Original files unchanged")
print("PASS | No model fitting")
print("PASS | Development cohort only")
print("DONE |", OUT)
