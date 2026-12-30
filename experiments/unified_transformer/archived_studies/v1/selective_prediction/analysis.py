from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

OUT = Path(sys.argv[1])
R = Path.home() / "tcg-runs"

H5 = R / "r2c3h5.bHWvfx"
CAL = R / "u13ef.LpVx9a"
AF = R / "u12c.BGbalJ"
ST = R / "u11c2r.2hi92b" / "replication"

SEED = 20261231
DRAWS = 5000
EPS = 1e-12
inputs = {}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, keys):
    inputs[str(path)] = digest(path)
    with np.load(path, allow_pickle=False) as a:
        return {key: a[key] for key in keys}


def entropy(p):
    q = np.clip(p, EPS, 1-EPS)
    return -q*np.log(q)-(1-q)*np.log1p(-q)


def review(s, k):
    s = np.asarray(s, dtype=float)
    require(np.isfinite(s).all(), "Nonfinite uncertainty")
    require(0 < k < len(s), "Invalid review budget")

    t = np.sort(s, axis=0)[-k]
    w = (s > t).astype(float)
    tied = s == t

    w += tied*((k-w.sum(0))/tied.sum(0))

    np.testing.assert_allclose(
        w.sum(0), k, atol=1e-8
    )
    return w


def verify():
    x = np.ones(2173)
    np.testing.assert_allclose(
        review(x, 217), 217/2173
    )

    x = np.arange(100, dtype=float)
    w = review(x, 10)

    np.testing.assert_array_equal(
        w, np.r_[np.zeros(90), np.ones(10)]
    )

    np.testing.assert_allclose(
        entropy(np.array([.5])), np.log(2)
    )

    rng = np.random.default_rng(SEED)
    x = rng.integers(0, 20, (2173, 35))
    review(x, 217)

    print("PASS | Entropy, tied budgets and review selection")


verify()

hm = json.loads((H5 / "candidate_manifest.json").read_text())
cm = json.loads((CAL / "manifest.json").read_text())
am = json.loads((AF / "manifest.json").read_text())

require(
    digest(H5 / "candidate_scores.npz")
    == hm["prediction_sha256"],
    "H5 hash",
)

require(
    digest(AF / "ensemble.npz")
    == am["outputs"]["ensemble.npz"],
    "U12-C hash",
)

for name, expected in cm["outputs"].items():
    require(digest(CAL / name) == expected, name)

h = load(H5 / "candidate_scores.npz", [
    "ecg_id", "patient_id", "codes", "target",
    "member_logits", "encoder_fusion_seeds", "arms",
    "candidate5_scores",
])

c = load(CAL / "crossfit_predictions.npz", [
    "ecg_id", "patient_id", "codes", "target",
    "raw", "calibrated",
])

a = load(AF / "ensemble.npz", [
    "ecg_id", "patient_id", "codes71",
    "target71", "candidate71", "original71",
])

support = load(CAL / "calibration_parameters.npz", [
    "codes", "supported",
])

ids = h["ecg_id"]
patient = h["patient_id"]
codes = h["codes"].astype(str)
y = h["target"].astype(float)
pairs = h["encoder_fusion_seeds"]

for z in (c, a):
    np.testing.assert_array_equal(ids, z["ecg_id"])
    np.testing.assert_array_equal(patient, z["patient_id"])

np.testing.assert_array_equal(codes, c["codes"])
np.testing.assert_array_equal(codes, a["codes71"])
np.testing.assert_array_equal(codes, support["codes"])
np.testing.assert_array_equal(y, c["target"])
np.testing.assert_array_equal(y, a["target71"])

np.testing.assert_allclose(
    c["raw"], a["candidate71"],
    atol=1e-9, rtol=1e-9,
)

arm = list(h["arms"].astype(str)).index("real")
m = h["member_logits"][:, arm].astype(float).copy()

require(m.shape == (5, 2173, 71), "Member shape")
require(len(np.unique(patient)) == 1881, "Patient count")

np.testing.assert_allclose(
    expit(m).mean(0),
    a["original71"],
    atol=2e-7, rtol=2e-7,
)

print("PASS | H5 and consolidated candidate replay")
print("Member pairs:", pairs.tolist())

print("\n=== U14-A3 | UPDATED MEMBER RECONSTRUCTION ===")

for code, root, pilot in [
    ("AFIB", AF, R / "u12ab.1MLts2" / "pilot"),
    ("STACH", ST, R / "u11c1.J1007V"),
]:
    j = list(codes).index(code)

    for i, (enc, fusion) in enumerate(pairs):
        enc = int(enc)
        fusion = int(fusion)

        folder = pilot if enc == 43 else root / f"member{enc}"
        path = folder / "predictions.npz"

        z = load(path, [
            "ecg_id", "patient_id", "codes",
            "target", "arms", "member_logits",
        ])

        np.testing.assert_array_equal(ids, z["ecg_id"])
        np.testing.assert_array_equal(patient, z["patient_id"])

        labels = z["codes"].astype(str).tolist()
        arms = z["arms"].astype(str).tolist()

        k = labels.index(code)
        frozen = arms.index("frozen")
        updated = arms.index("real_tail")

        np.testing.assert_array_equal(
            y[:, j], z["target"][:, k]
        )

        np.testing.assert_allclose(
            m[i, :, j],
            z["member_logits"][frozen, :, k],
            atol=1e-5, rtol=1e-5,
        )

        m[i, :, j] = z["member_logits"][updated, :, k]

        print("PASS |", code, enc, fusion)

members = expit(m)
mean = members.mean(0)

require(np.isfinite(m).all(), "Nonfinite members")

np.testing.assert_allclose(
    mean, a["candidate71"],
    atol=2e-7, rtol=2e-7,
)

print("PASS | All 71 updated ensemble outputs")
print("Maximum replay error:",
      np.max(np.abs(mean-a["candidate71"])))

keep = support["supported"].astype(bool)
require(keep.sum() == 35, "Support mismatch")

codes = codes[keep]
y = y[:, keep]
p = c["calibrated"][:, keep]
m = m[:, :, keep]
members = members[:, :, keep]

np.testing.assert_allclose(
    ((p-y)**2).mean(), .02883353, atol=1e-7
)

u = {
    "entropy": entropy(p),
    "probability_sd": members.std(0),
    "JS": np.maximum(
        entropy(members.mean(0))
        - entropy(members).mean(0), 0.
    ),
    "logit_sd": m.std(0),
}

pred = p >= .5
truth = y.astype(bool)
fp = pred & ~truth
fn = ~pred & truth
errors = fp | fn
loss = (p-y)**2

print("PASS | All 35 supported statements")
print("ECGs:", len(ids))
print("Patients:", len(np.unique(patient)))
print("Classification errors:", errors.sum())
print("False positives:", fp.sum())
print("False negatives:", fn.sum())


def statement_analysis():
    rows = []
    union = []

    for name, values in u.items():
        w = review(values, 217)

        union.append({
            "method": name,
            "expected_review_fraction":
                np.mean(1-np.prod(1-w, axis=1)),
            "any_nonzero_review_weight":
                np.mean((w > 0).any(axis=1)),
        })

        for j, code in enumerate(codes):
            e = errors[:, j]
            score = values[:, j]

            auc = (
                roc_auc_score(e, score)
                if np.unique(e).size == 2 else np.nan
            )

            weight = w[:, j]

            rows.append({
                "code": code,
                "method": name,
                "positive": int(y[:, j].sum()),
                "error_AUROC": auc,
                "error_capture":
                    np.dot(weight, e)/max(e.sum(), 1),
                "positive_retention":
                    np.average(
                        1-weight, weights=y[:, j]
                    ),
                "retained_brier":
                    np.average(
                        loss[:, j], weights=1-weight
                    ),
            })

    frame = pd.DataFrame(rows)
    workload = pd.DataFrame(union)

    frame.to_csv(OUT / "statement_review.csv", index=False)
    workload.to_csv(OUT / "review_union.csv", index=False)

    return frame, workload


def whole_record_analysis():
    scores = {
        "entropy_sum": u["entropy"].sum(1),
        "entropy_max": u["entropy"].max(1),
        "probability_sd_sum": u["probability_sd"].sum(1),
        "JS_sum": u["JS"].sum(1),
        "logit_sd_sum": u["logit_sd"].sum(1),
        "expected_errors": np.minimum(p, 1-p).sum(1),
    }

    rows = []
    weights = {}

    for budget in [.05, .10, .20, .30]:
        k = int(round(len(ids)*budget))

        for name, score in scores.items():
            w = review(score, k)

            if budget == .10:
                weights[name] = w

            rows.append({
                "method": name,
                "budget": budget,
                "review_ECGs": k,
                "error_capture":
                    np.dot(w, errors.sum(1))/errors.sum(),
                "FP_capture":
                    np.dot(w, fp.sum(1))/fp.sum(),
                "FN_capture":
                    np.dot(w, fn.sum(1))/fn.sum(),
                "positive_retention":
                    np.dot(1-w, y.sum(1))/y.sum(),
                "retained_brier":
                    np.average(
                        loss.mean(1), weights=1-w
                    ),
                "error_ECG_capture":
                    np.dot(w, errors.any(1))
                    / errors.any(1).sum(),
            })

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "whole_ecg_review.csv", index=False)

    return result, weights


print("\n=== PARALLEL U14-A4 + U14-A5 ===")

with ThreadPoolExecutor(max_workers=2) as executor:
    first = executor.submit(statement_analysis)
    second = executor.submit(whole_record_analysis)

    statements, workload = first.result()
    whole, weights = second.result()

print("\n=== U14-A4 | ALL 35 STATEMENTS ===")

print(
    statements.groupby("method")[
        ["error_AUROC", "error_capture",
         "positive_retention", "retained_brier"]
    ].mean().round(6).to_string()
)

print("\n=== UPDATED AFIB AND STACH ===")

print(
    statements[
        statements.code.isin(["AFIB", "STACH"])
    ].round(6).to_string(index=False)
)

print("\n=== RECORDING WORKLOAD FROM STATEMENT FLAGS ===")
print(workload.round(6).to_string(index=False))

print("\n=== U14-A5 | WHOLE ECG REVIEW ===")
print(whole.round(6).to_string(index=False))

print("\n=== PAIRED ERROR CAPTURE | 10% ECG REVIEW ===")

names = [
    "probability_sd_sum",
    "JS_sum",
    "logit_sd_sum",
    "expected_errors",
    "entropy_max",
]

reference = weights["entropy_sum"]
err = errors.sum(1).astype(float)

difference = np.column_stack([
    (weights[name]-reference)*err
    for name in names
])

users, inv = np.unique(patient, return_inverse=True)
inv = inv.reshape(-1)

totals = np.zeros((len(users), len(names)))
np.add.at(totals, inv, difference)

denom = np.bincount(inv, weights=err)
observed = difference.sum(0)/err.sum()

rng = np.random.default_rng(SEED)
boot = np.empty((DRAWS, len(names)))

for start in range(0, DRAWS, 50):
    n = min(50, DRAWS-start)

    draw = rng.integers(
        0, len(users), size=(n, len(users))
    )

    d = denom[draw].sum(1)
    require((d > 0).all(), "Empty error bootstrap")

    boot[start:start+n] = (
        totals[draw].sum(1)/d[:, None]
    )

    if (start+n) % 1000 == 0:
        print("Bootstrap", start+n, "/", DRAWS,
              flush=True)

se = boot.std(0, ddof=1)
active = se > 1e-14

critical = (
    np.quantile(
        np.max(
            np.abs(
                (boot[:, active]-observed[active])
                / se[active]
            ), axis=1
        ), .95
    )
    if active.any() else 0.
)

summary = pd.DataFrame({
    "method": names,
    "difference_vs_entropy_sum": observed,
    "lower": observed-critical*se,
    "upper": observed+critical*se,
})

summary.to_csv(OUT / "paired_capture.csv", index=False)

print("Adjusted critical value:", critical)
print(summary.round(6).to_string(index=False))

np.savez_compressed(
    OUT / "unified_uncertainty.npz",
    ecg_id=ids,
    patient_id=patient,
    codes=codes,
    target=y,
    calibrated=p,
    member_logits=m,
    member_probabilities=members,
    member_pairs=pairs,
    bootstrap=boot,
    **u,
)

for name, expected in inputs.items():
    require(digest(Path(name)) == expected, name)

record = {
    "status": "development_exploratory",
    "inputs": inputs,
    "seed": SEED,
    "draws": DRAWS,
    "supported": 35,
    "decision_threshold": .5,
    "reference": "entropy_sum",
    "primary_budget": .10,
    "bootstrap": "patient-clustered fixed review weights",
    "limitations": [
        "fold 8 development",
        "fixed exploratory decision threshold",
        "uncalibrated individual member dispersion",
        "review capture does not imply corrected diagnoses",
    ],
    "outputs": {
        f.name: digest(f)
        for f in OUT.iterdir()
        if f.suffix in (".csv", ".npz", ".py")
    },
}

(OUT / "manifest.json").write_text(
    json.dumps(record, indent=2)+"\n"
)

print("\nPASS | Complete updated ensemble reconstructed")
print("PASS | 35 supported native statements")
print("PASS | Four statement uncertainty measures")
print("PASS | Six ECG review strategies")
print("PASS | Five simultaneous paired contrasts")
print("PASS | Original artifacts unchanged")
print("PASS | No neural training or held-out evaluation")
print("DONE |", OUT)
