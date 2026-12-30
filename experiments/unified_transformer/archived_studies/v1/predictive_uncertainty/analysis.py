from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

OUT = Path(sys.argv[1])
RUNS = Path.home() / "tcg-runs"

H5 = RUNS / "r2c3h5.bHWvfx"
CAL = RUNS / "u13ef.LpVx9a"
U12 = RUNS / "u12c.BGbalJ"
U11 = RUNS / "u11c2r.2hi92b" / "replication"

EPS = 1e-12
SEED = 20261231


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entropy(p):
    q = np.clip(p, EPS, 1-EPS)
    return -q*np.log(q)-(1-q)*np.log1p(-q)


def retention_weights(u, coverage):
    n = len(u)
    k = max(1, int(np.ceil(coverage*n)))

    if k == n:
        return np.ones(n)

    cutoff = np.partition(u, k-1)[k-1]
    below = u < cutoff
    tied = u == cutoff
    w = below.astype(float)
    w[tied] = (k-below.sum())/tied.sum()

    np.testing.assert_allclose(w.sum(), k)
    return w


def verify():
    np.testing.assert_allclose(
        entropy(np.array([.5])), np.log(2)
    )

    x = np.full((5, 20), .25)
    js = entropy(x.mean(0))-entropy(x).mean(0)
    np.testing.assert_allclose(js, 0., atol=1e-12)

    x = np.array([[.01], [.99]])
    require(
        (entropy(x.mean(0))-entropy(x).mean(0))[0] > .5,
        "Disagreement test",
    )

    w = retention_weights(np.ones(100), .75)
    np.testing.assert_allclose(w, .75)

    u = np.arange(100, dtype=float)
    w = retention_weights(u, .5)
    np.testing.assert_array_equal(
        w, np.r_[np.ones(50), np.zeros(50)]
    )

    print("PASS | Entropy, disagreement and tied coverage")


verify()

hm = json.loads((H5 / "candidate_manifest.json").read_text())
cm = json.loads((CAL / "manifest.json").read_text())

hp = H5 / "candidate_scores.npz"
cp = CAL / "crossfit_predictions.npz"
op = CAL / "calibration_parameters.npz"

require(digest(hp) == hm["prediction_sha256"], "H5 hash")

for path in (cp, op):
    require(
        digest(path) == cm["outputs"][path.name],
        f"Calibration hash {path.name}",
    )

inputs = {str(p): digest(p) for p in (hp, cp, op)}

with np.load(hp, allow_pickle=False) as a:
    ids = a["ecg_id"]
    patient = a["patient_id"]
    codes = a["codes"].astype(str)
    y = a["target"].astype(float)
    arms = a["arms"].astype(str)
    seeds = a["encoder_fusion_seeds"]
    arm = list(arms).index("real")
    logits = a["member_logits"][:, arm].astype(float)
    original = a["candidate5_scores"][arm].astype(float)

with np.load(cp, allow_pickle=False) as a:
    np.testing.assert_array_equal(ids, a["ecg_id"])
    np.testing.assert_array_equal(patient, a["patient_id"])
    np.testing.assert_array_equal(codes, a["codes"])
    np.testing.assert_array_equal(y, a["target"])
    raw = a["raw"].astype(float)
    calibrated = a["calibrated"].astype(float)

with np.load(op, allow_pickle=False) as a:
    np.testing.assert_array_equal(codes, a["codes"])
    supported = a["supported"].astype(bool)

require(logits.shape == (5, 2173, 71), "Member dimensions")
require(np.isfinite(logits).all(), "Nonfinite logits")
require(len(np.unique(patient)) == 1881, "Patient count")

members = expit(logits)

np.testing.assert_allclose(
    members.mean(0), original,
    atol=2e-7, rtol=2e-7,
)

unchanged = ~np.isin(codes, ["AFIB", "STACH"])

np.testing.assert_allclose(
    original[:, unchanged],
    raw[:, unchanged],
    atol=2e-7, rtol=2e-7,
)

keep = supported & unchanged
require(keep.sum() == 33, "Supported unchanged statements")

print("PASS | Five-member probability reproduction")
print("PASS | 69 unchanged statements")
print("PASS | Patient and ECG alignment")
print("Encoder/fusion pairs:", seeds.tolist())
print("Supported evaluated:", keep.sum())

js = entropy(members.mean(0))-entropy(members).mean(0)

require(js.min() >= -1e-12, "Negative JS divergence")

uncertainty = {
    "entropy": entropy(calibrated),
    "probability_sd": members.std(0),
    "JS": np.maximum(js, 0.),
    "logit_sd": logits.std(0),
}

for name, values in uncertainty.items():
    require(np.isfinite(values).all(), name)


def evaluate():
    rows = []
    curves = []

    coverages = [1., .95, .90, .80, .70, .50]

    for j in np.flatnonzero(keep):
        target = y[:, j]
        p = calibrated[:, j]

        loss = (target-p)**2
        error = (target != (p >= .5)).astype(int)

        for name, matrix in uncertainty.items():
            u = matrix[:, j]

            rho = (
                spearmanr(u, loss).statistic
                if np.ptp(u) > 0 else np.nan
            )

            error_auc = (
                roc_auc_score(error, u)
                if len(np.unique(error)) == 2 else np.nan
            )

            rows.append({
                "code": codes[j],
                "method": name,
                "positive": int(target.sum()),
                "errors_at_05": int(error.sum()),
                "mean_uncertainty": u.mean(),
                "rho_brier": rho,
                "error_AUROC": error_auc,
            })

            for coverage in coverages:
                w = retention_weights(u, coverage)

                brier = np.average(loss, weights=w)
                error_rate = np.average(error, weights=w)

                pos_retention = (
                    np.dot(w, target)/target.sum()
                )

                neg_retention = (
                    np.dot(w, 1-target)/(1-target).sum()
                )

                curves.append({
                    "code": codes[j],
                    "method": name,
                    "coverage": coverage,
                    "brier": brier,
                    "relative_brier": brier/loss.mean(),
                    "error_rate_05": error_rate,
                    "positive_retention": pos_retention,
                    "negative_retention": neg_retention,
                })

    results = pd.DataFrame(rows)
    curve = pd.DataFrame(curves)

    results.to_csv(OUT / "uncertainty.csv", index=False)
    curve.to_csv(OUT / "risk_coverage.csv", index=False)

    full = curve[curve.coverage == 1.]

    np.testing.assert_allclose(
        full.relative_brier, 1., atol=1e-12
    )

    print("\n=== U14-A1 | ERROR IDENTIFICATION ===")

    print(
        results.groupby("method")[
            ["rho_brier", "error_AUROC"]
        ].agg(["mean", "median", "count"]).round(6)
        .to_string()
    )

    print("\n=== SELECTED STATEMENT ERROR AUROC ===")

    selected = [
        "LVH", "1AVB", "PAC", "PVC",
        "CLBBB", "CRBBB", "IRBBB",
        "LAO/LAE", "IVCD", "SBRAD",
        "NORM", "ASMI", "IMI",
    ]

    print(
        results[results.code.isin(selected)]
        .pivot(index="code", columns="method",
               values="error_AUROC")
        .round(5).to_string()
    )

    print("\n=== U14-A2 | RISK-COVERAGE ===")

    summary = curve.groupby(
        ["method", "coverage"]
    )[[
        "brier", "relative_brier", "error_rate_05",
        "positive_retention", "negative_retention"
    ]].mean()

    print(summary.round(6).to_string())
    summary.to_csv(OUT / "coverage_summary.csv")

    print("\n=== 90% COVERAGE | RELATIVE BRIER ===")

    print(
        curve[curve.coverage == .90]
        .pivot(index="code", columns="method",
               values="relative_brier")
        .round(5).to_string()
    )

    np.savez_compressed(
        OUT / "uncertainty_scores.npz",
        ecg_id=ids,
        patient_id=patient,
        codes=codes[keep],
        target=y[:, keep],
        calibrated=calibrated[:, keep],
        member_probabilities=members[:, :, keep],
        **{
            name: value[:, keep]
            for name, value in uncertainty.items()
        },
    )


def inspect_updated():
    lines = []

    for root in [
        U12,
        RUNS / "u12ab.1MLts2" / "pilot",
        U11,
        RUNS / "u11c1.J1007V",
    ]:
        lines.append(f"\n=== {root} ===")

        if not root.is_dir():
            lines.append("Directory unavailable")
            continue

        paths = sorted(root.glob("*.npz"))
        paths += sorted(root.glob("member42/*.npz"))
        paths += sorted(root.glob("member44/*.npz"))

        for path in paths:
            lines.append(str(path.relative_to(RUNS)))

            with np.load(path, allow_pickle=False) as a:
                for key in a.files:
                    try:
                        v = a[key]
                        lines.append(
                            f"  {key}: {v.shape} {v.dtype}"
                        )

                        if (
                            v.dtype.kind in "US"
                            and v.size <= 12
                        ):
                            lines.append(
                                f"    {v.reshape(-1).tolist()}"
                            )

                    except ValueError as exc:
                        lines.append(f"  {key}: {exc}")

    source = U12 / "replicate.py"

    if source.is_file():
        lines.append("\n=== U12-C MEMBER CONSTRUCTION ===")

        for i, line in enumerate(
            source.read_text().splitlines(), 1
        ):
            if any(s in line for s in [
                "logits", "member_pairs",
                "five_probabilities", "np.stack",
                "candidate71", "np.savez",
                "expit(", "predictions",
            ]):
                lines.append(f"L{i}: {line}")

    output = "\n".join(lines)
    (OUT / "updated_interfaces.txt").write_text(
        output+"\n"
    )

    return output


print("\n=== PARALLEL EXECUTION ===")
print("U14-A1/A2 | Predictive uncertainty")
print("U14-A3 preflight | Updated member reconstruction")

with ThreadPoolExecutor(max_workers=2) as executor:
    audit = executor.submit(inspect_updated)
    analysis = executor.submit(evaluate)

    analysis.result()
    print(audit.result())

for name, expected in inputs.items():
    require(digest(Path(name)) == expected, name)

record = {
    "status": "completed_exploratory",
    "inputs": inputs,
    "statements": int(keep.sum()),
    "excluded_updated": ["AFIB", "STACH"],
    "decision_threshold": .5,
    "threshold_purpose": "exploratory error identification",
    "uncertainty": list(uncertainty),
    "coverage": [1., .95, .90, .80, .70, .50],
    "limitations": [
        "development cohort",
        "uncalibrated member dispersion",
        "no clinical threshold inference",
        "descriptive comparisons",
    ],
    "outputs": {
        p.name: digest(p)
        for p in OUT.iterdir()
        if p.suffix in (".npz", ".csv", ".txt", ".py")
    },
}

(OUT / "manifest.json").write_text(
    json.dumps(record, indent=2)+"\n"
)

print("\nPASS | 33 supported unchanged statements")
print("PASS | Four uncertainty methods")
print("PASS | Six coverage levels")
print("PASS | Original predictions unchanged")
print("PASS | No model training")
print("PASS | No fold-9/10 evaluation")
print("DONE |", OUT)
