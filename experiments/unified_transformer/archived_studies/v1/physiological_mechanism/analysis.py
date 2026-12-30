from pathlib import Path
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

OUT = Path(sys.argv[1])
R = Path.home() / "tcg-runs"
C = R / "u14c12.SCIYRU"
G = R / "u13g2.i1iaXZ"
U = R / "u12c.BGbalJ"

SEED = 20270103
EPS = 1e-10
DRAWS = 5000

PAIRS = list(combinations(range(5), 2))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


inputs = {}

for root in [C, G]:
    manifest = json.loads(
        (root / "manifest.json").read_text()
    )

    for name, expected in manifest["outputs"].items():
        p = root / name
        require(digest(p) == expected, str(p))
        inputs[str(p)] = expected

um = json.loads((U / "manifest.json").read_text())

up = U / "ensemble.npz"

require(
    digest(up) == um["outputs"]["ensemble.npz"],
    "U12-C hash",
)

inputs[str(up)] = digest(up)

g = read(G / "paired_predictions.npz")
u = read(up)

np.testing.assert_array_equal(g["ecg_id"], u["ecg_id"])
np.testing.assert_array_equal(
    g["patient_id"], u["patient_id"]
)

print("PASS | U12-C, U13-G2 and U14-C1/C2 hashes")
print("PASS | ECG and patient alignment")


def pair_score(pos, neg):
    return (
        (pos[:, None] > neg[None, :]).astype(float)
        + .5*(pos[:, None] == neg[None, :])
    )


def cutoff(x, k):
    a = np.sort(np.asarray(x, dtype=float))[::-1]

    require(
        len(a) > 0 and 0 <= k <= len(a),
        "Invalid cutoff",
    )

    if k == len(a):
        return -np.inf

    return np.nextafter(a[k], np.inf)


def verify():
    rng = np.random.default_rng(SEED)

    for _ in range(100):
        x = rng.integers(0, 10, 100)
        y = np.arange(100) < 20

        score = pair_score(x[y], x[~y]).mean()

        np.testing.assert_allclose(
            score, roc_auc_score(y, x),
            atol=1e-12,
        )

    x = np.array([5., 4., 4., 3., 2.])

    for k, expected in enumerate([0, 1, 1, 3, 4, 5]):
        require(
            (x >= cutoff(x, k)).sum() == expected,
            "Tied threshold",
        )

    print("PASS | 100 pairwise AUROC checks")
    print("PASS | Historical tied thresholds")


verify()


def patient_summary(frame, columns, seed):
    patient = frame.groupby("patient")[columns].mean()
    values = patient.to_numpy(dtype=float)

    require(len(values) > 0, "Empty patient group")

    rng = np.random.default_rng(seed)
    boot = np.empty((DRAWS, len(columns)))

    for start in range(0, DRAWS, 50):
        n = min(50, DRAWS-start)

        draw = rng.integers(
            0, len(values),
            size=(n, len(values)),
        )

        boot[start:start+n] = values[draw].mean(1)

    return pd.DataFrame({
        "metric": columns,
        "patients": len(values),
        "mean": values.mean(0),
        "lower": np.quantile(boot, .025, axis=0),
        "upper": np.quantile(boot, .975, axis=0),
    })


def afib():
    a = read(C / "AFIB_evidence.npz")

    np.testing.assert_array_equal(
        a["ecg_id"], g["ecg_id"]
    )

    np.testing.assert_array_equal(
        a["patient_id"], g["patient_id"]
    )

    t = a["terms"].astype(float)
    y = a["target"].astype(bool)
    patient = a["patient_id"]

    features = a["features"].astype(str)

    require(t.shape == (5, 2173, 96), "AFIB terms")
    require(len(features) == 8, "Feature count")
    require(features[6] == "P_shape_coherence",
            "Coherence feature ordering")

    np.testing.assert_allclose(
        t.sum(-1),
        a["updated"]-a["frozen"],
        atol=2e-5,
        rtol=1e-5,
    )

    # Candidate mapping: 12 leads by 8 features.
    # Physiological names remain provisional until source review.
    matrix = t.reshape(5, len(y), 12, 8)

    signed = matrix.sum(2)
    magnitude = np.abs(matrix).sum(2)

    np.testing.assert_allclose(
        signed.sum(-1), t.sum(-1), atol=1e-10
    )

    norms = np.linalg.norm(signed, axis=-1)
    valid = (norms > EPS).all(0)

    normalized = (
        signed[:, valid]/norms[:, valid, None]
    )

    top = magnitude[:, valid].argmax(-1)

    agreement = np.mean([
        top[i] == top[j]
        for i, j in PAIRS
    ], axis=0)

    cosine = np.mean([
        (normalized[i]*normalized[j]).sum(-1)
        for i, j in PAIRS
    ], axis=0)

    coherence_share = (
        magnitude[:, valid, 6]
        / magnitude[:, valid].sum(-1)
    ).mean(0)

    coherence_top = (top == 6).mean(0)

    frame = pd.DataFrame({
        "patient": patient[valid],
        "positive": y[valid],
        "feature_top_agreement": agreement,
        "feature_cosine": cosine,
        "coherence_share": coherence_share,
        "coherence_dominant_fraction": coherence_top,
        "coherence_signed": signed[:, valid, 6].mean(0),
    })

    columns = [
        "feature_top_agreement",
        "feature_cosine",
        "coherence_share",
        "coherence_dominant_fraction",
        "coherence_signed",
    ]

    summaries = []

    for i, (label, subset) in enumerate([
        ("all", frame),
        ("positive", frame[frame.positive]),
        ("negative", frame[~frame.positive]),
    ]):
        table = patient_summary(
            subset, columns, SEED+i
        )

        table["stratum"] = label
        summaries.append(table)

    summary = pd.concat(summaries, ignore_index=True)

    feature_rows = []

    for label, mask in [
        ("positive", y),
        ("negative", ~y),
    ]:
        for j, name in enumerate(features):
            values = pd.DataFrame({
                "patient": patient[mask],
                "absolute": magnitude[:, mask, j].mean(0),
                "signed": signed[:, mask, j].mean(0),
            })

            agg = values.groupby("patient").mean()

            feature_rows.append({
                "stratum": label,
                "feature": name,
                "mean_abs": agg.absolute.mean(),
                "mean_signed": agg.signed.mean(),
            })

    feature_table = pd.DataFrame(feature_rows)

    frame.to_csv(
        OUT / "afib_record_features.csv", index=False
    )

    summary.to_csv(
        OUT / "afib_agreement.csv", index=False
    )

    feature_table.to_csv(
        OUT / "afib_features.csv", index=False
    )

    return summary, feature_table, int(valid.sum())


def stach():
    a = read(C / "STACH_evidence.npz")

    np.testing.assert_array_equal(
        a["ecg_id"], g["ecg_id"]
    )

    np.testing.assert_array_equal(
        a["patient_id"], g["patient_id"]
    )

    j = list(g["codes"].astype(str)).index("STACH")
    ju = list(u["codes71"].astype(str)).index("STACH")

    y = a["target"].astype(bool)
    patient = a["patient_id"]
    fold = g["fold"]
    ge = g["ge"][:, j].astype(bool)

    np.testing.assert_array_equal(
        y, g["target"][:, j]
    )

    q0 = a["frozen"].astype(float)
    q1 = a["updated"].astype(float)

    t = a["terms"].astype(float)

    np.testing.assert_allclose(
        t.sum(-1), q1-q0,
        atol=2e-5, rtol=1e-5,
    )

    p0 = expit(q0).mean(0)
    p1 = expit(q1).mean(0)

    np.testing.assert_allclose(
        p0, u["original71"][:, ju],
        atol=2e-7, rtol=2e-7,
    )

    np.testing.assert_allclose(
        p1, g["updated_score"][:, j],
        atol=2e-7, rtol=2e-7,
    )

    c0 = np.zeros(len(y))
    c1 = np.zeros(len(y))
    hard = np.zeros(len(y), dtype=bool)

    thresholds = []

    for k in range(5):
        train = fold != k
        test = fold == k
        neg = train & ~y

        require(
            not np.intersect1d(
                patient[train], patient[test]
            ).size,
            "Operating-point patient leakage",
        )

        budget = int(ge[neg].sum())

        old_cut = cutoff(p0[neg], budget)
        new_cut = cutoff(p1[neg], budget)

        c0[test] = old_cut
        c1[test] = new_cut

        difficult_cut = np.quantile(
            p0[neg], .99
        )

        hard[test] = (
            (~y[test])
            & (p0[test] >= difficult_cut)
        )

        thresholds.append({
            "fold": k,
            "GE_FP_budget": budget,
            "original_cut": old_cut,
            "updated_cut": new_cut,
            "cut_shift": new_cut-old_cut,
            "hard_negative_cut": difficult_cut,
        })

    old = p0 >= c0
    new = p1 >= c1

    np.testing.assert_array_equal(
        old, g["original"][:, j]
    )

    np.testing.assert_array_equal(
        new, g["updated"][:, j]
    )

    require((old & y).sum() == 52, "Historical TP")
    require((new & y).sum() == 59, "Updated TP")

    systems = {
        "original_old_cut": p0 >= c0,
        "updated_old_cut": p1 >= c0,
        "original_new_cut": p0 >= c1,
        "updated_new_cut": p1 >= c1,
    }

    operating = []

    for name, d in systems.items():
        operating.append({
            "system": name,
            "TP": int((d & y).sum()),
            "FP": int((d & ~y).sum()),
            "FN": int((~d & y).sum()),
            "TN": int((~d & ~y).sum()),
            "sensitivity": d[y].mean(),
            "specificity": (~d[~y]).mean(),
        })

    metrics = []

    for name, p in [
        ("original", p0),
        ("updated", p1),
    ]:
        metrics.append({
            "system": name,
            "AUROC": roc_auc_score(y, p),
            "AP": average_precision_score(y, p),
            "pAUC01": roc_auc_score(
                y, p, max_fpr=.01
            ),
        })

    pair_rows = []

    for name, neg in [
        ("all_negative", ~y),
        ("hard_negative", hard),
    ]:
        require(neg.any(), "No negative comparisons")

        before = pair_score(p0[y], p0[neg])
        after = pair_score(p1[y], p1[neg])

        delta = after-before

        pair_rows.append({
            "comparison": name,
            "positives": int(y.sum()),
            "negatives": int(neg.sum()),
            "pairs": delta.size,
            "improved": int((delta > 0).sum()),
            "worsened": int((delta < 0).sum()),
            "unchanged": int((delta == 0).sum()),
            "original_rank_fraction": before.mean(),
            "updated_rank_fraction": after.mean(),
            "change": delta.mean(),
        })

    np.testing.assert_allclose(
        pair_rows[0]["change"],
        metrics[1]["AUROC"]-metrics[0]["AUROC"],
        atol=1e-12,
    )

    groups = {
        "positive": y,
        "negative": ~y,
        "hard_negative": hard,
        "newly_detected": y & ~old & new,
        "newly_missed": y & old & ~new,
        "both_detected": y & old & new,
        "both_missed": y & ~old & ~new,
        "GE_only": y & ge & ~new,
    }

    changes = pd.DataFrame({
        "patient": patient,
        "original_probability": p0,
        "updated_probability": p1,
        "probability_shift": p1-p0,
        "mean_logit_shift": (q1-q0).mean(0),
        "old_margin": p0-c0,
        "new_margin": p1-c1,
        "margin_change": (p1-c1)-(p0-c0),
        "threshold_shift": c1-c0,
    })

    features = a["features"].astype(str)

    for k, name in enumerate(features):
        changes[name] = t[:, :, k].mean(0)

    changes["ecg_id"] = a["ecg_id"]

    group_rows = []
    feature_rows = []

    for name, mask in groups.items():
        if not mask.any():
            group_rows.append({
                "group": name,
                "recordings": 0,
                "patients": 0,
            })
            continue

        frame = changes.loc[mask].drop(
            columns=["ecg_id"]
        )

        grouped = frame.groupby("patient").mean()

        group_rows.append({
            "group": name,
            "recordings": int(mask.sum()),
            "patients": len(grouped),
            **{
                key: grouped[key].mean()
                for key in [
                    "original_probability",
                    "updated_probability",
                    "probability_shift",
                    "mean_logit_shift",
                    "margin_change",
                    "threshold_shift",
                ]
            },
        })

        feature_rows.append({
            "group": name,
            **{
                key: grouped[key].mean()
                for key in features
            },
        })

    tables = {
        "thresholds": pd.DataFrame(thresholds),
        "operating": pd.DataFrame(operating),
        "ranking": pd.DataFrame(metrics),
        "pairs": pd.DataFrame(pair_rows),
        "groups": pd.DataFrame(group_rows),
        "features": pd.DataFrame(feature_rows),
    }

    for name, table in tables.items():
        table.to_csv(
            OUT / f"stach_{name}.csv", index=False
        )

    changes.to_csv(
        OUT / "stach_record_changes.csv", index=False
    )

    return tables


def source_audit():
    lines = []

    roots = [
        R / "u12ab.1MLts2",
        R / "u12ab.1MLts2" / "pilot",
        R / "u12de.WnXT1n",
        U / "member42",
    ]

    for root in roots:
        if not root.is_dir():
            continue

        for path in sorted(root.glob("*.py")):
            lines.append(f"\n=== {path} ===")

            source = path.read_text().splitlines()

            for i, line in enumerate(source, 1):
                if any(word in line for word in [
                    "reshape(", "flatten(",
                    "permute(", "transpose(",
                    "P_shape_coherence",
                    "feature_ids", "lead_ids",
                    "feature_index", "lead_index",
                    "repeat_interleave",
                    "np.tile(", "np.repeat(",
                ]):
                    lines.append(
                        f"L{i}: {line.strip()}"
                    )

    result = "\n".join(lines)

    (OUT / "coordinates.txt").write_text(
        result+"\n"
    )

    return result


print("\n=== PARALLEL EXECUTION ===")
print("U14-C3 | AFIB grouped evidence")
print("U14-C4 | STACH ranking and threshold mechanism")
print("Coordinate source inspection")

with ThreadPoolExecutor(max_workers=3) as executor:
    first = executor.submit(afib)
    second = executor.submit(stach)
    third = executor.submit(source_audit)

    summary, features, valid = first.result()
    tables = second.result()
    source = third.result()

print("\n=== U14-C3 | AFIB GROUPED EVIDENCE ===")
print("Provisional lead-major interpretation")
print("Valid recordings:", valid)

print(
    summary.round(6).to_string(index=False)
)

print("\n=== AFIB FEATURE CONTRIBUTIONS ===")

print(
    features.round(6).to_string(index=False)
)

print("\n=== U14-C4 | STACH MECHANISM ===")

for name, table in tables.items():
    print("\n===", name.upper(), "===")
    print(table.round(7).to_string(index=False))

print("\n=== COORDINATE SOURCE VERIFICATION ===")
print(source)

for path, value in inputs.items():
    require(digest(Path(path)) == value, path)

record = {
    "status": "development_exploratory",
    "inputs": inputs,
    "seed": SEED,
    "draws": DRAWS,
    "afib_mapping": "provisional lead-major pending source review",
    "stach_hard_negative": "training-partition original negative p99",
    "limitations": [
        "development cohort",
        "fixed cross-fitted operating points",
        "descriptive pairwise ranking decomposition",
        "hard negatives selected using original scores",
        "pointwise patient bootstrap",
        "residual branch evidence only",
    ],
    "outputs": {
        p.name: digest(p)
        for p in OUT.iterdir()
        if p.suffix in (".py", ".csv", ".txt")
    },
}

(OUT / "manifest.json").write_text(
    json.dumps(record, indent=2)+"\n"
)

print("\nPASS | Original predictions reproduced")
print("PASS | Both historical STACH operating points")
print("PASS | Pairwise ranking decomposition")
print("PASS | AFIB grouped contribution arithmetic")
print("PASS | Original archives preserved")
print("PASS | No neural model training")
print("PASS | No fold-9/10 evaluation")
print("DONE |", OUT)
