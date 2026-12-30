from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import ast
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
ROOT = Path.cwd()
R = Path.home() / "tcg-runs"

C = R / "u14c12.SCIYRU"
G = R / "u13g2.i1iaXZ"
U = R / "u12c.BGbalJ"

DOSES = np.array([0., .25, .5, .75, 1.])
SEED = 20270104
DRAWS = 5000


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, keys):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in keys}


def cutoff(x, k):
    a = np.sort(np.asarray(x, dtype=float))[::-1]

    require(
        len(a) > 0 and 0 <= k <= len(a),
        "Invalid threshold support",
    )

    return (
        -np.inf if k == len(a)
        else np.nextafter(a[k], np.inf)
    )


def matched_cuts(y, score, ge, fold):
    cuts = np.empty(len(y))

    for k in range(5):
        train = fold != k
        test = fold == k

        negatives = train & ~y

        cuts[test] = cutoff(
            score[negatives],
            int(ge[negatives].sum()),
        )

    return cuts


def verify():
    rng = np.random.default_rng(SEED)

    for _ in range(100):
        a = rng.normal(size=(5, 100))
        b = rng.normal(size=(5, 100))

        for alpha, reference in [(0., a), (1., b)]:
            restored = expit(
                a+alpha*(b-a)
            ).mean(0)

            np.testing.assert_allclose(
                restored,
                expit(reference).mean(0),
                atol=1e-12,
            )

        fixed = expit(a+.5*(a-a)).mean(0)

        np.testing.assert_allclose(
            fixed, expit(a).mean(0)
        )

    x = np.array([5., 4., 4., 3., 2.])

    for k, expected in enumerate([0, 1, 1, 3, 4, 5]):
        require(
            int((x >= cutoff(x, k)).sum()) == expected,
            "Tied threshold failure",
        )

    print("PASS | 100 attenuation endpoint tests")
    print("PASS | Zero-shift identity")
    print("PASS | Tied threshold tests")


verify()

inputs = {}

for folder in [C, G, U]:
    manifest = json.loads(
        (folder / "manifest.json").read_text()
    )

    for name, expected in manifest["outputs"].items():
        path = folder / name

        require(
            digest(path) == expected,
            f"Hash mismatch: {path}",
        )

        inputs[str(path)] = expected

g = load(G / "paired_predictions.npz", [
    "ecg_id", "patient_id", "codes", "target",
    "original", "updated", "updated_score",
    "ge", "fold",
])

u = load(U / "ensemble.npz", [
    "ecg_id", "patient_id", "codes71",
    "original71", "candidate71",
])

np.testing.assert_array_equal(
    g["ecg_id"], u["ecg_id"]
)

np.testing.assert_array_equal(
    g["patient_id"], u["patient_id"]
)

patients = g["patient_id"].reshape(-1)
fold = g["fold"].reshape(-1)

require(len(patients) == 2173, "Recording count")
require(len(np.unique(patients)) == 1881, "Patient count")

for k in range(5):
    require(
        not np.intersect1d(
            patients[fold == k],
            patients[fold != k],
        ).size,
        "Patient leakage",
    )

print("PASS | Original input hashes")
print("PASS | Patient-disjoint operating partitions")


def evaluate(code):
    a = load(C / f"{code}_evidence.npz", [
        "ecg_id", "patient_id", "target",
        "frozen", "updated", "terms",
    ])

    np.testing.assert_array_equal(
        a["ecg_id"], g["ecg_id"]
    )

    np.testing.assert_array_equal(
        a["patient_id"], g["patient_id"]
    )

    j = list(g["codes"].astype(str)).index(code)
    ju = list(u["codes71"].astype(str)).index(code)

    y = a["target"].astype(bool)
    ge = g["ge"][:, j].astype(bool)

    np.testing.assert_array_equal(
        y, g["target"][:, j]
    )

    z0 = a["frozen"].astype(float)
    z1 = a["updated"].astype(float)

    require(
        z0.shape == z1.shape == (5, 2173),
        "Member shape",
    )

    delta = z1-z0

    np.testing.assert_allclose(
        a["terms"].astype(float).sum(-1),
        delta,
        atol=2e-5,
        rtol=1e-5,
    )

    original = expit(z0).mean(0)
    updated = expit(z1).mean(0)

    np.testing.assert_allclose(
        original,
        u["original71"][:, ju],
        atol=2e-7,
        rtol=2e-7,
    )

    np.testing.assert_allclose(
        updated,
        u["candidate71"][:, ju],
        atol=2e-7,
        rtol=2e-7,
    )

    old_cut = matched_cuts(
        y, original, ge, fold
    )

    new_cut = matched_cuts(
        y, updated, ge, fold
    )

    np.testing.assert_array_equal(
        original >= old_cut,
        g["original"][:, j],
    )

    np.testing.assert_array_equal(
        updated >= new_cut,
        g["updated"][:, j],
    )

    full_decision = updated >= new_cut

    rows = []
    scores = []
    fixed_decisions = []
    matched_decisions = []

    for alpha in DOSES:
        p = expit(z0+alpha*delta).mean(0)

        require(np.isfinite(p).all(), "Score finiteness")

        fixed = p >= new_cut
        adaptive = p >= matched_cuts(y, p, ge, fold)

        scores.append(p)
        fixed_decisions.append(fixed)
        matched_decisions.append(adaptive)

        change = p-updated

        rows.append({
            "code": code,
            "evidence_retained": alpha,
            "AUROC": roc_auc_score(y, p),
            "AP": average_precision_score(y, p),
            "pAUC01": roc_auc_score(
                y, p, max_fpr=.01
            ),
            "fixed_TP": int((fixed & y).sum()),
            "fixed_FP": int((fixed & ~y).sum()),
            "fixed_sens": fixed[y].mean(),
            "fixed_spec": (~fixed[~y]).mean(),
            "matched_TP": int((adaptive & y).sum()),
            "matched_FP": int((adaptive & ~y).sum()),
            "matched_sens": adaptive[y].mean(),
            "matched_spec": (~adaptive[~y]).mean(),
            "mean_abs_shift": np.abs(change).mean(),
            "p95_abs_shift": np.quantile(
                np.abs(change), .95
            ),
            "positive_shift": change[y].mean(),
            "negative_shift": change[~y].mean(),
            "decision_flips": int(
                (fixed != full_decision).sum()
            ),
            "lost_TP": int(
                (full_decision & ~fixed & y).sum()
            ),
            "gained_TP": int(
                (~full_decision & fixed & y).sum()
            ),
        })

    frame = pd.DataFrame(rows)

    scores = np.stack(scores)
    fixed_decisions = np.stack(fixed_decisions)
    matched_decisions = np.stack(matched_decisions)

    np.testing.assert_allclose(
        scores[0], original, atol=1e-12
    )

    np.testing.assert_allclose(
        scores[-1], updated, atol=1e-12
    )

    expected = {
        "AFIB": (73, 99, 12, 13),
        "STACH": (52, 59, 18, 18),
    }

    observed = (
        int((matched_decisions[0] & y).sum()),
        int((matched_decisions[-1] & y).sum()),
        int((matched_decisions[0] & ~y).sum()),
        int((matched_decisions[-1] & ~y).sum()),
    )

    require(
        observed == expected[code],
        f"Original operating point: {observed}",
    )

    differences = np.diff(scores, axis=0)

    monotone = (
        (differences >= -1e-12).all(0)
        | (differences <= 1e-12).all(0)
    )

    frame.to_csv(
        OUT / f"{code}_degradation.csv",
        index=False,
    )

    np.savez_compressed(
        OUT / f"{code}_degradation.npz",
        ecg_id=g["ecg_id"],
        patient_id=patients,
        doses=DOSES,
        scores=scores,
        fixed_decisions=fixed_decisions,
        matched_decisions=matched_decisions,
        target=y,
        fold=fold,
        updated_threshold=new_cut,
    )

    return {
        "code": code,
        "frame": frame,
        "monotone": float(monotone.mean()),
        "deviation": np.abs(scores-updated[None, :]),
        "flips": fixed_decisions != full_decision[None, :],
        "y": y,
    }


def inventory():
    roots = [
        ROOT / "experiments" / "representation",
        ROOT / "experiments" / "foundation_models",
        ROOT / "experiments" / "external_validation",
    ]

    files = []

    for root in roots:
        if root.is_dir():
            files.extend([
                p for p in root.glob("*.py")
                if any(token in p.name for token in [
                    "u8b", "u8c", "u9b",
                    "u10a1", "u10a2",
                    "u10b1", "u10b23",
                    "ssl_morphology",
                    "georgia_extraction",
                ])
            ])

    for folder in [
        R / "u12ab.1MLts2",
        R / "u12de.WnXT1n",
        R / "r2c3e1.CxSDbG",
        R / "r2c3g2.yBP4h1",
        R / "r2c3h.f1OjRX",
        R / "u11c1.J1007V",
    ]:
        if folder.is_dir():
            files.extend(folder.glob("*.py"))

    lines = []

    for path in sorted(set(files)):
        source = path.read_text()
        tree = ast.parse(source)

        lines.append(f"\n=== {path} ===")
        lines.append(f"SHA256 {digest(path)}")

        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                lines.append(
                    f"L{node.lineno} "
                    f"{node.name}({ast.unparse(node.args)})"
                )

            elif isinstance(node, ast.ClassDef):
                lines.append(
                    f"L{node.lineno} class {node.name}"
                )

        for i, line in enumerate(source.splitlines(), 1):
            if any(token in line for token in [
                "resample_poly(",
                "rdrecord(",
                "xqrs_detect(",
                "least_squares(",
                "sosfiltfilt(",
                "filtfilt(",
            ]):
                lines.append(f"L{i}: {line.strip()}")

    result = "\n".join(lines)

    (OUT / "pipeline_interfaces.txt").write_text(
        result+"\n"
    )

    return result


print("\n=== PARALLEL EXECUTION ===")
print("U14-D1 | AFIB evidence attenuation")
print("U14-D2 | STACH evidence attenuation")
print("U14-D3 preflight | Waveform pipeline inventory")

with ThreadPoolExecutor(max_workers=3) as executor:
    af = executor.submit(evaluate, "AFIB")
    st = executor.submit(evaluate, "STACH")
    inv = executor.submit(inventory)

    results = [af.result(), st.result()]
    source = inv.result()

columns = []
labels = []

for result in results:
    code = result["code"]
    frame = result["frame"]

    print("\n===", code, "| DISCRIMINATION ===")

    print(
        frame[[
            "evidence_retained",
            "AUROC", "AP", "pAUC01",
        ]].round(7).to_string(index=False)
    )

    print("\n===", code, "| OPERATING POINTS ===")

    print(
        frame[[
            "evidence_retained",
            "fixed_TP", "fixed_FP",
            "fixed_sens", "fixed_spec",
            "matched_TP", "matched_FP",
            "matched_sens", "matched_spec",
        ]].round(6).to_string(index=False)
    )

    print("\n===", code, "| SCORE STABILITY ===")

    print(
        frame[[
            "evidence_retained",
            "mean_abs_shift", "p95_abs_shift",
            "positive_shift", "negative_shift",
            "decision_flips", "lost_TP", "gained_TP",
        ]].round(7).to_string(index=False)
    )

    print("Monotonic score fraction:", result["monotone"])

    for k in [0, 2, 3]:
        columns.append(result["deviation"][k])
        labels.append(
            f"{code}_retained_{DOSES[k]}_absolute_shift"
        )

        columns.append(
            result["flips"][k].astype(float)
        )
        labels.append(
            f"{code}_retained_{DOSES[k]}_flip_rate"
        )

print("\n=== PATIENT-CLUSTERED STABILITY INTERVALS ===")

values = np.column_stack(columns)

users, inverse = np.unique(
    patients, return_inverse=True
)

inverse = inverse.reshape(-1)

counts = np.bincount(inverse)
total = np.zeros((len(users), values.shape[1]))

np.add.at(total, inverse, values)

rng = np.random.default_rng(SEED)
boot = np.empty((DRAWS, values.shape[1]))

for start in range(0, DRAWS, 50):
    n = min(50, DRAWS-start)

    idx = rng.integers(
        0, len(users),
        size=(n, len(users)),
    )

    boot[start:start+n] = (
        total[idx].sum(1)
        / counts[idx].sum(1)[:, None]
    )

    if (start+n) % 1000 == 0:
        print("Bootstrap", start+n, "/", DRAWS,
              flush=True)

summary = pd.DataFrame({
    "metric": labels,
    "estimate": values.mean(0),
    "lower": np.quantile(boot, .025, axis=0),
    "upper": np.quantile(boot, .975, axis=0),
})

print(summary.round(7).to_string(index=False))

summary.to_csv(
    OUT / "stability_intervals.csv",
    index=False,
)

pd.concat(
    [r["frame"] for r in results],
    ignore_index=True,
).to_csv(
    OUT / "degradation_summary.csv",
    index=False,
)

print("\n=== U14-D3 | WAVEFORM PIPELINE INVENTORY ===")
print(source)

for path, expected in inputs.items():
    require(digest(Path(path)) == expected, path)

record = {
    "status": "development_exploratory",
    "inputs": inputs,
    "seed": SEED,
    "draws": DRAWS,
    "doses": DOSES.tolist(),
    "outcomes": ["AFIB", "STACH"],
    "evaluation": "member-level residual logit attenuation",
    "intervals": "pointwise patient-clustered percentile",
    "limitations": [
        "development cohort",
        "branch attenuation only",
        "uncalibrated ensemble score changes",
        "no raw signal corruption",
        "no independent external validation",
    ],
    "outputs": {
        p.name: digest(p)
        for p in OUT.iterdir()
        if p.suffix in (".csv", ".npz", ".txt", ".py")
    },
}

(OUT / "manifest.json").write_text(
    json.dumps(record, indent=2)+"\n"
)

print("\nPASS | Five evidence levels")
print("PASS | Both original and updated endpoints")
print("PASS | Fixed and rematched operating points")
print("PASS | 5,000 patient-clustered draws")
print("PASS | Original checkpoints unchanged")
print("PASS | No neural fitting")
print("PASS | No fold-9/10 access")
print("DONE |", OUT)
