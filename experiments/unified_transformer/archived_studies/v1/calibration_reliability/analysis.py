from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys

import numpy as np
import pandas as pd

OUT = Path(sys.argv[1])
RUNS = Path.home() / "tcg-runs"
CAL = RUNS / "u13ef.LpVx9a"
SEED = 20261231
DRAWS = 5000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


manifest = json.loads((CAL / "manifest.json").read_text())

for name, expected in manifest["outputs"].items():
    require(digest(CAL / name) == expected, name)

print("PASS | U13-E/F output hashes")

with np.load(
    CAL / "crossfit_predictions.npz",
    allow_pickle=False,
) as a:
    y = a["target"].astype(float)
    p = a["calibrated"].astype(float)
    raw = a["raw"].astype(float)
    patient = a["patient_id"].reshape(-1)
    codes = a["codes"].astype(str).reshape(-1)
    group = a["group"].reshape(-1)
    applied = a["applied"]

with np.load(
    CAL / "calibration_parameters.npz",
    allow_pickle=False,
) as a:
    np.testing.assert_array_equal(a["codes"], codes)
    supported = a["supported"].astype(bool)

require(y.shape == p.shape == raw.shape == (2173, 71),
        "Score shape")
require(supported.sum() == 35, "Support mismatch")
require(applied[:, supported].all(), "Calibration coverage")
require(np.isfinite(p).all(), "Nonfinite score")
require(((p >= 0) & (p <= 1)).all(), "Invalid probability")

np.testing.assert_allclose(
    ((p[:, supported]-y[:, supported])**2).mean(),
    .02883353,
    atol=1e-7,
)

print("PASS | Original calibration replay")


def inventory():
    roots = [
        RUNS / "u11b1-retry.6uorOK",
        RUNS / "u11b23.vezP2h",
        RUNS / "u11c2r.2hi92b" / "replication",
        RUNS / "u12c.BGbalJ",
        RUNS / "r2c3h5.bHWvfx",
    ]

    lines = []

    for root in roots:
        lines.append(f"\n=== {root} ===")

        if not root.is_dir():
            lines.append("Directory unavailable")
            continue

        for f in sorted(root.glob("*")):
            if f.is_dir():
                lines.append(f"DIR {f.name}")
                continue

            if f.suffix == ".npz":
                lines.append(f"\nARCHIVE {f.name}")

                with np.load(f, allow_pickle=False) as a:
                    for key in a.files:
                        try:
                            v = a[key]
                            lines.append(
                                f"  {key}: {v.shape} {v.dtype}"
                            )
                            if (
                                v.dtype.kind in "US"
                                and v.size <= 100
                            ):
                                lines.append(
                                    f"    {v.reshape(-1).tolist()}"
                                )
                        except ValueError as exc:
                            lines.append(
                                f"  {key}: restricted {exc}"
                            )

            elif f.suffix == ".csv":
                columns = pd.read_csv(f, nrows=0).columns
                lines.append(
                    f"CSV {f.name}: {columns.tolist()}"
                )

            elif f.suffix == ".json":
                obj = json.loads(f.read_text())
                if isinstance(obj, dict):
                    lines.append(
                        f"JSON {f.name}: {list(obj)}"
                    )

            elif f.suffix == ".py":
                import ast
                tree = ast.parse(f.read_text())
                lines.append(f"SOURCE {f.name}")

                for node in tree.body:
                    if isinstance(node, ast.FunctionDef):
                        lines.append(
                            f"  L{node.lineno} "
                            f"{node.name}({ast.unparse(node.args)})"
                        )

    result = "\n".join(lines)
    (OUT / "interfaces.txt").write_text(result+"\n")
    return result


def reliability(y, p):
    bins = np.minimum(
        np.floor(p*10).astype(int), 9
    )

    rows = []
    ece = 0.

    for k in range(10):
        idx = bins == k
        if not idx.any():
            continue

        predicted = p[idx].mean()
        observed = y[idx].mean()

        ece += idx.mean()*abs(predicted-observed)

        rows.append({
            "bin": k,
            "n": int(idx.sum()),
            "predicted": predicted,
            "observed": observed,
            "gap": observed-predicted,
        })

    return ece, rows


def evaluate():
    baseline = np.zeros_like(p)

    require(
        np.array_equal(np.unique(group), np.arange(5)),
        "Crossfit groups",
    )

    for k in range(5):
        train = group != k
        test = group == k

        require(
            np.intersect1d(
                patient[train], patient[test]
            ).size == 0,
            "Patient leakage",
        )

        baseline[test] = y[train].mean(0)

    rows = []
    curves = []

    for j, code in enumerate(codes):
        brier = np.mean((p[:, j]-y[:, j])**2)
        null = np.mean((baseline[:, j]-y[:, j])**2)

        ece, bins = reliability(y[:, j], p[:, j])

        for record in bins:
            record["code"] = code
            curves.append(record)

        rows.append({
            "code": code,
            "supported": bool(supported[j]),
            "positive": int(y[:, j].sum()),
            "prevalence": y[:, j].mean(),
            "mean_prediction": p[:, j].mean(),
            "raw_brier": np.mean((raw[:, j]-y[:, j])**2),
            "calibrated_brier": brier,
            "null_brier": null,
            "skill": 1-brier/null if null > 0 else np.nan,
            "ECE10": ece,
        })

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "reliability.csv", index=False)
    pd.DataFrame(curves).to_csv(
        OUT / "calibration_bins.csv", index=False
    )

    users, inv = np.unique(patient, return_inverse=True)
    inv = inv.reshape(-1)

    idx = np.flatnonzero(supported)

    loss = (
        (p[:, idx]-y[:, idx])**2
        -(baseline[:, idx]-y[:, idx])**2
    )

    loss = np.column_stack([loss, loss.mean(1)])

    totals = np.zeros((len(users), loss.shape[1]))
    np.add.at(totals, inv, loss)
    counts = np.bincount(inv)

    observed = loss.mean(0)
    rng = np.random.default_rng(SEED)
    boot = np.empty((DRAWS, loss.shape[1]))

    print("Running 5,000 patient-clustered draws",
          flush=True)

    for start in range(0, DRAWS, 25):
        n = min(25, DRAWS-start)
        draw = rng.integers(
            0, len(users), size=(n, len(users))
        )

        boot[start:start+n] = (
            totals[draw].sum(1)
            / counts[draw].sum(1)[:, None]
        )

        if (start+n) % 1000 == 0:
            print(
                "Bootstrap", start+n, "/", DRAWS,
                flush=True,
            )

    se = boot.std(0, ddof=1)
    require(np.all(se > 0), "Degenerate bootstrap")

    critical = np.quantile(
        np.max(np.abs((boot-observed)/se), axis=1),
        .95,
    )

    result = pd.DataFrame({
        "code": list(codes[idx])+["MACRO35"],
        "delta_brier": observed,
        "lower": observed-critical*se,
        "upper": observed+critical*se,
    })

    result["outcome"] = np.select(
        [result.upper < 0, result.lower > 0],
        ["model_better", "prevalence_better"],
        default="unclear",
    )

    result.to_csv(
        OUT / "paired_brier.csv", index=False
    )

    np.savez_compressed(
        OUT / "bootstrap.npz",
        draws=boot,
        codes=np.asarray(result.code, dtype=str),
        prevalence_predictions=baseline,
    )

    print("\n=== U13-G1 | CALIBRATION RELIABILITY ===")

    report = frame[frame.supported].merge(
        result, on="code", validate="one_to_one"
    )

    print(
        report.sort_values(
            "skill", ascending=False
        )[[
            "code", "positive", "calibrated_brier",
            "null_brier", "skill", "ECE10", "outcome"
        ]].round(6).to_string(index=False)
    )

    print("\n=== SUPPORTED STATEMENT SUMMARY ===")
    print("Mean skill:", report.skill.mean())
    print("Median skill:", report.skill.median())
    print("Mean ECE10:", report.ECE10.mean())
    print("Positive skill:", int((report.skill > 0).sum()))
    print("Critical value:", critical)
    print(report.outcome.value_counts().to_string())

    print("\n=== MACRO35 PAIRED DIFFERENCE ===")
    print(result.tail(1).round(8).to_string(index=False))

    print("\n=== LIMITED SUPPORT | DESCRIPTIVE ONLY ===")
    limited = frame[~frame.supported]

    print("Statements:", len(limited))
    print("Median skill:", limited.skill.median())
    print("Uncalibrated scores retained:", len(limited))

    return critical


print("\n=== PARALLEL EXECUTION ===")
print("U13-G1 | Cross-fitted prevalence benchmark")
print("U14-A0 | Clinical and encoder interface audit")

with ThreadPoolExecutor(max_workers=2) as executor:
    audit = executor.submit(inventory)
    stats = executor.submit(evaluate)

    critical = stats.result()

    print("\n=== U14-A0 | INTERFACE INVENTORY ===")
    print(audit.result())

for name, expected in manifest["outputs"].items():
    require(digest(CAL / name) == expected,
            "Original archive changed")

record = {
    "status": "completed_development",
    "seed": SEED,
    "draws": DRAWS,
    "source": str(CAL),
    "critical": float(critical),
    "contrast": "calibrated minus cross-fitted prevalence Brier",
    "family": "35 statements plus macro",
    "limitations": "fixed OOF predictions; repeated development cohort",
    "outputs": {
        f.name: digest(f)
        for f in OUT.iterdir()
        if f.suffix in (".csv", ".npz", ".txt", ".py")
    },
}

(OUT / "manifest.json").write_text(
    json.dumps(record, indent=2)+"\n"
)

print("\nPASS | Patient-disjoint prevalence benchmark")
print("PASS | 36 simultaneous contrasts")
print("PASS | Original calibration artifacts unchanged")
print("PASS | No classifier training")
print("PASS | Development predictions only")
print("DONE |", OUT)
