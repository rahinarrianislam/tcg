"""Matched evaluation of frozen public ECG diagnostic models."""

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
)

from experiments.commercial import m3_paired as m3
from experiments.commercial.m9_public_clinical import CROSSWALKS
from reproducibility.provenance import run, sha256

ROOT = Path.cwd()
DATA = ROOT / "ptb-xl/1.0.3"

REFERENCE = Path(
    "results/ssl_morphology_v1/"
    "d87089eb724fc6f9569a/C_ssl_ensemble.npz"
)

M9 = Path(
    "results/m9_public_clinical_v1/20261228_022209"
)

MANIFESTS = {
    "founder": Path(
        "results/_provenance/20261228T072252_22a6fa287bbb.json"
    ),
    "deep": Path(
        "results/_provenance/20261228T072322_f558532c0605.json"
    ),
}

C = ["CD", "HYP", "MI", "NORM", "STTC"]

METRICS = ["AUROC", "AP", "sens95", "sens98"]

JOBS = [
    ("GE_12SL_features", m3.M, "GE_12SL_all"),
    ("Glasgow_features", m3.M, "Glasgow_all"),
    ("ECGDeli_features", m3.M, "ECGDeli_all"),
    ("XResNet101", m3.W, "xresnet101_12lead"),
    ("Inception1D", m3.W, "inception1d_12lead"),
]

DRAWS = 10000
SEED = 20261228


def locate(root, name):
    allowed = {
        name.lower(),
        name.lower() + "_ensemble",
        "ensemble_" + name.lower(),
        name.lower() + "_predictions",
    }

    hits = [
        p for p in root.rglob("*.npz")
        if p.stem.lower() in allowed
    ]

    if len(hits) > 1:
        hits = [p for p in hits if "ensemble" in p.stem.lower()]

    assert len(hits) == 1, (name, hits)
    return hits[0]


def verify_manifest(model):
    record = json.loads(MANIFESTS[model].read_text())

    assert record["status"] == "completed"

    for filename in ("predictions.npz", "protocol.json"):
        path = M9 / f"{model}_full" / filename
        key = str(path)

        expected = record["outputs_after"][key]["sha256"]

        assert sha256(path) == expected, path

    source = "experiments/commercial/m9_public_clinical.py"

    assert sha256(Path(source)) == (
        record["source_after"][source]["sha256"]
    )

    print("PASS | M9-A provenance", model)


def load_public(model, ids, patients):
    verify_manifest(model)

    path = M9 / f"{model}_full"

    protocol = json.loads(
        (path / "protocol.json").read_text()
    )

    assert protocol["stage"] == "full"
    assert protocol["cohort"] == 2146
    assert protocol["crosswalk"] == CROSSWALKS[model]
    assert protocol["aggregation"] == "maximum native score"

    with np.load(path / "predictions.npz",
                 allow_pickle=False) as z:

        order = np.argsort(z["ecg_id"])

        np.testing.assert_array_equal(
            z["ecg_id"][order], ids
        )

        np.testing.assert_array_equal(
            z["patient_id"][order], patients
        )

        labels = list(z["native_labels"].astype(str))
        classes = list(z["classes"].astype(str))
        native = z["native_probabilities"][order]
        mapped = z["probabilities"][order]

        assert native.shape == (
            2146, 150 if model == "founder" else 77
        )

        assert len(labels) == len(set(labels))
        assert np.isfinite(native).all()
        assert ((native >= 0) & (native <= 1)).all()

        assert classes == list(CROSSWALKS[model])

        reconstructed = np.column_stack([
            native[:, [labels.index(x) for x in names]].max(1)
            for names in CROSSWALKS[model].values()
        ])

        np.testing.assert_array_equal(mapped, reconstructed)

    print("PASS | Native score reconstruction", model)

    return {
        label: mapped[:, i].astype(float)
        for i, label in enumerate(classes)
    }


def prepare(scores, y, mask, inverse):
    i = np.flatnonzero(mask)
    i = i[np.argsort(-scores[i], kind="stable")]

    ends = np.r_[
        np.flatnonzero(np.diff(scores[i])),
        len(i) - 1,
    ]

    return inverse[i], y[i].astype(float), ends


def score(plan, weights):
    ids, target, ends = plan

    w = weights[:, ids]

    tp = np.cumsum(w * target, axis=1)[:, ends]
    total = np.cumsum(w, axis=1)[:, ends]
    fp = total - tp

    positive = tp[:, -1]
    negative = fp[:, -1]

    assert np.all(positive > 0)
    assert np.all(negative > 0)

    dp = np.diff(tp, axis=1, prepend=0)
    dn = np.diff(fp, axis=1, prepend=0)

    auc = (
        dp * (negative[:, None] - fp + .5 * dn)
    ).sum(1) / (positive * negative)

    ap = (
        dp * tp / np.maximum(total, 1)
    ).sum(1) / positive

    sensitivities = []

    for fpr_limit in (.05, .02):
        acceptable = (
            fp <= fpr_limit * negative[:, None] + 1e-10
        )

        sensitivity = np.where(
            acceptable, tp, 0
        ).max(1) / positive

        sensitivities.append(sensitivity)

    return np.column_stack([auc, ap, *sensitivities])


def sklearn_reference(y, p, w):
    fpr, tpr, _ = roc_curve(
        y, p,
        sample_weight=w,
        drop_intermediate=False,
    )

    return np.array([
        roc_auc_score(y, p, sample_weight=w),
        average_precision_score(y, p, sample_weight=w),
        tpr[fpr <= .05 + 1e-12].max(),
        tpr[fpr <= .02 + 1e-12].max(),
    ])


def selftest():
    rng = np.random.default_rng(57)

    for _ in range(100):
        y = np.r_[np.zeros(50), np.ones(50)]
        rng.shuffle(y)

        p = rng.integers(0, 10, len(y)) / 10

        patient = np.repeat(np.arange(50), 2)

        w = rng.integers(1, 5, 50)

        plan = prepare(
            p, y, np.ones(100, bool), patient
        )

        np.testing.assert_allclose(
            score(plan, w[None])[0],
            sklearn_reference(y, p, w[patient]),
            atol=1e-12, rtol=0,
        )

    print("PASS | 100 weighted AUROC/AP/ROC tests, including ties")


def subgroup_masks(ids, y, eligible):
    db = pd.read_csv(
        DATA / "ptbxl_database.csv",
        usecols=["ecg_id", "scp_codes", "strat_fold"],
    ).set_index("ecg_id").loc[ids]

    assert (db.strat_fold == 9).all()

    codes = [
        {
            key for key, value in ast.literal_eval(s).items()
            if float(value) > 0
        }
        for s in db.scp_codes
    ]

    hyp = C.index("HYP")
    cd = C.index("CD")

    hp = eligible[:, hyp] & (y[:, hyp] == 1)
    hn = eligible[:, hyp] & (y[:, hyp] == 0)

    cp = eligible[:, cd] & (y[:, cd] == 1)
    cn = eligible[:, cd] & (y[:, cd] == 0)

    lvh = np.array(["LVH" in x for x in codes])
    ivcd = np.array(["IVCD" in x for x in codes])

    assert hp.sum() == 268
    assert (hp & lvh).sum() == 210
    assert (hp & ~lvh).sum() == 58

    groups = {
        "LVH_any": ("HYP", hn | (hp & lvh)),
        "non_LVH": ("HYP", hn | (hp & ~lvh)),
        "IVCD_any": ("CD", cn | (cp & ivcd)),
    }

    # Rare subtypes remain descriptive.
    for subtype in ("LAO/LAE", "RAO/RAE", "RVH"):
        present = np.array([
            subtype in row for row in codes
        ])

        groups[subtype + "_nonLVH"] = (
            "HYP", hn | (hp & ~lvh & present)
        )

    return groups


def worker(out):
    selftest()

    with np.load(REFERENCE, allow_pickle=False) as z:
        order = np.argsort(z["ecg_id"])

        ids = z["ecg_id"][order]
        patients = z["patient_id"][order]

        labels = list(z["classes"].astype(str))
        columns = [labels.index(c) for c in C]

        y = z["actual"][order][:, columns]
        eligible = z["eligible"][order][:, columns].astype(bool)
        baseline = z["probabilities"][order][:, columns]

        np.testing.assert_allclose(
            z["probabilities"],
            z["seed_probabilities"].mean(0),
            atol=1e-6, rtol=0,
        )

    people, inverse = np.unique(
        patients, return_inverse=True
    )

    assert len(ids) == 2146
    assert len(people) == 1917
    assert len(set(ids)) == 2146

    np.testing.assert_array_equal(
        (y * eligible).sum(0),
        [495, 268, 540, 955, 515]
    )

    models = {
        "TCG_SSL": {
            c: baseline[:, i]
            for i, c in enumerate(C)
        },
        "ECGFounder": load_public("founder", ids, patients),
        "DeepECG_SL": load_public("deep", ids, patients),
    }

    for label, root, name in JOBS:
        p = m3.load(
            root, name, ids, patients, y, eligible
        )

        models[label] = {
            c: p[:, i] for i, c in enumerate(C)
        }

    groups = {
        c: (c, eligible[:, i])
        for i, c in enumerate(C)
    }

    groups.update(
        subgroup_masks(ids, y, eligible)
    )

    plans = {}
    point = {}
    sample_counts = {}

    ones = np.ones((1, len(people)))

    for system, predictions in models.items():
        for group, (label, mask) in groups.items():

            if label not in predictions:
                continue

            c = C.index(label)
            p = predictions[label]

            assert np.isfinite(p[mask]).all()

            npos = int(y[mask, c].sum())
            nneg = int(mask.sum()) - npos

            assert npos > 0 and nneg > 0

            key = (system, group)

            plan = prepare(
                p, y[:, c], mask, inverse
            )

            result = score(plan, ones)[0]

            np.testing.assert_allclose(
                result,
                sklearn_reference(
                    y[mask, c],
                    p[mask],
                    np.ones(mask.sum()),
                ),
                atol=1e-11, rtol=0,
            )

            # Small subtype samples are reported without resampling.
            if npos >= 20:
                plans[key] = plan

            point[key] = result
            sample_counts[key] = (npos, nneg)

    baseline_macro = np.mean([
        point["TCG_SSL", c] for c in C
    ], axis=0)

    np.testing.assert_allclose(
        baseline_macro[:2],
        [.934420, .833944],
        atol=2e-6, rtol=0,
    )

    print("PASS | Existing TCG baseline reproduced")

    for model in models:
        point[model, "MACRO_CD_HYP"] = np.mean([
            point[model, c] for c in ("CD", "HYP")
        ], axis=0)

        if all(c in models[model] for c in C):
            point[model, "MACRO_5"] = np.mean([
                point[model, c] for c in C
            ], axis=0)

    rows = []

    for (model, group), values in point.items():
        npos, nneg = sample_counts.get(
            (model, group), (None, None)
        )

        rows.append({
            "model": model,
            "group": group,
            "positive": npos,
            "negative": nneg,
            **dict(zip(METRICS, values)),
        })

    table = pd.DataFrame(rows)

    out.mkdir(parents=True, exist_ok=False)
    table.to_csv(out / "absolute.csv", index=False)

    comparisons = []

    primary_groups = [
        *C, "MACRO_CD_HYP", "MACRO_5",
        "LVH_any", "non_LVH", "IVCD_any",
    ]

    for model in models:
        if model == "TCG_SSL":
            continue

        for group in primary_groups:
            key = (model, group)

            if key not in point:
                continue

            if (
                key not in plans
                and group not in ("MACRO_CD_HYP", "MACRO_5")
            ):
                continue

            comparisons.append((model, group))

    delta = np.stack([
        point["TCG_SSL", group] - point[model, group]
        for model, group in comparisons
    ])

    rng = np.random.default_rng(SEED)
    blocks = []

    print("=== M9-B | PATIENT-CLUSTERED BOOTSTRAP ===")

    for start in range(0, DRAWS, 32):
        w = rng.multinomial(
            len(people),
            np.full(len(people), 1 / len(people)),
            size=min(32, DRAWS - start),
        )

        metrics = {
            key: score(plan, w)
            for key, plan in plans.items()
        }

        for model in models:
            metrics[model, "MACRO_CD_HYP"] = np.mean([
                metrics[model, c] for c in ("CD", "HYP")
            ], axis=0)

            if all(c in models[model] for c in C):
                metrics[model, "MACRO_5"] = np.mean([
                    metrics[model, c] for c in C
                ], axis=0)

        blocks.append(np.stack([
            metrics["TCG_SSL", group] - metrics[model, group]
            for model, group in comparisons
        ], axis=1))

        done = start + len(w)

        if start % 1024 == 0 or done == DRAWS:
            print(f"Bootstrap {done}/{DRAWS}", flush=True)

    draws = np.concatenate(blocks)

    assert len(draws) == DRAWS
    assert np.isfinite(draws).all()

    se = draws.std(axis=0, ddof=1)
    active = se > 1e-12

    assert active.any()

    standardized = np.abs(
        (draws[:, active] - delta[active]) / se[active]
    )

    critical = np.quantile(
        standardized.max(axis=1), .95
    )

    lower = delta - critical * se
    upper = delta + critical * se

    lower[~active] = np.nan
    upper[~active] = np.nan

    paired = []

    for i, (model, group) in enumerate(comparisons):
        for j, metric in enumerate(METRICS):

            lo, hi = lower[i, j], upper[i, j]

            paired.append({
                "candidate": "TCG_SSL",
                "reference": model,
                "group": group,
                "metric": metric,
                "difference": delta[i, j],
                "adjusted_lower": lo,
                "adjusted_upper": hi,
                "outcome": (
                    "TCG_higher" if lo > 0
                    else "reference_higher" if hi < 0
                    else "unclear"
                ),
            })

    paired = pd.DataFrame(paired)

    paired.to_csv(out / "paired.csv", index=False)

    np.savez_compressed(
        out / "bootstrap.npz",
        differences=draws,
        references=np.array([x[0] for x in comparisons]),
        groups=np.array([x[1] for x in comparisons]),
        metrics=np.array(METRICS),
        critical=critical,
    )

    print("=== M9-B | FIVE-CLASS MACRO ===")

    print(
        table[table.group == "MACRO_5"]
        .sort_values("AUROC", ascending=False)
        .round(6).to_string(index=False)
    )

    print("=== M9-B | COMMON CD/HYP MACRO ===")

    print(
        table[table.group == "MACRO_CD_HYP"]
        .sort_values("AUROC", ascending=False)
        .round(6).to_string(index=False)
    )

    print("=== M9-B | HYP AND CD SUBTYPES ===")

    print(
        table[table.group.isin([
            "HYP", "CD", "LVH_any",
            "non_LVH", "IVCD_any"
        ])].round(6).to_string(index=False)
    )

    print("=== M9-B | NEW COMPARATOR CONTRASTS ===")

    selected = paired[
        paired.reference.isin(["ECGFounder", "DeepECG_SL"])
        & paired.group.isin([
            "MACRO_5", "MACRO_CD_HYP",
            "HYP", "CD", "non_LVH", "IVCD_any"
        ])
        & paired.metric.isin(["AUROC", "AP", "sens98"])
    ]

    print(selected.round(6).to_string(index=False))

    print("=== M9-B | STATISTICAL SUMMARY ===")
    print("Models:", len(models))
    print("Patients:", len(people))
    print("Draws:", DRAWS)
    print("Contrasts:", len(paired))
    print("Simultaneous critical value:", critical)
    print(paired.outcome.value_counts().to_string())

    print("PASS | No model fitting or threshold optimization")
    print("PASS | Fold 10 excluded")
    print("DONE |", out)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output", type=Path, required=True
    )

    parser.add_argument(
        "--worker", action="store_true"
    )

    args = parser.parse_args()

    if args.worker:
        worker(args.output)
        return

    inputs = [
        REFERENCE,
        DATA / "ptbxl_database.csv",
        Path("docs/experiments/M9B.md"),
    ]

    for model in MANIFESTS:
        verify_manifest(model)

        inputs.extend([
            MANIFESTS[model],
            M9 / f"{model}_full/predictions.npz",
            M9 / f"{model}_full/protocol.json",
        ])

    for _, root, name in JOBS:
        inputs.append(locate(root, name))

    record = run(
        ROOT,
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.commercial.m9b_public_benchmark",
            "--output", str(args.output),
            "--worker",
        ],
        inputs,
        [args.output],
        "results/_provenance/m9b",
        seeds=[SEED],
    )

    assert record["status"] == "completed", record["status"]


if __name__ == "__main__":
    main()
