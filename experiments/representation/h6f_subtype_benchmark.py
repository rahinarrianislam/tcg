"""H6-F. Compare HYP subtype discrimination across ECG models."""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    roc_curve,
)

from reproducibility.provenance import run


R = Path("results")

ROOT = R / "h6f_subtype_benchmark_v1"

AUDIT = (
    R / "diagnostic_label_audit"
    / "recording_label_audit.csv"
)

H6 = (
    R / 'hypertrophy_subtype_supervision'
)

REFERENCE = H6 / "all12_predictions.npz"

M = (
    R / 'matched_diagnostic_benchmark'
)

W = (
    R / 'matched_waveform_benchmark'
)

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

JOBS = {
    "GE_12SL": (M, "GE_12SL_all"),
    "Glasgow": (M, "Glasgow_all"),
    "ECGDeli": (M, "ECGDeli_all"),
    "XResNet101": (W, "xresnet101_12lead"),
    "Inception1D": (W, "inception1d_12lead"),
}


def locate(root, name):
    allowed = {
        name.lower(),
        name.lower()+"_ensemble",
        "ensemble_"+name.lower(),
        name.lower()+"_predictions",
    }

    hits = [
        p for p in root.rglob("*.npz")
        if p.stem.lower() in allowed
    ]

    if len(hits) > 1:
        hits = [
            p for p in hits
            if "ensemble" in p.stem.lower()
        ]

    if len(hits) != 1:
        raise ValueError(
            f"{name}: expected one archive, found {hits}"
        )

    return hits[0]


def evaluate(y, p):
    fpr, tpr, _ = roc_curve(
        y, p,
        drop_intermediate=False,
    )

    return {
        "AUROC": roc_auc_score(y, p),
        "AP": average_precision_score(y, p),
        "sens95": tpr[fpr <= .05].max(),
        "sens98": tpr[fpr <= .02].max(),
        "positive_median": np.median(p[y]),
        "negative_median": np.median(p[~y]),
    }


def experiment(out):
    from experiments.commercial_benchmarks import m3_paired as m

    out.mkdir(parents=True, exist_ok=False)

    with np.load(
        REFERENCE, allow_pickle=False
    ) as z:
        np.testing.assert_array_equal(
            z["classes"], CLASSES
        )

        ids = z["ecg_id"]
        pid = z["patient_id"]
        y = z["actual"]
        eligible = z["eligible"].astype(bool)
        base = z["base"][:, 1].astype(float)

    order = np.argsort(ids)

    ids = ids[order]
    pid = pid[order]
    y = y[order]
    eligible = eligible[order]
    base = base[order]

    assert len(ids) == len(np.unique(ids)) == 2146
    assert len(np.unique(pid)) == 1917

    audit = pd.read_csv(
        AUDIT,
        keep_default_na=False,
        usecols=[
            "ecg_id", "patient_id",
            "strat_fold", "positive_hyp_codes",
        ],
    ).set_index("ecg_id")

    assert audit.index.is_unique

    audit = audit.loc[ids]

    np.testing.assert_array_equal(
        audit.patient_id, pid
    )

    assert audit.strat_fold.eq(9).all()

    positive = eligible[:, 1] & (y[:, 1] == 1)
    negative = eligible[:, 1] & (y[:, 1] == 0)

    codes = audit.positive_hyp_codes.to_numpy()

    has_lvh = np.array([
        "LVH" in value.split("|")
        for value in codes
    ])

    np.testing.assert_array_equal(
        codes != "", positive
    )

    assert positive.sum() == 268
    assert negative.sum() == 1877

    absent = (
        eligible[:, 4] & (y[:, 4] == 0)
    )

    present = (
        eligible[:, 4] & (y[:, 4] == 1)
    )

    groups = {
        "ALL_HYP": positive,
        "LVH_any": positive & has_lvh,
        "non_LVH": positive & ~has_lvh,
        "LVH_only": positive & (codes == "LVH"),
        "LAO_LAE_only": positive & (codes == "LAO/LAE"),
        "RVH_only": positive & (codes == "RVH"),
        "RAO_RAE_only": positive & (codes == "RAO/RAE"),
    }

    expected = {
        "ALL_HYP": 268,
        "LVH_any": 210,
        "non_LVH": 58,
        "LVH_only": 200,
        "LAO_LAE_only": 36,
        "RVH_only": 12,
        "RAO_RAE_only": 9,
    }

    for name, mask in groups.items():
        assert mask.sum() == expected[name], (
            name, mask.sum()
        )

    with np.load(
        H6/"all12_head.npz",
        allow_pickle=False,
    ) as z:
        arms = z["arms"].tolist()
        threshold = z["thresholds"][
            arms.index("base")
        ]

    detected = base >= threshold

    assert (
        detected & groups["LVH_any"]
    ).sum() == 125

    assert (
        detected & groups["non_LVH"]
    ).sum() == 1

    assert (
        groups["LVH_any"] & absent
    ).sum() == 82

    assert (
        groups["LVH_any"] & present
    ).sum() == 125

    print("PASS | H6-E subtype counts reproduced")
    print("Eligible negatives:", negative.sum())

    predictions = {"TCG_SSL": base}

    for name, (root, archive) in JOBS.items():
        p = m.load(
            root, archive,
            ids, pid, y, eligible,
        )

        assert p.shape == (2146, 5)
        assert np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()

        predictions[name] = p[:, 1]

        print("PASS | Matched", name)

    rows = []

    for group, positives in groups.items():
        keep = positives | negative
        target = positives[keep]

        for model, scores in predictions.items():
            metrics = evaluate(
                target, scores[keep]
            )

            rows.append({
                "group": group,
                "model": model,
                "positive": int(positives.sum()),
                "negative": int(negative.sum()),
                **metrics,
            })

    table = pd.DataFrame(rows)

    table.to_csv(
        out/"subtype_metrics.csv",
        index=False,
    )

    for metric in ("AUROC", "AP", "sens95", "sens98"):
        print(f"\n=== H6-F | {metric} ===")

        print(
            table.pivot(
                index="group",
                columns="model",
                values=metric,
            ).round(4).to_string()
        )

    # Compare LVH-containing and non-LVH cases within STTC strata.
    conditional = []

    for status, sttc in [
        ("absent", absent),
        ("present", present),
    ]:
        for group in ("LVH_any", "non_LVH"):
            pos = groups[group] & sttc
            neg = negative & sttc

            if pos.sum() < 10:
                print(
                    "SMALL GROUP |",
                    status, group, int(pos.sum()),
                    "positives; descriptive counts only",
                )
                continue

            keep = pos | neg

            for model, scores in predictions.items():
                conditional.append({
                    "STTC": status,
                    "group": group,
                    "model": model,
                    "positive": int(pos.sum()),
                    "negative": int(neg.sum()),
                    **evaluate(
                        pos[keep], scores[keep]
                    ),
                })

    conditional = pd.DataFrame(conditional)

    conditional.to_csv(
        out/"conditional_subtype_metrics.csv",
        index=False,
    )

    print("\n=== H6-F | WITHIN STTC STRATA ===")

    print(
        conditional[[
            "STTC", "group", "model",
            "positive", "negative",
            "AUROC", "AP", "sens98",
        ]].round(4).to_string(index=False)
    )

    print("\n=== TCG SSL | PROBABILITY DISTRIBUTION ===")

    print(
        table.loc[
            table.model == "TCG_SSL",
            [
                "group", "positive",
                "positive_median",
                "negative_median",
            ],
        ].round(5).to_string(index=False)
    )

    reference = table[
        (table.group == "ALL_HYP")
        & (table.model == "TCG_SSL")
    ].iloc[0]

    np.testing.assert_allclose(
        [reference.AUROC, reference.AP],
        [.911621, .692238],
        atol=1e-6,
        rtol=0,
    )

    print("\nPASS | Original SSL HYP metrics reproduced")
    print("PASS | No training or threshold modification")
    print("DONE |", out)


def main():
    if len(sys.argv) == 2:
        experiment(Path(sys.argv[1]))
        return

    out = Path("results/hypertrophy_subtype_benchmark")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Results already exist: {out}")

    inputs = [
        AUDIT,
        REFERENCE,
        H6/"all12_head.npz",
        Path("experiments/representation/protocols/H6F.md"),
        *[
            locate(root, name)
            for root, name in JOBS.values()
        ],
    ]

    record = run(
        Path.cwd(),
        [
            sys.executable,
            "-B", "-u", "-m",
            __spec__.name,
            str(out),
        ],
        inputs,
        [out],
        "results/_provenance",
    )

    if record["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
