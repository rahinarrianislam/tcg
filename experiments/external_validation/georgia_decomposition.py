"""GEV7-C: descriptive decomposition of external transfer loss."""

import argparse
import datetime
import hashlib
import json
import re
import sys

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

from reproducibility.provenance import run, sha256
from experiments.external_validation import georgia_evaluation as ev
from experiments.external_validation import georgia_reference as ref


SOURCE = Path(
    "results/gev7_coverage_v1/20261228_193828_814937"
)
PRED = SOURCE / "inference/predictions.npz"
SUMMARY = Path("results/georgia_extraction_v1/full_summary.csv")
TENSORS = Path("results/hyp_twelve_lead_v1/tensors")
DOC = Path("experiments/external_validation/protocols/GEV7C.md")

TASKS = ("CD", "HYP", "STTC")


def auc_pair(positive, negative):
    y = np.r_[
        np.ones(len(positive)),
        np.zeros(len(negative)),
    ]
    return float(
        roc_auc_score(y, np.r_[positive, negative])
    )


def quality_pairs(y, p, bins, n_bins):
    """Exact AUROC decomposition by positive/negative strata."""

    pos = [p[(y == 1) & (bins == k)] for k in range(n_bins)]
    neg = [p[(y == 0) & (bins == k)] for k in range(n_bins)]

    pn = np.array([len(v) for v in pos])
    nn = np.array([len(v) for v in neg])

    assert pn.sum() > 0 and nn.sum() > 0

    weights = np.outer(pn / pn.sum(), nn / nn.sum())
    concordance = np.full((n_bins, n_bins), np.nan)

    for i in range(n_bins):
        for j in range(n_bins):
            if pn[i] and nn[j]:
                concordance[i, j] = auc_pair(pos[i], neg[j])

    reconstructed = float(np.nansum(weights * concordance))
    eligible = y >= 0

    np.testing.assert_allclose(
        reconstructed,
        roc_auc_score(y[eligible], p[eligible]),
        atol=1e-12, rtol=0,
    )

    return reconstructed, concordance, weights, pn, nn


def test_pairs():
    y = np.array([0, 0, 1, 1, 0, 1, -1])
    p = np.array([.1, .8, .5, .8, .3, .7, .5])
    bins = np.array([0, 1, 0, 1, 0, 1, 0])

    quality_pairs(y, p, bins, 2)
    print("PASS | Pairwise AUROC decomposition and tied scores")


def load_codes():
    """Reproduce frozen crosswalk from all original headers."""

    codes = {}
    frequencies = Counter()

    for path in sorted(ref.ROOT.rglob("*.hea")):
        lines = path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

        dx = [
            line.split(":", 1)[1]
            for line in lines
            if re.match(r"^\s*#\s*Dx\s*:", line, re.I)
        ]

        assert len(dx) == 1
        assert path.stem not in codes

        values = {c.strip() for c in dx[0].split(",")}
        codes[path.stem] = values
        frequencies.update(values)

    digest = hashlib.sha256(
        str(sorted(frequencies.items())).encode()
    ).hexdigest()

    assert digest == (
        "53cd7470356def225179375fc55dbcec"
        "60cc7158aa8614c2bb8ce4d31d2fc57f"
    )

    assert len(codes) == 10344

    return codes


def quality_data(ptb_ids, georgia_ids):
    ptb = []

    for record in ptb_ids:
        path = TENSORS / f"tcg12_{int(record)}.npz"

        with np.load(path, allow_pickle=False) as z:
            rmse = np.asarray(z["rmse_mV"], dtype=float)

            assert np.isfinite(rmse).all()
            assert (rmse >= 0).all()

            ptb.append([
                float(np.median(rmse) * 1000),
                len(z["qrs_samples"]),
            ])

    frame = pd.read_csv(SUMMARY, dtype={"record": str})

    assert frame.record.is_unique

    frame = frame.set_index("record").loc[georgia_ids]

    assert frame.status.isin(["success", "cached"]).all()

    georgia = frame[
        ["median_rmse_uV", "beats"]
    ].to_numpy(dtype=float)

    ptb = np.asarray(ptb)

    assert np.isfinite(ptb).all()
    assert np.isfinite(georgia).all()
    assert (ptb[:, 0] >= 0).all()
    assert (georgia[:, 0] >= 0).all()
    assert (ptb[:, 1] >= 1).all()
    assert (georgia[:, 1] >= 1).all()

    return ptb, georgia


def probability_metrics(y, p, target_prevalence):
    keep = y >= 0
    y, p = y[keep], p[keep]

    prevalence = float(y.mean())
    brier = float(brier_score_loss(y, p))

    weights = np.where(
        y == 1,
        target_prevalence / prevalence,
        (1 - target_prevalence) / (1 - prevalence),
    )

    bins = np.minimum((p * 10).astype(int), 9)
    ece = 0.0

    for b in range(10):
        selected = bins == b

        if selected.any():
            ece += selected.mean() * abs(
                p[selected].mean() - y[selected].mean()
            )

    return {
        "n": len(y),
        "prevalence": prevalence,
        "mean_probability": float(p.mean()),
        "AUROC": float(roc_auc_score(y, p)),
        "AP": float(average_precision_score(y, p)),
        "AP_at_PTB_prevalence": float(
            average_precision_score(
                y, p, sample_weight=weights
            )
        ),
        "Brier": brier,
        "Brier_skill": 1 - brier / (
            prevalence * (1 - prevalence)
        ),
        "ECE_10": float(ece),
    }


def analyze(out):
    test_pairs()

    config = json.loads(
        (SOURCE / "inference/configuration.json").read_text()
    )

    assert sha256(PRED) == config["prediction_sha256"]

    locked = json.loads(
        (SOURCE / "inference/cohort.json").read_text()
    )

    assert config["cohort_sha256"] == sha256(
        SOURCE / "inference/cohort.json"
    )

    ids = locked["included_ids"]
    assert len(ids) == len(set(ids)) == 10333

    reference_ids, reference_y = ev.read_reference()

    lookup = {
        record: i for i, record in enumerate(reference_ids)
    }

    gy = reference_y[[lookup[record] for record in ids]]
    gp, clipping = ev.read_georgia(PRED, ids)

    py, pp, _ = ev.read_ptb()

    with np.load(ev.PTB, allow_pickle=False) as z:
        ptb_ids = z["ecg_id"]

    codes = load_codes()

    reproduced = np.asarray([
        [
            1 if codes[record].intersection(pos.split())
            else -1 if codes[record].intersection(amb.split())
            else 0
            for _, pos, amb in ref.RULES
        ]
        for record in reference_ids
    ])

    np.testing.assert_array_equal(reproduced, reference_y)

    expected = json.loads(
        (SOURCE / "evaluation/metrics.json").read_text()
    )

    pq, gq = quality_data(ptb_ids, ids)

    out.mkdir(parents=True, exist_ok=False)

    quality_rows = []

    for dataset, quality in [
        ("PTB-XL", pq), ("Georgia", gq),
    ]:
        for j, name in enumerate(["RMSE_uV", "beats"]):
            v = quality[:, j]

            quality_rows.append({
                "dataset": dataset,
                "variable": name,
                "median": np.median(v),
                "p25": np.percentile(v, 25),
                "p75": np.percentile(v, 75),
                "p95": np.percentile(v, 95),
            })

    quality = pd.DataFrame(quality_rows)

    scores = []
    standardized = []
    subtypes = []

    for j, task in enumerate(TASKS):
        pty = py[:, j]
        gyy = gy[:, j]

        prevalence = pty[pty >= 0].mean()

        for name, y, p, stored in [
            ("PTB-XL", pty, pp[:, j], expected["ptbxl"]),
            ("Georgia", gyy, gp[:, j],
             expected["primary"]["metrics"]),
        ]:
            metrics = probability_metrics(y, p, prevalence)

            for metric in ["AUROC", "AP", "Brier"]:
                np.testing.assert_allclose(
                    metrics[metric],
                    stored[task][metric]["estimate"],
                    atol=1e-8, rtol=0,
                )

            scores.append({
                "dataset": name,
                "class": task,
                **metrics,
            })

        # Standardize Georgia pairwise AUC to the
        # PTB-XL class-conditional quality distributions.
        for q, cuts, name in [
            (0, [10, 20], "RMSE"),
            (1, [8.5, 12.5], "beats"),
        ]:
            pbins = np.digitize(pq[:, q], cuts)
            gbins = np.digitize(gq[:, q], cuts)

            pa, _, pw, _, _ = quality_pairs(
                pty, pp[:, j], pbins, 3
            )

            ga, gm, _, _, _ = quality_pairs(
                gyy, gp[:, j], gbins, 3
            )

            supported = np.isfinite(gm[pw > 0]).all()

            adjusted = (
                float(np.nansum(gm * pw))
                if supported else np.nan
            )

            standardized.append({
                "class": task,
                "stratification": name,
                "PTB_AUROC": pa,
                "Georgia_AUROC": ga,
                "Georgia_standardized": adjusted,
                "original_gap": ga - pa,
                "remaining_gap": adjusted - pa,
                "composition_component": ga - adjusted,
            })

        # Disjoint positive diagnostic-code signatures.
        positive_codes = set(ref.RULES[j][1].split())

        groups = {}

        for i, record in enumerate(ids):
            if gyy[i] == 1:
                signature = "|".join(
                    sorted(codes[record] & positive_codes)
                )

                assert signature

                groups.setdefault(signature, []).append(i)

        negatives = gp[gyy == 0, j]
        total_positive = int((gyy == 1).sum())

        contribution = 0.0

        for signature, positions in groups.items():
            p = gp[positions, j]
            auc = auc_pair(p, negatives)
            weight = len(p) / total_positive

            contribution += weight * auc

            subtypes.append({
                "class": task,
                "native_codes": signature,
                "positives": len(p),
                "AUROC": auc,
                "error_contribution": weight * (1 - auc),
            })

        np.testing.assert_allclose(
            contribution,
            roc_auc_score(
                gyy[gyy >= 0],
                gp[gyy >= 0, j],
            ),
            atol=1e-12, rtol=0,
        )

    probability = pd.DataFrame(scores)
    standard = pd.DataFrame(standardized)

    subtypes = pd.DataFrame(subtypes).sort_values(
        ["class", "error_contribution"],
        ascending=[True, False],
    )

    quality.to_csv(out / "quality.csv", index=False)
    probability.to_csv(out / "probability_metrics.csv", index=False)
    standard.to_csv(out / "quality_standardization.csv", index=False)
    subtypes.to_csv(out / "native_subtypes.csv", index=False)

    print("\n=== REPRESENTATION QUALITY ===")
    print(quality.round(5).to_string(index=False))

    print("\n=== PROBABILITY AND PREVALENCE ANALYSIS ===")
    print(probability.round(5).to_string(index=False))

    print("\n=== QUALITY-STANDARDIZED AUROC ===")
    print(standard.round(6).to_string(index=False))

    print("\n=== LARGEST NATIVE SUBTYPE ERROR CONTRIBUTIONS ===")
    print(
        subtypes.groupby("class").head(8)
        .round(6).to_string(index=False)
    )

    print("\n=== FEATURE CLIPPING ===")
    print(clipping)

    print("PASS | Original GEV7-B metrics reproduced")
    print("PASS | Frozen diagnostic crosswalk reproduced")
    print("PASS | Subgroup contributions close exactly")
    print("PASS | No training or prediction changes")

    (out / "DONE.txt").write_text("PASS\n")

    print("DONE |", out)


def launch():
    with np.load(ev.PTB, allow_pickle=False) as z:
        ids = z["ecg_id"]

    headers = sorted(ref.ROOT.rglob("*.hea"))

    assert len(headers) == 10344

    out = Path("results/gev7c_decomposition_v1") / (
        datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    record = run(
        Path.cwd(),
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.external_validation.georgia_decomposition",
            "--out", str(out),
        ],
        inputs=[
            SOURCE,
            ev.PTB,
            ev.REF,
            SUMMARY,
            DOC,
            *headers,
            *[
                TENSORS / f"tcg12_{int(key)}.npz"
                for key in ids
            ],
        ],
        outputs=[out],
        manifest_dir="results/_provenance/gev7c",
        seeds=[],
    )

    assert record["status"] == "completed", record["status"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out is None:
        launch()
    else:
        analyze(args.out)
