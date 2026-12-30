"""GEV8-C: matched external comparison of frozen ECG models."""

import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

from reproducibility.provenance import run
from experiments.external_validation import georgia_evaluation as ev


SOURCE = Path(
    "results/gev8b_comparators_v1/20261228_200022_984491"
)

TCG = Path(
    "results/gev7_coverage_v1/20261228_193828_814937/inference"
)

WAVE = Path(
    "results/matched_waveform_v1/38480abf8eef3854dfbd"
)

DEEP = Path(
    "results/m9_public_clinical_v1/20261228_022209/"
    "deep_full/predictions.npz"
)

TASKS = ("CD", "HYP", "STTC")
METRICS = ("AUROC", "AP", "Brier")
N_BOOT = 5000

MODELS = (
    "TCG_SSL",
    "XResNet101",
    "Inception1D",
    "DeepECG_SL",
)


def archive(path, key, ids, tasks):
    """Align predictions by recording identity."""

    with np.load(path, allow_pickle=False) as z:
        keys = z[key].astype(str)
        wanted = np.asarray(ids).astype(str)

        assert len(keys) == len(set(keys))
        assert set(keys) == set(wanted)

        lookup = {v: i for i, v in enumerate(keys)}
        order = [lookup[v] for v in wanted]

        classes = z["classes"].astype(str).tolist()

        assert len(classes) == len(set(classes))
        assert set(tasks).issubset(classes)

        p = z["probabilities"]

        assert p.shape == (len(keys), len(classes))
        assert np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()

        if "seed_probabilities" in z:
            seeds = z["seed_probabilities"]

            assert seeds.shape == (5, len(keys), len(classes))

            np.testing.assert_allclose(
                seeds.mean(axis=0),
                p, atol=2e-7, rtol=0,
            )

        return {
            task: p[order, classes.index(task)].astype(float)
            for task in tasks
        }


def inputs():
    assert (SOURCE / "DONE.txt").exists()
    assert (TCG / "DONE.txt").exists()

    common = json.loads(
        (SOURCE / "cohort.json").read_text()
    )

    ids = common["record_ids"]

    assert len(ids) == len(set(ids)) == 10281

    locked = json.loads(
        (TCG / "cohort.json").read_text()
    )

    original = locked["included_ids"]

    excluded = {
        row["record"]
        for row in common["additional_exclusions"]
    }

    assert len(excluded) == 52
    assert set(ids) == set(original) - excluded

    all_ids, labels = ev.read_reference()

    position = {
        record: i for i, record in enumerate(all_ids)
    }

    gy = labels[[position[record] for record in ids]]

    full_p, _ = ev.read_georgia(
        TCG / "predictions.npz", original
    )

    position_tcg = {
        record: i for i, record in enumerate(original)
    }

    gp_tcg = full_p[
        [position_tcg[record] for record in ids]
    ]

    py, pp_tcg, patients = ev.read_ptb()

    with np.load(ev.PTB, allow_pickle=False) as z:
        ptb_ids = z["ecg_id"]

    gp = {
        "TCG_SSL": {
            task: gp_tcg[:, j]
            for j, task in enumerate(TASKS)
        }
    }

    pp = {
        "TCG_SSL": {
            task: pp_tcg[:, j]
            for j, task in enumerate(TASKS)
        }
    }

    for model, stem in [
        ("XResNet101", "xresnet101_12lead"),
        ("Inception1D", "inception1d_12lead"),
    ]:
        gp[model] = archive(
            SOURCE / f"{stem}.npz",
            "record_id", ids, TASKS,
        )

        pp[model] = archive(
            WAVE / f"{stem}_ensemble.npz",
            "ecg_id", ptb_ids, TASKS,
        )

    gp["DeepECG_SL"] = archive(
        SOURCE / "DeepECG_SL.npz",
        "record_id", ids, ("CD", "HYP"),
    )

    pp["DeepECG_SL"] = archive(
        DEEP, "ecg_id", ptb_ids, ("CD", "HYP"),
    )

    coverage = []

    omitted = np.array([
        record not in set(ids)
        for record in all_ids
    ])

    for j, task in enumerate(TASKS):
        eligible = labels[:, j] >= 0
        analyzed = gy[:, j] >= 0

        coverage.append({
            "class": task,
            "full_eligible": int(eligible.sum()),
            "evaluated": int(analyzed.sum()),
            "positive": int((gy[:, j] == 1).sum()),
            "negative": int((gy[:, j] == 0).sum()),
            "excluded_positive": int(
                ((labels[:, j] == 1) & omitted).sum()
            ),
            "excluded_negative": int(
                ((labels[:, j] == 0) & omitted).sum()
            ),
            "coverage": analyzed.sum() / eligible.sum(),
        })

    return (
        py, pp, patients,
        gy, gp, ids,
        pd.DataFrame(coverage),
    )


def point_scores(y, predictions):
    scores = {}

    for model, classes in predictions.items():
        for task, p in classes.items():
            j = TASKS.index(task)
            keep = y[:, j] >= 0

            truth = y[keep, j]
            values = p[keep]

            scores[(model, task)] = np.array([
                roc_auc_score(truth, values),
                average_precision_score(truth, values),
                brier_score_loss(truth, values),
            ])

    return macro_scores(scores)


def macro_scores(values):
    result = dict(values)

    for model in MODELS:
        result[(model, "MACRO_CD_HYP")] = np.mean([
            values[(model, "CD")],
            values[(model, "HYP")],
        ], axis=0)

        if (model, "STTC") in values:
            result[(model, "MACRO_3")] = np.mean([
                values[(model, task)]
                for task in TASKS
            ], axis=0)

    return result


def bootstrap(y, predictions, groups, seed):
    """Use identical resampling weights for every model."""

    plans = {}

    for model, classes in predictions.items():
        for task, p in classes.items():
            plans[(model, task)] = ev.prepare(
                y[:, TASKS.index(task)], p
            )

    points = point_scores(y, predictions)

    for key, plan in plans.items():
        np.testing.assert_allclose(
            ev.metric(plan, np.ones(len(y))),
            points[key],
            atol=1e-10, rtol=0,
        )

    unique, inverse = np.unique(
        groups, return_inverse=True
    )

    n = len(unique)
    rng = np.random.default_rng(seed)

    draws = {
        key: np.empty((N_BOOT, 3))
        for key in plans
    }

    for i in range(N_BOOT):
        weights = np.bincount(
            rng.integers(n, size=n),
            minlength=n,
        )[inverse]

        for key, plan in plans.items():
            draws[key][i] = ev.metric(plan, weights)

        if (i + 1) % 500 == 0:
            print(
                f"Bootstrap {i + 1}/{N_BOOT}",
                flush=True,
            )

    for key, values in draws.items():
        assert np.isfinite(values).all(), key

    return points, macro_scores(draws)


def interval(values, tail=.025):
    return np.quantile(values, [tail, 1 - tail])


def evaluate(out):
    ev.self_test()

    py, pp, patients, gy, gp, ids, coverage = inputs()

    out.mkdir(parents=True, exist_ok=False)

    print("=== GEV8-C | MATCHED EXTERNAL COMPARISONS ===")
    print("Georgia recordings:", len(ids))

    print("\n=== ENDPOINT COVERAGE ===")
    print(coverage.round(6).to_string(index=False))

    print("\n=== PTB-XL PATIENT BOOTSTRAP ===")
    pt, pd_draws = bootstrap(
        py, pp, patients, 20261227
    )

    print("\n=== GEORGIA PAIRED RECORDING BOOTSTRAP ===")
    gt, gd_draws = bootstrap(
        gy, gp, np.asarray(ids), 20261228
    )

    rows = []

    for key in pt:
        model, endpoint = key

        for j, metric in enumerate(METRICS):
            lo, hi = interval(gd_draws[key][:, j])

            gap = (
                gd_draws[key][:, j]
                - pd_draws[key][:, j]
            )

            gap_lo, gap_hi = interval(gap)

            rows.append({
                "model": model,
                "endpoint": endpoint,
                "metric": metric,
                "PTB_XL": pt[key][j],
                "Georgia": gt[key][j],
                "Georgia_lower": lo,
                "Georgia_upper": hi,
                "transfer_delta": gt[key][j] - pt[key][j],
                "transfer_lower": gap_lo,
                "transfer_upper": gap_hi,
            })

    performance = pd.DataFrame(rows)

    comparisons = []

    for comparator in MODELS[1:]:
        shared = [
            task for task in TASKS
            if (comparator, task) in gt
        ]

        endpoints = shared + ["MACRO_CD_HYP"]

        if len(shared) == 3:
            endpoints.append("MACRO_3")

        primary = (
            "MACRO_CD_HYP"
            if comparator == "DeepECG_SL"
            else "MACRO_3"
        )

        for endpoint in endpoints:
            a = ("TCG_SSL", endpoint)
            b = (comparator, endpoint)

            for j, metric in enumerate(METRICS):
                paired = gd_draws[a][:, j] - gd_draws[b][:, j]

                lo, hi = interval(paired)

                is_primary = (
                    endpoint == primary and metric == "AUROC"
                )

                adjusted = (
                    interval(paired, tail=.025 / 3)
                    if is_primary else (np.nan, np.nan)
                )

                transfer = (
                    paired
                    - (pd_draws[a][:, j] - pd_draws[b][:, j])
                )

                transfer_lo, transfer_hi = interval(transfer)

                comparisons.append({
                    "reference": comparator,
                    "endpoint": endpoint,
                    "metric": metric,
                    "primary": is_primary,
                    "TCG_minus_reference": gt[a][j] - gt[b][j],
                    "lower_95": lo,
                    "upper_95": hi,
                    "adjusted_lower": adjusted[0],
                    "adjusted_upper": adjusted[1],
                    "relative_transfer_delta": (
                        (gt[a][j] - pt[a][j])
                        - (gt[b][j] - pt[b][j])
                    ),
                    "relative_transfer_lower": transfer_lo,
                    "relative_transfer_upper": transfer_hi,
                })

    contrasts = pd.DataFrame(comparisons)

    expanded = point_scores(np.abs(gy), gp)

    expanded_rows = []

    for (model, endpoint), values in expanded.items():
        expanded_rows.append({
            "model": model,
            "endpoint": endpoint,
            **dict(zip(METRICS, values)),
        })

    coverage.to_csv(out / "coverage.csv", index=False)

    performance.to_csv(
        out / "performance.csv", index=False
    )

    contrasts.to_csv(
        out / "paired_comparisons.csv", index=False
    )

    pd.DataFrame(expanded_rows).to_csv(
        out / "expanded_metrics.csv", index=False
    )

    print("\n=== MATCHED MACRO AUROC ===")

    selected = performance[
        performance.endpoint.str.startswith("MACRO")
        & performance.metric.eq("AUROC")
    ]

    print(selected.round(6).to_string(index=False))

    print("\n=== CLASSWISE AUROC AND EXTERNAL TRANSFER ===")

    selected = performance[
        performance.endpoint.isin(TASKS)
        & performance.metric.eq("AUROC")
    ]

    print(
        selected[
            ["model", "endpoint", "PTB_XL",
             "Georgia", "transfer_delta"]
        ].round(6).to_string(index=False)
    )

    print("\n=== PRIMARY PAIRED AUROC CONTRASTS ===")

    print(
        contrasts[contrasts.primary][[
            "reference",
            "endpoint",
            "TCG_minus_reference",
            "adjusted_lower",
            "adjusted_upper",
            "relative_transfer_delta",
        ]].round(6).to_string(index=False)
    )

    print("\n=== COMMON CD/HYP MACRO METRICS ===")

    selected = performance[
        performance.endpoint.eq("MACRO_CD_HYP")
    ]

    print(
        selected[[
            "model", "metric", "PTB_XL",
            "Georgia", "transfer_delta",
        ]].round(6).to_string(index=False)
    )

    print("PASS | Identical cohort and endpoint eligibility")
    print("PASS | Weighted metrics verified against scikit-learn")
    print("PASS | Paired resampling and adjusted primary contrasts")
    print("PASS | No model or threshold modifications")

    (out / "DONE.txt").write_text("PASS\n")

    print("DONE |", out)


def launch():
    out = Path("results/gev8c_statistics_v1") / (
        datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    record = run(
        Path.cwd(),
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.external_validation."
            "georgia_comparator_statistics",
            "--out", str(out),
        ],
        inputs=[
            SOURCE,
            TCG,
            ev.PTB,
            ev.REF,
            DEEP,
            WAVE / "xresnet101_12lead_ensemble.npz",
            WAVE / "inception1d_12lead_ensemble.npz",
            Path("experiments/external_validation/protocols/GEV8C.md"),
        ],
        outputs=[out],
        manifest_dir="results/_provenance/gev8c",
        seeds=[20261227, 20261228],
    )

    assert record["status"] == "completed", record["status"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out is None:
        launch()
    else:
        evaluate(args.out)
