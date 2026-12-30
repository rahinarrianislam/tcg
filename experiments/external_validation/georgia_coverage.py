"""GEV7-B: frozen external validation with explicit coverage."""

import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from reproducibility.provenance import run, sha256
from experiments.external_validation import georgia_evaluation as ev


ROOT = Path("results/gev7_coverage_v1")
EX = Path("results/georgia_extraction_v1")
SSL = Path("results/ssl_morphology_v1/d87089eb724fc6f9569a")
CACHE = Path("results/ac15_hierarchical_v1/514dfbf2741ce8cd41a8")
DOC = Path("experiments/external_validation/protocols/GEV7B.md")

FAILURES = {
    "E03159": "unsupported_37_beats",
    "E03843": "svd_nonconvergence",
    "E04603": "nonfinite_signal",
    "E05195": "unsupported_37_beats",
    "E05974": "no_eligible_beats",
    "E06072": "nonfinite_signal",
    "E06909": "nonfinite_signal",
    "E07675": "nonfinite_signal",
    "E07816": "svd_nonconvergence",
    "E07941": "nonfinite_signal",
    "E08321": "nonfinite_signal",
}


def save_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def cohort(retry):
    """Lock extraction eligibility without reading labels."""

    summary = EX / "full_summary.csv"
    frame = pd.read_csv(summary, dtype={"record": str})
    repeated = pd.read_csv(
        retry / "retry_summary.csv", dtype={"record": str}
    )
    protocol = json.loads(
        (retry / "protocol.json").read_text()
    )

    assert (retry / "DONE.txt").exists()
    assert len(frame) == 10344
    assert frame.record.is_unique
    assert len(repeated) == 11
    assert repeated.record.is_unique
    assert set(repeated.record) == set(FAILURES)
    assert repeated.status.eq("failed").all()
    assert protocol["original_summary_sha256"] == sha256(summary)

    good = frame.status.isin(["success", "cached"])

    ids = sorted(frame.loc[good, "record"])
    excluded = sorted(frame.loc[~good, "record"])

    assert len(ids) == 10333
    assert set(excluded) == set(FAILURES)

    archives = {
        p.stem for p in (EX / "tensors").glob("*.npz")
    }
    assert archives == set(ids)

    return {
        "total_recordings": 10344,
        "included_recordings": len(ids),
        "coverage": len(ids) / 10344,
        "included_ids": ids,
        "excluded": FAILURES,
        "extraction_summary_sha256": sha256(summary),
        "retry_summary_sha256": sha256(
            retry / "retry_summary.csv"
        ),
        "protocol_sha256": sha256(DOC),
    }


def inference(retry, out):
    """Reuse the exact original frozen inference functions."""

    import fcntl
    from experiments.external_validation import (
        georgia_frozen_inference as frozen,
    )

    with (EX / ".lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        locked = cohort(retry)
        ids = locked["included_ids"]

        source_ids = [
            p.stem for p in frozen.DATA.rglob("*.hea")
        ]
        assert len(source_ids) == len(set(source_ids)) == 10344
        assert set(source_ids) == set(ids) | set(FAILURES)

        out.mkdir(parents=True, exist_ok=False)
        save_json(out / "cohort.json", locked)

        print("=== GEV7-B | FROZEN GEORGIA INFERENCE ===")
        print("Locked cohort:", len(ids))
        print("Excluded extraction failures:", len(FAILURES))
        print("Device:", frozen.ac15.DEVICE)

        models, center, scale, hashes = frozen.verify()

        parts, attentions, clipped = [], [], []

        for start in range(0, len(ids), 64):
            batch = ids[start:start + 64]

            values = [
                frozen.external_features(
                    EX / "tensors" / f"{key}.npz",
                    center, scale,
                )
                for key in batch
            ]

            features, offsets = frozen.pack(
                [value[0] for value in values]
            )

            clipped.extend(value[1] for value in values)

            pp, aa = [], []

            for model in models:
                p, a = frozen.ac15.evaluate_model(
                    model, features, offsets,
                    np.arange(len(batch)),
                )

                assert p.shape == (len(batch), 5)
                assert a.shape == (len(batch), 5, 12)
                assert np.isfinite(p).all()
                assert np.isfinite(a).all()
                assert ((p >= 0) & (p <= 1)).all()

                np.testing.assert_allclose(
                    a.sum(axis=-1), 1, atol=1e-5
                )

                pp.append(p)
                aa.append(a)

            parts.append(np.stack(pp))
            attentions.append(np.mean(aa, axis=0))

            if start % 640 == 0 or start + len(batch) == len(ids):
                print(
                    f"Inference {start + len(batch)}/{len(ids)}",
                    flush=True,
                )

        seed_p = np.concatenate(parts, axis=1)
        assert seed_p.shape == (5, len(ids), 5)

        prediction = out / "predictions.npz"

        np.savez_compressed(
            prediction,
            record_id=np.asarray(ids),
            classes=np.asarray(frozen.CLASSES),
            seeds=np.asarray(frozen.SEEDS),
            probabilities=seed_p.mean(axis=0),
            seed_probabilities=seed_p,
            attention=np.concatenate(attentions),
            feature_clipped_fraction=np.asarray(clipped),
        )

        save_json(out / "configuration.json", {
            "model_sha256": hashes,
            "prediction_sha256": sha256(prediction),
            "cohort_sha256": sha256(out / "cohort.json"),
            "normalization_sha256": __import__("hashlib").sha256(
                center.tobytes() + scale.tobytes()
            ).hexdigest(),
            "labels_read": False,
        })

        assert cohort(retry) == locked

        (out / "DONE.txt").write_text("PASS\n")

        print("PASS | Frozen inference complete")
        print("PASS | Original extraction inventory retained")
        print("PASS | No Georgia diagnostic labels read")
        print("DONE |", out)


def missing_bounds(y, p, missing):
    """Conservative bounds without imputing missing predictions."""

    from sklearn.metrics import (
        roc_auc_score, average_precision_score,
    )

    usable = y >= 0
    y, p = y[usable], p[usable]
    missing = missing[missing >= 0]

    all_y = np.r_[y, missing]

    # Hypothetical rank extremes, not actual model predictions.
    favorable = np.r_[p, np.where(missing == 1, 2.0, -1.0)]
    unfavorable = np.r_[p, np.where(missing == 1, -1.0, 2.0)]

    loss = float(np.sum((p - y) ** 2))
    n = len(all_y)

    return {
        "AUROC": [
            float(roc_auc_score(all_y, unfavorable)),
            float(roc_auc_score(all_y, favorable)),
        ],
        "AP": [
            float(average_precision_score(all_y, unfavorable)),
            float(average_precision_score(all_y, favorable)),
        ],
        "Brier": [loss / n, (loss + len(missing)) / n],
    }


def test_bounds():
    from itertools import product
    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        brier_score_loss,
    )

    y = np.array([0, 1, 0, 1])
    p = np.array([0.2, 0.7, 0.4, 0.8])
    missing = np.array([0, 1])
    bounds = missing_bounds(y, p, missing)

    for values in product([0., 0.5, 1.], repeat=2):
        full_y = np.r_[y, missing]
        full_p = np.r_[p, values]

        for name, fn in [
            ("AUROC", roc_auc_score),
            ("AP", average_precision_score),
            ("Brier", brier_score_loss),
        ]:
            score = fn(full_y, full_p)
            lo, hi = bounds[name]
            assert lo - 1e-12 <= score <= hi + 1e-12

    print("PASS | Missing-prediction bounds")


def evaluation(source, out):
    """Evaluate only after frozen predictions are finalized."""

    assert (source / "DONE.txt").exists()

    locked = json.loads(
        (source / "cohort.json").read_text()
    )
    config = json.loads(
        (source / "configuration.json").read_text()
    )
    prediction = source / "predictions.npz"

    assert config["labels_read"] is False
    assert config["prediction_sha256"] == sha256(prediction)
    assert config["cohort_sha256"] == sha256(
        source / "cohort.json"
    )

    ev.self_test()
    test_bounds()

    ids, full_y = ev.read_reference()
    included = locked["included_ids"]

    assert len(included) == len(set(included)) == 10333
    assert locked["excluded"] == FAILURES
    assert set(ids) == set(included) | set(FAILURES)

    position = {key: i for i, key in enumerate(ids)}
    keep = np.array([position[key] for key in included])
    omit = np.array([position[key] for key in sorted(FAILURES)])

    gp, clipping = ev.read_georgia(prediction, included)

    with np.load(prediction, allow_pickle=False) as z:
        assert z["seed_probabilities"].shape == (5, 10333, 5)
        np.testing.assert_allclose(
            z["seed_probabilities"].mean(axis=0),
            z["probabilities"], atol=1e-7, rtol=0,
        )

    py, pp, patients = ev.read_ptb()

    pt, pb = ev.bootstrap(py, pp, patients, 20261227)

    np.testing.assert_allclose(
        pt[:, 0],
        [.9362, .9116, .9415, .9298],
        atol=.00006, rtol=0,
    )

    out.mkdir(parents=True, exist_ok=False)

    result = {
        "cohort_total": 10344,
        "evaluable_recordings": 10333,
        "extraction_coverage": 10333 / 10344,
        "reference_sha256": ev.REF_SHA,
        "prediction_sha256": sha256(prediction),
        "bootstrap_replicates": ev.N_BOOT,
        "georgia_resampling_unit": "recording",
        "clipping": clipping,
    }

    print("=== MATCHED PTB-XL BASELINE ===")
    result["ptbxl"] = ev.summarize(pt, pb)

    coverage_rows = []
    bound_rows = []

    for mode, labels in [
        ("primary", full_y),
        ("expanded", np.abs(full_y)),
    ]:
        gy = labels[keep]
        missing = labels[omit]

        print(f"\n=== GEORGIA {mode.upper()} ===")

        gt, gb = ev.bootstrap(
            gy, gp, included, 20261228
        )

        result[mode] = {
            "metrics": ev.summarize(gt, gb)
        }

        print("=== GEORGIA MINUS PTB-XL ===")
        result[mode]["difference"] = ev.summarize(
            gt - pt, gb - pb
        )

        for j, task in enumerate(ev.TASKS):
            total = int((labels[:, j] >= 0).sum())
            available = int((gy[:, j] >= 0).sum())

            coverage_rows.append({
                "mode": mode,
                "class": task,
                "full_eligible": total,
                "evaluated": available,
                "evaluated_positive": int((gy[:, j] == 1).sum()),
                "missing_positive": int((missing[:, j] == 1).sum()),
                "missing_negative": int((missing[:, j] == 0).sum()),
                "missing_masked": int((missing[:, j] == -1).sum()),
                "coverage": available / total,
            })

            for metric, bounds in missing_bounds(
                gy[:, j], gp[:, j], missing[:, j]
            ).items():
                bound_rows.append({
                    "mode": mode,
                    "class": task,
                    "metric": metric,
                    "lower": bounds[0],
                    "upper": bounds[1],
                })

    cov = pd.DataFrame(coverage_rows)
    bounds = pd.DataFrame(bound_rows)

    macro = bounds.groupby(
        ["mode", "metric"], as_index=False
    )[["lower", "upper"]].mean()
    macro["class"] = "Macro"

    bounds = pd.concat([bounds, macro], ignore_index=True)

    cov.to_csv(out / "coverage.csv", index=False)
    bounds.to_csv(out / "missing_bounds.csv", index=False)

    save_json(out / "metrics.json", result)

    print("\n=== CLASSWISE EXTRACTION COVERAGE ===")
    print(cov.to_string(index=False))

    print("\n=== PRIMARY MISSING-PREDICTION BOUNDS ===")
    print(
        bounds[bounds["mode"] == "primary"]
        .round(6).to_string(index=False)
    )

    (out / "DONE.txt").write_text("PASS\n")
    print("DONE |", out)


def launch(retry):
    """Use separate provenance records for inference and scoring."""

    destination = ROOT / datetime.datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    infer = destination / "inference"
    evaluate = destination / "evaluation"

    # Exact PTB-XL verification tensor inputs.
    with np.load(SSL / "C_ssl_ensemble.npz",
                 allow_pickle=False) as archive:
        ids = archive["ecg_id"]

    selected = ids[
        np.linspace(0, len(ids) - 1, 16, dtype=int)
    ]

    inputs = [
        EX / "tensors",
        EX / "full_summary.csv",
        retry,
        DOC,
        CACHE / "beat_features.npz",
        SSL / "C_ssl_ensemble.npz",
        *[SSL / f"C_ssl_seed{s}.pt" for s in range(42, 47)],
        *[
            Path("results/hyp_twelve_lead_v1/tensors")
            / f"tcg12_{int(key)}.npz"
            for key in selected
        ],
    ]

    command = [
        sys.executable, "-B", "-u", "-m",
        "experiments.external_validation.georgia_coverage",
    ]

    record = run(
        Path.cwd(),
        command + [
            "--stage", "infer",
            "--retry", str(retry),
            "--out", str(infer),
        ],
        inputs=inputs,
        outputs=[infer],
        manifest_dir="results/_provenance/gev7b",
        seeds=list(range(42, 47)),
    )

    assert record["status"] == "completed", record["status"]

    record = run(
        Path.cwd(),
        command + [
            "--stage", "evaluate",
            "--source", str(infer),
            "--out", str(evaluate),
        ],
        inputs=[infer, ev.REF, ev.PTB, DOC],
        outputs=[evaluate],
        manifest_dir="results/_provenance/gev7b",
        seeds=[20261227, 20261228],
    )

    assert record["status"] == "completed", record["status"]

    print("\nPASS | Both provenance stages completed")
    print("RUN:", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=["run", "infer", "evaluate", "test"],
        default="run",
    )
    parser.add_argument("--retry", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.stage == "test":
        ev.self_test()
        test_bounds()
    elif args.stage == "run":
        launch(args.retry)
    elif args.stage == "infer":
        inference(args.retry, args.out)
    else:
        evaluation(args.source, args.out)
