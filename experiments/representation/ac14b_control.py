"""Compare strong conventional and decoder-weighted consistency training."""

import fcntl
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.representation import ac14_geometry as g
from experiments.representation import ac13_invariant_transformer as ac
from experiments.commercial import train_multilabel_tcg as ml


SOURCE = Path(
    "results/ac14_geometry_v1/ef1b13546211451d9f05"
)

OUT = Path("results/ac14b_control_v1")
NAME = "E_consistency_strong"


def main():
    # Isolate the effect of decoder weighting using matched consistency controls.
    start = time.perf_counter()

    OUT.mkdir(parents=True, exist_ok=True)

    lock = (OUT / ".lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    print("=== AC14-B MATCHED CONSISTENCY CONTROL ===")

    if not (SOURCE / "DONE.txt").exists():
        raise RuntimeError("AC14 is incomplete.")

    cohort, folds = ml.load_cohort()
    targets, eligible = ml.load_targets(cohort, folds)

    ids = cohort.ecg_id.to_numpy(dtype=np.int64)
    patients = cohort.patient_id.to_numpy()

    dev = folds <= 7
    val = folds == 9

    with np.load(
        SOURCE / "geometry_features.npz",
        allow_pickle=False,
    ) as z:
        np.testing.assert_array_equal(z["ecg_id"], ids)

        clean = z["clean"]
        perturbed = z["perturbed"]
        distortion = z["distortion"]

    clean, perturbed, center, scale = g.standardize(
        clean, perturbed, dev
    )

    with np.load(
        SOURCE / "normalization.npz",
        allow_pickle=False,
    ) as z:
        np.testing.assert_allclose(center, z["center"])
        np.testing.assert_allclose(scale, z["scale"])

    print("PASS | Existing features reproduced")

    # Change the regularization coefficient only.
    g.CONDITIONS[NAME] = (50.0, False)

    predictions = []
    alternatives = []
    attentions = []
    alternative_attentions = []

    for seed in g.SEEDS:
        path = OUT / f"{NAME}_seed{seed}.npz"

        print(f"\n=== SEED {seed} ===")

        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                np.testing.assert_array_equal(
                    z["ecg_id"], ids[val]
                )

                p = z["p"]
                q = z["q"]
                a = z["a"]
                b = z["b"]

            print("Reused checkpoint.")

        else:
            model, state, epoch, loss, history = g.train(
                clean,
                perturbed,
                distortion,
                targets.astype(np.float32),
                eligible.astype(np.float32),
                np.flatnonzero(dev),
                np.flatnonzero(folds == 8),
                seed,
                NAME,
            )

            p, a = ac.predict(model, clean[val])

            modified = [
                ac.predict(model, x[val])
                for x in perturbed
            ]

            q = np.stack([item[0] for item in modified])
            b = np.stack([item[1] for item in modified])

            ac.save_model(
                OUT / f"{NAME}_seed{seed}.pt",
                {
                    "state_dict": state,
                    "seed": seed,
                    "epoch": epoch,
                    "lambda": 50.0,
                    "geometry": False,
                },
            )

            history.to_csv(
                OUT / f"history_seed{seed}.csv",
                index=False,
            )

            ac.save_npz(
                path,
                ecg_id=ids[val],
                p=p,
                q=q,
                a=a,
                b=b,
            )

            del model, state

            if g.DEVICE.type == "mps":
                torch.mps.empty_cache()

        predictions.append(p)
        alternatives.append(q)
        attentions.append(a)
        alternative_attentions.append(b)

        print(f"SAVED {len(predictions)}/{len(g.SEEDS)}")

    p = np.mean(predictions, axis=0, dtype=np.float64)
    q = np.mean(alternatives, axis=0, dtype=np.float64)
    a = np.mean(attentions, axis=0, dtype=np.float64)
    b = np.mean(alternative_attentions, axis=0, dtype=np.float64)

    ac.save_npz(
        OUT / f"{NAME}_ensemble.npz",
        ecg_id=ids[val],
        patient_id=patients[val],
        actual=targets[val],
        eligible=eligible[val],
        classes=np.asarray(ml.CLASSES),
        probabilities=p,
        perturbed_probabilities=q,
        pooling=a,
        perturbed_pooling=b,
    )

    rows = []
    quality = []

    def record(name, p, q, a, b):
        # Evaluate each intervention on the shared validation cohort.
        metrics = ac.evaluate(
            targets[val], eligible[val], p
        )

        quality.append({
            "model": name,
            "AUROC": metrics.AUROC.mean(),
            "AP": metrics.AP.mean(),
            "F1": metrics.F1.mean(),
            "Brier": metrics.Brier.mean(),
        })

        for k, cap in enumerate(g.CAPS):
            rows.append({
                "model": name,
                "cap_uV": cap,
                **g.robustness(
                    p, q[k], a, b[k], eligible[val]
                ),
            })

    record(NAME, p, q, a, b)

    with np.load(
        SOURCE / "D_geometry_strong_ensemble.npz",
        allow_pickle=False,
    ) as z:
        np.testing.assert_array_equal(
            z["ecg_id"], ids[val]
        )

        np.testing.assert_array_equal(
            z["patient_id"], patients[val]
        )

        np.testing.assert_array_equal(
            z["eligible"], eligible[val]
        )

        np.testing.assert_array_equal(
            z["actual"], targets[val]
        )

        geo_p = z["probabilities"]
        geo_q = z["perturbed_probabilities"]

        record(
            "D_geometry_strong",
            geo_p,
            geo_q,
            z["pooling"],
            z["perturbed_pooling"],
        )

    quality = pd.DataFrame(quality)
    rows = pd.DataFrame(rows)

    quality.to_csv(OUT / "classification.csv", index=False)
    rows.to_csv(OUT / "robustness.csv", index=False)

    print("\n=== MATCHED CLASSIFICATION ===")
    print(quality.round(7).to_string(index=False))

    print("\n=== MATCHED ROBUSTNESS ===")
    print(rows.round(8).to_string(index=False))

    # Compare the paired prediction changes at participant level.
    rng = np.random.default_rng(14002)
    bootstrap = []

    for k, cap in enumerate(g.CAPS):
        mask = eligible[val]

        difference = (
            np.abs(q[k] - p)
            - np.abs(geo_q[k] - geo_p)
        )

        patient = pd.DataFrame({
            "patient": patients[val],
            "sum": (difference * mask).sum(axis=1),
            "count": mask.sum(axis=1),
        }).groupby("patient").sum()

        patient = patient[patient["count"] > 0]

        values = (
            patient["sum"] / patient["count"]
        ).to_numpy()

        draws = []

        for _ in range(100):
            index = rng.integers(
                0, len(values),
                size=(100, len(values)),
            )

            draws.extend(
                values[index].mean(axis=1)
            )

        low, high = np.percentile(
            draws,
            [100 * 0.025 / 3, 100 * (1 - 0.025 / 3)],
        )

        bootstrap.append({
            "cap_uV": cap,
            "mean_geometry_improvement": values.mean(),
            "adjusted_lower": low,
            "adjusted_upper": high,
            "favors_geometry": low > 0,
        })

    bootstrap = pd.DataFrame(bootstrap)

    bootstrap.to_csv(
        OUT / "paired_robustness.csv",
        index=False,
    )

    print("\n=== PATIENT BOOTSTRAP ===")
    print("Positive differences favor geometry weighting.")
    print(bootstrap.round(9).to_string(index=False))

    elapsed = (time.perf_counter() - start) / 60

    (OUT / "DONE.txt").write_text(
        f"Completed seeds: {len(predictions)}\n"
    )

    print(f"Elapsed: {elapsed:.2f} minutes")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
