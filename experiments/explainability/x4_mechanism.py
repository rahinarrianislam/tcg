"""Mechanistic analysis of analytical ambiguity robustness."""

from experiments.explainability import x4_ambiguity as a
from experiments.explainability import x4_distributed as b
from experiments.explainability import x4_shapley as c

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

ROOT = Path("results/x4_mechanism_v1")

SOURCE = Path(
    'results/shapley_explanations'
)

SEEDS = c.SEEDS
CLASSES = c.CLASSES
ARMS = c.ARMS

DRAWS = 10000
SEED = 271229


def rms(x):
    return np.sqrt(
        np.mean(np.square(x))
    )


def relative_l2(original, candidate):
    return (
        np.linalg.norm(candidate-original)
        / max(np.linalg.norm(original), 1e-12)
    )


def cosine(original, candidate):
    original = original.ravel()
    candidate = candidate.ravel()

    denominator = (
        np.linalg.norm(original)
        * np.linalg.norm(candidate)
    )

    if denominator <= 1e-12:
        return np.nan

    return np.dot(
        original, candidate
    ) / denominator


def paired_statistics(df):
    rng = np.random.default_rng(SEED)
    rows = []

    # Five diagnostic classes, two endpoints.
    for name in CLASSES:
        group = df[df["class"] == name]

        for metric in (
            "probability_drift",
            "attribution_relative_l1",
        ):
            paired = group.pivot(
                index="patient_id",
                columns="arm",
                values=metric,
            ).dropna()

            delta = (
                paired["control"]
                - paired["equivalent"]
            ).to_numpy()

            draws = np.median(
                delta[
                    rng.integers(
                        0, len(delta),
                        size=(DRAWS, len(delta)),
                    )
                ],
                axis=1,
            )

            rows.append({
                "class": name,
                "metric": metric,
                "patients": len(delta),
                "median_control_minus_equivalent":
                    np.median(delta),
                "adjusted_lower":
                    np.quantile(draws, .0025),
                "adjusted_upper":
                    np.quantile(draws, .9975),
            })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke",
        action="store_true",
    )
    args = parser.parse_args()

    start = perf_counter()

    selected = pd.read_csv(
        b.REFERENCE / "selected_witnesses.csv"
    )

    with np.load(
        SOURCE / "attributions.npz",
        allow_pickle=False,
    ) as z:
        np.testing.assert_array_equal(
            z["ecg_id"],
            selected.ecg_id.to_numpy(),
        )

        np.testing.assert_array_equal(
            z["seeds"], SEEDS
        )

        np.testing.assert_array_equal(
            z["classes"], CLASSES
        )

        np.testing.assert_array_equal(
            z["arms"], ARMS
        )

        phi = z["phi"].astype(np.float64)

        reference = z[
            "probabilities"
        ].astype(np.float64)

    if args.smoke:
        selected = selected.head(2)
        phi = phi[:, :2]
        reference = reference[:, :6]

    models, center, scale, hashes = (
        a.load_models()
    )

    torch.set_num_threads(2)

    hashes.update({
        "script": a.sha(Path(__file__)),
        "x4a": a.sha(Path(a.__file__)),
        "x4b": a.sha(Path(b.__file__)),
        "x4c": a.sha(Path(c.__file__)),
        "attributions": a.sha(
            SOURCE / "attributions.npz"
        ),
        "patients": len(selected),
    })

    fingerprint = hashlib.sha256(
        json.dumps(
            hashes,
            sort_keys=True,
        ).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('explanation_mechanism', fingerprint)
    output.mkdir(parents=True, exist_ok=True)

    if (output / "DONE.txt").exists():
        print("DONE | Existing run", output)
        return

    (output / "provenance.json").write_text(
        json.dumps(hashes, indent=2)
    )

    features, offsets = c.prepare_inputs(
        selected,
        center,
        scale,
    )

    all_hidden = []
    all_p = []

    print("\n=== X4-D | MECHANISTIC ANALYSIS ===")
    print("Patients:", len(selected))
    print("Output:", output)

    for i, (seed, model) in enumerate(
        zip(SEEDS, models)
    ):
        with torch.inference_mode():
            hidden, p, _ = c.x3.extract(
                model,
                features,
                offsets,
                np.arange(len(offsets)-1),
            )

        np.testing.assert_allclose(
            p,
            reference[i],
            atol=2e-4,
            rtol=0,
        )

        a.require(
            np.isfinite(hidden).all(),
            "Nonfinite lead embeddings",
        )

        all_hidden.append(
            hidden.astype(np.float64)
        )

        all_p.append(
            p.astype(np.float64)
        )

        print(
            f"PASS | Seed {seed} "
            f"| X4-C reproduction",
            flush=True,
        )

    hidden = np.stack(all_hidden)

    probabilities = np.stack(
        all_p
    ).reshape(
        len(SEEDS),
        len(selected),
        3,
        len(CLASSES),
    )

    a.require(
        hidden.shape[1] == len(selected)*3,
        "Unexpected embedding shape",
    )

    rows = []
    embedding_rows = []
    seed_rows = []

    for i, w in enumerate(
        selected.itertuples(index=False)
    ):
        j = 3*i

        original_features = features[
            offsets[j]:offsets[j+1]
        ].astype(np.float64)

        for k, arm in enumerate(ARMS[1:], 1):
            candidate_features = features[
                offsets[j+k]:offsets[j+k+1]
            ].astype(np.float64)

            a.require(
                original_features.shape
                == candidate_features.shape,
                "Beat count changed",
            )

            feature_delta = (
                candidate_features
                - original_features
            )

            feature_relative = relative_l2(
                original_features,
                candidate_features,
            )

            affected = np.any(
                np.abs(feature_delta) > 1e-8,
                axis=-1,
            )

            # Compare embeddings within each model.
            # Do not average independently learned latent spaces.
            embedding_relative = []
            embedding_cosines = []

            for s, seed in enumerate(SEEDS):
                h0 = hidden[s, j]
                h1 = hidden[s, j+k]

                rel = relative_l2(h0, h1)
                cos = cosine(h0, h1)

                embedding_relative.append(rel)
                embedding_cosines.append(cos)

                embedding_rows.append({
                    "ecg_id": int(w.ecg_id),
                    "patient_id": w.patient_id,
                    "seed": seed,
                    "arm": arm,
                    "feature_relative_l2":
                        feature_relative,
                    "embedding_relative_l2": rel,
                    "embedding_cosine": cos,
                    "embedding_rmse": rms(h1-h0),
                })

            for t, name in enumerate(CLASSES):
                p0 = probabilities[:, i, 0, t]
                p1 = probabilities[:, i, k, t]

                signed_delta = p1-p0

                mean_seed_drift = np.mean(
                    np.abs(signed_delta)
                )

                ensemble_drift = abs(
                    signed_delta.mean()
                )

                cancellation = (
                    1 - ensemble_drift
                    / mean_seed_drift
                    if mean_seed_drift > 1e-12
                    else np.nan
                )

                original_phi = phi[:, i, 0, t]
                candidate_phi = phi[:, i, k, t]

                original_mean = original_phi.mean(
                    axis=0
                )

                candidate_mean = candidate_phi.mean(
                    axis=0
                )

                attribution_delta = (
                    candidate_mean-original_mean
                )

                for s, seed in enumerate(SEEDS):
                    seed_rows.append({
                        "ecg_id": int(w.ecg_id),
                        "patient_id": w.patient_id,
                        "class": name,
                        "arm": arm,
                        "seed": seed,
                        "probability_drift":
                            abs(signed_delta[s]),
                        "attribution_cosine":
                            cosine(
                                original_phi[s],
                                candidate_phi[s],
                            ),
                        "attribution_l1":
                            np.abs(
                                candidate_phi[s]
                                - original_phi[s]
                            ).sum(),
                    })

                rows.append({
                    "ecg_id": int(w.ecg_id),
                    "patient_id": w.patient_id,
                    "class": name,
                    "arm": arm,
                    "feature_rmse":
                        rms(feature_delta),
                    "feature_relative_l2":
                        feature_relative,
                    "affected_feature_fraction":
                        affected.mean(),
                    "embedding_relative_l2":
                        np.median(
                            embedding_relative
                        ),
                    "embedding_cosine":
                        np.median(
                            embedding_cosines
                        ),
                    "probability_drift":
                        ensemble_drift,
                    "mean_seed_probability_drift":
                        mean_seed_drift,
                    "max_seed_probability_drift":
                        np.abs(signed_delta).max(),
                    "ensemble_cancellation":
                        cancellation,
                    "attribution_l1":
                        np.abs(
                            attribution_delta
                        ).sum(),
                    "attribution_relative_l1":
                        np.abs(
                            attribution_delta
                        ).sum()
                        / max(
                            np.abs(
                                original_mean
                            ).sum(),
                            1e-12,
                        ),
                    "attribution_cosine":
                        cosine(
                            original_mean,
                            candidate_mean,
                        ),
                })

    df = pd.DataFrame(rows)
    embeddings = pd.DataFrame(embedding_rows)
    seeds = pd.DataFrame(seed_rows)

    a.save_csv(
        df,
        output / "patient_mechanisms.csv",
    )

    a.save_csv(
        embeddings,
        output / "embedding_metrics.csv",
    )

    a.save_csv(
        seeds,
        output / "seed_metrics.csv",
    )

    print("\n=== REPRESENTATION SENSITIVITY ===")

    representation = (
        df.drop_duplicates(
            ["ecg_id", "arm"]
        )
        .groupby("arm")[
            [
                "feature_relative_l2",
                "embedding_relative_l2",
                "embedding_cosine",
            ]
        ].median()
    )

    print(representation.to_string())

    representation.to_csv(
        output / "representation_summary.csv"
    )

    print("\n=== ENSEMBLE CANCELLATION ===")

    ensemble = (
        df.groupby(["arm", "class"])[
            [
                "probability_drift",
                "mean_seed_probability_drift",
                "max_seed_probability_drift",
                "ensemble_cancellation",
            ]
        ].median()
    )

    print(ensemble.to_string())

    ensemble.to_csv(
        output / "ensemble_summary.csv"
    )

    print("\n=== INDIVIDUAL SEED STABILITY ===")

    seed_summary = (
        seeds.groupby(["arm", "seed"])[
            [
                "probability_drift",
                "attribution_cosine",
                "attribution_l1",
            ]
        ].median()
    )

    print(seed_summary.to_string())

    seed_summary.to_csv(
        output / "seed_summary.csv"
    )

    # Associations are descriptive, not causal.
    correlations = []

    for (arm, name), group in df.groupby(
        ["arm", "class"]
    ):
        for left, right in (
            (
                "feature_relative_l2",
                "embedding_relative_l2",
            ),
            (
                "embedding_relative_l2",
                "probability_drift",
            ),
            (
                "embedding_relative_l2",
                "attribution_relative_l1",
            ),
            (
                "probability_drift",
                "attribution_relative_l1",
            ),
        ):
            correlations.append({
                "arm": arm,
                "class": name,
                "left": left,
                "right": right,
                "spearman": group[left].corr(
                    group[right],
                    method="spearman",
                ),
            })

    a.save_csv(
        pd.DataFrame(correlations),
        output / "stage_correlations.csv",
    )

    stats = paired_statistics(df)

    a.save_csv(
        stats,
        output / "paired_statistics.csv",
    )

    print("\n=== ATTRIBUTION TAILS ===")

    tails = (
        df[df.arm == "equivalent"]
        .groupby("class")[
            [
                "attribution_relative_l1",
                "attribution_cosine",
            ]
        ]
        .quantile(
            [0, .01, .05, .5, .95, .99, 1]
        )
    )

    print(tails.to_string())

    tails.to_csv(
        output / "attribution_tails.csv"
    )

    print("\n=== WORST ATTRIBUTION CASES ===")

    worst = df[
        df.arm == "equivalent"
    ].nsmallest(
        10, "attribution_cosine"
    )

    print(
        worst[
            [
                "ecg_id",
                "class",
                "feature_relative_l2",
                "embedding_relative_l2",
                "probability_drift",
                "attribution_relative_l1",
                "attribution_cosine",
            ]
        ].to_string(index=False)
    )

    a.save_csv(
        worst,
        output / "worst_attribution_cases.csv",
    )

    (output / "DONE.txt").write_text(
        f"Patients: {len(selected)}\n"
        f"Seeds: {len(SEEDS)}\n"
        f"Elapsed seconds: "
        f"{perf_counter()-start:.2f}\n"
    )

    print("\nDONE | X4-D", output)


if __name__ == "__main__":
    main()
