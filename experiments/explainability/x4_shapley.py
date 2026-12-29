"""Exact attribution stability under distributed TCG ambiguity."""

from experiments.explainability import x4_ambiguity as a
from experiments.explainability import x4_distributed as b
from experiments.representation import raw_tensor_compression as r

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

x3 = r.x3

ROOT = Path("results/x4_shapley_v1")

SOURCE = Path(
    'results/distributed_explanations'
)

ARMS = ("original", "equivalent", "control")
SEEDS = tuple(a.frozen.SEEDS)
CLASSES = tuple(a.CLASSES)

SEED = 271228
DRAWS = 10000

DEVICE = torch.device("cpu")

a.frozen.ac15.DEVICE = DEVICE
x3.DEVICE = DEVICE
x3.BATCH = 512

torch.set_num_threads(2)


def atomic_npz(path, **arrays):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def prepare_inputs(selected, center, scale):
    witnesses = pd.read_csv(
        a.SOURCE / "witnesses.csv"
    )

    witnesses = witnesses[
        np.isfinite(witnesses.rms_uV)
        & (witnesses.rms_uV <= 2)
        & (witnesses.peak_uV <= 10)
    ]

    archives = a.inv.archive_index()

    pieces = []

    for w in selected.itertuples(index=False):
        eid = int(w.ecg_id)

        raw, baseline = a.read_tensor(
            archives[eid]
        )

        changes = b.prepare(
            raw,
            baseline,
            witnesses[witnesses.ecg_id == eid],
            w,
        )

        equivalent, _ = b.construct(
            raw,
            changes,
            len(changes),
            "equivalent",
        )

        control, _ = b.construct(
            raw,
            changes,
            len(changes),
            "control",
        )

        for tensor in (raw, equivalent, control):
            encoded, _ = a.frozen.encode(
                tensor,
                baseline,
                center,
                scale,
            )

            pieces.append(encoded)

    return a.frozen.pack(pieces)


def prepare_donors(selected):
    # Use training-fold donors, excluding evaluation patients.
    metadata = pd.read_csv(
        a.g4.a.META,
        usecols=[
            "ecg_id",
            "patient_id",
            "strat_fold",
        ],
    ).set_index("ecg_id")

    with np.load(
        a.frozen.SOURCE / "beat_features.npz",
        allow_pickle=False,
    ) as z:
        ids = z["ecg_id"]
        offsets = z["offsets"]

        meta = metadata.loc[ids]

        eligible = np.flatnonzero(
            (meta.strat_fold.to_numpy() <= 7)
            & ~np.isin(
                meta.patient_id.to_numpy(),
                selected.patient_id.to_numpy(),
            )
        )

        rng = np.random.default_rng(SEED)

        donor_indices = rng.choice(
            eligible,
            size=64,
            replace=False,
        )

        features = z["features"]

        blocks = [
            features[offsets[i]:offsets[i+1]].copy()
            for i in donor_indices
        ]

    donor_features, donor_offsets = (
        a.frozen.pack(blocks)
    )

    assignment = rng.integers(
        0,
        len(donor_indices),
        size=len(selected),
    )

    return (
        donor_features,
        donor_offsets,
        ids[donor_indices],
        assignment,
    )


def expected_probabilities(selected):
    df = pd.read_csv(
        SOURCE / "patient_results.csv"
    )

    df = df[df.level == "100pct"]

    result = []

    for eid in selected.ecg_id:
        group = df[df.ecg_id == eid]

        equivalent = (
            group[group.arm == "equivalent"]
            .set_index("class")
            .loc[list(CLASSES)]
        )

        control = (
            group[group.arm == "control"]
            .set_index("class")
            .loc[list(CLASSES)]
        )

        result.extend([
            equivalent.original_probability.to_numpy(),
            equivalent.probability.to_numpy(),
            control.probability.to_numpy(),
        ])

    return np.asarray(result)


def evaluate_seed(
    model,
    seed,
    features,
    offsets,
    donor_features,
    donor_offsets,
    assignment,
    selected,
    output,
):
    masks, weights = r.shapley_weights()

    with torch.inference_mode():
        hidden, p, _ = x3.extract(
            model,
            features,
            offsets,
            np.arange(len(offsets)-1),
        )

        donor_hidden, _, _ = x3.extract(
            model,
            donor_features,
            donor_offsets,
            np.arange(len(donor_offsets)-1),
        )

        tail_p, _ = x3.tail(
            model,
            torch.as_tensor(
                hidden,
                device=DEVICE,
            ),
        )

        np.testing.assert_allclose(
            tail_p.cpu().numpy(),
            p,
            atol=2e-4,
            rtol=0,
        )

    folder = output / "checkpoints"
    folder.mkdir(exist_ok=True)

    attributions = []

    for i, eid in enumerate(selected.ecg_id):
        path = folder / f"seed{seed}_{eid}.npz"

        if path.exists():
            with np.load(
                path,
                allow_pickle=False,
            ) as z:
                phi = z["phi"]

                np.testing.assert_allclose(
                    z["probabilities"],
                    p[3*i:3*i+3],
                    atol=2e-6,
                    rtol=0,
                )

            a.require(
                phi.shape == (3, 5, 12)
                and np.isfinite(phi).all(),
                "Invalid attribution checkpoint",
            )

        else:
            original = hidden[3*i:3*i+3]

            donors = np.repeat(
                donor_hidden[
                    assignment[i]:assignment[i]+1
                ],
                3,
                axis=0,
            )

            with torch.inference_mode():
                phi = r.shapley(
                    model,
                    original,
                    donors,
                    masks,
                    weights,
                )

            a.require(
                phi.shape == (3, 5, 12)
                and np.isfinite(phi).all(),
                "Invalid Shapley output",
            )

            atomic_npz(
                path,
                phi=phi,
                probabilities=p[3*i:3*i+3],
            )

        attributions.append(phi)

        if (
            (i+1) % 8 == 0
            or i+1 == len(selected)
        ):
            print(
                f"PASS | Seed {seed} "
                f"| {i+1}/{len(selected)} patients",
                flush=True,
            )

    return np.stack(attributions), p


def attribution_metrics(original, candidate):
    delta = candidate - original

    original_norm = np.linalg.norm(original)
    candidate_norm = np.linalg.norm(candidate)

    cosine = np.nan

    if original_norm > 1e-12 and candidate_norm > 1e-12:
        cosine = np.dot(original, candidate) / (
            original_norm * candidate_norm
        )

    original_rank = pd.Series(
        np.abs(original)
    ).rank().to_numpy()

    candidate_rank = pd.Series(
        np.abs(candidate)
    ).rank().to_numpy()

    rho = np.nan

    if (
        np.std(original_rank) > 0
        and np.std(candidate_rank) > 0
    ):
        rho = np.corrcoef(
            original_rank,
            candidate_rank,
        )[0, 1]

    original_top = set(
        np.argsort(
            -np.abs(original),
            kind="stable",
        )[:3]
    )

    candidate_top = set(
        np.argsort(
            -np.abs(candidate),
            kind="stable",
        )[:3]
    )

    # Avoid interpreting numerically negligible signs.
    significant = np.abs(original) > 1e-6

    sign_agreement = (
        np.mean(
            np.sign(original[significant])
            == np.sign(candidate[significant])
        )
        if significant.any()
        else np.nan
    )

    return {
        "attribution_rmse":
            np.sqrt(np.mean(delta**2)),
        "attribution_l1":
            np.abs(delta).sum(),
        "max_attribution_drift":
            np.abs(delta).max(),
        "relative_l1":
            np.abs(delta).sum()
            / max(np.abs(original).sum(), 1e-12),
        "cosine": cosine,
        "spearman": rho,
        "top1_agreement":
            int(
                np.argmax(np.abs(original))
                == np.argmax(np.abs(candidate))
            ),
        "top3_overlap":
            len(original_top & candidate_top) / 3,
        "sign_agreement":
            sign_agreement,
        "original_attribution_l1":
            np.abs(original).sum(),
    }


def summarize(phi, selected, output):
    rows = []

    # Include individual checkpoints and ensemble attributions.
    groups = [
        (str(seed), phi[i])
        for i, seed in enumerate(SEEDS)
    ]

    groups.append((
        "ensemble",
        phi.mean(axis=0),
    ))

    for seed, values in groups:
        for i, w in enumerate(
            selected.itertuples(index=False)
        ):
            for k, name in enumerate(CLASSES):
                original = values[i, 0, k]

                for j, arm in enumerate(
                    ARMS[1:], 1
                ):
                    candidate = values[i, j, k]

                    rows.append({
                        "ecg_id": int(w.ecg_id),
                        "patient_id": w.patient_id,
                        "seed": seed,
                        "class": name,
                        "arm": arm,
                        **attribution_metrics(
                            original,
                            candidate,
                        ),
                    })

    df = pd.DataFrame(rows)

    a.save_csv(
        df,
        output / "patient_attributions.csv",
    )

    ensemble = df[df.seed == "ensemble"]

    metrics = [
        "attribution_rmse",
        "attribution_l1",
        "relative_l1",
        "cosine",
        "spearman",
        "top1_agreement",
        "top3_overlap",
        "sign_agreement",
    ]

    summary = (
        ensemble.groupby(["arm", "class"])[metrics]
        .median()
    )

    summary["top1_agreement"] = (
        ensemble.groupby(["arm", "class"])
        .top1_agreement.mean()
    )

    summary.to_csv(
        output / "class_summary.csv"
    )

    print("\n=== EXACT SHAPLEY STABILITY ===")
    print(summary.to_string())

    tails = (
        ensemble.groupby(["arm", "class"])[
            [
                "attribution_rmse",
                "attribution_l1",
                "max_attribution_drift",
                "relative_l1",
            ]
        ]
        .quantile([.50, .95, .99, 1.0])
    )

    tails.to_csv(
        output / "attribution_tails.csv"
    )

    rng = np.random.default_rng(SEED)
    statistics = []

    # Primary paired endpoints: L1 drift and cosine.
    for name in CLASSES:
        group = ensemble[
            ensemble["class"] == name
        ]

        for metric in (
            "attribution_l1",
            "cosine",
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

            a.require(
                len(delta) > 0,
                "No valid paired observations",
            )

            indices = rng.integers(
                0,
                len(delta),
                size=(DRAWS, len(delta)),
            )

            draws = np.median(
                delta[indices],
                axis=1,
            )

            statistics.append({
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

    stats = pd.DataFrame(statistics)

    a.save_csv(
        stats,
        output / "paired_bootstrap.csv",
    )

    print("\n=== PAIRED ATTRIBUTION STATISTICS ===")
    print(stats.to_string(index=False))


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

    if args.smoke:
        selected = selected.head(2)

    models, center, scale, hashes = (
        a.load_models()
    )

    torch.set_num_threads(2)

    hashes.update({
        "script": a.sha(Path(__file__)),
        "x4a": a.sha(Path(a.__file__)),
        "x4b": a.sha(Path(b.__file__)),
        "shapley": a.sha(Path(r.__file__)),
        "spatial_inference":
            a.sha(Path(x3.__file__)),
        "selected": a.sha(
            b.REFERENCE / "selected_witnesses.csv"
        ),
        "witnesses": a.sha(
            a.SOURCE / "witnesses.csv"
        ),
        "distributed": a.sha(
            SOURCE / "patient_results.csv"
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
    output = output_directory('shapley_explanations', fingerprint)
    output.mkdir(parents=True, exist_ok=True)

    lock = (output / ".lock").open("a")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    if (output / "DONE.txt").exists():
        print("DONE | Existing run", output)
        return

    (output / "provenance.json").write_text(
        json.dumps(hashes, indent=2)
    )

    features, offsets = prepare_inputs(
        selected,
        center,
        scale,
    )

    (
        donor_features,
        donor_offsets,
        donor_ids,
        assignment,
    ) = prepare_donors(selected)

    atomic_npz(
        output / "cohort.npz",
        ecg_id=selected.ecg_id.to_numpy(),
        patient_id=selected.patient_id.to_numpy(),
        donor_ecg_id=donor_ids,
        donor_assignment=assignment,
        classes=np.asarray(CLASSES),
        arms=np.asarray(ARMS),
        seeds=np.asarray(SEEDS),
    )

    expected = expected_probabilities(selected)

    all_phi = []
    all_p = []

    print("\n=== X4-C | EXACT SHAPLEY INVARIANCE ===")
    print("Patients:", len(selected))
    print("Seeds:", len(SEEDS))
    print("Conditions:", len(ARMS))
    print("Coalitions per condition:", 2**12)
    print("Output:", output)

    for seed, model in zip(SEEDS, models):
        phi, p = evaluate_seed(
            model,
            seed,
            features,
            offsets,
            donor_features,
            donor_offsets,
            assignment,
            selected,
            output,
        )

        all_phi.append(phi)
        all_p.append(p)

        elapsed = perf_counter() - start

        print(
            f"COMPLETE | Seed {seed} "
            f"| Elapsed {elapsed/60:.2f} min",
            flush=True,
        )

    all_phi = np.stack(all_phi)
    all_p = np.stack(all_p)

    np.testing.assert_allclose(
        all_p.mean(axis=0),
        expected,
        atol=2e-4,
        rtol=0,
    )

    print("PASS | X4-B probability reproduction")

    atomic_npz(
        output / "attributions.npz",
        phi=all_phi,
        probabilities=all_p,
        ecg_id=selected.ecg_id.to_numpy(),
        classes=np.asarray(CLASSES),
        arms=np.asarray(ARMS),
        seeds=np.asarray(SEEDS),
    )

    summarize(
        all_phi,
        selected,
        output,
    )

    (output / "DONE.txt").write_text(
        f"Patients: {len(selected)}\n"
        f"Seeds: {len(SEEDS)}\n"
        f"Coalitions: "
        f"{len(selected)*len(SEEDS)*3*4096}\n"
        f"Elapsed seconds: "
        f"{perf_counter()-start:.2f}\n"
    )

    print("\nDONE | X4-C", output)


if __name__ == "__main__":
    main()
