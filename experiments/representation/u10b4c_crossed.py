"""Crossed morphology encoder and fusion-seed replication."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.representation import u10a2_unified as a
from experiments.representation import u10b1_fusion as b
from experiments.representation import u10b23_replication as r


ROOT = Path(__file__).resolve().parents[2]

ENCODERS = ROOT / (
    "results/u10b4b_encoders_v1/"
    "20261229_022500_256640"
)

PRIOR = ROOT / (
    "results/u10b3_replication_v1/"
    "20261229_020923_355647"
)

OUT = ROOT / "results/u10b4c_crossed_v1"

ENCODER_SEEDS = tuple(range(42, 47))
FUSION_SEEDS = tuple(range(43, 47))

ARMS = (
    "morphology",
    "dual_original",
    "category_gate",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_archive(path, d):
    dev = d["dev"]

    with np.load(path, allow_pickle=False) as z:
        for key, expected in (
            ("ecg_id", d["ids"][dev]),
            ("patient_id", d["patient"][dev]),
            ("codes", d["codes"]),
            ("target", d["y"][dev]),
        ):
            np.testing.assert_array_equal(
                z[key], expected
            )

        logits = z["logits"].astype(np.float64)

    require(
        logits.shape == (2173, 71),
        "Prediction dimensions"
    )

    require(
        np.isfinite(logits).all(),
        "Nonfinite predictions"
    )

    return logits


def verify_checkpoint(
    path, d, arm, encoder_seed, fusion_seed, fingerprint
):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    for key, expected in (
        ("arm", arm),
        ("seed", fusion_seed),
        ("encoder_seed", encoder_seed),
        ("morphology_sha256", fingerprint),
        ("timing_sha256", str(a.TIMING_HASH)),
    ):
        require(
            checkpoint[key] == expected,
            f"Checkpoint mismatch: {path.name}: {key}"
        )

    np.testing.assert_array_equal(
        checkpoint["codes"], d["codes"]
    )

    positive = d["y"][d["train"]].sum(0)

    weights = np.clip(
        (len(d["train"])-positive)/positive, 1, 25
    )

    np.testing.assert_allclose(
        checkpoint["positive_weight"], weights
    )

    model = r.model_for(
        arm, d["groups"]["diagnostic"]
    )

    model.load_state_dict(
        checkpoint["state_dict"], strict=True
    )

    for value in model.state_dict().values():
        if value.is_floating_point():
            require(
                torch.isfinite(value).all().item(),
                "Nonfinite checkpoint parameter"
            )

    del model, checkpoint


def encoder_data(d, seed, manifest):
    path = ENCODERS / f"morphology_seed{seed}.npz"
    fingerprint = a.digest(path)

    expected = str(
        manifest.loc[seed, "archive_sha256"]
    )

    require(
        fingerprint == expected,
        f"Encoder archive changed: {seed}"
    )

    with np.load(path, allow_pickle=False) as z:
        for key, target in (
            ("ecg_id", d["ids"]),
            ("patient_id", d["patient"]),
            ("fold", d["fold"]),
            ("offsets", d["offsets"]),
        ):
            np.testing.assert_array_equal(
                z[key], target
            )

        tokens = z["tokens"].astype(np.float32)

    require(
        tokens.shape == (17412, 12, 48),
        "Encoder token dimensions"
    )

    require(
        np.isfinite(tokens).all(),
        "Nonfinite encoder tokens"
    )

    return tokens, fingerprint


def atomic_json(path, payload):
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(payload, indent=2) + "\n"
    )

    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=["smoke", "train"],
        required=True
    )

    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    b.checks()

    d = a.load_data(True)
    d["codes"] = np.asarray(d["codes"], dtype=str)

    selected = r.support(d)
    temporal = a.conditioned(d, "dual_original")

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    manifest = pd.read_csv(
        ENCODERS / "encoder_summary.csv"
    ).set_index("seed")

    require(
        set(manifest.index) == set(ENCODER_SEEDS),
        "Encoder inventory"
    )

    original = d["tokens"]

    seed42, _ = encoder_data(d, 42, manifest)

    np.testing.assert_array_equal(
        original, seed42
    )

    del seed42, original

    print("PASS | Exact seed-42 representation identity")

    summaries = []
    statements = []
    differences = []
    inventory = []

    completed = 0

    def record(encoder, fusion, arm, logits):
        rows, _ = a.metrics(d, logits, arm)

        summary = b.summarize(
            rows, d, selected
        )

        for frame in (rows, summary):
            frame["encoder_seed"] = encoder
            frame["fusion_seed"] = fusion

        statements.append(rows)
        summaries.append(summary)

        return summary

    def save_tables():
        for name, frames in (
            ("macro.csv", summaries),
            ("statement_metrics.csv", statements),
        ):
            if frames:
                pd.concat(
                    frames, ignore_index=True
                ).to_csv(
                    OUT / name, index=False
                )

        pd.DataFrame(differences).to_csv(
            OUT / "paired_differences.csv",
            index=False
        )

        pd.DataFrame(inventory).to_csv(
            OUT / "model_inventory.csv",
            index=False
        )

    for encoder in ENCODER_SEEDS:
        d["tokens"], fingerprint = encoder_data(
            d, encoder, manifest
        )

        checkpoint_hash = (
            str(a.MORPH_HASH)
            if encoder == 42
            else fingerprint
        )

        print(
            f"\n=== ENCODER {encoder} ===",
            flush=True
        )

        for fusion in FUSION_SEEDS:
            scores = {}
            cell = {}

            for arm in ARMS:
                if encoder == 42:
                    directory = PRIOR
                else:
                    directory = (
                        OUT / f"encoder{encoder}"
                        / f"fusion{fusion}"
                    )

                    directory.mkdir(
                        parents=True, exist_ok=True
                    )

                checkpoint = (
                    directory / f"{arm}_seed{fusion}.pt"
                )

                archive = (
                    directory / f"{arm}_seed{fusion}.npz"
                )

                marker = (
                    directory / f"{arm}_completed.json"
                )

                reused = encoder == 42

                if encoder != 42 and marker.exists():
                    metadata = json.loads(
                        marker.read_text()
                    )

                    require(
                        a.digest(checkpoint)
                        == metadata["checkpoint_sha256"],
                        "Completed checkpoint changed"
                    )

                    require(
                        a.digest(archive)
                        == metadata["archive_sha256"],
                        "Completed archive changed"
                    )

                    reused = True

                if not reused:
                    if args.stage == "smoke":
                        if (
                            encoder != 43
                            or fusion != 43
                            or arm != "morphology"
                        ):
                            continue

                    print(
                        f"\nTRAIN | encoder={encoder} "
                        f"fusion={fusion} arm={arm}",
                        flush=True
                    )

                    z, history = r.train_one(
                        d, temporal, device,
                        arm, fusion, directory,
                        encoder_seed=encoder,
                        morphology_hash=fingerprint
                    )

                    pd.DataFrame(history).to_csv(
                        directory / f"{arm}_history.csv",
                        index=False
                    )

                    verify_checkpoint(
                        checkpoint, d, arm,
                        encoder, fusion, checkpoint_hash
                    )

                    restored = load_archive(archive, d)

                    np.testing.assert_array_equal(
                        restored, z
                    )

                    atomic_json(marker, {
                        "encoder_seed": encoder,
                        "fusion_seed": fusion,
                        "arm": arm,
                        "checkpoint_sha256":
                            a.digest(checkpoint),
                        "archive_sha256":
                            a.digest(archive),
                        "morphology_sha256":
                            fingerprint,
                    })

                verify_checkpoint(
                    checkpoint, d, arm,
                    encoder, fusion, checkpoint_hash
                )

                logits = load_archive(archive, d)

                scores[arm] = logits

                cell[arm] = record(
                    encoder, fusion, arm, logits
                )

                inventory.append(dict(
                    encoder_seed=encoder,
                    fusion_seed=fusion,
                    arm=arm,
                    checkpoint=str(checkpoint),
                    archive=str(archive),
                    checkpoint_sha256=a.digest(checkpoint),
                    archive_sha256=a.digest(archive),
                    morphology_sha256=fingerprint,
                    reused=reused
                ))

                completed += 1

                print(
                    f"PASS | {completed}/60 | "
                    f"encoder={encoder} "
                    f"fusion={fusion} arm={arm}",
                    flush=True
                )

                save_tables()

                gc.collect()

                if device.type == "mps":
                    torch.mps.empty_cache()

                if (
                    args.stage == "smoke"
                    and encoder == 43
                    and fusion == 43
                    and arm == "morphology"
                ):
                    print(
                        "PASS | Independent encoder "
                        "full training smoke test"
                    )

                    print(
                        "PASS | Completed model reusable"
                    )

                    return

            require(
                set(scores) == set(ARMS),
                "Incomplete matched cell"
            )

            # Fixed routing uses the morphology predictions
            # for diagnostic statements and dual fusion otherwise.
            routed = np.where(
                d["groups"]["diagnostic"][None, :],
                scores["morphology"],
                scores["dual_original"]
            )

            cell["category_route"] = record(
                encoder, fusion, "category_route", routed
            )

            candidate = cell["category_gate"].set_index(
                ["cohort", "group"]
            )

            for reference in (
                "morphology",
                "dual_original",
                "category_route"
            ):
                base = cell[reference].set_index(
                    ["cohort", "group"]
                )

                for cohort, group in candidate.index:
                    for metric in ("AUROC", "AP"):
                        delta = (
                            candidate.loc[
                                (cohort, group), metric
                            ]
                            - base.loc[
                                (cohort, group), metric
                            ]
                        )

                        differences.append(dict(
                            encoder_seed=encoder,
                            fusion_seed=fusion,
                            reference=reference,
                            cohort=cohort,
                            group=group,
                            metric=metric,
                            difference=float(delta)
                        ))

            save_tables()

    require(completed == 60, "Incomplete crossed design")

    frame = pd.concat(
        summaries, ignore_index=True
    )

    require(
        len(frame) == 20 * 4 * 2 * 4,
        "Incomplete macro results"
    )

    require(
        sum(len(x) for x in statements) == 20 * 4 * 71,
        "Incomplete statement results"
    )

    primary = frame[
        (frame.cohort == "supported35")
        & (frame.group == "all")
    ]

    aggregate = primary.groupby("arm")[
        ["AUROC", "AP"]
    ].agg(["mean", "std", "min", "max"])

    aggregate.to_csv(
        OUT / "crossed_summary.csv"
    )

    print("\n=== CROSSED MACRO PERFORMANCE ===")
    print(aggregate.round(6).to_string())

    delta = pd.DataFrame(differences)

    primary_delta = delta[
        (delta.cohort == "supported35")
        & (delta.group == "all")
    ]

    encoder_summary = primary_delta.groupby(
        ["encoder_seed", "reference", "metric"]
    ).difference.mean()

    encoder_summary.to_csv(
        OUT / "encoder_effects.csv"
    )

    print("\n=== ENCODER-LEVEL MATCHED EFFECTS ===")
    print(encoder_summary.round(6).to_string())

    robustness = primary_delta.groupby(
        ["reference", "metric"]
    ).difference.agg(
        mean="mean",
        std="std",
        minimum="min",
        maximum="max",
        positive=lambda x: int((x > 0).sum()),
        comparisons="count"
    )

    robustness.to_csv(
        OUT / "robustness.csv"
    )

    print("\n=== ARCHITECTURAL ROBUSTNESS ===")
    print(robustness.round(6).to_string())

    require(
        a.digest(a.MORPH) == a.MORPH_HASH,
        "Original morphology archive changed"
    )

    require(
        a.digest(a.TIMING) == a.TIMING_HASH,
        "Timing archive changed"
    )

    atomic_json(OUT / "summary.json", {
        "status": "completed",
        "encoder_seeds": list(ENCODER_SEEDS),
        "fusion_seeds": list(FUSION_SEEDS),
        "trained_models": 60,
        "new_models": 48,
        "matched_cells": 20,
        "native_statements": 71,
        "inferential_statements": 35,
        "heldout_evaluation": False,
    })

    print("PASS | Complete crossed design")
    print("PASS | All 71 statements retained")
    print("PASS | No held-out evaluation")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
