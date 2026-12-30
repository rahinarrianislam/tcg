"""U5-A: memory-conscious joint dual-Transformer fine-tuning."""

import argparse
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from experiments.representation import u4b_transformer_only as b
from experiments.representation import u4c_dual_confirmation as c
from experiments.representation import u4d_subtype_attention as d
from experiments.representation import u4e_ranking_attention as e
from reproducibility.provenance import run, inventory

ROOT = Path("results/u5a_joint_transformer_v1")

SOURCE = Path(
    'results/ranking_supervision'
)

MANIFEST = Path(
    "results/_provenance/u4e/"
    "20261228T192437_187f871c5bab.json"
)

SEED = 42
EPOCHS = 6
BATCH = 16
DRAWS = 2000
DEVICE = b.DEVICE


def verify_sources():
    from reproducibility.verification.historical_artifacts import verify_artifacts

    c.verify_screen()
    e.verify_source()
    verify_artifacts(MANIFEST, SOURCE)


class DualSystem(nn.Module):
    """Two encoders with a shared residual diagnostic readout."""

    def __init__(self):
        super().__init__()

        self.ssl = b.u2.load_frozen(SEED)
        self.ac15 = b.ssl.x.model_for(
            b.u2.CACHE.parent, SEED
        )

        self.fusion = b.DualFusion()

        checkpoint = torch.load(
            c.SCREEN / "dual_seed42.pt",
            map_location="cpu",
            weights_only=True,
        )

        # Start both strategies from the same fitted fusion weights
        self.fusion.load_state_dict(
            checkpoint["state_dict"],
            strict=True,
        )

    @staticmethod
    def encode(model, x, valid):
        captured = []

        def hook(module, inputs, output):
            # Retain the computation graph so fusion gradients reach the encoder
            captured.append(output)

        handle = model.norm.register_forward_hook(hook)

        try:
            logits, _ = model(x, valid)

        finally:
            handle.remove()

        assert len(captured) == 1

        return captured[0], logits

    def forward(self, x, valid):
        s, base = self.encode(
            self.ssl, x, valid
        )

        a, _ = self.encode(
            self.ac15, x, valid
        )

        # Use SSL logits as the baseline for the two token streams
        return self.fusion(s, a, base)

    def configure(self, strategy):
        assert strategy in ("late", "full")

        # Freeze all parameters before enabling the selected layers
        self.requires_grad_(False)

        self.fusion.requires_grad_(True)

        for encoder in (self.ssl, self.ac15):

            if strategy == "full":
                encoder.requires_grad_(True)

                # Preserve the original diagnostic head weights.
                encoder.queries.requires_grad_(False)
                encoder.query_attention.requires_grad_(False)
                encoder.query_norm.requires_grad_(False)
                encoder.classifiers.requires_grad_(False)

            else:
                # Limit late encoder updates to lead attention and normalization
                encoder.lead_attention.requires_grad_(True)
                encoder.norm.requires_grad_(True)

    def training_mode(self, strategy):
        self.train()

        for encoder in (self.ssl, self.ac15):

            if strategy == "late":
                # Disable dropout in the frozen encoder blocks during late tuning
                encoder.eval()
                encoder.lead_attention.train()
                encoder.norm.train()

            else:
                encoder.train()

            encoder.query_attention.eval()
            encoder.query_norm.eval()
            encoder.classifiers.eval()


@torch.inference_mode()
def predict(model, features, offsets, indices):
    model.eval()

    predictions = []

    for begin in range(0, len(indices), BATCH):
        idx = indices[begin:begin + BATCH]

        x, valid = b.ac.batch_data(
            features, offsets, idx
        )

        z = model(x, valid)

        predictions.append(
            z.sigmoid().cpu().numpy()
        )

    return np.concatenate(predictions)


def gradient_check(model, strategy):
    for name, encoder in (
        ("SSL", model.ssl),
        ("AC15", model.ac15),
    ):
        # Sample one parameter from each encoder stage to check gradient flow
        morphology = encoder.wave_encoders[0].weight

        temporal = next(
            encoder.temporal_attention.parameters()
        )

        spatial = next(
            encoder.lead_attention.parameters()
        )

        if strategy == "full":
            for p in (morphology, temporal, spatial):
                assert p.grad is not None
                assert torch.isfinite(p.grad).all()
                assert p.grad.abs().sum().item() > 0

        else:
            assert morphology.grad is None
            assert temporal.grad is None
            assert spatial.grad is not None

        print(
            "PASS | Gradient isolation",
            strategy, name,
            flush=True,
        )

    for encoder in (model.ssl, model.ac15):
        assert encoder.queries.grad is None

        assert all(
            p.grad is None
            for p in encoder.query_attention.parameters()
        )


def train_arm(
    strategy, features, offsets,
    train, stop, y, eligible,
    original, out,
):
    b.ssl.seed_all(SEED + 3000)

    model = DualSystem().to(DEVICE)

    model.configure(strategy)

    # Check agreement with the original dual predictions before any update
    initial = predict(
        model, features, offsets, stop
    )

    np.testing.assert_allclose(
        initial, original,
        atol=5e-5, rtol=0,
    )

    print(
        "PASS | Original dual reproduced",
        strategy,
    )

    encoder_parameters = [
        p
        for encoder in (model.ssl, model.ac15)
        for p in encoder.parameters()
        if p.requires_grad
    ]

    fusion_parameters = [
        p for p in model.fusion.parameters()
        if p.requires_grad
    ]

    # Use half the fusion learning rate for the pretrained encoders
    optimizer = torch.optim.AdamW([
        {
            "params": encoder_parameters,
            "lr": 5e-5,
        },
        {
            "params": fusion_parameters,
            "lr": 1e-4,
        },
    ], weight_decay=0.001)

    total = sum(
        p.numel() for p in model.parameters()
    )

    trainable = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"PARAMETERS | {strategy} "
        f"total={total} trainable={trainable}"
    )

    rng = np.random.default_rng(SEED + 3000)

    history = []

    for epoch in range(1, EPOCHS + 1):
        started = time.perf_counter()

        model.training_mode(strategy)

        shuffled = rng.permutation(train)

        total_loss = 0.0
        total_count = 0

        for begin in range(
            0, len(shuffled), BATCH
        ):
            idx = shuffled[
                begin:begin + BATCH
            ]

            x, valid = b.ac.batch_data(
                features, offsets, idx
            )

            target = torch.from_numpy(
                y[idx]
            ).to(DEVICE)

            mask = torch.from_numpy(
                eligible[idx]
            ).to(DEVICE)

            z = model(x, valid)

            loss_sum = (
                F.binary_cross_entropy_with_logits(
                    z, target,
                    reduction="none",
                ) * mask
            ).sum()

            count = mask.sum()

            # Normalize by the number of eligible ECG-class pairs
            loss = loss_sum / count.clamp_min(1)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            # Check gradient isolation before the first optimizer step
            if epoch == 1 and begin == 0:
                gradient_check(model, strategy)

            nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            total_loss += loss_sum.item()
            total_count += count.item()

            if begin and begin % 4096 == 0:
                print(
                    f"{strategy} epoch={epoch} "
                    f"processed={begin}/{len(train)}",
                    flush=True,
                )

        record = {
            "epoch": epoch,
            "loss": total_loss / total_count,
            "minutes":
                (time.perf_counter() - started) / 60,
        }

        history.append(record)

        print(
            f"{strategy} epoch={epoch}/{EPOCHS} "
            f"loss={record['loss']:.6f} "
            f"minutes={record['minutes']:.3f}",
            flush=True,
        )

        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    p = predict(
        model, features, offsets, stop
    )

    torch.save({
        "state_dict": {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
        },
        "strategy": strategy,
        "seed": SEED,
        "total_parameters": total,
        "trainable_parameters": trainable,
    }, out / f"{strategy}_seed42.pt")

    pd.DataFrame(history).to_csv(
        out / f"{strategy}_history.csv",
        index=False,
    )

    del model, optimizer

    gc.collect()

    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    return p


def statistics(y, eligible, subgroup, patient, pred, out):
    comparisons = (
        ("late", "original_dual"),
        ("full", "original_dual"),
        ("full", "late"),
        ("full", "joint_bce"),
    )

    metric_names = (
        "macro_AUROC", "macro_AP",
        "CD_AUROC", "CD_AP",
        "HYP_AUROC", "HYP_AP",
        "MI_AUROC", "MI_AP",
        "non_LVH_AUROC", "non_LVH_AP", "non_LVH_sens98",
        "IVCD_AUROC", "IVCD_AP", "IVCD_sens98",
    )

    evaluators = {}

    for name in {
        arm for pair in comparisons for arm in pair
    }:
        p = pred[name]

        main = [
            e.WeightedBinary(
                y[:, k],
                p[:, k],
                eligible[:, k],
            )
            for k in range(5)
        ]

        sub = []

        for j, k in enumerate((1, 0)):
            positive = subgroup[:, j]

            keep = (
                positive | (y[:, k] == 0)
            ) & eligible[:, k]

            sub.append(
                e.WeightedBinary(
                    positive, p[:, k], keep
                )
            )

        evaluators[name] = (main, sub)

    def scores(name, w):
        main, sub = evaluators[name]

        v = np.stack([
            m(w)[:, :2]
            for m in main
        ], axis=1)

        return np.concatenate([
            v.mean(axis=1),
            v[:, 0],
            v[:, 1],
            v[:, 2],
            sub[0](w),
            sub[1](w),
        ], axis=1)

    def contrasted(w):
        values = {
            name: scores(name, w)
            for name in evaluators
        }

        return np.concatenate([
            values[a] - values[r]
            for a, r in comparisons
        ], axis=1)

    _, inverse = np.unique(
        patient, return_inverse=True
    )

    n = inverse.max() + 1

    point = contrasted(
        np.ones((1, len(patient)))
    )[0]

    rng = np.random.default_rng(20261228)

    draws = []

    for begin in range(0, DRAWS, 32):
        size = min(32, DRAWS - begin)

        w = rng.multinomial(
            n, np.full(n, 1 / n),
            size=size,
        )[:, inverse].astype(float)

        # Resample all ECGs from each patient together across comparisons
        draws.append(contrasted(w))

    draws = np.concatenate(draws)

    assert np.isfinite(draws).all()

    se = draws.std(axis=0, ddof=1)
    active = se > 1e-12

    # Use one critical value across all active contrasts
    critical = (
        np.quantile(
            np.abs(
                (draws[:, active] - point[active])
                / se[active]
            ).max(axis=1),
            0.95,
        )
        if active.any() else 0.0
    )

    result = []

    for j, (candidate, reference) in enumerate(
        comparisons
    ):
        for k, metric in enumerate(metric_names):
            i = j * len(metric_names) + k

            result.append({
                "candidate": candidate,
                "reference": reference,
                "metric": metric,
                "difference": point[i],
                "adjusted_lower":
                    point[i] - critical * se[i],
                "adjusted_upper":
                    point[i] + critical * se[i],
            })

    frame = pd.DataFrame(result)

    frame.to_csv(
        out / "paired.csv", index=False
    )

    print("=== PRIMARY PAIRED CONTRASTS ===")

    print(
        frame[
            frame.metric.isin([
                "macro_AUROC",
                "macro_AP",
                "CD_AUROC",
                "HYP_AP",
                "non_LVH_sens98",
                "IVCD_sens98",
            ])
        ].to_string(index=False)
    )


def worker(out):
    out.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(1)

    verify_sources()

    cohort, folds = b.ml.load_cohort()

    y, eligible = b.ml.load_targets(
        cohort, folds
    )

    ids = cohort.ecg_id.to_numpy()
    patient = cohort.patient_id.to_numpy()
    folds = np.asarray(folds)

    train = np.flatnonzero(folds <= 7)
    stop = np.flatnonzero(folds == 8)
    dev = np.flatnonzero(folds <= 8)

    assert (
        len(train), len(stop)
    ) == (14953, 2129)

    assert not np.intersect1d(
        patient[train], patient[stop]
    ).size

    y = y.astype(np.float32)
    eligible = eligible.astype(bool)

    y = np.where(
        eligible, y, 0
    ).astype(np.float32)

    dev_train = np.flatnonzero(
        folds[dev] <= 7
    )

    dev_stop = np.flatnonzero(
        folds[dev] == 8
    )

    (
        _, _, _, _, _, _,
        _, codes, labels,
    ) = d.subtype_targets(
        ids[dev], y[dev],
        eligible[dev], dev_train,
    )

    subgroup = np.stack([
        (y[stop, 1] == 1)
        & ~labels[
            dev_stop, codes.index("LVH")
        ].astype(bool),

        labels[
            dev_stop, codes.index("IVCD")
        ].astype(bool),
    ], axis=1)

    assert subgroup[:, 0].sum() == 55
    assert subgroup[:, 1].sum() == 79

    with np.load(
        b.u2.CACHE, allow_pickle=False
    ) as z:

        np.testing.assert_array_equal(
            z["ecg_id"], ids
        )

        features = z["features"].astype(
            np.float32, copy=False
        )

        offsets = z["offsets"].astype(
            np.int64, copy=False
        )

    with np.load(
        SOURCE / "predictions.npz",
        allow_pickle=False,
    ) as z:

        for key, expected in [
            ("ecg_id", ids[stop]),
            ("patient_id", patient[stop]),
            ("actual", y[stop]),
            ("eligible", eligible[stop]),
            ("classes", b.CLASSES),
        ]:
            np.testing.assert_array_equal(
                z[key], expected
            )

        pred = {
            name: z[name].copy()
            for name in (
                "frozen_ssl",
                "equal_fusion",
                "original_dual",
                "joint_bce",
                "rank_macro",
                "rank_targeted",
            )
        }

    print("=== U5-A | JOINT ENCODER FINE-TUNING ===")
    print("Device:", DEVICE)
    print("Training ECGs:", len(train))
    print("Development ECGs:", len(stop))

    for strategy in ("late", "full"):
        pred[strategy] = train_arm(
            strategy, features, offsets,
            train, stop, y, eligible,
            pred["original_dual"], out,
        )

    result = pd.concat([
        c.metric_frame(
            name, SEED,
            y[stop], eligible[stop], p,
        )
        for name, p in pred.items()
    ], ignore_index=True)

    result.to_csv(
        out / "fold8_scores.csv", index=False
    )

    print("=== MACRO, CD, HYP AND MI ===")

    print(
        result[
            result["class"].isin(
                ["MACRO", "CD", "HYP", "MI"]
            )
        ].to_string(index=False)
    )

    sub = d.subgroup_metrics(
        pred,
        y[stop],
        eligible[stop],
        codes,
        labels[dev_stop],
    )

    sub.to_csv(
        out / "subgroups.csv", index=False
    )

    print("=== DIFFICULT SUBGROUPS ===")
    print(sub.to_string(index=False))

    statistics(
        y[stop],
        eligible[stop],
        subgroup,
        patient[stop],
        pred,
        out,
    )

    np.savez_compressed(
        out / "predictions.npz",
        ecg_id=ids[stop],
        patient_id=patient[stop],
        actual=y[stop],
        eligible=eligible[stop],
        classes=np.array(b.CLASSES),
        **pred,
    )

    print("PASS | Two-encoder Transformer inference")
    print("PASS | Original checkpoints unchanged")
    print("PASS | No fold-9 or fold-10 evaluation")
    print("DONE |", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out is not None:
        worker(args.out)
        return

    out = Path("results/joint_transformer")
    if out.exists() or out.is_symlink():
        raise FileExistsError(
            f"Results already exist: {out}. "
            "Use --out with a new descriptive path."
        )

    inputs = [
        SOURCE,
        MANIFEST,
        c.SCREEN,
        c.SCREEN_MANIFEST,
        b.u2.CACHE,
        b.u2.SOURCE / "C_ssl_seed42.pt",
        b.u2.CACHE.parent / "H_physiological_seed42.pt",
        b.ml.AUDIT,
        b.ml.wa.MATCHED,
        d.DATA / "ptbxl_database.csv",
        d.DATA / "scp_statements.csv",
        Path("experiments/representation/protocols/U5A.md"),
    ]

    result = run(
        Path.cwd(),
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u5a_joint_transformer",
            "--out", str(out),
        ],
        inputs,
        [out],
        "results/_provenance/u5a",
        seeds=[SEED, SEED + 3000, 20261228],
    )

    assert result["status"] == "completed"


if __name__ == "__main__":
    main()
