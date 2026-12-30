"""U4-E: directly optimize dual-Transformer diagnostic ranking."""

import argparse
import gc
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
)

from experiments.representation import u4b_transformer_only as b
from experiments.representation import u4c_dual_confirmation as c
from experiments.representation import u4d_subtype_attention as d
from reproducibility.provenance import run, inventory

ROOT = Path("results/u4e_ranking_attention_v1")

SOURCE = Path(
    'results/subtype_supervision'
)

MANIFEST = Path(
    "results/_provenance/u4d/"
    "20261228T191714_f092a27c50b0.json"
)

SEED = 42
EPOCHS = 8
BATCH = 128
ALPHA = 0.25
DRAWS = 2000
DEVICE = b.DEVICE


def verify_source():
    from reproducibility.verification.historical_artifacts import verify_artifacts

    verify_artifacts(
        MANIFEST,
        SOURCE,
        "experiments/representation/protocols/U4D.md",
    )


def macro_rank(z, y, eligible):
    """Equal weighting across diagnostic classes."""

    positive = (y == 1) & eligible
    negative = (y == 0) & eligible

    # Pair eligible positives with negatives from the same class
    pairs = (
        positive[:, None, :]
        & negative[None, :, :]
    )

    # Penalize pairs where the negative logit exceeds the positive logit
    differences = (
        z[None, :, :] - z[:, None, :]
    )

    loss = (
        F.softplus(differences) * pairs
    ).sum(dim=(0, 1))

    count = pairs.sum(dim=(0, 1))

    # Omit classes without a valid pair from the batch average
    active = count > 0

    return (
        (loss / count.clamp_min(1)) * active
    ).sum() / active.sum().clamp_min(1)


def targeted_rank(z, y, eligible, subgroup):
    """Rank difficult positive subtypes above hard negatives."""

    losses = []

    for j, k in enumerate((1, 0)):
        positive = (
            subgroup[:, j]
            & eligible[:, k]
        )

        negative = (
            (y[:, k] == 0)
            & eligible[:, k]
        )

        p = z[positive, k]
        n = z[negative, k]

        if len(p) == 0 or len(n) == 0:
            continue

        count = max(
            1, math.ceil(0.10 * len(n))
        )

        # Select the highest-scoring tenth of eligible negatives, rounded up
        hard = torch.topk(
            n, count, sorted=False
        ).values

        losses.append(
            F.softplus(
                hard[None, :] - p[:, None]
            ).mean()
        )

    # Keep the zero loss connected to the graph when no subgroup has a pair
    if not losses:
        return z.sum() * 0

    return torch.stack(losses).mean()


def smoke():
    y = torch.tensor([
        [1., 1., 1., 1., 1.],
        [0., 0., 0., 0., 0.],
    ])

    e = torch.ones_like(y, dtype=torch.bool)

    good = torch.tensor([
        [3.] * 5,
        [-3.] * 5,
    ], requires_grad=True)

    bad = -good

    assert macro_rank(
        good, y, e
    ) < macro_rank(bad, y, e)

    good_loss = macro_rank(good, y, e)
    good_loss.backward()

    assert torch.isfinite(good.grad).all()
    assert torch.all(good.grad[0] < 0)
    assert torch.all(good.grad[1] > 0)

    e[1] = False

    assert macro_rank(
        good.detach(), y, e
    ).item() == 0

    print("PASS | Ranking direction, masks and gradients")


def train_arm(
    name, spatial, norms, parents, prevalence,
    s, a, base, y, eligible, subgroup,
    train, stop, original, out,
):

    b.ssl.seed_all(SEED + 2000)

    model = d.Joint(
        spatial, norms, parents, prevalence
    ).to(DEVICE)

    p = d.predict(model, s, a, base, stop)

    np.testing.assert_allclose(
        p, original, atol=3e-5, rtol=0
    )

    print("PASS | Original dual reproduction", name)

    late = (
        list(model.ssl_spatial.parameters())
        + list(model.aux_spatial.parameters())
        + list(model.ssl_norm.parameters())
        + list(model.aux_norm.parameters())
    )

    late_ids = {id(p) for p in late}

    remaining = [
        p for p in model.parameters()
        if id(p) not in late_ids
    ]

    assert sum(
        p.numel() for p in model.parameters()
    ) == 78845

    optimizer = torch.optim.AdamW([
        {"params": late, "lr": 5e-5},
        {"params": remaining, "lr": 1e-4},
    ], weight_decay=0.001)

    rng = np.random.default_rng(SEED + 2000)

    history = []

    for epoch in range(1, EPOCHS + 1):
        started = time.perf_counter()

        model.train()
        order = rng.permutation(train)

        totals = np.zeros(3)
        batches = 0

        for begin in range(0, len(order), BATCH):
            idx = order[begin:begin + BATCH]

            # Match the U4-D forward path and dropout calls.
            z, _ = model(
                b.tensor(s[idx]),
                b.tensor(a[idx]),
                b.tensor(base[idx]),
                auxiliary=True,
            )

            target = b.tensor(y[idx])
            mask = b.tensor(eligible[idx])

            primary = (
                F.binary_cross_entropy_with_logits(
                    z, target, reduction="none"
                ) * mask
            ).sum() / mask.sum().clamp_min(1)

            broad = macro_rank(z, target, mask)

            tail = (
                targeted_rank(
                    z, target, mask,
                    b.tensor(subgroup[idx]),
                )
                if name == "rank_targeted"
                else z.sum() * 0
            )

            # Give both ranking objectives equal weight in the targeted arm
            rank = (
                0.5 * broad + 0.5 * tail
                if name == "rank_targeted"
                else broad
            )

            loss = primary + ALPHA * rank

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            totals += [
                primary.item(),
                broad.item(),
                tail.item(),
            ]

            batches += 1

        values = totals / batches

        history.append({
            "epoch": epoch,
            "BCE": values[0],
            "macro_rank": values[1],
            "targeted_rank": values[2],
        })

        print(
            f"{name} epoch={epoch}/{EPOCHS} "
            f"BCE={values[0]:.6f} "
            f"macro_rank={values[1]:.6f} "
            f"targeted_rank={values[2]:.6f} "
            f"seconds={time.perf_counter()-started:.1f}",
            flush=True,
        )

    p = d.predict(
        model, s, a, base, stop
    )

    torch.save({
        "state_dict": {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
        },
        "strategy": name,
        "seed": SEED,
        "parents": parents.tolist(),
        "alpha": ALPHA,
    }, out / f"{name}.pt")

    pd.DataFrame(history).to_csv(
        out / f"{name}_history.csv",
        index=False,
    )

    return p


class WeightedBinary:
    """Tie-aware weighted ranking and empirical ROC metrics."""

    def __init__(self, actual, scores, keep):
        idx = np.flatnonzero(keep)

        order = np.argsort(
            -scores[idx], kind="stable"
        )

        self.idx = idx[order]

        self.actual = actual[
            self.idx
        ].astype(float)

        score = scores[self.idx]

        # Group tied scores so a threshold never splits a tie
        self.starts = np.r_[
            0,
            np.flatnonzero(
                score[1:] != score[:-1]
            ) + 1,
        ]

        self.verify(actual, scores, keep)

    def __call__(self, weights):
        w = weights[:, self.idx]

        # Sum bootstrap weights within each score group
        pos = np.add.reduceat(
            w * self.actual,
            self.starts, axis=1,
        )

        neg = np.add.reduceat(
            w * (1 - self.actual),
            self.starts, axis=1,
        )

        cp = np.cumsum(pos, axis=1)
        cn = np.cumsum(neg, axis=1)

        P = cp[:, -1]
        N = cn[:, -1]

        # Count lower-scoring negatives and give half credit for ties
        auc = (
            pos * (
                N[:, None] - cn + 0.5 * neg
            )
        ).sum(axis=1) / (P * N)

        precision = np.divide(
            cp, cp + cn,
            out=np.zeros_like(cp),
            where=(cp + cn) > 0,
        )

        # Weight precision by the recall gained at each threshold
        ap = (pos * precision).sum(axis=1) / P

        # Maximize sensitivity subject to at least 98% specificity
        sensitivity = np.where(
            cn <= 0.02 * N[:, None] + 1e-10,
            cp / P[:, None],
            0,
        ).max(axis=1)

        return np.stack([
            auc, ap, sensitivity
        ], axis=1)

    def verify(self, actual, scores, keep):
        got = self(
            np.ones((1, len(actual)))
        )[0]

        y = actual[keep]
        p = scores[keep]

        fpr, tpr, _ = roc_curve(
            y, p, drop_intermediate=False
        )

        expected = [
            roc_auc_score(y, p),
            average_precision_score(y, p),
            tpr[fpr <= 0.02].max(),
        ]

        np.testing.assert_allclose(
            got, expected, atol=1e-10
        )


def statistics(y, eligible, subgroup, patient, pred, out):
    comparisons = [
        ("rank_macro", "original_dual"),
        ("rank_macro", "joint_bce"),
        ("rank_targeted", "original_dual"),
        ("rank_targeted", "joint_bce"),
        ("rank_targeted", "rank_macro"),
    ]

    metrics = [
        "macro_AUROC", "macro_AP",
        "CD_AUROC", "CD_AP",
        "HYP_AUROC", "HYP_AP",
        "non_LVH_AUROC", "non_LVH_AP", "non_LVH_sens98",
        "IVCD_AUROC", "IVCD_AP", "IVCD_sens98",
    ]

    evaluators = {}

    for name in {
        arm for pair in comparisons for arm in pair
    }:
        p = pred[name]

        main = [
            WeightedBinary(
                y[:, k], p[:, k], eligible[:, k]
            )
            for k in range(5)
        ]

        sub = []

        for j, k in enumerate((1, 0)):
            pos = subgroup[:, j]

            keep = (
                pos | (y[:, k] == 0)
            ) & eligible[:, k]

            sub.append(
                WeightedBinary(pos, p[:, k], keep)
            )

        evaluators[name] = (main, sub)

    def score(name, w):
        main, sub = evaluators[name]

        values = np.stack([
            m(w)[:, :2] for m in main
        ], axis=1)

        return np.concatenate([
            values.mean(axis=1),
            values[:, 0],
            values[:, 1],
            sub[0](w),
            sub[1](w),
        ], axis=1)

    def contrast(w):
        scores = {
            name: score(name, w)
            for name in evaluators
        }

        return np.concatenate([
            scores[a] - scores[r]
            for a, r in comparisons
        ], axis=1)

    _, inverse = np.unique(
        patient, return_inverse=True
    )

    n = inverse.max() + 1

    point = contrast(
        np.ones((1, len(patient)))
    )[0]

    rng = np.random.default_rng(20261228)

    draws = []

    for begin in range(0, DRAWS, 32):
        size = min(32, DRAWS - begin)

        w = rng.multinomial(
            n, np.full(n, 1 / n), size=size
        )[:, inverse].astype(float)

        # Use the same patient multiplicities for every model
        draws.append(contrast(w))

    draws = np.concatenate(draws)

    assert np.isfinite(draws).all()

    se = draws.std(axis=0, ddof=1)
    active = se > 1e-12

    # Use the largest standardized deviation per draw for simultaneous intervals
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

    rows = []

    for j, (candidate, reference) in enumerate(
        comparisons
    ):
        for k, metric in enumerate(metrics):
            i = j * len(metrics) + k

            rows.append({
                "candidate": candidate,
                "reference": reference,
                "metric": metric,
                "difference": point[i],
                "adjusted_lower":
                    point[i] - critical * se[i],
                "adjusted_upper":
                    point[i] + critical * se[i],
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        out / "paired.csv", index=False
    )

    print(
        "PASS | Weighted ranking metrics verified "
        "against scikit-learn"
    )

    print("=== PRIMARY PAIRED CONTRASTS ===")

    print(
        result[
            result.metric.isin([
                "macro_AUROC",
                "macro_AP",
                "HYP_AP",
                "non_LVH_sens98",
                "IVCD_sens98",
            ])
        ].to_string(index=False)
    )


def worker(out):
    out.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(1)

    verify_source()
    c.verify_screen()
    smoke()

    cohort, folds = b.ml.load_cohort()

    y, eligible = b.ml.load_targets(
        cohort, folds
    )

    ids = cohort.ecg_id.to_numpy()
    patient = cohort.patient_id.to_numpy()
    folds = np.asarray(folds)

    dev = np.flatnonzero(folds <= 8)

    train = np.flatnonzero(
        folds[dev] <= 7
    )

    stop = np.flatnonzero(
        folds[dev] == 8
    )

    assert (
        len(train), len(stop)
    ) == (14953, 2129)

    y = y[dev].astype(np.float32)

    eligible = eligible[dev].astype(bool)

    y = np.where(
        eligible, y, 0
    ).astype(np.float32)

    (
        _, _, parents,
        _, _, prevalence,
        audit, codes, labels,
    ) = d.subtype_targets(
        ids[dev], y, eligible, train
    )

    subgroup = np.stack([
        (y[:, 1] == 1)
        & ~labels[:, codes.index("LVH")].astype(bool),

        labels[:, codes.index("IVCD")].astype(bool),
    ], axis=1)

    assert subgroup[stop, 0].sum() == 55
    assert subgroup[stop, 1].sum() == 79

    print(
        "Training subtype counts:",
        subgroup[train].sum(axis=0),
    )

    print("PASS | Original difficult subgroups reproduced")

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

    model = b.u2.load_frozen(SEED)

    s, base, ss, sn = d.capture(
        model, features, offsets, dev, "SSL"
    )

    del model

    model = b.ssl.x.model_for(
        b.u2.CACHE.parent, SEED
    )

    a, _, aa, an = d.capture(
        model, features, offsets, dev, "AC15"
    )

    del model, features, offsets

    gc.collect()

    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    names = (
        "frozen_ssl",
        "equal_fusion",
        "original_dual",
        "joint_bce",
        "joint_subtype",
    )

    with np.load(
        SOURCE / "predictions.npz",
        allow_pickle=False,
    ) as z:

        for key, expected in [
            ("ecg_id", ids[dev][stop]),
            ("patient_id", patient[dev][stop]),
            ("actual", y[stop]),
            ("eligible", eligible[stop]),
            ("classes", b.CLASSES),
        ]:
            np.testing.assert_array_equal(
                z[key], expected
            )

        pred = {
            name: z[name].copy()
            for name in names
        }

    print("PASS | Reused verified matched controls")

    for name in (
        "rank_macro", "rank_targeted"
    ):
        pred[name] = train_arm(
            name, (ss, aa), (sn, an),
            parents, prevalence,
            s, a, base,
            y, eligible, subgroup,
            train, stop,
            pred["original_dual"], out,
        )

    result = pd.concat([
        c.metric_frame(
            name, SEED,
            y[stop], eligible[stop], p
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
        pred, y[stop], eligible[stop],
        codes, labels[stop],
    )

    sub.to_csv(
        out / "subgroups.csv", index=False
    )

    print("=== DIFFICULT SUBGROUPS ===")
    print(sub.to_string(index=False))

    statistics(
        y[stop], eligible[stop],
        subgroup[stop], patient[dev][stop],
        pred, out,
    )

    np.savez_compressed(
        out / "predictions.npz",
        ecg_id=ids[dev][stop],
        patient_id=patient[dev][stop],
        actual=y[stop],
        eligible=eligible[stop],
        classes=np.array(b.CLASSES),
        **pred,
    )

    print("PASS | Pure Transformer architecture")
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

    out = Path("results/ranking_supervision")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Results already exist: {out}")

    result = run(
        Path.cwd(),
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u4e_ranking_attention",
            "--out", str(out),
        ],
        [
            SOURCE, MANIFEST,
            c.SCREEN, c.SCREEN_MANIFEST,
            b.u2.CACHE,
            b.u2.SOURCE / "C_ssl_seed42.pt",
            b.u2.CACHE.parent / "H_physiological_seed42.pt",
            b.ml.AUDIT,
            b.ml.wa.MATCHED,
            d.DATA / "ptbxl_database.csv",
            d.DATA / "scp_statements.csv",
            Path("experiments/representation/protocols/U4E.md"),
        ],
        [out],
        "results/_provenance/u4e",
        seeds=[SEED, SEED + 2000, 20261228],
    )

    assert result["status"] == "completed"


if __name__ == "__main__":
    main()
