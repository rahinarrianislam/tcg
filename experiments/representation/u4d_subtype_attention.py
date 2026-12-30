"""U4-D: subtype-supervised late Transformer fine-tuning."""

import argparse
import ast
import copy
import gc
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
from reproducibility.provenance import run

ROOT = Path("results/u4d_subtype_attention_v1")
DATA = Path("ptb-xl/1.0.3")

SEED = 42
EPOCHS = 8
BATCH = 128
ALPHA = 0.25
DEVICE = b.DEVICE


def subtype_targets(ids, y, eligible, train):
    statements = pd.read_csv(
        DATA / "scp_statements.csv",
        index_col=0,
    )

    mapping = statements.loc[
        statements.diagnostic.eq(1),
        "diagnostic_class",
    ].dropna().to_dict()

    codes = sorted(
        code for code, parent in mapping.items()
        if parent in ("CD", "HYP", "MI")
    )

    meta = pd.read_csv(
        DATA / "ptbxl_database.csv",
        index_col="ecg_id",
        usecols=["ecg_id", "scp_codes"],
    ).loc[ids]

    labels = np.zeros(
        (len(ids), len(codes)),
        dtype=np.float32,
    )

    masks = np.ones_like(labels, dtype=bool)

    parents = np.array([
        b.CLASSES.index(mapping[code])
        for code in codes
    ])

    lookup = {
        code: k for k, code in enumerate(codes)
    }

    for i, raw in enumerate(meta.scp_codes):
        values = ast.literal_eval(raw)

        for code, value in values.items():
            if code not in lookup:
                continue

            k = lookup[code]
            value = float(value)

            assert 0 <= value <= 100

            labels[i, k] = value > 0

            # Mask explicit zero-confidence codes instead of treating them as negatives
            if value == 0:
                masks[i, k] = False

    # Require an eligible parent diagnosis for each subtype target
    masks &= eligible[:, parents]

    # Check subtype unions before filtering rare codes
    for parent in ("CD", "HYP", "MI"):
        j = b.CLASSES.index(parent)

        np.testing.assert_array_equal(
            labels[:, parents == j].any(axis=1),
            y[:, j].astype(bool),
        )

    print("PASS | Subtype superclass unions reproduced")

    # Keep the complete code set for subgroup evaluation
    full_codes = list(codes)
    full_labels = labels.copy()

    positive = (
        labels[train] * masks[train]
    ).sum(axis=0)

    # Select subtypes using eligible training positives only
    keep = positive >= 20

    codes = np.array(codes)[keep]
    parents = parents[keep]

    labels = labels[:, keep]
    masks = masks[:, keep]

    pos = (labels[train] * masks[train]).sum(axis=0)

    neg = (
        (1 - labels[train]) * masks[train]
    ).sum(axis=0)

    assert np.all(pos > 0)
    assert np.all(neg > 0)

    weights = np.clip(
        neg / pos, 1, 25
    ).astype(np.float32)

    # Scale each subtype loss by its mean training weight
    normalizer = (
        (pos * weights + neg) / (pos + neg)
    ).astype(np.float32)

    prevalence = pos / (pos + neg)

    report = pd.DataFrame({
        "code": codes,
        "parent": [
            b.CLASSES[j] for j in parents
        ],
        "train_positive": pos.astype(int),
        "train_negative": neg.astype(int),
        "positive_weight": weights,
    })

    return (
        labels, masks, parents,
        weights, normalizer, prevalence,
        report, full_codes, full_labels,
    )


@torch.inference_mode()
def capture(model, features, offsets, indices, name):
    """Cache lead tokens immediately before spatial attention."""

    model.eval()
    model.requires_grad_(False)

    cached = []
    logits = []

    def hook(module, inputs):
        cached.append(
            inputs[0].detach().cpu().numpy()
        )

    handle = model.lead_attention.register_forward_pre_hook(
        hook
    )

    try:
        for begin in range(0, len(indices), 32):
            subset = indices[begin:begin + 32]

            x, valid = b.ac.batch_data(
                features, offsets, subset
            )

            z, _ = model(x, valid)

            logits.append(z.cpu().numpy())

            if begin % 4096 == 0:
                print(
                    f"ENCODE | {name} "
                    f"{begin}/{len(indices)}",
                    flush=True,
                )

    finally:
        handle.remove()

    # [n_recordings x 12 x d_model] before lead attention
    tokens = np.concatenate(cached)
    base = np.concatenate(logits)

    assert tokens.shape == (
        len(indices), 12, b.WIDTH
    )

    assert np.isfinite(tokens).all()
    assert np.isfinite(base).all()

    # Copy the spatial layer so training leaves the source encoder unchanged
    spatial = copy.deepcopy(
        model.lead_attention
    ).cpu()

    norm = copy.deepcopy(model.norm).cpu()

    return tokens, base, spatial, norm


class Joint(nn.Module):
    """Fine-tune spatial encoders and shared diagnostic fusion."""

    def __init__(self, spatial, norms, parents, prevalence):
        super().__init__()

        self.ssl_spatial = copy.deepcopy(spatial[0])
        self.aux_spatial = copy.deepcopy(spatial[1])

        self.ssl_norm = copy.deepcopy(norms[0])
        self.aux_norm = copy.deepcopy(norms[1])

        self.fusion = b.DualFusion()

        checkpoint = torch.load(
            c.SCREEN / "dual_seed42.pt",
            map_location="cpu",
            weights_only=True,
        )

        self.fusion.load_state_dict(
            checkpoint["state_dict"],
            strict=True,
        )

        self.aux_queries = nn.Parameter(
            self.fusion.queries.detach()[:, parents].clone()
            + torch.randn(1, len(parents), b.WIDTH) * 0.02
        )

        self.aux_norm_readout = nn.LayerNorm(b.WIDTH)

        self.aux_weight = nn.Parameter(
            torch.randn(len(parents), b.WIDTH) * 0.01
        )

        p = torch.tensor(
            prevalence, dtype=torch.float32
        ).clamp(1e-5, 1 - 1e-5)

        self.aux_bias = nn.Parameter(torch.logit(p))

        self.requires_grad_(True)

    def forward(self, s, a, base, auxiliary=False):
        s = self.ssl_norm(self.ssl_spatial(s))
        a = self.aux_norm(self.aux_spatial(a))

        f = self.fusion

        # Let each encoder query the other encoder's lead tokens
        ds, _ = f.ssl_to_aux(
            s, a, a, need_weights=False
        )

        da, _ = f.aux_to_ssl(
            a, s, s, need_weights=False
        )

        tokens = torch.cat([
            f.norm_ssl(s + ds),
            f.norm_aux(a + da),
        ], dim=1)

        q = f.queries.expand(len(s), -1, -1)

        h, _ = f.diagnostic_attention(
            q, tokens, tokens,
            need_weights=False,
        )

        h = f.norm(h + q)

        residual = torch.cat([
            head(h[:, k])
            for k, head in enumerate(f.heads)
        ], dim=1)

        logits = base + residual

        if not auxiliary:
            return logits

        # Reuse diagnostic attention with a separate query for each subtype
        q = self.aux_queries.expand(
            len(s), -1, -1
        )

        h, _ = f.diagnostic_attention(
            q, tokens, tokens,
            need_weights=False,
        )

        h = self.aux_norm_readout(h + q)

        aux_logits = (
            h * self.aux_weight[None]
        ).sum(dim=-1) + self.aux_bias

        return logits, aux_logits


@torch.inference_mode()
def predict(model, s, a, base, stop):
    model.eval()

    result = []

    for begin in range(0, len(stop), BATCH):
        idx = stop[begin:begin + BATCH]

        z = model(
            b.tensor(s[idx]),
            b.tensor(a[idx]),
            b.tensor(base[idx]),
        )

        result.append(
            z.sigmoid().cpu().numpy()
        )

    return np.concatenate(result)


def train_arm(name, coefficient, spatial, norms,
              parents, prevalence, s, a, base,
              y, eligible, aux_y, aux_e,
              weights, normalizer,
              train, stop, original, out):

    b.ssl.seed_all(SEED + 2000)

    model = Joint(
        spatial, norms, parents, prevalence
    ).to(DEVICE)

    p = predict(model, s, a, base, stop)

    np.testing.assert_allclose(
        p, original, atol=3e-5, rtol=0,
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

    optimizer = torch.optim.AdamW([
        {"params": late, "lr": 5e-5},
        {"params": remaining, "lr": 1e-4},
    ], weight_decay=0.001)

    w = b.tensor(weights)
    normal = b.tensor(normalizer)

    groups = [
        torch.tensor(
            parents == k,
            device=DEVICE,
        )
        for k in np.unique(parents)
    ]

    rng = np.random.default_rng(SEED + 2000)

    for epoch in range(1, EPOCHS + 1):
        started = time.perf_counter()

        model.train()

        order = rng.permutation(train)

        total_primary = 0.0
        total_aux = 0.0
        batches = 0

        for begin in range(0, len(order), BATCH):
            idx = order[begin:begin + BATCH]

            z, az = model(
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

            target_aux = b.tensor(aux_y[idx])
            mask_aux = b.tensor(aux_e[idx])

            losses = (
                F.binary_cross_entropy_with_logits(
                    az, target_aux,
                    pos_weight=w,
                    reduction="none",
                ) / normal
            )

            code_loss = (
                losses * mask_aux
            ).sum(dim=0) / (
                mask_aux.sum(dim=0).clamp_min(1)
            )

            # Average within each parent first so parents with more codes get no extra weight
            auxiliary = torch.stack([
                code_loss[group].mean()
                for group in groups
            ]).mean()

            loss = primary + coefficient * auxiliary

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            total_primary += primary.item()
            total_aux += auxiliary.item()
            batches += 1

        print(
            f"{name} epoch={epoch}/{EPOCHS} "
            f"BCE={total_primary / batches:.6f} "
            f"subtype={total_aux / batches:.6f} "
            f"seconds={time.perf_counter()-started:.1f}",
            flush=True,
        )

    p = predict(model, s, a, base, stop)

    torch.save({
        "state_dict": {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
        },
        "parents": parents.tolist(),
        "coefficient": coefficient,
        "seed": SEED,
    }, out / f"{name}.pt")

    return p, sum(
        p.numel() for p in model.parameters()
    )


def subgroup_metrics(pred, y, eligible, codes, labels):
    settings = [
        (
            "non_LVH", 1,
            (y[:, 1] == 1)
            & ~labels[:, codes.index("LVH")].astype(bool),
        ),
        (
            "IVCD_any", 0,
            labels[:, codes.index("IVCD")].astype(bool),
        ),
    ]

    rows = []

    for name, k, positive in settings:
        # Exclude other parent-positive ECGs from the negative group
        negative = y[:, k] == 0

        keep = (
            positive | negative
        ) & eligible[:, k]

        actual = positive[keep]

        for arm, p in pred.items():
            scores = p[keep, k]

            fpr, tpr, _ = roc_curve(
                actual, scores
            )

            rows.append({
                "group": name,
                "model": arm,
                "positives": int(actual.sum()),
                "AUROC": roc_auc_score(actual, scores),
                "AP": average_precision_score(actual, scores),
                "sens98": tpr[fpr <= 0.02].max(),
            })

    return pd.DataFrame(rows)


def paired(y, eligible, patient, pred):
    refs = ("original_dual", "joint_bce")

    _, inverse = np.unique(
        patient, return_inverse=True
    )

    n = inverse.max() + 1

    rng = np.random.default_rng(20261228)

    def scores(p, w):
        return b.ssl.weighted_metrics(
            y, eligible, p, w
        )

    ones = np.ones((1, len(y)))

    names = (
        "macro_AUROC", "macro_AP",
        "HYP_AUROC", "HYP_AP",
    )

    point = np.concatenate([
        scores(pred["joint_subtype"], ones)[0]
        - scores(pred[r], ones)[0]
        for r in refs
    ])

    draws = []

    for begin in range(0, 2000, 32):
        size = min(32, 2000 - begin)

        w = rng.multinomial(
            n, np.full(n, 1 / n), size=size
        )[:, inverse].astype(float)

        a = scores(pred["joint_subtype"], w)

        draws.append(np.concatenate([
            a - scores(pred[r], w)
            for r in refs
        ], axis=1))

    draws = np.concatenate(draws)

    assert np.isfinite(draws).all()

    se = draws.std(axis=0, ddof=1)
    active = se > 1e-12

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

    return pd.DataFrame([
        {
            "reference": r,
            "metric": metric,
            "difference": point[i],
            "adjusted_lower": point[i] - critical * se[i],
            "adjusted_upper": point[i] + critical * se[i],
        }
        for i, (r, metric) in enumerate(
            (r, m) for r in refs for m in names
        )
    ])


def worker(out):
    out.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(1)

    c.verify_screen()

    cohort, folds = b.ml.load_cohort()
    y, eligible = b.ml.load_targets(cohort, folds)

    ids = cohort.ecg_id.to_numpy()
    patient = cohort.patient_id.to_numpy()
    folds = np.asarray(folds)

    dev = np.flatnonzero(folds <= 8)

    train = np.flatnonzero(folds[dev] <= 7)
    stop = np.flatnonzero(folds[dev] == 8)

    assert (len(train), len(stop)) == (14953, 2129)

    y = y[dev].astype(np.float32)
    eligible = eligible[dev].astype(bool)

    y = np.where(
        eligible, y, 0
    ).astype(np.float32)

    (
        aux_y, aux_e, parents,
        weights, normalizer, prevalence,
        audit, codes, labels,
    ) = subtype_targets(
        ids[dev], y, eligible, train
    )

    audit.to_csv(
        out / "subtype_training_audit.csv",
        index=False,
    )

    print("=== AUXILIARY DIAGNOSTIC TARGETS ===")
    print(audit.to_string(index=False))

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

    s, base, ss, sn = capture(
        model, features, offsets, dev, "SSL"
    )

    del model

    model = b.ssl.x.model_for(
        b.u2.CACHE.parent, SEED
    )

    a, _, aa, an = capture(
        model, features, offsets, dev, "AC15"
    )

    del model, features, offsets

    gc.collect()

    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    source = c.reuse_screen(
        ids[dev][stop], patient[dev][stop],
        y[stop], eligible[stop],
    )

    pred = {
        "frozen_ssl": source["frozen_ssl"],
        "equal_fusion": source["equal_fusion"],
        "original_dual": source["dual"],
    }

    counts = []

    for name, coefficient in (
        ("joint_bce", 0.0),
        ("joint_subtype", ALPHA),
    ):
        pred[name], n = train_arm(
            name, coefficient,
            (ss, aa), (sn, an),
            parents, prevalence,
            s, a, base, y, eligible,
            aux_y, aux_e,
            weights, normalizer,
            train, stop,
            source["dual"], out,
        )

        counts.append(n)

    assert counts[0] == counts[1]

    print("PASS | Matched trainable parameters", counts[0])

    result = pd.concat([
        c.metric_frame(
            name, SEED, y[stop], eligible[stop], p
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

    subgroup = subgroup_metrics(
        pred, y[stop], eligible[stop],
        codes, labels[stop],
    )

    subgroup.to_csv(
        out / "subgroups.csv", index=False
    )

    print("=== TARGETED SUBTYPE PERFORMANCE ===")
    print(subgroup.to_string(index=False))

    intervals = paired(
        y[stop], eligible[stop],
        patient[dev][stop], pred,
    )

    intervals.to_csv(
        out / "paired.csv", index=False
    )

    print("=== PAIRED DEVELOPMENT CONTRASTS ===")
    print(intervals.to_string(index=False))

    np.savez_compressed(
        out / "predictions.npz",
        ecg_id=ids[dev][stop],
        patient_id=patient[dev][stop],
        actual=y[stop],
        eligible=eligible[stop],
        classes=np.array(b.CLASSES),
        **pred,
    )

    print("PASS | No original checkpoint modifications")
    print("PASS | Fold 9 and fold 10 not evaluated")
    print("DONE |", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out is not None:
        worker(args.out)
        return

    out = Path("results/subtype_supervision")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Results already exist: {out}")

    inputs = [
        c.SCREEN,
        c.SCREEN_MANIFEST,
        b.u2.CACHE,
        b.u2.SOURCE / "C_ssl_seed42.pt",
        b.u2.CACHE.parent / "H_physiological_seed42.pt",
        b.ml.AUDIT,
        b.ml.wa.MATCHED,
        DATA / "ptbxl_database.csv",
        DATA / "scp_statements.csv",
        Path("experiments/representation/protocols/U4D.md"),
    ]

    result = run(
        Path.cwd(),
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u4d_subtype_attention",
            "--out", str(out),
        ],
        inputs,
        [out],
        "results/_provenance/u4d",
        seeds=[SEED, SEED + 2000, 20261228],
    )

    assert result["status"] == "completed", result["status"]


if __name__ == "__main__":
    main()
