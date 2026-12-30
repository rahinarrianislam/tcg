"""U4-B: frozen dual-Transformer cross-attention fusion."""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from experiments.foundation_models import ssl_morphology as ssl
from experiments.representation import variable_lead_ssl as u2
from reproducibility.provenance import run

ac = ssl.ac
ml = ssl.x.ml
DEVICE = ssl.DEVICE

SEED = 42
WIDTH = 48
HEADS = 4
EPOCHS = 8
BATCH = 128
LR = 3e-4
DRAWS = 2000

ROOT = Path("results/u4b_transformer_only_v1")
CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]


def tensor(x):
    return torch.from_numpy(x).to(DEVICE)


def sigmoid(x):
    return torch.from_numpy(x).sigmoid().numpy()


class DualFusion(nn.Module):
    """Fuse frozen lead tokens without replacing the SSL readout."""

    def __init__(self):
        super().__init__()

        # Bidirectional cross-attention between encoder families
        self.ssl_to_aux = nn.MultiheadAttention(
            WIDTH, HEADS, dropout=0.1,
            batch_first=True,
        )

        self.aux_to_ssl = nn.MultiheadAttention(
            WIDTH, HEADS, dropout=0.1,
            batch_first=True,
        )

        self.norm_ssl = nn.LayerNorm(WIDTH)
        self.norm_aux = nn.LayerNorm(WIDTH)

        # Learnable queries for the five diagnostic superclasses
        self.queries = nn.Parameter(
            torch.randn(1, 5, WIDTH) * 0.02
        )

        self.diagnostic_attention = nn.MultiheadAttention(
            WIDTH, HEADS, dropout=0.1,
            batch_first=True,
        )

        self.norm = nn.LayerNorm(WIDTH)

        # Independent diagnostic readout heads
        self.heads = nn.ModuleList([
            nn.Linear(WIDTH, 1)
            for _ in range(5)
        ])

        # Initial predictions must reproduce frozen SSL exactly.
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, s, a, base):
        # Cross-attention from SSL to auxiliary lead embeddings
        ds, _ = self.ssl_to_aux(
            s, a, a, need_weights=False
        )

        # Cross-attention from auxiliary to SSL lead embeddings
        da, _ = self.aux_to_ssl(
            a, s, s, need_weights=False
        )

        # Residual updates and encoder-specific normalization
        s = self.norm_ssl(s + ds)
        a = self.norm_aux(a + da)

        # [batch_size x 24 x d_model]
        tokens = torch.cat([s, a], dim=1)
        # [batch_size x n_classes x d_model]
        queries = self.queries.expand(len(s), -1, -1)

        # Class-specific attention over fused lead tokens
        h, _ = self.diagnostic_attention(
            queries, tokens, tokens,
            need_weights=False,
        )

        h = self.norm(h + queries)

        # Diagnostic logit corrections
        residual = torch.cat([
            head(h[:, k])
            for k, head in enumerate(self.heads)
        ], dim=1)

        # Preserve the frozen SSL prediction as the residual baseline
        return base + residual


def smoke():
    model = DualFusion().to(DEVICE).eval()

    s = torch.randn(4, 12, WIDTH, device=DEVICE)
    a = torch.randn_like(s)
    base = torch.randn(4, 5, device=DEVICE)

    prediction = model(s, a, base)

    # Verify exact identity at zero-residual initialization
    assert torch.equal(prediction, base)

    # Verify gradient propagation to diagnostic readout heads
    prediction.square().mean().backward()

    assert any(
        p.grad is not None
        and p.grad.abs().sum().item() > 0
        for p in model.heads.parameters()
    )

    print(
        "PASS | Zero-residual identity and gradients",
        flush=True,
    )

    del model


@torch.inference_mode()
def embeddings(model, features, offsets, indices, name):
    """Capture frozen post-spatial-attention lead embeddings."""

    model.eval()
    # Freeze encoder parameters during embedding extraction
    model.requires_grad_(False)

    values = []
    logits = []

    captured = []

    def hook(module, inputs, output):
        captured.append(
            output.detach().cpu().numpy()
        )

    # Capture normalized post-spatial-attention lead embeddings
    handle = model.norm.register_forward_hook(hook)

    try:
        for begin in range(0, len(indices), 32):
            subset = indices[begin:begin + 32]

            captured.clear()

            x, valid = ac.batch_data(
                features, offsets, subset
            )

            z, _ = model(x, valid)

            assert len(captured) == 1

            h = captured[0]

            # [batch_size x n_leads x d_model]
            assert h.shape == (
                len(subset), 12, WIDTH
            )

            # Retain lead embeddings and corresponding base logits
            values.append(h)
            logits.append(z.cpu().numpy())

            if begin % 2048 == 0:
                print(
                    f"ENCODE | {name} "
                    f"{begin}/{len(indices)}",
                    flush=True,
                )

    finally:
        # Remove the extraction hook even if inference fails
        handle.remove()

    h = np.concatenate(values)
    z = np.concatenate(logits)

    # Reject nonfinite encoder representations and logits
    assert np.isfinite(h).all()
    assert np.isfinite(z).all()

    print(
        "PASS | Frozen embeddings", name, h.shape,
        flush=True,
    )

    return h, z


@torch.inference_mode()
def predict(model, s, a, base, indices):
    model.eval()

    predictions = []

    for begin in range(0, len(indices), BATCH):
        idx = indices[begin:begin + BATCH]

        z = model(
            tensor(s[idx]),
            tensor(a[idx]),
            tensor(base[idx]),
        )

        # Convert multilabel logits to diagnostic probabilities
        predictions.append(
            z.sigmoid().cpu().numpy()
        )

    return np.concatenate(predictions)


def fit(name, s, a, base, y, mask,
        train, stop, out):

    ssl.seed_all(SEED + 1000)

    rng = np.random.default_rng(SEED + 1000)

    model = DualFusion().to(DEVICE)

    # Optimize the fusion module independently of frozen encoders
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=0.001,
    )

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    history = []

    for epoch in range(1, EPOCHS + 1):
        started = time.perf_counter()
        model.train()

        shuffled = rng.permutation(train)

        total = 0.0
        denominator = 0

        for begin in range(0, len(shuffled), BATCH):
            idx = shuffled[begin:begin + BATCH]

            z = model(
                tensor(s[idx]),
                tensor(a[idx]),
                tensor(base[idx]),
            )

            target = tensor(y[idx])
            eligible = tensor(mask[idx])

            losses = F.binary_cross_entropy_with_logits(
                z, target, reduction="none"
            )

            numerator = (losses * eligible).sum()
            count = eligible.sum()

            loss = numerator / count.clamp_min(1)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            total += numerator.item()
            denominator += count.item()

        record = {
            "epoch": epoch,
            "train_loss": total / denominator,
            "seconds": time.perf_counter() - started,
        }

        history.append(record)

        print(
            f"{name} epoch={epoch}/{EPOCHS} "
            f"loss={record['train_loss']:.6f} "
            f"seconds={record['seconds']:.1f}",
            flush=True,
        )

    p = predict(model, s, a, base, stop)

    torch.save(
        {
            "state_dict": {
                k: v.detach().cpu()
                for k, v in model.state_dict().items()
            },
            "seed": SEED,
            "strategy": name,
            "parameters": parameters,
        },
        out / f"{name}_seed{SEED}.pt",
    )

    pd.DataFrame(history).to_csv(
        out / f"{name}_history.csv",
        index=False,
    )

    return p, parameters


def statistics(y, eligible, patient, pred, out):
    """Exploratory simultaneous patient-clustered intervals."""

    references = [
        "frozen_ssl",
        "equal_fusion",
        "self_fusion",
    ]

    names = [
        "macro_AUROC", "macro_AP",
        "HYP_AUROC", "HYP_AP",
    ]

    _, inverse = np.unique(
        patient, return_inverse=True
    )

    n = inverse.max() + 1

    def scores(p, weights):
        return ssl.weighted_metrics(
            y, eligible, p, weights
        )

    ones = np.ones((1, len(y)))

    for p in pred.values():
        expected = ssl.metrics(
            y, eligible, p
        ).set_index("class").loc[
            ["MACRO", "HYP"],
            ["AUROC", "AP"],
        ].to_numpy().ravel()

        np.testing.assert_allclose(
            scores(p, ones)[0],
            expected,
            atol=1e-10,
        )

    point = np.concatenate([
        scores(pred["dual"], ones)[0]
        - scores(pred[r], ones)[0]
        for r in references
    ])

    rng = np.random.default_rng(20261228)

    draws = np.empty((DRAWS, len(point)))

    for begin in range(0, DRAWS, 32):
        end = min(begin + 32, DRAWS)

        w = rng.multinomial(
            n, np.full(n, 1 / n),
            size=end - begin,
        )[:, inverse].astype(float)

        d = scores(pred["dual"], w)

        draws[begin:end] = np.concatenate([
            d - scores(pred[r], w)
            for r in references
        ], axis=1)

    assert np.isfinite(draws).all()

    se = draws.std(axis=0, ddof=1)
    active = se > 1e-12

    critical = (
        np.quantile(
            np.max(
                np.abs(
                    (draws[:, active] - point[active])
                    / se[active]
                ),
                axis=1,
            ),
            0.95,
        )
        if active.any() else 0.0
    )

    rows = []

    for j, reference in enumerate(references):
        for k, metric in enumerate(names):
            i = j * len(names) + k

            rows.append({
                "reference": reference,
                "metric": metric,
                "difference": point[i],
                "adjusted_lower": point[i] - critical * se[i],
                "adjusted_upper": point[i] + critical * se[i],
            })

    frame = pd.DataFrame(rows)

    frame.to_csv(
        out / "paired.csv", index=False
    )

    print("=== EXPLORATORY PAIRED CONTRASTS ===")
    print(frame.to_string(index=False))


def worker(out):
    torch.set_num_threads(1)

    out.mkdir(parents=True, exist_ok=False)

    smoke()

    cohort, folds = ml.load_cohort()
    y, eligible = ml.load_targets(cohort, folds)

    folds = np.asarray(folds)
    ids = cohort.ecg_id.to_numpy()
    patients = cohort.patient_id.to_numpy()

    development = np.flatnonzero(folds <= 8)

    train = np.flatnonzero(folds[development] <= 7)
    stop = np.flatnonzero(folds[development] == 8)

    assert (len(train), len(stop)) == (14953, 2129)

    assert not np.intersect1d(
        patients[development][train],
        patients[development][stop],
    ).size

    y = y[development].astype(np.float32)
    eligible = eligible[development].astype(bool)

    y = np.where(eligible, y, 0).astype(np.float32)

    with np.load(u2.CACHE, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ecg_id"], ids)

        features = z["features"].astype(
            np.float32, copy=False
        )

        offsets = z["offsets"].astype(
            np.int64, copy=False
        )

    print("=== U4-B | PURE DUAL TRANSFORMER ===")
    print("Device:", DEVICE)
    print("Training:", len(train))
    print("Development:", len(stop))

    ssl_model = u2.load_frozen(SEED)

    s, base = embeddings(
        ssl_model, features, offsets,
        development, "C_ssl",
    )

    del ssl_model

    ac15_model = ssl.x.model_for(
        u2.CACHE.parent, SEED
    )

    a, auxiliary = embeddings(
        ac15_model, features, offsets,
        development, "AC15",
    )

    del ac15_model, features, offsets

    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    frozen = sigmoid(base[stop])
    invariant = sigmoid(auxiliary[stop])

    baseline = ssl.metrics(
        y[stop], eligible[stop], frozen
    ).set_index("class")

    # Reproduce previously reported UA1/UA3 seed-42
    # frozen SSL development results.
    np.testing.assert_allclose(
        baseline.loc["MACRO", ["AUROC", "AP"]]
        .to_numpy(dtype=float),
        [0.941539, 0.849714],
        atol=5e-5,
    )

    print("PASS | Previously reported frozen SSL reproduced")

    pred = {
        "frozen_ssl": frozen,
        "frozen_ac15": invariant,
        "equal_fusion": (frozen + invariant) / 2,
    }

    pred["self_fusion"], n1 = fit(
        "self_fusion",
        s, s, base, y, eligible,
        train, stop, out,
    )

    pred["dual"], n2 = fit(
        "dual",
        s, a, base, y, eligible,
        train, stop, out,
    )

    assert n1 == n2

    print("PASS | Parameter-matched fusion controls", n1)

    rows = []

    for name, p in pred.items():
        frame = ssl.metrics(
            y[stop], eligible[stop], p
        )

        frame.insert(0, "model", name)

        brier = []

        for k in range(5):
            keep = eligible[stop, k]

            brier.append(
                np.mean(
                    (p[keep, k] - y[stop, k][keep]) ** 2
                )
            )

        frame["Brier"] = brier + [np.mean(brier)]

        rows.append(frame)

    results = pd.concat(rows, ignore_index=True)

    results.to_csv(
        out / "fold8_scores.csv", index=False
    )

    np.savez_compressed(
        out / "predictions.npz",
        ecg_id=ids[development][stop],
        patient_id=patients[development][stop],
        actual=y[stop],
        eligible=eligible[stop],
        classes=np.array(CLASSES),
        **pred,
    )

    print("=== FOLD 8 | MACRO, CD AND HYP ===")

    print(
        results[
            results["class"].isin(
                ["MACRO", "CD", "HYP"]
            )
        ].to_string(index=False)
    )

    statistics(
        y[stop], eligible[stop],
        patients[development][stop],
        pred, out,
    )

    macro = results[
        results["class"] == "MACRO"
    ].set_index("model")

    advance = bool(
        macro.loc["dual", "AUROC"]
        > macro.loc["frozen_ssl", "AUROC"]
        and macro.loc["dual", "AUROC"]
        > macro.loc["self_fusion", "AUROC"]
    )

    print("SCREENING ADVANCEMENT:", advance)
    print("PASS | Both original encoders frozen")
    print("PASS | Fold 9 and fold 10 not evaluated")
    print("DONE |", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out is not None:
        worker(args.out)
        return

    out = Path("results/dual_transformer_screening")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Results already exist: {out}")

    inputs = [
        u2.CACHE,
        u2.SOURCE / f"C_ssl_seed{SEED}.pt",
        u2.CACHE.parent / f"H_physiological_seed{SEED}.pt",
        ml.AUDIT,
        ml.wa.MATCHED,
        Path("ptb-xl/1.0.3/ptbxl_database.csv"),
        Path("experiments/representation/protocols/U4B-transformer-only.md"),
    ]

    record = run(
        Path.cwd(),
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u4b_transformer_only",
            "--out", str(out),
        ],
        inputs,
        [out],
        "results/_provenance",
        seeds=[SEED, SEED + 1000, 20261228],
    )

    assert record["status"] == "completed", record["status"]


if __name__ == "__main__":
    main()
