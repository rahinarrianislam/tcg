"""U6-A: matched native diagnosis attention queries."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score

from experiments.foundation_models import ssl_morphology as ssl
from experiments.representation import u4d_subtype_attention as u4d
from experiments.representation import u4b_transformer_only as u4b
from reproducibility.provenance import run


CACHE = Path(
    "results/ac15_hierarchical_v1/"
    "514dfbf2741ce8cd41a8/beat_features.npz"
)

CHECKPOINT = Path(
    "results/ssl_morphology_v1/"
    "d87089eb724fc6f9569a/C_ssl_seed42.pt"
)

CODES = ["1AVB", "LAO/LAE", "LVH"]
PARENTS = [0, 1, 1]
SEED = 42
EPOCHS = 8
BATCH = 128
DEVICE = ssl.DEVICE


class Queries(nn.Module):
    def __init__(self):
        super().__init__()

        self.query = nn.Parameter(
            torch.randn(1, 3, 48) * .02
        )
        self.attention = nn.MultiheadAttention(
            48, 4, dropout=.1, batch_first=True
        )
        self.norm = nn.LayerNorm(48)
        self.heads = nn.ModuleList([
            nn.Linear(48, 1) for _ in CODES
        ])

    def forward(self, tokens):
        q = self.query.expand(len(tokens), -1, -1)
        h, _ = self.attention(q, tokens, tokens)
        h = self.norm(h + q)

        return torch.cat([
            head(h[:, j])
            for j, head in enumerate(self.heads)
        ], dim=1)


def fit(tokens, y, mask, train, name):
    ssl.seed_all(SEED)

    model = Queries().to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-4
    )

    positive = (y[train] * mask[train]).sum(0)
    negative = ((1-y[train]) * mask[train]).sum(0)

    assert np.all(positive > 0)

    weight = torch.as_tensor(
        np.clip(negative / positive, 1, 25),
        dtype=torch.float32,
        device=DEVICE,
    )

    rng = np.random.default_rng(SEED + 1000)

    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(train)
        total = 0.
        count = 0

        for start in range(0, len(order), BATCH):
            i = order[start:start+BATCH]

            x = torch.as_tensor(
                tokens[i], dtype=torch.float32, device=DEVICE
            )
            t = torch.as_tensor(
                y[i], dtype=torch.float32, device=DEVICE
            )
            m = torch.as_tensor(
                mask[i], dtype=torch.float32, device=DEVICE
            )

            losses = nn.functional.binary_cross_entropy_with_logits(
                model(x), t,
                reduction="none",
                pos_weight=weight,
            )

            loss = (losses*m).sum() / m.sum().clamp_min(1)

            assert torch.isfinite(loss)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()

            total += loss.item()
            count += 1

        print(
            f"{name} epoch={epoch+1}/{EPOCHS} "
            f"loss={total/count:.6f}",
            flush=True,
        )

    model.eval()

    result = []

    with torch.inference_mode():
        for start in range(0, len(tokens), BATCH):
            x = torch.as_tensor(
                tokens[start:start+BATCH],
                dtype=torch.float32,
                device=DEVICE,
            )
            result.append(
                model(x).sigmoid().cpu().numpy()
            )

    return model, np.concatenate(result)


def experiment(out):
    cohort, folds = ssl.x.ml.load_cohort()
    y, eligible = ssl.x.ml.load_targets(cohort, folds)

    ids = cohort.ecg_id.to_numpy()
    patients = cohort.patient_id.to_numpy()
    folds = np.asarray(folds)

    eligible = np.asarray(eligible, dtype=bool)
    y = np.where(eligible, y, 0).astype(np.float32)

    dev = np.flatnonzero(folds <= 8)

    train = np.flatnonzero(folds[dev] <= 7)
    stop = np.flatnonzero(folds[dev] == 8)

    assert (len(train), len(stop)) == (14953, 2129)

    assert not np.intersect1d(
        patients[dev][train], patients[dev][stop]
    ).size

    # Reuse the previously verified subtype eligibility rules.
    (
        labels, masks, parents, weights, normalizer,
        prevalence, report, full_codes, full_labels
    ) = u4d.subtype_targets(
        ids[dev], y[dev], eligible[dev], train
    )

    report = pd.DataFrame(report)
    indices = [
        report["code"].tolist().index(c)
        for c in CODES
    ]

    native = np.asarray(labels)[:, indices]
    native_mask = np.asarray(masks)[:, indices].astype(bool)

    native = np.where(native_mask, native, 0).astype(np.float32)

    assert np.isin(native, [0, 1]).all()

    np.testing.assert_array_equal(
        (native[train]*native_mask[train]).sum(0),
        [554, 298, 1495],
    )

    print("PASS | Original U4-D native training counts")

    with np.load(CACHE, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ecg_id"], ids)
        features = z["features"]
        offsets = z["offsets"]

    encoder = ssl.ac.HierarchicalTransformer(
        "H_physiological"
    ).to(DEVICE)

    state = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    encoder.load_state_dict(
        state["state_dict"], strict=True
    )

    encoder.eval()
    encoder.requires_grad_(False)

    tokens, logits = u4b.embeddings(
        encoder, features, offsets, dev, "SSL-42"
    )

    tokens = np.asarray(tokens, dtype=np.float32)
    base = expit(np.asarray(logits))

    assert tokens.shape == (17082, 12, 48)
    assert base.shape == (17082, 5)
    assert np.isfinite(tokens).all()

    for j, expected in [(0, .944137), (1, .920615)]:
        keep = stop[eligible[dev][stop, j]]

        np.testing.assert_allclose(
            roc_auc_score(y[dev][keep, j], base[keep, j]),
            expected, atol=1e-6, rtol=0,
        )

    print("PASS | Original fold-8 SSL reproduction")

    parent = y[dev][:, PARENTS]
    parent_mask = eligible[dev][:, PARENTS]

    control, pc = fit(
        tokens, parent, parent_mask, train, "parent"
    )

    specialist, ps = fit(
        tokens, native, native_mask, train, "native"
    )

    assert sum(p.numel() for p in control.parameters()) == \
           sum(p.numel() for p in specialist.parameters())

    rows = []

    for j, code in enumerate(CODES):
        for endpoint, mask in [
            ("native_annotation", native_mask[:, j]),
            (
                "shared_parent_negatives",
                native_mask[:, j]
                & ((native[:, j] == 1)
                   | (parent_mask[:, j] & (parent[:, j] == 0)))
            ),
        ]:
            keep = stop[mask[stop]]
            target = native[keep, j]

            assert len(np.unique(target)) == 2

            for name, score in [
                ("frozen_ssl", base[:, PARENTS[j]]),
                ("parent_control", pc[:, j]),
                ("native_query", ps[:, j]),
            ]:
                rows.append({
                    "diagnosis": code,
                    "endpoint": endpoint,
                    "model": name,
                    "positive": int(target.sum()),
                    "eligible": len(target),
                    "AUROC": roc_auc_score(target, score[keep]),
                    "AP": average_precision_score(target, score[keep]),
                })

    out.mkdir(parents=True, exist_ok=False)

    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics.csv", index=False)

    torch.save(
        control.state_dict(), out / "parent_seed42.pt"
    )
    torch.save(
        specialist.state_dict(), out / "native_seed42.pt"
    )

    np.savez_compressed(
        out / "development_predictions.npz",
        ecg_id=ids[dev][stop],
        patient_id=patients[dev][stop],
        codes=np.asarray(CODES),
        actual=native[stop],
        eligible=native_mask[stop],
        parent_control=pc[stop],
        native_query=ps[stop],
        frozen_ssl=base[stop][:, PARENTS],
    )

    print("\n=== U6-A NATIVE DIAGNOSIS RESULTS ===")
    print(table.to_string(index=False))

    print("PASS | Matched readout architectures")
    print("PASS | Frozen encoder")
    print("PASS | No fold-9/10 or Georgia evaluation")
    print("DONE |", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out:
        experiment(args.out)
        return

    out = (
        Path("results/u6a_native_queries_v1")
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    record = run(
        Path.cwd(),
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u6a_native_queries",
            "--out", str(out),
        ],
        inputs=[
            CACHE,
            CHECKPOINT,
            Path("ptb-xl/1.0.3/ptbxl_database.csv"),
            Path("ptb-xl/1.0.3/scp_statements.csv"),
            Path("experiments/representation/protocols/U6A.md"),
        ],
        outputs=[out],
        manifest_dir=Path("results/_provenance/u6a"),
        seeds=[SEED],
    )

    assert record["status"] == "completed"


if __name__ == "__main__":
    main()
