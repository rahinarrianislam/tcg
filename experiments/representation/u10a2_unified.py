"""U10-A2 unified native-statement development experiment."""

import argparse
import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from reproducibility.provenance import run

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

MORPH = (
    RESULTS / "u10a1_embeddings_v1"
    / "20261229_013123_956581"
    / "morphology_seed42.npz"
)
TIMING = (
    RESULTS / "u9b_timing_v1"
    / "20261229_011822_773824"
    / "timing_features.npz"
)
TARGET = (
    RESULTS / "u8a_native_targets_v1"
    / "20261228_234455_074124"
    / "targets"
)

MORPH_HASH = (
    "dc164df04a5df490b4169ecf939bd657"
    "ec394d4a0d1ad1ea45a56bee23ec9641"
)
TIMING_HASH = (
    "28a71ebe99db613d656093e357070296"
    "757acf084549f1d8ec4b0c3dafcfa5e1"
)

DOC = ROOT / "experiments/representation/protocols/U10A2.md"

ARMS = (
    "morphology",
    "timing",
    "dual_original",
    "dual_selective",
    "dual_all",
)

SEED = 42
EPOCHS = 8
BATCH = 128


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def inputs():
    return [
        MORPH, TIMING, DOC,
        TARGET / "train_targets.npz",
        TARGET / "development_targets.npz",
        TARGET / "vocabulary.csv",
    ]


def load_data(training):
    require(digest(MORPH) == MORPH_HASH, "U10-A1 hash")
    require(digest(TIMING) == TIMING_HASH, "U9-B hash")
    print("PASS | Frozen input hashes")

    with np.load(MORPH, allow_pickle=False) as a:
        ids = a["ecg_id"].astype(np.int64)
        patient = a["patient_id"].astype(np.int64)
        fold = a["fold"].astype(int)
        offsets = a["offsets"].astype(np.int64)
        source = a["source"].astype(str)
        tokens = a["tokens"].astype(np.float32) if training else None

    n = len(ids)
    require(n == 17412 and len(np.unique(ids)) == n, "ECG IDs")
    require(np.isin(fold, np.arange(1, 9)).all(), "Fold leakage")
    require(offsets.shape == (n + 1,), "Offsets")
    require(offsets[0] == 0 and offsets[-1] == 197012, "Beat total")
    lengths = np.diff(offsets)
    require(lengths.min() == 1 and lengths.max() == 33, "Beat counts")

    train = np.flatnonzero(fold <= 7)
    dev = np.flatnonzero(fold == 8)
    require((len(train), len(dev)) == (15239, 2173), "Split sizes")
    require(
        not np.intersect1d(patient[train], patient[dev]).size,
        "Patient leakage",
    )

    recovered = source == "recovered"
    require(recovered.sum() == 330, "Recovered cohort")
    require(recovered[dev].sum() == 44, "Recovered development")

    vocab = pd.read_csv(
        TARGET / "vocabulary.csv", keep_default_na=False
    )
    codes = vocab["code"].astype(str).to_numpy()
    require(len(codes) == len(set(codes)) == 71, "Vocabulary")

    groups = {"all": np.ones(71, dtype=bool)}

    for name, expected in (
        ("diagnostic", 44), ("rhythm", 12), ("form", 19)
    ):
        raw = vocab[name].astype(str).str.lower()
        require(raw.isin(["true", "false", "0", "1"]).all(), name)
        groups[name] = raw.isin(["true", "1"]).to_numpy()
        require(groups[name].sum() == expected, name)

    y = np.zeros((n, 71), dtype=np.float32)
    mask = np.zeros((n, 71), dtype=bool)

    # Match by ECG ID rather than relying on archive row order.
    for split, index in (("train", train), ("development", dev)):
        with np.load(
            TARGET / f"{split}_targets.npz",
            allow_pickle=False,
        ) as a:
            aid = pd.Index(a["ecg_id"].astype(np.int64))
            require(aid.is_unique, "Duplicate target IDs")
            order = aid.get_indexer(ids[index])
            require((order >= 0).all(), "Missing target IDs")

            np.testing.assert_array_equal(
                a["patient_id"][order], patient[index]
            )
            np.testing.assert_array_equal(
                a["fold"][order], fold[index]
            )
            np.testing.assert_array_equal(
                a["codes"].astype(str), codes
            )

            y[index] = a["target"][order]
            mask[index] = a["eligible"][order]

    require(mask.all(), "Unexpected primary target masking")
    require(np.isin(y, [0, 1]).all(), "Nonbinary target")
    require(int(y[train].sum()) == 42735, "Training positives")
    require(int(y[dev].sum()) == 6086, "Development positives")
    require((y[train].sum(0) > 0).all(), "Unsupported training label")

    print("PASS | 71 native statements and patient alignment")
    print("Training:", len(train), "Development:", len(dev))

    data = dict(
        ids=ids, patient=patient, fold=fold, offsets=offsets,
        lengths=lengths, recovered=recovered, codes=codes,
        groups=groups, y=y, mask=mask, train=train, dev=dev,
    )

    if not training:
        return data

    require(tokens.shape == (n, 12, 48), "Morphology dimensions")
    require(np.isfinite(tokens).all(), "Nonfinite morphology")

    with np.load(TIMING, allow_pickle=False) as a:
        for key, expected in (
            ("ecg_id", ids),
            ("patient_id", patient),
            ("fold", fold),
            ("offsets", offsets),
        ):
            np.testing.assert_array_equal(a[key], expected)

        names = list(a["feature_names"].astype(str))
        x = a["normalized"].astype(np.float32)
        observed = a["observed"].astype(bool)

    require(
        x.shape == observed.shape == (197012, 6),
        "Temporal dimensions",
    )
    require(len(set(names)) == 6, "Temporal feature names")
    require(np.isfinite(x[observed]).all(), "Nonfinite timing")
    x[~observed] = 0

    selective = [
        names.index("delta_rr_s"),
        names.index("log_previous_relative_rr"),
    ]

    data.update(
        tokens=tokens, x=x, observed=observed,
        selective=selective, names=names,
    )

    print("PASS | All 197,012 timing anchors aligned")
    return data


def audit(out):
    d = load_data(False)
    rows = []

    for split, idx in (("train", d["train"]), ("development", d["dev"])):
        for j, code in enumerate(d["codes"]):
            pos = idx[d["y"][idx, j] == 1]
            recovered = int(d["recovered"][pos].sum())

            rows.append(dict(
                split=split,
                code=code,
                positive=len(pos),
                patients=len(np.unique(d["patient"][pos])),
                recovered_positive=recovered,
                historical_positive=len(pos) - recovered,
                recovery_fraction=recovered / max(len(pos), 1),
            ))

    frame = pd.DataFrame(rows)
    frame.to_csv(out / "support.csv", index=False)

    print("=== STATEMENT SUPPORT AUDIT ===")

    for split in ("train", "development"):
        f = frame[frame.split == split]
        print(split, "| under 20 patients:", int((f.patients < 20).sum()))
        print(
            f.sort_values("recovery_fraction", ascending=False)
            .head(12).to_string(index=False)
        )

    print("PASS | Recovery metadata excluded from model inputs")


def architecture():
    import torch
    from torch import nn

    class Unified(nn.Module):
        def __init__(self):
            super().__init__()

            self.lead = nn.Parameter(torch.randn(1, 12, 48) * .02)
            self.position = nn.Parameter(torch.randn(1, 33, 48) * .02)
            self.query = nn.Parameter(torch.randn(1, 71, 48) * .02)

            self.morph_norm = nn.LayerNorm(48)
            self.time_projection = nn.Linear(12, 48)

            self.temporal = nn.TransformerEncoderLayer(
                d_model=48,
                nhead=4,
                dim_feedforward=96,
                dropout=.1,
                activation="gelu",
                batch_first=True,
            )

            self.attention = nn.MultiheadAttention(
                48, 4, dropout=.1, batch_first=True
            )
            self.norm = nn.LayerNorm(48)

            self.weight = nn.Parameter(torch.empty(71, 48))
            nn.init.uniform_(self.weight, -48**-.5, 48**-.5)
            self.bias = nn.Parameter(torch.zeros(71))

        def forward(self, m, t, pad, arm):
            memories = []
            masks = []

            if arm != "timing":
                memories.append(self.morph_norm(m) + self.lead)
                masks.append(
                    torch.zeros(
                        m.shape[:2], dtype=torch.bool, device=m.device
                    )
                )

            if arm != "morphology":
                t = t.masked_fill(pad.unsqueeze(-1), 0)
                z = self.time_projection(t)
                z = z + self.position[:, :t.shape[1]]
                z = self.temporal(z, src_key_padding_mask=pad)
                memories.append(z)
                masks.append(pad)

            memory = torch.cat(memories, dim=1)
            mask = torch.cat(masks, dim=1)

            q = self.query.expand(len(m), -1, -1)
            z, _ = self.attention(
                q, memory, memory,
                key_padding_mask=mask,
                need_weights=False,
            )
            z = self.norm(q + z)

            return (z * self.weight).sum(-1) + self.bias

    return Unified


def checks():
    import torch

    torch.manual_seed(SEED)
    model = architecture()()
    model.eval()

    m = torch.randn(3, 12, 48)
    t = torch.randn(3, 33, 12)
    pad = torch.arange(33)[None, :] >= torch.tensor([[1], [11], [33]])

    for arm in ARMS:
        model.zero_grad(set_to_none=True)
        z = model(m, t, pad, arm)

        require(z.shape == (3, 71), "Output dimensions")
        require(torch.isfinite(z).all().item(), "Nonfinite output")

        altered = t.clone()
        altered[pad] = 1e5

        torch.testing.assert_close(
            z, model(m, altered, pad, arm),
            atol=1e-6, rtol=1e-5,
        )

        if arm == "morphology":
            torch.testing.assert_close(
                z, model(m, t * 500, ~pad, arm)
            )

        if arm == "timing":
            torch.testing.assert_close(
                z, model(m * 500, t, pad, arm)
            )

        z.square().mean().backward()

        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                require(
                    torch.isfinite(parameter.grad).all().item(),
                    f"Invalid gradient {name}",
                )

        require(
            model.query.grad.abs().sum().item() > 0,
            "Missing statement gradients",
        )

        if arm != "morphology":
            require(
                model.time_projection.weight.grad.abs().sum().item() > 0,
                "Missing temporal gradients",
            )

        active = sum(
            p.numel() for p in model.parameters() if p.grad is not None
        )
        print("CHECK |", arm, "active parameters", active)

    print("PASS | Padding, modality isolation and gradients")


def conditioned(d, arm):
    x = d["x"].copy()

    if arm == "dual_selective":
        j = d["selective"]
        x[:, j] = np.arcsinh(x[:, j].astype(np.float64)).astype(
            np.float32
        )
    elif arm == "dual_all":
        x = np.arcsinh(x.astype(np.float64)).astype(np.float32)

    x[~d["observed"]] = 0
    require(np.isfinite(x).all(), "Conditioned features")

    return np.concatenate(
        [x, d["observed"].astype(np.float32)], axis=1
    )


def batch(d, temporal, index, device):
    import torch

    lengths = d["lengths"][index]
    width = int(lengths.max())

    pos = np.arange(width)[None, :]
    pad = pos >= lengths[:, None]
    loc = d["offsets"][index, None] + pos
    loc[pad] = 0

    t = temporal[loc]
    t[pad] = 0

    return (
        torch.from_numpy(d["tokens"][index]).to(device),
        torch.from_numpy(t).to(device),
        torch.from_numpy(pad).to(device),
    )


def metrics(d, logits, arm):
    from sklearn.metrics import roc_auc_score, average_precision_score

    dev = d["dev"]
    y = d["y"][dev]
    rows = []

    require(logits.shape == y.shape, "Prediction alignment")
    require(np.isfinite(logits).all(), "Nonfinite predictions")

    for j, code in enumerate(d["codes"]):
        target = y[:, j]
        positive = target == 1
        patients = len(np.unique(d["patient"][dev][positive]))

        require(
            0 < positive.sum() < len(target),
            f"Undefined AUROC for {code}",
        )

        rows.append(dict(
            arm=arm,
            code=code,
            positives=int(positive.sum()),
            positive_patients=patients,
            descriptive=patients < 20,
            AUROC=roc_auc_score(target, logits[:, j]),
            AP=average_precision_score(target, logits[:, j]),
        ))

    frame = pd.DataFrame(rows)
    summaries = []

    for name, membership in d["groups"].items():
        sub = frame.loc[membership]

        summaries.append(dict(
            arm=arm,
            group=name,
            statements=len(sub),
            AUROC=sub.AUROC.mean(),
            AP=sub.AP.mean(),
        ))

    return frame, pd.DataFrame(summaries)


def fit(out):
    import torch
    from torch import nn

    checks()
    d = load_data(True)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("Device:", device, "Seed:", SEED)

    train, dev = d["train"], d["dev"]
    positive = d["y"][train].sum(0)
    weight = np.clip((len(train) - positive) / positive, 1, 25)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.as_tensor(
            weight, dtype=torch.float32, device=device
        )
    )

    all_rows = []
    all_summary = []
    history = []
    initial = None

    for arm in ARMS:
        print("\n=== ARM |", arm, "===")

        torch.manual_seed(SEED)
        if device.type == "mps":
            torch.mps.manual_seed(SEED)

        rng = np.random.default_rng(SEED + 1000)
        model = architecture()()

        # Verify identical starting parameters across all controls.
        if initial is None:
            initial = {
                k: v.detach().clone()
                for k, v in model.state_dict().items()
            }
        else:
            for k, v in model.state_dict().items():
                require(torch.equal(initial[k], v), "Initialization drift")

        model = model.to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=5e-4, weight_decay=.01
        )
        temporal = conditioned(d, arm)

        for epoch in range(1, EPOCHS + 1):
            model.train()
            start = time.monotonic()
            order = rng.permutation(train)
            total = 0.

            for k in range(0, len(order), BATCH):
                index = order[k:k+BATCH]
                m, t, pad = batch(d, temporal, index, device)
                y = torch.from_numpy(d["y"][index]).to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = model(m, t, pad, arm)
                loss = criterion(logits, y)

                require(torch.isfinite(loss).item(), "Nonfinite loss")

                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.,
                    error_if_nonfinite=True,
                )
                optimizer.step()
                total += loss.item() * len(index)

            seconds = time.monotonic() - start
            mean = total / len(train)
            history.append(dict(
                arm=arm, epoch=epoch, loss=mean, seconds=seconds
            ))
            print(
                f"{arm} epoch={epoch}/{EPOCHS} "
                f"loss={mean:.6f} seconds={seconds:.1f}",
                flush=True,
            )

        model.eval()
        values = []

        with torch.no_grad():
            for k in range(0, len(dev), BATCH):
                index = dev[k:k+BATCH]
                m, t, pad = batch(d, temporal, index, device)
                values.append(model(m, t, pad, arm).cpu().numpy())

        prediction = np.concatenate(values)

        torch.save({
            "state_dict": {
                k: v.detach().cpu()
                for k, v in model.state_dict().items()
            },
            "arm": arm,
            "seed": SEED,
            "codes": d["codes"].tolist(),
            "feature_names": d["names"],
            "positive_weight": weight.tolist(),
            "morphology_sha256": MORPH_HASH,
            "timing_sha256": TIMING_HASH,
        }, out / f"{arm}_seed42.pt")

        np.savez_compressed(
            out / f"{arm}_development.npz",
            ecg_id=d["ids"][dev],
            patient_id=d["patient"][dev],
            codes=d["codes"],
            target=d["y"][dev],
            logits=prediction,
        )

        rows, summary = metrics(d, prediction, arm)
        all_rows.append(rows)
        all_summary.append(summary)

        pd.concat(all_rows).to_csv(out / "statement_metrics.csv", index=False)
        pd.concat(all_summary).to_csv(out / "macro.csv", index=False)
        pd.DataFrame(history).to_csv(out / "training.csv", index=False)

        print(summary.round(6).to_string(index=False))
        print("SAVED |", arm)

        del model, optimizer, temporal
        if device.type == "mps":
            torch.mps.empty_cache()

    summary = pd.concat(all_summary, ignore_index=True)
    frame = pd.concat(all_rows, ignore_index=True)

    require(len(frame) == 355, "Incomplete statement results")

    print("\n=== U10-A2 | ALL MACRO RESULTS ===")
    print(summary.round(6).to_string(index=False))

    focus = [
        "1AVB", "IVCD", "LVH", "RVH", "LAO/LAE", "RAO/RAE",
        "AFIB", "AFLT", "PACE", "SARRH", "SBRAD", "STACH",
        "PVC", "PAC", "BIGU", "TRIGU", "SR",
    ]

    for metric in ("AUROC", "AP"):
        pivot = frame[frame.code.isin(focus)].pivot(
            index="code", columns="arm", values=metric
        )
        print(f"\n=== FOCUSED STATEMENTS | {metric} ===")
        print(pivot[list(ARMS)].round(5).to_string())

    print("PASS | Five arms and 71 unique statements")
    print("PASS | No threshold fitting")
    print("PASS | Frozen morphology inputs")
    print("PASS | No fold-9/10 evaluation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", required=True,
        choices=["check", "audit", "train"]
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.stage == "check":
        checks()
        load_data(True)
        print("PASS | U10-A2 preflight")
        return

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=False)
        if args.stage == "audit":
            audit(args.out)
        else:
            fit(args.out)
        print("DONE |", args.out)
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = RESULTS / f"u10a2_{args.stage}_v1" / timestamp

    print("RUN:", out, flush=True)

    record = run(
        ROOT,
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u10a2_unified",
            "--stage", args.stage,
            "--out", str(out),
        ],
        inputs=inputs(),
        outputs=[out],
        manifest_dir=RESULTS / "_provenance" / f"u10a2_{args.stage}",
        seeds=[SEED] if args.stage == "train" else [],
    )

    require(record["status"] == "completed", record["status"])


if __name__ == "__main__":
    main()
