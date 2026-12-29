"""Matched supervised screening of frozen observable TCG representations."""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, brier_score_loss,
)

from experiments.optimization import g4e_observable_confirmation as e
from reproducibility.provenance import run

g, a = e.g, e.a

ROOT = Path("results/g4f_diagnostic_screen_v1")
CONFIRM = Path(
    'results/observable_confirmation'
)
AUDIT = Path(
    "results/diagnostic_label_audit/recording_label_audit.csv"
)

NAMES = ("AC15_40", "pca_40", "regional_64", "pca_64")
CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

DIMS = {
    "AC15_40": 40,
    "pca_40": 40,
    "regional_64": 64,
    "pca_64": 64,
}

SEED, EPOCHS, BATCH, DRAWS = 42, 8, 32, 2000
N_BEATS = 192709


def cohort():
    r = pd.read_csv(
        CONFIRM/"reconstruction_confirmation.csv"
    ).set_index("variant")

    np.testing.assert_array_equal(
        r.loc[list(e.CANDIDATES), "lead_beats"], 67824
    )
    np.testing.assert_allclose(
        r.loc[list(e.CANDIDATES), "within5"],
        [.936070, .972738, .994368],
        atol=1e-6, rtol=0,
    )

    s = pd.read_csv(CONFIRM/"stability_confirmation.csv")

    assert len(s) == 6
    assert (s.witnesses == 20769).all()
    assert (s.upper < 0).all()

    m = pd.read_csv(a.META)
    m = m[
        m.split.isin(["train", "validation"])
    ].sort_values("ecg_id")

    assert len(m) == 19228
    assert m.ecg_id.is_unique

    m = m[
        m.strat_fold.between(1, 8)
    ].reset_index(drop=True)

    db = pd.read_csv(
        a.DB, usecols=["ecg_id", "patient_id", "strat_fold"]
    ).set_index("ecg_id")

    assert db.index.is_unique
    assert db.groupby("patient_id").strat_fold.nunique().max() == 1

    np.testing.assert_array_equal(
        m[["patient_id", "strat_fold"]],
        db.loc[m.ecg_id, ["patient_id", "strat_fold"]],
    )

    assert (m.strat_fold <= 7).sum() == 14953
    assert (m.strat_fold == 8).sum() == 2129

    assert not (
        set(m.loc[m.strat_fold <= 7, "patient_id"])
        & set(m.loc[m.strat_fold == 8, "patient_id"])
    )

    lab = pd.read_csv(
        AUDIT, keep_default_na=False
    ).set_index("ecg_id")

    assert lab.index.is_unique
    lab = lab.loc[m.ecg_id]

    for k in ("patient_id", "strat_fold", "label"):
        np.testing.assert_array_equal(m[k], lab[k])

    def membership(series):
        p = [
            set(v.split("|")) if v else set()
            for v in series
        ]
        assert all(v.issubset(CLASSES) for v in p)

        return np.array([
            [k in v for k in CLASSES] for v in p
        ], bool)

    y = membership(lab.positive)
    doc = membership(lab.documented)
    known = lab.maximum_likelihood.to_numpy() > 0

    np.testing.assert_array_equal(y.any(1), known)
    assert not (y & ~doc).any()

    eligible = known[:, None] & (y | ~doc)

    return (
        m.ecg_id.to_numpy(dtype=int),
        m.patient_id.to_numpy(),
        m.strat_fold.to_numpy(dtype=int),
        y.astype(np.float32),
        eligible,
    )


def prepare(out):
    ids, patients, folds, y, eligible = cohort()
    old, models = e.load()

    B40, mu40, _, sf40 = models["pca_40"]
    B64, mu64, _, sf64 = models["pca_64"]

    np.testing.assert_allclose(B40, B64[:, :40], atol=1e-12)
    np.testing.assert_allclose(mu40, mu64[:, :40], atol=1e-8)
    np.testing.assert_allclose(sf40, sf64[:, :40], atol=1e-8)

    out.mkdir(parents=True, exist_ok=False)

    keys = ("AC15_40", "regional_64", "pca_64")

    # Memory-mapped storage; shape elements are native Python integers.
    arrays = {
        name: np.lib.format.open_memmap(
            out/(name+".npy"),
            mode="w+",
            dtype=np.float32,
            shape=(int(N_BEATS), 12, int(DIMS[name])),
        )
        for name in keys
    }

    offsets = [0]
    clipped = {name: 0 for name in keys}

    for k, eid in enumerate(ids, 1):
        x, base, lead, beats = g.read(eid)
        assert 1 <= beats <= 33

        v = g.wave(x, base)
        f = g.ac15(x, base, v)

        center, scale = old
        features = {
            "AC15_40": (f-center[lead])/scale[lead]
        }

        for name in keys[1:]:
            B, center, _, floor = models[name]

            features[name] = (
                v @ B/np.sqrt(g.L)-center[lead]
            )/floor[lead]

        start = offsets[-1]
        stop = start+int(beats)

        assert stop <= N_BEATS

        for name, values in features.items():
            assert np.isfinite(values).all()

            clipped[name] += int((abs(values) > 10).sum())

            arrays[name][start:stop] = np.clip(
                values, -10, 10
            ).reshape(
                12, beats, DIMS[name]
            ).transpose(1, 0, 2)

        offsets.append(stop)

        if k % 1000 == 0 or k == len(ids):
            print("Prepared", k, "/", len(ids), flush=True)

    assert offsets[-1] == N_BEATS

    for name, arr in arrays.items():
        arr.flush()
        print(name, "clipped_fraction", clipped[name]/arr.size)

    del arrays

    np.savez_compressed(
        out/"cohort.npz",
        ecg_id=ids,
        patient_id=patients,
        folds=folds,
        actual=y,
        eligible=eligible,
        offsets=np.asarray(offsets, dtype=np.int64),
    )

    print(
        "PASS | Frozen bases, matched labels, dynamic beat offsets; "
        "no fold 9/10 model inputs"
    )
    print("DONE |", out)


def batch(features, offsets, idx, dim, torch, device):
    lengths = offsets[idx+1]-offsets[idx]
    t = int(lengths.max())

    # Pad beats to the batch maximum and features to a shared width
    x = np.zeros((len(idx), t, 12, 64), np.float32)

    for j, i in enumerate(idx):
        x[j, :lengths[j], :, :dim] = features[
            offsets[i]:offsets[i+1], :, :dim
        ]

    # Mark real beats using each ECG's length
    valid = np.arange(t)[None, :] < lengths[:, None]

    return (
        torch.from_numpy(x).to(device),
        torch.from_numpy(valid).to(device),
    )


def make_model(torch):
    nn = torch.nn
    W = 48

    def layer():
        return nn.TransformerEncoderLayer(
            W, 4, 3*W, .15,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    class Model(nn.Module):
        def __init__(self):
            super().__init__()

            self.embed = nn.Sequential(
                nn.Linear(64, W),
                nn.GELU(),
                nn.LayerNorm(W),
            )

            self.position = nn.Parameter(
                torch.randn(1, 33, W)*.02
            )
            self.lead_id = nn.Parameter(
                torch.randn(1, 12, W)*.02
            )

            self.temporal = layer()
            self.pool = nn.Linear(W, 1)
            self.spatial = layer()
            self.norm = nn.LayerNorm(W)

            self.queries = nn.Parameter(
                torch.randn(1, 5, W)*.02
            )
            self.query = nn.MultiheadAttention(
                W, 4, dropout=.15, batch_first=True
            )
            self.query_norm = nn.LayerNorm(W)

            self.heads = nn.ModuleList([
                nn.Linear(W, 1) for _ in CLASSES
            ])

        def forward(self, x, valid):
            n, t, l, _ = x.shape

            h = self.embed(x).permute(
                0, 2, 1, 3
            ).reshape(n*l, t, W)

            mask = valid[:, None, :].expand(
                n, l, t
            ).reshape(n*l, t)

            h = self.temporal(
                h+self.position[:, :t],
                src_key_padding_mask=~mask,
            )

            weights = self.pool(h).squeeze(-1).masked_fill(
                ~mask, -1e9
            ).softmax(1)

            h = (
                h*weights.unsqueeze(-1)
            ).sum(1).reshape(n, l, W)

            h = self.norm(self.spatial(h+self.lead_id))

            q = self.queries.expand(n, -1, -1)
            z, _ = self.query(q, h, h, need_weights=True)
            z = self.query_norm(z+q)

            return torch.cat([
                head(z[:, i])
                for i, head in enumerate(self.heads)
            ], dim=1)

    return Model()


def smoke(torch, device):
    model = make_model(torch).to(device)

    x = torch.randn(2, 5, 12, 64, device=device)
    valid = torch.ones((2, 5), dtype=torch.bool, device=device)
    valid[1, 3:] = False

    model.eval()

    with torch.no_grad():
        p = model(x, valid)
        x[1, 3:] = 50
        q = model(x, valid)

        torch.testing.assert_close(
            p, q, atol=2e-5, rtol=2e-5
        )

    model.train()
    model(x, valid).square().mean().backward()

    assert all(
        p.grad is not None
        and torch.isfinite(p.grad).all().item()
        for p in model.parameters()
    )

    print("PASS | Matched Transformer padding isolation, forward and backward")


def train(
    torch, device, features, offsets, dim,
    y, eligible, train_idx, test_idx, name, out,
):
    torch.manual_seed(SEED)

    if device.type == "mps":
        torch.mps.manual_seed(SEED)

    rng = np.random.default_rng(SEED)

    model = make_model(torch).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=.0005,
        weight_decay=.001,
    )

    history = []

    for epoch in range(1, EPOCHS+1):
        start = time.perf_counter()
        model.train()

        order = rng.permutation(train_idx)
        total, den = 0., 0.

        for pos in range(0, len(order), BATCH):
            idx = order[pos:pos+BATCH]

            xb, valid = batch(
                features, offsets, idx, dim, torch, device
            )

            labels = torch.as_tensor(y[idx], device=device)

            mask = torch.as_tensor(
                eligible[idx],
                dtype=torch.float32,
                device=device,
            )

            optimizer.zero_grad(set_to_none=True)

            logits = model(xb, valid)

            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, labels, reduction="none"
            )

            # Exclude ineligible diagnoses from the training loss
            num = (loss*mask).sum()
            count = mask.sum()

            (num/count.clamp_min(1)).backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.,
                error_if_nonfinite=True,
            )

            optimizer.step()

            total += num.detach().item()
            den += count.item()

        assert np.isfinite(total/den)

        mins = (time.perf_counter()-start)/60

        print(
            f"{name} epoch={epoch}/{EPOCHS} "
            f"train={total/den:.6f} minutes={mins:.2f}",
            flush=True,
        )

        history.append([epoch, total/den, mins])

    model.eval()
    pred = []

    with torch.inference_mode():
        for pos in range(0, len(test_idx), BATCH):
            idx = test_idx[pos:pos+BATCH]

            xb, valid = batch(
                features, offsets, idx, dim, torch, device
            )

            pred.append(
                model(xb, valid).sigmoid().cpu().numpy()
            )

    probabilities = np.concatenate(pred)

    assert probabilities.shape == (len(test_idx), 5)
    assert np.isfinite(probabilities).all()

    torch.save({
        "state_dict": {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
        },
        "variant": name,
        "input_dim": dim,
        "seed": SEED,
        "epochs": EPOCHS,
    }, out/(name+".pt"))

    pd.DataFrame(history, columns=[
        "epoch", "train_loss", "minutes",
    ]).to_csv(out/(name+"_history.csv"), index=False)

    return probabilities, sum(
        p.numel() for p in model.parameters()
    )


def metrics(y, eligible, p, name):
    rows = []

    for j, label in enumerate(CLASSES):
        keep = eligible[:, j]
        t, score = y[keep, j], p[keep, j]

        rows.append([
            name, label,
            roc_auc_score(t, score),
            average_precision_score(t, score),
            f1_score(t, score >= .5, zero_division=0),
            brier_score_loss(t, score),
        ])

    rows.append([
        name, "MACRO",
        *np.array([r[2:] for r in rows]).mean(0),
    ])

    return rows


def rank_scores(y, eligible, p, weights):
    result = []

    for j in range(5):
        keep = eligible[:, j]

        target, score = y[keep, j], p[keep, j]
        order = np.argsort(-score, kind="stable")

        target, score = target[order], score[order]
        w = weights[:, keep][:, order]

        # Group tied scores before accumulating weighted class counts
        starts = np.r_[
            0, np.flatnonzero(score[1:] != score[:-1])+1
        ]

        pos = np.add.reduceat(w*target, starts, axis=1)
        neg = np.add.reduceat(w*(1-target), starts, axis=1)

        cp, cn = np.cumsum(pos, 1), np.cumsum(neg, 1)
        P, N = cp[:, -1], cn[:, -1]

        auc = (
            pos*(N[:, None]-cn+.5*neg)
        ).sum(1)/(P*N)

        pr = np.divide(
            cp, cp+cn,
            out=np.zeros_like(cp),
            where=(cp+cn) > 0,
        )

        ap = (pos*pr).sum(1)/P

        result.append(np.stack([auc, ap], axis=1))

    result = np.stack(result, axis=1)

    return np.concatenate([
        result.mean(1), result[:, 1]
    ], axis=1)


def statistics(y, eligible, patients, pred, out):
    names = [n for n in NAMES if n != "AC15_40"]

    _, inverse = np.unique(patients, return_inverse=True)
    n = inverse.max()+1

    one = np.ones((1, len(y)))
    points = {}

    for name, p in pred.items():
        points[name] = rank_scores(y, eligible, p, one)[0]

        frame = pd.DataFrame(
            metrics(y, eligible, p, name),
            columns=["variant", "class", "AUROC", "AP", "F1", "Brier"],
        ).set_index("class")

        np.testing.assert_allclose(
            points[name],
            frame.loc[
                ["MACRO", "HYP"], ["AUROC", "AP"]
            ].to_numpy().ravel(),
            atol=1e-10,
        )

    point = np.concatenate([
        points[name]-points["AC15_40"] for name in names
    ])

    rng = np.random.default_rng(SEED+1)
    draws = []

    for start in range(0, DRAWS, 64):
        weight = rng.multinomial(
            n, np.full(n, 1/n),
            size=min(64, DRAWS-start),
        )[:, inverse].astype(float)

        ref = rank_scores(
            y, eligible, pred["AC15_40"], weight
        )

        draws.append(np.concatenate([
            rank_scores(y, eligible, pred[name], weight)-ref
            for name in names
        ], axis=1))

    draws = np.concatenate(draws)
    assert np.isfinite(draws).all()

    se = draws.std(0, ddof=1)
    active = se > 1e-12

    critical = np.quantile(
        abs(
            (draws[:, active]-point[active])/se[active]
        ).max(1), .95
    ) if active.any() else 0.

    table = pd.DataFrame([
        [
            name, label, point[4*i+j],
            point[4*i+j]-critical*se[4*i+j],
            point[4*i+j]+critical*se[4*i+j],
        ]
        for i, name in enumerate(names)
        for j, label in enumerate((
            "macro_AUROC", "macro_AP",
            "HYP_AUROC", "HYP_AP",
        ))
    ], columns=[
        "variant", "metric", "difference",
        "adjusted_lower", "adjusted_upper",
    ])

    table.to_csv(out/"paired_screen_statistics.csv", index=False)
    np.savez_compressed(out/"bootstrap.npz", draws=draws)

    print("=== FOLD 8 | PAIRED PATIENT INTERVALS VS MATCHED AC15 ===")
    print(table.round(6).to_string(index=False))


def screen(cache, out):
    import torch

    torch.set_num_threads(1)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("Device:", device, "Seed:", SEED, "Epochs:", EPOCHS)

    smoke(torch, device)

    ids, patients, folds, y, eligible = cohort()

    with np.load(cache/"cohort.npz", allow_pickle=False) as z:
        for name, v in [
            ("ecg_id", ids),
            ("patient_id", patients),
            ("folds", folds),
            ("actual", y),
            ("eligible", eligible),
        ]:
            np.testing.assert_array_equal(z[name], v)

        offsets = z["offsets"]

    assert len(offsets) == len(ids)+1
    assert offsets[-1] == N_BEATS
    assert (np.diff(offsets) > 0).all()

    out.mkdir(parents=True, exist_ok=False)

    train_idx = np.flatnonzero(folds <= 7)
    test_idx = np.flatnonzero(folds == 8)

    pred, rows, counts = {}, [], []

    for name in NAMES:
        path = cache/(
            ("pca_64" if name == "pca_40" else name)+".npy"
        )

        features = np.load(path, mmap_mode="r", allow_pickle=False)

        assert features.shape == (
            N_BEATS, 12,
            64 if name == "pca_40" else DIMS[name],
        )

        p, count = train(
            torch, device, features, offsets, DIMS[name],
            y, eligible, train_idx, test_idx, name, out,
        )

        pred[name] = p
        counts.append(count)

        rows.extend(metrics(
            y[test_idx], eligible[test_idx], p, name
        ))

        del features

        if device.type == "mps":
            torch.mps.empty_cache()

    assert len(set(counts)) == 1

    print("PASS | Matched model parameter count:", counts[0])

    frame = pd.DataFrame(rows, columns=[
        "variant", "class", "AUROC", "AP", "F1", "Brier",
    ])

    frame.to_csv(out/"fold8_scores.csv", index=False)

    np.savez_compressed(
        out/"predictions.npz",
        ecg_id=ids[test_idx],
        patient_id=patients[test_idx],
        actual=y[test_idx],
        eligible=eligible[test_idx],
        classes=CLASSES,
        **pred,
    )

    print("=== FOLD 8 | DIAGNOSTIC SCREEN ===")
    print(frame[
        frame["class"].isin(["MACRO", "HYP"])
    ].round(6).to_string(index=False))

    statistics(
        y[test_idx], eligible[test_idx],
        patients[test_idx], pred, out,
    )

    print("DONE |", out)


def launch():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=["all", "prepare", "screen"],
        default="all",
    )
    parser.add_argument("--cache", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "results/reproduction/diagnostic_geometry_screen"
        ),
    )

    args = parser.parse_args()

    out = args.out

    if out.is_symlink():
        raise ValueError(f"Historical output alias: {out}")

    stages = {
        "all": ("features", "screen"),
        "prepare": ("features",),
        "screen": ("screen",),
    }

    for stage in stages[args.stage]:
        target = out / stage

        if target.exists() or target.is_symlink():
            raise FileExistsError(target)

    out.mkdir(parents=True, exist_ok=True)

    common = [
        e.SOURCE/"bases.npz",
        CONFIRM/"reconstruction_confirmation.csv",
        CONFIRM/"stability_confirmation.csv",
        a.META, a.DB, AUDIT,
    ]

    ids, *_ = cohort()
    cache = args.cache

    if args.stage in ("all", "prepare"):
        cache = out/"features"

        record = run(
            root=Path.cwd(),
            command=[
                sys.executable, "-B", "-u",
                "-m", __spec__.name,
                "_prepare", str(cache),
            ],
            inputs=[*common, *map(a.archive, ids)],
            outputs=[cache],
            manifest_dir="results/_provenance",
            seeds=[],
        )

        if record["status"] != "completed":
            raise SystemExit(1)

    if args.stage in ("all", "screen"):
        if cache is None:
            parser.error("--cache is required for the screen stage")

        target = out/"screen"

        record = run(
            root=Path.cwd(),
            command=[
                sys.executable, "-B", "-u",
                "-m", __spec__.name,
                "_screen", str(cache), str(target),
            ],
            inputs=[*common, cache],
            outputs=[target],
            manifest_dir="results/_provenance",
            seeds=[SEED, SEED+1],
        )

        if record["status"] != "completed":
            raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_prepare":
        prepare(Path(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "_screen":
        screen(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        launch()
