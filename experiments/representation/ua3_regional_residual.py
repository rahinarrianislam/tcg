"""UA3: complementary observable geometry in frozen morphological SSL."""

import argparse
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from experiments.foundation_models import ssl_morphology as ssl
from experiments.optimization import g4f_diagnostic_screen as g
from reproducibility.provenance import run

ac = ssl.ac
DEVICE = ssl.DEVICE

ROOT = Path("results/ua3_regional_residual_v1")

CACHE = Path(
    'results/physiological_transformer/beat_features.npz'
)

G4 = Path(
    'results/diagnostic_geometry_screen/features'
)

CKPT = Path(
    'results/self_supervised_learning/C_ssl_seed42.pt'
)

BASES = g.e.SOURCE / "bases.npz"

SEED, EPOCHS, DRAWS = 42, 6, 2000


def cohort():
    with np.load(G4 / "cohort.npz", allow_pickle=False) as z:
        ids, patients, folds, y, e, offsets = (
            z[k] for k in (
                "ecg_id", "patient_id", "folds",
                "actual", "eligible", "offsets"
            )
        )

    offsets = offsets.astype(np.int64)

    train = np.flatnonzero(folds <= 7)
    stop = np.flatnonzero(folds == 8)

    assert len(ids) == len(np.unique(ids)) == 17082
    assert np.isin(folds, np.arange(1, 9)).all()
    assert (len(train), len(stop)) == (14953, 2129)

    assert not np.intersect1d(
        patients[train], patients[stop]
    ).size

    assert offsets[0] == 0
    assert offsets[-1] == 192709
    assert len(offsets) == len(ids) + 1

    assert np.all(
        (np.diff(offsets) > 0)
        & (np.diff(offsets) <= 33)
    )

    assert y.shape == e.shape == (len(ids), 5)
    assert np.isin(y[e], [0, 1]).all()

    y = np.where(e, y, 0).astype(np.float32)

    sample = np.random.default_rng(SEED).choice(
        train, 16, replace=False
    )

    return (
        ids, patients, y, e.astype(bool),
        offsets, train, stop, sample
    )


def extract_development(path, ids, offsets):
    # Stream the original encoding without loading the entire archive.
    with np.load(CACHE, allow_pickle=False) as z:
        source_ids = z["ecg_id"]
        source_off = z["offsets"].astype(np.int64)
        center, scale = z["center"], z["scale"]

    assert len(source_ids) == len(np.unique(source_ids)) == 19228
    assert source_off[0] == 0
    assert source_off[-1] == 217001
    assert len(source_off) == len(source_ids) + 1

    target = {int(eid): j for j, eid in enumerate(ids)}
    seen = set()

    arr = np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype=np.float32,
        shape=(int(offsets[-1]), 12, 40),
    )

    with zipfile.ZipFile(CACHE) as z:
        with z.open("features.npy") as stream:
            version = np.lib.format.read_magic(stream)

            reader = {
                (1, 0): np.lib.format.read_array_header_1_0,
                (2, 0): np.lib.format.read_array_header_2_0,
            }[version]

            shape, fortran, dtype = reader(stream)

            assert shape == (217001, 12, 40)
            assert not fortran
            assert dtype == np.dtype("float32")

            for i, eid in enumerate(source_ids):
                length = int(
                    source_off[i+1] - source_off[i]
                )

                assert 1 <= length <= 33

                size = length * 12 * 40 * dtype.itemsize
                raw = stream.read(size)

                assert len(raw) == size

                j = target.get(int(eid))

                # Retain only development recordings.
                if j is not None:
                    assert length == offsets[j+1] - offsets[j]

                    arr[offsets[j]:offsets[j+1]] = (
                        np.frombuffer(raw, dtype=dtype)
                        .reshape(length, 12, 40)
                    )

                    seen.add(j)

            assert stream.read(1) == b""

    assert len(seen) == len(ids)

    arr.flush()

    return arr, center, scale


def audit(ids, offsets, sample, original,
          old, regional, center, scale):

    (mu, sd), models = g.e.load()
    B, rmu, _, floor = models["regional_64"]

    # Independently reproduce both cached representations.
    for j in sample:
        eid = int(ids[j])
        a, b = offsets[j:j+2]

        x, base = ac.geo.read_tensor(
            g.a.archive(eid), eid
        )

        raw = ac.encode_beats(x, base)
        expected = np.clip(
            (raw-center)/scale, -10, 10
        )

        np.testing.assert_allclose(
            original[a:b], expected,
            atol=2e-6, rtol=2e-6,
        )

        x, base, lead, beats = g.g.read(eid)
        v = g.g.wave(x, base)

        control = (
            g.g.ac15(x, base, v)-mu[lead]
        )/sd[lead]

        projected = (
            v @ B / np.sqrt(g.g.L)-rmu[lead]
        )/floor[lead]

        for arr, values, dim in (
            (old, control, 40),
            (regional, projected, 64),
        ):
            expected = np.clip(
                values, -10, 10
            ).reshape(
                12, beats, dim
            ).transpose(1, 0, 2)

            np.testing.assert_allclose(
                arr[a:b], expected,
                atol=2e-6, rtol=2e-6,
            )

    print(
        "PASS | Original SSL and G4 encodings "
        "independently reproduced on 16 ECGs"
    )


class Residual(nn.Module):

    def __init__(self, base):
        super().__init__()

        self.base = base
        self.base.requires_grad_(False).eval()

        self.adapter = nn.Sequential(
            nn.Linear(64, ac.WIDTH),
            nn.GELU(),
            nn.Linear(ac.WIDTH, ac.WIDTH),
        )

        # Begin with exactly the original pretrained function.
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def forward(self, x, valid, aux):
        mask = valid[:, :, None, None]

        delta = self.adapter(
            torch.where(mask, aux, 0.0)
        )

        delta = torch.where(mask, delta, 0.0)

        # Add the residual before the existing temporal encoder.
        handle = self.base.physiology_encoder.register_forward_hook(
            lambda module, inputs, output: output + delta
        )

        try:
            return self.base(x, valid)

        finally:
            handle.remove()


def make_base():
    saved = torch.load(
        CKPT,
        map_location="cpu",
        weights_only=True,
    )

    assert saved["seed"] == SEED
    assert saved["strategy"] == "C_ssl"

    base = ac.HierarchicalTransformer(
        "H_physiological"
    )

    base.load_state_dict(
        saved["state_dict"], strict=True
    )

    return base.to(DEVICE).eval()


def smoke(model):
    x = torch.randn(
        2, 3, 12, 40, device=DEVICE
    )

    aux = torch.randn(
        2, 3, 12, 64, device=DEVICE
    )

    valid = torch.tensor(
        [[True, True, False], [True, True, True]],
        device=DEVICE,
    )

    with torch.no_grad():
        p, w = model.base(x, valid)
        q, s = model(x, valid, aux)

        torch.testing.assert_close(
            p, q, atol=1e-6, rtol=1e-6
        )

        torch.testing.assert_close(
            w, s, atol=1e-6, rtol=1e-6
        )

    model(x, valid, aux)[0].square().mean().backward()

    grad = model.adapter[-1].weight.grad

    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0

    assert all(
        p.grad is None
        for p in model.base.parameters()
    )

    model.zero_grad(set_to_none=True)

    # Verify padding isolation with a nonzero adapter.
    with torch.no_grad():
        model.adapter[-1].weight.fill_(0.01)

        q, s = model(x, valid, aux)

        changed = aux.clone()
        changed[~valid] = float("nan")

        r, t = model(x, valid, changed)

        torch.testing.assert_close(
            q, r, atol=1e-6, rtol=1e-6
        )

        torch.testing.assert_close(
            s, t, atol=1e-6, rtol=1e-6
        )

        model.adapter[-1].weight.zero_()

    print(
        "PASS | Frozen reproduction, residual gradient "
        "and padding isolation"
    )


def batch(original, aux, offsets, idx):
    x, valid = ac.batch_data(
        original, offsets, idx
    )

    if aux is None:
        return x, valid, None

    z, mask = g.batch(
        aux, offsets, idx,
        aux.shape[-1], torch, DEVICE,
    )

    assert z.shape[:3] == x.shape[:3]
    assert torch.equal(valid, mask)

    return x, valid, z


@torch.no_grad()
def infer(model, original, aux, offsets, idx):
    p = []

    for sub in ssl.batches(
        idx, False, np.random.default_rng(0)
    ):
        x, valid, z = batch(
            original, aux, offsets, sub
        )

        logits, _ = (
            model(x, valid)
            if z is None
            else model(x, valid, z)
        )

        p.append(logits.sigmoid().cpu().numpy())

    p = np.concatenate(p)

    assert p.shape == (len(idx), 5)
    assert np.isfinite(p).all()

    return p


def train(name, original, aux, offsets,
          train_idx, y, e, out):

    ssl.seed_all(SEED)

    base = make_base()
    model = Residual(base).to(DEVICE)

    smoke(model)

    optimizer = torch.optim.AdamW(
        model.adapter.parameters(), lr=1e-4
    )

    history = []

    for epoch in range(1, EPOCHS+1):
        start = time.perf_counter()

        model.base.eval()
        model.adapter.train()

        n = d = 0.0

        rng = np.random.default_rng(
            SEED+epoch*1000
        )

        for idx in ssl.batches(
            train_idx, True, rng
        ):
            x, valid, z = batch(
                original, aux, offsets, idx
            )

            target = torch.from_numpy(y[idx]).to(DEVICE)
            mask = torch.from_numpy(e[idx]).to(DEVICE)

            loss = (
                F.binary_cross_entropy_with_logits(
                    model(x, valid, z)[0],
                    target,
                    reduction="none",
                ) * mask
            ).sum()

            count = mask.sum()

            objective = loss/count.clamp_min(1)

            assert torch.isfinite(objective)

            optimizer.zero_grad(set_to_none=True)

            objective.backward()

            nn.utils.clip_grad_norm_(
                model.adapter.parameters(), 1.0
            )

            optimizer.step()

            n += loss.item()
            d += count.item()

        history.append({
            "epoch": epoch,
            "train": n/d,
        })

        print(
            f"{name} epoch={epoch}/{EPOCHS} "
            f"train={n/d:.6f} "
            f"minutes={(time.perf_counter()-start)/60:.2f}",
            flush=True,
        )

    # Verify every original backbone weight remained unchanged.
    saved = torch.load(
        CKPT, map_location="cpu", weights_only=True
    )

    for key, value in base.state_dict().items():
        torch.testing.assert_close(
            value.cpu(),
            saved["state_dict"][key],
            atol=0, rtol=0,
        )

    ssl.save_model(
        out / (name+".pt"),
        {
            "adapter": ssl.clone_state(model.adapter),
            "seed": SEED,
            "strategy": name,
            "epochs": EPOCHS,
        },
    )

    pd.DataFrame(history).to_csv(
        out / (name+"_history.csv"), index=False
    )

    return model


def statistics(y, e, patient, predictions, out):
    pairs = [
        ("ac15_residual", "frozen"),
        ("regional_residual", "frozen"),
        ("regional_residual", "ac15_residual"),
    ]

    endpoints = (
        "macro_AUROC", "macro_AP",
        "HYP_AUROC", "HYP_AP",
    )

    def contrasts(w):
        score = {
            k: g.rank_scores(y, e, p, w)
            for k, p in predictions.items()
        }

        return np.concatenate([
            score[a]-score[b]
            for a, b in pairs
        ], axis=1)

    point = contrasts(
        np.ones((1, len(y)))
    )[0]

    _, inverse = np.unique(
        patient, return_inverse=True
    )

    n = inverse.max()+1

    rng = np.random.default_rng(271226)
    draws = []

    for i in range(0, DRAWS, 64):
        w = rng.multinomial(
            n,
            np.full(n, 1/n),
            size=min(DRAWS-i, 64),
        )[:, inverse]

        draws.append(
            contrasts(w.astype(float))
        )

    draws = np.concatenate(draws)

    assert np.isfinite(draws).all()

    se = draws.std(0, ddof=1)
    active = se > 1e-12

    critical = (
        np.quantile(
            np.abs(
                (draws[:, active]-point[active])
                / se[active]
            ).max(1),
            .95,
        )
        if active.any() else 0.0
    )

    rows = []

    for i, (a, b) in enumerate(pairs):
        for j, endpoint in enumerate(endpoints):
            k = i*4+j

            rows.append([
                a, b, endpoint,
                point[k],
                point[k]-critical*se[k],
                point[k]+critical*se[k],
            ])

    frame = pd.DataFrame(rows, columns=[
        "candidate", "reference", "metric",
        "difference", "adjusted_lower",
        "adjusted_upper",
    ])

    frame.to_csv(
        out/"paired_statistics.csv", index=False
    )

    print(frame.round(6).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    (
        ids, patients, y, e, offsets,
        ti, si, sample
    ) = cohort()

    if args.out is None:
        out = Path("results/regional_residuals")
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Results already exist: {out}")

        inputs = [
            CACHE, CKPT, BASES,
            G4/"cohort.npz",
            G4/"AC15_40.npy",
            G4/"regional_64.npy",
            *[
                g.a.archive(int(ids[j]))
                for j in sample
            ],
        ]

        result = run(
            Path.cwd(),
            [
                sys.executable, "-B", "-u",
                "-m", __spec__.name,
                "--out", str(out),
            ],
            inputs,
            [out],
            "results/_provenance",
            seeds=[SEED, 271226],
        )

        if result["status"] != "completed":
            raise SystemExit(1)

        return

    out = args.out

    out.mkdir(
        parents=True, exist_ok=False
    )

    original, center, scale = extract_development(
        out/"original_40.npy", ids, offsets
    )

    old = np.load(
        G4/"AC15_40.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    regional = np.load(
        G4/"regional_64.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    assert old.shape == original.shape == (
        192709, 12, 40
    )

    assert regional.shape == (
        192709, 12, 64
    )

    audit(
        ids, offsets, sample, original,
        old, regional, center, scale,
    )

    print("=== UA3 | FROZEN SSL COMPLEMENTARITY ===")
    print("Device:", DEVICE)
    print("Seed:", SEED, "Epochs:", EPOCHS)

    base = make_base()

    pred = {
        "frozen": infer(
            base, original, None, offsets, si
        )
    }

    del base

    for name, aux in (
        ("ac15_residual", old),
        ("regional_residual", regional),
    ):
        model = train(
            name, original, aux, offsets,
            ti, y, e, out,
        )

        pred[name] = infer(
            model, original, aux, offsets, si
        )

        print(
            "SAVED |", name,
            "trainable parameters:",
            sum(
                p.numel()
                for p in model.adapter.parameters()
            ),
        )

        del model

        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    np.savez_compressed(
        out/"predictions.npz",
        ecg_id=ids[si],
        patient_id=patients[si],
        actual=y[si],
        eligible=e[si],
        classes=np.array(g.CLASSES),
        **pred,
    )

    rows = [
        r
        for name, p in pred.items()
        for r in g.metrics(y[si], e[si], p, name)
    ]

    frame = pd.DataFrame(
        rows,
        columns=[
            "variant", "class",
            "AUROC", "AP", "F1", "Brier",
        ],
    )

    frame.to_csv(
        out/"fold8_scores.csv", index=False
    )

    print("=== FOLD 8 | MACRO AND HYP ===")

    print(
        frame[
            frame["class"].isin(["MACRO", "HYP"])
        ].to_string(index=False)
    )

    print("=== PAIRED FOLD 8 INTERVALS ===")

    statistics(
        y[si], e[si], patients[si], pred, out
    )

    print(
        "PASS | Original weights unchanged; "
        "no fold 9/10 evaluation"
    )

    print("DONE |", out)


if __name__ == "__main__":
    main()
