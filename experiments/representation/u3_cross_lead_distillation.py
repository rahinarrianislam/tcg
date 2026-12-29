"""U3: reduced-lead adaptation with full-view teacher distillation."""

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

from experiments.representation import variable_lead_ssl as u2
from experiments.representation import ua3_regional_residual as ua3
from reproducibility.provenance import run

ssl, ac, DEVICE = u2.ssl, u2.ac, u2.DEVICE
g = ua3.g

ROOT = Path("results/u3_cross_lead_distillation_v1")

SOURCE = Path(
    'results/regional_residuals/original_40.npy'
)

COHORT = ua3.G4 / "cohort.npz"
CKPT = u2.SOURCE / "C_ssl_seed42.pt"

CONFIGS = u2.CONFIGS
NAMES = tuple(CONFIGS)

PARTIAL = tuple(
    CONFIGS[n] for n in NAMES if n != "all12"
)

SEED, EPOCHS, DRAWS = 42, 6, 2000
LR, TEMP, ALPHA = 3e-4, 2., .5


class Adapter(nn.Module):

    def __init__(self):
        super().__init__()

        self.base = (
            u2.load_frozen(SEED)
            .requires_grad_(False)
            .eval()
        )

        self.adapter = nn.Sequential(
            nn.Linear(64, ac.WIDTH),
            nn.GELU(),
            nn.Linear(ac.WIDTH, ac.WIDTH),
        ).to(DEVICE)

        # Start with a zero residual so the adapter initially preserves predictions
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def forward(self, x, valid, leads):

        # Preserve the original full-lead diagnostic function.
        if leads == u2.ALL:
            return self.base(x, valid, leads)

        k = torch.tensor(
            leads, device=x.device, dtype=torch.long
        )

        selected = x.index_select(2, k)

        b, t, l, _ = selected.shape

        eye = torch.eye(
            12, device=x.device, dtype=x.dtype
        )

        # Identify each observed lead with its own one-hot vector
        identity = eye.index_select(
            0, k
        )[None, None].expand(b, t, l, 12)

        # Broadcast the same lead availability mask to every beat and lead
        available = eye.index_select(
            0, k
        ).sum(0).view(
            1, 1, 1, 12
        ).expand(b, t, l, 12)

        # Condition the residual on morphology and lead availability.
        z = torch.cat(
            [selected, identity, available], -1
        )

        mask = valid[:, :, None, None]

        delta = self.adapter(
            torch.where(mask, z, 0.)
        )

        # Suppress adapter bias on padded beats
        delta = torch.where(mask, delta, 0.)

        # Add the residual at the physiology encoder output for this forward pass
        hook = self.base.physiology_encoder.register_forward_hook(
            lambda m, a, h: h + delta
        )

        try:
            return self.base(x, valid, leads)

        finally:
            hook.remove()


def smoke(model):

    x = torch.randn(
        2, 3, 12, 40, device=DEVICE
    )

    valid = torch.tensor(
        [[True, True, False], [True, True, True]],
        device=DEVICE,
    )

    with torch.no_grad():
        for leads in CONFIGS.values():
            p, a = model.base(x, valid, leads)
            q, b = model(x, valid, leads)

            torch.testing.assert_close(
                p, q, atol=1e-6, rtol=1e-6
            )

            torch.testing.assert_close(
                a, b, atol=1e-6, rtol=1e-6
            )

    model(
        x, valid, (0,)
    )[0].square().mean().backward()

    grad = model.adapter[-1].weight.grad

    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0

    assert all(
        p.grad is None
        for p in model.base.parameters()
    )

    model.zero_grad(set_to_none=True)

    with torch.no_grad():
        model.adapter[-1].weight.fill_(.01)

        q, b = model(x, valid, (0,))

        changed = x.clone()
        changed[:, :, 1:, :] = float("nan")

        r, c = model(changed, valid, (0,))

        torch.testing.assert_close(
            q, r, atol=1e-6, rtol=1e-6
        )

        torch.testing.assert_close(
            b, c, atol=1e-6, rtol=1e-6
        )

        assert (b[..., 1:] == 0).all()

        padded = x.masked_fill(
            ~valid[:, :, None, None], 1234.
        )

        r, c = model(padded, valid, (0,))

        torch.testing.assert_close(
            q, r, atol=1e-5, rtol=1e-5
        )

        p, a = model.base(x, valid, u2.ALL)
        q, b = model(x, valid, u2.ALL)

        torch.testing.assert_close(
            p, q, atol=1e-6, rtol=1e-6
        )

        torch.testing.assert_close(
            a, b, atol=1e-6, rtol=1e-6
        )

        model.adapter[-1].weight.zero_()

    print(
        "PASS | Zero residual, missing-lead and padding "
        "isolation, full-lead bypass"
    )


@torch.no_grad()
def teacher_logits(model, x, offsets, train):

    model.eval()

    target = np.zeros(
        (len(offsets)-1, 5), np.float32
    )

    for idx in ssl.batches(
        train, False, np.random.default_rng(0)
    ):
        z, valid = ac.batch_data(
            x, offsets, idx
        )

        # Store full-lead teacher logits at the original training indices
        target[idx] = model(
            z, valid, u2.ALL
        )[0].cpu().numpy()

    assert np.isfinite(target[train]).all()

    return target


@torch.no_grad()
def infer(model, x, offsets, stop):

    result = [[] for _ in NAMES]

    for idx in ssl.batches(
        stop, False, np.random.default_rng(0)
    ):
        z, valid = ac.batch_data(
            x, offsets, idx
        )

        for j, leads in enumerate(CONFIGS.values()):
            p, _ = model(z, valid, leads)

            result[j].append(
                p.sigmoid().cpu().numpy()
            )

    p = np.stack([
        np.concatenate(a) for a in result
    ])

    assert p.shape == (len(NAMES), len(stop), 5)
    assert np.isfinite(p).all()

    return p


def train_model(
    name, x, offsets, train,
    y, e, teacher, out
):

    ssl.seed_all(SEED)

    model = Adapter()

    smoke(model)

    opt = torch.optim.AdamW(
        model.adapter.parameters(), lr=LR
    )

    history = []

    for ep in range(1, EPOCHS+1):

        start = time.perf_counter()

        model.base.eval()
        model.adapter.train()

        rng = np.random.default_rng(
            SEED+ep*1000
        )

        # Sample lead sets independently of the batch shuffle
        lead_rng = np.random.default_rng(
            SEED+ep*2000
        )

        label_sum = distill_sum = count = 0.
        tally = np.zeros(len(PARTIAL), int)

        for idx in ssl.batches(train, True, rng):

            j = int(
                lead_rng.integers(len(PARTIAL))
            )

            tally[j] += len(idx)

            z, v = ac.batch_data(
                x, offsets, idx
            )

            target = torch.from_numpy(
                y[idx]
            ).to(DEVICE)

            mask = torch.from_numpy(
                e[idx]
            ).to(DEVICE)

            logits, _ = model(
                z, v, PARTIAL[j]
            )

            # Convert teacher logits to class probabilities at the distillation temperature
            soft = (
                torch.from_numpy(teacher[idx])
                .to(DEVICE)
                .div(TEMP)
                .sigmoid()
            )

            den = mask.sum().clamp_min(1)

            bce = (
                F.binary_cross_entropy_with_logits(
                    logits, target, reduction="none"
                ) * mask
            ).sum()/den

            # Scale by temperature squared to compensate for smaller gradients
            kd = (
                F.binary_cross_entropy_with_logits(
                    logits/TEMP, soft, reduction="none"
                ) * mask
            ).sum()/den * TEMP**2

            loss = (
                bce if name == "supervised"
                else (1-ALPHA)*bce + ALPHA*kd
            )

            assert torch.isfinite(loss)

            opt.zero_grad(set_to_none=True)

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.adapter.parameters(), 1.
            )

            opt.step()

            d = den.item()

            label_sum += bce.item()*d
            distill_sum += kd.item()*d
            count += d

        history.append(dict(
            epoch=ep,
            bce=label_sum/count,
            kd=distill_sum/count,
            exposures=tally.tolist(),
        ))

        print(
            f"{name} epoch={ep}/{EPOCHS} "
            f"bce={label_sum/count:.6f} "
            f"kd={distill_sum/count:.6f} "
            f"minutes={(time.perf_counter()-start)/60:.2f}",
            flush=True,
        )

    # Independently verify that the entire backbone is unchanged.
    checkpoint = torch.load(
        CKPT, map_location="cpu", weights_only=True
    )["state_dict"]

    for k, v in model.base.state_dict().items():
        torch.testing.assert_close(
            v.cpu(), checkpoint[k],
            atol=0, rtol=0,
        )

    ssl.save_model(
        out/f"{name}.pt",
        dict(
            adapter=ssl.clone_state(model.adapter),
            seed=SEED,
            epochs=EPOCHS,
            strategy=name,
            configs=NAMES,
            temperature=TEMP,
            alpha=ALPHA,
        ),
    )

    pd.DataFrame(history).to_csv(
        out/f"{name}_history.csv", index=False
    )

    return model


def stats(y, e, pid, pred, out):

    # Primary screening endpoints: single-lead macro AP and HYP AP.
    pairs = [
        ("supervised", "frozen"),
        ("distilled", "frozen"),
        ("distilled", "supervised"),
    ]

    indices = [
        NAMES.index(n) for n in ("I", "II")
    ]

    def contrasts(w):

        score = {
            n: np.stack([
                g.rank_scores(
                    y, e, p[j], w
                )[:, [1, 3]]
                for j in indices
            ], axis=1)
            for n, p in pred.items()
        }

        return np.concatenate([
            (score[a]-score[b]).reshape(len(w), 4)
            for a, b in pairs
        ], axis=1)

    point = contrasts(
        np.ones((1, len(y)))
    )[0]

    _, inv = np.unique(
        pid, return_inverse=True
    )

    n = inv.max()+1

    rng = np.random.default_rng(271227)
    draws = []

    for i in range(0, DRAWS, 64):

        w = rng.multinomial(
            n,
            np.full(n, 1/n),
            size=min(DRAWS-i, 64),
        )[:, inv]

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
        if active.any() else 0.
    )

    rows = []

    for i, (a, b) in enumerate(pairs):
        for j, lead in enumerate(("I", "II")):
            for k, metric in enumerate(
                ("macro_AP", "HYP_AP")
            ):
                l = 4*i+2*j+k

                rows.append([
                    a, b, lead, metric,
                    point[l],
                    point[l]-critical*se[l],
                    point[l]+critical*se[l],
                ])

    frame = pd.DataFrame(rows, columns=[
        "candidate", "reference", "lead",
        "metric", "difference",
        "adjusted_lower", "adjusted_upper",
    ])

    frame.to_csv(
        out/"paired_statistics.csv", index=False
    )

    print(frame.round(6).to_string(index=False))


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out is None:

        out = Path("results/cross_lead_distillation")
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Results already exist: {out}")

        status = run(
            Path.cwd(),
            [
                sys.executable, "-B", "-u",
                "-m", __spec__.name,
                "--out", str(out),
            ],
            [SOURCE, COHORT, CKPT],
            [out],
            "results/_provenance",
            seeds=[SEED, 271227],
        )

        if status["status"] != "completed":
            raise SystemExit(1)

        return

    out = args.out

    out.mkdir(
        parents=True, exist_ok=False
    )

    ids, pid, y, e, offsets, ti, si, _ = ua3.cohort()

    x = np.load(
        SOURCE, mmap_mode="r", allow_pickle=False
    )

    assert x.shape == (192709, 12, 40)
    assert x.dtype == np.float32

    print("=== U3 | FULL-VIEW TO REDUCED-LEAD DISTILLATION ===")
    print("Device:", DEVICE)
    print("Seed:", SEED, "Epochs:", EPOCHS)

    base = u2.load_frozen(SEED).eval()

    # Teacher targets are generated exclusively for folds 1–7.
    teacher = teacher_logits(
        base, x, offsets, ti
    )

    pred = {
        "frozen": infer(base, x, offsets, si)
    }

    del base

    for name in ("supervised", "distilled"):

        model = train_model(
            name, x, offsets, ti,
            y, e, teacher, out,
        )

        pred[name] = infer(
            model, x, offsets, si
        )

        np.testing.assert_allclose(
            pred[name][0],
            pred["frozen"][0],
            atol=1e-6, rtol=1e-6,
        )

        print(
            "PASS | Full-lead predictions unchanged",
            name,
        )

        del model

        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    np.savez_compressed(
        out/"fold8_predictions.npz",
        ecg_id=ids[si],
        patient_id=pid[si],
        actual=y[si],
        eligible=e[si],
        classes=np.array(g.CLASSES),
        configs=np.array(NAMES),
        **pred,
    )

    rows = []

    for name, p in pred.items():
        for j, config in enumerate(NAMES):
            rows.extend([
                [config, *r]
                for r in g.metrics(
                    y[si], e[si], p[j], name
                )
            ])

    frame = pd.DataFrame(rows, columns=[
        "config", "variant", "class",
        "AUROC", "AP", "F1", "Brier",
    ])

    frame.to_csv(
        out/"fold8_scores.csv", index=False
    )

    print("=== FOLD 8 | HYP AND MACRO ===")

    print(
        frame[
            frame["class"].isin(["MACRO", "HYP"])
        ].to_string(index=False)
    )

    print("=== LOCKED SINGLE-LEAD AP CONTRASTS ===")

    stats(
        y[si], e[si], pid[si], pred, out
    )

    print("PASS | Fold 9/10 and Georgia not evaluated")
    print("DONE |", out)


if __name__ == "__main__":
    main()
