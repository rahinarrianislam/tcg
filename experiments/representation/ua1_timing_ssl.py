"""UA1-B: compare real inter-beat timing with matched nominal timing."""

import argparse
import fcntl
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from experiments.representation import variable_lead_ssl as u2

ssl, ac, DEVICE = u2.ssl, u2.ac, u2.DEVICE

ROOT = Path("results/ua1_timing_ssl_v1")
TIMING = Path(
    'results/physiological_timing/timing_features.npz'
)

EPOCHS, LR = 6, 0.001


class TimingSSL(nn.Module):
    """Inject a zero-initialized residual before temporal attention."""

    def __init__(self, seed):
        super().__init__()

        self.base = u2.load_frozen(seed).eval()
        self.base.requires_grad_(False)

        self.project = nn.Linear(5, ac.WIDTH, bias=False).to(DEVICE)
        nn.init.zeros_(self.project.weight)

    def forward(self, x, valid, timing):
        b, t, l, _ = x.shape

        assert timing.shape == (b, t, 5)

        delta = self.project(
            timing.masked_fill(~valid[..., None], 0)
        )

        delta = delta[:, None].expand(b, l, t, ac.WIDTH)
        delta = delta.reshape(b * l, t, ac.WIDTH)

        def inject(module, args):
            return (args[0] + delta, *args[1:])

        handle = self.base.temporal_attention.register_forward_pre_hook(
            inject
        )

        try:
            return self.base(x, valid)
        finally:
            handle.remove()


def batch(features, offsets, timing, idx):
    x, mask = ac.batch_data(features, offsets, idx)

    z = np.zeros((len(idx), x.shape[1], 5), dtype=np.float32)

    for j, i in enumerate(idx):
        start, end = offsets[i:i+2]
        z[j, :end-start] = timing[start:end]

    return x, mask, torch.from_numpy(z).to(DEVICE)


def run_epoch(
    model, features, offsets, timing, idx, y, e,
    optimizer=None, seed=0,
):
    # Disable dropout while retaining adapter gradients.
    model.eval()

    train = optimizer is not None
    num = den = 0.0
    predictions = []

    with torch.set_grad_enabled(train):
        for ii in ssl.batches(
            idx, train, np.random.default_rng(seed)
        ):
            x, mask, z = batch(features, offsets, timing, ii)

            logits, _ = model(x, mask, z)

            target = torch.from_numpy(y[ii]).to(DEVICE)
            eligible = torch.from_numpy(e[ii]).to(DEVICE)

            n = (
                F.binary_cross_entropy_with_logits(
                    logits, target, reduction="none"
                ) * eligible
            ).sum()

            d = eligible.sum()
            loss = n / d.clamp_min(1)

            assert torch.isfinite(loss)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.project.parameters(), 1.0
                )

                optimizer.step()

            else:
                predictions.append(logits.sigmoid().cpu().numpy())

            num += n.item()
            den += d.item()

    return num / den, None if train else np.concatenate(predictions)


def smoke(model, features, offsets, timing, idx):
    x, mask, z = batch(features, offsets, timing, idx[:16])

    model.eval()

    with torch.no_grad():
        expected, att = model.base(x, mask)
        actual, att2 = model(x, mask, z)

        torch.testing.assert_close(
            actual, expected, atol=1e-6, rtol=1e-6
        )

        torch.testing.assert_close(
            att2, att, atol=1e-6, rtol=1e-6
        )

        changed = z.clone()
        changed[~mask] = 1000

        torch.testing.assert_close(
            model(x, mask, changed)[0],
            actual,
            atol=1e-6,
            rtol=1e-6,
        )

    model(x, mask, z)[0].square().mean().backward()

    grad = model.project.weight.grad

    assert grad is not None and torch.isfinite(grad).all()
    assert grad.abs().sum().item() > 0
    assert all(p.grad is None for p in model.base.parameters())

    model.zero_grad(set_to_none=True)

    # Verify isolation of padded beats with nonzero adapter weights.
    with torch.no_grad():
        model.project.weight.fill_(0.01)

        a = model(x, mask, z)[0]
        b = model(x, mask, changed)[0]

        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)

        model.project.weight.zero_()

    print("PASS | Zero-residual reproduction, padding isolation and adapter gradients")


def train_adapter(
    seed, name, features, offsets, timing,
    train, stop, y, e, baseline_loss, out,
):
    model = TimingSSL(seed)

    optimizer = torch.optim.AdamW(
        model.project.parameters(), lr=LR
    )

    path = out / f"{name}_seed{seed}_resume.pt"

    # Retain the original model if no epoch improves stopping loss.
    best = baseline_loss
    best_weight = model.project.weight.detach().cpu().clone()

    history = []

    if path.exists():
        saved = torch.load(
            path, map_location="cpu", weights_only=True
        )

        with torch.no_grad():
            model.project.weight.copy_(saved["weight"].to(DEVICE))

        optimizer.load_state_dict(saved["optimizer"])

        best = saved["best"]
        best_weight = saved["best_weight"]
        history = saved["history"]

        print("RESUMED", name, seed, len(history))

    for epoch in range(len(history) + 1, EPOCHS + 1):
        start = time.perf_counter()

        loss, _ = run_epoch(
            model, features, offsets, timing, train, y, e,
            optimizer, seed + epoch * 1000,
        )

        stop_loss, _ = run_epoch(
            model, features, offsets, timing, stop, y, e
        )

        history.append({
            "epoch": epoch,
            "train": loss,
            "stop": stop_loss,
        })

        if stop_loss < best:
            best = stop_loss
            best_weight = model.project.weight.detach().cpu().clone()

        ssl.save_model(path, {
            "weight": model.project.weight.detach().cpu().clone(),
            "optimizer": optimizer.state_dict(),
            "best": best,
            "best_weight": best_weight,
            "history": history,
        })

        print(
            f"{name} seed={seed} epoch={epoch}/{EPOCHS} "
            f"train={loss:.6f} stop={stop_loss:.6f} "
            f"minutes={(time.perf_counter()-start)/60:.2f}",
            flush=True,
        )

    with torch.no_grad():
        model.project.weight.copy_(best_weight.to(DEVICE))

    ssl.save_model(out / f"{name}_seed{seed}.pt", {
        "weight": best_weight,
        "seed": seed,
        "strategy": name,
        "best_stop": best,
        "baseline_stop": baseline_loss,
        "history": history,
    })

    return model, best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=("screen", "confirm"), default="screen"
    )

    args = parser.parse_args()

    seeds = u2.SEEDS[:1] if args.stage == "screen" else u2.SEEDS

    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / ".lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    digest = hashlib.sha256(Path(__file__).read_bytes())

    for module in (u2, ac, ssl):
        digest.update(Path(module.__file__).read_bytes())

    digest.update(TIMING.read_bytes())

    stat = u2.CACHE.stat()
    digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())

    for seed in u2.SEEDS:
        digest.update(
            (u2.SOURCE / f"C_ssl_seed{seed}.pt").read_bytes()
        )

    from experiments.output_directory import output_directory
    out = output_directory('timing_self_supervision', digest.hexdigest()[:20])
    out.mkdir(exist_ok=True)

    cohort, folds = ssl.x.ml.load_cohort()
    y, e = ssl.x.ml.load_targets(cohort, folds)

    ids = cohort.ecg_id.to_numpy()
    pid = cohort.patient_id.to_numpy()

    folds = np.asarray(folds)
    e = np.asarray(e, dtype=bool)
    y = np.where(e, y, 0).astype(np.float32)

    train = np.flatnonzero(folds <= 7)
    stop = np.flatnonzero(folds == 8)
    val = np.flatnonzero(folds == 9)

    assert (len(train), len(stop), len(val)) == (14953, 2129, 2146)

    for a, b in ((train, stop), (train, val), (stop, val)):
        assert not np.intersect1d(pid[a], pid[b]).size

    with np.load(u2.CACHE, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ecg_id"], ids)

        offsets = z["offsets"].astype(np.int64)
        features = z["features"]

    assert features.shape == (217001, 12, 40)
    assert features.dtype == np.float32

    with np.load(TIMING, allow_pickle=False) as z:
        for k, expected in (
            ("ecg_id", ids),
            ("patient_id", pid),
            ("folds", folds),
            ("offsets", offsets),
        ):
            np.testing.assert_array_equal(z[k], expected)

        real = z["timing_features"]
        raw = z["raw_seconds"]
        valid = z["available"]
        center = z["center"]
        scale = z["scale"]

    assert real.shape == (217001, 5)
    assert np.isfinite(real).all()
    assert valid.shape == raw.shape == (217001, 3)

    np.testing.assert_array_equal(
        real[:, 3:].astype(bool), valid[:, 1:]
    )

    # Matched control retains beat position but removes real RR variation.
    lengths = np.diff(offsets)
    train_rows = np.repeat(folds <= 7, lengths)

    nominal_rr = float(
        np.median(raw[train_rows & valid[:, 1], 1])
    )

    assert nominal_rr > 0

    position = (
        np.arange(offsets[-1])
        - np.repeat(offsets[:-1], lengths)
    )

    nominal_values = np.column_stack([
        position * nominal_rr,
        np.full(len(position), np.log(nominal_rr)),
        np.full(len(position), np.log(nominal_rr)),
    ])

    nominal = np.column_stack([
        np.where(
            valid,
            np.clip((nominal_values - center) / scale, -10, 10),
            0,
        ),
        valid[:, 1:],
    ]).astype(np.float32)

    print("=== UA1 TIMING SSL ===")
    print("Stage:", args.stage)
    print("Device:", DEVICE)
    print("Output:", out)
    print("PASS | Timing and morphology cohort alignment")
    print("Nominal RR:", nominal_rr)
    print("Adapter parameters:", 5 * ac.WIDTH)

    indices = stop if args.stage == "screen" else val

    names = ("frozen", "nominal", "real")
    outputs = {k: [] for k in names}

    for seed in seeds:
        model = TimingSSL(seed)

        smoke(model, features, offsets, real, train)

        baseline_loss, p_stop = run_epoch(
            model, features, offsets, real, stop, y, e
        )

        if args.stage == "screen":
            frozen = p_stop

        else:
            _, frozen = run_epoch(
                model, features, offsets, real, val, y, e
            )

            with np.load(
                u2.SOURCE / "C_ssl_ensemble.npz",
                allow_pickle=False,
            ) as z:
                np.testing.assert_array_equal(z["ecg_id"], ids[val])
                np.testing.assert_array_equal(z["seeds"], u2.SEEDS)
                np.testing.assert_array_equal(z["classes"], ssl.CLASSES)
                np.testing.assert_array_equal(z["actual"], y[val])
                np.testing.assert_array_equal(z["eligible"], e[val])
                np.testing.assert_array_equal(z["patient_id"], pid[val])

                np.testing.assert_allclose(
                    frozen,
                    z["seed_probabilities"][u2.SEEDS.index(seed)],
                    atol=1e-6,
                    rtol=1e-6,
                )

        outputs["frozen"].append(frozen)

        print(f"Frozen seed={seed} stop={baseline_loss:.6f}")

        for name, t in (("nominal", nominal), ("real", real)):
            model, best = train_adapter(
                seed, name, features, offsets, t,
                train, stop, y, e, baseline_loss, out,
            )

            _, p = run_epoch(
                model, features, offsets, t, indices, y, e
            )

            assert p.shape == (len(indices), 5)
            assert np.isfinite(p).all()

            outputs[name].append(p)

            print(f"SELECTED | {name} seed={seed} stop={best:.6f}")

        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    frames = []

    for name in names:
        stack = np.stack(outputs[name])
        p = stack.mean(axis=0)

        u2.save_npz(
            out / f"{name}_{args.stage}_ensemble.npz",
            ecg_id=ids[indices],
            patient_id=pid[indices],
            actual=y[indices],
            eligible=e[indices],
            classes=np.array(ssl.CLASSES),
            seeds=np.array(seeds),
            probabilities=p,
            seed_probabilities=stack,
        )

        table = ssl.metrics(y[indices], e[indices], p)
        table.insert(0, "strategy", name)

        frames.append(table)

    report = pd.concat(frames, ignore_index=True)

    report.to_csv(out / f"{args.stage}_metrics.csv", index=False)

    print("=== FOLD", 8 if args.stage == "screen" else 9, "RESULTS ===")
    print(report.to_string(index=False))

    print("DONE |", out)


if __name__ == "__main__":
    main()
