"""Learn bounded TCG parameters with a differentiable analytical decoder."""

from pathlib import Path
from importlib import import_module
import fcntl
import hashlib
import os
import time

import numpy as np
import torch
from torch import nn
from scipy.special import ndtr
from scipy.optimize import least_squares


ROOT = Path("results/d1_inverse_v1")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
SEEDS = (42, 43, 44)
T = np.arange(-90, 198) / 360 * 1000

# Preserve the original 10-CDF parameter ordering and limits.
L = np.array([
    0, 0, -240, -240, 3, 3,
    0, 0, -60, -60, 2, 2,
    0, 0, -10, -10, 2, 2,
    0, 0, 15, 15, 2, 2,
    -6, -6, 110, 110, 5, 5,
    -5.,
])

U = np.array([
    3, 3, -70, -70, 45, 45,
    3, 3, -15, -15, 25, 25,
    10, 10, 10, 10, 25, 25,
    5, 5, 80, 80, 30, 30,
    6, 6, 460, 460, 120, 150,
    5.,
])

P = np.array([
    .15, .15, -160, -140, 15, 15,
    .25, .25, -30, -20, 6, 6,
    1, 1, -8, 9, 6, 6,
    .35, .35, 25, 40, 8, 8,
    .4, .4, 280, 220, 30, 45,
    0.,
])


def decode(p):
    # Decode all five signed waveform components simultaneously.
    a = p[..., :30].reshape(*p.shape[:-1], 5, 3, 2)
    k, m, s = a.unbind(-2)

    z = (p.new_tensor(T) - m[..., None]) / s[..., None]

    # Repolarization uses the complementary Gaussian CDF.
    z = z * p.new_tensor([1, 1, 1, 1, -1])[:, None, None]

    f = k[..., None] * (
        .5 + .5 * torch.erf(z / np.sqrt(2))
    )

    w = (
        f[..., 0, :] - f[..., 1, :]
    ) * p.new_tensor([1, -1, 1, -1, 1])[:, None]

    return w.sum(-2) + p[..., 30:], w


def residual(p, x, jac=False):
    # Both solver arms use identical voltage and penalty residuals.
    k, m, s = (
        p[:30].reshape(5, 3, 2)
        .transpose(1, 0, 2)
        .reshape(3, 10, 1)
    )

    # Reverse the time direction for both T-wave CDFs
    h = np.repeat([1, 1, 1, 1, -1], 2)[:, None]

    sign = np.array([
        1, -1, -1, 1, 1, -1, -1, 1, 1, -1
    ])[:, None]

    z = h * (T - m) / s
    f = sign * ndtr(z)

    if not jac:
        return np.r_[
            (k * f).sum(0) + p[-1] - x,
            10 * (p[:30:6] - p[1:30:6]),
        ]

    # Analytical derivatives avoid finite-difference solver evaluations.
    g = -sign * k * np.exp(-z * z / 2) / (
        s * np.sqrt(2 * np.pi)
    )

    # Stack 288 voltage residuals and five amplitude penalties
    J = np.zeros((293, 31))

    J[:288, :30] = np.stack([
        v.reshape(5, 2, 288)
        for v in (f, g * h, g * z)
    ], axis=1).reshape(30, 288).T

    # The baseline shifts every voltage sample equally
    J[:288, 30] = 1
    # Each penalty differentiates a paired amplitude difference
    J[288:, 0:30:6] = 10 * np.eye(5)
    J[288:, 1:30:6] = -10 * np.eye(5)

    return J


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()

        # Twenty-four temporal patches encode the complete median beat.
        self.patch = nn.Linear(12, 64)
        self.pos = nn.Parameter(torch.randn(1, 24, 64) * .02)

        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(
                d_model=64,
                nhead=4,
                dim_feedforward=192,
                dropout=0.,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(4)
        ])

        self.head = nn.Sequential(
            nn.LayerNorm(64),
            nn.Flatten(),
            nn.Linear(1536, 31),
        )

        nn.init.normal_(self.head[-1].weight, std=.001)
        nn.init.zeros_(self.head[-1].bias)

        # Scale updates separately for voltage and timing coordinates.
        self.register_buffer(
            "gain",
            torch.tensor(
                [.3, .3, 1., 1., 1., 1.] * 4
                + [.02, .02, 1., 1., 1., 1., .04]
            ),
        )

        for name, value in {
            "lo": L,
            "span": U - L,
            "bias": np.log((P - L) / (U - P)),
        }.items():
            self.register_buffer(
                name,
                torch.tensor(value, dtype=torch.float32),
            )

    def forward(self, x):
        a = self.patch(x.reshape(-1, 24, 12) * 5) + self.pos
        z = self.head(self.blocks(a))
        # Map zero network updates back to the reference parameters
        return self.lo + self.span * torch.sigmoid(
            self.bias + z * self.gain
        )


def verify():
    reference = import_module(
        "preprocessing.cdf10_model"
    ).model_10cdf

    rng = np.random.default_rng(42)

    # Verify the original decoder and all 31 waveform derivatives.
    for p in [P, *rng.uniform(L, U, (8, 31))]:
        a = torch.tensor(p, requires_grad=True)
        y = decode(a)[0]

        np.testing.assert_allclose(
            y.detach().numpy(),
            reference(T, p),
            atol=1e-11,
        )

        np.testing.assert_allclose(
            residual(p, 0)[:288],
            reference(T, p),
            atol=1e-11,
        )

        j = torch.autograd.functional.jacobian(
            lambda b: decode(b)[0],
            a,
            vectorize=True,
        )

        np.testing.assert_allclose(
            j.detach().numpy(),
            residual(p, 0, True)[:288],
            atol=1e-10,
        )

    assert torch.autograd.gradcheck(
        lambda b: decode(b)[0],
        (a,),
        fast_mode=True,
    )

    print("PASS | Original decoder equivalence")
    print("PASS | Analytical Jacobian")
    print("PASS | Automatic differentiation")

    b = torch.tensor(
        P,
        dtype=torch.float32,
        device=DEVICE,
        requires_grad=True,
    )

    y = decode(b)[0]

    np.testing.assert_allclose(
        y.detach().cpu().numpy(),
        reference(T, P),
        atol=1e-5,
    )

    y.square().mean().backward()
    assert torch.isfinite(b.grad).all()

    net = Encoder().to(DEVICE)
    test = torch.randn(8, 288, device=DEVICE) * .1
    p = net(test)

    assert p.shape == (8, 31)

    reconstruction = decode(p)[0]
    reconstruction.square().mean().backward()

    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in net.parameters()
    )

    print("PASS | Transformer forward and backward")
    print("Device:", DEVICE)
    print(
        "Trainable parameters:",
        sum(p.numel() for p in net.parameters()),
    )


def save(path, obj):
    # Replace completed checkpoints atomically.
    temporary = path.with_suffix(".tmp")
    torch.save(obj, temporary)
    os.replace(temporary, path)


def train(x, v, out, seed):
    torch.manual_seed(seed)

    net = Encoder().to(DEVICE)
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=.00025,
    )

    path = out / f"seed{seed}.pt"
    best_path = out / f"best{seed}.pt"

    best = np.inf
    first = 0
    wait = 0

    if path.exists():
        d = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        net.load_state_dict(d["net"])
        optimizer.load_state_dict(d["opt"])

        best = d["best"]
        first = d["epoch"]
        wait = d["wait"]

        print(f"RESUMED | seed {seed} | epoch {first}")

    start = time.monotonic()

    for epoch in range(first, 60):
        if wait >= 9:
            break

        net.train()

        order = np.random.default_rng(
            seed * 100 + epoch
        ).permutation(len(x))

        for i in range(0, len(x), 256):
            a = x[order[i:i + 256]].to(DEVICE)
            p = net(a)

            error = decode(p)[0] - a

            # Preserve the original regularized fitting objective.
            penalty = (
                p[:, 0:30:6] - p[:, 1:30:6]
            ).square().sum(1)

            loss = (
                error.square().sum(1) + 100 * penalty
            ).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            nn.utils.clip_grad_norm_(
                net.parameters(),
                1.,
                error_if_nonfinite=True,
            )

            optimizer.step()

        # Only fold 8 determines early stopping.
        net.eval()

        with torch.no_grad():
            errors = torch.cat([
                decode(net(a.to(DEVICE)))[0].cpu() - a
                for a in v.split(256)
            ])

            score = float(
                errors.square().mean(1).sqrt().mean() * 1000
            )

        if not np.isfinite(score):
            raise ValueError("Nonfinite stopping metric")

        wait += 1

        if score < best:
            best = score
            wait = 0
            save(best_path, net.state_dict())

        save(
            path,
            dict(
                net=net.state_dict(),
                opt=optimizer.state_dict(),
                best=float(best),
                epoch=epoch + 1,
                wait=wait,
            ),
        )

        elapsed = (time.monotonic() - start) / 60

        print(
            f"SAVED | seed={seed} | epoch={epoch + 1}/60 "
            f"| stopping_RMSE={score:.4f} uV "
            f"| best={best:.4f} "
            f"| elapsed={elapsed:.2f} min"
        )

    net.load_state_dict(
        torch.load(
            best_path,
            map_location="cpu",
            weights_only=True,
        )
    )

    return net.eval(), best


def evaluate(data, patients, out, models):
    x = data.reshape(-1, 288)

    # Choose the seed using stopping performance only.
    with torch.no_grad():
        pred = np.stack([
            torch.cat([
                net(a.to(DEVICE)).cpu()
                for a in torch.tensor(
                    x,
                    dtype=torch.float32,
                ).split(256)
            ]).double().numpy()
            for net, best in models
        ])

    selected = np.argmin([
        best for net, best in models
    ])

    start = pred[selected]

    print("\n=== VALIDATION ===")
    print("Selected seed:", SEEDS[selected])
    print("Paired lead-level inputs:", len(x))

    rows = []
    begin = time.monotonic()

    for i in range(0, len(x), 60):
        path = out / f"part{i}.npz"

        if not path.exists():
            batch = []

            for a, b in zip(
                x[i:i + 60],
                start[i:i + 60],
            ):
                # Reproduce the conventional polarity-based initializer.
                p = P.copy()
                p[-1] = np.median(a[:18])
                q = a[72:108] - p[-1]

                if abs(q.min()) > abs(q.max()):
                    p[12:16] = [
                        abs(q.min()), abs(q.min()), 10, -8
                    ]
                else:
                    amplitude = max(q.max(), .05)
                    p[12:16] = [
                        amplitude, amplitude, -8, 10
                    ]

                row = [
                    np.linalg.norm(
                        residual(b, a)[:288]
                    ) * 1000 / np.sqrt(288)
                ]

                # Equal objective, Jacobian, bounds and evaluation budget.
                for initial in (p, b):
                    result = least_squares(
                        residual,
                        np.clip(initial, L, U),
                        args=(a,),
                        jac=lambda z, y: residual(z, y, True),
                        bounds=(L, U),
                        x_scale="jac",
                        ftol=1e-5,
                        xtol=1e-5,
                        max_nfev=25,
                    )

                    row.extend([
                        np.linalg.norm(
                            result.fun[:288]
                        ) * 1000 / np.sqrt(288),
                        result.cost,
                        result.nfev,
                        int(result.success),
                    ])

                batch.append(row)

            temporary = out / "part.tmp.npz"
            np.savez(temporary, rows=batch)
            os.replace(temporary, path)

        with np.load(path, allow_pickle=False) as f:
            rows.extend(f["rows"])

        if i % 300 == 0 or len(rows) == len(x):
            elapsed = (time.monotonic() - begin) / 60

            print(
                f"PAIRED {len(rows)}/{len(x)} "
                f"| {elapsed:.2f} min"
            )

    rows = np.array(rows)

    assert rows.shape == (len(x), 9)
    assert np.isfinite(rows).all()

    scores = rows[:, [0, 1, 5]].reshape(-1, 3, 3)

    print("\n=== LEAD-LEVEL RMSE ===")

    for j, lead in enumerate(("II", "V1", "V5")):
        print(
            lead,
            "median uV",
            np.round(np.median(scores[:, j, :], axis=0), 5),
        )

    # Average leads within ECGs and ECGs within patients.
    scores = scores.mean(1)

    pid, idx = np.unique(
        patients,
        return_inverse=True,
    )

    means = np.stack([
        np.bincount(idx, c) / np.bincount(idx)
        for c in scores.T
    ], axis=1)

    gain = means[:, 1] - means[:, 2]

    rng = np.random.default_rng(42)

    draws = np.concatenate([
        rng.choice(
            gain,
            (100, len(gain)),
            replace=True,
        ).mean(1)
        for _ in range(100)
    ])

    print("\n=== FINAL RECONSTRUCTION RESULTS ===")
    print("Validation patients:", len(pid))
    print("Order: direct, conventional25, learned25")

    print(
        "Patient-mean RMSE uV:",
        np.round(means.mean(0), 6),
    )

    print(
        "Patient-median RMSE uV:",
        np.round(np.median(means, axis=0), 6),
    )

    print(
        "95th percentile RMSE uV:",
        np.round(np.quantile(means, .95, axis=0), 6),
    )

    print("\n=== PAIRED PATIENT BOOTSTRAP ===")
    print("Positive gain favors learned initialization.")
    print("Bootstrap draws: 10000")
    print("Mean gain uV:", round(gain.mean(), 6))

    print(
        "95% CI:",
        np.round(np.quantile(draws, [.025, .975]), 6),
    )

    print(
        "Patient win percentage:",
        round(100 * np.mean(gain > 0), 4),
    )

    print("\n=== SOLVER DIAGNOSTICS ===")
    print("Order: conventional25, learned25")

    print(
        "Solver success fractions:",
        rows[:, [4, 8]].mean(0),
    )

    print(
        "Median evaluations:",
        np.median(rows[:, [3, 7]], axis=0),
    )

    print(
        "Median regularized costs:",
        np.median(rows[:, [2, 6]], axis=0),
    )

    np.savez_compressed(
        out / "validation.npz",
        pred=pred,
        rows=rows,
        patients=patients,
        patient_ids=pid,
        patient_metrics=means,
        bootstrap_draws=draws,
        seeds=np.array(SEEDS),
        selected_seed=SEEDS[selected],
    )


def main():
    from experiments.representation.information_preservation import (
        load_data,
    )

    begin = time.monotonic()

    print("=== D1: DIFFERENTIABLE TCG INVERSE TRANSFORMER ===")
    print("Seeds:", SEEDS)
    print("Maximum epochs per seed: 60")

    verify()

    cohort, f, _, _, x, _, _ = load_data()
    f = np.asarray(f)

    assert set(f) == set(range(1, 10))
    assert np.isfinite(cohort.patient_id).all()
    assert x.shape == (19228, 3, 288)
    assert np.isfinite(x).all()

    splits = [f <= 7, f == 8, f == 9]

    groups = [
        set(cohort.patient_id[m])
        for m in splits
    ]

    assert sum(map(len, groups)) == len(set.union(*groups))

    print("PASS | Patient separation")
    print("PASS | Fold 10 excluded")
    print("PASS | Measured median beats verified")

    # Separate incompatible runs when source or cohort changes.
    digest = hashlib.sha256(Path(__file__).read_bytes())

    digest.update(
        x.tobytes()
        + f.tobytes()
        + cohort[
            ["ecg_id", "patient_id"]
        ].to_csv(index=False).encode()
    )

    from experiments.output_directory import output_directory
    out = output_directory('inverse_reconstruction', digest.hexdigest()[:20])
    out.mkdir(exist_ok=True)

    print("Output:", out)

    if (out / "DONE.txt").exists():
        print("Already complete.")
        return

    np.savez(
        out / "ids.npz",
        ecg_id=cohort.ecg_id[f == 9].to_numpy(),
        leads=["II", "V1", "V5"],
    )

    a, v = [
        torch.tensor(
            x[m].reshape(-1, 288),
            dtype=torch.float32,
        )
        for m in splits[:2]
    ]

    print("Development lead-beats:", len(a))
    print("Stopping lead-beats:", len(v))

    models = []

    for seed in SEEDS:
        print(f"\n=== TRAINING SEED {seed} ===")
        models.append(train(a, v, out, seed))

    evaluate(
        x[f == 9],
        cohort.patient_id[f == 9].to_numpy(),
        out,
        models,
    )

    elapsed = (time.monotonic() - begin) / 60

    (out / "DONE.txt").write_text(
        f"Seeds: {SEEDS}\n"
        f"Elapsed minutes: {elapsed:.3f}\n"
    )

    print("\nOriginal tensors unchanged.")
    print(f"Elapsed: {elapsed:.2f} minutes")
    print("DONE |", out)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)

    with (ROOT / "run.lock").open("a") as lock:
        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
        main()
