"""U2: adapt frozen SSL to variable lead availability using matched controls."""

import argparse
import fcntl
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from experiments.foundation_models import ssl_morphology as ssl

ac = ssl.ac
DEVICE = ssl.DEVICE

SOURCE = Path(
    'results/self_supervised_learning'
)
CACHE = Path(
    'results/physiological_transformer/beat_features.npz'
)
ROOT = Path("results/u2_variable_lead_ssl_v1")

SEEDS = (42, 43, 44, 45, 46)
EPOCHS = 6
LR = 1e-4

CONFIGS = {
    "all12": tuple(range(12)),
    "I": (0,),
    "II": (1,),
    "II_V1_V5": (1, 6, 10),
    "limb6": tuple(range(6)),
    "chest6": tuple(range(6, 12)),
}

ALL = CONFIGS["all12"]
STOP = ("all12", "I", "II", "II_V1_V5")
STOP_WEIGHTS = (0.5, 1/6, 1/6, 1/6)


class VariableLead(ac.HierarchicalTransformer):
    """Restrict SSL spatial attention to observed leads."""

    def __init__(self):
        super().__init__("H_physiological")

    def forward(self, x, valid, leads=ALL):
        # Reuse the original encoder for complete twelve-lead input
        if leads == ALL:
            return super().forward(x, valid)

        # Remove unavailable leads before morphological encoding.
        index = torch.tensor(
            leads, dtype=torch.long, device=x.device
        )
        x = x.index_select(2, index)

        # [batch_size x n_beats x n_observed_leads x n_features]
        b, t, l, _ = x.shape

        # Separate morphological waveform groups
        groups = torch.split(
            x[..., :33], [6, 6, 6, 6, 9], dim=-1
        )

        h = torch.stack([
            encoder(group)
            for encoder, group in zip(self.wave_encoders, groups)
        ], dim=-2).reshape(-1, 5, ac.WIDTH)

        # Waveform attention within observed lead-beats
        h = self.wave_attention(h + self.wave_embedding)

        h = (
            h * torch.softmax(self.wave_pool(h), dim=1)
        ).sum(dim=1)

        # [batch_size x n_beats x n_observed_leads x d_model]
        h = h.reshape(b, t, l, ac.WIDTH)
        # Add baseline and reconstructed physiological embeddings
        h = h + self.baseline_encoder(x[..., 33:34])
        h = h + self.physiology_encoder(x[..., 34:40])

        # Construct independent temporal sequences for observed leads
        h = h.permute(0, 2, 1, 3).reshape(
            b * l, t, ac.WIDTH
        )

        # Broadcast heartbeat validity across observed leads
        mask = valid[:, None, :].expand(
            b, l, t
        ).reshape(b * l, t)

        # Temporal attention with padded beats excluded
        h = self.temporal_attention(
            h + self.position[:, :t],
            src_key_padding_mask=~mask,
        )

        scores = self.beat_pool(h).squeeze(-1)
        # Mask invalid heartbeat pooling scores
        scores = scores.masked_fill(~mask, -1e9)

        h = (
            h * torch.softmax(scores, dim=1).unsqueeze(-1)
        ).sum(dim=1)

        # Preserve the anatomical identity of each observed lead.
        h = h.reshape(b, l, ac.WIDTH)
        h = h + self.lead_embedding.index_select(1, index)
        # Spatial attention restricted to observed leads
        h = self.norm(self.lead_attention(h))

        # Class-specific diagnostic queries
        queries = self.queries.expand(b, -1, -1)

        # Diagnostic attention over available lead representations
        h, attention = self.query_attention(
            queries, h, h, need_weights=True
        )

        h = self.query_norm(h + queries)

        # Independent diagnostic readout heads
        logits = torch.cat([
            head(h[:, i])
            for i, head in enumerate(self.classifiers)
        ], dim=1)

        # Preserve the twelve-lead attention archive interface.
        weights = torch.cat([
            attention[..., leads.index(j):leads.index(j)+1]
            if j in leads
            else attention.new_zeros((b, 5, 1))
            for j in ALL
        ], dim=-1)

        return logits, weights


def load_frozen(seed):
    checkpoint = torch.load(
        SOURCE / f"C_ssl_seed{seed}.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["seed"] == seed
    assert checkpoint["strategy"] == "C_ssl"

    model = VariableLead().to(DEVICE)
    model.load_state_dict(checkpoint["state_dict"], strict=True)

    return model


def draw_leads(rng):
    # Maintain frequent full-lead exposure and single-lead training.
    k = int(rng.integers(10))

    if k < 4:
        return ALL

    if k < 9:
        name = ("I", "II", "II_V1_V5", "limb6", "chest6")[k-4]
        return CONFIGS[name]

    return tuple(sorted(
        rng.choice(
            12,
            size=int(rng.integers(1, 12)),
            replace=False,
        ).tolist()
    ))


def save_npz(path, **data):
    tmp = path.with_suffix(".partial")

    with tmp.open("wb") as f:
        np.savez_compressed(f, **data)

    tmp.replace(path)


def batch_loss(model, features, offsets, idx, y, e, leads):
    x, valid = ac.batch_data(features, offsets, idx)

    target = torch.from_numpy(y[idx]).to(DEVICE)
    mask = torch.from_numpy(e[idx]).to(DEVICE)

    logits, _ = model(x, valid, leads)

    # Masked multilabel diagnostic supervision
    numerator = (
        F.binary_cross_entropy_with_logits(
            logits, target, reduction="none"
        ) * mask
    ).sum()

    return numerator, mask.sum()


@torch.no_grad()
def infer(model, features, offsets, indices):
    model.eval()

    probabilities = []
    attention = []

    for leads in CONFIGS.values():
        p, a = [], []

        for idx in ssl.batches(
            indices, False, np.random.default_rng(0)
        ):
            x, valid = ac.batch_data(features, offsets, idx)
            logits, weights = model(x, valid, leads)

            p.append(logits.sigmoid().cpu().numpy())
            a.append(weights.cpu().numpy())

        probabilities.append(np.concatenate(p))
        attention.append(np.concatenate(a))

    p = np.stack(probabilities)
    a = np.stack(attention)

    assert np.isfinite(p).all()
    assert np.isfinite(a).all()

    return p, a


def smoke(model, features, offsets, indices):
    model.eval()

    x, valid = ac.batch_data(
        features, offsets, indices[:4]
    )

    for leads in CONFIGS.values():
        with torch.no_grad():
            p, a = model(x, valid, leads)

            assert p.shape == (len(x), 5)
            assert a.shape == (len(x), 5, 12)
            assert torch.isfinite(p).all()

            torch.testing.assert_close(
                a.sum(dim=-1), torch.ones_like(p)
            )

            missing = sorted(set(ALL) - set(leads))

            if missing:
                changed = x.cpu().numpy().copy()
                changed[:, :, missing, :] = np.nan

                q, _ = model(
                    torch.from_numpy(changed).to(DEVICE),
                    valid,
                    leads,
                )

                torch.testing.assert_close(
                    p, q, atol=1e-6, rtol=1e-6
                )

                assert (a[:, :, missing] == 0).all()

    model.train()

    logits, _ = model(x, valid, (0,))
    logits.square().mean().backward()

    assert all(
        torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.grad is not None
    )

    model.zero_grad(set_to_none=True)

    print(
        "PASS | Variable-lead forward/backward, "
        "absent-lead isolation and attention"
    )


@torch.no_grad()
def stopping_loss(model, features, offsets, indices, y, e):
    model.eval()
    total = 0.0

    for name, weight in zip(STOP, STOP_WEIGHTS):
        numerator = denominator = 0.0

        for idx in ssl.batches(
            indices, False, np.random.default_rng(0)
        ):
            n, d = batch_loss(
                model, features, offsets, idx, y, e,
                CONFIGS[name],
            )

            numerator += n.item()
            denominator += d.item()

        total += weight * numerator / denominator

    return total


def train(seed, strategy, features, offsets,
          train_idx, stop_idx, y, e, out):

    model = load_frozen(seed)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR
    )

    path = out / f"{strategy}_seed{seed}_resume.pt"
    best, best_state, history = float("inf"), None, []

    if path.exists():
        saved = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])

        best = saved["best"]
        best_state = saved["best_state"]
        history = saved["history"]

        print("RESUMED", strategy, seed, len(history))

    for epoch in range(len(history) + 1, EPOCHS + 1):
        start = time.perf_counter()

        ssl.seed_all(seed + epoch * 100)

        order = np.random.default_rng(seed + epoch * 1000)
        # Independent random stream for lead configuration sampling
        leads_rng = np.random.default_rng(seed + epoch * 2000)

        model.train()

        numerator = denominator = 0.0

        for idx in ssl.batches(train_idx, True, order):
            leads = (
                ALL if strategy == "full_control"
                else draw_leads(leads_rng)
            )

            n, d = batch_loss(
                model, features, offsets, idx, y, e, leads
            )

            loss = n / d.clamp_min(1)

            assert torch.isfinite(loss), "Nonfinite training loss"

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            numerator += n.item()
            denominator += d.item()

        stop = stopping_loss(
            model, features, offsets, stop_idx, y, e
        )

        assert np.isfinite(stop)

        history.append({
            "epoch": epoch,
            "train": numerator / denominator,
            "stop": stop,
        })

        if stop < best:
            best = stop
            best_state = ssl.clone_state(model)

        # Atomic epoch checkpoint supports interrupted runs.
        ssl.save_model(path, {
            "state_dict": ssl.clone_state(model),
            "optimizer": optimizer.state_dict(),
            "best": best,
            "best_state": best_state,
            "history": history,
        })

        print(
            f"{strategy} seed={seed} epoch={epoch}/{EPOCHS} "
            f"train={numerator/denominator:.6f} "
            f"stop={stop:.6f} "
            f"minutes={(time.perf_counter()-start)/60:.2f}",
            flush=True,
        )

    model.load_state_dict(best_state, strict=True)

    ssl.save_model(out / f"{strategy}_seed{seed}.pt", {
        "state_dict": best_state,
        "seed": seed,
        "strategy": strategy,
        "history": history,
    })

    return model


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=("screen", "confirm"),
        default="screen",
    )

    args = parser.parse_args()

    active = SEEDS[:1] if args.stage == "screen" else SEEDS

    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / ".lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(Path(ac.__file__).read_bytes())
    digest.update(str(CACHE.stat().st_mtime_ns).encode())

    for seed in SEEDS:
        digest.update(
            (SOURCE / f"C_ssl_seed{seed}.pt").read_bytes()
        )

    from experiments.output_directory import output_directory
    out = output_directory('variable_lead_transformer', digest.hexdigest()[:20])
    out.mkdir(exist_ok=True)

    cohort, folds = ssl.x.ml.load_cohort()
    y, e = ssl.x.ml.load_targets(cohort, folds)

    folds = np.asarray(folds)
    e = np.asarray(e, dtype=bool)
    y = np.where(e, y, 0).astype(np.float32)

    ids = cohort.ecg_id.to_numpy()
    pid = cohort.patient_id.to_numpy()

    train_idx = np.flatnonzero(folds <= 7)
    stop_idx = np.flatnonzero(folds == 8)
    val_idx = np.flatnonzero(folds == 9)

    assert np.isin(folds, np.arange(1, 10)).all()

    assert (
        len(train_idx), len(stop_idx), len(val_idx)
    ) == (14953, 2129, 2146)

    for a, b in (
        (train_idx, stop_idx),
        (train_idx, val_idx),
        (stop_idx, val_idx),
    ):
        assert not np.intersect1d(pid[a], pid[b]).size

    with np.load(CACHE, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ecg_id"], ids)
        features = z["features"]
        offsets = z["offsets"].astype(np.int64)

    assert features.shape == (217001, 12, 40)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    assert offsets[0] == 0
    assert offsets[-1] == len(features)
    assert len(offsets) == len(ids) + 1
    assert np.all(np.diff(offsets) > 0)

    with np.load(
        SOURCE / "C_ssl_ensemble.npz", allow_pickle=False
    ) as z:
        np.testing.assert_array_equal(z["ecg_id"], ids[val_idx])
        np.testing.assert_array_equal(z["classes"], ssl.CLASSES)
        np.testing.assert_array_equal(z["eligible"], e[val_idx])

        expected = z["seed_probabilities"]

    print("=== U2 VARIABLE-LEAD SSL ===")
    print("Device:", DEVICE)
    print("Seeds:", active)
    print("Output:", out)
    print("PASS | Cached features, split, and frozen alignment")

    for seed in active:
        model = load_frozen(seed)

        smoke(model, features, offsets, stop_idx)

        for strategy in ("frozen", "full_control", "variable"):
            saved = out / f"{strategy}_seed{seed}.npz"

            if saved.exists():
                print("REUSED", saved)
                continue

            if strategy != "frozen":
                model = train(
                    seed, strategy, features, offsets,
                    train_idx, stop_idx, y, e, out,
                )

            p, attention = infer(
                model, features, offsets, val_idx
            )

            if strategy == "frozen":
                np.testing.assert_allclose(
                    p[0],
                    expected[SEEDS.index(seed)],
                    atol=1e-6,
                    rtol=1e-6,
                )

                print(
                    "PASS | Original full-lead reproduction",
                    seed,
                )

            save_npz(
                saved,
                probabilities=p,
                attention=attention,
                ecg_id=ids[val_idx],
                configs=np.array(list(CONFIGS)),
                actual=y[val_idx],
                eligible=e[val_idx],
                patient_id=pid[val_idx],
                classes=np.array(ssl.CLASSES),
            )

    reports = []

    for strategy in ("frozen", "full_control", "variable"):
        arrays = []

        for seed in active:
            with np.load(
                out / f"{strategy}_seed{seed}.npz",
                allow_pickle=False,
            ) as z:
                np.testing.assert_array_equal(
                    z["ecg_id"], ids[val_idx]
                )
                np.testing.assert_array_equal(
                    z["configs"], list(CONFIGS)
                )

                arrays.append(z["probabilities"])

        # [n_seeds x n_configs x n_recordings x n_classes]
        seed_p = np.stack(arrays)
        p = seed_p.mean(axis=0)

        save_npz(
            out / f"{strategy}_{args.stage}_ensemble.npz",
            probabilities=p,
            seed_probabilities=seed_p,
            ecg_id=ids[val_idx],
            patient_id=pid[val_idx],
            actual=y[val_idx],
            eligible=e[val_idx],
            classes=np.array(ssl.CLASSES),
            seeds=np.array(active),
            configs=np.array(list(CONFIGS)),
        )

        for j, config in enumerate(CONFIGS):
            frame = ssl.metrics(
                y[val_idx], e[val_idx], p[j]
            )

            frame.insert(0, "configuration", config)
            frame.insert(0, "strategy", strategy)

            reports.append(frame)

    report = pd.concat(reports, ignore_index=True)

    report.to_csv(
        out / f"{args.stage}_metrics.csv",
        index=False,
    )

    print(
        report[
            report["class"].isin(["MACRO", "HYP"])
        ].to_string(index=False)
    )

    print("DONE |", out)


if __name__ == "__main__":
    main()
