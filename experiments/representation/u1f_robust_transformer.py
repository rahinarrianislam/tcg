"""Evaluate subgroup-robust TCG Transformers and morphology interventions."""

import fcntl
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    roc_curve,
)

from experiments.foundation_models import ssl_morphology as ssl

ac = ssl.ac
DEVICE = ssl.DEVICE
SEEDS = (42, 43, 44, 45, 46)
CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

SOURCE = Path(
    'results/self_supervised_learning'
)

CACHE = Path(
    'results/physiological_transformer/beat_features.npz'
)

ROOT = Path("results/u1f_robust_transformer_v1")
ROOT.mkdir(parents=True, exist_ok=True)

STRATEGIES = ("control", "balanced", "group_dro")
EPOCHS = 45
LR = 0.0005

torch.set_num_threads(2)


def evaluate(model, features, offsets, indices):
    """Evaluate frozen diagnostic probabilities."""

    model.eval()

    with torch.inference_mode():
        p, _ = ac.evaluate_model(
            model, features, offsets, indices
        )

    assert np.isfinite(p).all()
    return p


def summarize(name, y, eligible, p):
    """Measure diagnostic ranking and fixed-threshold performance."""

    rows = []

    for j, label in enumerate(CLASSES):
        use = eligible[:, j]
        a = y[use, j]
        b = p[use, j]

        rows.append({
            "model": name,
            "class": label,
            "AUROC": roc_auc_score(a, b),
            "AP": average_precision_score(a, b),
            "F1": f1_score(a, b >= 0.5),
            "Brier": np.mean((a - b) ** 2),
        })

    frame = pd.DataFrame(rows)

    rows.append({
        "model": name,
        "class": "MACRO",
        **frame[
            ["AUROC", "AP", "F1", "Brier"]
        ].mean().to_dict(),
    })

    return rows


def subgroup(name, y, eligible, p):
    """Evaluate HYP discrimination conditional on STTC status."""

    rows = []

    for status in (0, 1):
        use = (
            eligible[:, 1]
            & eligible[:, 4]
            & (y[:, 4] == status)
        )

        a = y[use, 1]
        b = p[use, 1]

        fpr, tpr, _ = roc_curve(
            a, b, drop_intermediate=False
        )

        row = {
            "model": name,
            "STTC": status,
            "positive": int(a.sum()),
            "AUROC": roc_auc_score(a, b),
            "AP": average_precision_score(a, b),
            "sensitivity": np.mean(b[a == 1] >= 0.5),
            "specificity": np.mean(b[a == 0] < 0.5),
        }

        # These ROC operating points are exploratory.
        for sp in (90, 95, 97, 98, 99):
            row[f"sens_{sp}"] = tpr[
                fpr <= (100 - sp) / 100
            ].max()

        rows.append(row)

    return rows


def train(strategy, seed, features, offsets, y, e,
          train_idx, stop_idx, val_idx, out):
    """Fine-tune the same pretrained encoder under three objectives."""

    tag = f"{strategy}_seed{seed}"
    saved = out / f"{tag}.npz"
    checkpoint = out / f"{tag}.pt"

    if saved.exists() and checkpoint.exists():
        with np.load(saved) as z:
            return z["probabilities"]

    print(f"\n=== TRAINING | {tag} ===", flush=True)

    ssl.seed_all(seed)

    model = ac.HierarchicalTransformer(
        "H_physiological"
    ).to(DEVICE)

    # All strategies start from the same pretrained parameters.
    state = torch.load(
        SOURCE / f"pretrained_{seed}.pt",
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state, strict=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR
    )

    rng = np.random.default_rng(seed + 1000)

    # Define the four HYP/STTC combinations using development data.
    group = (
        2 * y[:, 1].astype(int)
        + y[:, 4].astype(int)
    )

    # Assign group weights only when both HYP and STTC are observed
    known = e[:, 1] & e[:, 4]

    counts = np.bincount(
        group[train_idx][known[train_idx]],
        minlength=4,
    )

    assert np.all(counts > 0)

    prevalence = counts / counts.sum()

    # Initialize the robust objective with equal group mass.
    q = np.full(4, 0.25)

    print("Development group counts:", counts)

    best = float("inf")
    best_state = None
    best_epoch = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()

        epoch_losses = []
        group_sum = np.zeros(4)
        group_n = np.zeros(4)

        # Limit extreme inverse-frequency weights during training.
        if strategy == "balanced":
            weight = 0.25 / prevalence
        elif strategy == "group_dro":
            # Convert target group mass to a per-ECG multiplier
            weight = q / prevalence
        else:
            weight = np.ones(4)

        weight = np.clip(weight, 0.1, 10.0)
        weight /= np.dot(weight, prevalence)

        for idx in ssl.batches(train_idx, True, rng):
            x, valid = ac.batch_data(
                features, offsets, idx
            )

            target = torch.as_tensor(
                y[idx], dtype=torch.float32, device=DEVICE
            )

            mask = torch.as_tensor(
                e[idx], dtype=torch.float32, device=DEVICE
            )

            logits, _ = model(x, valid)

            errors = nn.functional.binary_cross_entropy_with_logits(
                logits, target, reduction="none"
            )

            weights = torch.ones_like(errors)

            # Reweight HYP alone to preserve supervision for other labels.
            g = group[idx]
            use = known[idx]

            # Keep unit weight for ECGs with unknown group membership
            hw = np.ones(len(idx), dtype=np.float32)
            hw[use] = weight[g[use]]

            weights[:, 1] = torch.as_tensor(
                hw, device=DEVICE
            )

            loss = (
                errors * mask * weights
            ).sum() / mask.sum().clamp_min(1)

            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()
            epoch_losses.append(loss.item())

            # Aggregate group risk across the complete training epoch.
            risks = errors[:, 1].detach().cpu().numpy()

            for k in range(4):
                select = use & (g == k)
                group_sum[k] += risks[select].sum()
                group_n[k] += select.sum()

        risks = group_sum / np.maximum(group_n, 1)

        if strategy == "group_dro":
            # Exponentiated-gradient updates emphasize high-loss groups.
            q *= np.exp(0.1 * (risks - risks.max()))
            q /= q.sum()

        # Use identical unweighted stopping loss for every strategy.
        stopping = ssl.supervised_epoch(
            model, features, offsets, stop_idx,
            y, e, np.random.default_rng(12345),
        )

        if not np.isfinite(stopping):
            raise RuntimeError("Invalid stopping loss")

        history.append({
            "epoch": epoch,
            "train": np.mean(epoch_losses),
            "stopping": stopping,
            **{f"risk_{k}": risks[k] for k in range(4)},
            **{f"q_{k}": q[k] for k in range(4)},
        })

        if stopping < best:
            best = stopping
            best_state = ssl.clone_state(model)
            best_epoch = epoch

            ssl.save_model(
                checkpoint,
                {
                    "state_dict": best_state,
                    "strategy": strategy,
                    "seed": seed,
                    "epoch": epoch,
                },
            )

        pd.DataFrame(history).to_csv(
            out / f"{tag}_history.csv", index=False
        )

        print(
            f"{tag} | epoch {epoch}/{EPOCHS} | "
            f"train={np.mean(epoch_losses):.6f} | "
            f"stop={stopping:.6f} | best={best_epoch}",
            flush=True,
        )

    # Restore the epoch with the lowest stopping loss before validation
    model.load_state_dict(best_state)

    p = evaluate(model, features, offsets, val_idx)

    # Measure feature-group dependence through standardized masking.
    interventions = {}

    for name, fields in zip(
        ("P", "QRS", "T"), ssl.GROUPS
    ):
        altered = features.copy()

        # Zero represents the development-standardized feature center.
        altered[:, :, fields] = 0.0

        interventions[name] = evaluate(
            model, altered, offsets, val_idx
        )

        del altered

    temporary = saved.with_suffix(".tmp.npz")

    np.savez_compressed(
        temporary,
        probabilities=p,
        best_epoch=best_epoch,
        **interventions,
    )

    temporary.replace(saved)

    del model, best_state

    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    return p


def main():
    started = time.perf_counter()

    lock = (ROOT / ".lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    # Keep this experiment separate from all original checkpoints.
    import hashlib

    digest = hashlib.sha256(Path(__file__).read_bytes())

    for seed in SEEDS:
        path = SOURCE / f"pretrained_{seed}.pt"
        assert path.exists(), path
        digest.update(path.read_bytes())

    digest.update(str(CACHE.stat().st_mtime_ns).encode())

    from experiments.output_directory import output_directory
    out = output_directory('robust_transformer', digest.hexdigest()[:20])
    out.mkdir(exist_ok=True)

    print("=== U1-F ROBUST TRANSFORMER ===")
    print("Output:", out)
    print("Device:", DEVICE)
    print("Training runs:", len(STRATEGIES) * len(SEEDS))

    if (out / "DONE.txt").exists():
        print("Already complete.")
        return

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

    assert tuple(ssl.CLASSES) == CLASSES
    assert np.isin(folds, np.arange(1, 10)).all()
    assert len(train_idx) == 14953
    assert len(stop_idx) == 2129
    assert len(val_idx) == 2146

    for a, b in (
        (train_idx, stop_idx),
        (train_idx, val_idx),
        (stop_idx, val_idx),
    ):
        assert not np.intersect1d(pid[a], pid[b]).size

    with np.load(CACHE, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ecg_id"], ids)
        features = z["features"].astype(np.float32)
        offsets = z["offsets"].astype(np.int64)

    assert features.shape == (217001, 12, 40)
    assert np.isfinite(features).all()
    assert offsets[0] == 0
    assert offsets[-1] == len(features)
    assert np.all(np.diff(offsets) > 0)

    print("PASS | Cached feature alignment")
    print("PASS | Patient separation")
    print("PASS | Fold 10 excluded")
    print("PASS | All pretrained checkpoints located")

    reports = []
    conditional = []
    interventions = []

    # Interleave strategies by seed so partial runs remain comparable.
    for seed in SEEDS:
        for strategy in STRATEGIES:
            train(
                strategy, seed, features, offsets, y, e,
                train_idx, stop_idx, val_idx, out,
            )

    for strategy in STRATEGIES:
        archives = []

        for seed in SEEDS:
            with np.load(
                out / f"{strategy}_seed{seed}.npz"
            ) as z:
                archives.append({
                    k: z[k] for k in z.files
                })

        seed_p = np.stack([
            a["probabilities"] for a in archives
        ])

        p = seed_p.mean(axis=0)

        np.savez_compressed(
            out / f"{strategy}_ensemble.npz",
            ecg_id=ids[val_idx],
            patient_id=pid[val_idx],
            actual=y[val_idx],
            eligible=e[val_idx],
            classes=np.array(CLASSES),
            probabilities=p,
            seed_probabilities=seed_p,
            seeds=np.array(SEEDS),
        )

        reports.extend(
            summarize(strategy, y[val_idx], e[val_idx], p)
        )

        conditional.extend(
            subgroup(strategy, y[val_idx], e[val_idx], p)
        )

        # Compare HYP score changes with and without annotated STTC.
        for wave in ("P", "QRS", "T"):
            masked = np.mean(
                [a[wave] for a in archives], axis=0
            )

            for status in (0, 1):
                use = (
                    e[val_idx, 1]
                    & e[val_idx, 4]
                    & (y[val_idx, 1] == 1)
                    & (y[val_idx, 4] == status)
                )

                delta = p[use, 1] - masked[use, 1]

                interventions.append({
                    "model": strategy,
                    "wave": wave,
                    "STTC": status,
                    "ECGs": int(use.sum()),
                    "mean_HYP_drop": delta.mean(),
                    "mean_absolute_change": np.abs(delta).mean(),
                    "decision_flips": int(np.sum(
                        (p[use, 1] >= 0.5)
                        != (masked[use, 1] >= 0.5)
                    )),
                })

        for filename, rows in [
            ("classification", reports),
            ("conditional", conditional),
            ("interventions", interventions),
        ]:
            pd.DataFrame(rows).to_csv(
                out / f"{filename}.csv", index=False
            )

    print("\n=== CLASSIFICATION ===")
    frame = pd.DataFrame(reports)
    print(frame.round(6).to_string(index=False))

    print("\n=== CONDITIONAL HYP ===")
    print(pd.DataFrame(conditional).round(6).to_string(index=False))

    print("\n=== MORPHOLOGY INTERVENTIONS ===")
    print(pd.DataFrame(interventions).round(6).to_string(index=False))

    elapsed = (time.perf_counter() - started) / 60

    (out / "DONE.txt").write_text(
        f"Training runs: 15\nElapsed minutes: {elapsed:.3f}\n"
    )

    print("Original checkpoints unchanged.")
    print("Elapsed minutes:", round(elapsed, 2))
    print("DONE |", out)


if __name__ == "__main__":
    main()
