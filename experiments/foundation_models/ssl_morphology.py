"""Pretrain AC15 through masked cardiac morphology reconstruction."""

import fcntl
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
)

from experiments.explainability import x3_combined as x


ac = x.ac
DEVICE = x.DEVICE
SEEDS = x.SEEDS
CLASSES = x.CLASSES

PRETRAIN = 40
FINETUNE = 45
BATCH = 32
LR = 0.0005
DRAWS = 10000

ROOT = Path("results/ssl_morphology_v1")

# Derived physiology fields are masked alongside
# the morphology from which they were calculated.
GROUPS = (
    list(range(0, 6)),
    list(range(6, 24)) + list(range(34, 37)),
    list(range(24, 33)) + list(range(37, 40)),
)


def seed_all(seed):
    """Initialize reproducible model and training randomness."""

    torch.manual_seed(seed)
    np.random.seed(seed)

    if DEVICE.type == "mps":
        torch.mps.manual_seed(seed)


def save_model(path, state):
    """Save a completed model checkpoint atomically."""

    temporary = path.with_suffix(".partial")
    torch.save(state, temporary)
    temporary.replace(path)


def clone_state(model):
    """Preserve model weights independently of training updates."""

    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }


def batches(indices, shuffle, rng):
    """Construct reproducible recording-level minibatches."""

    order = indices.copy()

    if shuffle:
        rng.shuffle(order)

    for start in range(0, len(order), BATCH):
        yield order[start:start + BATCH]


def make_mask(n, rng):
    """Mask complete morphological groups or independent lead regions."""

    # [batch_size x n_leads x n_features]
    mask = np.zeros((n, 12, 40), dtype=bool)

    for i in range(n):
        mode = rng.integers(0, 5)

        if mode < 3:
            # Hide the same waveform group across all leads.
            mask[i][:, GROUPS[mode]] = True

        elif mode == 3:
            # Hide the limb-lead region together.
            mask[i, :6, :] = True

        else:
            # Hide two or three precordial leads.
            count = int(rng.integers(2, 4))

            leads = rng.choice(
                np.arange(6, 12),
                size=count,
                replace=False,
            )

            mask[i, leads, :] = True

    assert mask.any(axis=(1, 2)).all()

    return torch.from_numpy(mask).to(DEVICE)


class MaskedMorphology(nn.Module):
    """Reuse the AC15 encoder for masked morphology prediction."""

    def __init__(self):
        super().__init__()

        self.encoder = ac.HierarchicalTransformer(
            "H_physiological"
        )

        # Learnable replacement for masked morphological features
        self.mask_value = nn.Parameter(
            torch.zeros(40)
        )

        # Decode contextual lead embeddings into morphology
        self.decoder = nn.Sequential(
            nn.Linear(ac.WIDTH, 2 * ac.WIDTH),
            nn.GELU(),
            nn.Linear(2 * ac.WIDTH, 40),
        )

    def forward(self, features, valid, mask):
        # The encoder already aggregates heartbeat sequences
        # into contextualized representations for every lead.
        captured = []

        def capture(module, args, output):
            captured.append(output)

        # Capture contextualized lead representations
        handle = self.encoder.norm.register_forward_hook(
            capture
        )

        try:
            # Replace hidden features consistently across heartbeats
            masked = torch.where(
                mask[:, None, :, :],
                self.mask_value,
                features,
            )

            self.encoder(masked, valid)

        finally:
            # Remove the extraction hook after the forward pass
            handle.remove()

        if len(captured) != 1:
            raise RuntimeError(
                "Unexpected AC15 normalization interface."
            )

        # [batch_size x n_leads x n_features]
        return self.decoder(captured[0])


def morphology_epoch(
    model, features, offsets, indices,
    rng, optimizer=None,
):
    """Train or evaluate reconstruction of hidden morphology."""

    training = optimizer is not None
    model.train(training)

    total = 0.0
    count = 0.0

    with torch.set_grad_enabled(training):
        for batch in batches(indices, training, rng):
            data, valid = ac.batch_data(
                features, offsets, batch
            )

            mask = make_mask(len(batch), rng)

            # Predict the recording-level mean morphology
            # of each lead using only unmasked information.
            weights = valid[:, :, None, None]

            target = (
                data * weights
            ).sum(dim=1) / weights.sum(
                dim=1
            ).clamp_min(1)

            prediction = model(data, valid, mask)

            # Elementwise robust morphology reconstruction loss
            errors = nn.functional.smooth_l1_loss(
                prediction,
                target,
                reduction="none",
            )

            # Restrict reconstruction supervision to hidden features
            numerator = (errors * mask).sum()
            denominator = mask.sum()

            loss = numerator / denominator

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Nonfinite morphology loss."
                )

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                # Clip the global gradient norm to 1.0 before the optimizer step
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

            total += numerator.item()
            count += denominator.item()

    return total / count


def supervised_epoch(
    model, features, offsets, indices,
    targets, eligible, rng, optimizer=None,
):
    """Optimize the original five-label diagnostic task."""

    training = optimizer is not None
    model.train(training)

    total = 0.0
    count = 0.0

    with torch.set_grad_enabled(training):
        for batch in batches(indices, training, rng):
            data, valid = ac.batch_data(
                features, offsets, batch
            )

            y = torch.as_tensor(
                targets[batch],
                dtype=torch.float32,
                device=DEVICE,
            )

            m = torch.as_tensor(
                eligible[batch],
                dtype=torch.float32,
                device=DEVICE,
            )

            logits, _ = model(data, valid)

            errors = (
                nn.functional.binary_cross_entropy_with_logits(
                    logits, y, reduction="none"
                )
            )

            numerator = (errors * m).sum()
            denominator = m.sum().clamp_min(1)

            loss = numerator / denominator

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Nonfinite supervised loss."
                )

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                # Clip the global gradient norm to 1.0 before the optimizer step
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

            total += numerator.item()
            count += denominator.item()

    return total / count


def metrics(y, mask, p):
    """Calculate classwise and macro diagnostic metrics."""

    rows = []

    for k, label in enumerate(CLASSES):
        selected = mask[:, k]

        actual = y[selected, k]
        score = p[selected, k]

        rows.append({
            "class": label,
            "AUROC": roc_auc_score(actual, score),
            "AP": average_precision_score(actual, score),
            "F1": f1_score(
                actual, score >= 0.5,
                zero_division=0,
            ),
        })

    frame = pd.DataFrame(rows)

    macro = frame[["AUROC", "AP", "F1"]].mean()

    frame.loc[len(frame)] = {
        "class": "MACRO",
        **macro.to_dict(),
    }

    return frame


def weighted_metrics(y, mask, p, weights):
    """Compute tied-score-aware weighted AUROC and AP."""

    scores = []

    for k in range(5):
        keep = mask[:, k]

        prob = p[keep, k]
        actual = y[keep, k]

        # Sort diagnostic scores for weighted ranking metrics
        order = np.argsort(
            -prob, kind="stable"
        )

        prob = prob[order]
        actual = actual[order]

        w = weights[:, keep][:, order]

        # Aggregate equal prediction scores before
        # calculating the ROC and precision-recall curves.
        starts = np.r_[
            0,
            np.flatnonzero(
                prob[1:] != prob[:-1]
            ) + 1,
        ]

        # Aggregate weighted positive and negative observations by score
        pos = np.add.reduceat(
            w * actual, starts, axis=1
        )

        neg = np.add.reduceat(
            w * (1 - actual), starts, axis=1
        )

        # Cumulative weighted diagnostic counts
        cp = np.cumsum(pos, axis=1)
        cn = np.cumsum(neg, axis=1)

        P = cp[:, -1]
        N = cn[:, -1]

        auc = (
            pos * (
                N[:, None] - cn + 0.5 * neg
            )
        ).sum(axis=1) / (P * N)

        # Weighted precision at distinct score thresholds
        precision = np.divide(
            cp, cp + cn,
            out=np.zeros_like(cp),
            where=(cp + cn) > 0,
        )

        ap = (
            pos * precision
        ).sum(axis=1) / P

        scores.append(
            np.stack([auc, ap], axis=1)
        )

    scores = np.stack(scores, axis=1)

    return np.concatenate([
        scores.mean(axis=1),
        scores[:, 1],
    ], axis=1)


def paired_statistics(y, mask, patient, predictions, out):
    """Compare SSL with supervised controls by patient bootstrap."""

    print("\n=== SSL PAIRED PATIENT BOOTSTRAP ===")

    names = list(predictions)
    references = [
        n for n in names if n != "C_ssl"
    ]

    _, inverse = np.unique(
        patient, return_inverse=True
    )

    n = inverse.max() + 1

    # Confirm weighted formulas against ordinary
    # sklearn metrics before statistical inference.
    points = {}

    for name, p in predictions.items():
        q = weighted_metrics(
            y, mask, p,
            np.ones((1, len(patient))),
        )[0]

        m = metrics(y, mask, p).set_index("class")

        expected = m.loc[
            ["MACRO", "HYP"],
            ["AUROC", "AP"],
        ].to_numpy().ravel()

        np.testing.assert_allclose(
            q, expected, atol=1e-10
        )

        points[name] = q

    print("PASS | AUROC and AP verified against sklearn")

    point = np.concatenate([
        points["C_ssl"] - points[name]
        for name in references
    ])

    draws = np.empty((
        DRAWS, len(point)
    ))

    rng = np.random.default_rng(20261226)

    for begin in range(0, DRAWS, 64):
        end = min(begin + 64, DRAWS)

        w = rng.multinomial(
            n, np.full(n, 1 / n),
            size=end - begin,
        )[:, inverse].astype(float)

        candidate = weighted_metrics(
            y, mask, predictions["C_ssl"], w
        )

        draws[begin:end] = np.concatenate([
            candidate - weighted_metrics(
                y, mask, predictions[name], w
            )
            for name in references
        ], axis=1)

        if end % 1024 == 0 or end == DRAWS:
            print(f"Bootstrap {end}/{DRAWS}")

    assert np.isfinite(draws).all()

    se = draws.std(axis=0, ddof=1)
    active = se > 1e-12

    if active.any():
        critical = np.quantile(
            np.abs(
                (draws[:, active] - point[active])
                / se[active]
            ).max(axis=1),
            0.95,
        )
    else:
        critical = 0.0

    endpoints = [
        "macro_AUROC",
        "macro_AP",
        "HYP_AUROC",
        "HYP_AP",
    ]

    rows = []

    for i, name in enumerate(references):
        for j, endpoint in enumerate(endpoints):
            k = i * 4 + j

            low = point[k] - critical * se[k]
            high = point[k] + critical * se[k]

            rows.append({
                "candidate": "C_ssl",
                "reference": name,
                "metric": endpoint,
                "difference": point[k],
                "adjusted_lower": low,
                "adjusted_upper": high,
                "significant_gain": low > 0,
                "significant_loss": high < 0,
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        out / "paired_statistics.csv",
        index=False,
    )

    print(result.round(6).to_string(index=False))


def main():
    started = time.perf_counter()

    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / ".lock").open("a")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    source = x.locate()

    digest = hashlib.sha256(
        Path(__file__).read_bytes()
    )

    digest.update(Path(ac.__file__).read_bytes())
    digest.update(str(source).encode())

    cache = source / "beat_features.npz"

    stat = cache.stat()

    digest.update(
        f"{stat.st_size}:{stat.st_mtime_ns}".encode()
    )

    out = Path("results/self_supervised_learning")
    out.mkdir(parents=True, exist_ok=False)

    print("=== SSL1 MORPHOLOGICAL PRETRAINING ===")
    print("Device:", DEVICE)
    print("Output:", out)
    print("Source:", source)

    if (out / "DONE.txt").exists():
        print("Already completed.")
        return

    cohort, folds = x.ml.load_cohort()

    y, eligible = x.ml.load_targets(
        cohort, folds
    )

    eligible = np.asarray(
        eligible, dtype=bool
    )

    y = np.where(
        eligible, y, 0
    ).astype(np.float32)

    assert np.isin(y, [0, 1]).all()

    ids = cohort.ecg_id.to_numpy()
    patients = cohort.patient_id.to_numpy()

    folds = np.asarray(folds)

    train = np.flatnonzero(folds <= 7)
    stop = np.flatnonzero(folds == 8)
    val = np.flatnonzero(folds == 9)

    assert (
        len(train), len(stop), len(val)
    ) == (14953, 2129, 2146)

    assert folds.min() == 1
    assert folds.max() == 9

    for a, b in [
        (train, stop),
        (train, val),
        (stop, val),
    ]:
        assert not np.intersect1d(
            patients[a], patients[b]
        ).size

    with np.load(cache) as z:
        np.testing.assert_array_equal(
            z["ecg_id"], ids
        )

        features = z["features"].astype(np.float32)
        offsets = z["offsets"].astype(np.int64)

    assert features.shape == (217001, 12, 40)
    assert np.isfinite(features).all()
    assert len(offsets) == len(ids) + 1

    # Reproduce the existing frozen AC15 predictions.
    frozen = x.model_for(source, SEEDS[0])

    with torch.inference_mode():
        reproduced, _ = ac.evaluate_model(
            frozen, features, offsets, val[:64]
        )

    with np.load(
        source / "H_physiological_seed42.npz"
    ) as z:
        np.testing.assert_array_equal(
            z["ecg_id"], ids[val]
        )

        np.testing.assert_allclose(
            reproduced,
            z["probabilities"][:64],
            atol=2e-4,
        )

    del frozen

    print("PASS | Original AC15 predictions reproduced")
    print("PASS | Patient separation")
    print("PASS | Fold 10 excluded")
    print("Seeds:", SEEDS)
    print("Pretraining epochs:", PRETRAIN)
    print("Fine-tuning epochs:", FINETUNE)

    strategies = {
        "A_scratch": FINETUNE,
        "B_long_supervised": PRETRAIN + FINETUNE,
        "C_ssl": FINETUNE,
    }

    reports = []

    for seed in SEEDS:
        pretrained = out / f"pretrained_{seed}.pt"

        if not pretrained.exists():
            print(f"\n=== PRETRAINING | seed {seed} ===")

            seed_all(seed)

            model = MaskedMorphology().to(DEVICE)

            optimizer = torch.optim.AdamW(
                model.parameters(), lr=LR
            )

            rng = np.random.default_rng(seed)

            best = float("inf")
            state = None
            history = []

            for epoch in range(1, PRETRAIN + 1):
                loss = morphology_epoch(
                    model,
                    features, offsets, train,
                    rng, optimizer,
                )

                stopping = morphology_epoch(
                    model,
                    features, offsets, stop,
                    np.random.default_rng(271828),
                )

                print(
                    f"SSL | seed {seed} | "
                    f"epoch {epoch}/{PRETRAIN} | "
                    f"train={loss:.6f} | "
                    f"stopping={stopping:.6f}",
                    flush=True,
                )

                history.append({
                    "epoch": epoch,
                    "train": loss,
                    "stopping": stopping,
                })

                if stopping < best:
                    best = stopping
                    state = clone_state(model.encoder)

            assert state is not None

            save_model(pretrained, state)

            pd.DataFrame(history).to_csv(
                out / f"pretraining_history_{seed}.csv",
                index=False,
            )

            del model, optimizer

            print("SAVED | pretrained encoder", seed)

        for name, epochs in strategies.items():
            tag = f"{name}_seed{seed}"
            saved = out / f"{tag}.npz"

            if saved.exists():
                print("REUSED |", tag)

                with np.load(saved) as z:
                    p = z["probabilities"]

            else:
                print(f"\n=== {tag} ===")

                seed_all(seed)

                model = ac.HierarchicalTransformer(
                    "H_physiological"
                ).to(DEVICE)

                if name == "C_ssl":
                    model.load_state_dict(
                        torch.load(
                            pretrained,
                            map_location="cpu",
                            weights_only=True,
                        ),
                        strict=True,
                    )

                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=LR
                )

                # Match minibatch ordering across strategies.
                rng = np.random.default_rng(seed + 1000)

                best = float("inf")
                state = None
                best_epoch = 0
                history = []

                for epoch in range(1, epochs + 1):
                    loss = supervised_epoch(
                        model,
                        features, offsets, train,
                        y, eligible, rng, optimizer,
                    )

                    stopping = supervised_epoch(
                        model,
                        features, offsets, stop,
                        y, eligible, rng,
                    )

                    history.append({
                        "epoch": epoch,
                        "train": loss,
                        "stopping": stopping,
                    })

                    if stopping < best:
                        best = stopping
                        state = clone_state(model)
                        best_epoch = epoch

                    print(
                        f"{tag} | epoch {epoch}/{epochs} | "
                        f"train={loss:.6f} | "
                        f"stopping={stopping:.6f}",
                        flush=True,
                    )

                assert state is not None

                model.load_state_dict(state)

                with torch.inference_mode():
                    p, attention = ac.evaluate_model(
                        model, features, offsets, val
                    )

                assert np.isfinite(p).all()

                save_model(
                    out / f"{tag}.pt",
                    {
                        "state_dict": state,
                        "seed": seed,
                        "variant": "H_physiological",
                        "strategy": name,
                        "epoch": best_epoch,
                    },
                )

                x.save(
                    saved,
                    ecg_id=ids[val],
                    probabilities=p,
                    attention=attention,
                )

                pd.DataFrame(history).to_csv(
                    out / f"{tag}_history.csv",
                    index=False,
                )

                del model, optimizer

            report = metrics(
                y[val], eligible[val], p
            )

            report["strategy"] = name
            report["seed"] = seed

            reports.append(report)

            print(
                report.round(6).to_string(index=False)
            )

            print("SAVED |", tag)

            if DEVICE.type == "mps":
                torch.mps.empty_cache()

    pd.concat(reports).to_csv(
        out / "seed_metrics.csv", index=False
    )

    predictions = {}
    tables = []

    print("\n=== ENSEMBLE RESULTS ===")

    for name in strategies:
        runs = []

        for seed in SEEDS:
            with np.load(
                out / f"{name}_seed{seed}.npz"
            ) as z:
                np.testing.assert_array_equal(
                    z["ecg_id"], ids[val]
                )

                runs.append(z["probabilities"])

        p = np.mean(runs, axis=0)

        predictions[name] = p

        x.save(
            out / f"{name}_ensemble.npz",
            ecg_id=ids[val],
            patient_id=patients[val],
            actual=y[val],
            eligible=eligible[val],
            classes=np.asarray(CLASSES),
            seeds=np.asarray(SEEDS),
            probabilities=p,
            seed_probabilities=np.stack(runs),
        )

    with np.load(
        source / "H_physiological_ensemble.npz"
    ) as z:
        np.testing.assert_array_equal(
            z["ecg_id"], ids[val]
        )

        np.testing.assert_array_equal(
            z["eligible"], eligible[val]
        )

        predictions["D_original_AC15"] = (
            z["probabilities"]
        )

    for name, p in predictions.items():
        table = metrics(
            y[val], eligible[val], p
        )

        table["strategy"] = name
        tables.append(table)

    combined = pd.concat(
        tables, ignore_index=True
    )

    combined.to_csv(
        out / "ensemble_metrics.csv",
        index=False,
    )

    print(
        combined.round(6).to_string(index=False)
    )

    paired_statistics(
        y[val],
        eligible[val],
        patients[val],
        predictions,
        out,
    )

    elapsed = (
        time.perf_counter() - started
    ) / 60

    (out / "DONE.txt").write_text(
        f"Completed 15 diagnostic runs.\n"
        f"Completed 5 pretraining runs.\n"
        f"Elapsed minutes: {elapsed:.2f}\n"
    )

    print("Elapsed minutes:", round(elapsed, 2))
    print("DONE |", out)


if __name__ == "__main__":
    main()
