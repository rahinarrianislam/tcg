"""Compare ordered and symmetry-invariant TCG Transformers."""

import copy
import fcntl
import hashlib
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)

from experiments.commercial_benchmarks import train_multilabel_tcg as ml


ROOT = Path("results/hyp_twelve_lead_v1/tensors")
OUT = Path("results/ac13_invariant_transformer_v1")

LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

CLASSES = tuple(ml.CLASSES)
SEEDS = (42, 43, 44, 45, 46)
VARIANTS = ("ordered", "invariant")

BATCH = 128
EPOCHS = 50
PATIENCE = 9
WIDTH = 64
HEADS = 4
LAYERS = 2
LR = 0.0006
WEIGHT_DECAY = 0.001
DROPOUT = 0.15

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

torch.set_num_threads(2)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if DEVICE.type == "mps":
        torch.mps.manual_seed(seed)


def save_npz(path, **arrays):
    temporary = path.with_suffix(".tmp")

    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)

    temporary.replace(path)


def save_model(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def encode(x, baseline, invariant):
    # Preserve the first four waveform groups in their fitted order.
    x = np.ascontiguousarray(x, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)

    # Align the signed T-wave component parameters
    a = x[..., 8, :]
    c = x[..., 9, :] * [-1.0, 1.0, 1.0]

    # Symmetric and antisymmetric pair coordinates
    difference = a - c
    total = a + c

    if invariant:
        # Six independent entries of the symmetric outer product.
        u, v = np.triu_indices(3)
        extra = difference[..., u] * difference[..., v]
    else:
        # Preserve order information with the same feature dimension.
        extra = np.concatenate(
            [difference, difference * difference],
            axis=-1,
        )

    # Combine ordered morphology and T-wave pair features
    features = np.concatenate(
        [
            x[..., :8, :].reshape(*baseline.shape, 24),
            baseline[..., None],
            total,
            extra,
        ],
        axis=-1,
    )

    # Aggregate beats only after constructing the pair representation.
    return np.concatenate(
        [features.mean(axis=1), features.std(axis=1)],
        axis=-1,
    )


def exchange(x, mask):
    y = x.copy()

    y[..., 8:10, :][mask] = (
        x[..., 8:10, :][mask][:, ::-1, :]
        * [-1.0, 1.0, 1.0]
    )

    return y


def verify_encoding():
    from scipy.special import ndtr

    rng = np.random.default_rng(42013)
    x = rng.normal(size=(12, 11, 10, 3))

    x[..., 8:10, 1] = rng.uniform(
        110, 460, size=(12, 11, 2)
    )

    x[..., 8:10, 2] = rng.uniform(
        5, 120, size=(12, 11, 2)
    )

    baseline = rng.normal(size=(12, 11))
    mask = rng.random((12, 11)) < 0.5
    y = exchange(x, mask)

    t = np.arange(-90, 198) * 1000 / 360

    def waveform(z):
        def atom(a):
            return a[..., 0, None] * ndtr(
                (a[..., 1, None] - t)
                / a[..., 2, None]
            )

        return atom(z[..., 8, :]) - atom(z[..., 9, :])

    np.testing.assert_allclose(
        waveform(x), waveform(y),
        atol=1e-12, rtol=0,
    )

    np.testing.assert_array_equal(exchange(y, mask), x)

    np.testing.assert_array_equal(
        encode(x, baseline, True),
        encode(y, baseline, True),
    )

    if np.array_equal(
        encode(x, baseline, False),
        encode(y, baseline, False),
    ):
        raise RuntimeError("Control failed to preserve ordering.")

    print("PASS | Exact waveform equivalence")
    print("PASS | Exchange involution")
    print("PASS | Exact invariant encoding")
    print("PASS | Order-sensitive control")


class LeadTransformer(nn.Module):
    def __init__(self, features):
        super().__init__()

        # Project lead-level morphology into the embedding space
        self.embedding = nn.Sequential(
            nn.Linear(features, WIDTH),
            nn.GELU(),
            nn.LayerNorm(WIDTH),
        )

        # Learnable lead identity embeddings
        self.lead_embedding = nn.Parameter(
            torch.randn(1, 12, WIDTH) * 0.02
        )

        # Transformer encoder blocks
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=WIDTH,
                nhead=HEADS,
                dim_feedforward=WIDTH * 3,
                dropout=DROPOUT,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(LAYERS)
        ])

        self.norm = nn.LayerNorm(WIDTH)

        # Learnable lead pooling scores
        self.pool = nn.Sequential(
            nn.Linear(WIDTH, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

        # Multilabel diagnostic classification head
        self.classifier = nn.Sequential(
            nn.Linear(WIDTH, WIDTH),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(WIDTH, len(CLASSES)),
        )

    def forward(self, x):
        # [batch_size x n_leads x d_model]
        h = self.embedding(x) + self.lead_embedding

        # Contextualize morphology across leads
        for block in self.blocks:
            h = block(h)

        h = self.norm(h)
        # Attention-weighted lead aggregation
        weights = torch.softmax(self.pool(h), dim=1)
        pooled = (weights * h).sum(dim=1)

        return self.classifier(pooled), weights.squeeze(-1)


def verify_network():
    seed_everything(42)

    model = LeadTransformer(68).to(DEVICE)
    x = torch.randn(8, 12, 68, device=DEVICE)

    logits, attention = model(x)

    if logits.shape != (8, 5):
        raise RuntimeError("Invalid prediction dimensions.")

    if attention.shape != (8, 12):
        raise RuntimeError("Invalid pooling dimensions.")

    loss = logits.square().mean()
    loss.backward()

    for parameter in model.parameters():
        if parameter.grad is None:
            raise RuntimeError("Missing gradient.")

        if not torch.isfinite(parameter.grad).all().item():
            raise RuntimeError("Nonfinite gradient.")

    model.eval()

    with torch.no_grad():
        p, a = model(x)
        q, b = model(x.clone())

    torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)

    print("PASS | Transformer forward pass")
    print("PASS | Transformer backward pass")
    print("PASS | Evaluation reproducibility")
    print("Trainable parameters:", sum(
        p.numel() for p in model.parameters()
    ))


def archive_index():
    if not ROOT.is_dir():
        raise FileNotFoundError(ROOT)

    paths = {}

    for path in ROOT.glob("*.npz"):
        match = re.search(r"(\d+)$", path.stem)

        if match is None:
            continue

        ecg_id = int(match.group(1))

        if ecg_id in paths:
            raise ValueError(f"Duplicate archive {ecg_id}")

        paths[ecg_id] = path

    return paths


def prepare(ids, paths, validation, output):
    cache = output / "features.npz"

    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            np.testing.assert_array_equal(
                saved["ecg_id"], ids
            )

            print("Reusing verified feature cache.")

            return (
                saved["ordered"],
                saved["invariant"],
                saved["ordered_swap"],
                saved["invariant_swap"],
                saved["exchanged"],
            )

    n = len(ids)
    shape = (n, 12, 68)

    ordered = np.empty(shape, dtype=np.float32)
    invariant = np.empty(shape, dtype=np.float32)

    validation_count = int(validation.sum())

    ordered_swap = np.empty(
        (validation_count, 12, 68), dtype=np.float32
    )

    invariant_swap = np.empty_like(ordered_swap)
    exchanged = np.zeros(validation_count, dtype=np.int32)

    j = 0

    for i, ecg_id in enumerate(ids):
        with np.load(
            paths[int(ecg_id)], allow_pickle=False
        ) as archive:

            if int(archive["ecg_id"].item()) != int(ecg_id):
                raise ValueError(f"ECG mismatch {ecg_id}")

            leads = tuple(
                str(v).casefold() for v in archive["leads"]
            )

            if len(set(leads)) != 12:
                raise ValueError(f"Invalid leads {ecg_id}")

            order = [
                leads.index(lead.casefold())
                for lead in LEADS
            ]

            x = np.asarray(
                archive["tensor"][order],
                dtype=np.float64,
            )

            baseline = np.asarray(
                archive["baseline_mV"][order],
                dtype=np.float64,
            )

            converged = archive["converged"][order]

        if (
            x.ndim != 4
            or x.shape[:3] != (12, 10, 3)
            or x.shape[3] < 1
            or baseline.shape != (12, x.shape[3])
            or converged.shape != baseline.shape
        ):
            raise ValueError(f"Invalid tensor {ecg_id}")

        if not (
            np.isfinite(x).all()
            and np.isfinite(baseline).all()
            and converged.all()
        ):
            raise ValueError(f"Invalid fit {ecg_id}")

        x = np.ascontiguousarray(
            x.transpose(0, 3, 1, 2)
        )

        ordered[i] = encode(x, baseline, False)
        invariant[i] = encode(x, baseline, True)

        if validation[i]:
            # Exchange every valid T pair within the original bounds.
            mask = x[..., 9, 2] <= 120.0

            transformed = exchange(x, mask)

            np.testing.assert_array_equal(
                exchange(transformed, mask), x
            )

            ordered_swap[j] = encode(
                transformed, baseline, False
            )

            invariant_swap[j] = encode(
                transformed, baseline, True
            )

            np.testing.assert_array_equal(
                invariant[i], invariant_swap[j]
            )

            exchanged[j] = mask.sum()
            j += 1

        if (i + 1) % 1000 == 0:
            print(f"Prepared {i + 1}/{n}")

    if j != validation_count:
        raise RuntimeError("Validation indexing error.")

    if not exchanged.sum():
        raise RuntimeError("No valid exchanges.")

    for array in (
        ordered, invariant,
        ordered_swap, invariant_swap,
    ):
        if not np.isfinite(array).all():
            raise ValueError("Nonfinite features.")

    save_npz(
        cache,
        ecg_id=ids,
        ordered=ordered,
        invariant=invariant,
        ordered_swap=ordered_swap,
        invariant_swap=invariant_swap,
        exchanged=exchanged,
    )

    return (
        ordered, invariant,
        ordered_swap, invariant_swap, exchanged,
    )


def normalize(x, transformed, development):
    # Estimate preprocessing statistics exclusively on folds 1–7.
    center = x[development].mean(
        axis=0, dtype=np.float64
    )

    scale = x[development].std(
        axis=0, dtype=np.float64
    )

    scale = np.where(scale < 1e-8, 1.0, scale)

    def apply(values):
        return np.clip(
            (values - center) / scale,
            -10.0, 10.0,
        ).astype(np.float32)

    return apply(x), apply(transformed), center, scale


def masked_loss(logits, targets, masks):
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    )

    return (loss * masks).sum() / masks.sum().clamp_min(1)


@torch.no_grad()
def predict(model, values):
    model.eval()
    probabilities = []
    pooling = []

    for start in range(0, len(values), BATCH):
        x = torch.from_numpy(
            values[start:start + BATCH]
        ).to(DEVICE)

        logits, weights = model(x)

        probabilities.append(
            logits.sigmoid().cpu().numpy()
        )

        pooling.append(weights.cpu().numpy())

    return np.concatenate(probabilities), np.concatenate(pooling)


@torch.no_grad()
def stopping_loss(model, x, y, masks, indices):
    model.eval()

    total = 0.0
    denominator = 0.0

    for start in range(0, len(indices), BATCH):
        idx = indices[start:start + BATCH]

        xb = torch.from_numpy(x[idx]).to(DEVICE)
        yb = torch.from_numpy(y[idx]).to(DEVICE)
        mb = torch.from_numpy(masks[idx]).to(DEVICE)

        logits, _ = model(xb)

        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, yb, reduction="none"
        )

        total += (loss * mb).sum().item()
        denominator += mb.sum().item()

    return total / denominator


def train(x, y, masks, train_idx, stop_idx, seed):
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    model = LeadTransformer(x.shape[-1]).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=3
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        # Shuffle training recordings independently each epoch
        permutation = rng.permutation(train_idx)

        for start in range(0, len(permutation), BATCH):
            idx = permutation[start:start + BATCH]

            xb = torch.from_numpy(x[idx]).to(DEVICE)
            yb = torch.from_numpy(y[idx]).to(DEVICE)
            mb = torch.from_numpy(masks[idx]).to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits, _ = model(xb)
            loss = masked_loss(logits, yb, mb)

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True,
            )

            optimizer.step()

        value = stopping_loss(
            model, x, y, masks, stop_idx
        )

        if not np.isfinite(value):
            raise RuntimeError("Nonfinite stopping loss.")

        scheduler.step(value)

        if value < best_loss - 1e-6:
            best_loss = value
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"  Epoch {epoch:02d} | "
                f"stopping={value:.6f} | "
                f"best={best_loss:.6f}"
            )

        if epoch - best_epoch >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError("No valid model checkpoint.")

    model.load_state_dict(best_state)

    return model, best_state, best_epoch, best_loss


def evaluate(y, eligible, probabilities):
    rows = []

    for j, label in enumerate(CLASSES):
        # Restrict evaluation to eligible diagnostic annotations
        use = eligible[:, j]
        actual = y[use, j]
        p = probabilities[use, j]

        if not np.isfinite(p).all():
            raise ValueError("Nonfinite predictions.")

        if np.any((p < 0) | (p > 1)):
            raise ValueError("Invalid probabilities.")

        # Binary diagnostic decisions at the fixed threshold
        prediction = p >= 0.5
        positive = actual == 1
        negative = actual == 0

        tp = int((prediction & positive).sum())
        fp = int((prediction & negative).sum())
        fn = int((~prediction & positive).sum())
        tn = int((~prediction & negative).sum())

        rows.append({
            "class": label,
            "AUROC": roc_auc_score(actual, p),
            "AP": average_precision_score(actual, p),
            "F1": f1_score(
                actual, prediction, zero_division=0
            ),
            "Brier": brier_score_loss(actual, p),
            "recall": tp / max(1, tp + fn),
            "precision": tp / max(1, tp + fp),
            "specificity": tn / max(1, tn + fp),
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
        })

    return pd.DataFrame(rows)


def stability(p, q, a, b, exchanged):
    valid = exchanged > 0

    delta = np.abs(p[valid] - q[valid])
    flips = (p[valid] >= 0.5) != (q[valid] >= 0.5)

    return {
        "tested_ecgs": int(valid.sum()),
        "mean_probability_change": float(delta.mean()),
        "max_probability_change": float(delta.max()),
        "p95_probability_change": float(
            np.percentile(delta, 95)
        ),
        "changed_decisions": int(flips.sum()),
        "decision_flip_pct": float(flips.mean() * 100),
        "changed_ecgs": int(flips.any(axis=1).sum()),
        "ecg_flip_pct": float(
            flips.any(axis=1).mean() * 100
        ),
        "max_pooling_change": float(
            np.abs(a[valid] - b[valid]).max()
        ),
    }


def main():
    start = time.perf_counter()

    OUT.mkdir(parents=True, exist_ok=True)

    lock = (OUT / ".lock").open("a")

    try:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError:
        raise RuntimeError("AC13 is already running.")

    print("=== AC13: INVARIANT TCG TRANSFORMER ===")
    print("Device:", DEVICE)
    print("Seeds:", SEEDS)
    print("Architectures:", VARIANTS)
    print("Planned runs:", len(SEEDS) * len(VARIANTS))

    verify_encoding()
    verify_network()

    cohort, folds = ml.load_cohort()
    targets, eligible = ml.load_targets(cohort, folds)

    ids = cohort.ecg_id.to_numpy(dtype=np.int64)
    patients = cohort.patient_id.to_numpy()

    development = folds <= 7
    stopping = folds == 8
    validation = folds == 9

    if (
        int(development.sum()),
        int(stopping.sum()),
        int(validation.sum()),
    ) != (14953, 2129, 2146):
        raise RuntimeError("Unexpected split sizes.")

    for left, right in (
        (development, stopping),
        (development, validation),
        (stopping, validation),
    ):
        if np.intersect1d(
            patients[left], patients[right]
        ).size:
            raise RuntimeError("Patient leakage.")

    print("\n=== COHORT ===")
    print("Development:", development.sum())
    print("Stopping:", stopping.sum())
    print("Validation:", validation.sum())
    print("PASS | Patient separation")
    print("PASS | Fold 10 excluded")

    paths = archive_index()
    missing = [i for i in ids if int(i) not in paths]

    if missing:
        raise FileNotFoundError(
            f"Missing tensor archives: {missing[:10]}"
        )

    print("PASS | All tensor archives located")

    digest = hashlib.sha256(Path(__file__).read_bytes())

    for array in (ids, patients, folds, targets, eligible):
        digest.update(np.ascontiguousarray(array).tobytes())

    # Include archive metadata to invalidate stale feature caches.
    for ecg_id in ids:
        path = paths[int(ecg_id)]
        stat = path.stat()
        digest.update(
            f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode()
        )

    fingerprint = digest.hexdigest()[:20]
    from experiments.output_directory import output_directory
    output = output_directory('invariant_transformer', fingerprint)
    output.mkdir(exist_ok=True)

    print("Output:", output)

    configuration = {
        "fingerprint": fingerprint,
        "seeds": SEEDS,
        "variants": VARIANTS,
        "leads": LEADS,
        "classes": CLASSES,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": str(DEVICE),
        "batch_size": BATCH,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "width": WIDTH,
        "heads": HEADS,
        "layers": LAYERS,
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "dropout": DROPOUT,
        "threshold": 0.5,
    }

    (output / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    if (output / "DONE.txt").exists():
        print("Existing completed experiment:", output)
        print(pd.read_csv(
            output / "ensemble_results.csv"
        ).to_string(index=False))
        return

    ordered, invariant, ordered_swap, invariant_swap, exchanged = (
        prepare(ids, paths, validation, output)
    )

    print("\n=== REPRESENTATION VERIFICATION ===")
    print("Ordered shape:", ordered.shape)
    print("Invariant shape:", invariant.shape)
    print("Exchanged lead-beats:", exchanged.sum())
    print("ECGs with valid exchange:", (exchanged > 0).sum())

    np.testing.assert_array_equal(
        invariant[validation], invariant_swap
    )

    print("PASS | Exact validation feature invariance")

    data = {}

    for name, original, modified in (
        ("ordered", ordered, ordered_swap),
        ("invariant", invariant, invariant_swap),
    ):
        x, swapped, center, scale = normalize(
            original, modified, development
        )

        data[name] = (x, swapped)

        save_npz(
            output / f"{name}_normalization.npz",
            center=center,
            scale=scale,
        )

    np.testing.assert_array_equal(
        data["invariant"][0][validation],
        data["invariant"][1],
    )

    y = targets.astype(np.float32)
    masks = eligible.astype(np.float32)

    train_idx = np.flatnonzero(development)
    stop_idx = np.flatnonzero(stopping)

    seed_rows = []
    stability_rows = []

    predictions = {name: [] for name in VARIANTS}
    transformed_predictions = {name: [] for name in VARIANTS}
    pooling = {name: [] for name in VARIANTS}
    transformed_pooling = {name: [] for name in VARIANTS}

    completed = 0
    total = len(VARIANTS) * len(SEEDS)

    for seed in SEEDS:
        for name in VARIANTS:
            checkpoint = output / f"{name}_seed{seed}.npz"
            model_path = output / f"{name}_seed{seed}.pt"

            x, swapped = data[name]

            print(f"\n=== {name} | seed {seed} ===")

            if checkpoint.exists() and model_path.exists():
                with np.load(
                    checkpoint, allow_pickle=False
                ) as saved:
                    np.testing.assert_array_equal(
                        saved["ecg_id"], ids[validation]
                    )

                    p = saved["probabilities"]
                    q = saved["transformed"]
                    a = saved["pooling"]
                    b = saved["transformed_pooling"]
                    epoch = int(saved["epoch"].item())
                    loss = float(saved["loss"].item())

                print("Reused checkpoint.")

            else:
                model, state, epoch, loss = train(
                    x, y, masks, train_idx, stop_idx, seed
                )

                p, a = predict(model, x[validation])
                q, b = predict(model, swapped)

                save_model(model_path, {
                    "state_dict": state,
                    "configuration": configuration,
                    "variant": name,
                    "seed": seed,
                    "epoch": epoch,
                })

                save_npz(
                    checkpoint,
                    ecg_id=ids[validation],
                    probabilities=p,
                    transformed=q,
                    pooling=a,
                    transformed_pooling=b,
                    epoch=epoch,
                    loss=loss,
                )

                del model, state

                if DEVICE.type == "mps":
                    torch.mps.empty_cache()

            metrics = evaluate(
                targets[validation],
                eligible[validation],
                p,
            )

            check = stability(p, q, a, b, exchanged)

            if name == "invariant":
                if (
                    check["max_probability_change"] > 1e-6
                    or check["max_pooling_change"] > 1e-6
                    or check["changed_decisions"] != 0
                ):
                    raise RuntimeError(
                        "Invariant prediction check failed."
                    )

            predictions[name].append(p)
            transformed_predictions[name].append(q)
            pooling[name].append(a)
            transformed_pooling[name].append(b)

            seed_rows.append({
                "model": name,
                "seed": seed,
                "epoch": epoch,
                "stopping_loss": loss,
                "macro_AUROC": metrics.AUROC.mean(),
                "macro_AP": metrics.AP.mean(),
                "macro_F1": metrics.F1.mean(),
                "macro_Brier": metrics.Brier.mean(),
            })

            stability_rows.append({
                "model": name,
                "seed": seed,
                **check,
            })

            pd.DataFrame(seed_rows).to_csv(
                output / "seed_metrics.csv", index=False
            )

            pd.DataFrame(stability_rows).to_csv(
                output / "seed_invariance.csv", index=False
            )

            completed += 1
            elapsed = (time.perf_counter() - start) / 60

            print(
                f"SAVED {completed}/{total} | "
                f"{name} | seed {seed} | "
                f"AUROC={metrics.AUROC.mean():.6f} | "
                f"AP={metrics.AP.mean():.6f} | "
                f"flips={check['changed_decisions']} | "
                f"elapsed={elapsed:.2f} min"
            )

    overall = []
    per_class = []
    invariance = []

    for name in VARIANTS:
        p = np.mean(
            predictions[name], axis=0, dtype=np.float64
        )

        q = np.mean(
            transformed_predictions[name],
            axis=0, dtype=np.float64,
        )

        a = np.mean(pooling[name], axis=0)
        b = np.mean(transformed_pooling[name], axis=0)

        metrics = evaluate(
            targets[validation], eligible[validation], p
        )

        metrics.insert(0, "model", name)
        per_class.append(metrics)

        overall.append({
            "model": name,
            "macro_AUROC": metrics.AUROC.mean(),
            "macro_AP": metrics.AP.mean(),
            "macro_F1": metrics.F1.mean(),
            "macro_Brier": metrics.Brier.mean(),
            "macro_recall": metrics.recall.mean(),
            "macro_precision": metrics.precision.mean(),
        })

        check = stability(p, q, a, b, exchanged)

        if name == "invariant" and (
            check["changed_decisions"] != 0
            or check["max_probability_change"] > 1e-6
        ):
            raise RuntimeError("Ensemble invariance failure.")

        invariance.append({"model": name, **check})

        save_npz(
            output / f"{name}_ensemble.npz",
            ecg_id=ids[validation],
            patient_id=patients[validation],
            actual=targets[validation],
            eligible=eligible[validation],
            classes=np.asarray(CLASSES),
            seeds=np.asarray(SEEDS),
            probabilities=p,
            transformed=q,
            seed_probabilities=np.stack(predictions[name]),
            pooling=a,
            transformed_pooling=b,
            exchanged=exchanged,
        )

    overall = pd.DataFrame(overall)
    per_class = pd.concat(per_class, ignore_index=True)
    invariance = pd.DataFrame(invariance)

    overall.to_csv(
        output / "ensemble_results.csv", index=False
    )

    per_class.to_csv(
        output / "per_class_results.csv", index=False
    )

    invariance.to_csv(
        output / "invariance_results.csv", index=False
    )

    print("\n=== AC13 ENSEMBLE RESULTS ===")
    print(overall.round(6).to_string(index=False))

    print("\n=== EXACT SYMMETRY RESULTS ===")
    print(invariance.round(9).to_string(index=False))

    print("\n=== PER-CLASS RESULTS ===")
    print(per_class.round(6).to_string(index=False))

    print("\n=== FIVE-SEED STABILITY ===")
    print(
        pd.DataFrame(seed_rows)
        .groupby("model")[
            ["macro_AUROC", "macro_AP", "macro_F1"]
        ]
        .agg(["mean", "std"])
        .round(6)
        .to_string()
    )

    elapsed = (time.perf_counter() - start) / 60

    (output / "DONE.txt").write_text(
        f"Completed training runs: {completed}\n"
        f"Elapsed minutes: {elapsed:.3f}\n"
        "Fold 10 excluded.\n"
    )

    print(f"\nElapsed: {elapsed:.2f} minutes")
    print("Original tensors unchanged.")
    print("DONE |", output)


if __name__ == "__main__":
    main()
