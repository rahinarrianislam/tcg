"""Evaluate hierarchical attention across TCG beats, leads and waveform groups."""

import fcntl
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from experiments.representation import ac13_invariant_transformer as ac
from experiments.representation import ac14_geometry as geo
from experiments.commercial_benchmarks import train_multilabel_tcg as ml


ROOT = Path("results/ac15_hierarchical_v1")

CONTROL = Path(
    'results/invariant_transformer'
)

VARIANTS = (
    "B_beat",
    "C_temporal",
    "D_spatial",
    "E_hierarchical",
    "F_morphology",
    "G_diagnostic",
    "H_physiological",
)

SEEDS = (42, 43, 44, 45, 46)
DEVICE = ac.DEVICE

WIDTH = 48
HEADS = 4
BATCH = 32
EPOCHS = 45
PATIENCE = 8
LR = 0.0005
DROPOUT = 0.15
MAX_BEATS = 33

torch.set_num_threads(2)


def encode_beats(x, baseline):
    # Retain separate beats and construct an invariant T-wave pair.
    a = x[..., 8, :]
    b = x[..., 9, :] * [-1.0, 1.0, 1.0]

    d = a - b
    u, v = np.triu_indices(3)

    # Exchange-invariant T-wave pair representation
    pair = np.concatenate(
        [a + b, d[..., u] * d[..., v]],
        axis=-1,
    )

    # Combine waveform morphology and baseline voltage
    core = np.concatenate(
        [
            x[..., :8, :].reshape(*baseline.shape, 24),
            pair,
            baseline[..., None],
        ],
        axis=-1,
    )

    # Derive complementary morphology from reconstructed voltage.
    waveform = geo.decode(x)

    # Fixed QRS and late-wave reconstruction windows
    qrs = waveform[..., 68:120]
    late = waveform[..., 130:260]

    # Voltage extrema, peak-to-peak amplitude and RMS features
    physiology = np.stack(
        [
            qrs.max(axis=-1),
            qrs.min(axis=-1),
            np.ptp(qrs, axis=-1),
            late.max(axis=-1),
            late.min(axis=-1),
            np.sqrt(np.mean(late ** 2, axis=-1)),
        ],
        axis=-1,
    )

    # Append QRS and late-window measurements to each lead's beat features
    features = np.concatenate(
        [core, physiology], axis=-1
    )

    return np.ascontiguousarray(
        features.transpose(1, 0, 2),
        dtype=np.float32,
    )


def prepare(ids, paths, development, output):
    cache = output / "beat_features.npz"

    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            np.testing.assert_array_equal(
                z["ecg_id"], ids
            )

            print("Reusing individual-beat feature cache.")

            return (
                z["features"],
                z["offsets"],
            )

    pieces = []
    offsets = [0]

    count = 0
    total = np.zeros((12, 40), dtype=np.float64)
    squared = np.zeros_like(total)

    start = time.perf_counter()

    for i, ecg_id in enumerate(ids):
        x, baseline = geo.read_tensor(
            paths[int(ecg_id)], ecg_id
        )

        features = encode_beats(x, baseline)

        if (
            features.ndim != 3
            or features.shape[1:] != (12, 40)
            or not 1 <= len(features) <= MAX_BEATS
        ):
            raise ValueError(
                f"Unexpected features for ECG {ecg_id}"
            )

        if not np.isfinite(features).all():
            raise ValueError("Nonfinite beat features.")

        if i < 10:
            # Verify that valid T exchanges preserve the complete encoding.
            mask = x[..., 9, 2] <= 120.0
            alternative = ac.exchange(x, mask)

            np.testing.assert_allclose(
                features,
                encode_beats(alternative, baseline),
                atol=1e-5,
                rtol=1e-6,
            )

        if development[i]:
            values = features.astype(np.float64)

            total += values.sum(axis=0)
            squared += (values ** 2).sum(axis=0)
            count += len(values)

        pieces.append(features)
        offsets.append(offsets[-1] + len(features))

        if (i + 1) % 500 == 0:
            elapsed = (
                time.perf_counter() - start
            ) / 60

            eta = elapsed / (i + 1) * (
                len(ids) - i - 1
            )

            print(
                f"PREPARED {i + 1}/{len(ids)} | "
                f"{elapsed:.2f} min | ETA {eta:.2f} min"
            )

    # Standardize each lead using development beats exclusively.
    center = total / count

    variance = np.maximum(
        squared / count - center ** 2,
        0,
    )

    scale = np.sqrt(variance)
    scale[scale < 1e-7] = 1.0

    features = np.concatenate(pieces, axis=0)
    del pieces

    offsets = np.asarray(offsets, dtype=np.int64)

    # Transform in chunks to limit peak memory consumption.
    for start in range(0, len(features), 4096):
        block = features[start:start + 4096]

        features[start:start + 4096] = np.clip(
            (block - center) / scale,
            -10,
            10,
        ).astype(np.float32)

    if not np.isfinite(features).all():
        raise ValueError("Invalid normalized features.")

    ac.save_npz(
        cache,
        ecg_id=ids,
        features=features,
        offsets=offsets,
        center=center,
        scale=scale,
    )

    print("PASS | Individual beat encoding")
    print("PASS | Sampled T-wave exchange invariance")
    print("PASS | Development-only normalization")
    print("Total beats:", len(features))

    return features, offsets


def layer():
    return nn.TransformerEncoderLayer(
        d_model=WIDTH,
        nhead=HEADS,
        dim_feedforward=WIDTH * 3,
        dropout=DROPOUT,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )


class HierarchicalTransformer(nn.Module):
    def __init__(self, variant):
        super().__init__()

        self.variant = variant

        self.temporal = variant in (
            "C_temporal",
            "E_hierarchical",
            "F_morphology",
            "G_diagnostic",
            "H_physiological",
        )

        self.spatial = variant in (
            "D_spatial",
            "E_hierarchical",
            "F_morphology",
            "G_diagnostic",
            "H_physiological",
        )

        self.morphology = variant in (
            "F_morphology",
            "G_diagnostic",
            "H_physiological",
        )

        self.diagnostic = variant in (
            "G_diagnostic",
            "H_physiological",
        )

        self.physiology = variant == "H_physiological"

        self.lead_embedding = nn.Parameter(
            torch.randn(1, 12, WIDTH) * 0.02
        )

        if self.morphology:
            # P, Q, R and S each have six parameters.
            # The invariant T-wave embedding has nine.
            self.wave_encoders = nn.ModuleList([
                nn.Linear(size, WIDTH)
                for size in (6, 6, 6, 6, 9)
            ])

            self.wave_embedding = nn.Parameter(
                torch.randn(1, 5, WIDTH) * 0.02
            )

            self.wave_attention = layer()

            self.wave_pool = nn.Linear(WIDTH, 1)

            self.baseline_encoder = nn.Linear(1, WIDTH)

        else:
            self.beat_encoder = nn.Sequential(
                nn.Linear(34, WIDTH),
                nn.GELU(),
                nn.LayerNorm(WIDTH),
            )

        if self.physiology:
            self.physiology_encoder = nn.Sequential(
                nn.Linear(6, WIDTH),
                nn.GELU(),
                nn.Linear(WIDTH, WIDTH),
            )

        if self.temporal:
            self.position = nn.Parameter(
                torch.randn(1, MAX_BEATS, WIDTH) * 0.02
            )

            self.temporal_attention = layer()
            self.beat_pool = nn.Linear(WIDTH, 1)

        if self.spatial:
            self.lead_attention = layer()

        self.norm = nn.LayerNorm(WIDTH)

        if self.diagnostic:
            # Each diagnostic class learns a separate lead query.
            self.queries = nn.Parameter(
                torch.randn(1, 5, WIDTH) * 0.02
            )

            self.query_attention = nn.MultiheadAttention(
                WIDTH,
                HEADS,
                dropout=DROPOUT,
                batch_first=True,
            )

            self.query_norm = nn.LayerNorm(WIDTH)

            self.classifiers = nn.ModuleList([
                nn.Linear(WIDTH, 1)
                for _ in range(5)
            ])

        else:
            self.lead_pool = nn.Linear(WIDTH, 1)

            self.classifier = nn.Sequential(
                nn.Linear(WIDTH, WIDTH),
                nn.GELU(),
                nn.Dropout(DROPOUT),
                nn.Linear(WIDTH, 5),
            )

    def forward(self, x, valid):
        # [batch_size x n_beats x n_leads x n_features]
        batch, beats, leads, fields = x.shape

        if self.morphology:
            # Separate the five morphological waveform groups
            groups = torch.split(
                x[..., :33],
                [6, 6, 6, 6, 9],
                dim=-1,
            )

            # Encode waveform groups independently
            h = torch.stack(
                [
                    encoder(group)
                    for encoder, group in zip(
                        self.wave_encoders, groups
                    )
                ],
                dim=-2,
            )

            # [batch_size * n_beats * n_leads x n_groups x d_model]
            h = h.reshape(-1, 5, WIDTH)

            # Contextualize waveform groups within each lead-beat
            h = self.wave_attention(
                h + self.wave_embedding
            )

            # Pool the five wave tokens within each beat and lead
            weights = torch.softmax(
                self.wave_pool(h), dim=1
            )

            h = (h * weights).sum(dim=1)

            h = h.reshape(
                batch, beats, leads, WIDTH
            )

            # Incorporate fitted baseline voltage
            h = h + self.baseline_encoder(
                x[..., 33:34]
            )

        else:
            h = self.beat_encoder(x[..., :34])

        # Incorporate reconstructed physiological features
        if self.physiology:
            h = h + self.physiology_encoder(
                x[..., 34:40]
            )

        # Process heartbeat sequences independently for each lead.
        h = h.permute(
            0, 2, 1, 3
        ).reshape(batch * leads, beats, WIDTH)

        # Broadcast heartbeat validity across leads
        mask = valid[:, None, :].expand(
            batch, leads, beats
        ).reshape(batch * leads, beats)

        if self.temporal:
            # Temporal position embeddings
            h = h + self.position[:, :beats]

            # Temporal attention over valid heartbeats
            h = self.temporal_attention(
                h, src_key_padding_mask=~mask
            )

            scores = self.beat_pool(h).squeeze(-1)
            # Exclude padded beats from temporal pooling
            scores = scores.masked_fill(~mask, -1e9)

            weights = torch.softmax(scores, dim=1)

            h = (
                h * weights.unsqueeze(-1)
            ).sum(dim=1)

        else:
            h = (
                h * mask.unsqueeze(-1)
            ).sum(dim=1) / mask.sum(
                dim=1, keepdim=True
            ).clamp_min(1)

        # [batch_size x n_leads x d_model]
        h = h.reshape(batch, leads, WIDTH)
        h = h + self.lead_embedding

        # Spatial attention across ECG leads
        if self.spatial:
            h = self.lead_attention(h)

        h = self.norm(h)

        if self.diagnostic:
            # Class-specific diagnostic query embeddings
            queries = self.queries.expand(
                batch, -1, -1
            )

            # Diagnostic cross-attention over lead representations
            attended, weights = self.query_attention(
                queries,
                h,
                h,
                need_weights=True,
            )

            attended = self.query_norm(
                attended + queries
            )

            # Independent diagnostic readout heads
            logits = torch.cat(
                [
                    head(attended[:, i])
                    for i, head in enumerate(
                        self.classifiers
                    )
                ],
                dim=1,
            )

        else:
            # Share one lead weighting across all five diagnoses
            weights = torch.softmax(
                self.lead_pool(h).squeeze(-1),
                dim=1,
            )

            # Shared lead representation for the non-query control
            pooled = (
                h * weights.unsqueeze(-1)
            ).sum(dim=1)

            logits = self.classifier(pooled)

            # Broadcast shared lead weights across diagnostic classes
            weights = weights[:, None, :].expand(
                -1, 5, -1
            )

        return logits, weights


def verify_models():
    ac.seed_everything(42)

    print("\n=== NETWORK VERIFICATION ===")

    for name in VARIANTS:
        model = HierarchicalTransformer(name).to(DEVICE)

        x = torch.randn(
            4, 9, 12, 40, device=DEVICE
        )

        valid = (
            torch.arange(9, device=DEVICE)[None, :]
            < torch.tensor(
                [1, 4, 7, 9], device=DEVICE
            )[:, None]
        )

        logits, weights = model(x, valid)

        if logits.shape != (4, 5):
            raise RuntimeError("Invalid classifier shape.")

        if weights.shape != (4, 5, 12):
            raise RuntimeError("Invalid attention shape.")

        logits.square().mean().backward()

        for parameter in model.parameters():
            if (
                parameter.grad is None
                or not torch.isfinite(
                    parameter.grad
                ).all().item()
            ):
                raise RuntimeError(
                    f"Gradient failure in {name}"
                )

        model.eval()

        with torch.no_grad():
            p, a = model(x, valid)

            changed = torch.where(
                valid[:, :, None, None],
                x,
                torch.full_like(x, 7.0),
            )

            q, b = model(changed, valid)

            torch.testing.assert_close(
                p, q, atol=1e-4, rtol=1e-4
            )

            torch.testing.assert_close(
                a, b, atol=1e-4, rtol=1e-4
            )

        parameters = sum(
            p.numel() for p in model.parameters()
        )

        print(
            f"PASS | {name} | "
            f"{parameters:,} parameters | "
            "gradients and padding"
        )

        del model

    if DEVICE.type == "mps":
        torch.mps.empty_cache()


def batch_data(features, offsets, idx):
    # Dynamically pad each minibatch to its own longest recording.
    lengths = offsets[idx + 1] - offsets[idx]

    maximum = int(lengths.max())

    x = np.zeros(
        (len(idx), maximum, 12, 40),
        dtype=np.float32,
    )

    for j, i in enumerate(idx):
        x[j, :lengths[j]] = features[
            offsets[i]:offsets[i + 1]
        ]

    valid = (
        np.arange(maximum)[None, :]
        < lengths[:, None]
    )

    return (
        torch.from_numpy(x).to(DEVICE),
        torch.from_numpy(valid).to(DEVICE),
    )


@torch.no_grad()
def evaluate_model(
    model, features, offsets, idx,
    targets=None, masks=None,
):
    model.eval()

    predictions = []
    attentions = []

    numerator = 0.0
    denominator = 0.0

    for begin in range(0, len(idx), BATCH):
        subset = idx[begin:begin + BATCH]

        x, valid = batch_data(
            features, offsets, subset
        )

        logits, weights = model(x, valid)

        if targets is not None:
            y = torch.from_numpy(
                targets[subset]
            ).to(DEVICE)

            m = torch.from_numpy(
                masks[subset]
            ).to(DEVICE)

            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, y, reduction="none"
            )

            numerator += (loss * m).sum().item()
            denominator += m.sum().item()

        else:
            predictions.append(
                logits.sigmoid().cpu().numpy()
            )

            attentions.append(
                weights.cpu().numpy()
            )

    if targets is not None:
        return numerator / denominator

    return (
        np.concatenate(predictions),
        np.concatenate(attentions),
    )


def train(
    name,
    seed,
    features,
    offsets,
    targets,
    masks,
    train_idx,
    stop_idx,
):
    ac.seed_everything(seed)

    rng = np.random.default_rng(seed)

    model = HierarchicalTransformer(
        name
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=0.001,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=3,
        factor=0.5,
    )

    best = float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()

        permutation = rng.permutation(train_idx)

        for begin in range(
            0, len(permutation), BATCH
        ):
            idx = permutation[begin:begin + BATCH]

            x, valid = batch_data(
                features, offsets, idx
            )

            y = torch.from_numpy(
                targets[idx]
            ).to(DEVICE)

            m = torch.from_numpy(
                masks[idx]
            ).to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits, _ = model(x, valid)

            loss = ac.masked_loss(
                logits, y, m
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
                error_if_nonfinite=True,
            )

            optimizer.step()

        stopping = evaluate_model(
            model,
            features,
            offsets,
            stop_idx,
            targets,
            masks,
        )

        if not np.isfinite(stopping):
            raise RuntimeError("Nonfinite stopping loss.")

        scheduler.step(stopping)

        history.append({
            "epoch": epoch,
            "stopping_loss": stopping,
            "lr": optimizer.param_groups[0]["lr"],
        })

        if stopping < best - 1e-6:
            best = stopping
            best_epoch = epoch

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"  Epoch {epoch:02d} | "
                f"stopping={stopping:.6f} | "
                f"best={best:.6f}"
            )

        if epoch - best_epoch >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError("No successful epoch.")

    model.load_state_dict(best_state)

    return (
        model,
        best_state,
        best_epoch,
        best,
        pd.DataFrame(history),
    )


def summarize(name, y, mask, p):
    metrics = ac.evaluate(y, mask, p)

    hyp = metrics[
        metrics["class"] == "HYP"
    ].iloc[0]

    mi = metrics[
        metrics["class"] == "MI"
    ].iloc[0]

    return {
        "model": name,
        "macro_AUROC": metrics.AUROC.mean(),
        "macro_AP": metrics.AP.mean(),
        "macro_F1": metrics.F1.mean(),
        "macro_Brier": metrics.Brier.mean(),
        "HYP_AUROC": hyp.AUROC,
        "HYP_AP": hyp.AP,
        "HYP_F1": hyp.F1,
        "HYP_recall": hyp.recall,
        "MI_AUROC": mi.AUROC,
        "MI_AP": mi.AP,
    }


def main():
    start = time.perf_counter()

    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / ".lock").open("a")

    try:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError:
        raise RuntimeError("AC15 already running.")

    print("=== AC15 HIERARCHICAL TCG TRANSFORMER ===")
    print("Device:", DEVICE)
    print("New architectures:", len(VARIANTS))
    print("Seeds:", SEEDS)
    print("Planned new runs:", len(VARIANTS) * len(SEEDS))

    verify_models()

    cohort, folds = ml.load_cohort()
    targets, eligible = ml.load_targets(cohort, folds)

    ids = cohort.ecg_id.to_numpy(dtype=np.int64)
    patients = cohort.patient_id.to_numpy()

    development = folds <= 7
    stopping = folds == 8
    validation = folds == 9

    if (
        development.sum(),
        stopping.sum(),
        validation.sum(),
    ) != (14953, 2129, 2146):
        raise ValueError("Cohort mismatch.")

    for a, b in (
        (development, stopping),
        (development, validation),
        (stopping, validation),
    ):
        if np.intersect1d(
            patients[a], patients[b]
        ).size:
            raise ValueError("Patient leakage.")

    print("\n=== COHORT VERIFICATION ===")
    print("ECGs:", len(ids))
    print("Patients:", len(np.unique(patients)))
    print("PASS | Patient separation")
    print("PASS | Fold 10 excluded")

    paths = ac.archive_index()

    if any(int(i) not in paths for i in ids):
        raise FileNotFoundError("Missing tensor archives.")

    # Invalidate cached experiments after code or archive changes.
    digest = hashlib.sha256(Path(__file__).read_bytes())

    for module in (ac, geo, ml):
        digest.update(
            Path(module.__file__).read_bytes()
        )

    for array in (
        ids, patients, folds, targets, eligible
    ):
        digest.update(
            np.ascontiguousarray(array).tobytes()
        )

    for ecg_id in ids:
        stat = paths[int(ecg_id)].stat()

        digest.update(
            f"{ecg_id}:{stat.st_size}:{stat.st_mtime_ns}".encode()
        )

    output = Path("results/physiological_transformer")
    output.mkdir(parents=True, exist_ok=False)

    print("Output:", output)

    if (output / "DONE.txt").exists():
        print(
            pd.read_csv(
                output / "ensemble_results.csv"
            ).to_string(index=False)
        )
        print("DONE |", output)
        return

    configuration = {
        "variants": VARIANTS,
        "seeds": SEEDS,
        "width": WIDTH,
        "heads": HEADS,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "batch": BATCH,
        "lr": LR,
        "dropout": DROPOUT,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": str(DEVICE),
        "classes": list(ml.CLASSES),
        "control": str(CONTROL),
    }

    (output / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    # Reuse the completed AC13 benchmark after exact alignment checks.
    with np.load(
        CONTROL / "invariant_ensemble.npz",
        allow_pickle=False,
    ) as z:
        for key, expected in (
            ("ecg_id", ids[validation]),
            ("patient_id", patients[validation]),
            ("actual", targets[validation]),
            ("eligible", eligible[validation]),
            ("classes", np.asarray(ml.CLASSES)),
            ("seeds", np.asarray(SEEDS)),
        ):
            np.testing.assert_array_equal(
                z[key], expected
            )

        control = z["probabilities"].copy()

    print("PASS | AC13 control alignment")

    features, offsets = prepare(
        ids, paths, development, output
    )

    if (
        offsets[0] != 0
        or offsets[-1] != len(features)
        or len(offsets) != len(ids) + 1
        or np.diff(offsets).min() < 1
        or np.diff(offsets).max() > MAX_BEATS
    ):
        raise RuntimeError("Beat offset validation failed.")

    print("Features:", features.shape)
    print("Maximum beats:", np.diff(offsets).max())

    y = targets.astype(np.float32)
    masks = eligible.astype(np.float32)

    train_idx = np.flatnonzero(development)
    stop_idx = np.flatnonzero(stopping)
    val_idx = np.flatnonzero(validation)

    results = {name: [] for name in VARIANTS}
    rows = []

    total = len(VARIANTS) * len(SEEDS)
    completed = 0
    new_runs = 0

    clock = time.perf_counter()

    for seed in SEEDS:
        for name in VARIANTS:
            tag = f"{name}_seed{seed}"

            path = output / f"{tag}.npz"
            model_path = output / f"{tag}.pt"

            print(f"\n=== {tag} ===")

            if path.exists() and model_path.exists():
                with np.load(path, allow_pickle=False) as z:
                    np.testing.assert_array_equal(
                        z["ecg_id"], ids[validation]
                    )

                    p = z["probabilities"]
                    attention = z["attention"]
                    epoch = int(z["epoch"].item())
                    loss = float(z["loss"].item())

                print("Reused completed checkpoint.")

            else:
                model, state, epoch, loss, history = train(
                    name,
                    seed,
                    features,
                    offsets,
                    y,
                    masks,
                    train_idx,
                    stop_idx,
                )

                p, attention = evaluate_model(
                    model,
                    features,
                    offsets,
                    val_idx,
                )

                if (
                    not np.isfinite(p).all()
                    or not np.isfinite(attention).all()
                ):
                    raise RuntimeError("Nonfinite predictions.")

                history.to_csv(
                    output / f"{tag}_history.csv",
                    index=False,
                )

                ac.save_model(
                    model_path,
                    {
                        "state_dict": state,
                        "variant": name,
                        "seed": seed,
                        "configuration": configuration,
                        "epoch": epoch,
                    },
                )

                ac.save_npz(
                    path,
                    ecg_id=ids[validation],
                    probabilities=p,
                    attention=attention,
                    epoch=epoch,
                    loss=loss,
                )

                new_runs += 1

                del model, state

                if DEVICE.type == "mps":
                    torch.mps.empty_cache()

            results[name].append((p, attention))

            row = summarize(
                name,
                targets[validation],
                eligible[validation],
                p,
            )

            row.update({
                "seed": seed,
                "best_epoch": epoch,
                "stopping_loss": loss,
            })

            rows.append(row)

            pd.DataFrame(rows).to_csv(
                output / "seed_metrics.csv",
                index=False,
            )

            completed += 1

            elapsed = (
                time.perf_counter() - clock
            ) / 60

            eta = (
                elapsed / max(new_runs, 1)
                * (total - completed)
            )

            print(
                f"SAVED {completed}/{total} | {tag} | "
                f"AUROC={row['macro_AUROC']:.6f} | "
                f"AP={row['macro_AP']:.6f} | "
                f"HYP_AP={row['HYP_AP']:.6f} | "
                f"elapsed={elapsed:.2f} min | "
                f"ETA={eta:.2f} min"
            )

    overall = [
        summarize(
            "A_AC13_control",
            targets[validation],
            eligible[validation],
            control,
        )
    ]

    per_class = []

    for name in VARIANTS:
        probabilities = np.stack(
            [v[0] for v in results[name]]
        )

        attention = np.stack(
            [v[1] for v in results[name]]
        )

        ensemble = probabilities.mean(
            axis=0, dtype=np.float64
        )

        overall.append(
            summarize(
                name,
                targets[validation],
                eligible[validation],
                ensemble,
            )
        )

        metrics = ac.evaluate(
            targets[validation],
            eligible[validation],
            ensemble,
        )

        metrics.insert(0, "model", name)
        per_class.append(metrics)

        ac.save_npz(
            output / f"{name}_ensemble.npz",
            ecg_id=ids[validation],
            patient_id=patients[validation],
            actual=targets[validation],
            eligible=eligible[validation],
            classes=np.asarray(ml.CLASSES),
            seeds=np.asarray(SEEDS),
            probabilities=ensemble,
            seed_probabilities=probabilities,
            attention=attention.mean(axis=0),
        )

    overall = pd.DataFrame(overall)
    per_class = pd.concat(per_class, ignore_index=True)

    overall.to_csv(
        output / "ensemble_results.csv",
        index=False,
    )

    per_class.to_csv(
        output / "per_class_results.csv",
        index=False,
    )

    print("\n=== AC15 ENSEMBLE RESULTS ===")

    print(
        overall.sort_values(
            "macro_AUROC", ascending=False
        ).round(6).to_string(index=False)
    )

    print("\n=== HYP AND MI PERFORMANCE ===")

    print(
        per_class[
            per_class["class"].isin(["HYP", "MI"])
        ].round(6).to_string(index=False)
    )

    print("\n=== FIVE-SEED STABILITY ===")

    print(
        pd.DataFrame(rows)
        .groupby("model")[
            ["macro_AUROC", "macro_AP", "macro_F1", "HYP_AP"]
        ]
        .agg(["mean", "std"])
        .round(6)
        .to_string()
    )

    elapsed = (time.perf_counter() - start) / 60

    (output / "DONE.txt").write_text(
        f"Completed models: {completed}\n"
        f"Elapsed minutes: {elapsed:.3f}\n"
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Completed training runs:", completed)
    print("Original tensors unchanged.")
    print("Fold 10 excluded.")
    print(f"Elapsed: {elapsed:.2f} minutes")
    print("DONE |", output)


if __name__ == "__main__":
    main()
