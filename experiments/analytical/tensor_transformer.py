"""Evaluate Transformer architectures for TCG tensors."""

from pathlib import Path
from hashlib import sha256
from time import perf_counter

import fcntl
import json
import math
import random

import numpy as np
import pandas as pd

import torch
from torch import nn
import torch.nn.functional as F

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
)

from experiments.commercial_benchmarks import train_multilabel_tcg as ml
from experiments.commercial_benchmarks import representation_statistics as stats


ROOT = Path("results/analytical_transformer_v1")

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

METHODS = (
    "AC5_D",
    "AC6",
    "AC7",
    "AC5_A",
    "AC5_B",
    "AC5_C",
)

SEEDS = (42, 43, 44, 45, 46)

DIM = 64
HEADS = 4
BATCH = 32
EPOCHS = 35
PATIENCE = 6
N_BOOT = 10000

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

GROUPS = [0, 0, 1, 1, 1, 1, 1, 1, 2, 2]

SIGNS = [
    1, -1,
    -1, 1,
    1, -1,
    -1, 1,
    -1, 1,
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_npz(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def save_torch(path, state):
    tmp = path.with_suffix(".tmp.pt")
    torch.save(state, tmp)
    tmp.replace(path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if DEVICE.type == "mps":
        torch.mps.manual_seed(seed)


def load_record(ecg_id):
    path = Path(f"tcg_tensor_{ecg_id}.npz")

    with np.load(path, allow_pickle=False) as z:
        require(
            int(z["ecg_id"]) == ecg_id,
            f"ECG identity mismatch: {ecg_id}",
        )

        require(
            tuple(z["leads"]) == ("II", "V1", "V5"),
            "Unexpected lead order.",
        )

        require(
            tuple(z["components"]) == (
                "P+", "P-", "Q+", "Q-", "R+",
                "R-", "S+", "S-", "T+", "T-",
            ),
            "Unexpected component order.",
        )

        require(
            tuple(z["fields"]) == (
                "weight_mV",
                "midpoint_ms",
                "spread_ms",
            ),
            "Unexpected parameter order.",
        )

        require(
            int(z["sampling_hz"]) == 360,
            "Unexpected sample rate.",
        )

        x = z["tensor"].astype(np.float32)
        peaks = z["qrs_samples"].astype(np.float32)

    require(
        x.shape == (3, 10, 3, len(peaks)),
        "Unexpected tensor dimensions.",
    )

    require(
        len(peaks) > 0
        and np.all(np.diff(peaks) > 0),
        "Invalid beat sequence.",
    )

    require(
        np.isfinite(x).all()
        and (x[:, :, 2, :] > 0).all(),
        "Invalid tensor parameters.",
    )

    # Beat x lead x component x parameter
    x = x.transpose(3, 0, 1, 2).copy()

    times = (peaks - peaks[0]) / 360.0

    return x, times


def prepare_data():
    cohort, folds = ml.load_cohort()

    y, eligible = ml.load_targets(
        cohort, folds
    )

    require(
        tuple(ml.CLASSES) == CLASSES,
        "Class order mismatch.",
    )

    train = folds <= 7
    stop = folds == 8
    val = folds == 9

    np.testing.assert_array_equal(
        [train.sum(), stop.sum(), val.sum()],
        [14953, 2129, 2146],
    )

    ids = cohort.ecg_id.to_numpy()
    patients = cohort.patient_id.to_numpy()

    print("\n=== VERIFIED COHORT ===")
    print(f"Training: {train.sum():,}")
    print(f"Stopping: {stop.sum():,}")
    print(f"Validation: {val.sum():,}")
    print(f"Patients: {len(np.unique(patients)):,}")
    print("Fold 10 excluded.")

    records = []

    digest = sha256(
        Path(__file__).read_bytes()
    )

    for arr in (ids, patients, folds, y, eligible):
        digest.update(
            np.ascontiguousarray(arr).tobytes()
        )

    for i, ecg_id in enumerate(ids):
        x, t = load_record(int(ecg_id))

        records.append((x, t))

        digest.update(x.tobytes())
        digest.update(t.tobytes())

        if (i + 1) % 1000 == 0:
            print(
                f"Loaded {i+1}/{len(ids)}",
                flush=True,
            )

    # Normalization uses development beats exclusively.
    development = np.concatenate([
        records[i][0]
        for i in np.flatnonzero(train)
    ])

    mean = development.mean(axis=0, dtype=np.float64)
    std = development.std(axis=0, dtype=np.float64)

    mean = mean.astype(np.float32)
    std = np.maximum(std, 1e-6).astype(np.float32)

    del development

    fingerprint = digest.hexdigest()[:20]

    return {
        "records": records,
        "ids": ids,
        "patients": patients,
        "y": y.astype(np.float32),
        "eligible": eligible,
        "train": train,
        "stop": stop,
        "val": val,
        "mean": mean,
        "std": std,
        "fingerprint": fingerprint,
    }


def make_batch(data, indices):
    records = data["records"]

    n = len(indices)
    length = max(len(records[i][0]) for i in indices)

    x = np.zeros(
        (n, length, 3, 10, 3),
        dtype=np.float32,
    )

    times = np.zeros(
        (n, length),
        dtype=np.float32,
    )

    mask = np.zeros(
        (n, length),
        dtype=bool,
    )

    # Valid default spread for padded components.
    x[..., 2] = 1.0

    for row, i in enumerate(indices):
        tensor, t = records[i]
        count = len(t)

        x[row, :count] = tensor
        times[row, :count] = t
        mask[row, :count] = True

    return (
        torch.from_numpy(x).to(DEVICE),
        torch.from_numpy(times).to(DEVICE),
        torch.from_numpy(mask).to(DEVICE),
        torch.from_numpy(data["y"][indices]).to(DEVICE),
        torch.from_numpy(data["eligible"][indices]).to(DEVICE),
    )


class AnalyticalConvolution(nn.Module):
    def __init__(self, learnable=True):
        super().__init__()

        widths = torch.tensor([
            [2.0, 6.0, 14.0],
            [2.0, 6.0, 14.0],
            [2.0, 6.0, 14.0],
        ])

        self.theta = nn.Parameter(
            widths.log(),
            requires_grad=learnable,
        )

        grid = torch.stack([
            torch.linspace(-235, -55, 19),
            torch.linspace(-90, 90, 19),
            torch.linspace(60, 510, 19),
        ])

        self.register_buffer("grid", grid)

        self.register_buffer(
            "groups",
            torch.tensor(GROUPS, dtype=torch.long),
        )

        self.register_buffer(
            "signs",
            torch.tensor(SIGNS, dtype=torch.float32),
        )

    def widths(self):
        return self.theta.clamp(
            math.log(0.5),
            math.log(60.0),
        ).exp()

    def forward(self, x):
        # x: batch, beats, leads, components, fields
        k, midpoint, spread = x.unbind(dim=-1)

        k = k * self.signs

        h = self.widths()[self.groups]

        grid = self.grid[self.groups]

        variance = (
            spread[..., None, None].square()
            + h[:, :, None].square()
        )

        distance = (
            grid[:, None, :]
            - midpoint[..., None, None]
        ).square()

        response = (
            k[..., None, None]
            * torch.exp(-0.5 * distance / variance)
            / torch.sqrt(2.0 * math.pi * variance)
        )

        p = response[..., :2, :, :].sum(dim=-3)

        qrs = response[..., 2:8, :, :].sum(dim=-3)

        t = response[..., 8:, :, :].sum(dim=-3)

        grouped = torch.stack(
            [p, qrs, t],
            dim=-3,
        )

        # Convert mV/ms to microvolts/ms.
        return grouped.flatten(start_dim=-3) * 1000.0


class LeadAttention(nn.Module):
    def __init__(self, morphology_bias):
        super().__init__()

        self.heads = HEADS
        self.head_dim = DIM // HEADS

        self.norm = nn.LayerNorm(DIM)
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.projection = nn.Linear(DIM, DIM)

        self.bias_strength = nn.Parameter(
            torch.zeros(HEADS),
            requires_grad=morphology_bias,
        )

        self.ff = nn.Sequential(
            nn.LayerNorm(DIM),
            nn.Linear(DIM, DIM * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(DIM * 2, DIM),
        )

        self.dropout = nn.Dropout(0.1)

    def forward(self, x, morphology):
        batch, beats, leads, dim = x.shape

        tokens = x.reshape(
            batch * beats, leads, dim
        )

        qkv = self.qkv(
            self.norm(tokens)
        ).reshape(
            batch * beats,
            leads,
            3,
            self.heads,
            self.head_dim,
        )

        q, k, v = qkv.permute(
            2, 0, 3, 1, 4
        ).unbind(0)

        logits = (
            q @ k.transpose(-1, -2)
        ) / math.sqrt(self.head_dim)

        morphology = morphology.reshape(
            batch * beats, leads, -1
        )

        morphology = F.normalize(
            morphology,
            dim=-1,
            eps=1e-6,
        )

        similarity = (
            morphology
            @ morphology.transpose(-1, -2)
        )

        logits = (
            logits
            + self.bias_strength[None, :, None, None]
            * similarity[:, None, :, :]
        )

        attention = torch.softmax(
            logits,
            dim=-1,
        )

        attended = (
            attention @ v
        ).transpose(1, 2).reshape(
            batch * beats, leads, dim
        )

        tokens = tokens + self.dropout(
            self.projection(attended)
        )

        tokens = tokens + self.ff(tokens)

        return tokens.reshape(
            batch, beats, leads, dim
        )


class TemporalCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.layers = nn.ModuleList([
            nn.Conv1d(
                DIM,
                DIM,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            )
            for dilation in (1, 2, 4)
        ])

        self.norms = nn.ModuleList([
            nn.LayerNorm(DIM)
            for _ in range(3)
        ])

        self.dropout = nn.Dropout(0.15)

    def forward(self, x, mask):
        valid = mask.unsqueeze(-1)

        x = x * valid

        for conv, norm in zip(
            self.layers,
            self.norms,
        ):
            z = norm(x) * valid

            z = conv(
                z.transpose(1, 2)
            ).transpose(1, 2)

            x = (
                x + self.dropout(F.gelu(z))
            ) * valid

        return x


class TensorClassifier(nn.Module):
    def __init__(self, method, mean, std):
        super().__init__()

        self.method = method

        self.is_transformer = method in (
            "AC6", "AC7"
        )

        self.use_parameters = method in (
            "AC5_A", "AC5_D", "AC6", "AC7"
        )

        self.use_analytical = method != "AC5_A"

        self.register_buffer(
            "mean",
            torch.as_tensor(mean, dtype=torch.float32),
        )

        self.register_buffer(
            "std",
            torch.as_tensor(std, dtype=torch.float32),
        )

        if self.use_analytical:
            self.filters = AnalyticalConvolution(
                learnable=method != "AC5_B"
            )

        if self.use_parameters:
            self.parameters_encoder = nn.Sequential(
                nn.Linear(30, DIM),
                nn.GELU(),
                nn.LayerNorm(DIM),
            )

        if self.use_analytical:
            self.morphology_encoder = nn.Sequential(
                nn.Linear(171, DIM),
                nn.GELU(),
                nn.LayerNorm(DIM),
            )

        self.lead_embedding = nn.Parameter(
            torch.randn(1, 1, 3, DIM) * 0.02
        )

        self.timing = nn.Sequential(
            nn.Linear(3, DIM),
            nn.GELU(),
            nn.Linear(DIM, DIM),
        )

        self.beat_projection = nn.Sequential(
            nn.Linear(3 * DIM, DIM),
            nn.GELU(),
            nn.LayerNorm(DIM),
        )

        if self.is_transformer:
            self.lead_attention = LeadAttention(
                morphology_bias=method == "AC7"
            )

            self.temporal = nn.ModuleList([
                nn.TransformerEncoderLayer(
                    d_model=DIM,
                    nhead=HEADS,
                    dim_feedforward=128,
                    dropout=0.15,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(2)
            ])

        else:
            self.temporal = TemporalCNN()

        self.pool_score = nn.Linear(DIM, 1)

        self.classifier = nn.Sequential(
            nn.LayerNorm(DIM * 2),
            nn.Linear(DIM * 2, DIM),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(DIM, 5),
        )

    def forward(self, x, times, mask):
        tokens = None
        morphology = None

        if self.use_parameters:
            normalized = (
                (x - self.mean) / self.std
            ).clamp(-8, 8)

            tokens = self.parameters_encoder(
                normalized.flatten(start_dim=-2)
            )

        if self.use_analytical:
            morphology = self.filters(x)

            # Preserve sign while limiting extreme amplitudes.
            encoded = torch.asinh(
                morphology / 10.0
            )

            projected = self.morphology_encoder(
                encoded
            )

            if tokens is None:
                tokens = projected
            else:
                tokens = (
                    tokens + projected
                ) / math.sqrt(2.0)

        tokens = tokens + self.lead_embedding

        if self.is_transformer:
            tokens = self.lead_attention(
                tokens, morphology
            )

        beats = self.beat_projection(
            tokens.flatten(start_dim=-2)
        )

        rr = torch.cat([
            torch.zeros_like(times[:, :1]),
            times[:, 1:] - times[:, :-1],
        ], dim=1)

        timing = torch.stack([
            times / 10.0,
            rr,
            torch.log1p(rr.clamp_min(0)),
        ], dim=-1)

        beats = beats + self.timing(timing)

        beats = beats * mask.unsqueeze(-1)

        if self.is_transformer:
            for layer in self.temporal:
                beats = layer(
                    beats,
                    src_key_padding_mask=~mask,
                )

                beats = beats * mask.unsqueeze(-1)
        else:
            beats = self.temporal(beats, mask)

        scores = self.pool_score(
            beats
        ).squeeze(-1)

        scores = scores.masked_fill(
            ~mask,
            -1e4,
        )

        weights = scores.softmax(dim=1)

        attention_pool = (
            weights.unsqueeze(-1) * beats
        ).sum(dim=1)

        mean_pool = (
            beats * mask.unsqueeze(-1)
        ).sum(dim=1) / mask.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(1)

        return self.classifier(
            torch.cat([
                mean_pool,
                attention_pool,
            ], dim=-1)
        )


def verify_networks(data):
    print("\n=== NETWORK VERIFICATION ===")

    indices = np.flatnonzero(data["train"])[:8]

    x, times, mask, y, eligible = make_batch(
        data, indices
    )

    for method in METHODS:
        set_seed(42)

        model = TensorClassifier(
            method,
            data["mean"],
            data["std"],
        ).to(DEVICE)

        model.train()

        logits = model(x, times, mask)

        require(
            logits.shape == (8, 5),
            f"Output mismatch: {method}",
        )

        loss = F.binary_cross_entropy_with_logits(
            logits,
            y,
            reduction="none",
        )

        loss = (
            loss * eligible
        ).sum() / eligible.sum()

        loss.backward()

        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                require(
                    parameter.grad is not None
                    and torch.isfinite(
                        parameter.grad
                    ).all().item(),
                    f"Gradient failure: {method} {name}",
                )

        model.eval()

        with torch.no_grad():
            original = model(x, times, mask)

            extra = torch.zeros_like(x[:, :2])
            extra[..., 2] = 1

            padded = model(
                torch.cat([x, extra], dim=1),
                torch.cat([
                    times,
                    torch.zeros_like(times[:, :2]),
                ], dim=1),
                torch.cat([
                    mask,
                    torch.zeros_like(mask[:, :2]),
                ], dim=1),
            )

            torch.testing.assert_close(
                original,
                padded,
                atol=2e-4,
                rtol=2e-4,
            )

        count = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

        print(
            f"PASS | {method} | "
            f"{count:,} trainable parameters"
        )

        del model

    if DEVICE.type == "mps":
        torch.mps.empty_cache()


def batches(indices):
    for start in range(0, len(indices), BATCH):
        yield indices[start:start+BATCH]


def predict(model, data, indices):
    model.eval()

    probabilities = []
    total_loss = 0.0
    total_count = 0

    with torch.no_grad():
        for batch in batches(indices):
            x, t, mask, y, eligible = make_batch(
                data, batch
            )

            logits = model(x, t, mask)

            losses = F.binary_cross_entropy_with_logits(
                logits,
                y,
                reduction="none",
            )

            total_loss += (
                losses * eligible
            ).sum().item()

            total_count += eligible.sum().item()

            probabilities.append(
                logits.sigmoid().cpu().numpy()
            )

    p = np.concatenate(probabilities)

    require(
        np.isfinite(p).all(),
        "Nonfinite predictions.",
    )

    return p, total_loss / total_count


def train_one(data, method, seed, output):
    set_seed(seed)

    rng = np.random.default_rng(seed)

    model = TensorClassifier(
        method,
        data["mean"],
        data["std"],
    ).to(DEVICE)

    filters = []
    ordinary = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if name == "filters.theta":
            filters.append(parameter)
        else:
            ordinary.append(parameter)

    groups = [{
        "params": ordinary,
        "lr": 0.001,
        "weight_decay": 0.01,
    }]

    if filters:
        groups.append({
            "params": filters,
            "lr": 0.003,
            "weight_decay": 0.0,
        })

    optimizer = torch.optim.AdamW(groups)

    train = np.flatnonzero(data["train"])
    stopping = np.flatnonzero(data["stop"])
    validation = np.flatnonzero(data["val"])

    best_loss = np.inf
    best_epoch = 0
    history = []

    model_path = (
        output / "models"
        / f"{method}_seed{seed}.pt"
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()

        losses = []
        order = rng.permutation(train)

        for batch in batches(order):
            x, t, mask, y, eligible = make_batch(
                data, batch
            )

            optimizer.zero_grad(set_to_none=True)

            logits = model(x, t, mask)

            loss = F.binary_cross_entropy_with_logits(
                logits,
                y,
                reduction="none",
            )

            loss = (
                loss * eligible
            ).sum() / eligible.sum().clamp_min(1)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True,
            )

            optimizer.step()

            losses.append(loss.detach())

        train_loss = torch.stack(losses).mean().item()

        _, stopping_loss = predict(
            model, data, stopping
        )

        require(
            np.isfinite(stopping_loss),
            "Nonfinite stopping loss.",
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "stopping_loss": stopping_loss,
        })

        if stopping_loss < best_loss - 1e-6:
            best_loss = stopping_loss
            best_epoch = epoch

            save_torch(
                model_path,
                {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
            )

        print(
            f"  Epoch {epoch:02d} | "
            f"train={train_loss:.6f} | "
            f"stopping={stopping_loss:.6f} | "
            f"best={best_epoch}",
            flush=True,
        )

        if epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(
        torch.load(
            model_path,
            map_location="cpu",
            weights_only=True,
        )
    )

    p, _ = predict(
        model, data, validation
    )

    widths = np.empty((0, 3))

    if model.use_analytical:
        widths = (
            model.filters.widths()
            .detach().cpu().numpy()
        )

    coefficients = np.empty(0)

    if model.is_transformer:
        coefficients = (
            model.lead_attention.bias_strength
            .detach().cpu().numpy()
        )

    pd.DataFrame(history).to_csv(
        output / "history"
        / f"{method}_seed{seed}.csv",
        index=False,
    )

    del model, optimizer

    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    return p, best_epoch, best_loss, widths, coefficients


def metrics(y, eligible, p):
    rows = []

    for j, label in enumerate(CLASSES):
        use = eligible[:, j]

        actual = y[use, j]
        scores = p[use, j]

        rows.append({
            "class": label,
            "AUROC": roc_auc_score(actual, scores),
            "AP": average_precision_score(actual, scores),
            "F1": f1_score(
                actual,
                scores >= 0.5,
                zero_division=0,
            ),
            "Brier": np.mean(
                (scores - actual) ** 2
            ),
        })

    return pd.DataFrame(rows)


def bootstrap(data, predictions, output):
    print("\n=== PAIRED PATIENT BOOTSTRAP ===")

    val = data["val"]

    y = data["y"][val]
    eligible = data["eligible"][val]
    patients = data["patients"][val]

    use = eligible.any(axis=1)

    y = y[use]
    eligible = eligible[use]
    patients = patients[use]

    unique, group = np.unique(
        patients,
        return_inverse=True,
    )

    plans = {
        method: stats.ranking_plan(
            y,
            eligible,
            predictions[method][use],
        )
        for method in METHODS
    }

    def calculate(weights):
        results = []

        for method in METHODS:
            auc, ap = stats.weighted_ranking(
                weights,
                plans[method],
            )

            results.append([
                auc.mean(),
                ap.mean(),
                auc[1],
                ap[1],
            ])

        return np.asarray(results)

    base = calculate(np.ones(len(y)))

    for j, method in enumerate(METHODS):
        df = metrics(
            y,
            eligible,
            predictions[method][use],
        )

        expected = [
            df.AUROC.mean(),
            df.AP.mean(),
            df.AUROC.iloc[1],
            df.AP.iloc[1],
        ]

        np.testing.assert_allclose(
            base[j],
            expected,
            atol=1e-9,
            rtol=1e-9,
        )

    print("PASS | Ranking metrics verified")

    rng = np.random.default_rng(42)

    draws = np.empty(
        (N_BOOT, len(METHODS), 4)
    )

    for i in range(N_BOOT):
        counts = np.bincount(
            rng.integers(
                len(unique),
                size=len(unique),
            ),
            minlength=len(unique),
        )

        draws[i] = calculate(counts[group])

        if (i + 1) % 500 == 0:
            print(
                f"Bootstrap {i+1}/{N_BOOT}",
                flush=True,
            )

    comparisons = [
        ("AC7", "AC6"),
        ("AC7", "AC5_D"),
        ("AC6", "AC5_D"),
        ("AC5_D", "AC5_A"),
        ("AC5_C", "AC5_B"),
        ("AC5_C", "AC5_A"),
    ]

    names = [
        "macro_AUROC",
        "macro_AP",
        "HYP_AUROC",
        "HYP_AP",
    ]

    tail = 0.025 / (len(comparisons) * len(names))

    rows = []

    for candidate, reference in comparisons:
        a = METHODS.index(candidate)
        b = METHODS.index(reference)

        for j, metric in enumerate(names):
            difference = (
                draws[:, a, j] - draws[:, b, j]
            )

            lo, hi, alo, ahi = np.quantile(
                difference,
                [0.025, 0.975, tail, 1-tail],
            )

            rows.append({
                "candidate": candidate,
                "reference": reference,
                "metric": metric,
                "difference": base[a, j] - base[b, j],
                "lower_95": lo,
                "upper_95": hi,
                "adjusted_lower": alo,
                "adjusted_upper": ahi,
                "adjusted_excludes_zero": bool(
                    alo > 0 or ahi < 0
                ),
            })

    results = pd.DataFrame(rows)

    results.to_csv(
        output / "paired_bootstrap.csv",
        index=False,
    )

    save_npz(
        output / "bootstrap_distributions.npz",
        draws=draws,
        methods=METHODS,
        metrics=names,
    )

    print(results.round(6).to_string(index=False))


def main():
    start = perf_counter()

    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / "run.lock").open("a")

    try:
        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError:
        raise RuntimeError(
            "Transformer experiment already running."
        )

    torch.set_num_threads(2)

    print("=== ANALYTICAL TENSOR TRANSFORMER ===")
    print(f"Device: {DEVICE}")
    print(f"Architectures: {len(METHODS)}")
    print(f"Training runs: {len(METHODS)*len(SEEDS)}")
    print(f"PyTorch: {torch.__version__}")

    data = prepare_data()

    from experiments.output_directory import output_directory
    output = output_directory('analytical_transformer', data["fingerprint"])

    for directory in (
        "checkpoints",
        "models",
        "history",
    ):
        (output / directory).mkdir(
            parents=True,
            exist_ok=True,
        )

    print(f"Output: {output}")

    if (output / "DONE.txt").exists():
        print("Experiment already completed.")
        return

    configuration = {
        "methods": METHODS,
        "seeds": SEEDS,
        "classes": CLASSES,
        "dimensions": DIM,
        "heads": HEADS,
        "batch_size": BATCH,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "bootstrap_draws": N_BOOT,
        "device": str(DEVICE),
        "torch": str(torch.__version__),
        "fingerprint": data["fingerprint"],
    }

    (output / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    save_npz(
        output / "normalization.npz",
        mean=data["mean"],
        std=data["std"],
    )

    verify_networks(data)

    val = data["val"]
    y = data["y"][val]
    eligible = data["eligible"][val]
    ids = data["ids"][val]
    patients = data["patients"][val]

    predictions = {
        method: [] for method in METHODS
    }

    individual = []
    filter_rows = []
    attention_rows = []

    total = len(METHODS) * len(SEEDS)
    completed = 0
    durations = []

    # Run the primary architectures first within each seed.
    for seed in SEEDS:
        for method in METHODS:
            checkpoint = (
                output
                / "checkpoints"
                / f"{method}_seed{seed}.npz"
            )

            if not checkpoint.exists():
                print(
                    f"\nTRAINING {completed+1}/{total} | "
                    f"{method} | seed {seed}",
                    flush=True,
                )

                begin = perf_counter()

                p, epoch, loss, widths, coefficients = (
                    train_one(
                        data,
                        method,
                        seed,
                        output,
                    )
                )

                duration = perf_counter() - begin
                durations.append(duration)

                save_npz(
                    checkpoint,
                    ecg_id=ids,
                    patient_id=patients,
                    actual=y,
                    eligible=eligible,
                    probabilities=p,
                    classes=CLASSES,
                    seed=seed,
                    method=method,
                    best_epoch=epoch,
                    stopping_loss=loss,
                    widths=widths,
                    coefficients=coefficients,
                    elapsed_seconds=duration,
                )

            with np.load(
                checkpoint,
                allow_pickle=False,
            ) as z:
                np.testing.assert_array_equal(
                    z["ecg_id"], ids
                )

                np.testing.assert_array_equal(
                    z["actual"], y
                )

                np.testing.assert_array_equal(
                    z["eligible"], eligible
                )

                p = z["probabilities"]
                widths = z["widths"]
                coefficients = z["coefficients"]
                epoch = int(z["best_epoch"])
                loss = float(z["stopping_loss"])

            require(
                p.shape == y.shape
                and np.isfinite(p).all()
                and ((p >= 0) & (p <= 1)).all(),
                "Invalid checkpoint probabilities.",
            )

            predictions[method].append(p)

            frame = metrics(y, eligible, p)

            individual.append({
                "method": method,
                "seed": seed,
                "best_epoch": epoch,
                "stopping_loss": loss,
                "macro_AUROC": frame.AUROC.mean(),
                "macro_AP": frame.AP.mean(),
                "macro_F1": frame.F1.mean(),
                "macro_Brier": frame.Brier.mean(),
                "HYP_AP": frame.AP.iloc[1],
            })

            for j, row in enumerate(widths):
                filter_rows.append({
                    "method": method,
                    "seed": seed,
                    "group": ("P", "QRS", "T")[j],
                    "fine_ms": row[0],
                    "medium_ms": row[1],
                    "broad_ms": row[2],
                })

            for j, coefficient in enumerate(coefficients):
                attention_rows.append({
                    "method": method,
                    "seed": seed,
                    "head": j,
                    "morphology_coefficient": coefficient,
                })

            completed += 1

            eta = (
                np.mean(durations)
                * (total-completed)
                / 60
                if durations else 0.0
            )

            print(
                f"SAVED {completed}/{total} | "
                f"{method} | seed {seed} | "
                f"AUROC={frame.AUROC.mean():.5f} | "
                f"AP={frame.AP.mean():.5f} | "
                f"HYP_AP={frame.AP.iloc[1]:.5f} | "
                f"ETA={eta:.1f} min",
                flush=True,
            )

            pd.DataFrame(individual).to_csv(
                output / "individual_results.csv",
                index=False,
            )

    ensembles = {}
    overall = []
    per_class = []

    for method in METHODS:
        scores = np.stack(predictions[method])

        p = scores.mean(axis=0)
        ensembles[method] = p

        frame = metrics(y, eligible, p)

        frame.insert(0, "method", method)
        per_class.append(frame)

        overall.append({
            "method": method,
            "macro_AUROC": frame.AUROC.mean(),
            "macro_AP": frame.AP.mean(),
            "macro_F1": frame.F1.mean(),
            "macro_Brier": frame.Brier.mean(),
            "HYP_AUROC": frame.AUROC.iloc[1],
            "HYP_AP": frame.AP.iloc[1],
        })

        save_npz(
            output / f"{method}_ensemble.npz",
            ecg_id=ids,
            patient_id=patients,
            actual=y,
            eligible=eligible,
            probabilities=p,
            seed_probabilities=scores,
            seeds=SEEDS,
            classes=CLASSES,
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

    pd.DataFrame(filter_rows).to_csv(
        output / "learned_widths.csv",
        index=False,
    )

    pd.DataFrame(attention_rows).to_csv(
        output / "attention_coefficients.csv",
        index=False,
    )

    print("\n=== ENSEMBLE RESULTS ===")
    print(overall.round(6).to_string(index=False))

    print("\n=== PER CLASS RESULTS ===")
    print(per_class.round(6).to_string(index=False))

    print("\n=== MORPHOLOGY ATTENTION ===")

    print(
        pd.DataFrame(attention_rows)
        .groupby(["method", "head"])
        .morphology_coefficient
        .agg(["mean", "std"])
        .round(6)
        .to_string()
    )

    bootstrap(data, ensembles, output)

    elapsed = perf_counter() - start

    (output / "DONE.txt").write_text(
        f"Training runs: {completed}\n"
        f"Bootstrap draws: {N_BOOT}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed/60:.2f} minutes")
    print(f"DONE | {output}")


if __name__ == "__main__":
    main()