"""Compare TCG against matched waveform classifiers."""

from pathlib import Path
from time import perf_counter
from hashlib import sha256

import gc
import json
import random
import sys

import numpy as np
import pandas as pd
import torch
import wfdb

from scipy.signal import resample_poly
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiments.commercial_benchmarks import matched_multilabel as m1
from experiments.commercial_benchmarks import train_multilabel_tcg as ml


DATA = Path("ptb-xl/1.0.3")

REFERENCE = Path(
    'results/matched_diagnostic_benchmark'
)

ROOT = Path("results/matched_waveform_v1")

CLASSES = tuple(ml.CLASSES)

LEADS = (
    "I", "II", "III", "AVR", "AVL", "AVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

SEEDS = (42, 43, 44, 45, 46)

ARCHITECTURES = (
    "xresnet101",
    "inception1d",
)

VIEWS = {
    "3lead": (1, 6, 10),
    "12lead": tuple(range(12)),
}

EPOCHS = 35
PATIENCE = 6
BATCH = 64
LR = 0.001
N_BOOT = 10000

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def seed_all(seed):
    # Synchronize random seeds across Python, NumPy and supported devices.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if DEVICE.type == "mps":
        torch.mps.manual_seed(seed)

    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def atomic_npz(path, **arrays):
    # Write checkpoints atomically to avoid partially saved predictions.
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def save_csv(frame, path):
    # Replace completed result tables atomically.
    temporary = path.with_suffix(".tmp.csv")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def conv(cin, cout, kernel, stride=1):
    return nn.Sequential(
        nn.Conv1d(
            cin,
            cout,
            kernel,
            stride=stride,
            padding=kernel // 2,
            bias=False,
        ),
        nn.BatchNorm1d(cout),
        nn.ReLU(inplace=True),
    )


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, cin, width, stride):
        super().__init__()

        cout = width * self.expansion

        self.branch = nn.Sequential(
            conv(cin, width, 1),
            conv(width, width, 5, stride),
            nn.Conv1d(width, cout, 1, bias=False),
            nn.BatchNorm1d(cout),
        )

        shortcut = []

        if stride != 1:
            shortcut.append(
                nn.AvgPool1d(
                    stride,
                    stride=stride,
                    ceil_mode=True,
                )
            )

        if cin != cout:
            shortcut.extend([
                nn.Conv1d(cin, cout, 1, bias=False),
                nn.BatchNorm1d(cout),
            ])

        self.shortcut = (
            nn.Sequential(*shortcut)
            if shortcut else nn.Identity()
        )

        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(
            self.branch(x) + self.shortcut(x)
        )


class XResNet101(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.stem = nn.Sequential(
            conv(channels, 32, 7, 2),
            conv(32, 32, 5),
            conv(32, 64, 3),
            nn.MaxPool1d(3, stride=2, padding=1),
        )

        blocks = []
        cin = 64

        for stage, (width, count) in enumerate(
            zip(
                (32, 64, 128, 256),
                (3, 4, 23, 3),
                strict=True,
            )
        ):
            for i in range(count):
                stride = 2 if stage > 0 and i == 0 else 1

                blocks.append(
                    Bottleneck(cin, width, stride)
                )

                cin = width * 4

        self.blocks = nn.Sequential(*blocks)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(cin, len(CLASSES)),
        )

        for module in self.modules():
            if isinstance(module, Bottleneck):
                nn.init.zeros_(
                    module.branch[-1].weight
                )

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


class InceptionBlock(nn.Module):
    def __init__(self, cin, width=32):
        super().__init__()

        self.reduce = nn.Conv1d(
            cin, width, 1, bias=False
        )

        self.branches = nn.ModuleList([
            nn.Conv1d(
                width,
                width,
                kernel,
                padding=kernel // 2,
                bias=False,
            )
            for kernel in (39, 19, 9)
        ])

        self.pool = nn.Sequential(
            nn.MaxPool1d(3, stride=1, padding=1),
            nn.Conv1d(cin, width, 1, bias=False),
        )

        self.output = nn.Sequential(
            nn.BatchNorm1d(4 * width),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        reduced = self.reduce(x)

        branches = [
            branch(reduced)
            for branch in self.branches
        ]

        branches.append(self.pool(x))

        return self.output(torch.cat(branches, dim=1))


class Inception1D(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.groups = nn.ModuleList()
        self.shortcuts = nn.ModuleList()

        cin = channels

        for _ in range(2):
            self.groups.append(nn.Sequential(
                InceptionBlock(cin),
                InceptionBlock(128),
                InceptionBlock(128),
            ))

            self.shortcuts.append(nn.Sequential(
                nn.Conv1d(cin, 128, 1, bias=False),
                nn.BatchNorm1d(128),
            ))

            cin = 128

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(128, len(CLASSES)),
        )

    def forward(self, x):
        for group, shortcut in zip(
            self.groups, self.shortcuts, strict=True
        ):
            x = torch.relu(group(x) + shortcut(x))

        return self.head(x)


def network(name, channels):
    architectures = {
        "xresnet101": XResNet101,
        "inception1d": Inception1D,
    }

    return architectures[name](channels)


def verify_networks():
    # Validate model interfaces before launching expensive training.
    print("\n=== NETWORK VERIFICATION ===")

    for name in ARCHITECTURES:
        for view, leads in VIEWS.items():
            model = network(name, len(leads)).to(DEVICE)

            x = torch.randn(
                2, len(leads), 1000, device=DEVICE
            )

            logits = model(x)

            require(
                logits.shape == (2, 5),
                "Invalid network output",
            )

            require(
                torch.isfinite(logits).all().item(),
                "Nonfinite output",
            )

            logits.square().mean().backward()

            count = sum(
                p.numel() for p in model.parameters()
            )

            print(
                f"PASS | {name} | {view} | "
                f"{count:,} parameters"
            )

            del model, x, logits

    gc.collect()

    if DEVICE.type == "mps":
        torch.mps.empty_cache()


def fingerprint(cohort, folds, targets, eligible):
    # Bind experiment identity to implementation and cohort inputs.
    digest = sha256()

    for path in (
        Path(__file__),
        Path(ml.__file__),
        Path(m1.__file__),
        DATA / "ptbxl_database.csv",
    ):
        digest.update(path.read_bytes())

    for array in (
        cohort.ecg_id.to_numpy(),
        cohort.patient_id.to_numpy(),
        folds,
        targets,
        eligible,
    ):
        digest.update(
            np.ascontiguousarray(array).tobytes()
        )

    digest.update(torch.__version__.encode())

    return digest.hexdigest()[:20]


def prepare_waveforms(cohort, output):
    # Reuse waveform caches only after validating recording identities.
    cache = output / "waveforms.npy"
    ids_path = output / "waveform_ids.npy"

    ids = cohort.ecg_id.to_numpy()

    if cache.exists() and ids_path.exists():
        np.testing.assert_array_equal(
            np.load(ids_path, allow_pickle=False),
            ids,
        )

        x = np.load(
            cache, mmap_mode="r", allow_pickle=False
        )

        require(
            x.shape == (len(ids), 12, 1000),
            "Invalid cache dimensions",
        )

        require(
            np.isfinite(x).all(),
            "Invalid waveform cache",
        )

        print("PASS | Existing waveform cache")
        return x

    metadata = pd.read_csv(
        DATA / "ptbxl_database.csv",
        index_col="ecg_id",
    )

    temporary = output / "waveforms.tmp.npy"

    x = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.float32,
        shape=(len(ids), 12, 1000),
    )

    for i, ecg_id in enumerate(ids):
        row = metadata.loc[ecg_id]

        low = DATA / row.filename_lr
        high = DATA / row.filename_hr

        path = (
            low if low.with_suffix(".hea").exists()
            else high
        )

        signal, header = wfdb.rdsamp(str(path))

        names = [
            name.upper()
            for name in header["sig_name"]
        ]

        require(
            set(LEADS).issubset(names),
            f"Missing lead in ECG {ecg_id}",
        )

        signal = signal[:, [
            names.index(lead) for lead in LEADS
        ]]

        fs = int(header["fs"])

        require(
            fs in (100, 500),
            f"Unexpected sampling rate {fs}",
        )

        if fs == 500:
            signal = resample_poly(
                signal, 1, 5, axis=0
            )

        require(
            signal.shape == (1000, 12),
            f"Invalid ECG length {ecg_id}",
        )

        require(
            np.isfinite(signal).all(),
            f"Nonfinite ECG {ecg_id}",
        )

        x[i] = signal.T

        if (i + 1) % 500 == 0:
            print(
                f"Prepared {i + 1}/{len(ids)} ECGs",
                flush=True,
            )

    x.flush()
    del x

    temporary.replace(cache)
    np.save(ids_path, ids)

    return np.load(
        cache, mmap_mode="r", allow_pickle=False
    )


def masked_loss(logits, y, valid):
    # Exclude ineligible diagnostic labels from the multilabel loss.
    terms = nn.functional.binary_cross_entropy_with_logits(
        logits, y, reduction="none"
    )

    return (terms * valid).sum() / valid.sum().clamp_min(1)


def loaders(x, y, valid, folds, seed):
    # Reserve fold 8 for stopping and fold 9 for validation.
    result = []

    # Shuffle development batches while preserving evaluation order.
    for mask, shuffle in (
        (folds <= 7, True),
        (folds == 8, False),
        (folds == 9, False),
    ):
        dataset = TensorDataset(
            torch.from_numpy(x[mask]),
            torch.from_numpy(y[mask].astype(np.float32)),
            torch.from_numpy(
                valid[mask].astype(np.float32)
            ),
        )

        result.append(DataLoader(
            dataset,
            batch_size=BATCH,
            shuffle=shuffle,
            num_workers=0,
            generator=torch.Generator().manual_seed(seed),
        ))

    return result


@torch.inference_mode()
def evaluate(model, loader):
    # Disable training behavior when evaluating diagnostic predictions.
    model.eval()

    numerator = 0.0
    denominator = 0.0
    predictions = []

    for x, y, mask in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        mask = mask.to(DEVICE)

        logits = model(x)

        count = mask.sum().item()

        numerator += (
            masked_loss(logits, y, mask).item()
            * count
        )

        denominator += count

        predictions.append(
            torch.sigmoid(logits).cpu().numpy()
        )

    return numerator / denominator, np.concatenate(predictions)


def train_one(name, x, y, valid, folds, seed, checkpoint):
    # Use matched cohort partitions and reproducible initialization.
    seed_all(seed)

    training, stopping, validation = loaders(
        x, y, valid, folds, seed
    )

    model = network(name, x.shape[1]).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    best = float("inf")
    best_epoch = 0

    start = perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()

        total = 0.0
        batches = 0

        for signals, targets, mask in training:
            signals = signals.to(DEVICE)
            targets = targets.to(DEVICE)
            mask = mask.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = model(signals)
            loss = masked_loss(logits, targets, mask)

            if not torch.isfinite(loss).item():
                raise RuntimeError("Nonfinite training loss")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0
            )

            optimizer.step()

            total += loss.item()
            batches += 1

        stop_loss, _ = evaluate(model, stopping)
        scheduler.step(stop_loss)

        require(
            np.isfinite(stop_loss),
            "Nonfinite stopping loss",
        )

        if stop_loss < best - 1e-5:
            best = stop_loss
            best_epoch = epoch

            temporary = checkpoint.with_suffix(".tmp.pt")

            torch.save(
                {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                temporary,
            )

            temporary.replace(checkpoint)

        print(
            f"  Epoch {epoch:02d} | "
            f"train={total / batches:.6f} | "
            f"stopping={stop_loss:.6f} | "
            f"best={best_epoch}",
            flush=True,
        )

        if epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
        )
    )

    _, p = evaluate(model, validation)

    require(
        np.isfinite(p).all(),
        "Invalid validation predictions",
    )

    require(
        p.shape == (2146, 5),
        "Validation dimensions",
    )

    elapsed = perf_counter() - start

    count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    del model, optimizer, scheduler
    del training, stopping, validation

    gc.collect()

    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    return p, best_epoch, best, elapsed, count


def metrics(y, valid, p):
    # Evaluate each diagnosis using its own eligibility mask.
    rows = []

    for c, label in enumerate(CLASSES):
        mask = valid[:, c]

        actual = y[mask, c]
        scores = p[mask, c]

        rows.append({
            "class": label,
            "AUROC": roc_auc_score(actual, scores),
            "AP": average_precision_score(actual, scores),
            "F1": f1_score(
                actual, scores >= 0.5, zero_division=0
            ),
        })

    frame = pd.DataFrame(rows)

    return frame


def load_reference(cohort, folds, y, valid):
    # Align comparator predictions with the identical validation cohort.
    validation = folds == 9

    ids = cohort.ecg_id.to_numpy()[validation]
    patients = cohort.patient_id.to_numpy()[validation]

    predictions = {}

    for name in m1.MODELS:
        path = REFERENCE / f"{name}_ensemble.npz"

        with np.load(path, allow_pickle=False) as z:
            order = np.argsort(z["ecg_id"])

            np.testing.assert_array_equal(
                z["ecg_id"][order], ids
            )

            np.testing.assert_array_equal(
                z["patient_id"][order], patients
            )

            np.testing.assert_array_equal(
                z["actual"][order], y[validation]
            )

            np.testing.assert_array_equal(
                z["eligible"][order], valid[validation]
            )

            np.testing.assert_array_equal(
                z["classes"], CLASSES
            )

            np.testing.assert_array_equal(
                z["seeds"], SEEDS
            )

            p = z["probabilities"][order]

            require(
                p.shape == (len(ids), 5)
                and np.isfinite(p).all()
                and ((p >= 0) & (p <= 1)).all(),
                f"Invalid predictions for {name}",
            )

            predictions[name] = p

        print(f"PASS | {name}")

    return predictions


def bootstrap(patients, y, valid, predictions, output):
    # Reuse precomputed ranking plans during paired patient resampling.
    names = list(predictions)

    plans = {
        name: [
            m1.ranking_plan(
                y[:, c],
                predictions[name][:, c],
                valid[:, c],
            )
            for c in range(5)
        ]
        for name in names
    }

    def calculate(weights):
        return np.stack([
            np.mean([
                m1.weighted_scores(weights, plan)
                for plan in plans[name]
            ], axis=0)
            for name in names
        ], axis=1)

    base = calculate(
        np.ones((1, len(y)), dtype=float)
    )[0]

    for i, name in enumerate(names):
        expected = metrics(
            y, valid, predictions[name]
        )[["AUROC", "AP", "F1"]].mean().to_numpy()

        np.testing.assert_allclose(
            base[i],
            expected,
            atol=1e-10,
            rtol=1e-10,
        )

    print("PASS | Bootstrap verified against sklearn")

    group, unique = pd.factorize(patients)

    n = len(unique)
    rng = np.random.default_rng(42)

    draws = np.empty(
        (N_BOOT, len(names), 3)
    )

    for start in range(0, N_BOOT, 32):
        stop = min(start + 32, N_BOOT)

        counts = np.stack([
            np.bincount(
                rng.integers(n, size=n),
                minlength=n,
            )
            for _ in range(stop - start)
        ]).astype(float)

        draws[start:stop] = calculate(
            counts[:, group]
        )

        if start // 500 != stop // 500 or stop == N_BOOT:
            print(f"Bootstrap {stop}/{N_BOOT}", flush=True)

    neural = [
        f"{name}_{view}"
        for name in ARCHITECTURES
        for view in VIEWS
    ]

    candidates = [
        "TCG_QRS_T",
        "TCG_ALL_GROUPED",
        "TCG_ALL_HYBRID",
    ]

    rows = []

    family = len(candidates) * len(neural)
    tail = 0.025 / family

    for candidate in candidates:
        i = names.index(candidate)

        for comparator in neural:
            j = names.index(comparator)

            for k, metric in enumerate(
                ("AUROC", "AP", "F1")
            ):
                paired = draws[:, i, k] - draws[:, j, k]

                lo, hi = np.quantile(
                    paired, [0.025, 0.975]
                )

                adj_lo, adj_hi = np.quantile(
                    paired, [tail, 1 - tail]
                )

                rows.append({
                    "candidate": candidate,
                    "comparator": comparator,
                    "metric": metric,
                    "difference": base[i, k] - base[j, k],
                    "lower_95": lo,
                    "upper_95": hi,
                    "adjusted_lower": adj_lo,
                    "adjusted_upper": adj_hi,
                    "family_size": family,
                    "adjusted_excludes_zero": (
                        adj_lo > 0 or adj_hi < 0
                    ),
                })

    atomic_npz(
        output / "bootstrap_draws.npz",
        draws=draws,
        models=np.asarray(names),
    )

    return pd.DataFrame(rows)


def main():
    # Evaluate waveform architectures under the established matched-cohort protocol.
    print("=== M6 MATCHED WAVEFORM BENCHMARK ===")
    print(f"Device: {DEVICE}")

    # Limit CPU thread contention during model benchmarking.
    torch.set_num_threads(2)

    cohort, folds = ml.load_cohort()
    targets, eligible = ml.load_targets(cohort, folds)

    require((folds <= 7).sum() == 14953, "Training count")
    require((folds == 8).sum() == 2129, "Stopping count")
    require((folds == 9).sum() == 2146, "Validation count")

    print("PASS | Cohort and patient isolation")

    predictions = load_reference(
        cohort, folds, targets, eligible
    )

    verify_networks()

    if "--check" in sys.argv:
        print("PASS | Preflight complete")
        return

    start = perf_counter()

    from experiments.output_directory import output_directory
    output = output_directory('matched_waveform_benchmark', fingerprint(
        cohort, folds, targets, eligible
    ))

    output.mkdir(parents=True, exist_ok=True)

    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)

    print(f"Output: {output}", flush=True)

    configuration = {
        "device": str(DEVICE),
        "torch": str(torch.__version__),
        "seeds": SEEDS,
        "architectures": ARCHITECTURES,
        "lead_views": VIEWS,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "batch_size": BATCH,
        "learning_rate": LR,
        "bootstrap_draws": N_BOOT,
        "threshold": 0.5,
    }

    (output / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    raw = prepare_waveforms(cohort, output)

    validation = folds == 9

    y = targets[validation]
    valid = eligible[validation]

    ids = cohort.ecg_id.to_numpy()[validation]
    patients = cohort.patient_id.to_numpy()[validation]

    completed = 0
    trained = 0
    run_rows = []

    for view, columns in VIEWS.items():
        x = np.asarray(
            raw[:, list(columns), :],
            dtype=np.float32,
        ).copy()

        # Learn normalization from development ECGs only.
        training = x[folds <= 7]

        mean = training.mean(
            axis=(0, 2), keepdims=True,
            dtype=np.float64,
        ).astype(np.float32)

        std = training.std(
            axis=(0, 2), keepdims=True,
            dtype=np.float64,
        ).astype(np.float32)

        del training

        require((std > 1e-8).all(), "Degenerate lead")

        x -= mean
        x /= std

        atomic_npz(
            output / f"normalization_{view}.npz",
            mean=mean,
            std=std,
            leads=np.asarray([LEADS[i] for i in columns]),
        )

        for architecture in ARCHITECTURES:
            name = f"{architecture}_{view}"
            seed_scores = []

            for seed in SEEDS:
                path = checkpoints / f"{name}_{seed}.npz"
                weights = checkpoints / f"{name}_{seed}.pt"

                if path.exists() and weights.exists():
                    with np.load(path, allow_pickle=False) as z:
                        np.testing.assert_array_equal(
                            z["ecg_id"], ids
                        )

                        p = z["probabilities"]

                        require(
                            p.shape == (2146, 5)
                            and np.isfinite(p).all()
                            and ((p >= 0) & (p <= 1)).all(),
                            "Invalid cached predictions",
                        )

                        epoch = int(z["best_epoch"])
                        loss = float(z["stopping_loss"])
                        seconds = float(z["seconds"])
                        count = int(z["parameters"])

                    action = "REUSED"

                else:
                    print(
                        f"\nTRAINING | {name} | seed {seed}",
                        flush=True,
                    )

                    p, epoch, loss, seconds, count = train_one(
                        architecture,
                        x,
                        targets,
                        eligible,
                        folds,
                        seed,
                        weights,
                    )

                    atomic_npz(
                        path,
                        ecg_id=ids,
                        probabilities=p,
                        best_epoch=epoch,
                        stopping_loss=loss,
                        seconds=seconds,
                        parameters=count,
                    )

                    trained += 1
                    action = "SAVED"

                seed_scores.append(p)

                scores = metrics(y, valid, p)

                run_rows.append({
                    "model": name,
                    "seed": seed,
                    "best_epoch": epoch,
                    "stopping_loss": loss,
                    "parameters": count,
                    "seconds": seconds,
                    "macro_AUROC": scores.AUROC.mean(),
                    "macro_AP": scores.AP.mean(),
                    "macro_F1": scores.F1.mean(),
                })

                save_csv(
                    pd.DataFrame(run_rows),
                    output / "individual_results.csv",
                )

                completed += 1

                elapsed = perf_counter() - start

                eta = (
                    elapsed / trained * (20 - completed)
                    if trained else 0
                )

                print(
                    f"{action} {completed}/20 | "
                    f"{name} | seed={seed} | "
                    f"AUROC={scores.AUROC.mean():.5f} | "
                    f"AP={scores.AP.mean():.5f} | "
                    f"elapsed={elapsed / 60:.1f} min | "
                    f"ETA={eta / 60:.1f} min",
                    flush=True,
                )

            ensemble = np.mean(
                np.stack(seed_scores).astype(np.float64),
                axis=0,
            )

            predictions[name] = ensemble

            atomic_npz(
                output / f"{name}_ensemble.npz",
                ecg_id=ids,
                patient_id=patients,
                actual=y,
                eligible=valid,
                classes=np.asarray(CLASSES),
                probabilities=ensemble,
                seed_probabilities=np.stack(seed_scores),
                seeds=np.asarray(SEEDS),
            )

        del x
        gc.collect()

    overall = []
    per_class = []

    for name, p in predictions.items():
        scores = metrics(y, valid, p)
        scores.insert(0, "model", name)

        per_class.append(scores)

        overall.append({
            "model": name,
            "macro_AUROC": scores.AUROC.mean(),
            "macro_AP": scores.AP.mean(),
            "macro_F1": scores.F1.mean(),
        })

    overall = pd.DataFrame(overall).sort_values(
        "macro_AUROC", ascending=False
    )

    save_csv(
        overall,
        output / "ensemble_results.csv",
    )

    save_csv(
        pd.concat(per_class, ignore_index=True),
        output / "per_class_results.csv",
    )

    print("\n=== FINAL MATCHED RANKINGS ===")
    print(overall.round(6).to_string(index=False))

    results = bootstrap(
        patients,
        y,
        valid,
        predictions,
        output,
    )

    save_csv(
        results,
        output / "paired_comparisons.csv",
    )

    print("\n=== PAIRED PATIENT COMPARISONS ===")
    print("Positive differences favor TCG.")
    print(results.round(6).to_string(index=False))

    elapsed = perf_counter() - start

    (output / "DONE.txt").write_text(
        f"Training runs: {completed}\n"
        f"Bootstrap draws: {N_BOOT}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed / 3600:.2f} hours")
    print(f"DONE | {output}")


if __name__ == "__main__":
    import fcntl

    ROOT.mkdir(parents=True, exist_ok=True)

    with (ROOT / ".lock").open("a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        main()