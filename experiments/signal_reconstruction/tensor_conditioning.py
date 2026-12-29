"""Evaluate TCG-conditioned neural ECG reconstruction."""

from pathlib import Path
from time import perf_counter
import copy
import fcntl
import hashlib
import json
import os

import numpy as np
import pandas as pd
import torch
from torch import nn

from scipy.signal import savgol_filter

from experiments.signal_reconstruction import residual_reconstruction as u1


U1 = Path('results/residual_reconstruction')
ROOT = Path("results/tensor_conditioning_v1")

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

SEEDS = (42, 43, 44, 45, 46)

VARIANTS = (
    "A_waveform",
    "B_smoothed",
    "C_reconstruction",
    "D_parameters",
    "E_combined",
    "F_learned",
    "G_shuffled",
)

EPOCHS = 60
PATIENCE = 10
BATCH = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
N_BOOT = 10000

METRICS = (
    "rmse_uV",
    "nrmse_pct",
    "mae_uV",
    "qrs_rmse_uV",
    "late_rmse_uV",
    "correlation",
    "snr_gain_db",
    "qrs_peak_error_uV",
    "qrs_trough_error_uV",
)

HIGHER_BETTER = {"correlation", "snr_gain_db"}

COMPARISONS = (
    ("D_parameters", "A_waveform"),
    ("D_parameters", "F_learned"),
    ("D_parameters", "G_shuffled"),
    ("E_combined", "C_reconstruction"),
    ("E_combined", "A_waveform"),
    ("C_reconstruction", "A_waveform"),
    ("B_smoothed", "A_waveform"),
    ("E_combined", "F_learned"),
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def save_npz(path, **arrays):
    temporary = path.with_suffix(".tmp")

    with temporary.open("wb") as f:
        np.savez_compressed(f, **arrays)

    os.replace(temporary, path)


def load_data():
    metadata = pd.read_csv(U1 / "cohort.csv")

    require(len(metadata) == 896, "Unexpected U1 cohort size.")
    require(metadata.ecg_id.is_unique, "Repeated ECG IDs.")
    require(metadata.patient_id.is_unique, "Repeated patients.")

    expected = {
        "train": 512,
        "stopping": 128,
        "validation": 256,
    }

    require(
        metadata.split.value_counts().to_dict() == expected,
        "Unexpected U1 split counts.",
    )

    clean, reference = u1.load_reference()
    noise = u1.load_noise()

    rows = metadata["row"].to_numpy(dtype=int)
    aligned = reference.iloc[rows].reset_index(drop=True)

    for column in ("ecg_id", "patient_id", "label"):
        np.testing.assert_array_equal(
            metadata[column].to_numpy(),
            aligned[column].to_numpy(),
        )

    target = np.asarray(clean[rows], dtype=np.float64)

    require(
        target.shape == (896, 288),
        f"Unexpected target shape: {target.shape}",
    )

    observed = []
    reconstructed = []
    parameters = []

    for row in metadata.itertuples(index=False):
        path = U1 / "fitted_beats" / f"{int(row.ecg_id)}.npz"

        require(path.exists(), f"Missing existing fit: {path}")

        with np.load(path, allow_pickle=False) as z:
            require(
                int(z["ecg_id"].item()) == int(row.ecg_id),
                "ECG ID mismatch.",
            )

            require(
                int(z["patient_id"].item()) == int(row.patient_id),
                "Patient ID mismatch.",
            )

            require(
                bool(z["converged"].item()),
                f"Nonconverged fit: {row.ecg_id}",
            )

            start = int(row.noise_start)

            require(
                int(z["noise_start"].item()) == start,
                "Noise offset mismatch.",
            )

            x = np.asarray(z["observed"]).reshape(-1)
            r = np.asarray(z["reconstruction"]).reshape(-1)
            p = np.asarray(z["parameters"]).reshape(-1)

            require(x.shape == (288,), "Invalid observed beat.")
            require(r.shape == (288,), "Invalid reconstruction.")
            require(p.shape == (31,), "Expected 31 TCG parameters.")

            artifact = noise[start:start + 288]
            expected_x = u1.corrupt(clean[int(row.row)], artifact)

            np.testing.assert_allclose(
                x,
                expected_x,
                rtol=1e-5,
                atol=1e-7,
            )

            observed.append(x)
            reconstructed.append(r)
            parameters.append(p)

    x = np.asarray(observed, dtype=np.float64)
    r = np.asarray(reconstructed, dtype=np.float64)
    p = np.asarray(parameters, dtype=np.float64)

    for array in (x, r, p, target):
        require(np.isfinite(array).all(), "Nonfinite input.")

    print("\n=== VERIFIED COHORT ===")
    print(pd.crosstab(metadata.label, metadata.split))
    print(f"Existing fits reused: {len(x)}")
    print(f"TCG parameter matrix: {p.shape}")
    print(f"Waveform matrix: {x.shape}")

    return metadata, x, target, r, p


def normalize(metadata, x, target, reconstruction, parameters):
    train = metadata.split.eq("train").to_numpy()

    mean = x[train].mean()
    scale = x[train].std()

    require(scale > 1e-10, "Invalid waveform scale.")

    p_mean = parameters[train].mean(axis=0)
    p_std = parameters[train].std(axis=0)
    p_std = np.where(p_std < 1e-8, 1.0, p_std)

    smooth = savgol_filter(
        x,
        window_length=11,
        polyorder=3,
        axis=1,
    )

    arrays = {
        "waveform": (x - mean) / scale,
        "target": (target - mean) / scale,
        "reconstruction": (reconstruction - mean) / scale,
        "smooth": (smooth - mean) / scale,
        "parameters": (parameters - p_mean) / p_std,
    }

    for key, value in arrays.items():
        require(np.isfinite(value).all(), f"Invalid {key}")

    return arrays, mean, scale, p_mean, p_std


def shuffled_parameters(metadata, parameters, seed):
    rng = np.random.default_rng(seed + 10000)
    shuffled = parameters.copy()

    for split in ("train", "stopping", "validation"):
        indices = np.flatnonzero(
            metadata.split.eq(split).to_numpy()
        )

        permutation = rng.permutation(indices)

        while np.any(permutation == indices):
            permutation = rng.permutation(indices)

        shuffled[indices] = parameters[permutation]

    return shuffled


class TensorConditionedUNet(u1.ResidualUNet):
    def __init__(self, variant):
        super().__init__()

        self.variant = variant

        # All variants instantiate identical conditioning modules.
        self.film = nn.Sequential(
            nn.Linear(31, 64),
            nn.SiLU(),
            nn.Linear(64, 192),
        )

        self.embedding = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3),
            nn.SiLU(),
            nn.Conv1d(16, 16, 5, padding=2),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
            nn.Linear(128, 31),
        )

        # Begin with identity modulation.
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, x, parameters):
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))

        middle = self.middle(self.pool(e3))

        if self.variant in {
            "D_parameters",
            "E_combined",
            "F_learned",
            "G_shuffled",
        }:
            if self.variant == "F_learned":
                condition = self.embedding(x[:, :1])
            else:
                condition = parameters

            gamma, beta = self.film(condition).chunk(2, dim=1)

            middle = (
                middle * (1.0 + gamma.unsqueeze(-1))
                + beta.unsqueeze(-1)
            )

        d3 = self.decoder3(
            torch.cat([self.up3(middle), e3], dim=1)
        )

        d2 = self.decoder2(
            torch.cat([self.up2(d3), e2], dim=1)
        )

        d1 = self.decoder1(
            torch.cat([self.up1(d2), e1], dim=1)
        )

        return x[:, :1] + self.output(d1)


def make_inputs(variant, arrays, metadata, seed):
    waveform = arrays["waveform"]

    second = np.zeros_like(waveform)

    if variant == "B_smoothed":
        second = arrays["smooth"]

    elif variant in {"C_reconstruction", "E_combined"}:
        second = arrays["reconstruction"]

    parameters = arrays["parameters"]

    if variant == "G_shuffled":
        parameters = shuffled_parameters(
            metadata, parameters, seed
        )

    x = np.stack([waveform, second], axis=1)
    y = arrays["target"][:, None, :]

    return tuple(
        torch.as_tensor(
            value,
            dtype=torch.float32,
            device=DEVICE,
        )
        for value in (x, parameters, y)
    )


def smoke_test():
    print("\n=== NETWORK VERIFICATION ===")

    for variant in VARIANTS:
        u1.seed_everything(42)

        model = TensorConditionedUNet(variant).to(DEVICE)

        x = torch.randn(4, 2, 288, device=DEVICE)
        p = torch.randn(4, 31, device=DEVICE)

        result = model(x, p)

        require(
            result.shape == (4, 1, 288),
            f"Invalid output shape: {variant}",
        )

        require(
            torch.isfinite(result).all().item(),
            f"Nonfinite prediction: {variant}",
        )

        loss = result.square().mean()
        loss.backward()

        require(
            all(
                torch.isfinite(t.grad).all().item()
                for t in model.parameters()
                if t.grad is not None
            ),
            f"Nonfinite gradients: {variant}",
        )

        print(f"PASS | {variant}")

        del model, result, loss

    if DEVICE.type == "mps":
        torch.mps.empty_cache()


def fit_model(
    variant,
    seed,
    arrays,
    metadata,
    mean,
    scale,
    output,
):
    u1.seed_everything(seed)

    x, parameters, y = make_inputs(
        variant, arrays, metadata, seed
    )

    train = np.flatnonzero(metadata.split.eq("train"))
    stopping = np.flatnonzero(metadata.split.eq("stopping"))
    validation = np.flatnonzero(metadata.split.eq("validation"))

    stop_idx = torch.as_tensor(
        stopping, dtype=torch.long, device=DEVICE
    )

    val_idx = torch.as_tensor(
        validation, dtype=torch.long, device=DEVICE
    )

    model = TensorConditionedUNet(variant).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    criterion = nn.MSELoss()

    # Independent shuffle generator preserves identical batch order.
    rng = np.random.default_rng(seed)

    best_loss = np.inf
    best_epoch = 0
    best_state = None
    stale = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()

        order = rng.permutation(train)
        loss_total = 0.0

        for start in range(0, len(order), BATCH):
            indices = torch.as_tensor(
                order[start:start + BATCH],
                dtype=torch.long,
                device=DEVICE,
            )

            optimizer.zero_grad(set_to_none=True)

            prediction = model(
                x[indices],
                parameters[indices],
            )

            loss = criterion(prediction, y[indices])

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True,
            )

            optimizer.step()

            loss_total += loss.detach().item() * len(indices)

        model.eval()

        with torch.no_grad():
            prediction = model(
                x[stop_idx],
                parameters[stop_idx],
            )

            stop_loss = criterion(
                prediction,
                y[stop_idx],
            ).item()

        require(np.isfinite(stop_loss), "Invalid stopping loss.")

        history.append({
            "epoch": epoch,
            "train_mse": loss_total / len(train),
            "stopping_mse": stop_loss,
        })

        if stop_loss < best_loss:
            best_loss = stop_loss
            best_epoch = epoch

            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

            stale = 0
        else:
            stale += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"  Epoch {epoch:02d} | "
                f"train={loss_total / len(train):.6f} | "
                f"stopping={stop_loss:.6f}",
                flush=True,
            )

        if stale >= PATIENCE:
            break

    require(best_state is not None, "No valid model checkpoint.")

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        predictions = []

        for idx in val_idx.split(BATCH):
            result = model(x[idx], parameters[idx])
            predictions.append(result[:, 0].cpu().numpy())

    predictions = np.concatenate(predictions).astype(np.float64)
    predictions = predictions * scale + mean

    require(
        predictions.shape == (256, 288),
        "Unexpected validation prediction shape.",
    )

    require(
        np.isfinite(predictions).all(),
        "Nonfinite validation prediction.",
    )

    name = f"{variant}_seed{seed}"

    model_path = output / "models" / f"{name}.pt"
    temporary = model_path.with_suffix(".tmp")

    torch.save(best_state, temporary)
    os.replace(temporary, model_path)

    pd.DataFrame(history).to_csv(
        output / "history" / f"{name}.csv",
        index=False,
    )

    del model, optimizer, x, y, parameters, best_state

    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    return predictions, best_epoch, best_loss


def paired_bootstrap(results, output):
    rng = np.random.default_rng(20261223)

    # Average within patients across seeds before resampling.
    averaged = results.groupby(
        ["variant", "patient_id"]
    )[list(METRICS)].mean()

    patients = np.sort(results.patient_id.unique())

    require(len(patients) == 256, "Unexpected patient count.")

    indices = rng.integers(
        0, len(patients),
        size=(N_BOOT, len(patients)),
    )

    rows = []

    for candidate, comparator in COMPARISONS:
        a = averaged.loc[candidate].loc[patients]
        b = averaged.loc[comparator].loc[patients]

        for metric in METRICS:
            improvement = (
                a[metric].to_numpy()
                - b[metric].to_numpy()
            )

            if metric not in HIGHER_BETTER:
                improvement = -improvement

            require(
                np.isfinite(improvement).all(),
                f"Invalid bootstrap metric: {metric}",
            )

            draws = np.median(
                improvement[indices],
                axis=1,
            )

            lo, hi = np.quantile(draws, [0.025, 0.975])

            # Bonferroni correction across comparisons per metric.
            tail = 0.025 / len(COMPARISONS)

            adj_lo, adj_hi = np.quantile(
                draws, [tail, 1.0 - tail]
            )

            rows.append({
                "candidate": candidate,
                "comparator": comparator,
                "metric": metric,
                "patients": len(patients),
                "median_improvement": np.median(improvement),
                "mean_improvement": improvement.mean(),
                "win_pct": 100 * np.mean(improvement > 0),
                "lower_95": lo,
                "upper_95": hi,
                "adjusted_lower": adj_lo,
                "adjusted_upper": adj_hi,
                "adjusted_excludes_zero": (
                    adj_lo > 0 or adj_hi < 0
                ),
            })

    table = pd.DataFrame(rows)

    table.to_csv(
        output / "paired_bootstrap.csv",
        index=False,
    )

    print("\n=== PAIRED PATIENT BOOTSTRAP ===")
    print("Positive differences favor the candidate.")

    for metric in (
        "rmse_uV",
        "qrs_rmse_uV",
        "late_rmse_uV",
        "qrs_peak_error_uV",
    ):
        print(f"\n=== {metric} ===")

        subset = table.loc[
            table.metric.eq(metric),
            [
                "candidate",
                "comparator",
                "median_improvement",
                "win_pct",
                "lower_95",
                "upper_95",
                "adjusted_lower",
                "adjusted_upper",
                "adjusted_excludes_zero",
            ],
        ]

        print(subset.round(5).to_string(index=False))

    return table


def summarize(results, output):
    require(
        len(results) == len(VARIANTS) * len(SEEDS) * 256,
        "Incomplete evaluation table.",
    )

    require(
        not results.duplicated(
            ["variant", "seed", "patient_id"]
        ).any(),
        "Duplicate evaluation rows.",
    )

    results.to_csv(
        output / "patient_results.csv",
        index=False,
    )

    patient_means = results.groupby(
        ["variant", "patient_id", "label"],
        as_index=False,
    )[list(METRICS)].mean()

    patient_means.to_csv(
        output / "patient_seed_averages.csv",
        index=False,
    )

    overall = patient_means.groupby(
        "variant"
    )[list(METRICS)].median()

    overall.to_csv(output / "overall_results.csv")

    print("\n=== OVERALL RESULTS ===")
    print(overall.round(5).to_string())

    individual = results.groupby(
        ["variant", "seed"]
    )[list(METRICS)].median()

    individual.to_csv(output / "individual_seed_results.csv")

    seed_summary = individual.groupby(
        level="variant"
    ).agg(["mean", "std"])

    seed_summary.to_csv(output / "seed_summary.csv")

    print("\n=== FIVE-SEED STABILITY ===")
    print(
        seed_summary[
            ["rmse_uV", "qrs_rmse_uV", "late_rmse_uV"]
        ].round(5).to_string()
    )

    subgroup = patient_means.groupby(
        ["label", "variant"]
    )[list(METRICS)].median()

    subgroup.to_csv(output / "diagnostic_subgroups.csv")

    print("\n=== DIAGNOSTIC SUBGROUPS ===")
    print(
        subgroup[
            [
                "rmse_uV",
                "qrs_rmse_uV",
                "late_rmse_uV",
                "snr_gain_db",
            ]
        ].round(5).to_string()
    )

    paired_bootstrap(results, output)


def run():
    start = perf_counter()

    torch.set_num_threads(1)

    print("=== UNICARDIO U2 ===")
    print("Explicit TCG parameter conditioning")
    print(f"Device: {DEVICE}")
    print(f"Architectures: {len(VARIANTS)}")
    print(f"Seeds: {len(SEEDS)}")
    print(f"Planned training runs: {len(VARIANTS) * len(SEEDS)}")

    smoke_test()

    metadata, observed, target, reconstruction, parameters = (
        load_data()
    )

    arrays, mean, scale, p_mean, p_std = normalize(
        metadata,
        observed,
        target,
        reconstruction,
        parameters,
    )

    h = hashlib.sha256()

    for value in (
        observed,
        target,
        reconstruction,
        parameters,
    ):
        h.update(np.ascontiguousarray(value).tobytes())

    config = {
        "source_hash": digest(__file__),
        "u1_source_hash": digest(u1.__file__),
        "cohort_hash": digest(U1 / "cohort.csv"),
        "data_hash": h.hexdigest(),
        "u1_run": str(U1),
        "variants": VARIANTS,
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "batch": BATCH,
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "bootstrap": N_BOOT,
        "device": str(DEVICE),
        "torch_version": str(torch.__version__),
        "primary_comparison": "D_parameters vs A_waveform",
        "primary_metric": "rmse_uV",
    }

    fingerprint = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('tensor_conditioning', fingerprint)

    for folder in (
        output,
        output / "checkpoints",
        output / "models",
        output / "history",
    ):
        folder.mkdir(parents=True, exist_ok=True)

    print(f"\nFingerprint: {fingerprint}")
    print(f"Output: {output}")

    (output / "configuration.json").write_text(
        json.dumps(config, indent=2)
    )

    metadata.to_csv(output / "cohort.csv", index=False)

    save_npz(
        output / "normalization.npz",
        waveform_mean=mean,
        waveform_std=scale,
        parameter_mean=p_mean,
        parameter_std=p_std,
    )

    validation = metadata.split.eq("validation").to_numpy()
    val_meta = metadata.loc[validation].reset_index(drop=True)

    reference = target[validation]
    noisy = observed[validation]

    all_results = []

    completed = 0
    trained = 0
    total = len(SEEDS) * len(VARIANTS)

    for seed in SEEDS:
        for variant in VARIANTS:
            name = f"{variant}_seed{seed}"

            path = output / "checkpoints" / f"{name}.npz"

            if path.exists():
                with np.load(path, allow_pickle=False) as z:
                    np.testing.assert_array_equal(
                        z["ecg_id"],
                        val_meta.ecg_id.to_numpy(),
                    )

                    require(
                        str(z["fingerprint"].item()) == fingerprint,
                        "Checkpoint fingerprint mismatch.",
                    )

                    predictions = z["predictions"]

                    require(
                        predictions.shape == (256, 288)
                        and np.isfinite(predictions).all(),
                        f"Invalid checkpoint: {path}",
                    )

                print(f"REUSED | {name}")

            else:
                print(
                    f"\nTRAINING {completed + 1}/{total} | "
                    f"{variant} | seed {seed}",
                    flush=True,
                )

                predictions, epoch, loss = fit_model(
                    variant,
                    seed,
                    arrays,
                    metadata,
                    mean,
                    scale,
                    output,
                )

                save_npz(
                    path,
                    ecg_id=val_meta.ecg_id.to_numpy(),
                    patient_id=val_meta.patient_id.to_numpy(),
                    predictions=predictions,
                    fingerprint=fingerprint,
                    best_epoch=epoch,
                    stopping_loss=loss,
                )

                trained += 1

                print(
                    f"Best epoch: {epoch} | "
                    f"Stopping loss: {loss:.7f}"
                )

            scores = pd.DataFrame(
                u1.evaluate(
                    variant,
                    predictions,
                    reference,
                    noisy,
                    val_meta,
                )
            )

            require(len(scores) == 256, "Missing evaluations.")

            scores["variant"] = variant
            scores["seed"] = seed

            all_results.append(scores)

            completed += 1
            elapsed = perf_counter() - start

            eta = (
                elapsed / trained * (total - completed)
                if trained else 0
            )

            print(
                f"SAVED {completed}/{total} | "
                f"{name} | "
                f"RMSE={scores.rmse_uV.median():.4f} uV | "
                f"QRS={scores.qrs_rmse_uV.median():.4f} uV | "
                f"elapsed={elapsed / 60:.2f} min | "
                f"ETA={eta / 60:.2f} min",
                flush=True,
            )

    results = pd.concat(all_results, ignore_index=True)

    summarize(results, output)

    elapsed = perf_counter() - start

    (output / "DONE.txt").write_text(
        f"Completed runs: {completed}\n"
        f"Evaluation rows: {len(results)}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")
    print(f"DONE | {output}")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)

    with (ROOT / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError:
            raise SystemExit("U2 is already running.")

        run()


if __name__ == "__main__":
    main()