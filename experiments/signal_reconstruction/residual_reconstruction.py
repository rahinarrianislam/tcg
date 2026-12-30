"""Test TCG conditioning for neural ECG denoising."""

from pathlib import Path
from importlib import import_module
from time import perf_counter
import hashlib
import json
import os
import random

import numpy as np
import pandas as pd
import scipy
import torch
import wfdb

from scipy.signal import butter, sosfiltfilt
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


tcg = import_module("preprocessing.cdf10_model")

CACHE = Path("paired_median_ii_v1_v5_ids_v3.npz")

NOISE = (
    Path.home()
    / "tcg-data"
    / "physionet"
    / "nstdb"
    / "1.0.0"
    / "em"
)

ROOT = Path("results/residual_reconstruction_v1")

FS = 360
LENGTH = 288
LEAD = "V5"

SEED = 42
SNR_DB = 10

SIZES = {
    "train": 512,
    "stopping": 128,
    "validation": 256,
}

BATCH_SIZE = 32
MAX_EPOCHS = 60
PATIENCE = 10
LEARNING_RATE = 0.001

TIME = np.arange(-90, 198) * 1000 / FS

QRS = (TIME >= -60) & (TIME < 80)
LATE = (TIME >= 80) & (TIME < 350)

DEVICE = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if DEVICE.type == "mps":
        torch.mps.manual_seed(seed)


def digest(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def configuration():
    return {
        "experiment": "unicardio_u1",
        "lead": LEAD,
        "sampling_hz": FS,
        "length": LENGTH,
        "snr_db": SNR_DB,
        "seed": SEED,
        "sizes": SIZES,
        "batch_size": BATCH_SIZE,
        "epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "learning_rate": LEARNING_RATE,
        "device": str(DEVICE),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "wfdb": wfdb.__version__,
        "source_hash": digest(__file__),
        "cache_hash": digest(CACHE),
        "noise_hash": digest(NOISE.with_suffix(".dat")),
        "noise_header_hash": digest(NOISE.with_suffix(".hea")),
        "fitter_hash": digest(tcg.__file__),
        "waveform_model_hash": digest(tcg.fit.__file__),
    }


def rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x), axis=axis))


def load_reference():
    with np.load(CACHE, allow_pickle=False) as z:
        required = {
            "x",
            "ecg_id",
            "patient_id",
            "strat_fold",
            "leads",
            "y",
            "classes",
        }

        require(
            required.issubset(z.files),
            f"Missing cache fields: {required - set(z.files)}",
        )

        np.testing.assert_array_equal(
            z["leads"],
            ["II", "V1", "V5"],
        )

        ids = z["ecg_id"]
        patients = z["patient_id"]
        folds = z["strat_fold"]
        labels = z["y"]
        classes = z["classes"]

        # Use measured median beats only.
        x = z["x"]

        require(
            x.shape == (19228, 2, 3, LENGTH),
            f"Unexpected cache shape: {x.shape}",
        )

        clean = x[:, 0, 2, :].astype(np.float64)

    require(np.isfinite(clean).all(), "Nonfinite waveforms")
    require(np.isfinite(patients).all(), "Missing patient IDs")
    require(np.unique(ids).size == len(ids), "Duplicate ECG IDs")
    require(np.isin(folds, np.arange(1, 10)).all(), "Invalid folds")

    require(
        labels.ndim == 1
        and np.issubdtype(labels.dtype, np.integer),
        "Unexpected label format",
    )

    require(
        ((labels >= 0) & (labels < len(classes))).all(),
        "Invalid class indices",
    )

    metadata = pd.DataFrame({
        "ecg_id": ids,
        "patient_id": patients,
        "fold": folds,
        "label": classes[labels],
        "row": np.arange(len(ids)),
    })

    require(
        metadata.groupby("patient_id").fold.nunique().max() == 1,
        "Patient crosses folds",
    )

    return clean, metadata


def select_cohort(metadata):
    rng = np.random.default_rng(SEED)

    selected = []

    # Sample within splits to keep the pilot independent of validation performance.
    for split, count in SIZES.items():
        if split == "train":
            mask = metadata.fold.between(1, 7)

        elif split == "stopping":
            mask = metadata.fold.eq(8)

        else:
            mask = metadata.fold.eq(9)

        subset = metadata.loc[mask].copy()

        # Randomly retain one ECG per patient.
        subset = subset.iloc[
            rng.permutation(len(subset))
        ].drop_duplicates("patient_id")

        require(
            len(subset) >= count,
            f"Insufficient patients for {split}",
        )

        subset = subset.iloc[:count].copy()
        subset["split"] = split

        selected.append(subset)

    cohort = pd.concat(selected, ignore_index=True)

    require(
        cohort.patient_id.is_unique,
        "Patient leakage between subsets",
    )

    require(
        cohort.ecg_id.is_unique,
        "Repeated ECG selection",
    )

    return cohort


def load_noise():
    record = wfdb.rdrecord(str(NOISE))

    require(record.fs == FS, "Noise sampling mismatch")
    require(record.n_sig == 2, "Unexpected noise channels")

    noise = record.p_signal[:, 0].astype(np.float64)

    require(np.isfinite(noise).all(), "Nonfinite noise")

    return noise


def assign_noise_segments(cohort, noise):
    rng = np.random.default_rng(SEED + 1)

    # Separate temporal regions for each dataset split.
    regions = {
        "train": (0, 360000),
        "stopping": (370000, 460000),
        "validation": (470000, len(noise)),
    }

    cohort = cohort.copy()
    cohort["noise_start"] = -1

    # Allocate distinct noise regions so evaluation cannot reuse training artifacts.
    for split, (left, right) in regions.items():
        positions = np.arange(
            left,
            right - LENGTH + 1,
            LENGTH + 120,
        )

        positions = np.asarray([
            start
            for start in positions
            if np.std(noise[start:start + LENGTH]) > 1e-10
        ])

        index = cohort.index[cohort.split.eq(split)]

        require(
            len(positions) >= len(index),
            f"Insufficient independent noise windows for {split}",
        )

        cohort.loc[index, "noise_start"] = rng.choice(
            positions,
            size=len(index),
            replace=False,
        )

    # Check for overlapping noise segments after combining the partitions.
    starts = np.sort(cohort.noise_start.to_numpy())

    require(
        (np.diff(starts) >= LENGTH).all(),
        "Overlapping noise segments",
    )

    require((starts >= 0).all(), "Invalid noise position")
    require(starts[-1] + LENGTH <= len(noise), "Noise overrun")

    return cohort


def corrupt(reference, artifact):
    artifact = artifact - artifact.mean()

    signal_rms = rms(reference - reference.mean())
    noise_rms = rms(artifact)

    require(signal_rms > 1e-10, "Flat ECG waveform")
    require(noise_rms > 1e-10, "Flat artifact")

    # RMS is an amplitude, so convert decibels with a factor of 20.
    scale = signal_rms / (
        noise_rms * 10 ** (SNR_DB / 20)
    )

    noisy = reference + scale * artifact

    achieved = 20 * np.log10(
        signal_rms / rms(noisy - reference)
    )

    require(
        abs(achieved - SNR_DB) < 1e-6,
        "Incorrect injected SNR",
    )

    return noisy


def conventional_filter(x):
    sos = butter(
        1,
        [0.5, 45.0],
        btype="bandpass",
        fs=FS,
        output="sos",
    )

    return sosfiltfilt(sos, x)


def prepare_data(cohort, clean, noise, output):
    checkpoint_dir = output / "fitted_beats"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    references = []
    observations = []
    reconstructions = []
    filtered = []
    statuses = []

    started = perf_counter()

    # Pair every noisy input with its own uncorrupted reference beat.
    for i, row in enumerate(
        cohort.itertuples(index=False),
        1,
    ):
        eid = int(row.ecg_id)

        reference = clean[row.row]

        start = int(row.noise_start)

        artifact = noise[start:start + LENGTH]

        observed = corrupt(reference, artifact)

        checkpoint = checkpoint_dir / f"{eid}.npz"

        if not checkpoint.exists():
            try:
                result = tcg.fit_10cdf_beat(observed)

                reconstruction = np.asarray(
                    result["fitted_mV"],
                    dtype=float,
                )

                require(
                    reconstruction.shape == (LENGTH,),
                    "Fitted waveform shape mismatch",
                )

                require(
                    np.isfinite(reconstruction).all(),
                    "Nonfinite TCG reconstruction",
                )

                converged = bool(result["converged"])

                parameters = np.asarray(
                    result["params"],
                    dtype=float,
                )

                require(
                    parameters.shape == (31,),
                    "Unexpected parameter dimensions",
                )

                require(
                    np.isfinite(parameters).all(),
                    "Nonfinite fitted parameters",
                )

                error = ""

            except (
                ValueError,
                RuntimeError,
                FloatingPointError,
                np.linalg.LinAlgError,
            ) as exc:
                reconstruction = observed.copy()
                parameters = np.full(31, np.nan)
                converged = False
                error = f"{type(exc).__name__}: {exc}"

            temporary = checkpoint.with_suffix(".tmp.npz")

            np.savez_compressed(
                temporary,
                ecg_id=eid,
                patient_id=row.patient_id,
                noise_start=start,
                observed=observed,
                reconstruction=reconstruction,
                parameters=parameters,
                converged=converged,
                error=error,
            )

            os.replace(temporary, checkpoint)

        with np.load(checkpoint, allow_pickle=False) as z:
            require(z["ecg_id"].item() == eid, "ECG mismatch")

            require(
                z["patient_id"].item() == row.patient_id,
                "Patient mismatch",
            )

            require(
                z["noise_start"].item() == start,
                "Noise segment mismatch",
            )

            np.testing.assert_allclose(
                z["observed"],
                observed,
                atol=1e-10,
                rtol=1e-10,
            )

            reconstruction = z["reconstruction"]
            converged = bool(z["converged"].item())
            error = str(z["error"].item())

        require(
            reconstruction.shape == (LENGTH,)
            and np.isfinite(reconstruction).all(),
            "Invalid reconstruction checkpoint",
        )

        references.append(reference)
        observations.append(observed)
        reconstructions.append(reconstruction)
        filtered.append(conventional_filter(observed))

        statuses.append({
            "ecg_id": eid,
            "split": row.split,
            "converged": converged,
            "error": error,
        })

        if i % 25 == 0 or i == len(cohort):
            elapsed = perf_counter() - started

            print(
                f"Prepared {i}/{len(cohort)} | "
                f"{elapsed / 60:.2f} minutes",
                flush=True,
            )

    # Retain fit outcomes alongside reconstructions to make failures auditable.
    status = pd.DataFrame(statuses)

    status.to_csv(
        output / "fit_status.csv",
        index=False,
    )

    print("\n=== TCG FIT STATUS ===")

    print(
        status.groupby("split").converged.agg(
            ["count", "sum", "mean"]
        ).to_string()
    )

    # Keep all selected ECGs, including failed fits.
    # Exception cases use the noisy waveform as fallback.
    return {
        "reference": np.stack(references),
        "noisy": np.stack(observations),
        "tcg": np.stack(reconstructions),
        "bandpass": np.stack(filtered),
        "converged": status.converged.to_numpy(),
    }


class ConvBlock(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv1d(inputs, outputs, 7, padding=3),
            nn.GroupNorm(4, outputs),
            nn.SiLU(),
            nn.Conv1d(outputs, outputs, 5, padding=2),
            nn.GroupNorm(4, outputs),
            nn.SiLU(),
        )

        self.skip = (
            nn.Conv1d(inputs, outputs, 1)
            if inputs != outputs
            else nn.Identity()
        )

    def forward(self, x):
        return self.layers(x) + self.skip(x)


class ResidualUNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder1 = ConvBlock(2, 16)
        self.encoder2 = ConvBlock(16, 32)
        self.encoder3 = ConvBlock(32, 64)

        self.pool = nn.MaxPool1d(2)

        self.middle = ConvBlock(64, 96)

        self.up3 = nn.ConvTranspose1d(
            96, 64, kernel_size=2, stride=2
        )

        self.decoder3 = ConvBlock(128, 64)

        self.up2 = nn.ConvTranspose1d(
            64, 32, kernel_size=2, stride=2
        )

        self.decoder2 = ConvBlock(64, 32)

        self.up1 = nn.ConvTranspose1d(
            32, 16, kernel_size=2, stride=2
        )

        self.decoder1 = ConvBlock(32, 16)

        self.output = nn.Conv1d(16, 1, 1)

        # Begin with an identity reconstruction.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))

        middle = self.middle(self.pool(e3))

        d3 = self.decoder3(
            torch.cat([self.up3(middle), e3], dim=1)
        )

        d2 = self.decoder2(
            torch.cat([self.up2(d3), e2], dim=1)
        )

        d1 = self.decoder1(
            torch.cat([self.up1(d2), e1], dim=1)
        )

        # Predict the correction while keeping a direct path for the noisy beat.
        correction = self.output(d1)

        return x[:, :1] + correction


def train_network(
    name,
    inputs,
    targets,
    training,
    stopping,
    validation,
    output,
):
    seed_everything(SEED)

    net = ResidualUNet().to(DEVICE)

    parameters = sum(
        p.numel() for p in net.parameters()
        if p.requires_grad
    )

    print(f"\n=== TRAINING {name} ===")
    print(f"Parameters: {parameters:,}")

    x = torch.from_numpy(
        inputs.astype(np.float32)
    )

    y = torch.from_numpy(
        targets[:, None, :].astype(np.float32)
    )

    # Use separate examples for gradient updates, stopping and final evaluation.
    training_indices = np.flatnonzero(training)
    stopping_indices = np.flatnonzero(stopping)
    validation_indices = np.flatnonzero(validation)

    generator = torch.Generator().manual_seed(SEED)

    loader = DataLoader(
        TensorDataset(
            x[training_indices],
            y[training_indices],
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    sx = x[stopping_indices].to(DEVICE)
    sy = y[stopping_indices].to(DEVICE)

    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    loss_function = nn.MSELoss()

    best_loss = float("inf")
    best_epoch = 0
    stale = 0

    history = []

    path = output / f"{name}_best.pt"

    for epoch in range(1, MAX_EPOCHS + 1):
        net.train()

        accumulated = 0.0
        examples = 0

        for bx, by in loader:
            bx = bx.to(DEVICE)
            by = by.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            prediction = net(bx)

            loss = loss_function(prediction, by)

            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training loss")

            loss.backward()

            nn.utils.clip_grad_norm_(
                net.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            accumulated += loss.item() * len(bx)
            examples += len(bx)

        net.eval()

        with torch.no_grad():
            stopping_loss = loss_function(
                net(sx),
                sy,
            ).item()

        require(
            np.isfinite(stopping_loss),
            "Nonfinite stopping loss",
        )

        history.append({
            "epoch": epoch,
            "training_mse": accumulated / examples,
            "stopping_mse": stopping_loss,
        })

        print(
            f"{name} | epoch {epoch:02d} | "
            f"train {accumulated / examples:.6f} | "
            f"stopping {stopping_loss:.6f}",
            flush=True,
        )

        if stopping_loss < best_loss:
            best_loss = stopping_loss
            best_epoch = epoch
            stale = 0

            temporary = path.with_suffix(".tmp.pt")

            torch.save(
                {
                    key: value.detach().cpu()
                    for key, value in net.state_dict().items()
                },
                temporary,
            )

            os.replace(temporary, path)

        else:
            stale += 1

        if stale >= PATIENCE:
            break

    pd.DataFrame(history).to_csv(
        output / f"{name}_history.csv",
        index=False,
    )

    print(f"Best epoch: {best_epoch}")

    net.load_state_dict(
        torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
    )

    net.eval()

    predictions = []

    with torch.no_grad():
        for start in range(
            0,
            len(validation_indices),
            BATCH_SIZE,
        ):
            idx = validation_indices[
                start:start + BATCH_SIZE
            ]

            pred = net(x[idx].to(DEVICE))

            predictions.append(
                pred[:, 0].cpu().numpy()
            )

    return np.concatenate(predictions)


def evaluate(name, pred, reference, noisy, metadata):
    require(pred.shape == reference.shape, "Output shape mismatch")
    require(np.isfinite(pred).all(), "Nonfinite outputs")

    rows = []

    # Score corresponding beats before summarizing errors across participants.
    for i, row in enumerate(
        metadata.itertuples(index=False)
    ):
        y = reference[i]
        p = pred[i]
        original = noisy[i]

        error = p - y

        signal_rms = rms(y - y.mean())
        input_rmse = rms(original - y)
        output_rmse = rms(error)

        correlation = (
            np.corrcoef(y, p)[0, 1]
            if np.std(p) > 1e-12
            else np.nan
        )

        rows.append({
            "method": name,
            "ecg_id": row.ecg_id,
            "patient_id": row.patient_id,
            "label": row.label,
            "rmse_uV": 1000 * output_rmse,
            "nrmse_pct": 100 * output_rmse / signal_rms,
            "mae_uV": 1000 * np.mean(np.abs(error)),
            "qrs_rmse_uV": 1000 * rms(error[QRS]),
            "late_rmse_uV": 1000 * rms(error[LATE]),
            "correlation": correlation,
            "snr_gain_db": (
                20 * np.log10(input_rmse / output_rmse)
                if output_rmse > 0
                else np.nan
            ),
            "qrs_peak_error_uV": (
                1000 * abs(
                    np.max(p[QRS]) - np.max(y[QRS])
                )
            ),
            "qrs_trough_error_uV": (
                1000 * abs(
                    np.min(p[QRS]) - np.min(y[QRS])
                )
            ),
        })

    return rows


def bootstrap(results, output):
    metrics = (
        "rmse_uV",
        "nrmse_pct",
        "qrs_rmse_uV",
        "late_rmse_uV",
    )

    comparators = (
        "waveform_unet",
        "tcg",
        "bandpass",
        "noisy",
    )

    rng = np.random.default_rng(SEED)

    rows = []

    for metric in metrics:
        table = results.pivot(
            index="patient_id",
            columns="method",
            values=metric,
        )

        require(
            len(table) == SIZES["validation"],
            "Unexpected validation patient count",
        )

        require(
            np.isfinite(table.to_numpy()).all(),
            "Missing paired measurements",
        )

        for comparator in comparators:
            difference = (
                table[comparator]
                - table["tcg_conditioned_unet"]
            ).to_numpy()

            # Resample paired differences so both methods face the same noise realization.
            draws = np.empty(10000)

            for start in range(0, 10000, 250):
                sample = rng.integers(
                    0,
                    len(difference),
                    size=(250, len(difference)),
                )

                draws[start:start + 250] = np.median(
                    difference[sample],
                    axis=1,
                )

            low, high = np.quantile(
                draws,
                [0.025, 0.975],
            )

            tail = 0.025 / (
                len(metrics) * len(comparators)
            )

            adjusted_low, adjusted_high = np.quantile(
                draws,
                [tail, 1 - tail],
            )

            rows.append({
                "metric": metric,
                "comparator": comparator,
                "median_improvement": np.median(difference),
                "win_pct": 100 * np.mean(difference > 0),
                "lower_95": low,
                "upper_95": high,
                "adjusted_lower": adjusted_low,
                "adjusted_upper": adjusted_high,
                "adjusted_excludes_zero": (
                    adjusted_low > 0 or adjusted_high < 0
                ),
            })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        output / "paired_bootstrap.csv",
        index=False,
    )

    print("\n=== PAIRED PATIENT BOOTSTRAP ===")
    print("Positive differences favor TCG conditioning.")

    print(
        comparison.round(5).to_string(index=False)
    )


def main():
    start = perf_counter()

    seed_everything(SEED)

    require(tcg.fit.FS == FS, "Incorrect fitting frequency")
    require(tcg.fit.PRE == 90, "Incorrect beat start")
    require(tcg.fit.POST == 198, "Incorrect beat end")

    config = configuration()

    fingerprint = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('residual_reconstruction', fingerprint)

    output.mkdir(parents=True, exist_ok=True)

    if (output / "DONE.txt").exists():
        print(f"Experiment already completed: {output}")
        return

    (output / "configuration.json").write_text(
        json.dumps(config, indent=2)
    )

    print("=== UNICARDIO U1 ===")
    print("TCG-conditioned residual reconstruction")
    print(f"Device: {DEVICE}")
    print(f"Fingerprint: {fingerprint}")
    print(f"Output: {output}")
    print(f"SNR: {SNR_DB} dB")

    clean, metadata = load_reference()

    cohort = select_cohort(metadata)

    noise = load_noise()

    cohort = assign_noise_segments(cohort, noise)

    cohort.to_csv(
        output / "cohort.csv",
        index=False,
    )

    print("\n=== PATIENT-DISJOINT COHORT ===")
    print(pd.crosstab(cohort.label, cohort.split))

    data = prepare_data(
        cohort,
        clean,
        noise,
        output,
    )

    training = cohort.split.eq("train").to_numpy()
    stopping = cohort.split.eq("stopping").to_numpy()
    validation = cohort.split.eq("validation").to_numpy()

    observed = data["noisy"]
    reference = data["reference"]
    reconstruction = data["tcg"]

    # Derive normalization exclusively from noisy training inputs.
    mean = observed[training].mean()
    std = observed[training].std()

    require(std > 1e-10, "Invalid normalization")

    normalized_noisy = (observed - mean) / std
    normalized_tcg = (reconstruction - mean) / std
    normalized_reference = (reference - mean) / std

    # Identical network capacity for both experiments.
    # The control receives a duplicate waveform channel.
    # Build the control and conditioned inputs from the same corrupted beats.
    control_inputs = np.stack([
        normalized_noisy,
        normalized_noisy,
    ], axis=1)

    conditioned_inputs = np.stack([
        normalized_noisy,
        normalized_tcg,
    ], axis=1)

    control_prediction = train_network(
        "waveform_unet",
        control_inputs,
        normalized_reference,
        training,
        stopping,
        validation,
        output,
    )

    conditioned_prediction = train_network(
        "tcg_conditioned_unet",
        conditioned_inputs,
        normalized_reference,
        training,
        stopping,
        validation,
        output,
    )

    predictions = {
        "noisy": observed[validation],
        "bandpass": data["bandpass"][validation],
        "tcg": reconstruction[validation],
        "waveform_unet": control_prediction * std + mean,
        "tcg_conditioned_unet": (
            conditioned_prediction * std + mean
        ),
    }

    validation_metadata = cohort.loc[
        validation
    ].reset_index(drop=True)

    validation_reference = reference[validation]

    rows = []

    for name, prediction in predictions.items():
        rows.extend(
            evaluate(
                name,
                prediction,
                validation_reference,
                observed[validation],
                validation_metadata,
            )
        )

    results = pd.DataFrame(rows)

    require(
        len(results) == 5 * SIZES["validation"],
        "Evaluation count mismatch",
    )

    results.to_csv(
        output / "individual_results.csv",
        index=False,
    )

    np.savez_compressed(
        output / "validation_waveforms.npz",
        ecg_id=validation_metadata.ecg_id.to_numpy(),
        patient_id=validation_metadata.patient_id.to_numpy(),
        reference=validation_reference,
        converged=data["converged"][validation],
        **predictions,
    )

    metrics = [
        "rmse_uV",
        "nrmse_pct",
        "mae_uV",
        "qrs_rmse_uV",
        "late_rmse_uV",
        "correlation",
        "snr_gain_db",
        "qrs_peak_error_uV",
        "qrs_trough_error_uV",
    ]

    summary = results.groupby("method")[metrics].median()

    summary.to_csv(output / "summary.csv")

    print("\n=== VALIDATION RESULTS ===")
    print(summary.round(5).to_string())

    by_class = results.groupby(
        ["label", "method"]
    )[metrics].median()

    by_class.to_csv(output / "diagnostic_subgroups.csv")

    print("\n=== RMSE BY ASSIGNED CLASS ===")

    print(
        by_class.rmse_uV.unstack()
        .round(3)
        .to_string()
    )

    bootstrap(results, output)

    elapsed = perf_counter() - start

    (output / "DONE.txt").write_text(
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")
    print(f"DONE | {output}", flush=True)


if __name__ == "__main__":
    main()