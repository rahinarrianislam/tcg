"""A5: learned initialization of constrained analytical TCG fitting."""

from experiments.optimization import extraction_compression as ac
from experiments.representation import ac16_invariance as inv

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.optimize import least_squares
from scipy.signal import resample_poly, iirnotch, butter, filtfilt
import wfdb

ROOT = Path("results/a5_initializer_v1")

SEED = 42
LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

LOWER = np.array([
    0, 0, -240, -240, 3, 3,
    0, 0, -60, -60, 2, 2,
    0, 0, -10, -10, 2, 2,
    0, 0, 15, 15, 2, 2,
    -6, -6, 110, 110, 5, 5,
    -5,
], dtype=np.float64)

UPPER = np.array([
    3, 3, -70, -70, 45, 45,
    3, 3, -15, -15, 25, 25,
    10, 10, 10, 10, 25, 25,
    5, 5, 80, 80, 30, 30,
    6, 6, 460, 460, 120, 150,
    5,
], dtype=np.float64)

SPAN = UPPER - LOWER

torch.set_num_threads(2)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def seed_all():
    np.random.seed(SEED)
    torch.manual_seed(SEED)


class Initializer(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, 9, stride=2, padding=4),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv1d(16, 32, 7, stride=2, padding=3),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv1d(32, 48, 5, stride=2, padding=2),
            nn.GroupNorm(4, 48),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(12),
            nn.Flatten(),
        )

        self.head = nn.Sequential(
            nn.Linear(48 * 12 + 2, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 31),
            nn.Sigmoid(),
        )

    def forward(self, x):
        baseline = x[:, :18].median(
            dim=1, keepdim=True
        ).values

        centered = x - baseline

        amplitude = centered.abs().amax(
            dim=1, keepdim=True
        ).clamp_min(1e-4)

        normalized = centered / amplitude

        encoded = self.encoder(
            normalized.unsqueeze(1)
        )

        return self.head(torch.cat([
            encoded,
            baseline,
            amplitude.log(),
        ], dim=1))


def metadata():
    return pd.read_csv(
        ac.model.DATA / "ptbxl_database.csv",
        index_col="ecg_id",
    )


def select_cohort(meta, archives, smoke):
    available = meta.loc[
        meta.index.intersection(list(archives))
    ].copy()

    sizes = {
        "train": 8 if smoke else 512,
        "development": 2 if smoke else 64,
        "benchmark": 2 if smoke else 48,
    }

    folds = {
        "train": (1, 2, 3, 4, 5, 6),
        "development": (7,),
        "benchmark": (8,),
    }

    pieces = []
    used = set()

    for j, (split, allowed) in enumerate(folds.items()):
        frame = available[
            available.strat_fold.isin(allowed)
            & ~available.patient_id.isin(used)
        ]

        frame = (
            frame.sample(frac=1, random_state=SEED+j)
            .drop_duplicates("patient_id")
            .head(sizes[split])
            .copy()
        )

        require(
            len(frame) == sizes[split],
            f"Insufficient patients: {split}",
        )

        frame["split"] = split
        used.update(frame.patient_id)

        pieces.append(
            frame.reset_index()[
                ["ecg_id", "patient_id", "strat_fold", "split"]
            ]
        )

    cohort = pd.concat(pieces, ignore_index=True)

    require(
        cohort.patient_id.is_unique,
        "Patient overlap detected",
    )

    return cohort


def load_record(eid, meta, archives):
    with np.load(
        archives[eid], allow_pickle=False
    ) as z:
        tensor = z["tensor"].astype(np.float64)
        baseline = z["baseline_mV"].astype(np.float64)
        peaks = z["qrs_samples"].astype(int)
        stored_rmse = z["rmse_mV"].astype(np.float64)
        converged = z["converged"].astype(bool)
        leads = tuple(z["leads"].tolist())

        require(
            int(z["ecg_id"].item()) == eid,
            "Archive ID mismatch",
        )

        require(
            int(z["sampling_hz"].item()) == 360,
            "Unexpected archive sampling rate",
        )

    require(leads == LEADS, "Unexpected lead order")

    x, header = wfdb.rdsamp(str(
        ac.model.DATA / meta.loc[eid, "filename_hr"]
    ))

    require(header["fs"] == 500, "Unexpected source rate")

    names = [
        name.strip().casefold()
        for name in header["sig_name"]
    ]

    require(
        len(names) == len(set(names)),
        "Duplicate normalized lead names",
    )

    order = [
        names.index(lead.casefold())
        for lead in LEADS
    ]

    x = resample_poly(x[:, order], 18, 25, axis=0)

    b, a = iirnotch(50, 30, 360)
    x = filtfilt(b, a, x, axis=0)

    b, a = butter(
        1, [0.5, 45], fs=360, btype="bandpass"
    )
    x = filtfilt(b, a, x, axis=0)

    count = len(peaks)

    require(
        count > 0
        and peaks.min() >= 90
        and peaks.max() + 198 <= len(x),
        "Invalid beat boundaries",
    )

    require(
        tensor.shape == (12, 10, 3, count),
        "Invalid tensor shape",
    )

    # Convert signed CDF components into solver parameter order.
    p = (
        tensor.transpose(0, 3, 1, 2)
        .reshape(12, count, 5, 2, 3)
        .transpose(0, 1, 2, 4, 3)
        .reshape(12, count, 30)
    )

    p = np.concatenate(
        [p, baseline[..., None]], axis=-1
    )

    beats = np.stack([
        x[q-90:q+198].T for q in peaks
    ], axis=1)

    require(
        np.isfinite(beats).all()
        and np.isfinite(p).all(),
        "Nonfinite source data",
    )

    # Confirm that the original waveform and fitted tensor align.
    reconstructed = np.stack([
        ac.waveform(v) for v in p.reshape(-1, 31)
    ]).reshape(12, count, 288)

    observed_rmse = ac.rms(reconstructed-beats)

    np.testing.assert_allclose(
        observed_rmse,
        stored_rmse * 1000,
        atol=0.01,
        rtol=1e-5,
    )

    require(
        np.all(p >= LOWER-1e-8)
        and np.all(p <= UPPER+1e-8),
        "Historical parameters outside solver bounds",
    )

    return beats, p, converged


def prepare_training(cohort, meta, archives):
    datasets = {}

    for split in ("train", "development"):
        inputs = []
        targets = []

        frame = cohort[cohort.split == split]

        for j, row in enumerate(
            frame.itertuples(index=False), 1
        ):
            beats, p, converged = load_record(
                int(row.ecg_id), meta, archives
            )

            # Use only converged fits as supervision for the initializer
            inputs.append(beats[converged])
            targets.append(p[converged])

            if j % 32 == 0 or j == len(frame):
                print(
                    f"PREPARE | {split} {j}/{len(frame)}",
                    flush=True,
                )

        x = np.concatenate(inputs).astype(np.float32)

        # Normalize each parameter by its allowed range before computing the loss
        y = np.clip(
            (np.concatenate(targets)-LOWER)/SPAN,
            0, 1,
        ).astype(np.float32)

        datasets[split] = (
            torch.from_numpy(x),
            torch.from_numpy(y),
        )

        print(
            f"PASS | {split}: {len(x)} lead-beats"
        )

    return datasets


def train(datasets, output, smoke):
    model = Initializer()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )

    train_x, train_y = datasets["train"]
    dev_x, dev_y = datasets["development"]

    generator = torch.Generator().manual_seed(SEED)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_x, train_y),
        batch_size=256,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    best = float("inf")
    best_state = None
    patience = 0
    history = []

    for epoch in range(1, (3 if smoke else 40)+1):
        model.train()
        losses = []

        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)

            predicted = model(x)

            loss = nn.functional.smooth_l1_loss(
                predicted, y, beta=0.05
            )

            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        model.eval()

        with torch.inference_mode():
            predictions = torch.cat([
                model(x)
                for x in dev_x.split(512)
            ])

            dev_loss = nn.functional.smooth_l1_loss(
                predictions, dev_y, beta=0.05
            ).item()

        history.append({
            "epoch": epoch,
            "train_loss": np.mean(losses),
            "development_loss": dev_loss,
        })

        print(
            f"TRAIN | {epoch:02d} "
            f"train={np.mean(losses):.7f} "
            f"dev={dev_loss:.7f}",
            flush=True,
        )

        if dev_loss < best-1e-6:
            best = dev_loss

            best_state = {
                k: v.detach().clone()
                for k, v in model.state_dict().items()
            }

            patience = 0
        else:
            patience += 1

        if patience >= 6:
            break

    require(best_state is not None, "Training failed")

    model.load_state_dict(best_state)
    model.eval()

    torch.save(
        best_state,
        output / "initializer.pt",
    )

    pd.DataFrame(history).to_csv(
        output / "training_history.csv",
        index=False,
    )

    return model


def initialize(model, beat):
    with torch.inference_mode():
        x = torch.from_numpy(
            beat.astype(np.float32)
        ).unsqueeze(0)

        # Predict a starting point in normalized solver coordinates
        normalized = model(x)[0].numpy()

    return np.clip(
        LOWER + SPAN*normalized,
        LOWER+1e-8,
        UPPER-1e-8,
    )


def learned_fit(model, beat):
    started = perf_counter()

    initial = initialize(model, beat)

    # Measure waveform error before nonlinear refinement
    initial_rmse = float(
        ac.rms(ac.waveform(initial)-beat)
    )

    # Refine the prediction with the bounded analytical Jacobian solver
    result = least_squares(
        lambda p: ac.residual(p, beat),
        initial,
        jac=ac.jacobian,
        bounds=(LOWER, UPPER),
        ftol=1e-5,
        xtol=1e-5,
        x_scale="jac",
    )

    fitted = ac.waveform(result.x)

    return {
        "seconds": perf_counter()-started,
        "params": result.x,
        "fitted_mV": fitted,
        "rmse_uV": float(ac.rms(fitted-beat)),
        "converged": bool(result.success),
        "nfev": result.nfev,
        "initial_rmse_uV": initial_rmse,
        "objective": float(
            np.sum(ac.residual(result.x, beat)**2)
        ),
    }


def baseline_fit(beat):
    seconds, result = ac.timed_fit(beat, "A2")

    return {
        "seconds": seconds,
        "params": result["params"],
        "fitted_mV": result["fitted_mV"],
        "rmse_uV": result["rmse_mV"]*1000,
        "converged": bool(result["converged"]),
        "objective": float(np.sum(
            ac.residual(result["params"], beat)**2
        )),
    }


def valid(result):
    return (
        result["converged"]
        and np.isfinite(result["params"]).all()
        and np.isfinite(result["rmse_uV"])
        and np.all(result["params"] >= LOWER-1e-8)
        and np.all(result["params"] <= UPPER+1e-8)
    )


def benchmark(model, cohort, meta, archives, output, smoke):
    folder = output / "checkpoints"
    folder.mkdir(exist_ok=True)

    frame = cohort[cohort.split == "benchmark"]
    rows = []

    started = perf_counter()

    for j, row in enumerate(
        frame.itertuples(index=False), 1
    ):
        eid = int(row.ecg_id)
        path = folder / f"{eid}.csv"

        if path.exists():
            rows.extend(
                pd.read_csv(path).to_dict("records")
            )
            continue

        beats, _, _ = load_record(
            eid, meta, archives
        )

        count = beats.shape[1]

        indices = np.unique(np.linspace(
            0, count-1,
            min(count, 1 if smoke else 2),
            dtype=int,
        ))

        rng = np.random.default_rng([SEED, eid])
        records = []

        for lead, name in enumerate(LEADS):
            for k in indices:
                beat = beats[lead, k]

                methods = {}

                # Randomize timing order for paired comparisons.
                for method in rng.permutation(["A2", "A5"]):
                    if method == "A2":
                        methods[method] = baseline_fit(beat)
                    else:
                        methods[method] = learned_fit(
                            model, beat
                        )

                base = methods["A2"]
                learned = methods["A5"]

                fallback = not valid(learned)

                safe = dict(base if fallback else learned)

                if fallback:
                    safe["seconds"] = (
                        learned["seconds"] + base["seconds"]
                    )

                methods["A5-safe"] = safe

                for method, result in methods.items():
                    records.append({
                        "ecg_id": eid,
                        "patient_id": row.patient_id,
                        "lead": name,
                        "beat_index": int(k),
                        "method": method,
                        "runtime_ms": result["seconds"]*1000,
                        "speedup": (
                            base["seconds"]/result["seconds"]
                        ),
                        "converged": valid(result),
                        "fallback": (
                            fallback if method == "A5-safe"
                            else False
                        ),
                        "rmse_uV": result["rmse_uV"],
                        "rmse_delta_uV": (
                            result["rmse_uV"]-base["rmse_uV"]
                        ),
                        "waveform_delta_uV": float(ac.rms(
                            result["fitted_mV"]
                            - base["fitted_mV"]
                        )),
                        "objective_delta": (
                            result["objective"]
                            - base["objective"]
                        ),
                        "initial_rmse_uV": result.get(
                            "initial_rmse_uV", np.nan
                        ),
                        "nfev": result.get("nfev", np.nan),
                    })

        temp = path.with_suffix(".tmp")

        pd.DataFrame(records).to_csv(
            temp, index=False
        )

        temp.replace(path)
        rows.extend(records)

        elapsed = perf_counter()-started

        print(
            f"PASS | Benchmark {j}/{len(frame)} "
            f"| Elapsed {elapsed/60:.2f} min",
            flush=True,
        )

    return pd.DataFrame(rows)


def summarize(df, output):
    df.to_csv(
        output / "benchmark_results.csv",
        index=False,
    )

    summary = df.groupby("method").agg(
        fits=("ecg_id", "size"),
        median_ms=("runtime_ms", "median"),
        p95_ms=("runtime_ms", lambda x: x.quantile(.95)),
        median_speedup=("speedup", "median"),
        convergence=("converged", "mean"),
        fallback_rate=("fallback", "mean"),
        median_rmse_uV=("rmse_uV", "median"),
        median_rmse_delta_uV=("rmse_delta_uV", "median"),
        p95_rmse_delta_uV=(
            "rmse_delta_uV", lambda x: x.quantile(.95)
        ),
        worst_rmse_delta_uV=("rmse_delta_uV", "max"),
        median_waveform_delta_uV=("waveform_delta_uV", "median"),
        p95_waveform_delta_uV=(
            "waveform_delta_uV", lambda x: x.quantile(.95)
        ),
        median_nfev=("nfev", "median"),
    )

    print("\n=== A5 | MATCHED FITTING BENCHMARK ===")
    print(summary.to_string())

    summary.to_csv(output / "summary.csv")

    rng = np.random.default_rng(SEED)
    statistics = []

    for method in ("A5", "A5-safe"):
        group = df[df.method == method]

        for metric in (
            "speedup",
            "rmse_delta_uV",
            "waveform_delta_uV",
            "objective_delta",
        ):
            values = group.groupby(
                "patient_id"
            )[metric].median().to_numpy()

            draws = np.median(
                values[rng.integers(
                    0, len(values),
                    size=(10000, len(values)),
                )],
                axis=1,
            )

            statistics.append({
                "method": method,
                "metric": metric,
                "patients": len(values),
                "median": np.median(values),
                "lower_95": np.quantile(draws, .025),
                "upper_95": np.quantile(draws, .975),
            })

    stats = pd.DataFrame(statistics)

    stats.to_csv(
        output / "paired_bootstrap.csv",
        index=False,
    )

    print("\n=== PATIENT-LEVEL BOOTSTRAP ===")
    print(stats.to_string(index=False))

    tails = df[df.method == "A5-safe"].nlargest(
        20, "rmse_delta_uV"
    )

    tails.to_csv(
        output / "worst_fits.csv",
        index=False,
    )

    print("\n=== WORST FITS ===")
    print(tails[[
        "ecg_id", "lead", "beat_index",
        "speedup", "rmse_delta_uV",
        "waveform_delta_uV", "converged",
    ]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    seed_all()
    started = perf_counter()

    ac.verify_mathematics()

    meta = metadata()
    archives = inv.archive_index()

    cohort = select_cohort(
        meta, archives, args.smoke
    )

    config = {
        "script": ac.digest(Path(__file__)),
        "fitter": ac.digest(Path(ac.model.__file__)),
        "solver": ac.digest(Path(ac.__file__)),
        "metadata": ac.digest(
            ac.model.DATA / "ptbxl_database.csv"
        ),
        "archives": {
            str(eid): ac.digest(archives[int(eid)])
            for eid in cohort.ecg_id
        },
        "cohort": cohort.to_dict("records"),
        "seed": SEED,
        "smoke": args.smoke,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": ac.scipy.__version__,
    }

    fingerprint = hashlib.sha256(
        json.dumps(
            config, sort_keys=True, default=str
        ).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('learned_initialization', fingerprint)
    output.mkdir(parents=True, exist_ok=True)

    lock = (output / ".lock").open("a")
    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    if (output / "DONE.txt").exists():
        print("DONE | Existing run", output)
        return

    (output / "configuration.json").write_text(
        json.dumps(config, indent=2, default=str)
    )

    cohort.to_csv(output / "cohort.csv", index=False)

    print("\n=== A5 | LEARNED INITIALIZATION ===")
    print(cohort.groupby("split").size().to_string())
    print("Output:", output)

    checkpoint = output / "initializer.pt"

    if checkpoint.exists():
        model = Initializer()
        model.load_state_dict(torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
        ))
        model.eval()

        print("REUSED | Trained initializer")

    else:
        datasets = prepare_training(
            cohort, meta, archives
        )

        model = train(
            datasets, output, args.smoke
        )

        del datasets

    df = benchmark(
        model, cohort, meta, archives,
        output, args.smoke,
    )

    summarize(df, output)

    elapsed = perf_counter()-started

    (output / "DONE.txt").write_text(
        f"Patients: {len(cohort)}\n"
        f"Benchmark rows: {len(df)}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print("\nDONE | A5", output)


if __name__ == "__main__":
    main()
