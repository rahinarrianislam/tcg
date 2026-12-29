"""Evaluate analytical replication of tensor cardiography."""

from pathlib import Path
from hashlib import sha256
from time import perf_counter

import fcntl
import json

import numpy as np
import pandas as pd

from scipy.special import softmax, log_softmax, ndtr
from scipy.ndimage import gaussian_filter1d

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


ROOT = Path("results/analytical_replication_v1")

CLASSES = (
    "CD",
    "HYP",
    "MI",
    "NORM",
    "STTC",
)

SEEDS = (42, 43, 44, 45, 46)

METHODS = (
    "AC0",
    "AC1",
    "AC2",
    "AC3",
)

INITIAL_WIDTHS = np.array([2.0, 6.0, 14.0])
REVISED_WIDTHS = np.array([2.0, 5.0, 19.0])

GRID = np.arange(-24, 25, 4)

N_BOOT = 5000
MAX_EPOCHS = 35
PATIENCE = 6
HIDDEN = 64

SIGNS = np.array([
    1, -1,
    -1, 1,
    1, -1,
    -1, 1,
    -1, 1,
])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_npz(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def locate_archive():
    candidates = [
        Path("ptbxl_10cdf_features_v1.csv"),
        Path("ptbxl_10cdf_features.csv"),
        Path.home() / "Downloads" / "ptbxl_10cdf_features_v1.csv",
        Path.home() / "tcg-data" / "ptbxl_10cdf_features_v1.csv",
    ]

    for directory in (
        Path.cwd(),
        Path.home() / "tcg-data",
    ):
        if directory.exists():
            candidates.extend(
                directory.rglob("ptbxl_10cdf_features*.csv")
            )

    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue

        header = pd.read_csv(path, nrows=0)

        if list(header.columns[:54:18]) != [
            "II_R_sigma_p",
            "V1_R_sigma_p",
            "V5_R_sigma_p",
        ]:
            continue

        data = pd.read_csv(path)

        if len(data) != 15605:
            continue

        if not data.ecg_id.is_unique:
            continue

        return path, data

    raise FileNotFoundError(
        "Could not locate the historical 15,605-record "
        "II/V1/V5 feature archive."
    )


def prepare_data():
    path, data = locate_archive()

    digest = sha256(path.read_bytes()).hexdigest()

    expected = (
        "3c5f1dbfd807515448c6e68b93e1d91c"
        "858c442db93236f0369275af57b82f54"
    )

    print(f"Archive: {path}")
    print(f"SHA256: {digest}")
    print(f"Exact historical file match: {digest == expected}")

    data = data[data.strat_fold < 10].copy()

    require(
        data.ecg_id.is_unique,
        "Duplicate ECG identifiers.",
    )

    require(
        data.patient_id.notna().all(),
        "Missing patient identifiers.",
    )

    require(
        data.groupby("patient_id").strat_fold.nunique().max() == 1,
        "Patient leakage between folds.",
    )

    require(
        data.Label.isin(CLASSES).all(),
        "Unexpected diagnosis.",
    )

    folds = data.strat_fold.to_numpy()

    train = folds < 8
    stopping = folds == 8
    validation = folds == 9

    require(
        [train.sum(), stopping.sum(), validation.sum()]
        == [10926, 1536, 1563],
        "Historical cohort differs from expected cohort.",
    )

    x = data.iloc[:, :54].to_numpy(dtype=np.float64)

    require(
        np.isfinite(x).all(),
        "Nonfinite features.",
    )

    y = pd.get_dummies(data.Label)[
        list(CLASSES)
    ].to_numpy(dtype=np.float64)

    scaler = StandardScaler().fit(x[train])

    standardized = scaler.transform(x).clip(-8, 8)

    grouped = x.reshape(-1, 3, 18)

    sigma = grouped[:, :, :2]

    midpoint = (
        grouped[:, :, 6:7] * np.array([0.5, -0.5])
    )

    weight = (
        grouped[:, :, 8:10] * np.array([1.0, -1.0])
    )

    require(
        (sigma > 0).all(),
        "Nonpositive R-wave spread.",
    )

    print("\n=== COHORT ===")

    for name, mask in [
        ("Training", train),
        ("Stopping", stopping),
        ("Validation", validation),
    ]:
        print(
            f"{name}: {mask.sum():,} ECGs | "
            f"{data.loc[mask, 'patient_id'].nunique():,} patients"
        )

    print("Fold 10 excluded.")

    return {
        "data": data,
        "x": standardized,
        "y": y,
        "sigma": sigma,
        "midpoint": midpoint,
        "weight": weight,
        "train": train,
        "stopping": stopping,
        "validation": validation,
        "digest": digest,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
    }


class AnalyticalFilters:
    def __init__(self, dataset):
        self.sigma = dataset["sigma"]
        self.midpoint = dataset["midpoint"]
        self.weight = dataset["weight"]

        self.initial = np.log(INITIAL_WIDTHS)

        indices = np.arange(len(self.sigma))

        self.fixed = self.forward(
            indices,
            self.initial,
        )[0]

        self.revised = self.forward(
            indices,
            np.log(REVISED_WIDTHS),
        )[0]

        train = dataset["train"]

        self.mean = self.fixed[train].mean(axis=0)
        self.scale = self.fixed[train].std(axis=0)

        require(
            (self.scale > 0).all(),
            "Zero-variance analytical response.",
        )

    def forward(self, indices, theta):
        # Gaussian convolution in parameter space.
        h2 = np.exp(2 * theta)[
            None, None, None, :, None
        ]

        variance = (
            self.sigma[indices, ..., None, None] ** 2
            + h2
        )

        displacement = (
            GRID
            - self.midpoint[indices, ..., None, None]
        ) ** 2

        response = (
            self.weight[indices, ..., None, None]
            * np.exp(-0.5 * displacement / variance)
            / np.sqrt(2 * np.pi * variance)
        )

        # Exact derivative with respect to log filter width.
        derivative = (
            response
            * (displacement / variance - 1)
            * h2
            / variance
        )

        return (
            response.sum(axis=2),
            derivative.sum(axis=2),
        )

    def verify(self):
        indices = np.arange(16)
        epsilon = 1e-5

        _, analytical = self.forward(
            indices,
            self.initial,
        )

        maximum = 0.0

        for j in range(3):
            delta = np.zeros(3)
            delta[j] = epsilon

            upper = self.forward(
                indices,
                self.initial + delta,
            )[0]

            lower = self.forward(
                indices,
                self.initial - delta,
            )[0]

            numerical = (
                upper - lower
            ) / (2 * epsilon)

            expected = np.zeros_like(analytical)
            expected[:, :, j] = analytical[:, :, j]

            error = np.max(
                np.abs(numerical - expected)
            )

            maximum = max(maximum, error)

        require(
            maximum < 1e-8,
            f"Analytical gradient mismatch: {maximum}",
        )

        print(
            "PASS | Analytical convolution gradient | "
            f"maximum error={maximum:.3e}"
        )


def train_network(dataset, filters, method, seed):
    rng = np.random.default_rng(seed)

    x = dataset["x"]
    y = dataset["y"]

    train = dataset["train"]
    stopping = dataset["stopping"]
    validation = dataset["validation"]

    params = [
        rng.normal(size=(171, HIDDEN)) * np.sqrt(2 / 171),
        np.zeros(HIDDEN),
        rng.normal(size=(HIDDEN, 5)) * 0.1,
        np.zeros(5),
        filters.initial.copy(),
    ]

    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]

    iteration = 0

    def step(indices, training=False):
        w, b1, output, b2, theta = params

        if method == "AC2":
            z, derivative = filters.forward(
                indices,
                theta,
            )

        elif method == "AC3":
            z = filters.revised[indices]

        else:
            z = filters.fixed[indices]

        normalized = (
            z - filters.mean
        ) / filters.scale

        analytical = normalized.clip(
            -8, 8
        ).reshape(len(indices), -1)

        if method == "AC0":
            analytical = np.zeros_like(analytical)

        features = np.column_stack([
            x[indices],
            analytical,
        ])

        hidden = np.maximum(
            features @ w + b1,
            0,
        )

        logits = hidden @ output + b2

        if not training:
            return log_softmax(logits, axis=1)

        delta = (
            softmax(logits, axis=1) - y[indices]
        ) / len(indices)

        hidden_gradient = (
            delta @ output.T
        ) * (hidden > 0)

        gradients = [
            features.T @ hidden_gradient,
            hidden_gradient.sum(axis=0),
            hidden.T @ delta,
            delta.sum(axis=0),
        ]

        if method == "AC2":
            gradient = (
                (hidden_gradient @ w[54:].T)
                .reshape(z.shape)
                * (np.abs(normalized) < 8)
                * derivative
                / filters.scale
            ).sum(axis=(0, 1, 3))

            gradients.append(gradient)

        # Adam updates with separate filter learning rate.
        for j, gradient in enumerate(gradients):
            first[j] = (
                0.9 * first[j]
                + 0.1 * gradient
            )

            second[j] = (
                0.999 * second[j]
                + 0.001 * gradient ** 2
            )

            learning_rate = (
                0.005 if j == 4 else 0.002
            )

            params[j] -= (
                learning_rate
                * first[j]
                / (1 - 0.9 ** iteration)
                / (
                    np.sqrt(
                        second[j]
                        / (1 - 0.999 ** iteration)
                    )
                    + 1e-8
                )
            )

        np.clip(
            theta,
            np.log(0.5),
            np.log(40.0),
            out=theta,
        )

    best_loss = np.inf
    best_epoch = -1
    best_state = None

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(
            np.flatnonzero(train)
        )

        for indices in np.array_split(order, 43):
            iteration += 1
            step(indices, training=True)

        log_probabilities = step(
            np.flatnonzero(stopping)
        )

        loss = -(
            y[stopping] * log_probabilities
        ).sum() / stopping.sum()

        require(
            np.isfinite(loss),
            "Nonfinite stopping loss.",
        )

        if loss < best_loss:
            best_loss = loss
            best_epoch = epoch

            best_state = [
                p.copy() for p in params
            ]

        if epoch - best_epoch >= PATIENCE:
            break

    params = best_state

    probabilities = np.exp(
        step(np.flatnonzero(validation))
    )

    require(
        probabilities.shape == (1563, 5),
        "Unexpected prediction shape.",
    )

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-10,
    )

    widths = {
        "AC0": np.array([]),
        "AC1": INITIAL_WIDTHS,
        "AC2": np.exp(params[-1]),
        "AC3": REVISED_WIDTHS,
    }[method]

    return {
        "probabilities": probabilities,
        "widths": widths,
        "epoch": best_epoch + 1,
        "loss": best_loss,
        "w1": params[0],
        "b1": params[1],
        "w2": params[2],
        "b2": params[3],
    }


def calculate_metrics(y, p):
    return {
        "macro_AUROC": roc_auc_score(
            y, p, average="macro"
        ),
        "macro_AP": average_precision_score(
            y, p, average="macro"
        ),
        "HYP_AUROC": roc_auc_score(
            y[:, 1], p[:, 1]
        ),
        "HYP_AP": average_precision_score(
            y[:, 1], p[:, 1]
        ),
    }


def bootstrap(patients, y, predictions, output):
    unique, group = np.unique(
        patients,
        return_inverse=True,
    )

    rng = np.random.default_rng(123)

    plans = {}

    for method, p in predictions.items():
        plans[method] = []

        for j in range(5):
            order = np.argsort(-p[:, j])

            ends = np.r_[
                np.flatnonzero(
                    np.diff(p[order, j])
                ),
                len(order) - 1,
            ]

            plans[method].append((
                group[order],
                y[order, j],
                ends,
            ))

    def calculate(weights, plan):
        values = []

        for groups, actual, ends in plan:
            w = weights[:, groups]

            tp = (
                w * actual
            ).cumsum(axis=1)[:, ends]

            fp = (
                w.cumsum(axis=1)[:, ends]
                - tp
            )

            dt = np.diff(
                tp,
                axis=1,
                prepend=0,
            )

            df = np.diff(
                fp,
                axis=1,
                prepend=0,
            )

            require(
                (tp[:, -1] > 0).all()
                and (fp[:, -1] > 0).all(),
                "Bootstrap draw missing a class.",
            )

            auc = (
                ((tp - 0.5 * dt) * df).sum(axis=1)
                / tp[:, -1]
                / fp[:, -1]
            )

            ap = (
                (
                    dt * tp
                    / np.maximum(tp + fp, 1)
                ).sum(axis=1)
                / tp[:, -1]
            )

            values.append(
                np.column_stack([auc, ap])
            )

        return np.column_stack([
            np.mean(values, axis=0),
            values[1],
        ])

    names = [
        "macro_AUROC",
        "macro_AP",
        "HYP_AUROC",
        "HYP_AP",
    ]

    base = {}

    for method in METHODS:
        base[method] = calculate(
            np.ones((1, len(unique))),
            plans[method],
        )[0]

        expected = calculate_metrics(
            y, predictions[method]
        )

        np.testing.assert_allclose(
            base[method],
            [expected[name] for name in names],
            atol=1e-10,
            rtol=1e-10,
        )

    print("\nPASS | Bootstrap verified against sklearn")

    draws = {
        method: np.empty((N_BOOT, 4))
        for method in METHODS
    }

    for start in range(0, N_BOOT, 100):
        stop = min(start + 100, N_BOOT)

        weights = np.array([
            np.bincount(
                rng.integers(
                    len(unique),
                    size=len(unique),
                ),
                minlength=len(unique),
            )
            for _ in range(stop - start)
        ])

        for method in METHODS:
            draws[method][start:stop] = calculate(
                weights,
                plans[method],
            )

        if stop % 500 == 0:
            print(
                f"Bootstrap {stop}/{N_BOOT}",
                flush=True,
            )

    rows = []

    tail = 0.025 / 12

    for reference in ("AC0", "AC1", "AC3"):
        delta = (
            draws["AC2"] - draws[reference]
        )

        for j, metric in enumerate(names):
            lo, hi, adjusted_lo, adjusted_hi = (
                np.quantile(
                    delta[:, j],
                    [0.025, 0.975, tail, 1 - tail],
                )
            )

            rows.append({
                "candidate": "AC2",
                "reference": reference,
                "metric": metric,
                "difference": (
                    base["AC2"][j]
                    - base[reference][j]
                ),
                "lower_95": lo,
                "upper_95": hi,
                "adjusted_lower": adjusted_lo,
                "adjusted_upper": adjusted_hi,
                "adjusted_excludes_zero": bool(
                    adjusted_lo > 0 or adjusted_hi < 0
                ),
            })

    results = pd.DataFrame(rows)

    results.to_csv(
        output / "paired_bootstrap.csv",
        index=False,
    )

    save_npz(
        output / "bootstrap_distributions.npz",
        **draws,
    )

    print("\n=== PAIRED PATIENT BOOTSTRAP ===")
    print(results.round(6).to_string(index=False))


def verify_full_tensor(ecg_id):
    path = Path(f"tcg_tensor_{ecg_id}.npz")

    with np.load(path, allow_pickle=False) as z:
        tensor = z["tensor"]

        require(
            int(z["ecg_id"]) == ecg_id,
            "ECG identity mismatch.",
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
        tensor.shape[:3] == (3, 10, 3),
        "Unexpected tensor shape.",
    )

    require(
        np.isfinite(tensor).all(),
        "Nonfinite tensor parameters.",
    )

    k, m, s = (
        tensor.transpose(2, 0, 3, 1)
        .reshape(3, -1, 10, 1)
    )

    require(
        (s > 0).all(),
        "Nonpositive component spread.",
    )

    k = k * SIGNS[:, None]

    grid = np.arange(-250, 550, 5)
    fine = np.arange(-450, 750, 0.1)
    indices = np.arange(2000, 10000, 50)

    def analytical(h):
        variance = s ** 2 + h ** 2
        displacement = (grid - m) ** 2

        response = (
            k
            * np.exp(-0.5 * displacement / variance)
            / np.sqrt(2 * np.pi * variance)
        )

        derivative = (
            response
            * (displacement / variance - 1)
            * h ** 2
            / variance
        )

        return (
            response.sum(axis=1),
            derivative.sum(axis=1),
        )

    rows = []

    for h in INITIAL_WIDTHS:
        values, gradient = analytical(h)

        numerical_gradient = (
            analytical(h * np.exp(1e-5))[0]
            - analytical(h * np.exp(-1e-5))[0]
        ) / 2e-5

        gradient_error = np.max(
            np.abs(gradient - numerical_gradient)
        )

        numerical_error = 0.0

        # Independent waveform-domain verification.
        for j in range(len(k)):
            raw = (
                k[j]
                * ndtr((fine - m[j]) / s[j])
            ).sum(axis=0)

            smoothed = gaussian_filter1d(
                raw,
                h / 0.1,
                truncate=8,
            )

            numerical = (
                smoothed[indices - 2]
                - 8 * smoothed[indices - 1]
                + 8 * smoothed[indices + 1]
                - smoothed[indices + 2]
            ) / 1.2

            numerical_error = max(
                numerical_error,
                np.max(
                    np.abs(numerical - values[j])
                ),
            )

        require(
            gradient_error < 1e-7,
            f"AC4 gradient mismatch: {gradient_error}",
        )

        require(
            numerical_error < 1e-6,
            f"AC4 convolution mismatch: {numerical_error}",
        )

        rows.append({
            "ecg_id": ecg_id,
            "lead_beats": len(k),
            "width_ms": h,
            "gradient_error": gradient_error,
            "convolution_error": numerical_error,
        })

    return rows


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
            "Analytical replication is already running."
        )

    print("=== ANALYTICAL TCG REPLICATION ===")

    dataset = prepare_data()

    fingerprint = sha256(
        Path(__file__).read_bytes()
        + dataset["digest"].encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('analytical_replication', fingerprint)
    checkpoints = output / "checkpoints"

    checkpoints.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Output: {output}")

    filters = AnalyticalFilters(dataset)
    filters.verify()

    save_npz(
        output / "normalization.npz",
        input_mean=dataset["scaler_mean"],
        input_scale=dataset["scaler_scale"],
        analytical_mean=filters.mean,
        analytical_scale=filters.scale,
        grid_ms=GRID,
    )

    configuration = {
        "archive_sha256": dataset["digest"],
        "seeds": SEEDS,
        "methods": METHODS,
        "bootstrap_draws": N_BOOT,
        "initial_widths": INITIAL_WIDTHS.tolist(),
        "revised_widths": REVISED_WIDTHS.tolist(),
        "training_folds": list(range(1, 8)),
        "stopping_fold": 8,
        "validation_fold": 9,
        "hidden_units": HIDDEN,
        "patience": PATIENCE,
        "maximum_epochs": MAX_EPOCHS,
    }

    (output / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    validation = dataset["validation"]

    ids = dataset["data"].ecg_id.to_numpy()[validation]

    patients = (
        dataset["data"]
        .patient_id.to_numpy()[validation]
    )

    y = dataset["y"][validation]

    predictions = {}
    individual = []
    ensemble = []
    per_class = []
    widths = []

    completed = 0

    for method in METHODS:
        scores = []

        print(f"\n=== {method} ===")

        for seed in SEEDS:
            path = checkpoints / f"{method}_seed{seed}.npz"

            if not path.exists():
                result = train_network(
                    dataset,
                    filters,
                    method,
                    seed,
                )

                save_npz(
                    path,
                    **result,
                    ecg_id=ids,
                    patient_id=patients,
                    actual=y,
                )

            with np.load(path, allow_pickle=False) as z:
                np.testing.assert_array_equal(
                    z["ecg_id"], ids
                )

                np.testing.assert_array_equal(
                    z["actual"], y
                )

                p = z["probabilities"]
                learned = z["widths"]
                epoch = int(z["epoch"])
                loss = float(z["loss"])

            require(
                np.isfinite(p).all(),
                "Invalid checkpoint probabilities.",
            )

            metrics = calculate_metrics(y, p)

            individual.append({
                "method": method,
                "seed": seed,
                "best_epoch": epoch,
                "stopping_loss": loss,
                **metrics,
            })

            if len(learned):
                widths.append({
                    "method": method,
                    "seed": seed,
                    "fine_ms": learned[0],
                    "medium_ms": learned[1],
                    "broad_ms": learned[2],
                })

            scores.append(p)

            completed += 1

            print(
                f"SAVED {completed}/20 | "
                f"{method} | seed {seed} | "
                f"AUROC={metrics['macro_AUROC']:.5f} | "
                f"AP={metrics['macro_AP']:.5f} | "
                f"widths={learned.round(3)} | "
                f"{(perf_counter()-start)/60:.2f} min",
                flush=True,
            )

        p = np.mean(scores, axis=0)
        predictions[method] = p

        ensemble.append({
            "method": method,
            **calculate_metrics(y, p),
        })

        for j, label in enumerate(CLASSES):
            per_class.append({
                "method": method,
                "class": label,
                "AUROC": roc_auc_score(y[:, j], p[:, j]),
                "AP": average_precision_score(
                    y[:, j], p[:, j]
                ),
            })

        save_npz(
            output / f"{method}_ensemble.npz",
            ecg_id=ids,
            patient_id=patients,
            actual=y,
            classes=CLASSES,
            probabilities=p,
            seed_probabilities=np.stack(scores),
            seeds=SEEDS,
        )

    overall = pd.DataFrame(ensemble)
    learned = pd.DataFrame(widths)

    overall.to_csv(
        output / "ensemble_results.csv",
        index=False,
    )

    pd.DataFrame(individual).to_csv(
        output / "individual_results.csv",
        index=False,
    )

    pd.DataFrame(per_class).to_csv(
        output / "per_class_results.csv",
        index=False,
    )

    learned.to_csv(
        output / "filter_widths.csv",
        index=False,
    )

    print("\n=== ENSEMBLE RESULTS ===")
    print(overall.round(6).to_string(index=False))

    print("\n=== LEARNED FILTER WIDTHS ===")
    print(
        learned[learned.method == "AC2"]
        .round(5)
        .to_string(index=False)
    )

    bootstrap(
        patients,
        y,
        predictions,
        output,
    )

    print("\n=== AC4 FULL TENSOR VERIFICATION ===")

    verification = []

    # Use development recordings only.
    cohort = pd.read_csv(
        "results/commercial/matched_cohort.csv"
    )

    development = cohort[
        cohort.strat_fold.between(1, 7)
    ]

    selected = (
        development.groupby("label", group_keys=False)
        .sample(n=2, random_state=42)
    )

    for ecg_id in selected.ecg_id:
        rows = verify_full_tensor(int(ecg_id))

        verification.extend(rows)

        print(
            f"PASS | ECG {ecg_id} | "
            f"{rows[0]['lead_beats']} lead-beats",
            flush=True,
        )

    verification = pd.DataFrame(verification)

    verification.to_csv(
        output / "full_tensor_verification.csv",
        index=False,
    )

    print("\n=== MATHEMATICAL VERIFICATION ===")

    print(
        verification.groupby("width_ms")[
            ["gradient_error", "convolution_error"]
        ].max().to_string()
    )

    elapsed = perf_counter() - start

    (output / "DONE.txt").write_text(
        f"Training runs: {completed}\n"
        f"Bootstrap draws: {N_BOOT}\n"
        f"Verified ECGs: {selected.ecg_id.nunique()}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print(f"\nElapsed: {elapsed/60:.2f} minutes")
    print(f"DONE | {output}")


if __name__ == "__main__":
    main()