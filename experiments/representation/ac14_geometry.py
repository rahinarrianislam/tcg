"""Train invariant Transformers with decoder-aware consistency regularization."""

import fcntl
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scipy.special import ndtr
from torch import nn

from experiments.representation import ac13_invariant_transformer as ac
from experiments.commercial_benchmarks import train_multilabel_tcg as ml


BASE = Path("results/ac14_geometry_v1")

SEEDS = (42, 43, 44, 45, 46)

CONDITIONS = {
    "A_control": (0.0, False),
    "B_consistency": (10.0, False),
    "C_geometry": (10.0, True),
    "D_geometry_strong": (50.0, True),
}

CAPS = (2.0, 5.0, 10.0)

BATCH = 128
EPOCHS = 60
PATIENCE = 10
TAU = 3.0

DEVICE = ac.DEVICE
CLASSES = tuple(ml.CLASSES)

T = np.arange(-90, 198) * 1000 / 360

LOWER = np.array([0, 0, 0, 0, -6.0])
UPPER = np.array([3, 3, 10, 5, 6.0])


def perturb(x, rng, cap):
    # Perturb one waveform pair per lead-beat.
    i, j = np.indices(x.shape[:2])

    # Sample one of the five waveform groups
    group = rng.integers(5, size=i.shape)

    a = x[i, j, 2 * group]
    b = x[i, j, 2 * group + 1]

    lo = LOWER[group]
    hi = UPPER[group]

    def basis(z):
        return ndtr(
            (T - z[..., 1, None])
            / z[..., 2, None]
        )

    # Reversed T-wave CDFs preserve the RMS of the difference.
    sensitivity = 1000 * np.sqrt(
        np.mean(
            (basis(a) - basis(b)) ** 2,
            axis=-1,
        )
    )

    # Available amplitude displacement within fitted bounds
    upward = hi - np.maximum(
        a[..., 0], b[..., 0]
    )

    downward = np.minimum(
        a[..., 0], b[..., 0]
    ) - lo

    if min(upward.min(), downward.min()) < -1e-6:
        raise ValueError("Unexpected amplitude bounds.")

    room = np.maximum(upward, downward)

    # Enforce both waveform distortion and parameter constraints.
    magnitude = np.minimum(
        0.10 * (hi - lo),
        cap / np.maximum(sensitivity, 1e-12),
    )

    magnitude = np.clip(
        magnitude,
        0,
        np.maximum(room, 0),
    )

    # Select a feasible perturbation direction
    positive = np.where(
        np.minimum(upward, downward) >= magnitude,
        rng.random(group.shape) < 0.5,
        upward >= downward,
    )

    delta = np.where(
        positive, magnitude, -magnitude
    )

    y = x.copy()

    # Apply a shared amplitude displacement to the component pair
    y[i, j, 2 * group, 0] += delta
    y[i, j, 2 * group + 1, 0] += delta

    # Predicted waveform RMS distortion in microvolts
    distortion = magnitude * sensitivity

    if distortion.max() > cap + 1e-7:
        raise RuntimeError("Distortion constraint failed.")

    return y, distortion


def decode(x):
    # Decode the voltage contributions of all ten CDF components.
    cdf = ndtr(
        (T - x[..., 1, None])
        / x[..., 2, None]
    )

    cdf[..., 8:, :] = 1 - cdf[..., 8:, :]

    signs = np.array([
        1, -1, -1, 1, 1,
        -1, -1, 1, 1, -1,
    ])

    return np.sum(
        cdf * (x[..., 0] * signs)[..., None],
        axis=-2,
    )


def verify_perturbation(x):
    rng = np.random.default_rng(14001)

    original = decode(x)

    for cap in CAPS:
        for _ in range(5):
            modified, expected = perturb(
                x, rng, cap
            )

            observed = 1000 * np.sqrt(
                np.mean(
                    (original - decode(modified)) ** 2,
                    axis=-1,
                )
            )

            np.testing.assert_allclose(
                observed,
                expected,
                atol=1e-8,
                rtol=1e-8,
            )

            # The existing amplitude-difference penalty is unchanged.
            np.testing.assert_allclose(
                x[..., ::2, 0] - x[..., 1::2, 0],
                modified[..., ::2, 0]
                - modified[..., 1::2, 0],
                atol=1e-10,
            )


def read_tensor(path, ecg_id):
    with np.load(path, allow_pickle=False) as z:
        if int(z["ecg_id"].item()) != int(ecg_id):
            raise ValueError("ECG identity mismatch.")

        names = [
            str(v).casefold()
            for v in z["leads"]
        ]

        order = [
            names.index(lead.casefold())
            for lead in ac.LEADS
        ]

        if len(set(names)) != 12:
            raise ValueError("Invalid lead configuration.")

        x = np.asarray(
            z["tensor"][order],
            dtype=np.float64,
        )

        baseline = np.asarray(
            z["baseline_mV"][order],
            dtype=np.float64,
        )

        if not z["converged"][order].all():
            raise ValueError("Nonconverged tensor.")

    if x.shape[:3] != (12, 10, 3):
        raise ValueError("Unexpected tensor dimensions.")

    if baseline.shape != (12, x.shape[-1]):
        raise ValueError("Unexpected baseline dimensions.")

    if (
        not np.isfinite(x).all()
        or not np.isfinite(baseline).all()
    ):
        raise ValueError("Nonfinite tensor.")

    return (
        np.ascontiguousarray(
            x.transpose(0, 3, 1, 2)
        ),
        baseline,
    )


def prepare_features(ids, paths, output):
    cache = output / "geometry_features.npz"

    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            np.testing.assert_array_equal(
                z["ecg_id"], ids
            )

            print("Reusing geometry feature cache.")

            return (
                z["clean"],
                z["perturbed"],
                z["distortion"],
            )

    n = len(ids)

    clean = np.empty(
        (n, 12, 68), dtype=np.float32
    )

    perturbed = np.empty(
        (len(CAPS), n, 12, 68),
        dtype=np.float32,
    )

    distortion = np.empty(
        (len(CAPS), n),
        dtype=np.float32,
    )

    start = time.perf_counter()

    for i, ecg_id in enumerate(ids):
        x, baseline = read_tensor(
            paths[int(ecg_id)], ecg_id
        )

        if i == 0:
            verify_perturbation(x)
            print("PASS | Analytical distortion agreement")
            print("PASS | Weight penalty preservation")

        clean[i] = ac.encode(
            x, baseline, True
        )

        # ECG-specific random streams make feature preparation repeatable.
        rng = np.random.default_rng(
            140000 + int(ecg_id)
        )

        for k, cap in enumerate(CAPS):
            modified, error = perturb(
                x, rng, cap
            )

            perturbed[k, i] = ac.encode(
                modified, baseline, True
            )

            distortion[k, i] = np.sqrt(
                np.mean(error ** 2)
            )

        if (i + 1) % 500 == 0:
            elapsed = (
                time.perf_counter() - start
            ) / 60

            eta = elapsed / (i + 1) * (n - i - 1)

            print(
                f"PREPARED {i + 1}/{n} | "
                f"{elapsed:.2f} min | "
                f"ETA {eta:.2f} min"
            )

    for array in (clean, perturbed, distortion):
        if not np.isfinite(array).all():
            raise ValueError("Nonfinite feature cache.")

    for k, cap in enumerate(CAPS):
        if distortion[k].max() > cap + 1e-5:
            raise RuntimeError("Invalid distortion cache.")

    ac.save_npz(
        cache,
        ecg_id=ids,
        clean=clean,
        perturbed=perturbed,
        distortion=distortion,
    )

    return clean, perturbed, distortion


def standardize(clean, perturbed, development):
    # Fit normalization exclusively on unperturbed development ECGs.
    center = clean[development].mean(
        axis=0, dtype=np.float64
    )

    scale = clean[development].std(
        axis=0, dtype=np.float64
    )

    # Avoid division by near-zero feature variance
    scale = np.where(scale < 1e-8, 1.0, scale)

    def transform(x):
        return np.clip(
            (x - center) / scale,
            -10, 10,
        ).astype(np.float32)

    # Apply identical normalization to all perturbation budgets
    for k in range(len(CAPS)):
        perturbed[k] = transform(perturbed[k])

    return transform(clean), perturbed, center, scale


def consistency_loss(model, clean, modified, distances, geometry):
    # Disable dropout during consistency comparisons.
    model.eval()

    p = model(clean)[0].sigmoid()
    q = model(modified)[0].sigmoid()

    # Recording-level diagnostic probability discrepancy
    difference = (p - q).square().mean(dim=1)

    if geometry:
        # Gaussian weighting by waveform distortion
        weights = torch.exp(
            -0.5 * (distances / TAU).square()
        )

        loss = (
            weights * difference
        ).sum() / weights.sum().clamp_min(1e-8)

    else:
        # Unweighted consistency control
        loss = difference.mean()

    model.train()

    return loss


def verify_training():
    ac.seed_everything(42)

    model = ac.LeadTransformer(68).to(DEVICE)

    x = torch.randn(
        8, 12, 68, device=DEVICE
    )

    y = x + 0.05 * torch.randn_like(x)

    d = torch.linspace(
        0.5, 10, 8, device=DEVICE
    )

    for geometry in (False, True):
        model.zero_grad(set_to_none=True)

        loss = consistency_loss(
            model, x, y, d, geometry
        )

        loss.backward()

        if not torch.isfinite(loss).item():
            raise RuntimeError("Nonfinite consistency loss.")

        gradients = [
            p.grad
            for p in model.parameters()
            if p.grad is not None
        ]

        if not gradients or not all(
            torch.isfinite(g).all().item()
            for g in gradients
        ):
            raise RuntimeError("Invalid gradients.")

    zero = consistency_loss(
        model, x, x.clone(), d, True
    )

    if zero.item() > 1e-10:
        raise RuntimeError(
            "Identical inputs produced consistency loss."
        )

    print("PASS | Consistency gradients")
    print("PASS | Geometry-weighted gradients")
    print("PASS | Identical-input consistency")


def train(
    clean,
    perturbed,
    distortion,
    targets,
    masks,
    train_idx,
    stop_idx,
    seed,
    name,
):
    ac.seed_everything(seed)

    order_rng = np.random.default_rng(seed)
    perturb_rng = np.random.default_rng(seed + 50000)

    coefficient, geometry = CONDITIONS[name]

    model = ac.LeadTransformer(68).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=ac.LR,
        weight_decay=ac.WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=0.5,
        patience=3,
    )

    best_state = None
    best_loss = float("inf")
    best_epoch = 0

    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()

        # Shuffle the training cohort for each epoch
        permutation = order_rng.permutation(train_idx)

        total_bce = 0.0
        total_consistency = 0.0
        count = 0

        for begin in range(0, len(permutation), BATCH):
            idx = permutation[begin:begin + BATCH]

            xb = torch.from_numpy(
                clean[idx]
            ).to(DEVICE)

            yb = torch.from_numpy(
                targets[idx]
            ).to(DEVICE)

            mb = torch.from_numpy(
                masks[idx]
            ).to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits, _ = model(xb)

            bce = ac.masked_loss(logits, yb, mb)

            if coefficient > 0:
                k = perturb_rng.integers(
                    len(CAPS), size=len(idx)
                )

                modified = torch.from_numpy(
                    perturbed[k, idx]
                ).to(DEVICE)

                distances = torch.from_numpy(
                    distortion[k, idx]
                ).to(DEVICE)

                consistency = consistency_loss(
                    model,
                    xb,
                    modified,
                    distances,
                    geometry,
                )

                loss = bce + coefficient * consistency

            else:
                consistency = torch.zeros(
                    (), device=DEVICE
                )

                loss = bce

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True,
            )

            optimizer.step()

            count += len(idx)
            total_bce += bce.detach().item() * len(idx)

            total_consistency += (
                consistency.detach().item() * len(idx)
            )

        # Use the same clean stopping objective for every condition.
        value = ac.stopping_loss(
            model,
            clean,
            targets,
            masks,
            stop_idx,
        )

        if not np.isfinite(value):
            raise RuntimeError("Nonfinite stopping loss.")

        scheduler.step(value)

        history.append({
            "epoch": epoch,
            "training_BCE": total_bce / count,
            "consistency": total_consistency / count,
            "stopping_BCE": value,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })

        if value < best_loss - 1e-6:
            best_loss = value
            best_epoch = epoch

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"  Epoch {epoch:02d} | "
                f"BCE={total_bce / count:.6f} | "
                f"consistency={total_consistency / count:.8f} | "
                f"stopping={value:.6f}"
            )

        if epoch - best_epoch >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError("Training produced no valid model.")

    model.load_state_dict(best_state)

    return (
        model,
        best_state,
        best_epoch,
        best_loss,
        pd.DataFrame(history),
    )


def robustness(p, q, a, b, eligible):
    delta = np.abs(p - q)
    values = delta[eligible]

    changed = (
        (p >= 0.5) != (q >= 0.5)
    ) & eligible

    confident = changed & (
        np.abs(p - 0.5) >= 0.10
    )

    return {
        "mean_change": values.mean(),
        "median_change": np.median(values),
        "p95_change": np.percentile(values, 95),
        "maximum_change": values.max(),
        "decision_flips": int(changed.sum()),
        "decision_flip_pct": (
            100 * changed.sum() / eligible.sum()
        ),
        "ECGs_changed": int(changed.any(axis=1).sum()),
        "confident_flips": int(confident.sum()),
        "pooling_L1": np.abs(
            a - b
        ).sum(axis=1).mean(),
        "top_lead_change_pct": 100 * np.mean(
            np.argmax(a, axis=1)
            != np.argmax(b, axis=1)
        ),
    }


def main():
    start = time.perf_counter()

    BASE.mkdir(parents=True, exist_ok=True)

    lock = (BASE / ".lock").open("a")

    try:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError:
        raise RuntimeError("AC14 is already running.")

    print("=== AC14 GEOMETRY-AWARE TRANSFORMER ===")
    print("Device:", DEVICE)
    print("Conditions:", list(CONDITIONS))
    print("Seeds:", SEEDS)
    print("Planned training runs:", len(SEEDS) * len(CONDITIONS))
    print("Distortion limits (uV):", CAPS)

    ac.verify_encoding()
    ac.verify_network()
    verify_training()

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
        raise ValueError("Unexpected cohort dimensions.")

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

    paths = ac.archive_index()

    if not all(int(i) in paths for i in ids):
        raise FileNotFoundError("Missing tensor archives.")

    # Fingerprint the training code, source cohort and archive metadata.
    digest = hashlib.sha256(
        Path(__file__).read_bytes()
    )

    digest.update(Path(ac.__file__).read_bytes())
    digest.update(Path(ml.__file__).read_bytes())

    for array in (
        ids, patients, folds, targets, eligible,
    ):
        digest.update(
            np.ascontiguousarray(array).tobytes()
        )

    for ecg_id in ids:
        stat = paths[int(ecg_id)].stat()

        digest.update(
            f"{ecg_id}:{stat.st_size}:{stat.st_mtime_ns}".encode()
        )

    from experiments.output_directory import output_directory
    output = output_directory('lead_geometry_transformer', digest.hexdigest()[:20])
    output.mkdir(exist_ok=True)

    print("Output:", output)

    if (output / "DONE.txt").exists():
        print("Existing completed experiment.")
        print(
            pd.read_csv(
                output / "ensemble_results.csv"
            ).to_string(index=False)
        )
        print("DONE |", output)
        return

    configuration = {
        "conditions": CONDITIONS,
        "seeds": SEEDS,
        "caps_uV": CAPS,
        "tau_uV": TAU,
        "batch": BATCH,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "classes": CLASSES,
        "device": str(DEVICE),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "learning_rate": ac.LR,
        "weight_decay": ac.WEIGHT_DECAY,
        "dropout": ac.DROPOUT,
        "width": ac.WIDTH,
        "heads": ac.HEADS,
        "layers": ac.LAYERS,
    }

    (output / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    clean, perturbed, distortion = prepare_features(
        ids, paths, output
    )

    print("\n=== DECODER DISTORTION VERIFICATION ===")

    for k, cap in enumerate(CAPS):
        print(
            f"Limit {cap:.1f} uV | "
            f"median={np.median(distortion[k]):.6f} | "
            f"max={distortion[k].max():.6f}"
        )

    clean, perturbed, center, scale = standardize(
        clean, perturbed, development
    )

    ac.save_npz(
        output / "normalization.npz",
        center=center,
        scale=scale,
    )

    print("PASS | Development-only normalization")
    print("Clean features:", clean.shape)
    print("Perturbed features:", perturbed.shape)

    y = targets.astype(np.float32)
    masks = eligible.astype(np.float32)

    train_idx = np.flatnonzero(development)
    stop_idx = np.flatnonzero(stopping)

    validation_x = clean[validation]

    completed = 0
    new_runs = 0
    total = len(CONDITIONS) * len(SEEDS)

    training_start = time.perf_counter()

    seed_rows = []
    stability_rows = []

    saved = {
        name: []
        for name in CONDITIONS
    }

    for seed in SEEDS:
        for name in CONDITIONS:
            tag = f"{name}_seed{seed}"

            checkpoint = output / f"{tag}.npz"
            model_path = output / f"{tag}.pt"

            print(f"\n=== {tag} ===")

            if checkpoint.exists() and model_path.exists():
                with np.load(
                    checkpoint, allow_pickle=False
                ) as z:
                    np.testing.assert_array_equal(
                        z["ecg_id"], ids[validation]
                    )

                    p = z["probabilities"]
                    q = z["perturbed_probabilities"]
                    a = z["pooling"]
                    b = z["perturbed_pooling"]
                    epoch = int(z["epoch"].item())
                    loss = float(z["loss"].item())

                print("Reused checkpoint.")

            else:
                model, state, epoch, loss, history = train(
                    clean,
                    perturbed,
                    distortion,
                    y,
                    masks,
                    train_idx,
                    stop_idx,
                    seed,
                    name,
                )

                history.to_csv(
                    output / f"{tag}_history.csv",
                    index=False,
                )

                p, a = ac.predict(model, validation_x)

                modified_outputs = [
                    ac.predict(
                        model,
                        perturbed[k, validation],
                    )
                    for k in range(len(CAPS))
                ]

                q = np.stack(
                    [item[0] for item in modified_outputs]
                )

                b = np.stack(
                    [item[1] for item in modified_outputs]
                )

                ac.save_model(
                    model_path,
                    {
                        "state_dict": state,
                        "configuration": configuration,
                        "variant": name,
                        "seed": seed,
                        "epoch": epoch,
                    },
                )

                ac.save_npz(
                    checkpoint,
                    ecg_id=ids[validation],
                    probabilities=p,
                    perturbed_probabilities=q,
                    pooling=a,
                    perturbed_pooling=b,
                    epoch=epoch,
                    loss=loss,
                )

                new_runs += 1

                del model, state

                if DEVICE.type == "mps":
                    torch.mps.empty_cache()

            if not all(
                np.isfinite(array).all()
                for array in (p, q, a, b)
            ):
                raise RuntimeError("Invalid model predictions.")

            metrics = ac.evaluate(
                targets[validation],
                eligible[validation],
                p,
            )

            hyp = metrics.loc[
                metrics["class"] == "HYP"
            ].iloc[0]

            seed_rows.append({
                "model": name,
                "seed": seed,
                "epoch": epoch,
                "stopping_loss": loss,
                "macro_AUROC": metrics.AUROC.mean(),
                "macro_AP": metrics.AP.mean(),
                "macro_F1": metrics.F1.mean(),
                "macro_Brier": metrics.Brier.mean(),
                "HYP_AUROC": hyp.AUROC,
                "HYP_AP": hyp.AP,
                "HYP_recall": hyp.recall,
            })

            for k, cap in enumerate(CAPS):
                stability_rows.append({
                    "model": name,
                    "seed": seed,
                    "cap_uV": cap,
                    **robustness(
                        p, q[k], a, b[k],
                        eligible[validation],
                    ),
                })

            saved[name].append((p, q, a, b))

            completed += 1

            pd.DataFrame(seed_rows).to_csv(
                output / "seed_metrics.csv",
                index=False,
            )

            pd.DataFrame(stability_rows).to_csv(
                output / "seed_robustness.csv",
                index=False,
            )

            elapsed = (
                time.perf_counter() - training_start
            ) / 60

            eta = (
                elapsed / max(1, new_runs)
                * (total - completed)
            )

            print(
                f"SAVED {completed}/{total} | "
                f"{tag} | "
                f"AUROC={metrics.AUROC.mean():.6f} | "
                f"AP={metrics.AP.mean():.6f} | "
                f"HYP_AP={hyp.AP:.6f} | "
                f"elapsed={elapsed:.2f} min | "
                f"ETA={eta:.2f} min"
            )

    overall = []
    per_class = []
    stability = []

    for name, results in saved.items():
        stacked = [
            np.stack([r[k] for r in results])
            for k in range(4)
        ]

        p, q, a, b = [
            z.mean(axis=0, dtype=np.float64)
            for z in stacked
        ]

        metrics = ac.evaluate(
            targets[validation],
            eligible[validation],
            p,
        )

        hyp = metrics.loc[
            metrics["class"] == "HYP"
        ].iloc[0]

        metrics.insert(0, "model", name)
        per_class.append(metrics)

        overall.append({
            "model": name,
            "macro_AUROC": metrics.AUROC.mean(),
            "macro_AP": metrics.AP.mean(),
            "macro_F1": metrics.F1.mean(),
            "macro_Brier": metrics.Brier.mean(),
            "HYP_AUROC": hyp.AUROC,
            "HYP_AP": hyp.AP,
            "HYP_F1": hyp.F1,
            "HYP_recall": hyp.recall,
        })

        for k, cap in enumerate(CAPS):
            stability.append({
                "model": name,
                "cap_uV": cap,
                **robustness(
                    p, q[k], a, b[k],
                    eligible[validation],
                ),
            })

        ac.save_npz(
            output / f"{name}_ensemble.npz",
            ecg_id=ids[validation],
            patient_id=patients[validation],
            actual=targets[validation],
            eligible=eligible[validation],
            classes=np.asarray(CLASSES),
            seeds=np.asarray(SEEDS),
            probabilities=p,
            perturbed_probabilities=q,
            pooling=a,
            perturbed_pooling=b,
            seed_probabilities=stacked[0],
            seed_perturbed_probabilities=stacked[1],
            distortion=distortion[:, validation],
            caps=np.asarray(CAPS),
        )

    overall = pd.DataFrame(overall)
    per_class = pd.concat(per_class, ignore_index=True)
    stability = pd.DataFrame(stability)

    overall.to_csv(
        output / "ensemble_results.csv",
        index=False,
    )

    per_class.to_csv(
        output / "per_class_results.csv",
        index=False,
    )

    stability.to_csv(
        output / "ensemble_robustness.csv",
        index=False,
    )

    print("\n=== AC14 CLASSIFICATION RESULTS ===")
    print(overall.round(6).to_string(index=False))

    print("\n=== PREDICTION ROBUSTNESS ===")
    print(stability.round(7).to_string(index=False))

    print("\n=== HYP AND MI RESULTS ===")
    print(
        per_class[
            per_class["class"].isin(["HYP", "MI"])
        ].round(6).to_string(index=False)
    )

    print("\n=== FIVE-SEED STABILITY ===")

    print(
        pd.DataFrame(seed_rows)
        .groupby("model")[
            ["macro_AUROC", "macro_AP", "macro_F1", "HYP_AP"]
        ]
        .agg(["mean", "std"])
        .round(6)
        .to_string()
    )

    elapsed = (time.perf_counter() - start) / 60

    (output / "DONE.txt").write_text(
        f"Completed runs: {completed}\n"
        f"Elapsed minutes: {elapsed:.3f}\n"
        "Fold 10 excluded.\n"
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Completed training runs:", completed)
    print("Original tensors unchanged.")
    print("Fold 10 excluded.")
    print(f"Elapsed: {elapsed:.2f} minutes")
    print("DONE |", output)


if __name__ == "__main__":
    main()
