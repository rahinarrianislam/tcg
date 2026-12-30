"""Evaluate AC15 attention, lead interactions and exact Shapley attribution."""

import fcntl
import hashlib
import math
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from experiments.representation import ac15_hierarchical as ac
from experiments.commercial_benchmarks import train_multilabel_tcg as ml


NAME = "H_physiological"
SEEDS = (42, 43, 44, 45, 46)
CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]
LEADS = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]

DEVICE = ac.DEVICE
BATCH = 1024
BLOCK = 8
DRAWS = 10000

ROOT = Path("results/ac15_hierarchical_v1")
BASE = Path("results/x3_combined_v1")

PAIRS = list(combinations(range(12), 2))

MASKS = np.arange(4096, dtype=np.int64)
BITS = ((MASKS[:, None] >> np.arange(12)) & 1)
SIZE = BITS.sum(axis=1)

SINGLE = 4095 ^ (1 << np.arange(12))

DOUBLE = np.array([
    4095 ^ (1 << i) ^ (1 << j)
    for i, j in PAIRS
])

# Exact Shapley coefficients for every lead and coalition.
W = np.array([
    [
        (1 if b else -1)
        / (12 * math.comb(11, int(n - b)))
        for b in row
    ]
    for row, n in zip(BITS, SIZE)
])

np.testing.assert_allclose(
    W.T @ BITS,
    np.eye(12),
    atol=1e-12,
)


def save(path, **arrays):
    """Write checkpoints atomically."""

    temporary = path.with_suffix(".partial")

    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)

    temporary.replace(path)


def locate():
    """Find the completed AC15 experiment."""

    candidates = []

    for file in ROOT.rglob(f"{NAME}_ensemble.npz"):
        root = file.parent

        required = [
            root / f"{NAME}_seed{s}.pt"
            for s in SEEDS
        ]

        required += [
            root / f"{NAME}_seed{s}.npz"
            for s in SEEDS
        ]

        required.append(root / "beat_features.npz")

        if all(p.exists() for p in required):
            candidates.append(root)

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one complete AC15 run: {candidates}"
        )

    return candidates[0]


def model_for(root, seed):
    """Restore a frozen AC15 Transformer."""

    state = torch.load(
        root / f"{NAME}_seed{seed}.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert state["variant"] == NAME
    assert int(state["seed"]) == seed

    model = ac.HierarchicalTransformer(NAME)
    model.load_state_dict(state["state_dict"], strict=True)

    return model.to(DEVICE).eval()


def rank_correlation(x, y):
    """Compute row-wise Spearman correlations."""

    a = rankdata(x, axis=-1)
    b = rankdata(y, axis=-1)

    a -= a.mean(axis=-1, keepdims=True)
    b -= b.mean(axis=-1, keepdims=True)

    denominator = np.sqrt(
        (a * a).sum(axis=-1)
        * (b * b).sum(axis=-1)
    )

    return np.divide(
        (a * b).sum(axis=-1),
        denominator,
        out=np.full_like(denominator, np.nan),
        where=denominator > 0,
    )


def ranked_value(weights, values, highest=True):
    """Average intervention values across tied rankings."""

    extreme = (
        weights.max(axis=-1, keepdims=True)
        if highest else
        weights.min(axis=-1, keepdims=True)
    )

    selected = np.isclose(
        weights, extreme, atol=1e-8, rtol=0
    )

    return (
        (selected * values).sum(axis=-1)
        / selected.sum(axis=-1)
    )


@torch.inference_mode()
def tail(model, h):
    """Evaluate the spatial and diagnostic Transformer stages."""

    h = model.lead_attention(h)
    h = model.norm(h)

    queries = model.queries.expand(
        h.shape[0], -1, -1
    )

    attended, attention = model.query_attention(
        queries, h, h, need_weights=True
    )

    attended = model.query_norm(
        attended + queries
    )

    logits = torch.cat([
        head(attended[:, i])
        for i, head in enumerate(model.classifiers)
    ], dim=1)

    return logits.sigmoid(), attention


@torch.inference_mode()
def extract(model, features, offsets, idx):
    """Cache lead representations before spatial mixing."""

    hidden = []

    def capture(module, args):
        hidden.append(
            args[0].detach().cpu().numpy().copy()
        )

    hook = model.lead_attention.register_forward_pre_hook(
        capture
    )

    try:
        p, a = ac.evaluate_model(
            model, features, offsets, idx
        )
    finally:
        hook.remove()

    return np.concatenate(hidden), p, a


@torch.inference_mode()
def composed(model, hidden):
    """Compose residual-adjusted spatial attention with class queries."""

    outputs = []

    # Spatial attention may contain one or several encoder layers.
    layers = [
        module
        for module in model.lead_attention.modules()
        if isinstance(module, torch.nn.MultiheadAttention)
    ]

    if not layers:
        raise RuntimeError("Spatial attention module missing")

    for begin in range(0, len(hidden), 64):
        h = torch.as_tensor(
            hidden[begin:begin + 64],
            device=DEVICE,
        )

        maps = []
        hooks = []

        def request_weights(module, args, kwargs):
            kwargs["need_weights"] = True
            kwargs["average_attn_weights"] = True
            return args, kwargs

        def capture(module, args, output):
            maps.append(output[1].detach())

        for layer in layers:
            hooks.append(
                layer.register_forward_pre_hook(
                    request_weights,
                    with_kwargs=True,
                )
            )

            hooks.append(
                layer.register_forward_hook(capture)
            )

        try:
            _, query = tail(model, h)
        finally:
            for hook in hooks:
                hook.remove()

        if len(maps) != len(layers):
            raise RuntimeError(
                "Spatial attention capture incomplete"
            )

        identity = torch.eye(
            12, device=DEVICE
        )[None, :, :]

        rollout = identity.expand(len(h), -1, -1)

        for matrix in maps:
            transition = (matrix + identity) / 2
            rollout = transition @ rollout

        outputs.append(
            (query @ rollout).cpu().numpy()
        )

    result = np.concatenate(outputs)

    np.testing.assert_allclose(
        result.sum(axis=-1), 1, atol=2e-5
    )

    return result


@torch.inference_mode()
def coalitions(model, original, donor, bits):
    """Evaluate all replacement coalitions using cached lead tokens."""

    n = len(original)
    count = len(bits)

    x = torch.as_tensor(original, device=DEVICE)
    d = torch.as_tensor(donor, device=DEVICE)

    results = []

    # Only the spatial and diagnostic stages need recomputation.
    for begin in range(0, n * count, BATCH):
        stop = min(begin + BATCH, n * count)

        flat = np.arange(begin, stop)
        rows = torch.as_tensor(
            (flat // count).astype(np.int64),
            device=DEVICE,
        )

        masks = torch.as_tensor(
            bits[flat % count].astype(bool),
            device=DEVICE,
        )

        mixed = torch.where(
            masks[..., None],
            x[rows],
            d[rows],
        )

        p, _ = tail(model, mixed)
        results.append(p.cpu().numpy())

    return np.concatenate(results).reshape(
        n, count, 5
    )


def patient_average(values, patient):
    """Average recordings within patients before inference."""

    _, inverse, counts = np.unique(
        patient,
        return_inverse=True,
        return_counts=True,
    )

    result = np.zeros(
        (len(counts), *values.shape[1:]),
        dtype=float,
    )

    np.add.at(result, inverse, values)

    return result / counts.reshape(
        (-1,) + (1,) * (values.ndim - 1)
    )


def bootstrap(metrics, patient, out):
    """Compute simultaneous patient-bootstrap intervals."""

    names = list(metrics)
    rows = []

    values = np.stack([
        metrics[name] for name in names
    ], axis=-1)

    # Keep undefined rank correlations out of their own endpoints.
    valid = np.isfinite(values)
    numerator = patient_average(
        np.where(valid, values, 0), patient
    )

    denominator = patient_average(
        valid.astype(float), patient
    )

    n = len(numerator)

    num = numerator.reshape(n, -1)
    den = denominator.reshape(n, -1)

    assert (den.sum(axis=0) > 0).all()

    point = num.sum(axis=0) / den.sum(axis=0)

    rng = np.random.default_rng(20261226)
    draws = np.empty((DRAWS, len(point)))

    for start in range(0, DRAWS, 100):
        end = min(start + 100, DRAWS)

        weights = rng.multinomial(
            n, np.full(n, 1 / n),
            size=end - start
        ).astype(float)

        draws[start:end] = (
            (weights @ num) / (weights @ den)
        )

        if end % 1000 == 0:
            print(f"Bootstrap {end}/{DRAWS}")

    se = draws.std(axis=0, ddof=1)
    active = se > 1e-12

    maximum = np.max(
        np.abs(
            (draws[:, active] - point[active])
            / se[active]
        ),
        axis=1,
    )

    critical = np.quantile(maximum, 0.95)

    for k, label in enumerate(CLASSES):
        for j, name in enumerate(names):
            index = k * len(names) + j

            low = point[index] - critical * se[index]
            high = point[index] + critical * se[index]

            rows.append({
                "class": label,
                "metric": name,
                "estimate": point[index],
                "adjusted_lower": low,
                "adjusted_upper": high,
                "excludes_zero": bool(
                    low > 0 or high < 0
                ),
            })

    frame = pd.DataFrame(rows)

    frame.to_csv(
        out / "paired_bootstrap.csv", index=False
    )

    print("\n=== SIMULTANEOUS CONFIDENCE INTERVALS ===")
    print(frame.round(6).to_string(index=False))


def main():
    started = time.perf_counter()

    BASE.mkdir(parents=True, exist_ok=True)

    lock = (BASE / ".lock").open("a")
    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    print("=== X3 COMBINED EXPLAINABILITY ===")
    print("Device:", DEVICE)

    # Disable fused attention paths so spatial weights are observable.
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)

    root = locate()

    digest = hashlib.sha256(
        Path(__file__).read_bytes()
    )

    digest.update(Path(ac.__file__).read_bytes())
    digest.update(str(root).encode())

    for seed in SEEDS:
        digest.update(
            (root / f"{NAME}_seed{seed}.pt").read_bytes()
        )

    from experiments.output_directory import output_directory
    out = output_directory('combined_attention_analysis', digest.hexdigest()[:20])
    out.mkdir(exist_ok=True)

    checkpoints = out / "checkpoints"
    checkpoints.mkdir(exist_ok=True)

    print("AC15:", root)
    print("Output:", out)

    if (out / "DONE.txt").exists():
        print("Already completed.")
        print("DONE |", out)
        return

    cohort, folds = ml.load_cohort()

    ids = cohort.ecg_id.to_numpy(dtype=np.int64)
    patients = cohort.patient_id.to_numpy()

    folds = np.asarray(folds)
    dev = np.flatnonzero((folds >= 1) & (folds <= 7))
    val = np.flatnonzero(folds == 9)

    assert len(dev) == 14953
    assert len(val) == 2146
    assert np.max(folds) == 9

    assert not np.intersect1d(
        patients[dev], patients[val]
    ).size

    with np.load(root / f"{NAME}_ensemble.npz") as z:
        np.testing.assert_array_equal(
            z["ecg_id"], ids[val]
        )

        np.testing.assert_array_equal(
            z["patient_id"], patients[val]
        )

        assert z["classes"].tolist() == CLASSES

        original_p = z["probabilities"]
        original_a = z["attention"]

    with np.load(root / "beat_features.npz") as z:
        np.testing.assert_array_equal(
            z["ecg_id"], ids
        )

        features = z["features"].astype(np.float32)
        offsets = z["offsets"].astype(np.int64)
        center = z["center"]
        scale = z["scale"]

    assert features.shape == (217001, 12, 40)
    assert np.isfinite(features).all()
    assert np.all(scale > 0)

    print("\n=== VERIFIED COHORT ===")
    print("Development:", len(dev))
    print("Validation:", len(val))
    print("Validation patients:", len(np.unique(patients[val])))
    print("PASS | Patient separation")
    print("PASS | Fold 10 excluded")
    print("PASS | Exact Shapley coefficients")

    # Determine how the archived feature cache was normalized.
    model = model_for(root, SEEDS[0])

    with np.load(root / f"{NAME}_seed42.npz") as z:
        reference = z["probabilities"][:64]

    reproduced = False

    for mode in ("stored", "standardized"):
        if mode == "stored":
            candidate = features
        else:
            candidate = (
                (features - center) / scale
            ).astype(np.float32)

        with torch.inference_mode():
            pred, _ = ac.evaluate_model(
                model, candidate, offsets, val[:64]
            )

        error = np.max(np.abs(pred - reference))

        print("Normalization:", mode, "| max error:", error)

        if error < 2e-4:
            features = candidate
            reproduced = True
            break

    if not reproduced:
        raise RuntimeError(
            "AC15 normalization mismatch. Original models preserved."
        )

    del model

    print("PASS | AC15 inference reproduced")

    # Match development donors by recording beat count.
    lengths = np.diff(offsets)
    rng = np.random.default_rng(20261226)

    donor1 = []
    donor2 = []

    for i in val:
        distance = np.abs(lengths[dev] - lengths[i])
        threshold = np.partition(distance, 1)[1]

        possible = dev[distance <= threshold]
        selected = rng.choice(possible, size=2, replace=False)

        donor1.append(selected[0])
        donor2.append(selected[1])

    donor1 = np.array(donor1)
    donor2 = np.array(donor2)

    save(
        out / "donors.npz",
        ecg_id=ids[val],
        donor_primary=ids[donor1],
        donor_secondary=ids[donor2],
    )

    print("\n=== EXPERIMENT DESIGN ===")
    print("Seeds:", SEEDS)
    print("Coalitions per ECG:", len(MASKS))
    print("Lead pairs:", len(PAIRS))
    print("Primary coalition evaluations:", len(val)*4096*5)
    print("Secondary donor interventions:", len(val)*12*5)

    for seed in SEEDS:
        print(f"\n=== SEED {seed} ===")

        model = model_for(root, seed)
        cached = checkpoints / f"hidden_{seed}.npz"

        if cached.exists():
            with np.load(cached) as z:
                h = z["h"]
                d1 = z["d1"]
                d2 = z["d2"]
                p = z["p"]
                a = z["a"]
                rollout = z["rollout"]
        else:
            h, p, a = extract(
                model, features, offsets, val
            )

            d1, _, _ = extract(
                model, features, offsets, donor1
            )

            d2, _, _ = extract(
                model, features, offsets, donor2
            )

            with np.load(
                root / f"{NAME}_seed{seed}.npz"
            ) as z:
                np.testing.assert_allclose(
                    p, z["probabilities"],
                    atol=2e-4, rtol=1e-4
                )

                np.testing.assert_allclose(
                    a, z["attention"],
                    atol=2e-4, rtol=1e-4
                )

            rollout = composed(model, h)

            save(
                cached,
                h=h, d1=d1, d2=d2,
                p=p, a=a, rollout=rollout,
            )

        print("PASS | Frozen predictions and spatial attention")

        # Confirm the cached inference path matches the full model.
        check = coalitions(
            model, h[:8], d1[:8], BITS[[-1]]
        )

        np.testing.assert_allclose(
            check[:, 0], p[:8],
            atol=2e-4, rtol=1e-4
        )

        print("PASS | Cached Transformer tail")

        secondary = checkpoints / f"secondary_{seed}.npz"

        if not secondary.exists():
            other = coalitions(
                model, h, d2, BITS[SINGLE]
            )

            save(secondary, predictions=other)

        print("PASS | Secondary donor intervention")

        clock = time.perf_counter()
        completed = 0

        for begin in range(0, len(val), BLOCK):
            end = min(begin + BLOCK, len(val))

            path = checkpoints / f"s{seed}_{begin:04d}.npz"

            if path.exists():
                continue

            scores = coalitions(
                model,
                h[begin:end],
                d1[begin:end],
                BITS,
            ).astype(np.float64)

            assert np.isfinite(scores).all()

            np.testing.assert_allclose(
                scores[:, -1],
                p[begin:end],
                atol=2e-4,
                rtol=1e-4,
            )

            # Signed Shapley values satisfy efficiency exactly
            # relative to the selected development donor.
            phi = scores.transpose(0, 2, 1) @ W

            np.testing.assert_allclose(
                phi.sum(axis=-1),
                scores[:, -1] - scores[:, 0],
                atol=1e-8,
            )

            save(
                path,
                phi=phi,
                single=scores[:, SINGLE],
                double=scores[:, DOUBLE],
                empty=scores[:, 0],
            )

            completed += end - begin

            if begin == 0 or end % 80 == 0 or end == len(val):
                elapsed = time.perf_counter() - clock

                remaining = (
                    (len(val)-end)
                    + (SEEDS[-1]-seed)*len(val)
                )

                eta = elapsed / completed * remaining

                print(
                    f"SAVED | seed {seed} | "
                    f"{end}/{len(val)} ECGs | "
                    f"ETA {eta/60:.1f} min",
                    flush=True,
                )

        del model

        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    print("\n=== AGGREGATING CHECKPOINTS ===")

    def collect(seed, key):
        arrays = []

        for begin in range(0, len(val), BLOCK):
            with np.load(
                checkpoints / f"s{seed}_{begin:04d}.npz"
            ) as z:
                arrays.append(z[key])

        return np.concatenate(arrays)

    def hidden(key):
        arrays = []

        for seed in SEEDS:
            with np.load(
                checkpoints / f"hidden_{seed}.npz"
            ) as z:
                arrays.append(z[key])

        return np.stack(arrays)

    phi = np.mean(
        [collect(s, "phi") for s in SEEDS], axis=0
    )

    single = np.mean(
        [collect(s, "single") for s in SEEDS], axis=0
    )

    double = np.mean(
        [collect(s, "double") for s in SEEDS], axis=0
    )

    secondary = []

    for seed in SEEDS:
        with np.load(
            checkpoints / f"secondary_{seed}.npz"
        ) as z:
            secondary.append(z["predictions"])

    other = np.mean(secondary, axis=0)

    attention = hidden("a").mean(axis=0)
    rollout = hidden("rollout").mean(axis=0)
    p = hidden("p").astype(float).mean(axis=0)

    np.testing.assert_allclose(
        p, original_p, atol=2e-4
    )

    np.testing.assert_allclose(
        attention, original_a, atol=2e-4
    )

    sensitivity = np.abs(
        single.transpose(0, 2, 1) - p[..., None]
    )

    secondary_sensitivity = np.abs(
        other.transpose(0, 2, 1) - p[..., None]
    )

    shapley = np.abs(phi)

    effective = (
        shapley.sum(axis=-1)**2
        / np.maximum((shapley**2).sum(axis=-1), 1e-18)
    )

    print("\n=== X3-B / X3-D / X3-E ===")

    random = sensitivity.mean(axis=-1)

    metrics = {
        "attention_top_minus_random":
            ranked_value(attention, sensitivity) - random,
        "attention_top_minus_bottom":
            ranked_value(attention, sensitivity)
            - ranked_value(attention, sensitivity, False),
        "attention_sensitivity_rho":
            rank_correlation(attention, sensitivity),
        "rollout_sensitivity_rho":
            rank_correlation(rollout, sensitivity),
        "rollout_minus_attention_rho":
            rank_correlation(rollout, sensitivity)
            - rank_correlation(attention, sensitivity),
        "attention_shapley_rho":
            rank_correlation(attention, shapley),
        "rollout_shapley_rho":
            rank_correlation(rollout, shapley),
        "donor_ranking_reproducibility":
            rank_correlation(
                sensitivity, secondary_sensitivity
            ),
        "shapley_top_secondary_minus_random":
            ranked_value(shapley, secondary_sensitivity)
            - secondary_sensitivity.mean(axis=-1),
    }

    pid = patients[val]

    summary = pd.DataFrame({
        "class": CLASSES,
        "attention_top": patient_average(
            ranked_value(attention, sensitivity), pid
        ).mean(axis=0),
        "random": patient_average(
            random, pid
        ).mean(axis=0),
        "attention_bottom": patient_average(
            ranked_value(attention, sensitivity, False), pid
        ).mean(axis=0),
        "effective_shapley_leads": patient_average(
            effective, pid
        ).mean(axis=0),
    })

    print(summary.round(6).to_string(index=False))

    summary.to_csv(
        out / "faithfulness_summary.csv", index=False
    )

    # Pairwise excess sensitivity is descriptive and can
    # reflect nonlinearities as well as redundancy.
    interaction_rows = []

    for index, (i, j) in enumerate(PAIRS):
        interaction = (
            np.abs(double[:, index] - p)
            - sensitivity[:, :, i]
            - sensitivity[:, :, j]
        )

        average = patient_average(
            interaction, pid
        ).mean(axis=0)

        for k, label in enumerate(CLASSES):
            interaction_rows.append({
                "class": label,
                "lead_a": LEADS[i],
                "lead_b": LEADS[j],
                "excess_sensitivity": average[k],
            })

    interactions = pd.DataFrame(interaction_rows)

    interactions.to_csv(
        out / "pairwise_interactions.csv", index=False
    )

    print("\n=== X3-C STRONGEST PAIR INTERACTIONS ===")

    print(
        interactions.sort_values(
            "excess_sensitivity", ascending=False
        ).groupby("class").head(3).round(6).to_string(index=False)
    )

    save(
        out / "attributions.npz",
        ecg_id=ids[val],
        patient_id=pid,
        classes=np.array(CLASSES),
        leads=np.array(LEADS),
        attention=attention,
        rollout=rollout,
        shapley=phi,
        sensitivity=sensitivity,
        secondary_sensitivity=secondary_sensitivity,
        pair_predictions=double,
        pairs=np.array(PAIRS),
    )

    bootstrap(metrics, pid, out)

    elapsed = time.perf_counter() - started

    print("\n=== FINAL VERIFICATION ===")
    print("Seeds:", len(SEEDS))
    print("Coalitions:", len(MASKS))
    print("Lead pairs:", len(PAIRS))
    print("PASS | Exact Shapley completeness")
    print("PASS | Ensemble reproduction")
    print("Original checkpoints unchanged.")
    print("Elapsed minutes:", round(elapsed / 60, 2))

    (out / "DONE.txt").write_text(
        "X3-B through X3-E completed.\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print("DONE |", out)


if __name__ == "__main__":
    main()
