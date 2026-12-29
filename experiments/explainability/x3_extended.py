"""Evaluate attribution stability, lead interactions and physiological localization."""

import fcntl
import hashlib
import math
import time
import traceback

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import torch

from experiments.explainability import x3_combined as x


SOURCE = Path(
    'results/combined_attention_analysis'
)

BASE = Path("results/x3_extended_v1")

SEEDS = x.SEEDS
CLASSES = x.CLASSES
LEADS = x.LEADS
PAIRS = x.PAIRS
BITS = x.BITS
DEVICE = x.DEVICE

BLOCK = 8
REFERENCES = 4

digest = hashlib.sha256(Path(__file__).read_bytes())
digest.update(Path(x.__file__).read_bytes())
digest.update(str(SOURCE).encode())

OUT = Path("results/reproduction/extended_explainability")
CHECK = OUT / "checkpoints"


def save_csv(frame, name):
    """Save a result table atomically."""

    path = OUT / name
    tmp = path.with_suffix(".partial")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def load(path):
    """Read an archive without retaining its file handle."""

    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def verify():
    """Verify the frozen AC15 and X3 cohorts."""

    assert (SOURCE / "DONE.txt").exists()

    root = x.locate()

    original = load(SOURCE / "attributions.npz")
    donor = load(SOURCE / "donors.npz")

    cohort, folds = x.ml.load_cohort()

    ids = cohort.ecg_id.to_numpy(dtype=np.int64)
    patients = cohort.patient_id.to_numpy()

    folds = np.asarray(folds)

    dev = np.flatnonzero(
        (folds >= 1) & (folds <= 7)
    )

    val = np.flatnonzero(folds == 9)

    assert len(dev) == 14953
    assert len(val) == 2146
    assert folds.max() == 9

    np.testing.assert_array_equal(
        ids[val], original["ecg_id"]
    )

    np.testing.assert_array_equal(
        patients[val], original["patient_id"]
    )

    np.testing.assert_array_equal(
        ids[val], donor["ecg_id"]
    )

    assert not np.intersect1d(
        patients[dev], patients[val]
    ).size

    print("PASS | Frozen X3 results")
    print("PASS | Patient identities")
    print("PASS | Fold 10 excluded")
    print("PASS | Development donor separation")
    print("Validation ECGs:", len(val))

    return root, original, donor, ids, patients, dev, val


def concentration(values):
    """Calculate matched attribution concentration measures."""

    v = np.abs(values).astype(float)
    total = v.sum(axis=-1, keepdims=True)

    p = np.divide(
        v, total,
        out=np.zeros_like(v),
        where=total > 1e-14,
    )

    entropy = -(
        p * np.log(np.maximum(p, 1e-15))
    ).sum(axis=-1)

    effective_entropy = np.exp(entropy)

    participation = 1 / np.maximum(
        (p * p).sum(axis=-1), 1e-15
    )

    empty = total[..., 0] <= 1e-14

    effective_entropy[empty] = np.nan
    participation[empty] = np.nan

    return effective_entropy, participation


def matched_concentration(original):
    """Compare explanations using identical concentration definitions."""

    print("\n=== X3-I MATCHED CONCENTRATION ===")

    rows = []
    pid = original["patient_id"]

    metrics = {}

    for name in ("attention", "rollout", "shapley"):
        entropy, participation = concentration(
            original[name]
        )

        for kind, values in (
            ("entropy", entropy),
            ("participation", participation),
        ):
            metrics[f"{name}_{kind}"] = values

            averaged = x.patient_average(values, pid)

            for k, label in enumerate(CLASSES):
                rows.append({
                    "method": name,
                    "measure": kind,
                    "class": label,
                    "effective_leads": np.nanmean(
                        averaged[:, k]
                    ),
                    "median": np.nanmedian(
                        averaged[:, k]
                    ),
                })

    frame = pd.DataFrame(rows)

    save_csv(frame, "matched_concentration.csv")

    print(
        frame.pivot(
            index=["measure", "class"],
            columns="method",
            values="effective_leads",
        ).round(5).to_string()
    )

    contrasts = {}

    for kind in ("entropy", "participation"):
        contrasts[f"attention_minus_shapley_{kind}"] = (
            metrics[f"attention_{kind}"]
            - metrics[f"shapley_{kind}"]
        )

        contrasts[f"rollout_minus_shapley_{kind}"] = (
            metrics[f"rollout_{kind}"]
            - metrics[f"shapley_{kind}"]
        )

    directory = OUT / "concentration_statistics"
    directory.mkdir(exist_ok=True)

    x.bootstrap(contrasts, pid, directory)


def interaction_weights():
    """Construct exact second-order Shapley interaction weights."""

    weights = np.empty((4096, 66))

    for j, (a, b) in enumerate(PAIRS):
        sizes = BITS.sum(axis=1) - BITS[:, a] - BITS[:, b]

        signs = np.where(
            BITS[:, a] == BITS[:, b],
            1.0, -1.0,
        )

        weights[:, j] = signs / np.array([
            11 * math.comb(10, int(k))
            for k in sizes
        ])

    # Additive models must have zero pair interactions.
    np.testing.assert_allclose(
        weights.T @ BITS,
        0,
        atol=1e-11,
    )

    # A pure pair product has interaction one for that pair.
    products = np.stack([
        BITS[:, i] * BITS[:, j]
        for i, j in PAIRS
    ], axis=1)

    np.testing.assert_allclose(
        weights.T @ products,
        np.eye(66),
        atol=1e-11,
    )

    print("PASS | Exact interaction coefficients")
    print("PASS | Additive and pairwise controls")

    return weights


def choose_donors(ids, patients, dev, val, offsets, donor):
    """Select distinct development patients with similar beat counts."""

    lookup = {int(v): i for i, v in enumerate(ids)}

    lengths = np.diff(offsets)
    rng = np.random.default_rng(261226)

    selected = np.empty(
        (REFERENCES, len(val)), dtype=int
    )

    for j, row in enumerate(val):
        available = dev[
            np.argsort(
                np.abs(lengths[dev] - lengths[row]),
                kind="stable",
            )[:256]
        ]

        candidates = [
            lookup[int(donor["donor_primary"][j])],
            lookup[int(donor["donor_secondary"][j])],
        ]

        candidates += rng.permutation(available).tolist()

        used = set()
        chosen = []

        for index in candidates:
            if patients[index] in used:
                continue

            used.add(patients[index])
            chosen.append(index)

            if len(chosen) == REFERENCES:
                break

        assert len(chosen) == REFERENCES
        selected[:, j] = chosen

    assert np.isin(selected, dev).all()

    x.save(
        OUT / "reference_donors.npz",
        ecg_id=ids[val],
        donor_ecg_id=ids[selected],
        donor_patient_id=patients[selected],
    )

    return selected


def exhaustive(root, original, donor, ids, patients, dev, val):
    """Evaluate four reference games and all pair interactions."""

    print("\n=== X3-G / X3-H MULTI-REFERENCE SHAPLEY ===")

    weights = interaction_weights()

    with np.load(root / "beat_features.npz") as z:
        np.testing.assert_array_equal(
            z["ecg_id"], ids
        )

        features = z["features"].astype(np.float32)
        offsets = z["offsets"].astype(np.int64)

    refs = choose_donors(
        ids, patients, dev, val, offsets, donor
    )

    print("References:", REFERENCES)
    print("Coalitions per reference:", len(BITS))
    print("Lead interactions:", len(PAIRS))
    print(
        "Planned coalition evaluations:",
        f"{len(val)*4096*5*REFERENCES:,}",
    )

    started = time.perf_counter()
    completed = 0

    for seed in SEEDS:
        model = x.model_for(root, seed)

        previous = load(
            SOURCE / "checkpoints" / f"hidden_{seed}.npz"
        )

        h = previous["h"]
        p = previous["p"]

        with torch.inference_mode():
            check, _ = x.tail(
                model,
                torch.as_tensor(
                    h[:16], device=DEVICE
                ),
            )

        np.testing.assert_allclose(
            check.cpu().numpy(),
            p[:16],
            atol=2e-4,
        )

        for r in range(REFERENCES):
            print(f"\nSeed {seed} | reference {r+1}")

            stored = CHECK / f"donor_{seed}_{r}.npz"

            if stored.exists():
                d = load(stored)["h"]
            else:
                d, _, _ = x.extract(
                    model,
                    features,
                    offsets,
                    refs[r],
                )

                x.save(stored, h=d)

            for begin in range(0, len(val), BLOCK):
                end = min(begin + BLOCK, len(val))

                path = CHECK / (
                    f"game_{seed}_{r}_{begin:04d}.npz"
                )

                if path.exists():
                    continue

                scores = x.coalitions(
                    model,
                    h[begin:end],
                    d[begin:end],
                    BITS,
                ).astype(np.float64)

                assert np.isfinite(scores).all()

                np.testing.assert_allclose(
                    scores[:, -1],
                    p[begin:end],
                    atol=2e-4,
                )

                game = scores.transpose(0, 2, 1)

                phi = game @ x.W
                interaction = game @ weights

                np.testing.assert_allclose(
                    phi.sum(axis=-1),
                    scores[:, -1] - scores[:, 0],
                    atol=1e-8,
                )

                x.save(
                    path,
                    phi=phi.astype(np.float32),
                    interaction=interaction.astype(np.float32),
                    single=scores[:, x.SINGLE].astype(
                        np.float32
                    ),
                )

                completed += end - begin

                if begin == 0 or end % 160 == 0 or end == len(val):
                    elapsed = time.perf_counter() - started
                    print(
                        f"SAVED | seed {seed} | ref {r+1}/4 | "
                        f"{end}/{len(val)} | "
                        f"{elapsed/60:.2f} min",
                        flush=True,
                    )

        del model

        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    print("\n=== AGGREGATING REFERENCE GAMES ===")

    def collect(seed, r, key):
        arrays = []

        for begin in range(0, len(val), BLOCK):
            file = CHECK / (
                f"game_{seed}_{r}_{begin:04d}.npz"
            )

            with np.load(file) as z:
                arrays.append(z[key])

        return np.concatenate(arrays)

    def ensemble(key):
        return np.stack([
            np.mean([
                collect(seed, r, key)
                for seed in SEEDS
            ], axis=0, dtype=np.float64)
            for r in range(REFERENCES)
        ])

    phi = ensemble("phi")
    interaction = ensemble("interaction")
    single = ensemble("single")

    np.testing.assert_allclose(
        phi[0], original["shapley"],
        atol=2e-4,
    )

    print("PASS | Original Shapley values reproduced")

    pid = patients[val]

    reference_pairs = list(
        combinations(range(REFERENCES), 2)
    )

    correlations = np.stack([
        x.rank_correlation(
            np.abs(phi[i]), np.abs(phi[j])
        )
        for i, j in reference_pairs
    ])

    agreement = np.stack([
        (
            np.abs(phi[i]).argmax(axis=-1)
            == np.abs(phi[j]).argmax(axis=-1)
        ).astype(float)
        for i, j in reference_pairs
    ])

    consensus = phi.mean(axis=0)

    # Evaluate each attribution against a donor excluded
    # from the corresponding attribution consensus.
    probability = np.mean([
        load(
            SOURCE / "checkpoints" / f"hidden_{s}.npz"
        )["p"]
        for s in SEEDS
    ], axis=0)

    gains = []
    ranking = []

    for r in range(REFERENCES):
        independent = np.delete(
            phi, r, axis=0
        ).mean(axis=0)

        sensitivity = np.abs(
            single[r].transpose(0, 2, 1)
            - probability[..., None]
        )

        gains.append(
            x.ranked_value(
                np.abs(independent), sensitivity
            ) - sensitivity.mean(axis=-1)
        )

        ranking.append(
            x.rank_correlation(
                np.abs(independent), sensitivity
            )
        )

    metrics = {
        "reference_rho": np.nanmean(
            correlations, axis=0
        ),
        "reference_top_agreement": agreement.mean(axis=0),
        "heldout_donor_gain": np.mean(gains, axis=0),
        "heldout_donor_rho": np.nanmean(ranking, axis=0),
        "rollout_consensus_rho": x.rank_correlation(
            original["rollout"], np.abs(consensus)
        ),
        "attention_consensus_rho": x.rank_correlation(
            original["attention"], np.abs(consensus)
        ),
    }

    metrics["rollout_minus_attention"] = (
        metrics["rollout_consensus_rho"]
        - metrics["attention_consensus_rho"]
    )

    directory = OUT / "reference_statistics"
    directory.mkdir(exist_ok=True)

    x.bootstrap(metrics, pid, directory)

    # Preserve both signed effects and their absolute magnitudes.
    rows = []

    signed = x.patient_average(
        interaction.mean(axis=0), pid
    ).mean(axis=0)

    magnitude = x.patient_average(
        np.abs(interaction).mean(axis=0), pid
    ).mean(axis=0)

    for k, label in enumerate(CLASSES):
        for j, (a, b) in enumerate(PAIRS):
            rows.append({
                "class": label,
                "lead_a": LEADS[a],
                "lead_b": LEADS[b],
                "signed_interaction": signed[k, j],
                "absolute_interaction": magnitude[k, j],
            })

    table = pd.DataFrame(rows)

    save_csv(table, "exact_interactions.csv")

    print("\n=== STRONGEST EXACT INTERACTIONS ===")

    print(
        table.sort_values(
            "absolute_interaction", ascending=False
        ).groupby("class").head(5)
        .round(6).to_string(index=False)
    )

    x.save(
        OUT / "multireference_attributions.npz",
        ecg_id=ids[val],
        patient_id=pid,
        classes=np.array(CLASSES),
        leads=np.array(LEADS),
        shapley=phi,
        consensus=consensus,
        interactions=interaction,
        pairs=np.array(PAIRS),
    )


def symmetry(root, ids, val):
    """Verify exact T-component exchange invariance on real tensors."""

    print("\n=== X3-F EXACT TENSOR SYMMETRY ===")

    paths = x.ac.ac.archive_index()

    maximum_wave = 0.0
    maximum_encoding = 0.0
    tested = 0
    feasible = 0

    for number, index in enumerate(val):
        with np.load(paths[int(ids[index])]) as z:
            tensor = z["tensor"].astype(float)

            if "baseline_mV" in z.files:
                baseline = z["baseline_mV"].astype(float)
            elif "baseline" in z.files:
                baseline = z["baseline"].astype(float)
            else:
                raise KeyError(
                    f"Missing baseline. Fields: {z.files}"
                )

        assert tensor.shape[:3] == (12, 10, 3)

        raw = tensor.transpose(0, 3, 1, 2)
        transformed = raw.copy()

        # Exchange signed T components without changing
        # their summed reconstructed waveform.
        a = raw[..., 8, :].copy()
        b = raw[..., 9, :].copy()

        sign = np.array([-1., 1., 1.])

        new_a = b * sign
        new_b = a * sign

        valid = (
            (new_a[..., 2] <= 120 + 1e-7)
            & (new_b[..., 2] <= 150 + 1e-7)
        )

        transformed[..., 8, :] = np.where(
            valid[..., None], new_a, a
        )

        transformed[..., 9, :] = np.where(
            valid[..., None], new_b, b
        )

        first = x.ac.geo.decode(raw)
        second = x.ac.geo.decode(transformed)

        wave_error = np.max(np.abs(first - second))

        before = x.ac.encode_beats(raw, baseline)
        after = x.ac.encode_beats(transformed, baseline)

        encoding_error = np.max(np.abs(before - after))

        maximum_wave = max(maximum_wave, wave_error)
        maximum_encoding = max(
            maximum_encoding, float(encoding_error)
        )

        tested += valid.size
        feasible += int(valid.sum())

        if (number + 1) % 250 == 0:
            print(f"Verified {number+1}/{len(val)}")

    assert feasible > 0
    assert maximum_wave < 1e-8
    assert maximum_encoding < 1e-5

    frame = pd.DataFrame([{
        "ECGs": len(val),
        "tested": tested,
        "feasible": feasible,
        "maximum_wave_error_mV": maximum_wave,
        "maximum_encoding_error": maximum_encoding,
    }])

    save_csv(frame, "exact_symmetry.csv")

    print(frame.to_string(index=False))
    print("PASS | Exact waveform-preserving exchange")


def localization():
    """Evaluate independent LUDB landmark and interval overlap."""

    print("\n=== X3-J LUDB LOCALIZATION ===")

    files = [
        p for p in Path(
            "results/ludb_physiology_v1"
        ).rglob("landmark_observations.csv")
        if (p.parent / "DONE.txt").exists()
    ]

    if not files:
        raise FileNotFoundError(
            "Completed LUDB landmark results unavailable"
        )

    file = max(files, key=lambda p: p.stat().st_mtime_ns)

    print("Using:", file)

    data = pd.read_csv(file)

    keys = ["record", "lead", "beat", "wave"]

    assert not data.duplicated(
        keys + ["landmark"]
    ).any()

    rows = []

    for group, frame in data.groupby(keys):
        g = frame.set_index("landmark")

        if not {"onset", "offset", "peak"}.issubset(g.index):
            continue

        actual_start = g.loc["onset", "reference_ms"]
        actual_end = g.loc["offset", "reference_ms"]

        pred_start = g.loc["onset", "estimated_ms"]
        pred_end = g.loc["offset", "estimated_ms"]

        if actual_end <= actual_start:
            continue

        intersection = max(
            0,
            min(actual_end, pred_end)
            - max(actual_start, pred_start)
        )

        union = max(
            actual_end, pred_end
        ) - min(actual_start, pred_start)

        iou = (
            intersection / union
            if pred_end > pred_start else 0.0
        )

        peak_error = abs(
            g.loc["peak", "estimated_ms"]
            - g.loc["peak", "reference_ms"]
        )

        rows.append({
            "record": group[0],
            "lead": group[1],
            "beat": group[2],
            "wave": group[3],
            "IoU": iou,
            "peak_error_ms": peak_error,
            "peak_within_10ms": float(peak_error <= 10),
            "peak_within_20ms": float(peak_error <= 20),
            "peak_inside_wave": float(
                actual_start
                <= g.loc["peak", "estimated_ms"]
                <= actual_end
            ),
            "duration_error_ms": abs(
                (pred_end - pred_start)
                - (actual_end - actual_start)
            ),
        })

    frame = pd.DataFrame(rows)

    assert len(frame) > 0

    save_csv(frame, "ludb_localization.csv")

    columns = [
        "IoU", "peak_error_ms",
        "peak_within_10ms", "peak_within_20ms",
        "peak_inside_wave", "duration_error_ms",
    ]

    # Equalize recording contributions before aggregation.
    patient = frame.groupby(
        ["record", "wave"]
    )[columns].mean().reset_index()

    summary = patient.groupby("wave")[columns].mean()

    save_csv(
        summary.reset_index(),
        "ludb_localization_summary.csv"
    )

    print("Matched waves:", len(frame))
    print("Records:", frame.record.nunique())
    print(summary.round(5).to_string())

    coverage = file.parent / "coverage_summary.csv"

    if coverage.exists():
        print("\n=== ORIGINAL LUDB COVERAGE ===")
        print(pd.read_csv(coverage).round(4).to_string(index=False))


def main():
    started = time.perf_counter()

    from experiments.output_directory import output_directory
    output_directory("extended_explainability", digest.hexdigest()[:20])
    CHECK.mkdir(parents=True, exist_ok=True)

    lock = (OUT / ".lock").open("a")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    print("=== X3 EXTENDED EXPLAINABILITY ===")
    print("Output:", OUT)
    print("Device:", DEVICE)

    root, original, donor, ids, patients, dev, val = verify()

    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)

    stages = [
        ("X3-I", lambda: matched_concentration(original)),
        ("X3-J", localization),
        ("X3-F-exact", lambda: symmetry(root, ids, val)),
        ("X3-G-H", lambda: exhaustive(
            root, original, donor, ids, patients, dev, val
        )),
    ]

    failed = []

    # Independent stages retain completed results even if
    # another analysis encounters incompatible input archives.
    for name, function in stages:
        marker = OUT / f"{name}_DONE.txt"

        if marker.exists():
            print("REUSED |", name)
            continue

        try:
            function()
            marker.write_text("Completed\n")
            print("PASS |", name)
        except Exception:
            failed.append(name)
            print("FAILED |", name)
            traceback.print_exc()

    elapsed = (time.perf_counter() - started) / 60

    print("\n=== FINAL STATUS ===")
    print("Elapsed minutes:", round(elapsed, 2))
    print("Failed stages:", failed)
    print("Original models unchanged.")
    print("Output:", OUT)

    if failed:
        raise RuntimeError(
            "Incomplete stages: " + ", ".join(failed)
        )

    (OUT / "DONE.txt").write_text(
        f"Completed extended analyses in {elapsed:.2f} minutes.\n"
    )

    print("DONE |", OUT)


if __name__ == "__main__":
    main()
