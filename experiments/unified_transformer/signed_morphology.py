"""Signed reconstructed morphology with native statement-query attention."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import expit
from sklearn.metrics import average_precision_score

from experiments.unified_transformer import rhythm_summary_inference as s
from experiments.unified_transformer import rhythm_sequence_transformer as r
from experiments.unified_transformer import beat_variability_inference as c
from experiments.unified_transformer import cross_lead_geometry as g
from experiments.unified_transformer import conduction_timing as b


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/signed_morphology/v1"

SEEDS = g.SEEDS
ARMS = g.ARMS

PROTECTED = {
    "PVC", "PAC", "PACE", "SARRH",
    "SBRAD", "AFIB", "STACH",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sampling():
    """Allocate waveform samples preferentially to ventricular activation."""

    full = np.asarray(b.atr.T, dtype=np.float64)

    desired = np.concatenate([
        np.linspace(-230, -85, 12, endpoint=False),
        np.linspace(-85, 120, 24, endpoint=False),
        np.linspace(120, 525, 12),
    ])

    selected = np.abs(
        full[:, None] - desired[None, :]
    ).argmin(axis=0)

    require(
        len(np.unique(selected)) == 48,
        "Duplicate temporal sample",
    )

    require(
        np.all(np.diff(selected) > 0),
        "Invalid temporal sample ordering",
    )

    return full, selected


def template(record, grid):
    block = record[1].transpose(3, 0, 1, 2)

    _, wave = b.atr.decode(block, grid)

    wave = np.asarray(wave, dtype=np.float64)

    require(
        wave.shape == (len(block), 12, 48),
        "Unexpected decoded dimensions",
    )

    require(np.isfinite(wave).all(), "Nonfinite waveform")

    # Preserve relative voltage and polarity.
    wave = wave - wave[..., :1]

    return np.median(wave, axis=0)


def verify_decoder(record, full, selected):
    block = record[1].transpose(3, 0, 1, 2)[:2]

    _, original = b.atr.decode(block, full)
    _, reduced = b.atr.decode(block, full[selected])

    expected = original[..., selected]
    expected = expected - expected[..., :1]

    actual = reduced - reduced[..., :1]

    np.testing.assert_allclose(
        actual, expected, atol=1e-8, rtol=1e-7
    )

    print("PASS | Exact sampled waveform reproduction")
    print("PASS | Constant-offset invariance")


class MorphologyHead(g.GeometryHead):
    def __init__(self, statements):
        super().__init__()

        self.query = nn.Parameter(
            torch.randn(statements, g.DIM) * 0.02
        )

        self.readout = nn.Parameter(
            torch.zeros(statements, g.DIM)
        )

        self.bias = nn.Parameter(torch.zeros(statements))


def train_head(features, offsets, target, train, seed):
    torch.manual_seed(seed)

    head = MorphologyHead(target.shape[1])

    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=1e-3,
        weight_decay=1e-3,
    )

    x = torch.from_numpy(features)
    base = torch.from_numpy(offsets.astype(np.float32))
    y = torch.from_numpy(target.astype(np.float32))

    positives = target[train].sum(axis=0)

    require((positives > 0).all(), "Missing training support")

    weights = torch.tensor(
        np.clip(
            np.sqrt((len(train) - positives) / positives),
            1, 10,
        ),
        dtype=torch.float32,
    )

    rng = np.random.default_rng(seed)

    for epoch in range(g.EPOCHS):
        head.train()
        shuffled = rng.permutation(train)
        losses = []

        for start in range(0, len(shuffled), g.BATCH):
            idx = shuffled[start:start+g.BATCH]

            optimizer.zero_grad(set_to_none=True)

            shift = head(x[idx])

            loss = F.binary_cross_entropy_with_logits(
                base[idx] + shift,
                y[idx],
                pos_weight=weights,
            )

            loss = loss + 0.002 * shift.square().mean()

            require(torch.isfinite(loss).item(), "Nonfinite loss")

            loss.backward()

            nn.utils.clip_grad_norm_(
                head.parameters(), 5.0
            )

            optimizer.step()

            losses.append(float(loss.detach()))

        if (epoch + 1) % 4 == 0:
            print(
                f"epoch {epoch+1}/{g.EPOCHS} "
                f"loss {np.mean(losses):.6f}",
                flush=True,
            )

    return head.eval().requires_grad_(False)


def statistics(y, patient, scores, primary_count):
    """Simultaneous contrasts across the full supported macro AP."""

    prepared = [
        [
            g.ap_prepare(y[:, j], scores[a, :, j])
            for j in range(y.shape[1])
        ]
        for a in range(len(ARMS))
    ]

    pairs = [(1, 0), (2, 0), (3, 0), (3, 1), (3, 2)]

    def evaluate(weights):
        values = []

        for a in range(len(ARMS)):
            ap = [
                g.weighted_ap(p, weights)
                for p in prepared[a]
            ]

            values.append(np.sum(ap) / primary_count)

        return np.array([
            values[a] - values[b]
            for a, b in pairs
        ])

    observed = evaluate(np.ones(len(y)))

    for a in range(len(ARMS)):
        for j in range(y.shape[1]):
            np.testing.assert_allclose(
                g.weighted_ap(
                    prepared[a][j], np.ones(len(y))
                ),
                average_precision_score(
                    y[:, j], scores[a, :, j]
                ),
                atol=1e-12, rtol=0,
            )

    unique, inverse = np.unique(
        patient, return_inverse=True
    )

    rng = np.random.default_rng(2301)

    draws = np.empty((g.DRAWS, len(pairs)))

    accepted = 0
    rejected = 0

    while accepted < g.DRAWS:
        sampled = rng.integers(
            0, len(unique), len(unique)
        )

        weights = np.bincount(
            sampled, minlength=len(unique)
        )[inverse].astype(np.float64)

        result = evaluate(weights)

        if not np.isfinite(result).all():
            rejected += 1
            require(rejected < g.DRAWS, "Excess rejected draws")
            continue

        draws[accepted] = result
        accepted += 1

        if accepted % 1000 == 0:
            print(f"Bootstrap {accepted}/{g.DRAWS}", flush=True)

    scale = draws.std(axis=0, ddof=1)

    require((scale > 0).all(), "Degenerate bootstrap")

    critical = np.quantile(
        np.max(
            np.abs((draws - observed) / scale),
            axis=1,
        ),
        0.95,
    )

    lower = observed - critical * scale
    upper = observed + critical * scale

    table = pd.DataFrame({
        "contrast": [
            f"{ARMS[a]}-{ARMS[b]}" for a, b in pairs
        ],
        "difference": observed,
        "lower": lower,
        "upper": upper,
        "outcome": np.where(
            lower > 0, "higher",
            np.where(upper < 0, "lower", "inconclusive"),
        ),
    })

    print("Critical value:", critical)
    print("Rejected draws:", rejected)

    return table, draws


def main():
    torch.set_num_threads(2)

    print("=== U23-A | SIGNED WAVEFORM MORPHOLOGY ===")

    require(not OUT.exists(), "Output already exists")

    paths = [
        s.verify_file(s.OUT, "predictions.npz"),
        s.verify_file(c.OUT, "physiological_model.pt"),
        s.verify_file(c.OUT, "variability_heads.pt"),
        Path(c.QRS),
    ]

    hashes = {
        str(p): s.digest(p) for p in paths
    }

    old = s.read(paths[0])

    vocabulary = list(old["codes"].astype(str))

    support = old["supported_native"].astype(bool)

    require(support.shape == (71,), "Support dimensions")
    require(support.sum() == 35, "Supported vocabulary")

    cols = np.array([
        j for j in range(71)
        if support[j] and vocabulary[j] not in PROTECTED
    ])

    require(len(cols) == 28, "Expected 28 morphology targets")

    codes = [vocabulary[j] for j in cols]

    print("Target statements:", codes)
    print("Protected statements:", sorted(PROTECTED))

    (
        frame, ids, patient, fold, train, eligible_dev, dev,
        eligible, native_codes, _, target,
        sequence, neutral, context, valid,
        q, order, normalization,
    ) = r.prepare({})

    train = np.asarray(train, dtype=int)
    eligible_dev = np.asarray(eligible_dev, dtype=int)
    dev = np.asarray(dev, dtype=int)

    require(
        np.isin(fold, np.arange(1, 9)).all(),
        "Unexpected fold",
    )

    require(
        not set(patient[train]) & set(patient[dev]),
        "Patient overlap",
    )

    np.testing.assert_array_equal(ids[dev], old["ecg_id"])
    np.testing.assert_array_equal(patient[dev], old["patient_id"])
    np.testing.assert_array_equal(native_codes, old["codes"][:71])
    np.testing.assert_array_equal(target[dev], old["target"][:, :71])

    n = len(ids)
    y = target[:, cols]

    summary = np.zeros((n, 12, 59), dtype=np.float32)

    summary[..., :11] = context[:, :132].reshape(
        n, 12, 11
    )

    del sequence, neutral, context, valid

    full, sampled = sampling()
    grid = full[sampled]

    print("Signed morphology grid:", grid)

    raw = np.zeros((n, 12, 48), dtype=np.float64)

    base = np.full(
        (len(SEEDS), n, len(cols)),
        np.nan,
        dtype=np.float64,
    )

    prior = c.IntegratedTransformer(c.OUT)

    cohort = np.concatenate([train, eligible_dev])

    print("\n=== SIGNED MORPHOLOGY EXTRACTION ===")

    for start in range(0, len(cohort), 24):
        selected = cohort[start:start+24]

        records = []

        for i in selected:
            row = frame.iloc[i]
            path = Path(row.archive)

            require(
                s.digest(path) == row.sha256,
                f"Input tensor changed: {path}",
            )

            k = int(order[i])

            peaks = q["qrs_samples"][
                q["offsets"][k]:q["offsets"][k+1]
            ]

            record = c.read_record(path, int(ids[i]), peaks)

            if start == 0 and not records:
                verify_decoder(record, full, sampled)

            raw[i] = template(record, grid)

            records.append(record)

        with torch.inference_mode():
            actual = prior.base(records)

        logits = (
            actual["native_logits"].astype(np.float64)
            + actual["corrections"].astype(np.float64)
        )

        base[:, selected] = logits[:, :, cols]

        stop = min(start + 24, len(cohort))

        if stop % 1200 == 0 or stop == len(cohort):
            print(f"Measured {stop}/{len(cohort)}", flush=True)

    del prior

    pos = np.searchsorted(dev, eligible_dev)

    np.testing.assert_array_equal(dev[pos], eligible_dev)

    np.testing.assert_allclose(
        expit(base[:, eligible_dev]),
        old["member_probabilities"][:, pos][:, :, cols],
        atol=3e-6, rtol=0,
    )

    print("PASS | Frozen U21 target logits")

    lower, center, upper = np.quantile(
        raw[train], [0.25, 0.50, 0.75], axis=0
    )

    scale = upper - lower

    scale = np.where(
        scale > 1e-6,
        scale,
        np.maximum(raw[train].std(axis=0), 1e-3),
    )

    normalized = np.clip(
        (raw - center) / scale, -10, 10
    ).astype(np.float32)

    real = summary.copy()
    real[..., 11:] = normalized

    permuted = summary.copy()

    donor_ecg = np.full(n, -1, dtype=np.int64)

    for split, seed in ((train, 2302), (eligible_dev, 2303)):
        source, donor = b.donors(split, patient, seed)

        permuted[source, :, 11:] = normalized[donor]
        donor_ecg[source] = ids[donor]

    print("PASS | Training-only waveform normalization")
    print("PASS | Patient-disjoint waveform permutation")

    features = {
        "summary": summary,
        "permuted": permuted,
        "real": real,
    }

    members = np.repeat(
        old["member_probabilities"][None],
        len(ARMS), axis=0,
    )

    probabilities = np.repeat(
        old["probabilities"][None],
        len(ARMS), axis=0,
    )

    states = {}

    print("\n=== MATCHED SIGNED MORPHOLOGY HEADS ===")

    for si, seed in enumerate(SEEDS):
        states[seed] = {}

        for arm, name in enumerate(ARMS[1:], 1):
            print(f"\nSEED {seed} | {name}", flush=True)

            head = train_head(
                features[name],
                base[si],
                y,
                train,
                seed,
            )

            predicted = g.predict(
                head,
                features[name],
                base[si],
                eligible_dev,
            )

            members[arm, si][np.ix_(pos, cols)] = predicted

            states[seed][name] = {
                key: value.detach().cpu()
                for key, value in head.state_dict().items()
            }

    # Retain existing conditional staging probabilities
    # when updating an anatomical parent statement.
    dependent = []

    for j, child in enumerate(vocabulary[71:], 71):
        parent = vocabulary.index(child.rsplit("_", 1)[0])

        if parent not in cols:
            continue

        dependent.append(j)

        for si in range(len(SEEDS)):
            old_parent = old["member_probabilities"][si, pos, parent]
            old_child = old["member_probabilities"][si, pos, j]

            require(
                (old_parent > 0).all(),
                "Undefined conditional staging",
            )

            conditional = old_child / old_parent

            require(
                np.all((conditional >= 0) & (conditional <= 1 + 1e-6)),
                "Invalid conditional staging",
            )

            for arm in range(1, len(ARMS)):
                members[arm, si, pos, j] = (
                    members[arm, si, pos, parent] * conditional
                )

    affected = np.r_[cols, np.array(dependent, dtype=int)]

    for arm in range(1, len(ARMS)):
        probabilities[arm][np.ix_(pos, affected)] = (
            members[arm][:, pos][:, :, affected].mean(axis=0)
        )

    unchanged = np.setdiff1d(np.arange(92), affected)

    for arm in range(len(ARMS)):
        np.testing.assert_array_equal(
            probabilities[arm][:, unchanged],
            old["probabilities"][:, unchanged],
        )

        np.testing.assert_array_equal(
            probabilities[arm][~old["eligible"]],
            old["probabilities"][~old["eligible"]],
        )

        s.hierarchy(members[arm], vocabulary)
        s.hierarchy(probabilities[arm], vocabulary)

    print("PASS | All seven PVC and rhythm outputs preserved")
    print("PASS | Hierarchical conditional staging preserved")

    truth = old["target"]

    supported = np.r_[support, np.zeros(21, dtype=bool)]

    evaluable = (
        (truth.sum(axis=0) > 0)
        & (truth.sum(axis=0) < len(truth))
    )

    active = np.isin(np.arange(92), cols)

    scopes = {
        "target28": active,
        "supported35": supported,
        "native71": np.arange(92) < 71,
        "evaluable83": evaluable,
    }

    rows = []

    for a, arm in enumerate(ARMS):
        for scope, mask in scopes.items():
            auc, ap = s.metrics(
                truth, probabilities[a], mask
            )

            rows.append({
                "arm": arm,
                "scope": scope,
                "AUROC": auc,
                "AP": ap,
            })

    results = pd.DataFrame(rows)

    print("\n=== COMPLETE MACRO PERFORMANCE ===")
    print(results.to_string(index=False))

    print("\n=== SUPPORTED35 PAIRED STATISTICS ===")

    intervals, draws = statistics(
        truth[:, cols],
        old["patient_id"],
        probabilities[:, :, cols],
        primary_count=35,
    )

    print(intervals.to_string(index=False))

    gate = intervals[
        intervals["contrast"].isin([
            "real-baseline",
            "real-summary",
            "real-permuted",
        ])
    ]

    require(len(gate) == 3, "Incomplete integration criterion")

    print("\n=== INTEGRATION CRITERION ===")

    if (gate["lower"] > 0).all():
        print("PASS | Incremental signed morphology")
        print("Proceed to integrated inference verification")
    else:
        print("INCONCLUSIVE | Preserve U21 integrated Transformer")

    for path, expected in hashes.items():
        require(s.digest(path) == expected, f"Input changed: {path}")

    OUT.mkdir(parents=True, exist_ok=False)

    torch.save({
        "format": "tcg-signed-morphology-v1",
        "codes": codes,
        "seeds": list(SEEDS),
        "states": states,
        "grid": torch.from_numpy(grid),
        "center": torch.from_numpy(center),
        "scale": torch.from_numpy(scale),
    }, OUT / "heads.pt")

    np.savez_compressed(
        OUT / "predictions.npz",
        ecg_id=old["ecg_id"],
        patient_id=old["patient_id"],
        codes=old["codes"],
        target=truth,
        eligible=old["eligible"],
        arms=np.array(ARMS),
        seeds=np.array(SEEDS),
        member_probabilities=members,
        probabilities=probabilities,
    )

    np.savez_compressed(
        OUT / "templates.npz",
        ecg_id=ids,
        patient_id=patient,
        fold=fold,
        eligible=eligible,
        grid=grid,
        values_mV=raw,
        donor_ecg=donor_ecg,
    )

    np.savez_compressed(
        OUT / "bootstrap.npz",
        draws=draws,
        contrasts=intervals["contrast"].to_numpy(dtype=str),
    )

    results.to_csv(OUT / "metrics.csv", index=False)
    intervals.to_csv(OUT / "intervals.csv", index=False)

    manifest = {
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT, text=True,
        ).strip(),
        "source_sha256": s.digest(Path(__file__)),
        "inputs_sha256": hashes,
        "outputs_sha256": {
            p.name: s.digest(p) for p in OUT.iterdir()
        },
        "held_out_access": False,
    }

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print("PASS | Nine matched Transformer heads")
    print("PASS | All 92 outputs preserved")
    print("PASS | Original artifacts unchanged")
    print("PASS | No fold-9/10 evaluation")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
