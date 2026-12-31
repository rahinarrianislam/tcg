"""Matched cross-lead QRS geometry Transformer experiment."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.unified_transformer import rhythm_summary_inference as s
from experiments.unified_transformer import rhythm_sequence_transformer as r
from experiments.unified_transformer import beat_variability_inference as c


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/cross_lead_geometry/v1"

CODES = ("VCLVH", "ABQRS", "IRBBB", "IVCD")
SEEDS = (44, 45, 46)
ARMS = ("baseline", "summary", "permuted", "real")

EPOCHS = 16
BATCH = 128
DRAWS = 10000
DIM = 32


def require(condition, message):
    if not condition:
        raise ValueError(message)


def geometry(values):
    """Synchronized cross-lead covariance and relative contrast."""

    v = np.asarray(values, dtype=np.float64)

    require(
        v.ndim == 3 and v.shape[1:] == (12, 2),
        "Invalid physical morphology dimensions",
    )

    require(len(v) >= 4, "Insufficient beats")
    require(np.isfinite(v).all(), "Nonfinite morphology")

    # Correlation of simultaneous beat-level deviations.
    centered = v - v.mean(axis=0, keepdims=True)

    norm = np.sqrt(np.sum(centered ** 2, axis=0))

    z = np.divide(
        centered,
        norm,
        out=np.zeros_like(centered),
        where=norm > 1e-12,
    )

    correlation = np.einsum("nif,njf->ijf", z, z)

    # Robust relative differences between simultaneous leads.
    a = v[:, :, None, :]
    b = v[:, None, :, :]

    contrast = np.median(
        np.abs(a - b) / (np.abs(a) + np.abs(b) + 0.01),
        axis=0,
    )

    diagonal = np.arange(12)

    correlation[diagonal, diagonal] = 0
    contrast[diagonal, diagonal] = 0

    result = np.concatenate([
        correlation.reshape(12, 24),
        contrast.reshape(12, 24),
    ], axis=1).astype(np.float32)

    require(result.shape == (12, 48), "Geometry dimensions")
    require(np.isfinite(result).all(), "Invalid geometry")

    return result


def permute(values, ecg_id):
    """Destroy cross-lead synchronization, preserving lead marginals."""

    v = np.asarray(values)

    rng = np.random.default_rng(
        np.random.SeedSequence([2201, int(ecg_id)])
    )

    result = np.empty_like(v)

    for lead in range(12):
        result[:, lead] = v[rng.permutation(len(v)), lead]

    np.testing.assert_array_equal(
        np.sort(result, axis=0),
        np.sort(v, axis=0),
    )

    return result


class GeometryHead(nn.Module):
    """Statement-query attention over twelve physical lead tokens."""

    def __init__(self):
        super().__init__()

        self.projection = nn.Linear(59, DIM)

        self.lead = nn.Parameter(
            torch.randn(12, DIM) * 0.02
        )

        layer = nn.TransformerEncoderLayer(
            d_model=DIM,
            nhead=4,
            dim_feedforward=64,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=2,
            enable_nested_tensor=False,
        )

        self.query = nn.Parameter(
            torch.randn(len(CODES), DIM) * 0.02
        )

        self.readout = nn.Parameter(
            torch.zeros(len(CODES), DIM)
        )

        self.bias = nn.Parameter(
            torch.zeros(len(CODES))
        )

    def forward(self, x):
        h = self.encoder(
            self.projection(x) + self.lead
        )

        attention = (
            torch.einsum("kd,bld->bkl", self.query, h)
            / DIM ** 0.5
        ).softmax(dim=-1)

        evidence = attention @ h

        return (evidence * self.readout).sum(-1) + self.bias


def ap_prepare(y, scores):
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]

    ends = np.r_[
        np.flatnonzero(ordered[1:] != ordered[:-1]),
        len(order) - 1,
    ]

    return order, y[order].astype(np.float64), ends


def weighted_ap(prepared, weights):
    order, y, ends = prepared

    w = weights[order]

    tp = np.cumsum(w * y)[ends]
    total = np.cumsum(w)[ends]

    if tp[-1] <= 0:
        return np.nan

    precision = np.divide(
        tp,
        total,
        out=np.zeros_like(tp),
        where=total > 0,
    )

    return np.sum(
        np.diff(np.r_[0.0, tp]) * precision
    ) / tp[-1]


def preflight():
    rng = np.random.default_rng(22)

    v = rng.uniform(0.01, 2.0, size=(12, 12, 2))

    g = geometry(v)

    np.testing.assert_allclose(
        g,
        geometry(v[::-1]),
        atol=1e-7,
        rtol=0,
    )

    require(
        not np.allclose(g, geometry(permute(v, 123))),
        "Permutation control ineffective",
    )

    head = GeometryHead().eval()

    with torch.inference_mode():
        result = head(torch.randn(8, 12, 59))

    torch.testing.assert_close(
        result,
        torch.zeros_like(result),
        atol=0,
        rtol=0,
    )

    for _ in range(100):
        y = rng.integers(0, 2, 80)
        score = rng.integers(0, 20, 80).astype(float)
        weights = rng.integers(1, 5, 80).astype(float)

        actual = weighted_ap(
            ap_prepare(y, score), weights
        )

        expected = average_precision_score(
            y, score, sample_weight=weights
        )

        np.testing.assert_allclose(
            actual, expected, atol=1e-12, rtol=0
        )

    print("PASS | Synchronized geometry equations")
    print("PASS | Exact lead-marginal preservation")
    print("PASS | Beat-order invariance")
    print("PASS | Zero-initialized diagnostic residual")
    print("PASS | 100 weighted tied-AP controls")


def train_head(features, offsets, target, train, seed):
    torch.manual_seed(seed)

    head = GeometryHead()

    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=1e-3,
        weight_decay=1e-3,
    )

    x = torch.from_numpy(features)
    base = torch.from_numpy(offsets.astype(np.float32))
    y = torch.from_numpy(target.astype(np.float32))

    positives = target[train].sum(axis=0)

    require((positives > 0).all(), "Absent training target")

    weight = torch.tensor(
        np.clip(
            np.sqrt((len(train) - positives) / positives),
            1, 10,
        ),
        dtype=torch.float32,
    )

    rng = np.random.default_rng(seed)

    for epoch in range(EPOCHS):
        head.train()

        ordering = rng.permutation(train)

        losses = []

        for start in range(0, len(ordering), BATCH):
            idx = ordering[start:start+BATCH]

            optimizer.zero_grad(set_to_none=True)

            shift = head(x[idx])

            loss = F.binary_cross_entropy_with_logits(
                base[idx] + shift,
                y[idx],
                pos_weight=weight,
            )

            loss = loss + 0.002 * shift.square().mean()

            require(torch.isfinite(loss).item(), "Nonfinite loss")

            loss.backward()

            nn.utils.clip_grad_norm_(
                head.parameters(), max_norm=5.0
            )

            optimizer.step()

            losses.append(float(loss.detach()))

        if (epoch + 1) % 4 == 0:
            print(
                f"epoch {epoch+1}/{EPOCHS} "
                f"loss {np.mean(losses):.6f}",
                flush=True,
            )

    return head.eval().requires_grad_(False)


@torch.inference_mode()
def predict(head, features, offsets, indices):
    result = []

    for start in range(0, len(indices), BATCH):
        idx = indices[start:start+BATCH]

        shift = head(
            torch.from_numpy(features[idx])
        ).numpy().astype(np.float64)

        result.append(
            expit(offsets[idx] + shift)
        )

    return np.concatenate(result)


def statistics(y, patient, scores):
    """Paired patient bootstrap with simultaneous AP contrasts."""

    prepared = [
        [
            ap_prepare(y[:, j], scores[a, :, j])
            for j in range(len(CODES))
        ]
        for a in range(len(ARMS))
    ]

    ones = np.ones(len(y))

    point = np.array([
        [
            weighted_ap(prepared[a][j], ones)
            for j in range(len(CODES))
        ]
        for a in range(len(ARMS))
    ])

    for a in range(len(ARMS)):
        for j in range(len(CODES)):
            np.testing.assert_allclose(
                point[a, j],
                average_precision_score(
                    y[:, j], scores[a, :, j]
                ),
                atol=1e-12,
                rtol=0,
            )

    contrasts = [
        (1, 0), (2, 0), (3, 0),
        (3, 1), (3, 2),
    ]

    names = [
        f"{ARMS[a]}-{ARMS[b]}"
        for a, b in contrasts
    ]

    observed = np.array([
        point[a].mean() - point[b].mean()
        for a, b in contrasts
    ])

    unique, inverse = np.unique(
        patient, return_inverse=True
    )

    n = len(unique)

    rng = np.random.default_rng(2202)

    draws = np.empty((DRAWS, len(contrasts)))

    accepted = 0
    rejected = 0

    while accepted < DRAWS:
        sampled = rng.integers(0, n, n)

        weights = np.bincount(
            sampled, minlength=n
        )[inverse].astype(np.float64)

        ap = np.array([
            [
                weighted_ap(prepared[a][j], weights)
                for j in range(len(CODES))
            ]
            for a in range(len(ARMS))
        ])

        if not np.isfinite(ap).all():
            rejected += 1
            require(rejected < DRAWS, "Excess rejected draws")
            continue

        macro = ap.mean(axis=1)

        draws[accepted] = [
            macro[a] - macro[b]
            for a, b in contrasts
        ]

        accepted += 1

        if accepted % 1000 == 0:
            print(f"Bootstrap {accepted}/{DRAWS}", flush=True)

    se = draws.std(axis=0, ddof=1)

    require((se > 0).all(), "Degenerate bootstrap")

    critical = np.quantile(
        np.max(
            np.abs((draws - observed) / se),
            axis=1,
        ),
        0.95,
    )

    lower = observed - critical * se
    upper = observed + critical * se

    table = pd.DataFrame({
        "contrast": names,
        "difference": observed,
        "lower": lower,
        "upper": upper,
        "outcome": np.where(
            lower > 0, "higher",
            np.where(upper < 0, "lower", "inconclusive"),
        ),
    })

    print("\n=== SIMULTANEOUS AP CONTRASTS ===")
    print(table.to_string(index=False))
    print("Critical value:", critical)
    print("Rejected draws:", rejected)

    return table, draws


def main():
    torch.set_num_threads(2)

    print("=== U22-A | CROSS-LEAD GEOMETRY ===")

    preflight()

    require(not OUT.exists(), "Output already exists")

    dependencies = [
        s.verify_file(s.OUT, "predictions.npz"),
        s.verify_file(c.OUT, "physiological_model.pt"),
        s.verify_file(c.OUT, "variability_heads.pt"),
        Path(c.QRS),
    ]

    hashes = {
        str(path): s.digest(path)
        for path in dependencies
    }

    old = s.read(dependencies[0])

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

    np.testing.assert_array_equal(
        ids[dev], old["ecg_id"]
    )

    np.testing.assert_array_equal(
        patient[dev], old["patient_id"]
    )

    np.testing.assert_array_equal(
        target[dev], old["target"][:, :71]
    )

    np.testing.assert_array_equal(
        eligible[dev], old["eligible"]
    )

    codes = native_codes.astype(str).tolist()

    cols = np.array([
        codes.index(code) for code in CODES
    ])

    y = target[:, cols]

    n = len(ids)

    summary = np.zeros((n, 12, 59), dtype=np.float32)

    summary[:, :, :11] = context[:, :132].reshape(
        n, 12, 11
    )

    real = summary.copy()
    shuffled = summary.copy()

    del sequence, neutral, context, valid

    physical = q["values_mV"]
    offsets = q["offsets"]

    require(
        physical.shape == (int(offsets[-1]), 12, 2),
        f"Unexpected physical dimensions: {physical.shape}",
    )

    print("Physical feature order:", q["features"])
    print("Physical archive:", physical.shape)

    cohort = np.concatenate([train, eligible_dev])

    print("\n=== PHYSICAL GEOMETRY CONSTRUCTION ===")

    for number, i in enumerate(cohort, 1):
        k = int(order[i])

        v = physical[offsets[k]:offsets[k+1]]

        real[i, :, 11:] = geometry(v)

        shuffled[i, :, 11:] = geometry(
            permute(v, ids[i])
        )

        if number % 4000 == 0:
            print(f"Geometry {number}/{len(cohort)}", flush=True)

    features = {
        "summary": summary,
        "permuted": shuffled,
        "real": real,
    }

    for name, x in features.items():
        require(
            np.isfinite(x[cohort]).all(),
            f"Invalid {name} features",
        )

        np.testing.assert_array_equal(
            x[:, :, :11], summary[:, :, :11]
        )

    print("PASS | Matched physical and permuted conditions")

    # Obtain the original physiological logits.
    # These four statements are unchanged by U20 and U21.
    prior = c.IntegratedTransformer(c.OUT)

    base = np.full(
        (len(SEEDS), n, len(CODES)),
        np.nan,
        dtype=np.float64,
    )

    print("\n=== FROZEN PHYSIOLOGICAL LOGIT REPLAY ===")

    for start in range(0, len(cohort), 24):
        selected = cohort[start:start+24]

        records = []

        for i in selected:
            row = frame.iloc[i]

            path = Path(row.archive)

            require(
                s.digest(path) == row.sha256,
                f"Tensor hash mismatch: {path}",
            )

            k = int(order[i])

            peaks = q["qrs_samples"][
                offsets[k]:offsets[k+1]
            ]

            records.append(
                c.read_record(path, int(ids[i]), peaks)
            )

        with torch.inference_mode():
            output = prior.base(records)

        logits = (
            output["native_logits"].astype(np.float64)
            + output["corrections"].astype(np.float64)
        )

        base[:, selected, :] = logits[:, :, cols]

        stop = min(start + 24, len(cohort))

        if stop % 1200 == 0 or stop == len(cohort):
            print(f"Replayed {stop}/{len(cohort)}", flush=True)

    dev_lookup = {
        int(i): j for j, i in enumerate(dev)
    }

    positions = np.array([
        dev_lookup[int(i)] for i in eligible_dev
    ])

    old_members = old["member_probabilities"]

    np.testing.assert_allclose(
        expit(base[:, eligible_dev]),
        old_members[:, positions][:, :, cols],
        atol=3e-6,
        rtol=0,
    )

    print("PASS | Original U21 target scores reproduced")

    del prior

    members = np.repeat(
        old_members[None], len(ARMS), axis=0
    )

    probabilities = np.repeat(
        old["probabilities"][None], len(ARMS), axis=0
    )

    states = {}

    print("\n=== MATCHED GEOMETRY HEAD TRAINING ===")

    print(
        "Parameters:",
        sum(p.numel() for p in GeometryHead().parameters()),
    )

    for seed_index, seed in enumerate(SEEDS):
        states[seed] = {}

        for arm_index, name in enumerate(ARMS[1:], 1):
            print(f"\nSEED {seed} | {name}", flush=True)

            head = train_head(
                features[name],
                base[seed_index],
                y,
                train,
                seed,
            )

            predicted = predict(
                head,
                features[name],
                base[seed_index],
                eligible_dev,
            )

            members[arm_index, seed_index][
                np.ix_(positions, cols)
            ] = predicted

            states[seed][name] = {
                key: value.detach().cpu()
                for key, value in head.state_dict().items()
            }

    for a in range(1, len(ARMS)):
        probabilities[a][np.ix_(positions, cols)] = (
            members[a][:, positions][:, :, cols].mean(axis=0)
        )

    other = np.setdiff1d(np.arange(92), cols)

    for a in range(len(ARMS)):
        np.testing.assert_array_equal(
            probabilities[a][:, other],
            old["probabilities"][:, other],
        )

        np.testing.assert_array_equal(
            probabilities[a][~old["eligible"]],
            old["probabilities"][~old["eligible"]],
        )

        s.hierarchy(probabilities[a], old["codes"].tolist())

    print("PASS | Other 88 statement outputs unchanged")

    yd = y[dev]
    scores = probabilities[:, :, cols]

    records = []

    for a, name in enumerate(ARMS):
        for j, code in enumerate(CODES):
            records.append({
                "arm": name,
                "statement": code,
                "positive": int(yd[:, j].sum()),
                "AUROC": roc_auc_score(
                    yd[:, j], scores[a, :, j]
                ),
                "AP": average_precision_score(
                    yd[:, j], scores[a, :, j]
                ),
            })

    table = pd.DataFrame(records)

    print("\n=== STATEMENT PERFORMANCE ===")
    print(table.to_string(index=False))

    print("\n=== MACRO GEOMETRY PERFORMANCE ===")
    print(
        table.groupby("arm")[["AUROC", "AP"]]
        .mean().to_string()
    )

    print("\n=== PATIENT-CLUSTERED STATISTICS ===")

    intervals, draws = statistics(
        yd, patient[dev], scores
    )

    criteria = intervals[
        intervals["contrast"].isin([
            "real-baseline",
            "real-summary",
            "real-permuted",
        ])
    ]

    require(len(criteria) == 3, "Incomplete contrasts")

    print("\n=== INTEGRATION CRITERION ===")

    if (criteria["lower"] > 0).all():
        print("PASS | Incremental synchronized geometry")
        print("Proceed to U22 integration")
    else:
        print("INCONCLUSIVE | Incremental geometry not established")
        print("Preserve U21 as the integrated model")

    for path, expected in hashes.items():
        require(s.digest(path) == expected, f"Changed input: {path}")

    OUT.mkdir(parents=True, exist_ok=False)

    torch.save({
        "format": "tcg-cross-lead-geometry-v1",
        "codes": list(CODES),
        "seeds": list(SEEDS),
        "epochs": EPOCHS,
        "states": states,
        "base_sha256": hashes[str(dependencies[0])],
    }, OUT / "heads.pt")

    np.savez_compressed(
        OUT / "predictions.npz",
        ecg_id=old["ecg_id"],
        patient_id=old["patient_id"],
        codes=old["codes"],
        target=old["target"],
        eligible=old["eligible"],
        arms=np.array(ARMS),
        seeds=np.array(SEEDS),
        member_probabilities=members,
        probabilities=probabilities,
    )

    np.savez_compressed(
        OUT / "bootstrap.npz",
        draws=draws,
        contrasts=intervals["contrast"].to_numpy(dtype=str),
    )

    table.to_csv(OUT / "statement_metrics.csv", index=False)
    intervals.to_csv(OUT / "intervals.csv", index=False)

    manifest = {
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT, text=True,
        ).strip(),
        "source_sha256": s.digest(Path(__file__)),
        "inputs_sha256": hashes,
        "outputs_sha256": {
            path.name: s.digest(path)
            for path in OUT.iterdir()
        },
        "held_out_access": False,
    }

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print("PASS | Nine matched Transformer heads")
    print("PASS | Patient-disjoint evaluation")
    print("PASS | Original artifacts unchanged")
    print("PASS | No fold-9/10 evaluation")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
