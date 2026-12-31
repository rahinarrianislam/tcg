"""Controlled PVC-specific integration of beat morphology variability."""

import json
import subprocess
import tempfile
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.special import expit

from experiments.unified_transformer import physiological_inference as model
from experiments.unified_transformer import verify_physiological_inference as v
from experiments.unified_transformer import physiological_benchmark as bench

ROOT = v.ROOT
RUNS = Path.home() / "tcg-runs"

BASE = ROOT / "results/physiological_transformer/v1"
BENCHMARK = ROOT / "results/physiological_benchmark/v1"

MORPH = RUNS / "u16d34-u17a.4jQvsg/beat_morphology.npz"

REGISTRY = ROOT / (
    "results/u8d_inventory_v1/"
    "20261229_010507_230280/registry.csv"
)

TIMING = ROOT / (
    "results/u9b_timing_v1/"
    "20261229_011822_773824/timing_features.npz"
)

TARGET = ROOT / (
    "results/u8a_native_targets_v1/"
    "20261228_234455_074124/targets"
)

OUT = ROOT / "results/beat_variability_transformer/v1"

SEEDS = (44, 45, 46)
ARMS = ("baseline", "median", "permuted", "real")

FEATURES = (
    "median",
    "IQR",
    "MAD",
    "maximum_deviation",
    "successive_change",
)

COMPARATORS = (
    "GE_features",
    "Glasgow_features",
    "ECGDeli_features",
)

EPOCHS = 24
BATCH = 192
DRAWS = 10000


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path, hashes):
    hashes[path] = v.digest(path)
    return v.read(path)


class VariabilityHead(nn.Module):
    """Lead-aware Transformer residual for PVC evidence."""

    def __init__(self):
        super().__init__()

        self.input = nn.Linear(11, 32)

        self.lead = nn.Parameter(
            torch.randn(12, 32) * .05
        )

        self.block = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            dim_feedforward=64,
            dropout=.10,
            batch_first=True,
            norm_first=True,
        )

        self.query = nn.Parameter(
            torch.randn(1, 1, 32) * .05
        )

        self.attention = nn.MultiheadAttention(
            32, 4, batch_first=True
        )

        self.output = nn.Sequential(
            nn.LayerNorm(32),
            nn.Linear(32, 1),
        )

        # Initial residual is exactly zero.
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, x):
        h = self.block(self.input(x) + self.lead)

        q = self.query.expand(len(x), -1, -1)

        a, _ = self.attention(
            q, h, h, need_weights=False
        )

        return self.output(a[:, 0]).squeeze(-1)


def donor_permutation(patient, idx, seed):
    """Construct an exact within-split, patient-disjoint bijection."""

    rng = np.random.default_rng(seed)

    _, p, counts = np.unique(
        patient[idx],
        return_inverse=True,
        return_counts=True,
    )

    require(
        2 * counts.max() <= len(idx),
        "Cannot construct patient-disjoint donors",
    )

    key = rng.permutation(len(counts))[p]

    order = idx[np.argsort(key, kind="stable")]

    shift = rng.integers(
        counts.max(),
        len(idx) - counts.max() + 1,
    )

    donor = np.arange(len(patient))
    donor[order] = np.roll(order, shift)

    np.testing.assert_array_equal(
        np.sort(donor[idx]), np.sort(idx)
    )

    require(
        (patient[idx] != patient[donor[idx]]).all(),
        "Donor patient overlap",
    )

    return donor


def controlled_inputs(x, patient, train, dev, seed):
    median = x.copy()

    # Remove standardized variability channels.
    # Median morphology and count remain identical.
    median[:, :, 2:10] = 0

    donor = donor_permutation(patient, train, seed)
    development_donor = donor_permutation(
        patient, dev, seed + 10000
    )

    donor[dev] = development_donor[dev]

    permuted = x.copy()

    permuted[:, :, 2:10] = x[
        donor, :, 2:10
    ]

    for value in (median, permuted):
        np.testing.assert_array_equal(
            value[:, :, :2], x[:, :, :2]
        )

        np.testing.assert_array_equal(
            value[:, :, 10:], x[:, :, 10:]
        )

    return {
        "median": median,
        "permuted": permuted,
        "real": x,
    }, donor


def selftest():
    rng = np.random.default_rng(20)

    x = rng.normal(
        size=(64, 12, 11)
    ).astype(np.float32)

    patient = np.repeat(np.arange(32), 2)

    train = np.arange(48)
    dev = np.arange(48, 64)

    arms, donor = controlled_inputs(
        x, patient, train, dev, 44
    )

    require(
        (patient != patient[donor]).all(),
        "Permutation control",
    )

    require(
        not arms["median"][:, :, 2:10].any(),
        "Median control",
    )

    net = VariabilityHead().eval()

    with torch.inference_mode():
        output = net(torch.from_numpy(x))

    require(
        output.shape == (64,)
        and torch.count_nonzero(output).item() == 0,
        "Zero-initialized residual",
    )

    print("PASS | Patient-disjoint permutation")
    print("PASS | Matched input controls")
    print("PASS | Zero-initialized Transformer residual")


def prepare(hashes):
    hashes[REGISTRY] = v.digest(REGISTRY)

    frame = pd.read_csv(REGISTRY)

    require(
        pd.api.types.is_bool_dtype(frame.available),
        "Registry availability",
    )

    frame = frame.loc[
        frame.available
        & frame.strat_fold.between(1, 8)
    ].sort_values("ecg_id").reset_index(drop=True)

    ids = frame.ecg_id.to_numpy()
    patient = frame.patient_id.to_numpy()
    fold = frame.strat_fold.to_numpy()

    require(
        len(ids) == len(np.unique(ids)) == 17412,
        "Registry cohort",
    )

    train = np.flatnonzero(fold < 8)
    dev = np.flatnonzero(fold == 8)

    require(
        (len(train), len(dev)) == (15239, 2173),
        "Train/development counts",
    )

    require(
        not np.intersect1d(
            patient[train], patient[dev]
        ).size,
        "Patient leakage",
    )

    archive = read(MORPH, hashes)

    order = v.align(archive["ecg_id"], ids)

    for key, expected in (
        ("patient_id", patient),
        ("fold", fold),
    ):
        np.testing.assert_array_equal(
            archive[key][order], expected
        )

    counts = archive["counts"][order]
    eligible = archive["eligible"][order].astype(bool)

    np.testing.assert_array_equal(
        eligible, counts >= 4
    )

    np.testing.assert_array_equal(
        counts, frame.beats.to_numpy()
    )

    tr = train[eligible[train]]
    de = dev[eligible[dev]]

    require(
        (len(tr), len(de)) == (15218, 2166),
        "Historical U17 morphology cohort",
    )

    channels = []

    for name in FEATURES:
        z = archive[name][order]

        require(
            z.shape == (17412, 12, 2),
            f"Morphology dimensions: {name}",
        )

        require(
            np.isfinite(z[eligible]).all(),
            f"Invalid eligible morphology: {name}",
        )

        channels.append(z)

    raw = np.concatenate(channels, axis=-1)

    # Preserve physical magnitudes while limiting extreme
    # amplitude effects before training-only normalization.
    raw = np.arcsinh(raw / .1)

    count_channel = np.broadcast_to(
        np.log(counts)[:, None, None],
        (len(ids), 12, 1),
    )

    raw = np.concatenate(
        [raw, count_channel], axis=-1
    )

    center = np.median(raw[tr], axis=0)

    scale = (
        np.quantile(raw[tr], .75, axis=0)
        - np.quantile(raw[tr], .25, axis=0)
    )

    scale = np.where(
        scale > 1e-8,
        scale,
        np.std(raw[tr], axis=0),
    )

    scale = np.where(scale > 1e-8, scale, 1.)

    x = np.zeros(raw.shape, dtype=np.float32)

    x[eligible] = np.clip(
        (raw[eligible] - center) / scale,
        -10, 10,
    ).astype(np.float32)

    require(np.isfinite(x).all(), "Normalization")

    y = np.zeros((len(ids), 71), dtype=bool)
    codes = None

    for split, ix in (
        ("train", train),
        ("development", dev),
    ):
        z = read(
            TARGET / f"{split}_targets.npz",
            hashes,
        )

        j = v.align(z["ecg_id"], ids[ix])

        np.testing.assert_array_equal(
            z["patient_id"][j], patient[ix]
        )

        np.testing.assert_array_equal(
            z["fold"][j], fold[ix]
        )

        require(
            z["eligible"][j].all(),
            "Native target eligibility",
        )

        names = z["codes"].astype(str)

        if codes is None:
            codes = names

        np.testing.assert_array_equal(
            codes, names
        )

        require(
            np.isin(z["target"][j], [0, 1]).all(),
            "Nonbinary target",
        )

        y[ix] = z["target"][j].astype(bool)

    require(
        y[train].sum() == 42735
        and y[dev].sum() == 6086,
        "Native target reproduction",
    )

    print("PASS | U17 morphology archive and U19 cohort")
    print("PASS | Native targets and patient isolation")
    print("PASS | Training-only normalization")
    print("Training:", len(train))
    print("Development:", len(dev))
    print("Morphology-eligible training:", len(tr))
    print("Morphology-eligible development:", len(de))
    print("Development patients:", len(np.unique(patient[de])))

    return (
        frame, ids, patient, fold, train, dev,
        tr, de, eligible, codes, y,
        x, center, scale,
    )


def replay_base(frame, ids, patient, fold, codes, hashes):
    path = BASE / "model.pt"
    proof = BASE / "verification.json"

    hashes[path] = v.digest(path)
    hashes[proof] = v.digest(proof)

    require(
        json.loads(proof.read_text())["model_sha256"]
        == hashes[path],
        "U19 model bundle hash",
    )

    engine = model.PhysiologicalEnsemble.from_checkpoint(
        path
    )

    expanded_codes = np.asarray(engine.codes, dtype=str)

    require(
        len(expanded_codes) == 92,
        "Expanded vocabulary",
    )

    np.testing.assert_array_equal(
        expanded_codes[:71], codes
    )

    pvc = list(codes).index("PVC")

    # PVC is not a parent of an additional infarction stage.
    require(
        not any(
            c.rsplit("_", 1)[0] == "PVC"
            for c in expanded_codes[71:]
        ),
        "Unexpected PVC hierarchy dependency",
    )

    timing = read(TIMING, hashes)

    require(
        hashes[TIMING]
        == "28a71ebe99db613d656093e357070296757acf084549f1d8ec4b0c3dafcfa5e1",
        "Timing source hash",
    )

    order = v.align(timing["ecg_id"], ids)

    np.testing.assert_array_equal(
        timing["patient_id"][order], patient
    )

    np.testing.assert_array_equal(
        timing["fold"][order], fold
    )

    offsets = timing["offsets"]

    require(
        int(offsets[-1]) == 197012,
        "Timing anchor inventory",
    )

    reader = getattr(model, "read_record", None)

    if reader is None:
        reader = getattr(v, "read_record", None)

    require(
        callable(reader),
        "Verified U19 tensor reader unavailable",
    )

    logits = np.empty((3, len(ids)), dtype=np.float64)
    probabilities = np.empty((len(ids), 92), dtype=np.float64)
    member_pvc = np.empty((3, len(ids)), dtype=np.float64)

    print("\n=== FROZEN U19 TRAIN/DEVELOPMENT REPLAY ===")

    with torch.inference_mode():
        for start in range(0, len(frame), 24):
            part = frame.iloc[start:start+24]
            records = []

            for row, j in zip(
                part.itertuples(index=False),
                order[start:start+len(part)],
            ):
                path = ROOT / Path(row.archive).expanduser()

                require(
                    v.digest(path) == row.sha256,
                    f"Tensor checksum: {row.ecg_id}",
                )

                a, b = offsets[j:j+2]

                require(
                    b-a == row.beats,
                    f"Beat count: {row.ecg_id}",
                )

                records.append(
                    reader(
                        path,
                        int(row.ecg_id),
                        timing["qrs_samples"][a:b],
                    )
                )

            result = engine(records)

            end = start + len(records)

            corrected = (
                np.asarray(
                    result["native_logits"],
                    dtype=np.float64,
                )
                + np.asarray(
                    result["corrections"],
                    dtype=np.float64,
                )
            )

            require(
                corrected.shape == (3, len(part), 71),
                "Member logit dimensions",
            )

            logits[:, start:end] = corrected[:, :, pvc]

            probabilities[start:end] = result["enhanced"]

            member_pvc[:, start:end] = (
                np.asarray(result["members"])[:, :, pvc]
            )

            if end % 1200 == 0 or end == len(ids):
                print(
                    f"Replayed {end}/{len(ids)} ECGs",
                    flush=True,
                )

    np.testing.assert_allclose(
        expit(logits), member_pvc,
        atol=2e-6, rtol=0,
    )

    np.testing.assert_allclose(
        member_pvc.mean(0),
        probabilities[:, pvc],
        atol=2e-6, rtol=0,
    )

    require(
        np.isfinite(logits).all()
        and np.isfinite(probabilities).all(),
        "Frozen inference outputs",
    )

    archived = read(
        BENCHMARK / "predictions.npz",
        hashes,
    )

    dev = np.flatnonzero(fold == 8)

    j = v.align(archived["ecg_id"], ids[dev])

    np.testing.assert_array_equal(
        archived["patient_id"][j],
        patient[dev],
    )

    np.testing.assert_array_equal(
        archived["codes"].astype(str),
        expanded_codes,
    )

    np.testing.assert_allclose(
        probabilities[dev],
        archived["probabilities"][j],
        atol=5e-6, rtol=0,
    )

    print("PASS | All historical U19 development scores")
    print("PASS | Frozen training-cohort PVC logits")

    return (
        expanded_codes,
        logits,
        probabilities,
        member_pvc,
        archived,
        j,
    )


def train_head(x, base, y, patient, train, dev, seed):
    torch.manual_seed(seed)

    net = VariabilityHead()

    opt = torch.optim.AdamW(
        net.parameters(),
        lr=1e-3,
        weight_decay=.01,
    )

    xx = torch.from_numpy(x[train])

    bb = torch.as_tensor(
        base[train], dtype=torch.float32
    )

    yy = torch.as_tensor(
        y[train], dtype=torch.float32
    )

    _, groups, counts = np.unique(
        patient[train],
        return_inverse=True,
        return_counts=True,
    )

    weight = 1. / counts[groups]

    ww = torch.as_tensor(
        weight / weight.mean(),
        dtype=torch.float32,
    )

    prevalence = float(
        (ww * yy).sum() / ww.sum()
    )

    require(
        0 < prevalence < 1,
        "PVC training support",
    )

    pos = torch.tensor(
        min(8., np.sqrt((1-prevalence)/prevalence)),
        dtype=torch.float32,
    )

    generator = torch.Generator().manual_seed(
        seed + 1000
    )

    for epoch in range(EPOCHS):
        net.train()
        total = 0.

        for j in torch.randperm(
            len(train), generator=generator
        ).split(BATCH):

            opt.zero_grad(set_to_none=True)

            delta = net(xx[j])

            bce = nn.functional.binary_cross_entropy_with_logits(
                bb[j] + delta,
                yy[j],
                reduction="none",
                pos_weight=pos,
            )

            loss = (
                (ww[j] * bce).mean()
                + .002 * delta.square().mean()
            )

            require(
                torch.isfinite(loss).item(),
                "Nonfinite training loss",
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                net.parameters(),
                1.,
                error_if_nonfinite=True,
            )

            opt.step()

            total += loss.item() * len(j)

        if (epoch+1) % 6 == 0:
            print(
                f"epoch {epoch+1}/{EPOCHS} "
                f"loss {total/len(train):.6f}",
                flush=True,
            )

    net.eval()

    with torch.inference_mode():
        dd = np.concatenate([
            net(torch.from_numpy(x[j])).numpy()
            for j in np.array_split(
                dev,
                max(1, (len(dev)+BATCH-1)//BATCH),
            )
        ])

    require(
        np.isfinite(dd).all(),
        "Nonfinite predictions",
    )

    restored = VariabilityHead().eval()
    restored.load_state_dict(net.state_dict(), strict=True)

    with torch.inference_mode():
        sample = torch.from_numpy(x[dev[:24]])

        torch.testing.assert_close(
            restored(sample),
            net(sample),
            rtol=0, atol=0,
        )

    return net.state_dict(), dd


def evaluate(
    scores, y, ids, patients, codes,
    eligible, support, out, hashes,
):
    pvc = list(codes).index("PVC")

    native = np.arange(92) < 71
    supported = np.r_[support, np.zeros(21, bool)]
    evaluable = y.any(0) & (~y).any(0)

    groups = {
        "supported35": supported,
        "native71": native,
        "additional12": ~native & evaluable,
        "evaluable83": evaluable,
    }

    rows = []
    statement_rows = []

    for arm, p in zip(ARMS, scores):
        metrics = bench.metrics(y, p)

        for name, mask in groups.items():
            auc, ap = metrics[mask].mean(0)
            rows.append((arm, name, auc, ap))

        for j, code in enumerate(codes):
            statement_rows.append((
                arm, code, int(y[:, j].sum()),
                metrics[j, 0], metrics[j, 1],
            ))

    macro = pd.DataFrame(
        rows,
        columns=["arm", "scope", "AUROC", "AP"],
    )

    macro.to_csv(out / "macro.csv", index=False)

    print("\n=== FULL DEVELOPMENT | MACRO PERFORMANCE ===")

    print(
        macro.pivot(
            index="arm",
            columns="scope",
            values=["AUROC", "AP"],
        ).round(6).to_string()
    )

    statements = pd.DataFrame(
        statement_rows,
        columns=[
            "arm", "code", "positive", "AUROC", "AP",
        ],
    )

    statements.to_csv(
        out / "statement_metrics.csv", index=False
    )

    print("\n=== FULL DEVELOPMENT | PVC ===")

    print(
        statements.loc[statements.code == "PVC"]
        .round(6).to_string(index=False)
    )

    common = read(
        BENCHMARK / "matched_predictions.npz",
        hashes,
    )

    order = v.align(ids, common["ecg_id"])

    np.testing.assert_array_equal(
        common["patient_id"], patients[order]
    )

    np.testing.assert_array_equal(
        common["codes"].astype(str), codes[:71]
    )

    np.testing.assert_array_equal(
        common["target"], y[order, :71]
    )

    keep = eligible[order]
    ix = order[keep]

    target = y[ix, pvc]

    require(
        len(ix) == 2165
        and len(np.unique(patients[ix])) == 1876
        and target.sum() == 112,
        "Historical matched PVC cohort",
    )

    systems = common["systems"].astype(str).tolist()

    values = {
        arm: scores[ARMS.index(arm), ix, pvc]
        for arm in ("real", "baseline", "median", "permuted")
    }

    for name in COMPARATORS:
        values[name] = common["probabilities"][
            systems.index(name), keep, pvc
        ]

    names = list(values)

    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
    )

    point = np.array([
        [
            roc_auc_score(target, values[name]),
            average_precision_score(target, values[name]),
        ]
        for name in names
    ])

    table = pd.DataFrame(
        point,
        index=names,
        columns=["AUROC", "AP"],
    )

    table.to_csv(out / "PVC_comparison.csv")

    print("\n=== MATCHED COMPETITIVE PVC BENCHMARK ===")
    print("ECGs:", len(ix))
    print("Patients:", len(np.unique(patients[ix])))
    print("PVC-positive ECGs:", int(target.sum()))
    print(table.sort_values("AP", ascending=False).round(6))

    _, patient = np.unique(
        patients[ix],
        return_inverse=True,
    )

    n = patient.max() + 1

    plans = [
        bench.plan(target, values[name], patient)
        for name in names
    ]

    exact = np.stack([
        bench.weighted(
            plan, np.ones((1, n), dtype=np.int16)
        )[0]
        for plan in plans
    ])

    np.testing.assert_allclose(
        exact, point, atol=1e-12, rtol=0
    )

    rng = np.random.default_rng(20270121)
    draws = []
    accepted = rejected = 0

    print("\n=== 10,000 PAIRED PATIENT BOOTSTRAP DRAWS ===")

    while accepted < DRAWS:
        w = bench.weights(
            rng, n, min(128, DRAWS-accepted)
        )

        result = np.stack([
            bench.weighted(plan, w)
            for plan in plans
        ], axis=1)

        valid = np.isfinite(result).all(axis=(1, 2))

        rejected += int((~valid).sum())
        result = result[valid]

        draws.append(
            result[:, :1] - result[:, 1:]
        )

        accepted += len(result)

        require(
            rejected < DRAWS,
            "Insufficient bootstrap support",
        )

        if accepted % 1024 == 0 or accepted == DRAWS:
            print(
                f"Bootstrap {accepted}/{DRAWS}",
                flush=True,
            )

    contrasts = [
        f"real-{name}" for name in names[1:]
    ]

    bench.intervals(
        point[:1] - point[1:],
        np.concatenate(draws),
        contrasts,
        ("AUROC", "AP"),
        out / "PVC_intervals",
    )

    np.savez_compressed(
        out / "matched_PVC_predictions.npz",
        ecg_id=ids[ix],
        patient_id=patients[ix],
        target=target,
        systems=np.asarray(names),
        probabilities=np.stack(list(values.values())),
    )

    ci = pd.read_csv(out / "PVC_intervals.csv")

    primary = ci.loc[
        (ci.metric == "AP")
        & ci.contrast.isin([
            "real-baseline",
            "real-median",
            "real-permuted",
        ])
    ]

    require(
        len(primary) == 3,
        "Primary contrast inventory",
    )

    promote = bool((primary.lower > 0).all())

    print("\n=== U20 INTEGRATION CRITERION ===")
    print(primary.round(6).to_string(index=False))

    print(
        "Proceed to U20-C integration"
        if promote
        else "Retain U19 as the primary architecture"
    )

    print("Rejected bootstrap draws:", rejected)

    return promote


def run(out, hashes):
    (
        frame, ids, patient, fold, train, dev,
        tr, de, eligible, codes, y,
        x, center, scale,
    ) = prepare(hashes)

    print("\n=== U20-A | BASE MODEL REPRODUCTION ===")

    (
        expanded_codes, logits, probabilities,
        member_pvc, archived, order,
    ) = replay_base(
        frame, ids, patient, fold, codes, hashes
    )

    target = archived["target"][order].astype(bool)

    np.testing.assert_array_equal(
        target[:, :71], y[dev]
    )

    support_key = (
        "supported_native"
        if "supported_native" in archived
        else "supported"
    )

    support = archived[support_key].astype(bool)[:71]

    require(
        support.shape == (71,) and support.sum() == 35,
        "Supported statement policy",
    )

    pvc = list(codes).index("PVC")

    print("PVC training positives:", int(y[tr, pvc].sum()))
    print("PVC development positives:", int(y[de, pvc].sum()))

    np.savez_compressed(
        out / "frozen_PVC_logits.npz",
        ecg_id=ids,
        patient_id=patient,
        fold=fold,
        target=y[:, pvc],
        eligible=eligible,
        seeds=np.asarray(SEEDS),
        logits=logits,
    )

    members = np.repeat(
        member_pvc[:, dev][None],
        len(ARMS),
        axis=0,
    )

    dev_index = v.align(ids[dev], ids[de])

    states = {}
    donors = []

    print("\n=== MATCHED TRANSFORMER RESIDUAL TRAINING ===")
    print("Trainable parameters:",
          sum(p.numel() for p in VariabilityHead().parameters()))

    for s, seed in enumerate(SEEDS):
        inputs, donor = controlled_inputs(
            x, patient, tr, de, seed
        )

        donors.append(ids[donor])
        states[seed] = {}

        for arm in ARMS[1:]:
            print(f"\nSEED {seed} | {arm}", flush=True)

            state, shift = train_head(
                inputs[arm],
                logits[s],
                y[:, pvc],
                patient,
                tr,
                de,
                seed,
            )

            states[seed][arm] = state

            members[
                ARMS.index(arm), s, dev_index
            ] = expit(logits[s, de] + shift.astype(float))

        print(f"PASS | Three matched heads, seed {seed}")

    scores = np.repeat(
        probabilities[dev][None],
        len(ARMS),
        axis=0,
    )

    for a in range(1, len(ARMS)):
        scores[a, dev_index, pvc] = (
            members[a][:, dev_index].mean(0)
        )

    untouched = np.arange(92) != pvc

    np.testing.assert_array_equal(
        scores[:, :, untouched],
        np.broadcast_to(
            scores[0:1, :, untouched],
            scores[:, :, untouched].shape,
        ),
    )

    excluded = ~eligible[dev]

    np.testing.assert_array_equal(
        scores[:, excluded],
        np.broadcast_to(
            scores[0:1, excluded],
            scores[:, excluded].shape,
        ),
    )

    require(
        np.isfinite(scores).all()
        and ((scores >= 0) & (scores <= 1)).all(),
        "Candidate probability integrity",
    )

    print("PASS | Other 91 outputs exactly unchanged")
    print("PASS | Ineligible recordings retain U19 scores")

    torch.save(
        {
            "format": "tcg-beat-variability-v1",
            "base_sha256": hashes[BASE / "model.pt"],
            "seeds": list(SEEDS),
            "codes": expanded_codes.tolist(),
            "statement": "PVC",
            "features": list(FEATURES),
            "minimum_beats": 4,
            "center": torch.from_numpy(center),
            "scale": torch.from_numpy(scale),
            "epochs": EPOCHS,
            "states": states,
        },
        out / "heads.pt",
    )

    np.savez_compressed(
        out / "predictions.npz",
        ecg_id=ids[dev],
        patient_id=patient[dev],
        codes=expanded_codes,
        target=target,
        supported_native=support,
        eligible=eligible[dev],
        seeds=np.asarray(SEEDS),
        arms=np.asarray(ARMS),
        member_PVC=members,
        probabilities=scores,
    )

    np.savez_compressed(
        out / "permutation_controls.npz",
        ecg_id=ids,
        patient_id=patient,
        fold=fold,
        eligible=eligible,
        seeds=np.asarray(SEEDS),
        donor_ecg_id=np.stack(donors),
    )

    print("\n=== U20-B | STATISTICAL EVALUATION ===")

    return evaluate(
        scores, target,
        ids[dev], patient[dev],
        expanded_codes, eligible[dev],
        support, out, hashes,
    )


def main():
    torch.set_num_threads(2)

    selftest()

    if "--selftest" in sys.argv:
        return

    require(
        not OUT.exists(),
        f"Existing results preserved: {OUT}",
    )

    hashes = {}

    for source in (
        __file__,
        model.__file__,
        v.__file__,
        bench.__file__,
    ):
        path = Path(source).resolve()
        hashes[path] = v.digest(path)

    OUT.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        dir=OUT.parent
    ) as temporary:

        work = Path(temporary) / "v1"
        work.mkdir()

        promote = run(work, hashes)

        require(
            all(
                v.digest(p) == sha
                for p, sha in hashes.items()
            ),
            "Original input artifact changed",
        )

        manifest = {
            "git": subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT,
                text=True,
            ).strip(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "seeds": list(SEEDS),
            "epochs": EPOCHS,
            "batch": BATCH,
            "bootstrap_draws": DRAWS,
            "primary_endpoint": "PVC AP",
            "primary_population":
                "Common development cohort with >=4 beats",
            "scope":
                "Exploratory fold-8 evaluation; "
                "PVC-specific residual; frozen U19 architecture",
            "U20C_recommended": promote,
            "input_sha256": {
                str(p): sha
                for p, sha in hashes.items()
            },
            "outputs": {
                p.name: v.digest(p)
                for p in work.iterdir()
                if p.is_file()
            },
        }

        (work / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )

        require(
            not OUT.exists(),
            "Output directory already exists",
        )

        work.rename(OUT)

    print("\nPASS | Nine matched Transformer heads")
    print("PASS | All 92 outputs preserved")
    print("PASS | Patient-clustered statistical evaluation")
    print("PASS | Original artifacts unchanged")
    print("PASS | No fold-9/10 waveform access")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
