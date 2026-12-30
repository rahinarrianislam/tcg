"""U10-B2/B3: patient bootstrap and matched downstream replication."""

import argparse
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

from experiments.representation import u10a2_unified as a
from experiments.representation import u10a34_analysis as s
from experiments.representation import u10b1_fusion as b
from reproducibility.provenance import run

ROOT = a.ROOT
RESULTS = ROOT / "results"

A2 = b.A2
A3 = b.A3
B1 = RESULTS / "u10b1_fusion_v1/20261229_020031_813045"

ARMS = (
    "morphology",
    "dual_original",
    "separate",
    "category_gate",
)

ALL = (
    "morphology",
    "dual_original",
    "separate",
    "static_gate",
    "dynamic_gate",
    "category_gate",
)

SEEDS = (43, 44, 45, 46)
METRICS = ("AUROC", "AP")
DRAWS = 5000
CHUNK = 32
BOOT_SEED = 20261230


def require(condition, message):
    if not condition:
        raise ValueError(message)


def archive_path(arm):
    directory = A2 if arm in ("morphology", "dual_original") else B1
    return directory / f"{arm}_development.npz"


def support(d):
    f = pd.read_csv(
        A3 / "inferential_support.csv",
        keep_default_na=False,
    ).set_index("code").loc[d["codes"]]

    selected = (
        f["included"].astype(str)
        .str.lower().isin(["true", "1"])
        .to_numpy()
    )

    require(selected.sum() == 35, "Supported statement count")

    for name, count in (
        ("diagnostic", 19),
        ("rhythm", 6),
        ("form", 12),
    ):
        require(
            (selected & d["groups"][name]).sum() == count,
            f"Unexpected support for {name}",
        )

    return selected


def load_scores(d, arms):
    dev = d["dev"]
    scores = {}

    original = pd.read_csv(
        B1 / "statement_metrics.csv",
        keep_default_na=False,
    )

    for arm in arms:
        path = archive_path(arm)

        with np.load(path, allow_pickle=False) as z:
            s.verify_statement_codes(path, z, d["codes"])

            np.testing.assert_array_equal(
                z["ecg_id"], d["ids"][dev]
            )
            np.testing.assert_array_equal(
                z["patient_id"], d["patient"][dev]
            )
            np.testing.assert_array_equal(
                z["target"], d["y"][dev]
            )

            logits = z["logits"].astype(np.float64)

        require(logits.shape == (2173, 71), arm)
        require(np.isfinite(logits).all(), arm)

        rows, _ = a.metrics(d, logits, arm)

        ref = (
            original[original.arm == arm]
            .set_index("code")
            .loc[d["codes"]]
        )

        np.testing.assert_allclose(
            rows[list(METRICS)].to_numpy(),
            ref[list(METRICS)].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-9,
        )

        scores[arm] = logits
        print("PASS | Original metrics reproduced", arm)

    return scores


def bootstrap(out):
    s.tests()

    d = a.load_data(False)
    d["codes"] = np.asarray(d["codes"], dtype=str)

    scores = load_scores(d, ALL)
    supported = support(d)
    index = np.flatnonzero(supported)

    dev = d["dev"]
    y = d["y"][dev].astype(float)
    patients = d["patient"][dev]

    unique, inverse = np.unique(
        patients, return_inverse=True
    )

    require(len(unique) == 1881, "Patient count")

    groups = list(d["groups"])
    membership = np.array([
        d["groups"][g][index] for g in groups
    ], dtype=float)

    sizes = membership.sum(1)
    membership /= sizes[:, None]

    diagonal = d["groups"]["diagnostic"][index]

    references = [
        "morphology",
        "dual_original",
        "separate",
        "static_gate",
        "dynamic_gate",
        "category_route",
    ]

    def calculate(w):
        values = np.empty(
            (len(w), len(ALL), len(index), 2),
            dtype=np.float64,
        )

        for j, code_index in enumerate(index):
            target = y[:, code_index]

            for k, arm in enumerate(ALL):
                values[:, k, j, :] = s.metric(
                    target,
                    scores[arm][:, code_index],
                    w,
                )

        morphology = values[:, ALL.index("morphology")]
        original = values[:, ALL.index("dual_original")]

        routed = np.where(
            diagonal[None, :, None],
            morphology,
            original,
        )

        candidate = values[:, ALL.index("category_gate")]

        ref_values = np.stack([
            routed if ref == "category_route"
            else values[:, ALL.index(ref)]
            for ref in references
        ], axis=1)

        candidate_macro = np.einsum(
            "bjk,gj->bgk", candidate, membership
        )

        reference_macro = np.einsum(
            "brjk,gj->brgk", ref_values, membership
        )

        return candidate_macro[:, None] - reference_macro

    point = calculate(np.ones((1, len(y))))[0]

    np.testing.assert_allclose(
        point[
            references.index("dual_original"),
            groups.index("all"),
        ],
        [0.004642, 0.014096],
        atol=2e-6,
    )

    print("PASS | Original supported macro differences")
    print("Patients:", len(unique))
    print("Draws:", DRAWS)

    draws = np.empty((DRAWS,) + point.shape)
    rng = np.random.default_rng(BOOT_SEED)
    start = time.monotonic()

    for first in range(0, DRAWS, CHUNK):
        n = min(CHUNK, DRAWS-first)

        sampled = rng.integers(
            len(unique), size=(n, len(unique))
        )

        counts = np.stack([
            np.bincount(row, minlength=len(unique))
            for row in sampled
        ])

        w = counts[:, inverse].astype(np.float64)
        draws[first:first+n] = calculate(w)

        done = first+n

        if first == 0 or done % 320 == 0 or done == DRAWS:
            elapsed = time.monotonic()-start
            eta = elapsed/done*(DRAWS-done)

            print(
                f"Bootstrap {done}/{DRAWS} | "
                f"ETA {eta/60:.1f} min",
                flush=True,
            )

    require(np.isfinite(draws).all(), "Nonfinite bootstrap")

    se = draws.std(axis=0, ddof=1)
    valid = se > 1e-14

    require(valid.any(), "No variable contrasts")

    standardized = np.abs(
        (draws[:, valid] - point[valid]) / se[valid]
    )

    critical = np.quantile(
        standardized.max(axis=1),
        .95,
        method="higher",
    )

    rows = []

    for i, ref in enumerate(references):
        for j, group in enumerate(groups):
            for k, metric in enumerate(METRICS):
                delta = point[i, j, k]

                if valid[i, j, k]:
                    lo = delta-critical*se[i, j, k]
                    hi = delta+critical*se[i, j, k]

                    direction = (
                        "higher" if lo > 0
                        else "lower" if hi < 0
                        else "unclear"
                    )
                else:
                    lo, hi = np.nan, np.nan
                    direction = "degenerate"

                rows.append(dict(
                    candidate="category_gate",
                    reference=ref,
                    group=group,
                    statements=int(sizes[j]),
                    metric=metric,
                    difference=delta,
                    adjusted_lower=lo,
                    adjusted_upper=hi,
                    direction=direction,
                ))

    result = pd.DataFrame(rows)

    result.to_csv(out / "paired.csv", index=False)

    np.savez_compressed(
        out / "bootstrap.npz",
        draws=draws,
        point=point,
        critical=critical,
        references=np.asarray(references, dtype=str),
        groups=np.asarray(groups, dtype=str),
        metrics=np.asarray(METRICS, dtype=str),
        codes=np.asarray(d["codes"][index], dtype=str),
    )

    print("\n=== U10-B2 | OVERALL CONTRASTS ===")

    print(
        result[result.group == "all"]
        .round(6).to_string(index=False)
    )

    print("\n=== DIAGNOSTIC AND RHYTHM CONTRASTS ===")

    print(
        result[
            result.group.isin(["diagnostic", "rhythm"])
            & result.reference.isin([
                "morphology", "dual_original", "separate",
                "category_route",
            ])
        ].round(6).to_string(index=False)
    )

    print("Simultaneous critical value:", critical)
    print("Nondegenerate contrasts:", int(valid.sum()))
    print("PASS | Patient-clustered paired analysis")
    print("PASS | Original scores unchanged")


def model_for(arm, diagnostic):
    if arm in ("morphology", "dual_original"):
        return a.architecture()()

    return b.architecture()(arm, diagnostic)


def forward(model, arm, m, t, pad):
    if arm in ("morphology", "dual_original"):
        return model(m, t, pad, arm)

    return model(m, t, pad)


def train_one(
    d, temporal, device, arm, seed, out,
    *, encoder_seed=42, morphology_hash=None
):
    import torch
    from torch import nn

    torch.manual_seed(seed)

    model = model_for(arm, d["groups"]["diagnostic"])

    # Check equality of all shared parameters within each seed.
    torch.manual_seed(seed)
    reference = a.architecture()().state_dict()

    state = model.state_dict()

    for name, value in reference.items():
        require(
            torch.equal(value, state[name]),
            f"Common initialization mismatch: {name}",
        )

    model = model.to(device)

    torch.manual_seed(seed+2000)

    if device.type == "mps":
        torch.mps.manual_seed(seed+2000)

    rng = np.random.default_rng(seed+1000)

    train = d["train"]
    dev = d["dev"]

    positive = d["y"][train].sum(0)
    weights = np.clip(
        (len(train)-positive)/positive, 1, 25
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.as_tensor(
            weights, dtype=torch.float32, device=device
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-4,
        weight_decay=.01,
    )

    history = []

    for epoch in range(1, a.EPOCHS+1):
        model.train()
        order = rng.permutation(train)
        total = 0.
        start = time.monotonic()

        for k in range(0, len(order), a.BATCH):
            idx = order[k:k+a.BATCH]
            m, t, pad = a.batch(d, temporal, idx, device)
            target = torch.from_numpy(d["y"][idx]).to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = forward(model, arm, m, t, pad)
            loss = criterion(logits, target)

            require(
                torch.isfinite(loss).item(),
                "Nonfinite loss",
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                1.,
                error_if_nonfinite=True,
            )

            optimizer.step()
            total += loss.item()*len(idx)

        elapsed = time.monotonic()-start

        history.append(dict(
            seed=seed,
            arm=arm,
            epoch=epoch,
            loss=total/len(train),
            seconds=elapsed,
        ))

        print(
            f"{seed} {arm} epoch={epoch}/{a.EPOCHS} "
            f"loss={total/len(train):.6f} "
            f"seconds={elapsed:.1f}",
            flush=True,
        )

    model.eval()
    predictions = []

    with torch.no_grad():
        for k in range(0, len(dev), a.BATCH):
            idx = dev[k:k+a.BATCH]
            m, t, pad = a.batch(d, temporal, idx, device)

            predictions.append(
                forward(model, arm, m, t, pad)
                .cpu().numpy()
            )

    z = np.concatenate(predictions)

    require(z.shape == (2173, 71), "Output shape")
    require(np.isfinite(z).all(), "Nonfinite predictions")

    checkpoint = out / f"{arm}_seed{seed}.pt"

    torch.save({
        "state_dict": {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
        },
        "arm": str(arm),
        "seed": int(seed),
        "encoder_seed": int(encoder_seed),
        "codes": [str(c) for c in d["codes"]],
        "positive_weight": [float(x) for x in weights],
        "morphology_sha256": str(a.MORPH_HASH if morphology_hash is None else morphology_hash),
        "timing_sha256": str(a.TIMING_HASH),
    }, checkpoint)

    # New checkpoints must support restricted restoration.
    restored = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    replay = model_for(arm, d["groups"]["diagnostic"])
    replay.load_state_dict(
        restored["state_dict"], strict=True
    )

    replay = replay.to(device)
    replay.eval()

    idx = dev[:32]
    m, t, pad = a.batch(d, temporal, idx, device)

    with torch.no_grad():
        check = forward(
            replay, arm, m, t, pad
        ).cpu().numpy()

    # Recompute with identical batch dimensions.
    with torch.no_grad():
        expected = forward(
            model, arm, m, t, pad
        ).cpu().numpy()

    np.testing.assert_allclose(
        check, expected, atol=2e-5, rtol=2e-5
    )

    path = out / f"{arm}_seed{seed}.npz"

    np.savez_compressed(
        path,
        ecg_id=d["ids"][dev],
        patient_id=d["patient"][dev],
        codes=np.asarray(d["codes"], dtype=str),
        target=d["y"][dev],
        logits=z,
    )

    with np.load(path, allow_pickle=False) as archive:
        for key in archive.files:
            require(
                not archive[key].dtype.hasobject,
                f"Object array: {key}",
            )

        np.testing.assert_array_equal(archive["logits"], z)

    print("PASS | Restricted checkpoint replay", seed, arm)
    print("SAVED |", arm, seed, flush=True)

    del model, optimizer, replay

    if device.type == "mps":
        torch.mps.empty_cache()

    return z.astype(np.float64), history


def replication(out):
    import torch

    b.checks()

    d = a.load_data(True)
    d["codes"] = np.asarray(d["codes"], dtype=str)

    selected = support(d)
    temporal = a.conditioned(d, "dual_original")

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("=== U10-B3 | MATCHED REPLICATION ===")
    print("Device:", device)
    print("Training seeds:", SEEDS)
    print("Frozen encoder seed: 42")

    scores42 = load_scores(d, ARMS)

    scores = {
        arm: [scores42[arm]]
        for arm in ARMS
    }

    history = []
    summaries = []
    statements = []

    def record(arm, seed, logits):
        rows, _ = a.metrics(d, logits, arm)
        summary = b.summarize(rows, d, selected)

        rows["seed"] = str(seed)
        summary["seed"] = str(seed)

        statements.append(rows)
        summaries.append(summary)

    for arm in ARMS:
        record(arm, 42, scores42[arm])

    for seed in SEEDS:
        for arm in ARMS:
            print(f"\n=== {seed} | {arm} ===")

            z, hist = train_one(
                d, temporal, device, arm, seed, out
            )

            history.extend(hist)
            scores[arm].append(z)

            record(arm, seed, z)

            pd.DataFrame(history).to_csv(
                out / "training.csv", index=False
            )

            pd.concat(summaries, ignore_index=True).to_csv(
                out / "macro.csv", index=False
            )

            pd.concat(statements, ignore_index=True).to_csv(
                out / "statement_metrics.csv", index=False
            )

    for arm in ARMS:
        values = np.stack(scores[arm])

        require(
            values.shape == (5, 2173, 71),
            "Seed stack",
        )

        for name, ensemble in (
            ("replication4", values[1:].mean(0)),
            ("ensemble5", values.mean(0)),
        ):
            record(arm, name, ensemble)

            np.savez_compressed(
                out / f"{arm}_{name}.npz",
                ecg_id=d["ids"][d["dev"]],
                patient_id=d["patient"][d["dev"]],
                codes=np.asarray(d["codes"], dtype=str),
                target=d["y"][d["dev"]],
                logits=ensemble,
            )

    macro = pd.concat(summaries, ignore_index=True)
    statement = pd.concat(statements, ignore_index=True)

    macro.to_csv(out / "macro.csv", index=False)
    statement.to_csv(out / "statement_metrics.csv", index=False)

    require(
        len(statement) == 4*7*71,
        "Incomplete statement metrics",
    )

    print("\n=== PER-SEED SUPPORTED RESULTS ===")

    supported = macro[
        (macro.cohort == "supported35")
        & (macro.group == "all")
    ]

    for metric in METRICS:
        print("\n", metric)
        print(
            supported.pivot(
                index="seed",
                columns="arm",
                values=metric,
            ).round(6).to_string()
        )

    print("\n=== FOUR NEW SEEDS | ENSEMBLE ===")
    print(
        macro[macro.seed == "replication4"]
        .round(6).to_string(index=False)
    )

    print("\n=== FIVE-SEED ENSEMBLE ===")
    print(
        macro[macro.seed == "ensemble5"]
        .round(6).to_string(index=False)
    )

    print("\n=== MATCHED INITIALIZATION DIFFERENCES ===")

    fresh = macro[
        macro.seed.isin([str(seed) for seed in SEEDS])
        & (macro.cohort == "supported35")
    ]

    differences = []

    for group in d["groups"]:
        for metric in METRICS:
            table = fresh[fresh.group == group].pivot(
                index="seed",
                columns="arm",
                values=metric,
            )

            for ref in (
                "morphology",
                "dual_original",
                "separate",
            ):
                delta = table.category_gate - table[ref]

                differences.append(dict(
                    group=group,
                    metric=metric,
                    reference=ref,
                    mean_delta=delta.mean(),
                    min_delta=delta.min(),
                    max_delta=delta.max(),
                    wins=int((delta > 0).sum()),
                    seeds=len(delta),
                ))

    result = pd.DataFrame(differences)

    result.to_csv(out / "seed_differences.csv", index=False)

    print(result.round(6).to_string(index=False))

    focus = [
        "1AVB", "IVCD", "LVH", "LAO/LAE", "RAO/RAE",
        "RVH", "CRBBB", "CLBBB", "ALMI", "ASMI",
        "AFIB", "AFLT", "PACE", "PVC", "PAC",
        "SBRAD", "SARRH", "STACH",
    ]

    print("\n=== FIVE-SEED STATEMENT AP ===")

    print(
        statement[
            (statement.seed == "ensemble5")
            & statement.code.isin(focus)
        ].pivot(
            index="code",
            columns="arm",
            values="AP",
        ).round(5).to_string()
    )

    print("PASS | Sixteen new trained models")
    print("PASS | Four independent downstream replication seeds")
    print("PASS | Original frozen SSL-42 embeddings")
    print("PASS | No fold-9/10 or external evaluation")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=["check", "bootstrap", "replication"],
        required=True,
    )

    parser.add_argument("--out", type=type(ROOT))
    args = parser.parse_args()

    if args.stage == "check":
        s.tests()
        b.checks()

        d = a.load_data(False)
        d["codes"] = np.asarray(d["codes"], dtype=str)

        support(d)
        load_scores(d, ALL)

        print("PASS | U10-B2/B3 preflight")
        return

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=False)

        if args.stage == "bootstrap":
            bootstrap(args.out)
        else:
            replication(args.out)

        print("DONE |", args.out)
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    name = (
        "u10b2_paired_v1"
        if args.stage == "bootstrap"
        else "u10b3_replication_v1"
    )

    out = RESULTS / name / stamp

    arms = ALL if args.stage == "bootstrap" else ARMS

    inputs = [
        *a.inputs(),
        ROOT / "experiments/representation/protocols/U10B23.md",
        ROOT / "experiments/representation/protocols/U10B1-results.md",
        ROOT / "experiments/representation/u10a2_unified.py",
        ROOT / "experiments/representation/u10a34_analysis.py",
        ROOT / "experiments/representation/u10b1_fusion.py",
        A3 / "inferential_support.csv",
        B1 / "statement_metrics.csv",
        *[archive_path(arm) for arm in arms],
    ]

    print("RUN:", out, flush=True)

    record = run(
        ROOT,
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u10b23_replication",
            "--stage", args.stage,
            "--out", str(out),
        ],
        inputs=inputs,
        outputs=[out],
        manifest_dir=RESULTS / "_provenance" / name,
        seeds=(
            [BOOT_SEED]
            if args.stage == "bootstrap"
            else list(SEEDS)
        ),
    )

    require(record["status"] == "completed", record["status"])


if __name__ == "__main__":
    main()
