"""U6-B: exact diagnosis-specific grouped feature attributions."""

import argparse
import math
import sys

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scipy.special import expit

from experiments.representation import u6a_native_queries as a
from reproducibility.provenance import run


SOURCE = Path(
    "results/u6a_native_queries_v1/"
    "20261228_203611_561511"
)

GROUPS = {
    "P_midpoint": [1, 4],
    "P_shape": [0, 2, 3, 5],
    "QRS": list(range(6, 24)),
    "T_pair": list(range(24, 33)),
    "baseline": [33],
    "waveform_summary": list(range(34, 40)),
}

MODELS = ["frozen_ssl", "parent_control", "native_query"]
REFERENCES = ["normalized_zero", "training_donor"]
SEED = 20261228
BATCH = 32
N = len(GROUPS)
FULL = (1 << N) - 1


def load_head(name):
    head = a.Queries().to(a.DEVICE)

    head.load_state_dict(torch.load(
        SOURCE / name,
        map_location="cpu",
        weights_only=True,
    ))

    return head.eval().requires_grad_(False)


def explain(values):
    # Exact Shapley weights over the complete coalition space.
    phi = np.zeros(
        (*values.shape[:2], *values.shape[3:], N),
        dtype=np.float64,
    )

    for j in range(N):
        bit = 1 << j

        for mask in range(1 << N):
            if mask & bit:
                continue

            k = mask.bit_count()

            weight = 1 / (
                N * math.comb(N - 1, k)
            )

            phi[..., j] += weight * (
                values[:, :, mask | bit].astype(float)
                - values[:, :, mask].astype(float)
            )

    np.testing.assert_allclose(
        phi.sum(-1),
        values[:, :, FULL].astype(float)
        - values[:, :, 0].astype(float),
        atol=1e-9, rtol=0,
    )

    return phi


def experiment(out):
    assert sorted(
        k for group in GROUPS.values() for k in group
    ) == list(range(40))

    cohort, folds = a.ssl.x.ml.load_cohort()
    y, eligible = a.ssl.x.ml.load_targets(cohort, folds)

    ids = cohort.ecg_id.to_numpy()
    patients = cohort.patient_id.to_numpy()
    folds = np.asarray(folds)
    y = np.asarray(y)
    eligible = np.asarray(eligible, dtype=bool)

    with np.load(
        SOURCE / "development_predictions.npz",
        allow_pickle=False,
    ) as z:
        record = {key: z[key] for key in z.files}

    assert list(record["codes"]) == a.CODES

    lookup = {int(eid): i for i, eid in enumerate(ids)}
    test = np.array([
        lookup[int(eid)] for eid in record["ecg_id"]
    ])

    assert len(test) == 2129
    assert np.all(folds[test] == 8)

    np.testing.assert_array_equal(
        patients[test], record["patient_id"]
    )

    positive = np.any(
        (record["actual"] == 1) & record["eligible"],
        axis=1,
    )

    shared_negative = (
        eligible[test, 0] & eligible[test, 1]
        & (y[test, 0] == 0) & (y[test, 1] == 0)
        & record["eligible"].all(axis=1)
        & ~record["actual"].astype(bool).any(axis=1)
    )

    rng = np.random.default_rng(SEED)

    positive_patients = set(patients[test[positive]])
    controls = []
    seen = set(positive_patients)

    for i in rng.permutation(np.flatnonzero(shared_negative)):
        pid = patients[test[i]]

        if pid not in seen:
            controls.append(i)
            seen.add(pid)

        if len(controls) == 128:
            break

    selected = np.sort(np.r_[
        np.flatnonzero(positive), controls
    ]).astype(int)

    target = test[selected]

    with np.load(a.CACHE, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ecg_id"], ids)
        features = z["features"]
        offsets = z["offsets"]

    lengths = np.diff(offsets)

    pool = np.flatnonzero(
        (folds <= 7)
        & eligible[:, 0] & eligible[:, 1]
        & (y[:, 0] == 0) & (y[:, 1] == 0)
    )

    donors = []

    for i in target:
        distance = np.abs(lengths[pool] - lengths[i])
        choices = pool[distance == distance.min()]
        donors.append(rng.choice(choices))

    donors = np.asarray(donors)

    assert np.all(folds[donors] <= 7)
    assert not np.intersect1d(
        patients[target], patients[donors]
    ).size

    print("Recordings:", len(target))
    print("Positive recordings:", positive.sum())
    print("Shared-negative controls:", len(controls))
    print("Exact donor beat-count match:",
          np.mean(lengths[donors] == lengths[target]))

    encoder = a.ssl.ac.HierarchicalTransformer(
        "H_physiological"
    ).to(a.DEVICE)

    state = torch.load(
        a.CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    encoder.load_state_dict(
        state["state_dict"], strict=True
    )

    encoder.eval().requires_grad_(False)

    parent = load_head("parent_seed42.pt")
    native = load_head("native_seed42.pt")

    captured = []

    handle = encoder.norm.register_forward_hook(
        lambda module, args, output: captured.append(output)
    )

    masks = np.zeros((1 << N, 40), dtype=bool)

    for coalition in range(1 << N):
        for j, group in enumerate(GROUPS.values()):
            if coalition & (1 << j):
                masks[coalition, group] = True

    masks = torch.as_tensor(masks, device=a.DEVICE)

    values = np.empty((
        len(target), 2, 1 << N, 3, 3
    ), dtype=np.float32)

    try:
        with torch.inference_mode():
            for start in range(0, len(target), BATCH):
                end = min(start+BATCH, len(target))

                indices = target[start:end]

                x, valid = a.ssl.ac.batch_data(
                    features, offsets, indices
                )

                donor_bank = np.zeros(
                    tuple(x.shape), dtype=np.float32
                )

                for j, (i, d) in enumerate(zip(
                    indices, donors[start:end]
                )):
                    donor = features[offsets[d]:offsets[d+1]]

                    # Align beat positions when an exact-length
                    # donor is unavailable.
                    order = np.rint(np.linspace(
                        0, len(donor)-1, lengths[i]
                    )).astype(int)

                    donor_bank[j, :lengths[i]] = donor[order]

                backgrounds = [
                    torch.zeros_like(x),
                    torch.as_tensor(
                        donor_bank, device=a.DEVICE
                    ),
                ]

                for r, background in enumerate(backgrounds):
                    for coalition in range(1 << N):
                        changed = torch.where(
                            masks[coalition].view(1, 1, 1, 40),
                            x, background,
                        )

                        captured.clear()
                        base, _ = encoder(changed, valid)

                        assert len(captured) == 1
                        tokens = captured[0]

                        result = torch.stack([
                            base[:, a.PARENTS],
                            parent(tokens),
                            native(tokens),
                        ], dim=1)

                        values[
                            start:end, r, coalition
                        ] = result.cpu().numpy()

                print(
                    f"EXPLAINED {end}/{len(target)}",
                    flush=True,
                )

    finally:
        handle.remove()

    expected = np.stack([
        record[name][selected] for name in MODELS
    ], axis=1)

    for r in range(2):
        np.testing.assert_allclose(
            expit(values[:, r, FULL]),
            expected,
            atol=5e-5, rtol=0,
        )

    assert np.isfinite(values).all()

    print("PASS | Original predictions reproduced")

    phi = explain(values)

    print("PASS | Exact Shapley additivity")

    deletion = np.stack([
        values[:, :, FULL]
        - values[:, :, FULL ^ (1 << j)]
        for j in range(N)
    ], axis=-1)

    rows = []

    for j, code in enumerate(a.CODES):
        keep = (
            (record["actual"][selected, j] == 1)
            & record["eligible"][selected, j]
        )

        for r, reference in enumerate(REFERENCES):
            for m, model in enumerate(MODELS):
                for g, group in enumerate(GROUPS):
                    q = phi[keep, r, m, j, g]
                    v = deletion[keep, r, m, j, g]

                    # Weight each patient equally.
                    frame = pd.DataFrame({
                        "patient": patients[target[keep]],
                        "signed": q,
                        "absolute": np.abs(q),
                        "deletion": v,
                    }).groupby("patient").mean()

                    rows.append({
                        "diagnosis": code,
                        "model": model,
                        "reference": reference,
                        "group": group,
                        "patients": len(frame),
                        "mean_abs_shapley": frame.absolute.mean(),
                        "mean_signed_shapley": frame.signed.mean(),
                        "mean_deletion_logit": frame.deletion.mean(),
                    })

    summary = pd.DataFrame(rows)

    print("\n=== NATIVE DIAGNOSIS EXPLANATIONS ===")

    print(summary[
        summary.model == "native_query"
    ].sort_values(
        ["diagnosis", "reference", "mean_abs_shapley"],
        ascending=[True, True, False],
    ).to_string(index=False))

    print("\n=== TOP GROUP AGREEMENT ACROSS REFERENCES ===")

    for j, code in enumerate(a.CODES):
        keep = (
            (record["actual"][selected, j] == 1)
            & record["eligible"][selected, j]
        )

        for m, model in enumerate(MODELS):
            z = np.abs(phi[keep, :, m, j])

            agreement = np.mean(
                z[:, 0].argmax(-1)
                == z[:, 1].argmax(-1)
            )

            print(code, model, f"{agreement:.6f}")

    out.mkdir(parents=True, exist_ok=False)

    summary.to_csv(
        out / "group_attributions.csv", index=False
    )

    np.savez_compressed(
        out / "attributions.npz",
        ecg_id=ids[target],
        patient_id=patients[target],
        donor_id=ids[donors],
        groups=np.asarray(list(GROUPS)),
        models=np.asarray(MODELS),
        references=np.asarray(REFERENCES),
        codes=np.asarray(a.CODES),
        actual=record["actual"][selected],
        eligible=record["eligible"][selected],
        coalition_logits=values,
        shapley=phi,
        deletion=deletion,
    )

    print("PASS | Original models unchanged")
    print("PASS | Fold-8 explanations only")
    print("DONE |", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out:
        experiment(args.out)
        return

    out = (
        Path("results/u6b_diagnostic_shapley_v1")
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    record = run(
        Path.cwd(),
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.explainability.u6b_diagnostic_shapley",
            "--out", str(out),
        ],
        inputs=[
            a.CACHE,
            a.CHECKPOINT,
            SOURCE / "development_predictions.npz",
            SOURCE / "parent_seed42.pt",
            SOURCE / "native_seed42.pt",
            Path("ptb-xl/1.0.3/ptbxl_database.csv"),
            Path("ptb-xl/1.0.3/scp_statements.csv"),
            Path("experiments/explainability/protocols/U6B.md"),
        ],
        outputs=[out],
        manifest_dir=Path("results/_provenance/u6b"),
        seeds=[SEED],
    )

    assert record["status"] == "completed"


if __name__ == "__main__":
    main()
