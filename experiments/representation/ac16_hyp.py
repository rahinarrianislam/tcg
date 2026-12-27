"""Fine-tune AC15 with hierarchical hypertrophy supervision."""

import ast
import copy
import fcntl
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    confusion_matrix,
)

from experiments.representation import ac15_hierarchical as ac
from experiments.commercial import train_multilabel_tcg as ml


BASE = Path(
    "results/ac15_hierarchical_v1/514dfbf2741ce8cd41a8"
)

COMMERCIAL = Path(
    "results/matched_multilabel_v1/5447dcf584a2d1c821ac"
)

OUT = Path("results/ac16_hyp_v1")
OUT.mkdir(parents=True, exist_ok=True)

DEVICE = ac.DEVICE
SEEDS = (42, 43, 44, 45, 46)

SUBTYPES = (
    "LVH",
    "RVH",
    "LAO/LAE",
    "RAO/RAE",
    "SEHYP",
)

CLASSES = tuple(ml.CLASSES)
HYP = CLASSES.index("HYP")

EPOCHS = 18
PATIENCE = 5
BATCH = 32
LR = 0.00005

torch.set_num_threads(2)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data():
    # Reuse the original patient-disjoint cohort.
    cohort, folds = ml.load_cohort()
    targets, eligible = ml.load_targets(cohort, folds)

    ids = cohort.ecg_id.to_numpy()
    patients = cohort.patient_id.to_numpy()

    assert folds.max() == 9
    assert folds.min() == 1

    metadata = pd.read_csv(
        "ptb-xl/1.0.3/ptbxl_database.csv",
        index_col="ecg_id",
    ).loc[ids]

    # Preserve unknown subtype statements as masked targets.
    codes = [
        ast.literal_eval(value)
        for value in metadata.scp_codes
    ]

    sub = np.array([
        [float(row.get(k, 0)) > 0 for k in SUBTYPES]
        for row in codes
    ], dtype=np.float32)

    submask = np.array([
        [
            k not in row or float(row[k]) > 0
            for k in SUBTYPES
        ]
        for row in codes
    ], dtype=bool)

    submask &= eligible[:, HYP, None]

    np.testing.assert_array_equal(
        sub.any(axis=1),
        targets[:, HYP].astype(bool),
    )

    cache, = list(BASE.rglob("beat_features.npz"))

    with np.load(cache) as z:
        np.testing.assert_array_equal(z["ecg_id"], ids)
        x = z["features"].astype(np.float32)
        offsets = z["offsets"]

    assert x.shape[1:] == (12, 40)
    assert len(offsets) == len(ids) + 1
    assert offsets[-1] == len(x)
    assert np.isfinite(x).all()

    print("\n=== COHORT ===")
    print("ECGs:", len(ids))
    print("Patients:", len(np.unique(patients)))
    print("Features:", x.shape)

    for name, mask in (
        ("development", folds <= 7),
        ("stopping", folds == 8),
        ("validation", folds == 9),
    ):
        print(
            name,
            mask.sum(),
            dict(zip(SUBTYPES, sub[mask].sum(0).astype(int))),
        )

    return (
        x, offsets, ids, patients, folds,
        targets.astype(np.float32),
        eligible.astype(np.float32),
        sub, submask.astype(np.float32),
    )


class HierarchicalHYP(nn.Module):
    def __init__(self, seed):
        super().__init__()

        # Initialize from the frozen AC15 training checkpoint.
        self.encoder = ac.HierarchicalTransformer(
            "H_physiological"
        )

        path, = list(
            BASE.rglob(f"H_physiological_seed{seed}.pt")
        )

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        self.encoder.load_state_dict(
            checkpoint["state_dict"],
            strict=True,
        )

        width = self.encoder.classifiers[HYP].in_features

        self.subtype = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, len(SUBTYPES)),
        )

        # Capture the existing HYP diagnostic query embedding.
        self.embedding = None

        self.encoder.classifiers[HYP].register_forward_pre_hook(
            self.capture
        )

    def capture(self, module, inputs):
        self.embedding = inputs[0]

    def forward(self, x, valid):
        logits, attention = self.encoder(x, valid)
        subtype = self.subtype(self.embedding)
        return logits, subtype


def loss_fn(z, y, mask):
    loss = nn.functional.binary_cross_entropy_with_logits(
        z,
        y,
        reduction="none",
    )

    return (loss * mask).sum() / mask.sum().clamp_min(1)


@torch.no_grad()
def predict(model, x, offsets, idx):
    model.eval()

    outputs = []
    suboutputs = []

    for start in range(0, len(idx), BATCH):
        batch = idx[start:start+BATCH]

        features, valid = ac.batch_data(
            x, offsets, batch
        )

        logits, sub = model(features, valid)

        outputs.append(logits.sigmoid().cpu().numpy())
        suboutputs.append(sub.sigmoid().cpu().numpy())

    return np.concatenate(outputs), np.concatenate(suboutputs)


def train(
    name, seed, x, offsets, folds,
    y, masks, sub, submask,
):
    seed_everything(seed)

    model = HierarchicalHYP(seed).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=0.001,
    )

    train_idx = np.flatnonzero(folds <= 7)
    stop_idx = np.flatnonzero(folds == 8)

    tensors = [
        torch.from_numpy(a).to(DEVICE)
        for a in (y, masks, sub, submask)
    ]

    best = float("inf")
    state = None
    stale = 0

    rng = np.random.default_rng(seed)

    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(train_idx)
        losses = []

        for start in range(0, len(order), BATCH):
            idx = order[start:start+BATCH]

            features, valid = ac.batch_data(
                x, offsets, idx
            )

            indices = torch.as_tensor(
                idx, dtype=torch.long, device=DEVICE
            )

            target, mask, sy, sm = [
                a.index_select(0, indices)
                for a in tensors
            ]

            optimizer.zero_grad(set_to_none=True)

            logits, subtype = model(features, valid)

            loss = loss_fn(logits, target, mask)

            if name == "hierarchical":
                # Encourage subtype recognition and parent consistency.
                auxiliary = loss_fn(subtype, sy, sm)

                parent = logits[:, HYP:HYP+1].sigmoid()

                violation = torch.relu(
                    subtype.sigmoid() - parent
                ).square()

                consistency = (
                    violation * sm
                ).sum() / sm.sum().clamp_min(1)

                loss = (
                    loss
                    + 0.35 * auxiliary
                    + 0.10 * consistency
                )

            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()
            losses.append(loss.item())

        # Both arms use the same stopping criterion.
        p, _ = predict(
            model, x, offsets, stop_idx
        )

        p = np.clip(p.astype(float), 1e-7, 1-1e-7)
        truth = y[stop_idx]
        mask = masks[stop_idx]

        ll = -(
            truth * np.log(p)
            + (1-truth) * np.log1p(-p)
        )

        overall = (ll * mask).sum() / mask.sum()

        hyp_loss = (
            ll[:, HYP] * mask[:, HYP]
        ).sum() / mask[:, HYP].sum()

        score = 0.75 * overall + 0.25 * hyp_loss

        print(
            f"{name} | seed {seed} | epoch {epoch+1} "
            f"| train={np.mean(losses):.6f} "
            f"| stopping={score:.6f}",
            flush=True,
        )

        if score < best:
            best = score
            stale = 0
            state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
        else:
            stale += 1

        if stale >= PATIENCE:
            break

    if state is None:
        raise RuntimeError("No valid checkpoint")

    model.load_state_dict(state)

    return model, state


def summarize(name, y, mask, p):
    rows = []

    for j, label in enumerate(CLASSES):
        keep = mask[:, j].astype(bool)

        truth = y[keep, j]
        scores = p[keep, j]
        pred = scores >= 0.5

        tn, fp, fn, tp = confusion_matrix(
            truth, pred, labels=[0, 1]
        ).ravel()

        rows.append({
            "model": name,
            "class": label,
            "AUROC": roc_auc_score(truth, scores),
            "AP": average_precision_score(truth, scores),
            "F1": f1_score(truth, pred),
            "Brier": np.mean((truth-scores)**2),
            "recall": tp / (tp+fn),
            "precision": tp / max(tp+fp, 1),
            "specificity": tn / (tn+fp),
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
        })

    return rows


def load_comparator(path, ids, patients, y, masks):
    # Reject misaligned commercial comparisons.
    with np.load(path) as z:
        assert len(np.unique(z["ecg_id"])) == len(ids)

        order = pd.Index(z["ecg_id"]).get_indexer(ids)
        cols = pd.Index(z["classes"]).get_indexer(CLASSES)

        assert (order >= 0).all()
        assert (cols >= 0).all()

        np.testing.assert_array_equal(
            z["patient_id"][order], patients
        )

        np.testing.assert_array_equal(
            z["actual"][order][:, cols], y
        )

        np.testing.assert_array_equal(
            z["eligible"][order][:, cols], masks
        )

        return z["probabilities"][order][:, cols]


def main():
    lock = (OUT / ".lock").open("a")
    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    start = time.perf_counter()

    print("=== AC16 HIERARCHICAL HYP TRANSFORMER ===")
    print("Device:", DEVICE)
    print("Planned training runs:", len(SEEDS)*2)

    (
        x, offsets, ids, patients, folds,
        y, masks, sub, submask,
    ) = load_data()

    val = np.flatnonzero(folds == 9)
    stop = np.flatnonzero(folds == 8)

    original, = list(
        BASE.rglob("H_physiological_ensemble.npz")
    )

    predictions = {
        "AC15": load_comparator(
            original, ids[val], patients[val],
            y[val], masks[val],
        )
    }

    # Verify the saved normalization and model implementation.
    probe = HierarchicalHYP(42).to(DEVICE)

    seedpath, = list(
        BASE.rglob("H_physiological_seed42.npz")
    )

    with np.load(seedpath) as z:
        np.testing.assert_array_equal(
            z["ecg_id"], ids[val]
        )
        expected = z["probabilities"][:64]

    observed, _ = predict(
        probe, x, offsets, val[:64]
    )

    np.testing.assert_allclose(
        observed, expected, atol=3e-4, rtol=3e-4
    )

    del probe
    print("PASS | Original AC15 predictions reproduced")

    for name in ("control", "hierarchical"):
        saved = []

        for seed in SEEDS:
            path = OUT / f"{name}_seed{seed}.npz"

            if not path.exists():
                print("\nTRAINING", name, seed, flush=True)

                model, state = train(
                    name, seed, x, offsets, folds,
                    y, masks, sub, submask,
                )

                p, s = predict(model, x, offsets, val)
                ps, _ = predict(model, x, offsets, stop)

                assert np.isfinite(p).all()

                torch.save(
                    state,
                    OUT / f"{name}_seed{seed}.pt",
                )

                temp = OUT / f"{name}_seed{seed}.tmp.npz"

                np.savez_compressed(
                    temp,
                    ecg_id=ids[val],
                    probabilities=p,
                    subtype_probabilities=s,
                    stopping_probabilities=ps,
                )

                temp.replace(path)
                del model, state

            with np.load(path) as z:
                np.testing.assert_array_equal(
                    z["ecg_id"], ids[val]
                )
                saved.append(z["probabilities"])

            print("SAVED |", name, seed, flush=True)

        ensemble = np.mean(saved, axis=0)
        predictions[name] = ensemble

        np.savez_compressed(
            OUT / f"{name}_ensemble.npz",
            ecg_id=ids[val],
            patient_id=patients[val],
            actual=y[val],
            eligible=masks[val].astype(bool),
            classes=np.asarray(CLASSES),
            probabilities=ensemble,
            seed_probabilities=np.stack(saved),
        )

    for name in (
        "GE_12SL_all",
        "Glasgow_all",
        "ECGDeli_all",
    ):
        matches = list(
            COMMERCIAL.rglob(f"{name}_ensemble.npz")
        )

        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one archive for {name}: {matches}"
            )

        predictions[name] = load_comparator(
            matches[0], ids[val], patients[val],
            y[val], masks[val],
        )

    data = pd.DataFrame([
        row
        for name, p in predictions.items()
        for row in summarize(name, y[val], masks[val], p)
    ])

    data.to_csv(OUT / "per_class_results.csv", index=False)

    macro = data.groupby("model")[
        ["AUROC", "AP", "F1", "Brier"]
    ].mean()

    macro.to_csv(OUT / "macro_results.csv")

    print("\n=== MACRO PERFORMANCE ===")
    print(macro.round(6).to_string())

    print("\n=== HYP PERFORMANCE ===")
    print(
        data[data["class"] == "HYP"]
        .round(6).to_string(index=False)
    )

    # Evaluate HYP independently of coexisting STTC labels.
    rows = []

    for name, p in predictions.items():
        hyp = y[val, HYP].astype(bool)
        sttc = y[val, CLASSES.index("STTC")].astype(bool)

        groups = {
            "HYP_only": hyp & (y[val].sum(1) == 1),
            "HYP_with_STTC": hyp & sttc,
            "HYP_without_STTC": hyp & ~sttc,
        }

        for group, keep in groups.items():
            keep &= masks[val, HYP].astype(bool)

            rows.append({
                "model": name,
                "group": group,
                "positive": int(keep.sum()),
                "recall": np.mean(p[keep, HYP] >= 0.5),
                "median_probability": np.median(p[keep, HYP]),
            })

    groups = pd.DataFrame(rows)
    groups.to_csv(OUT / "hyp_subgroups.csv", index=False)

    print("\n=== HYP SUBGROUPS ===")
    print(groups.round(6).to_string(index=False))

    elapsed = (time.perf_counter() - start) / 60

    (OUT / "DONE.txt").write_text(
        f"Elapsed minutes: {elapsed:.3f}\n"
    )

    print(f"Elapsed: {elapsed:.2f} minutes")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()