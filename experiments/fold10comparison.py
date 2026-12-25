"""Compare paired beat CNNs on PTB-XL fold 10."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch


from experiments.paired_cache import load_paired
from experiments.cnn_vote_comparison import (
    CLASSES, load_cnn_architecture, model, paired_beats, train_one,
)


def field(saved, *names):
    for name in names:
        if name in saved:
            return saved [name]
    raise ValueError(f"Expected one of {names}. Found {saved.files}")


def main():
    manifest = pd.read_csv("tensor_cohort_full_manifest.csv")
    completed = set(Path("tensor_cohort_completed.txt").read_text().split())
    rows = manifest[manifest.ecg_id.astype(str).isin(completed)]
    dev = rows[rows.split.isin(["train", "validation"])]
    test = rows[rows.split.eq("test")]

    meta = pd.read_csv(model.DATA / "ptbxl_database.csv", index_col="ecg_id")
    assert rows.ecg_id.is_unique and meta.index.is_unique

    x, y, train = load_paired(paired_beats)

    np.testing.assert_array_equal(train, dev.split.eq("train").to_numpy())
    np.testing.assert_array_equal(y, [CLASSES.index(s) for s in dev.label])
    assert (train.sum(), (~train).sum(), len(test)) == (17082, 2146, 2158)

    val_ids = dev.loc[~train, "ecg_id"].to_numpy()
    test_meta = meta.loc[test.ecg_id]
    assert meta.loc[dev.loc[train, "ecg_id"], "strat_fold"].between(1, 8).all()
    assert meta.loc[val_ids, "strat_fold"].eq(9).all()
    assert test_meta.strat_fold.eq(10).all()
    assert meta.loc[rows.ecg_id, "patient_id"].notna().all()
    assert set(test_meta.patient_id).isdisjoint(meta.loc[dev.ecg_id, "patient_id"])

    net_class = load_cnn_architecture()
    settings = [
        ("measured", 0, (3, 10), 1549),
        ("reconstructed", 1, (4, 10), 1530),
    ]
    models = {}

    for name, view, epochs, expected in settings:
        models[name] = []
        validation = []

        for seed, epoch in enumerate(epochs):
            net, mean, std, p = train_one(
                net_class, x[:, view], y, train,
                f"{name} seed {seed}", seed=seed, stop_epoch=epoch,
            )
            suffix = "_seed1" if seed else ""
            path = f"cnn_{name}{suffix}_validation_probs.npz"

            with np.load(path) as saved:
                ids = pd.Index(field(saved, "ecg_id", "ecg_ids", "ids").ravel())
                assert ids.is_unique and len(ids) == len(val_ids)
                order = ids.get_indexer(val_ids)
                assert (order >= 0).all()
                labels = field(saved, "actual", "labels", "y", "y_true").ravel()
                ref = field(saved, "probabilities", "probs", "val_probs")[order]
                np.testing.assert_array_equal(labels[order], y[~train])
                np.testing.assert_allclose(p, ref, rtol=1e-4, atol=1e-5, err_msg=path)
                np.testing.assert_array_equal(p.argmax(1), ref.argmax(1))
            
            validation.append(p)
            models[name].append((net, mean, std))

        pred = np.mean(validation, axis=0).argmax(1)
        correct = int((pred == y[~train]).sum())
        assert correct == expected, f"{name}: expected {expected}, got {correct}"
        print(f"Fold 9 {name} verified: {correct}/2146", flush=True)

    beats = np.empty((len(test), *x.shape[1:]), dtype=np.float32)
    # Reconstruct each test beat once for the paired input comparison.
    for i, row in enumerate(test_meta.itertuples()):
        beats[i] = paired_beats(row.Index, model.DATA / row.filename_hr)
        if (i + 1) % 250 == 0:
            print(f"Prepared {i + 1}/{len(test)} test ECGs", flush=True)

    result = test[["ecg_id", "label"]].rename(columns={"label": "actual"}).copy()
    result["patient_id"] = test_meta.patient_id.to_numpy()

    with torch.no_grad():
        for name, view, _, _ in settings:
            predictions = []
            for net, mean, std in models[name]:
                net.eval()
                inputs = (torch.from_numpy(beats[:, view]) - mean) / std
                p = torch.cat([net(b).softmax(1) for b in inputs.split(512)])
                predictions.append(p.numpy())

            # Combine seed probabilities before assigning one label to the recording.
            p = np.mean(predictions, axis=0)
            assert np.isfinite(p).all()
            result[name] = np.asarray(CLASSES)[p.argmax(1)]
            for j, label in enumerate(CLASSES):
                result[f"{name}_p_{label}"] = p[:, j]


    out = Path("ge_mapping_audit/fold10_weighted_paired_beats.csv")
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_suffix(".tmp")
    result.to_csv(tmp, index=False)
    tmp.replace(out)


    disease = result.actual.ne("NORM")
    m = result.measured.eq(result.actual)
    r = result.reconstructed.eq(result.actual)

    print(f"\nFold 10: {len(result)} ECGs, {result.patient_id.nunique()} patients")
    print(f"Reconstruction fixed {(r & ~m).sum()} | lost {(m & ~r).sum()}")

    for label in CLASSES:
        mask = result.actual.eq(label)
        print(f"{label}: {m[mask].sum()} -> {r[mask].sum()} correct of {mask.sum()}")

    
    for name in models:
        normal = result[name].eq("NORM")
        print(f"{name}: abnormal called normal {(disease & normal).sum()} " 
              f"| normal called abnormal {(~disease & ~normal).sum()}")
        
    
    group, patients = pd.factorize(result.patient_id)
    delta = (r.astype(int) - m.astype(int)).to_numpy()
    masks = {
        "Overall accuracy": np.ones(len(result), dtype=bool),
        "Exact disease label": disease.to_numpy(),
    }

    for metric, mask in masks.items():
        # Keep a patient's test recordings together in each bootstrap draw.
        counts = np.bincount(group[mask], minlength=len(patients))
        gains = np.bincount(group[mask], weights=delta[mask], minlength=len(patients))
        rng = np.random.default_rng(42)
        boot = []
        for _ in range(100):
            draw = rng.integers(len(patients), size=(100, len(patients)))
            boot.extend(100 * gains[draw].sum(1) / counts[draw].sum(1))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"{metric}: {m[mask].mean():.2%} -> {r[mask].mean():.2%} "
              f"| change {100 * delta[mask].mean():+.2f} points "
              f"| 95% CI [{lo:+.2f}, {hi:+.2f}] points")
        
    print(f"Saved {out}")

if __name__ == "__main__":
    main()