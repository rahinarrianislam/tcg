"""Test CNNs with measured and reconstructed inputs exchanged."""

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

    # replay fixed epochs, verify both seeds on Fold 9 before input comparison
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

                # align saved probabilities by ECG ID (before replay check)
                order = ids.get_indexer(val_ids)
                assert (order >= 0).all()
                labels = field(saved, "actual", "labels", "y", "y_true").ravel()
                ref = field(saved, "probabilities", "probs", "val_probs")[order]
                np.testing.assert_array_equal(labels[order], y[~train])
                np.testing.assert_allclose(p, ref, rtol=1e-4, atol=1e-5, err_msg=path)
                np.testing.assert_array_equal(p.argmax(1), ref.argmax(1))
            
            validation.append(p)
            models[name].append((net, mean, std))

        # Reproduce the original prediction count before changing the input view.
        pred = np.mean(validation, axis=0).argmax(1)
        correct = int((pred == y[~train]).sum())
        assert correct == expected, f"{name}: expected {expected}, got {correct}"
        print(f"Fold 9 {name} verified: {correct}/2146", flush=True)

    actual = np.asarray(CLASSES)[y[~train]]
    names = np.asarray(CLASSES)

    # Hold training fixed to isolate the effect of switching inputs at inference.
    for trained, own_view, _, expected in settings:
        choices = []
        print(f"\nEnsemble trained on {trained} beats")

        # swap input, keep trained weights & normalization fixed
        for view, source in enumerate(("measured", "reconstructed")):
            inputs = torch.from_numpy(x[~train, view])
            scores = []

            with torch.no_grad():
                for net, mean, std in models[trained]:
                    net.eval()
                    batches = ((inputs - mean) / std).split(512)
                    p = torch.cat([net(b).softmax(1) for b in batches])
                    scores.append(p.numpy())

                    hit = names [p.argmax(1).numpy()] == actual
                    print(f" seed {len(scores)-1} | {source} input"
                          f" |correct {hit.sum()}/2146"
                          f" | MI {hit[actual == 'MI'].sum()}/401"
                          f" | STTC {hit[actual == 'STTC'].sum()}/338")
            
            pred = names[np.mean(scores, axis=0).argmax(1)]
            choices.append(pred)

            for label in ("MI", "STTC"):
                called = pred == label
                tp = (called & (actual == label)).sum()
                fp = called.sum() - tp
                print(f" {source} | {label} | correct {tp} | false positives {fp} | precision {tp / called.sum():.1%}")

            correct = pred == actual
            if view == own_view:
                assert correct.sum() == expected

            print(f"  {source} input | accuracy {correct.mean():.2%}"
                  f" | MI correct {correct[actual == 'MI'].sum()}/401"
                  f" | STTC correct {correct[actual == 'STTC'].sum()}/338")

        m, r = choices

        # count only direct switches between wrong label & assigned class
        for label, wrong in [("MI", "CD"), ("MI", "HYP"), ("STTC", "MI")]:
            lost = ((actual == label) & (m == label) & (r == wrong)).sum()
            gained = ((actual == label) & (m == wrong) & (r == label)).sum()
            print(f"  {label} → {wrong} | lost {lost} | gained {gained}"
                  f" | net {gained - lost:+d}")


if __name__ == "__main__":
    main()
