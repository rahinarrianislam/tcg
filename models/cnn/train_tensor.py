"""Train convolutional classifiers on fitted ECG tensors."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from torch import nn

from models.cnn.tcg_tensor_cnn import CLASSES, LEADS, TensorCNN

def load_cohort(test_ids=None):
    manifest = pd.read_csv("tensor_cohort_full_manifest.csv")
    completed = {
        int(line) for line in Path("tensor_cohort_completed.txt").read_text().splitlines()
        if line.strip()
    }

    data = {"train": [], "validation": [], "test": []}
    retained = []

    for row in manifest.itertuples(index=False):
        path = Path(f"tcg_tensor_{row.ecg_id}.npz")
        if row.ecg_id not in completed:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Missing completed tensor: {path}")

        with np.load(path) as saved:

            assert saved["ecg_id"].item() == row.ecg_id
            assert saved["sampling_hz"].item() == 360
            assert saved["tensor"].shape[-1] == len(saved["qrs_samples"])
            assert np.isfinite(saved["rmse_mV"]).all()

            tensor = saved["tensor"]
            if tuple(saved["leads"].tolist()) != LEADS:
                raise ValueError(f"Unexpected leads in {path}")
            if (
                tensor.ndim != 4
                or tensor.shape[:3] != (3, 10, 3)
                or tensor.shape[-1] == 0
                or not np.isfinite(tensor).all()
            ):
                raise ValueError(f"Invalid tensor in {path}")
            
            # Flatten lead, component, parameter axes
            sequence = torch.from_numpy(tensor.reshape(90, -1).astype(np.float32))


        data[row.split].append((sequence, CLASSES.index(row.label)))
        if test_ids is not None and row.split == "test":
            test_ids.append(int(row.ecg_id))
        retained.append({"split": row.split, "label": row.label})

    counts = pd.crosstab(pd.DataFrame(retained)["split"], pd.DataFrame(retained)["label"])
    counts = counts.reindex(index=data, columns=CLASSES, fill_value=0)
    print("ECGs used per split and class: ")
    print(counts.assign(total=counts.sum(axis=1)).to_string())
    if (counts == 0).any().any():
        raise ValueError("Each split needs at least one ECG from each class.")
    
    return data

def pack_batch(examples, mean, std):
    max_beats = max(sequence.shape[1] for sequence, _ in examples)
    x = torch.zeros(len(examples), 90, max_beats)
    mask = torch.zeros(len(examples), 1, max_beats, dtype=torch.bool)
    labels = torch.tensor([label for _, label in examples], dtype=torch.long)

    for i, (sequence, _) in enumerate(examples):
        n_beats = sequence.shape[1]
        x[i, :, :n_beats] = (sequence - mean) / std
        mask[i, :, :n_beats] = True

    return x, mask, labels

@torch.no_grad()
def evaluate(model, batch): 
    model.eval()
    x, mask, labels = batch
    probabilities = model(x, mask).softmax(dim=1).numpy()
    auc = roc_auc_score(labels.numpy(), probabilities, multi_class="ovr", average="macro")
    return auc, probabilities.argmax(axis=1)

def main():
    torch.manual_seed(0)
    torch.backends.mkldnn.enabled = False
    data = load_cohort()

    # scale from training beats
    train_beats = torch.cat([sequence for sequence, _ in data["train"]], dim=1)
    mean = train_beats.mean(dim=1, keepdim=True)
    std = train_beats.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)

    train = pack_batch(data["train"], mean, std)
    validation = pack_batch(data["validation"], mean, std)
    test = pack_batch(data["test"], mean, std)

    model = TensorCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    x, mask, labels = train
    best_acc = -1.0

    # select epoch via validation AUROC; evaluate
    for epoch in range(1, 21):
        model.train()
        for indices in torch.randperm(len(labels)).split(32):
            optimizer.zero_grad()
            loss = loss_fn(model(x[indices], mask[indices]),
                           labels[indices])
            loss.backward()
            optimizer.step()

        _, val_predictions = evaluate(model, validation)
        val_acc = accuracy_score(validation[2].numpy(), val_predictions)
        print(f" Epoch {epoch:02d} | validation accuracy {val_acc:.2%}", flush=True)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_auc, predictions = evaluate(model, test)
    true_labels = test[2].numpy()

    print(f"\nBest epoch: {best_epoch} | validation macro AUROC: {best_acc:.4f}")
    print(f"Test macro AUROC: {test_auc:.4f}")
    print(f"Test accuracy: {accuracy_score(true_labels, predictions):.2%}")
    print(classification_report(
        true_labels, predictions, labels=list(range(len(CLASSES))),
        target_names=CLASSES, zero_division=0,
    ))


if __name__ == "__main__":
    main()