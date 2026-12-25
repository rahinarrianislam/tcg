"""Check that a tensor CNN learns from pilot beats."""

import numpy as np
import pandas as pd
import torch
from torch import nn

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")
LEADS = ("II", "V1", "V5")

def load_pilot():
    # Pilot CSV has one row per lead/beat
    # Each tensor is one whole ECG (therefore, use each ECG ID once)
    records = (
        pd.read_csv("tensor_pilot_fits.csv")[["ecg_id", "label"]]
        .drop_duplicates()
        .sort_values("ecg_id")
    )
    if records["ecg_id"].duplicated().any():
        raise ValueError("An ECG ID has more than one diagnosis label.")
    
    sequences = []
    targets = []

    for row in records.itertuples(index=False):
        with np.load(f"tcg_tensor_{row.ecg_id}.npz") as saved:
            if tuple(saved["leads"].tolist()) != LEADS:
                raise ValueError(f"Unexpected lead order for ECG {row.ecg_id}")
            
            tensor = saved["tensor"]
            if tensor.ndim != 4 or tensor.shape[:3] != (3, 10, 3):
                raise ValueError(f"Unexpected sahpe for ECG {row.ecg_id}: {tensor.shape}")
            
            # [3 leads, 10 components, 3 fields, N beats] -> [90 channels, N beats]
            # Beat axis stays intact; first CNN uses component fields

            sequence = tensor.reshape(90, tensor.shape[-1]).astype(np.float32)
            sequences.append(torch.from_numpy(sequence))
            targets.append(CLASSES.index(row.label))

    return sequences, torch.tensor(targets, dtype=torch.long)

def make_batch(sequences):
    # Standardize 90 channels using real beats only
    
    # Compute channel statistics before adding padding to shorter sequences.
    real_beats = torch.cat(sequences, dim=1)
    mean = real_beats.mean(dim=1, keepdim=True)
    std = real_beats.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)

    # Right-pad shorter sequences to fit in one batch (pilot has 6-16 beats per ECG)

    max_beats = max(seq.shape[1] for seq in sequences)
    x = torch.zeros(len(sequences), 90, max_beats)
    mask = torch.zeros(len(sequences), 1, max_beats, dtype=torch.bool)

    for i, seq in enumerate(sequences):
        n = seq.shape[1]
        x[i, :, :n] = (seq - mean) / std
        mask[i, :, :n] = True

    return x, mask

class TensorCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Each filter views all 90 fitted quantities, across three beats

        self.conv = nn.Conv1d(90, 32, kernel_size=3, padding=1)
        self.classifier = nn.Linear(32, len(CLASSES))

    def forward(self, x, mask):
        features = torch.relu(self.conv(x))

        # Average over real beat positions

        pooled = (features * mask).sum(dim=2) / mask.sum(dim=2)
        return self.classifier(pooled)
    

def main():
    torch.manual_seed(0)
    torch.backends.mkldnn.enabled = False

    sequences, labels = load_pilot()
    x, mask = make_batch(sequences)

    model = TensorCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    # Run one complete training step, verify if convolution weight changed
    
    weights_before = model.conv.weight.detach().clone()
    optimizer.zero_grad()
    logits = model(x, mask)
    loss = loss_fn(logits, labels)
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite training loss")
    
    loss.backward()
    optimizer.step()

    weight_change = (model.conv.weight.detach() - weights_before).abs().max().item()
    # A finite loss alone does not show that the optimizer updated any weights.
    if not np.isfinite(weight_change) or weight_change == 0:
        raise RuntimeError("Convolution weights did not update correctly.")
    
    print(f"CNN input: {tuple(x.shape)}")
    print(f"Real beats in batch: {mask.sum().item()}")
    print(f"Diagnosis scores: {tuple(logits.shape)}")
    print(f"Training loss: {loss.item():.4f}")
    print(f"Largest convolution weight update: {weight_change:.6f}")


if __name__ == "__main__":
    main()