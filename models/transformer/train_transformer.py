"""Train a Transformer on fitted ECG beat sequences."""

from copy import deepcopy

import torch
from sklearn.metrics import accuracy_score, classification_report
from torch import nn

from models.cnn.train_tensor import CLASSES, evaluate, load_cohort, pack_batch


class BeatTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(90, 48)
        self.position = nn.Embedding(64, 48)

        layer = nn.TransformerEncoderLayer(
            d_model=48,
            nhead=4,
            dim_feedforward=96,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.classifier = nn.Linear(48 + 2 * 90, len(CLASSES))

    def forward(self, x, mask):
        # CNN loader supplies ECGs, features, beats
        beats = x.transpose(1, 2)
        real_beats = mask.squeeze(1)

        if beats.shape[1] > self.position.num_embeddings:
            raise ValueError("This model supports up to 64 beats per ECG.")
        
        # Positions count beats within each ECG regardless of the RR interval.
        positions = torch.arange(beats.shape[1], device=x.device)
        tokens = self.project(beats) + self.position(positions)

        # PyTorch padding mask uses True for positions to ignore
        encoded = self.encoder(tokens, src_key_padding_mask=~real_beats)
        # Masked keys still allow padded queries to produce nonzero outputs.
        encoded = encoded.masked_fill(~real_beats.unsqueeze(-1), 0.0)
        pooled = encoded.sum(dim=1) / real_beats.sum(dim=1, keepdim=True)
        
        # summarize 90 fitted features
        valid = mask.to(x.dtype)
        count = valid.sum(dim=2).clamp_min(1)
        beat_mean = (x * valid).sum(dim=2) / count

        centered = x - beat_mean.unsqueeze(-1)
        beat_var = (centered.square() * valid).sum(dim=2) / count
        beat_std = beat_var.clamp_min(1e-8).sqrt()

        # Combine the pooled embedding with both 90-feature summaries.
        return self.classifier(torch.cat([pooled, beat_mean, beat_std], dim=1))
    

def main():
    torch.manual_seed(0)
    cohort = load_cohort()

    # fit normalization on beats, reuse on every split
    train_beats = torch.cat([x for x, _ in cohort["train"]], dim=1)
    mean = train_beats.mean(dim=1, keepdim=True)
    std = train_beats.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)

    x, mask, labels = pack_batch(cohort["train"], mean, std)
    validation = pack_batch(cohort["validation"], mean, std)
    test = pack_batch(cohort["test"], mean, std)

    model = BeatTransformer()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
    loss_fn = nn.CrossEntropyLoss()
    best_acc = -1.0

    for epoch in range(1, 21):
        model.train()
        for indices in torch.randperm(len(labels)).split(32):
            optimizer.zero_grad()
            logits = model(x[indices], mask[indices])
            loss = loss_fn(logits, labels[indices])
            loss.backward()
            optimizer.step()

        _, val_predictions = evaluate(model, validation)
        val_acc = accuracy_score(validation[2].numpy(), val_predictions)
        print(f"Epoch {epoch:02d} | validation accuracy {val_acc:.2%}", flush=True)

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_auc, predictions = evaluate(model, test)
    true_labels = test[2].numpy()

    print(f"\nBest epoch: {best_epoch} | validation accuracy: {best_acc:.2%}")
    print(f"Test macro AUROC: {test_auc:.4f}")
    print(f"Test accuracy: {accuracy_score(true_labels, predictions):.2%}")
    print(classification_report(
        true_labels,
        predictions,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        zero_division=0,
    ))


if __name__ == "__main__":
    main()