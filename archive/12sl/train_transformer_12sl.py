"""Train the archived Transformer for 12SL experiments."""

import argparse
import ast
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from models.cnn.train_tensor import CLASSES, LEADS, pack_batch
from models.transformer.train_transformer import BeatTransformer


def prepare():
    folder = Path("ptbxl_plus")
    folder.mkdir(exist_ok=True)
    source = folder / "12sl_statements.csv"

    if not source.exists():
        url = "https://physionet.org/files/ptb-xl-plus/1.0.1/labels/12sl_statements.csv"
        print("Downloading GE 12SL statements...", flush=True)
        frame = pd.read_csv(url)
        frame.to_csv(source.with_suffix(".tmp"), index=False)
        source.with_suffix(".tmp").replace(source)

    ge = pd.read_csv(source).set_index("ecg_id", verify_integrity=True)
    codes = ge["statements_ext_snomed"].dropna()

    manifest = pd.read_csv("tensor_cohort_full_manifest.csv")
    completed = set(Path("tensor_cohort_completed.txt").read_text().split())
    examples = {"train": [], "validation": []}
    ids = {"train": [], "validation": []}

    print("Loading training & validation tensors.", flush=True)
    for row in manifest.itertuples():
        if row.split not in examples or str(row.ecg_id) not in completed:
            continue

        path = Path(f"tcg_tensor_{row.ecg_id}.npz")
        if not path.is_file():
            continue

        with np.load(path) as saved:
            tensor = saved["tensor"]
            if tuple(saved["leads"].tolist()) != tuple(LEADS):
                raise ValueError(f"Unexpected lead order in {path}")
            if (
                tensor.ndim != 4
                or tensor.shape[:3] != (3, 10, 3)
                or tensor.shape[-1] == 0
                or not np.isfinite(tensor).all()
            ):
                raise ValueError(f"Invalid tensor in {path}")
            
            sequence = torch.from_numpy(
                tensor.reshape(90, -1).astype(np.float32)
            )

        examples[row.split].append((sequence, CLASSES.index(row.label)))
        ids[row.split].append(row.ecg_id)

    # auxiliary targets in same order as tensors
    entries = []
    for ecg_id in ids["train"]:
        pairs = ast.literal_eval(codes.at[ecg_id]) if ecg_id in codes else []
        entries.append({int(code): float(score) / 100.0 for code, score in pairs})


    observed = torch.tensor([bool(record) for record in entries])
    n_observed = int(observed.sum())
    counts = Counter(
        code
        for record in entries
        for code, score in record.items()
        if score > 0
    )

    # req at least 100 positive, 100 other training ECGs
    vocab = sorted(
        code for code, count in counts.items()
        if 100 <= count <= n_observed - 100
    )

    description_file = folder / "snomed_description.csv"
    if not description_file.exists():
        url = "https://physionet.org/files/ptb-xl-plus/1.0.1/labels/snomed_description.csv"
        table = pd.read_csv(url)
        temporary = description_file.with_suffix(".tmp")
        table.to_csv(temporary, index=False)
        temporary.replace(description_file)

    descriptions = pd.read_csv(description_file)
    informative_ids = set(
        descriptions.loc[
            descriptions["informative"].astype(str).str.lower().eq("true"), "snomed_id",
        ].astype(int)
    )
    vocab = [code for code in vocab if code in informative_ids]


    if not vocab:
        raise ValueError("No eligible GE targets; check GE file & ECG IDs.")
    
    targets = torch.tensor(
        [[record.get(code, 0.0) for code in vocab] for record in entries],
        dtype=torch.float32,
    )
    if not torch.isfinite(targets).all() or targets.min() < 0 or targets.max() > 1:
        raise ValueError("GE confidence values must be between 0 and 1.")
    

    # fit normalization on training beats; apply to both splits
    beats = torch.cat([x for x, _ in examples["train"]], dim=1)
    mean = beats.mean(dim=1, keepdim=True)
    std = beats.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-6)

    train = pack_batch(examples["train"], mean, std)
    validation = pack_batch(examples["validation"], mean, std)

    print(
        f"Train {len(entries)} | validation {len(ids['validation'])} | "
        f"GE coverage {n_observed}/{len(entries)} | GE targets {len(vocab)}",
        flush=True,
    )
    return train, validation, targets, observed, ids["validation"]


def run(seed, auxiliary, data, out):
    train, validation, targets, observed, validation_ids = data
    torch.manual_seed(seed)

    # reuse transformer; original five-class head
    # identity makes forward() return feature entering head
    model = BeatTransformer()
    diagnosis_head = model.classifier
    model.classifier = nn.Identity()
    ge_head = nn.Linear(diagnosis_head.in_features, targets.shape[1])

    optimizer = torch.optim.Adam(
        [
            *model.parameters(),
            *diagnosis_head.parameters(),
            *ge_head.parameters(),
        ],
        lr=0.0003,
    )

    # give both runs same batch order; ignoring model random draws
    order = torch.Generator().manual_seed(seed)
    x, mask, labels = train
    vx, vmask, vlabels = validation
    best_correct = -1
    name = "GE" if auxiliary else "control"

    for epoch in range(1, 21):
        model.train()
        for indices in torch.randperm(len(labels), generator=order).split(32):
            optimizer.zero_grad()
            features = model(x[indices], mask[indices])
            logits = diagnosis_head(features)
            loss = nn.functional.cross_entropy(logits, labels[indices])

            # exclude missing reports from GE loss, maintain diagnosis labels
            # only GE model gets second loss
            present = observed[indices]
            if auxiliary and present.any():
                ge_logits = ge_head(features[present])
                ge_targets = targets[indices][present]
                ge_loss = nn.functional.binary_cross_entropy_with_logits(
                    ge_logits, ge_targets
                )
                loss = loss + 0.3 * ge_loss

            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            predictions = torch.cat([
                diagnosis_head(model(batch_x, batch_mask)).argmax(dim=1)
                for batch_x, batch_mask in zip(vx.split(128), vmask.split(128))
            ])

        correct = int((predictions == vlabels).sum())
        if correct > best_correct:
            best_correct = correct
            best_epoch = epoch
            best_predictions = predictions

        print(
            f"Seed {seed} | {name} | epoch {epoch:02d} | "
            f"validation accuracy {correct / len(vlabels):.2%}",
            flush=True,
        )

    result = pd.DataFrame({
        "ecg_id": validation_ids,
        "actual": vlabels.numpy(),
        "predicted": best_predictions.numpy(),
        "best_epoch": best_epoch,
    })
    temporary = out.with_suffix(".tmp")
    result.to_csv(temporary, index=False)
    temporary.replace(out)
    return best_correct / len(vlabels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("ge_transformer_runs"))
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")

    args.out.mkdir(exist_ok=True, parents=True)
    data = prepare()
    differences = []

    for seed in range(args.pairs):
        scores = []
        for name in ("control", "ge"):
            out = args.out / f"seed_{seed:03d}_{name}.csv"

            if out.exists():
                previous = pd.read_csv(out)
                if previous["ecg_id"].tolist() != data[-1]:
                    raise ValueError("Validation IDs changed. Use new --out directory.")
                score = (previous["actual"] == previous["predicted"]).mean()
                print(f"Reusing {out}", flush=True)
            else:
                score = run(seed, name == "ge", data, out)

            scores.append(score)

        difference = scores[1] - scores[0]
        differences.append(difference)
        print(
            f"PAIR {seed} | control {scores[0]:.2%} | GE {scores[1]:.2%} | "
            f"difference {100 * difference:+.2f} percentage points",
            flush=True,
        )

    print(
        f"Mean GE accuracy difference over {len(differences)} pairs: "
        f"{100 * np.mean(differences):+.2f} percentage points",
        flush=True,
    )

if __name__ == "__main__":
    main()