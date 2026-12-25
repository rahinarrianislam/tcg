"""Test the beat encoder without summary features."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from preprocessing.tcg_tensor import fit, model as tcg
from models.cnn.train_tensor import CLASSES, LEADS, pack_batch
from models.transformer.train_transformer import BeatTransformer


VIEWS = ("parameters", "waveform")
GRID = np.linspace(fit.T_AX[0], fit.T_AX[-1], 30)
LR = 0.0003


def paired_inputs(ecg_id):
    with np.load(f"tcg_tensor_{ecg_id}.npz") as saved:
        if tuple(saved["leads"].tolist()) != LEADS:
            raise ValueError(f"Unexpected lead order for ECG {ecg_id}")
        t = saved["tensor"].astype(np.float32)

    if t.ndim != 4 or t.shape[:3] != (3, 10, 3) or not 1 <= t.shape[3] <= 64:
        raise ValueError(f"Unexpected tensor shape for ECG {ecg_id}: {t.shape}")
    
    n = t.shape[3]
    wave = np.empty((3, 30, n), dtype=np.float32)
    for lead in range(3):
        for beat in range(n):
            components = t[lead, :, :, beat].reshape(5, 2, 3)
            # Pair positive and negative values for each field before decoding.
            params = components.transpose(0, 2, 1).ravel().astype(np.float64)
            # fix extra offset at zero
            wave[lead, :, beat] = tcg.model_10cdf(GRID, np.r_[params, 0.0])

    if not np.isfinite(t).all() or not np.isfinite(wave).all():
        raise ValueError(f"Non-finite values in tensor or waveform for ECG {ecg_id}")
    
    return tuple(torch.from_numpy(a.reshape(90, n)) for a in (t, wave))



def prepare():
    rows = pd.read_csv("tensor_cohort_full_manifest.csv")
    completed = set(Path("tensor_cohort_completed.txt").read_text().split())
    rows = rows[rows.split.isin(["train", "validation"])
                & rows.ecg_id.astype(str).isin(completed)]

    train = rows.split.eq("train").to_numpy()
    assert rows.ecg_id.is_unique
    assert (train.sum(), (~train).sum()) == (17082, 2146)

    meta = pd.read_csv(tcg.DATA / "ptbxl_database.csv", index_col="ecg_id")
    assert meta.index.is_unique
    meta = meta.loc[rows.ecg_id]
    assert meta.patient_id.notna().all()
    assert meta.loc[train, "strat_fold"].between(1, 8).all()
    assert meta.loc[~train, "strat_fold"].eq(9).all()
    assert set(meta.loc[train, "patient_id"]).isdisjoint(meta.loc[~train, "patient_id"])

    data = {v: {"train": [], "validation": []} for v in VIEWS}
    for i, row in enumerate(rows.itertuples(), 1):
        label = CLASSES.index(row.label)
        for view, x in zip(VIEWS, paired_inputs(row.ecg_id)):
            data[view][row.split].append((x, label))
        if i == 1 or i % 1000 == 0 or i == len(rows):
            print(f"Prepared {i}/{len(rows)} ECGs")

    
    result = rows.loc[~train, ["ecg_id", "label"]].copy()
    result["patient_id"] = meta.loc[~train, "patient_id"].to_numpy()
    return data, result


def run(data, view, seed):
    # Learn separate scales for each view from training beats alone.
    beats = torch.cat([x for x, _ in data["train"]], dim=1)
    mean = beats.mean(1, keepdim=True)
    std = beats.std(1, keepdim=True, unbiased=False).clamp_min(1e-6)
    del beats

    x, mask, y = pack_batch(data["train"], mean, std)
    vx, vm, vy = pack_batch(data["validation"], mean, std)

    torch.manual_seed(seed)
    # Keep the batch order paired across views regardless of model initialization.
    order = torch.Generator().manual_seed(seed)
    net = BeatTransformer()

    # Keep the 48 encoder features and suppress the direct summary inputs.
    def hide_summaries(layer, args):
        args[0][:, 48:] = 0
    net.classifier.register_forward_pre_hook(hide_summaries)
    
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    best = -1

    for epoch in range(1, 21):
        net.train()
        for idx in torch.randperm(len(y), generator=order).split(32):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(net(x[idx], mask[idx]), y[idx])
            loss.backward()
            optimizer.step()

        net.eval()
        with torch.no_grad():
            p = torch.cat([
                net(a, b).softmax(1) for a, b in zip(vx.split(128), vm.split(128))
            ])
        if not torch.isfinite(p).all():
            raise ValueError(f"Non-finite predictions: {view}, seed{seed}")
        
        correct = int((p.argmax(1) == vy).sum())
        print(f"{view} seed {seed} epoch {epoch:02d} | {correct/len(vy):.2%}")
        if correct > best:
            best, best_epoch, best_p = correct, epoch, p.numpy().copy()

    
    print(f"BEST {view} seed {seed} | epoch {best_epoch} | {best}/{len(vy)}")
    return best_p

def main():
    print(f"Fold 9 comparison | Adam lr={LR} | seeds 0 & 1")
    data, result = prepare()
    names = np.asarray(CLASSES)
    actual = result.label.to_numpy()
    disease = actual != "NORM"

    for seed in (0, 1):
        hits = []
        for view in VIEWS:
            p = run(data[view], view, seed)
            pred = names[p.argmax(1)]
            hit = pred == actual
            hits.append(hit)
            result[f"{view}_seed{seed}"] = pred
            for j, label in enumerate(CLASSES):
                result[f"{view}_{seed}_p_{label}"] = p[:, j]


            print(f"RESULT {view} seed {seed} | accuracy {hit.mean():.2%}"
                  f" | disease diagnosis {hit[disease].sum()}/{disease.sum()}"
                  f" | false alarms {(~disease & ~hit).sum()}")
            
        
        a, b = hits
        print(f"PAIR {seed} | waveform fixed {(b & ~a).sum()}"
              f" | lost {(a & ~b).sum()} | net {b.sum() - a.sum():+d}")
        
    result.to_csv("encoderonly.csv", index=False)



if __name__ == "__main__":
    main()