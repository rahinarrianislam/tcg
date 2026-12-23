import ast
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.signal import butter, filtfilt, iirnotch, resample_poly
from torch import nn

from preprocessing.tcg_tensor import fit, model

LEADS = ("II", "V1", "V5")
CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")
CACHE = Path("paired_median_ii_v1_v5.npz")


def load_cnn_architecture():
    # load cnn_3lead_v1.py block & net definitions
    source = Path("models/cnn/cnn_3lead_v1.py").read_text()
    classes = [
        node for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name in {"Block", "Net"}
    ]
    if len(classes) != 2:
        raise ValueError("Expected Block and Net in cnn_3lead_v1.py.")
    namespace = {"torch": torch, "nn": nn}
    module = ast.Module(body=classes, type_ignores=[])
    exec(compile(module, "models/cnn/cnn_3lead_v1.py", "exec"), namespace)
    return namespace["Net"]

def paired_beats(ecg_id, record_path):
    with np.load(f"tcg_tensor_{ecg_id}.npz") as saved:
        if tuple(saved["leads"].tolist()) != LEADS:
            raise ValueError(f"Unexpected lead order for ECG {ecg_id}")
        tensor = saved["tensor"]
        baseline = saved["baseline_mV"]
        peaks = saved["qrs_samples"]
        reference = saved["rmse_mV"]
        fs = int(saved["sampling_hz"].item())

    # recreate continuous measured signal
    signal, header = wfdb.rdsamp(str(record_path))
    columns = [header["sig_name"].index(lead) for lead in LEADS]
    source_fs = int(header["fs"])
    g = gcd(source_fs, fs)
    signal = resample_poly(signal[:, columns], fs // g, source_fs // g, axis=0)
    b, a = iirnotch(50.0, 30.0, fs)
    signal = filtfilt(b, a, signal, axis=0)
    b, a = butter(1, [0.5, 45.0], btype="bandpass", fs=fs)
    signal = filtfilt(b, a, signal, axis=0)

    measured = np.stack([
        signal[p - fit.PRE : p + fit.POST].T for p in peaks
    ])
    rebuilt = np.empty_like(measured)
    for beat_idx in range(len(peaks)):
        for lead_idx in range(len(LEADS)):
            components = tensor[lead_idx, :, :, beat_idx]
            waves = components.reshape(5, 2, 3).transpose(0, 2, 1)
            params = np.r_[waves.ravel(), baseline[lead_idx, beat_idx]]
            rebuilt[beat_idx, lead_idx] = model.model_10cdf(fit.T_AX, params)

    # identify wrong sample window/filt/lead order/param order
    errors = np.sqrt(np.mean((measured - rebuilt) ** 2, axis=2)).T
    np.testing.assert_allclose(
        errors, reference, rtol=1e-4, atol=1e-7, err_msg=f"ECG {ecg_id}"
    )
    return np.stack([np.median(measured, axis=0), np.median(rebuilt, axis=0)])


def prepare():
    records = pd.read_csv(model.DATA / "ptbxl_database.csv", index_col="ecg_id")
    manifest = pd.read_csv("tensor_cohort_full_manifest.csv")
    completed = set(Path("tensor_cohort_completed.txt").read_text().splitlines())
    rows = manifest.loc[
        manifest["split"].isin(["train", "validation"])
        & manifest["ecg_id"].astype(str).isin(completed)
    ]

    x = np.empty((len(rows), 2, len(LEADS), len(fit.T_AX)), dtype=np.float32)
    for i, row in enumerate(rows.itertuples(index=False)):
        path = model.DATA / records.at[row.ecg_id, "filename_hr"]
        x[i] = paired_beats(row.ecg_id, path)
        if (i + 1) % 100 == 0 or i == 0:
            print(f"Prepared {i + 1}/{len(rows)} ECGs", flush=True)

    
    y = np.array([CLASSES.index(label) for label in rows["label"]])
    temporary = CACHE.with_suffix(".tmp.npz")
    np.savez(temporary, x=x, y=y, train=rows["split"].eq("train").to_numpy())
    temporary.replace(CACHE)


def train_one(net_class, x, y, train, name, seed=0, stop_epoch=None):
    # reset seed so inputs get same initialization & batch order
    torch.manual_seed(seed)
    x_train = torch.from_numpy(x[train])
    x_val = torch.from_numpy(x[~train])
    y_train = torch.from_numpy(y[train]).long()
    y_val = torch.from_numpy(y[~train]).long()

    mean = x_train.mean(dim=(0,2), keepdim=True)
    std = x_train.std(dim=(0,2), keepdim=True, unbiased=False).clamp_min(1e-6)
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std

    net = net_class(cin=len(LEADS))
    counts = torch.bincount(y_train, minlength=len(CLASSES))
    loss_fn = nn.CrossEntropyLoss(weight=len(y_train) / (len(CLASSES) * counts))
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    best_correct = None

    for epoch in range(1, 13):
        net.train()
        for idx in torch.randperm(len(y_train)).split(128):
            if len(idx) < 2:
                continue
            optimizer.zero_grad()
            loss = loss_fn(net(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()

        net.eval()
        with torch.no_grad():
            probabilities = torch.cat([net(batch).softmax(1) for batch in x_val.split(512)])
            pred = probabilities.argmax(1)
        correct = pred.eq(y_val)
        if epoch == stop_epoch:
            return net, mean, std, probabilities.numpy()
        if best_correct is None or correct.sum() > best_correct.sum():
            best_correct = correct.clone()
            best_epoch = epoch
            best_probabilities = probabilities.clone()
        print(f"{name} epoch {epoch:02}: {correct.float().mean():.2%}", flush=True)


    print(f"{name} best epoch {best_epoch}: {best_correct.sum()}/{len(y_val)} correct")
    return best_probabilities.numpy()


if __name__ == "__main__":
    net_class = load_cnn_architecture()
    if not CACHE.exists():
        prepare()
    with np.load(CACHE) as saved:
        x, y, train = saved["x"], saved["y"], saved["train"]


    print(f"Training ECGs: {train.sum()} | validation ECGs: {(~train).sum()}")
    measured = train_one(net_class, x[:, 0], y, train, "Measured")
    rebuilt = train_one(net_class, x[:, 1], y, train, "Reconstructed")

    measured = measured.argmax(axis=1) == y[~train]
    rebuilt = rebuilt.argmax(axis=1) == y[~train]


    print(f"Measured correct / reconstructed wrong: {(measured & ~rebuilt).sum()}")
    print(f"Reconstructed correct / measured wrong: {(rebuilt & ~measured).sum()}")
