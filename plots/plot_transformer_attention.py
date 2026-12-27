"""Visualize Transformer attention distributions."""

from pathlib import Path
import sys
import math

sys.path.insert(0, str(Path.cwd()))

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from experiments.analytical import tensor_transformer as tt

ROOT = Path("results/analytical_transformer_v1")
OUT = Path("plots")
OUT.mkdir(parents=True, exist_ok=True)

runs = list(ROOT.rglob("AC7_ensemble.npz"))

if len(runs) != 1:
    raise RuntimeError(f"Expected one completed AC7 run: {runs}")

RUN = runs[0].parent
SEED = 42
LEADS = ["II", "V1", "V5"]
CLASSES = list(tt.CLASSES)

checkpoint = RUN / "models" / f"AC7_seed{SEED}.pt"

if not checkpoint.exists():
    raise FileNotFoundError(checkpoint)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.linewidth": 0.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "#111111",
})

CMAP = LinearSegmentedColormap.from_list(
    "academic_blues",
    ["#F7F9FC", "#E1EAF3", "#C3D5E8",
     "#9DBBD7", "#709BC2", "#477DA9",
     "#285D8B", "#153F68", "#082746"]
)

# Restore the original trained model.
state = torch.load(
    checkpoint,
    map_location="cpu",
    weights_only=True
)

model = tt.TensorClassifier(
    "AC7", state["mean"], state["std"]
)

model.load_state_dict(state, strict=True)
model.eval()

torch.set_num_threads(2)

with np.load(RUN / "AC7_ensemble.npz") as z:
    ids = z["ecg_id"]
    actual = z["actual"]
    eligible = z["eligible"]
    probabilities = z["probabilities"]
    seeds = z["seeds"]
    seed_index = np.flatnonzero(seeds == SEED).item()
    seed_probabilities = z["seed_probabilities"][seed_index]

# Capture actual attention from the original forward-pass inputs.
captured = {}


def capture_lead(module, args):
    x, morphology = args

    batch, beats, leads, dim = x.shape

    tokens = x.reshape(batch * beats, leads, dim)

    qkv = module.qkv(
        module.norm(tokens)
    ).reshape(
        batch * beats,
        leads,
        3,
        module.heads,
        module.head_dim
    )

    q, k, v = qkv.permute(
        2, 0, 3, 1, 4
    ).unbind(0)

    logits = (
        q @ k.transpose(-1, -2)
    ) / math.sqrt(module.head_dim)

    morphology = F.normalize(
        morphology.reshape(batch * beats, leads, -1),
        dim=-1,
        eps=1e-6
    )

    similarity = morphology @ morphology.transpose(-1, -2)

    logits = logits + (
        module.bias_strength[None, :, None, None]
        * similarity[:, None, :, :]
    )

    attention = logits.softmax(dim=-1)

    captured["lead"] = attention.reshape(
        batch, beats, module.heads, leads, leads
    ).detach().cpu().numpy()


def temporal_hook(index):
    def hook(layer, args, kwargs):
        x = args[0]

        # The original encoder uses norm_first=True.
        normalized = layer.norm1(x)

        _, weights = layer.self_attn(
            normalized,
            normalized,
            normalized,
            key_padding_mask=kwargs.get("src_key_padding_mask"),
            attn_mask=kwargs.get("src_mask"),
            need_weights=True,
            average_attn_weights=False
        )

        captured[f"temporal_{index}"] = (
            weights.detach().cpu().numpy()
        )

    return hook


def capture_pool(module, args, output):
    captured["pool"] = (
        output.squeeze(-1)
        .softmax(dim=1)
        .detach().cpu().numpy()
    )


hooks = [
    model.lead_attention.register_forward_pre_hook(
        capture_lead
    ),
    model.pool_score.register_forward_hook(
        capture_pool
    )
]

for i, layer in enumerate(model.temporal):
    hooks.append(
        layer.register_forward_pre_hook(
            temporal_hook(i),
            with_kwargs=True
        )
    )

examples = []

for j, label in enumerate(CLASSES):
    # Select a typical correctly detected positive example.
    candidates = np.flatnonzero(
        eligible[:, j]
        & (actual[:, j] == 1)
        & (seed_probabilities[:, j] >= 0.5)
    )

    if not len(candidates):
        raise RuntimeError(f"No eligible positives for {label}")

    order = candidates[
        np.argsort(seed_probabilities[candidates, j])
    ]

    idx = order[len(order) // 2]
    ecg_id = int(ids[idx])

    x, times = tt.load_record(ecg_id)

    x = torch.from_numpy(x).unsqueeze(0)
    times = torch.from_numpy(times).unsqueeze(0)
    mask = torch.ones(
        (1, x.shape[1]), dtype=torch.bool
    )

    captured.clear()

    with torch.no_grad():
        prediction = model(
            x, times, mask
        ).sigmoid().numpy()[0]

    # Confirm that checkpoint inference reproduces saved results.
    error = np.max(
        np.abs(prediction - seed_probabilities[idx])
    )

    if error > 5e-4:
        raise RuntimeError(
            f"Prediction mismatch for ECG {ecg_id}: {error}"
        )

    lead = captured["lead"][0]
    temporal = np.stack([
        captured["temporal_0"][0],
        captured["temporal_1"][0]
    ])
    pool = captured["pool"][0]

    for array in [lead, temporal, pool]:
        assert np.isfinite(array).all()
        assert (array >= 0).all()

    np.testing.assert_allclose(
        lead.sum(axis=-1), 1, atol=1e-5
    )
    np.testing.assert_allclose(
        temporal.sum(axis=-1), 1, atol=1e-5
    )
    np.testing.assert_allclose(
        pool.sum(), 1, atol=1e-5
    )

    examples.append({
        "class": label,
        "ecg_id": ecg_id,
        "prediction": float(prediction[j]),
        "lead": lead,
        "temporal": temporal,
        "pool": pool
    })

    print(
        f"PASS | {label} | ECG {ecg_id} | "
        f"beats={len(pool)} | "
        f"prediction error={error:.8f}"
    )

    np.savez_compressed(
        OUT / f"attention_{label}_seed{SEED}.npz",
        ecg_id=ecg_id,
        lead_attention=lead,
        temporal_attention=temporal,
        pooling_weights=pool,
        prediction=prediction,
        actual=actual[idx],
        seed=SEED
    )

for hook in hooks:
    hook.remove()


def save(fig, name):
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(
            OUT / f"{name}.{ext}",
            bbox_inches="tight",
            pad_inches=0.08
        )
    plt.close(fig)
    print(f"SAVED | {name}")


# Figure 1: cross-lead attention across diagnostic examples.
fig, axes = plt.subplots(
    5, 4,
    figsize=(7.2, 8.5),
    layout="constrained"
)

for i, example in enumerate(examples):
    # Average across beats, retaining individual heads.
    matrix = example["lead"].mean(axis=0)

    for h in range(4):
        ax = axes[i, h]

        im = ax.imshow(
            matrix[h],
            cmap=CMAP,
            vmin=0, vmax=1
        )

        ax.set_xticks(range(3), LEADS)
        ax.set_yticks(range(3), LEADS)

        if i == 0:
            ax.set_title(f"Head {h+1}")

        if h == 0:
            ax.set_ylabel(
                f'{example["class"]}\n'
                f'ECG {example["ecg_id"]}'
            )

        for r in range(3):
            for c in range(3):
                value = matrix[h, r, c]

                ax.text(
                    c, r, f"{value:.2f}",
                    ha="center", va="center",
                    fontsize=8,
                    color="white" if value > 0.65
                    else "#111111"
                )

        ax.tick_params(length=0)

fig.colorbar(
    im, ax=axes.ravel().tolist(),
    shrink=0.65,
    label="Attention probability"
)

save(fig, "transformer_cross_lead_attention")


# Figure 2: temporal attention and beat pooling.
fig, axes = plt.subplots(
    3, 5,
    figsize=(10, 6.4),
    layout="constrained"
)

for i, example in enumerate(examples):
    temporal = example["temporal"].mean(axis=1)
    pool = example["pool"]
    n = len(pool)

    for layer in range(2):
        ax = axes[layer, i]

        im = ax.imshow(
            temporal[layer],
            cmap=CMAP,
            vmin=0, vmax=1,
            interpolation="nearest",
            aspect="equal"
        )

        ticks = np.unique(
            np.linspace(0, n-1, min(n, 4), dtype=int)
        )

        ax.set_xticks(ticks, ticks+1)
        ax.set_yticks(ticks, ticks+1)

        if layer == 0:
            ax.set_title(
                f'{example["class"]}\n'
                f'ECG {example["ecg_id"]}'
            )

        if i == 0:
            ax.set_ylabel(
                f'Layer {layer+1}\nQuery beat'
            )

        if layer == 1:
            ax.set_xlabel("Key beat")

    ax = axes[2, i]

    ax.bar(
        np.arange(1, n+1),
        pool,
        color="#477DA9",
        width=0.75
    )

    ax.axhline(
        1/n,
        color="#777777",
        linestyle="--",
        linewidth=0.7
    )

    ax.set_xlabel("Beat")
    ax.set_ylim(0, 1)

    if i == 0:
        ax.set_ylabel("Pooling weight")

    ax.spines[["top", "right"]].set_visible(False)

fig.colorbar(
    im, ax=axes[:2, :].ravel().tolist(),
    shrink=0.75,
    label="Attention probability"
)

save(fig, "transformer_temporal_attention")

pd.DataFrame([
    {
        "class": e["class"],
        "ecg_id": e["ecg_id"],
        "prediction": e["prediction"],
        "beats": len(e["pool"]),
        "seed": SEED
    }
    for e in examples
]).to_csv(
    OUT / "attention_examples.csv",
    index=False
)

print("\nDONE | Attention extraction verified")
