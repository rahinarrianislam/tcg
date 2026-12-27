"""Visualize Transformer attention aligned with ECG waveforms."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd
import wfdb

from experiments.analytical import tensor_transformer as tt

OUT = Path("plots")
TARGET = "HYP"
SEED = 42
LEADS = ["II", "V1", "V5"]

with np.load(
    OUT / f"attention_{TARGET}_seed{SEED}.npz"
) as z:

    ecg_id = int(z["ecg_id"])
    temporal = z["temporal_attention"]
    pool = z["pooling_weights"]
    prediction = z["prediction"]
    actual = z["actual"]

n = len(pool)

assert temporal.shape == (2, 4, n, n)
assert np.isfinite(temporal).all()

np.testing.assert_allclose(
    temporal.sum(axis=-1), 1, atol=1e-5
)

np.testing.assert_allclose(
    pool.sum(), 1, atol=1e-5
)

# Recover the exact beat anchors used by AC7.
with np.load(
    f"tcg_tensor_{ecg_id}.npz"
) as z:

    peaks = z["qrs_samples"].astype(float)
    fs_tensor = int(z["sampling_hz"])

    assert int(z["ecg_id"]) == ecg_id
    assert tuple(z["leads"]) == tuple(LEADS)

assert fs_tensor == 360
assert len(peaks) == n
assert np.all(np.diff(peaks) > 0)

_, token_times = tt.load_record(ecg_id)

np.testing.assert_allclose(
    token_times,
    (peaks-peaks[0])/fs_tensor,
    atol=1e-6
)

# Locate the original PTB-XL recording.
databases = list(
    Path("ptb-xl").rglob("ptbxl_database.csv")
)

assert len(databases) == 1, databases

database = databases[0]

metadata = pd.read_csv(
    database
).set_index("ecg_id")

record = wfdb.rdrecord(
    str(
        database.parent
        / metadata.loc[ecg_id, "filename_hr"]
    )
)

lead_indices = [
    record.sig_name.index(lead)
    for lead in LEADS
]

waveforms = record.p_signal[:, lead_indices]

assert np.isfinite(waveforms).all()

units = [
    record.units[i]
    for i in lead_indices
]

assert all(u.lower() == "mv" for u in units), units

time = np.arange(len(waveforms)) / record.fs
anchors = peaks / fs_tensor

assert anchors[0] >= time[0]
assert anchors[-1] <= time[-1]

# Assign each token its midpoint-defined display interval.
edges = np.empty(n+1)

edges[1:-1] = (
    anchors[:-1] + anchors[1:]
) / 2

edges[0] = max(
    time[0],
    anchors[0] - (anchors[1]-anchors[0])/2
)

edges[-1] = min(
    time[-1],
    anchors[-1] + (anchors[-1]-anchors[-2])/2
)

assert np.all(np.diff(edges) > 0)

# Piecewise coordinate transform: equal-width beat tokens.
# This is not a uniformly sampled physical time axis.
visible = (
    (time >= edges[0])
    & (time <= edges[-1])
)

beat_x = np.interp(
    time[visible],
    edges,
    np.arange(n+1)-0.5
)

anchor_x = np.interp(
    anchors,
    edges,
    np.arange(n+1)-0.5
)

# Final transformer layer, averaged across heads.
attention = temporal[-1].mean(axis=0)

relative_attention = np.log2(
    np.maximum(attention*n, 1e-8)
)

relative_pool = np.log2(
    np.maximum(pool*n, 1e-8)
)


# Independent, symmetric log2 scales without clipping.
def attention_limit(values):
    return max(
        0.25,
        np.ceil(
            np.abs(values).max() * 4
        ) / 4
    )

limit = attention_limit(relative_attention)
pool_limit = attention_limit(relative_pool)


CMAP = plt.get_cmap("Blues")

norm = TwoSlopeNorm(
    vmin=-limit,
    vcenter=0,
    vmax=limit
)

pool_norm = TwoSlopeNorm(
    vmin=-pool_limit,
    vcenter=0,
    vmax=pool_limit
)

INK = "#20252B"
NAVY = "#171717"
GRAY = "#68727C"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial", "Helvetica", "DejaVu Sans"
    ],
    "font.size": 10,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "figure.facecolor": "white"
})

fig = plt.figure(figsize=(12, 8))

LEFT = 0.13
WIDTH = 0.73

# Three measured ECG leads share the beat-token axis.
amplitude = np.max(
    np.abs(waveforms[visible])
)

for j, lead in enumerate(LEADS):

    ax = fig.add_axes([
        LEFT,
        0.835-j*0.075,
        WIDTH,
        0.065
    ])

    ax.plot(
        beat_x,
        waveforms[visible, j],
        color=NAVY,
        linewidth=1.0
    )

    for boundary in np.arange(n+1)-0.5:

        ax.axvline(
            boundary,
            color="#E1E3E6",
            linewidth=0.65,
            zorder=0
        )

    for anchor in anchor_x:

        ax.axvline(
            anchor,
            color="#B5BAC2",
            linestyle=":",
            linewidth=0.65,
            zorder=0
        )

    ax.set_xlim(-0.5, n-0.5)
    ax.set_ylim(-amplitude*1.08, amplitude*1.08)

    ax.set_ylabel(
        lead,
        rotation=0,
        labelpad=17,
        fontweight="medium"
    )

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    if j == 0:




        # Calibration outside the waveform region.
        scale = 1.0

        ax.plot(
            [n-0.30, n-0.30],
            [-scale/2, scale/2],
            color=INK,
            linewidth=1.3,
            clip_on=False
        )

        ax.text(
            n-0.18, 0,
            "1 mV",
            fontsize=8,
            va="center",
            clip_on=False
        )

# Main attention matrix.
ax = fig.add_axes([
    LEFT, 0.265, WIDTH, 0.405
])

im = ax.imshow(
    relative_attention,
    cmap=CMAP,
    norm=norm,
    interpolation="nearest",
    aspect="auto"
)

ax.set_xticks([])
ax.set_yticks(
    np.arange(n),
    np.arange(1, n+1)
)

ax.set_ylabel("Query beat")

ax.set_title(
    "Temporal self-attention (layer 2)",
    loc="left",
    fontsize=11,
    pad=8
)

ax.set_xticks(
    np.arange(n+1)-0.5,
    minor=True
)

ax.set_yticks(
    np.arange(n+1)-0.5,
    minor=True
)

ax.grid(
    which="minor",
    color="white",
    linewidth=0.25,
    alpha=0.8
)

ax.tick_params(
    which="both",
    length=0
)

for spine in ax.spines.values():
    spine.set_visible(False)

# Pooling strip: identical color normalization.
ax_pool = fig.add_axes([
    LEFT, 0.180, WIDTH, 0.055
])

pool_im = ax_pool.imshow(
    relative_pool[None, :],
    cmap=CMAP,
    norm=pool_norm,
    aspect="auto",
    interpolation="nearest"
)

ax_pool.set_yticks(
    [0], ["Pooling"]
)

ax_pool.set_xticks(
    np.arange(n),
    np.arange(1, n+1)
)

ax_pool.set_xlabel("Key beat token")

ax_pool.tick_params(length=0)

for i, value in enumerate(pool):

    v = relative_pool[i]

    ax_pool.text(
        i, 0,
        f"{value:.1%}",
        ha="center",
        va="center",
        fontsize=9,
        color="white" if pool_norm(v) > 0.65 else INK
    )

for spine in ax_pool.spines.values():
    spine.set_visible(False)


# Independent quantitative colorbars.
cax = fig.add_axes([
    0.900, 0.265, 0.013, 0.405
])

ticks = np.linspace(-limit, limit, 5)

cb = fig.colorbar(
    im,
    cax=cax,
    ticks=ticks
)

cb.set_ticklabels([
    f"{2.0**t:.2f}×"
    for t in ticks
])

cb.set_label(
    "Relative to uniform",
    labelpad=9,
    fontsize=9
)

cb.ax.tick_params(
    length=2,
    labelsize=8
)

cb.outline.set_visible(False)

# Pooling scale, placed beside its corresponding strip.
pool_cax = fig.add_axes([
    0.900, 0.155, 0.065, 0.016
])

pool_cb = fig.colorbar(
    pool_im,
    cax=pool_cax,
    orientation="horizontal",
    ticks=[-pool_limit, 0, pool_limit]
)

pool_cb.set_ticklabels([
    f"{2.0**(-pool_limit):.2g}×",
    "1×",
    f"{2.0**pool_limit:.2g}×"
])

pool_cb.ax.tick_params(
    length=2,
    labelsize=7
)

pool_cb.outline.set_visible(False)

pool_cax.set_title(
    "Relative to uniform",
    fontsize=7,
    pad=5
)

c = list(tt.CLASSES).index(TARGET)

fig.text(
    LEFT, 0.965,
    f"PTB-XL {ecg_id}  |  {TARGET}  |  AC7",
    fontsize=12,
    fontweight="medium"
)

fig.text(
    LEFT, 0.938,
    f"Seed {SEED} · "
    f"Predicted HYP probability {prediction[c]:.3f}"
    f" · {n} beat tokens",
    fontsize=9,
    color=GRAY
)

fig.text(
    LEFT, 0.055,
    "Waveforms aligned to equal-width beat intervals; "
    "horizontal spacing is not elapsed time.",
    fontsize=8,
    color=GRAY
)

fig.text(
    LEFT, 0.032,
    "Final-layer attention averaged across four heads. "
    "Pooling and temporal attention use independent color scales.",
    fontsize=8,
    color=GRAY
)

for ext in ["pdf", "svg", "png"]:

    fig.savefig(
        OUT / f"transformer_temporal_refined.{ext}",
        bbox_inches="tight",
        pad_inches=0.10
    )

plt.close(fig)

print("\n=== ECG-ALIGNED ATTENTION ===")
print("ECG:", ecg_id)
print("Target:", TARGET)
print("Seed:", SEED)
print("Beat tokens:", n)
print("Measured sampling rate:", record.fs)
print("Tensor sampling rate:", fs_tensor)
print("HYP probability:", prediction[c])
print("Actual HYP:", actual[c])
print("QRS anchors (seconds):", anchors)
print("Pooling weights:", pool)
print("Maximum pooling weight:", pool.max())

print("\nPASS | Original token ordering verified")
print("PASS | Attention normalization verified")
print("SAVED | plots/transformer_temporal_refined")
