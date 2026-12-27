"""Visualize the geometry of the TCG decoder."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from experiments.decoder_geometry.geometry import (
    decode, basis
)

ROOT = Path("results/ac11_exact_symmetry")
z = np.load(ROOT / "symmetry_candidates.npz")

p0 = z["original_parameters"]
p1 = z["transformed_parameters"]

before = z["original_probabilities"]
after = z["transformed_probabilities"]

classes = z["classes"]
time = z["time_ms"]

# Recover the original parameter-bound screen.
t = p1[..., 24:30].reshape(-1, 3, 2, 3)

lo = np.array([
    [-6, 110, 5],
    [-6, 110, 5]
])

hi = np.array([
    [6, 460, 120],
    [6, 460, 150]
])

within = (
    (t >= lo - 1e-8) &
    (t <= hi + 1e-8)
).all(axis=(2, 3))

mask = within.all(axis=1)

assert within.sum() == 5839
assert mask.sum() == 1601

delta = np.abs(after - before)
flips = (before >= .5) != (after >= .5)

np.testing.assert_array_equal(
    flips[:, mask].sum(axis=(1, 2)),
    [136, 132, 130]
)

np.testing.assert_allclose(
    decode(p0[mask]),
    decode(p1[mask]),
    atol=1e-12,
    rtol=0
)

# Select the largest observed AC8 probability change.
kind = 1
scores = delta[kind].copy()
scores[~mask] = -np.inf

i, j = np.unravel_index(
    scores.argmax(), scores.shape
)

ecg_id = z["ecg_id"][i]

a = p0[i]
b = p1[i]

wave0 = decode(a)
wave1 = decode(b)

components0 = a[:, :30].reshape(3, 10, 3)
components1 = b[:, :30].reshape(3, 10, 3)

c0 = basis(components0) * components0[..., 0, None]
c1 = basis(components1) * components1[..., 0, None]

# Show the lead with the largest parameter exchange.
lead = np.argmax(
    np.linalg.norm(
        components0[:, 8:10] -
        components1[:, 8:10],
        axis=(1, 2)
    )
)

leads = ["II", "V1", "V5"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial", "Helvetica", "DejaVu Sans"
    ],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": .7,
    "xtick.major.width": .7,
    "ytick.major.width": .7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white"
})

BLUE = "#2166AC"
LIGHT = "#91BFDB"
NAVY = "#18354F"
GRAY = "#77838E"

fig = plt.figure(figsize=(12.8, 7.4))

gs = fig.add_gridspec(
    3, 4,
    height_ratios=[1.15, 1.35, 1.1],
    left=.075, right=.945,
    bottom=.10, top=.91,
    hspace=.95, wspace=.65
)

def panel(ax, letter, title):
    ax.annotate(
        letter,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(0, 14),
        textcoords="offset points",
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="baseline",
        annotation_clip=False
    )

    ax.annotate(
        title,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(19, 14),
        textcoords="offset points",
        fontsize=10,
        ha="left",
        va="baseline",
        annotation_clip=False
    )

# Original and transformed signed components.
for k, comp in enumerate([c0, c1]):

    ax = fig.add_subplot(gs[0, k*2:k*2+2])

    ax.plot(
        time, comp[lead, 8],
        color=BLUE, lw=1.7,
        label="Signed CDF T+"
    )

    ax.plot(
        time, comp[lead, 9],
        color=LIGHT, lw=1.7,
        linestyle="--",
        label="Signed CDF T−"
    )

    ax.plot(
        time, comp[lead, 8:10].sum(0),
        color="black", lw=1.3,
        label="Combined T wave"
    )

    ax.axhline(0, color="#CCCCCC", lw=.6)
    ax.set_xlim(80, 540)
    ax.set_xlabel("Time from QRS anchor (ms)")
    ax.set_ylabel("Voltage (mV)")

    panel(
        ax, ["a", "b"][k],
        ["Original parameterization",
         "Equivalent parameterization"][k]
        + f" | Lead {leads[lead]}"
    )

    params = [components0, components1][k][lead, 8:10]

    parameter_text = "\n".join(
        f"T{sign}: ({w:+.3f}, {m:.1f}, {sigma:.1f})"
        for sign, (w, m, sigma)
        in zip(["+", "−"], params)
    )

    ax.text(
        .98, .04, parameter_text,
        transform=ax.transAxes,
        ha="right", va="bottom",
        fontsize=7.5, color=NAVY,
        linespacing=1.5
    )

    if k == 0:
        ax.legend(
            frameon=False, fontsize=8,
            loc="upper right"
        )
        limits = ax.get_ylim()
    else:
        ax.set_ylim(limits)

# Full reconstructed ECG overlap.
ax = fig.add_subplot(gs[1, :])

offset = 1.25 * max(
    np.ptp(wave0, axis=1).max(), .1
)

for l in range(3):

    shift = (2-l)*offset

    ax.plot(
        time, wave0[l]+shift,
        color="black", lw=1.3
    )

    ax.plot(
        time, wave1[l]+shift,
        color=BLUE, lw=1,
        linestyle=(0, (3, 3))
    )

    ax.text(
        time[0]-12, shift,
        leads[l],
        ha="right", va="center",
        fontweight="bold"
    )

ax.set_xlim(time[0], time[-1])
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("Time from QRS anchor (ms)")

panel(
    ax, "c",
    f"Identical reconstructed ECG | PTB-XL {ecg_id}"
)

ax.legend(
    handles=[
        Line2D([0], [0], color="black",
               label="Original"),
        Line2D([0], [0], color=BLUE,
               linestyle="--",
               label="Transformed")
    ],
    frameon=False, loc="upper right",
    ncol=2
)

err = np.max(np.abs(wave0-wave1))

ax.text(
    .99, 1.035,
    f"Maximum waveform difference: {err:.2e} mV",
    transform=ax.transAxes,
    ha="right", va="bottom",
    fontsize=8, color=GRAY
)

# Voltage calibration marker.
calibration = 0.5
x_cal = time[-1] + 12
y_cal = wave0[2].min()

ax.plot(
    [x_cal, x_cal],
    [y_cal, y_cal + calibration],
    color="black", lw=1.4,
    clip_on=False
)

ax.text(
    x_cal + 7,
    y_cal + calibration / 2,
    "0.5 mV",
    rotation=90,
    ha="center", va="center",
    fontsize=8,
    clip_on=False
)

# Actual recording-level prediction changes.
ax = fig.add_subplot(gs[2, :2])

for k, label in enumerate(classes):

    u = before[kind, i, k]
    v = after[kind, i, k]

    color = BLUE if k == j else GRAY

    ax.plot(
        [u, v], [k, k],
        color=color, lw=1.6
    )

    ax.scatter(
        u, k, s=38, color=color,
        zorder=3
    )

    ax.scatter(
        v, k, s=38,
        facecolor="white",
        edgecolor=color,
        linewidth=1.5, zorder=4
    )

u = before[kind, i, j]
v = after[kind, i, j]

ax.annotate(
    f"{u:.3f}",
    (u, j),
    xytext=(0, 10),
    textcoords="offset points",
    ha="center", va="bottom",
    fontsize=9, color=BLUE,
    fontweight="bold"
)

ax.annotate(
    f"{v:.3f}",
    (v, j),
    xytext=(0, 10),
    textcoords="offset points",
    ha="center", va="bottom",
    fontsize=9, color=BLUE,
    fontweight="bold"
)

ax.axvline(
    .5, color="#999999",
    linestyle="--", lw=.8
)

ax.text(
    .51, .97, "Decision threshold",
    transform=ax.get_xaxis_transform(),
    fontsize=7.5, color=GRAY,
    va="top"
)

ax.set_yticks(range(5), classes)
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("Predicted probability")

panel(ax, "d", "Diagnostic response | AC8")

ax.legend(
    handles=[
        Line2D([0], [0], marker="o",
               color=BLUE, linestyle="none",
               label="Original"),
        Line2D([0], [0], marker="o",
               markerfacecolor="white",
               color=BLUE, linestyle="none",
               label="Transformed")
    ],
    frameon=False, fontsize=8,
    loc="upper right"
)

# Cohort-level class decision changes.
ax = fig.add_subplot(gs[2, 2:])

# Original AC11 terminal results.
ac11_counts = np.array([
    [19, 9, 41, 40, 27],
    [15, 8, 33, 56, 20],
    [13, 9, 34, 55, 19]
])

np.testing.assert_array_equal(
    flips[:, mask].sum(axis=1),
    ac11_counts
)

rates = 100 * ac11_counts / 1601

im = ax.imshow(
    rates, cmap="Blues",
    vmin=0, vmax=4,
    aspect="auto"
)

ax.set_xticks(range(5), classes)
ax.set_yticks(
    range(3), ["Control", "AC8", "AC9"]
)

for r in range(3):
    for c in range(5):
        value = rates[r, c]
        ax.text(
            c, r, f"{value:.2f}%",
            ha="center", va="center",
            color="white" if value > 2.5
            else NAVY,
            fontsize=9
        )

for spine in ax.spines.values():
    spine.set_visible(False)

ax.tick_params(length=0)

panel(
    ax, "e",
    "Decision changes across 1,601 ECGs"
)

cb = fig.colorbar(
    im, ax=ax, fraction=.035,
    pad=.04
)

cb.set_label("Flip rate (%)")
cb.outline.set_visible(False)

fig.text(
    .075, .025,
    "Parameter triplets: weight (mV), midpoint (ms), "
    "spread (ms). Cohort results: original AC11.",
    fontsize=8, color=GRAY
)

# Save only the definitive figure.
out = Path("plots/decoder_geometry_identifiability")

for ext in ["pdf", "svg", "png"]:
    fig.savefig(
        out.with_suffix(f".{ext}"),
        dpi=600, bbox_inches="tight"
    )

plt.close(fig)

print("\n=== SELECTED RECORDING ===")
print("ECG:", ecg_id)
print("Component lead:", leads[lead])
print("Model: AC8")
print("Largest-change class:", classes[j])
print("Original probability:", before[kind, i, j])
print("Transformed probability:", after[kind, i, j])
print("Maximum waveform difference:", err)

print("\n=== COHORT RESULTS ===")

for k, name in enumerate(["Control", "AC8", "AC9"]):
    print(
        name,
        "Mean absolute change:",
        delta[k, mask].mean(),
        "Decision flips:",
        flips[k, mask].sum()
    )

print("\nSaved:", out)
