"""Visualize diagnostic information preservation results."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FixedLocator, FixedFormatter

root = Path(
    "results/information_preservation_v1/"
    "2d8c91ef16f627f85fb7"
)

# Load the precomputed validation-cohort wavelet power summaries.
with np.load(root / "wavelet_preservation.npz") as z:
    db = z["power_db"]
    frequencies = z["frequencies_hz"]
    time = z["time_ms"]
    leads = z["leads"]
    n = len(z["ecg_id"])
    patients = len(np.unique(z["patient_id"]))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial", "Helvetica", "DejaVu Sans"
    ],
    "font.size": 10,
    "axes.linewidth": .5,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white"
})

fig, axes = plt.subplots(
    3, 3,
    figsize=(12.4, 6.5),
    sharex=True,
    sharey=True
)

fig.subplots_adjust(
    left=.105,
    right=.985,
    top=.925,
    bottom=.22,
    wspace=.035,
    hspace=.13
)

# Use a common decibel scale for direct comparison across panels.
norm = Normalize(-50, 0)

titles = [
    "Measured",
    "Reconstructed",
    "Residual"
]

# Arrange leads by row and measured, reconstructed and residual signals by column.
for r in range(3):
    for c in range(3):

        ax = axes[r, c]

        im = ax.pcolormesh(
            time,
            frequencies,
            db[c, r],
            cmap="Blues",
            norm=norm,
            shading="auto",
            rasterized=True
        )

        # Use logarithmic frequency spacing to display the ECG frequency range.
        ax.set_yscale("log")
        ax.set_ylim(5, 100)
        ax.set_xlim(time[0], time[-1])

        ax.yaxis.set_major_locator(
            FixedLocator([5, 10, 20, 50, 100])
        )

        ax.yaxis.set_major_formatter(
            FixedFormatter(["5", "10", "20", "50", "100"])
        )

        ax.set_xticks([-200, 0, 200, 400])
        ax.minorticks_off()

        ax.tick_params(
            axis="both",
            length=2.5,
            width=.5,
            labelsize=9,
            pad=3,
            colors="#394957",
            left=c == 0,
            labelleft=c == 0,
            bottom=r == 2,
            labelbottom=r == 2
        )

        for spine in ax.spines.values():
            spine.set_color("#B8C5D0")
            spine.set_linewidth(.45)

        # Mark the common QRS alignment reference.
        ax.axvline(
            0,
            color="white",
            lw=.65,
            linestyle=(0, (2, 3)),
            alpha=.8
        )

        # Approximate Morlet edge-effect boundaries.
        edge = np.sqrt(1.5) * 1000 / frequencies

        ax.plot(
            time[0] + edge,
            frequencies,
            color="#536779",
            lw=.8,
            linestyle=":"
        )

        ax.plot(
            time[-1] - edge,
            frequencies,
            color="#536779",
            lw=.8,
            linestyle=":"
        )

        if r == 0:
            ax.set_title(
                titles[c],
                fontsize=13,
                fontweight="medium",
                pad=9
            )

        if c == 0:
            ax.text(
                -.18, .5, leads[r],
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold"
            )

fig.text(
    .018, .57,
    "Frequency (Hz)",
    rotation=90,
    ha="center",
    va="center",
    fontsize=10
)

fig.text(
    .545, .165,
    "Time from QRS anchor (ms)",
    ha="center",
    fontsize=10
)

# One shared horizontal colorbar.
cax = fig.add_axes([
    .34, .115, .40, .017
])

cb = fig.colorbar(
    im,
    cax=cax,
    orientation="horizontal",
    ticks=[-50, -40, -30, -20, -10, 0],
    extend="min"
)

cb.outline.set_visible(False)
cb.ax.tick_params(
    length=2,
    labelsize=8,
    width=.5,
    pad=3
)

cb.set_label(
    "Wavelet power (dB re. measured maximum)",
    fontsize=9,
    labelpad=4
)

fig.text(
    .105, .022,
    f"{n:,} validation ECGs · {patients:,} patients · "
    "Patient-weighted mean Morlet wavelet power\n"
    "Dotted curves: approximate wavelet edge-effect boundaries.",
    fontsize=8,
    color="#64748B"
)

out = Path("plots/information_preservation")

# Export vector and high-resolution raster versions of the figure.
for ext in ["pdf", "svg", "png"]:
    fig.savefig(
        out.with_suffix(f".{ext}"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=.12
    )

plt.close(fig)

print("Saved:", out)
