"""Visualize analytical ECG waveform decomposition."""

from pathlib import Path
from importlib import import_module
from math import gcd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb

from scipy.signal import resample_poly, butter, filtfilt, iirnotch
from scipy.special import ndtr
from wfdb import processing

model = import_module("preprocessing.cdf10_model")
fit = model.fit

OUT = Path("plots")
OUT.mkdir(parents=True, exist_ok=True)

ECG_ID = 13821
LEADS = ["II", "V1", "V5"]
WAVES = ["P", "Q", "R", "S", "T"]

NAVY = "#082746"
BLUE = "#477DA9"
ORANGE = "#B16B32"
GRAY = "#89949E"

WAVE_COLORS = [
    "#568AB3",
    "#AD7045",
    "#123653",
    "#7866A0",
    "#328B80"
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 11,
    "axes.linewidth": 0.55,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "figure.facecolor": "white"
})

# Match the existing tensor preprocessing.
metadata = pd.read_csv(
    model.DATA / "ptbxl_database.csv",
    index_col="ecg_id"
)

record = model.DATA / metadata.loc[ECG_ID, "filename_hr"]
signal, header = wfdb.rdsamp(str(record))

columns = [
    header["sig_name"].index(lead)
    for lead in LEADS
]

assert all(
    header["units"][c] == "mV"
    for c in columns
), "Unexpected waveform units"

source_hz = int(header["fs"])
divisor = gcd(source_hz, fit.FS)

signal = resample_poly(
    signal[:, columns],
    fit.FS // divisor,
    source_hz // divisor,
    axis=0
)

b, a = iirnotch(50.0, 30.0, fit.FS)
signal = filtfilt(b, a, signal, axis=0)

b, a = butter(
    1,
    [0.5 / (fit.FS / 2), 45.0 / (fit.FS / 2)],
    btype="bandpass"
)

signal = filtfilt(b, a, signal, axis=0)

for column, lead in enumerate(LEADS):

    peaks = processing.xqrs_detect(
        sig=signal[:, column],
        fs=fit.FS,
        verbose=False
    )

    peaks = np.asarray(peaks, dtype=int)

    peaks = peaks[
        (peaks >= fit.PRE)
        & (peaks + fit.POST <= len(signal))
    ]

    if len(peaks):
        detection_lead = lead
        break

assert len(peaks), "No complete beat windows"

t = np.asarray(fit.T_AX)

# Fit candidate beats and select the median-error example.
candidates = []

for peak in peaks:

    measured = signal[
        peak-fit.PRE:peak+fit.POST
    ].T

    results = [
        model.fit_10cdf_beat(beat)
        for beat in measured
    ]

    if not all(r["converged"] for r in results):
        continue

    params = np.stack([
        r["params"] for r in results
    ])

    reconstructed = np.stack([
        r["fitted_mV"] for r in results
    ])

    rmse = np.sqrt(
        np.mean(
            (measured-reconstructed)**2,
            axis=1
        )
    )

    candidates.append({
        "peak": int(peak),
        "measured": measured,
        "params": params,
        "reconstructed": reconstructed,
        "rmse": rmse,
        "score": rmse.mean()
    })

assert candidates, "No fully converged three-lead beats"

scores = np.array([
    c["score"] for c in candidates
])

selected = candidates[
    np.argmin(abs(scores-np.median(scores)))
]

measured = selected["measured"]
params = selected["params"]
reconstructed = selected["reconstructed"]
rmse = selected["rmse"]

# Reproduce the ten signed decoder terms exactly.
def decompose(p):

    terms = []

    for i, row in enumerate(p[:30].reshape(5, 6)):

        kp, kn, mp, mn, sp, sn = row

        cp = ndtr((t-mp)/max(sp, 1e-3))
        cn = ndtr((t-mn)/max(sn, 1e-3))

        if i == 4:
            cp = 1-cp
            cn = 1-cn

        polarity = -1 if i in (1, 3) else 1

        terms.append([
            polarity*kp*cp,
            -polarity*kn*cn
        ])

    terms = np.asarray(terms)
    paired = terms.sum(axis=1)

    rebuilt = paired.sum(axis=0) + p[30]

    np.testing.assert_allclose(
        rebuilt,
        model.model_10cdf(t, p),
        rtol=1e-10,
        atol=1e-10
    )

    return terms, paired

all_terms = []
all_paired = []

for p in params:

    terms, paired = decompose(p)

    all_terms.append(terms)
    all_paired.append(paired)

all_terms = np.asarray(all_terms)
all_paired = np.asarray(all_paired)

residual = measured-reconstructed

# Preserve the exact plotted observations and parameters.
data_out = Path("results/analytical_decomposition")
data_out.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    data_out / "figure_data.npz",
    ecg_id=ECG_ID,
    qrs_sample=selected["peak"],
    detection_lead=detection_lead,
    leads=LEADS,
    time_ms=t,
    measured_mV=measured,
    reconstructed_mV=reconstructed,
    residual_mV=residual,
    params=params,
    signed_cdf_terms_mV=all_terms,
    paired_wave_terms_mV=all_paired,
    rmse_mV=rmse
)

fig = plt.figure(
    figsize=(13.5, 9),
    layout="constrained"
)

gs = fig.add_gridspec(
    4, 2,
    height_ratios=[1.35, 1, 1, 1.05],
    width_ratios=[1, 1]
)

def panel(ax, letter, label):
    ax.set_title(
        rf"$\bf{{{letter}}}$  {label}",
        loc="left",
        pad=10
    )

def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(t[0], t[-1])

def zero(ax):
    ax.axhline(
        0,
        color="#B8C0C7",
        linewidth=0.6,
        linestyle=":"
    )

def qrs_marker(ax):
    ax.axvline(
        0,
        color="#B8C0C7",
        linewidth=0.7,
        linestyle="--"
    )

# A: measured and reconstructed ECG.
ax = fig.add_subplot(gs[0, :])

ax.plot(
    t, measured[0],
    color=NAVY,
    linewidth=1.65,
    label="Measured"
)

ax.plot(
    t, reconstructed[0],
    color=ORANGE,
    linewidth=1.35,
    linestyle="--",
    label="10-CDF reconstruction"
)

qrs_marker(ax)

ax.set_ylabel("Voltage (mV)")
ax.set_xlabel("Time relative to QRS marker (ms)")

ax.legend(
    loc="upper right",
    ncol=2
)

ax.text(
    0.02, 0.93,
    f"PTB-XL {ECG_ID}  |  Lead II\n"
    f"RMSE = {rmse[0]*1000:.2f} µV",
    transform=ax.transAxes,
    va="top",
    fontsize=9
)

panel(ax, "a", "Measured ECG and analytical reconstruction")
clean(ax)

# B: ten signed CDF terms, lead II.
sub = gs[1:3, 0].subgridspec(
    5, 1,
    hspace=0.10
)

for i, wave in enumerate(WAVES):

    ax = fig.add_subplot(sub[i, 0])

    ax.plot(
        t, all_terms[0, i, 0],
        color=BLUE,
        linewidth=1.35,
        label="First signed term"
    )

    ax.plot(
        t, all_terms[0, i, 1],
        color=ORANGE,
        linewidth=1.35,
        label="Second signed term"
    )

    zero(ax)
    qrs_marker(ax)

    ax.set_ylabel(
        f"{wave}\n(mV)",
        rotation=0,
        labelpad=16
    )

    if i == 0:

        panel(ax, "b", "Ten signed CDF components")

        ax.legend(
            loc="upper left",
            ncol=2,
            fontsize=7
        )

    if i < 4:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel("Time (ms)")

    clean(ax)

# C: paired wave contributions, lead II.
sub = gs[1:3, 1].subgridspec(
    5, 1,
    hspace=0.10
)

for i, wave in enumerate(WAVES):

    ax = fig.add_subplot(sub[i, 0])

    contribution = all_paired[0, i]

    ax.plot(
        t, contribution,
        color=WAVE_COLORS[i],
        linewidth=1.5
    )

    ax.fill_between(
        t, 0, contribution,
        color=WAVE_COLORS[i],
        alpha=0.14
    )

    zero(ax)
    qrs_marker(ax)

    ax.set_ylabel(
        f"{wave}\n(mV)",
        rotation=0,
        labelpad=16
    )

    if i == 0:
        panel(ax, "c", "Paired morphological contributions")

    if i < 4:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel("Time (ms)")

    clean(ax)

# D: reconstruction across all three leads.
sub = gs[3, 0].subgridspec(
    3, 1,
    hspace=0.06
)

for i, lead in enumerate(LEADS):

    ax = fig.add_subplot(sub[i, 0])

    ax.plot(
        t, measured[i],
        color=NAVY,
        linewidth=1.1
    )

    ax.plot(
        t, reconstructed[i],
        color=ORANGE,
        linewidth=0.9,
        linestyle="--"
    )

    ax.set_ylabel(lead, rotation=0, labelpad=14)
    qrs_marker(ax)

    if i == 0:
        panel(ax, "d", "Three-lead reconstruction (mV)")

    if i < 2:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel("Time (ms)")

    clean(ax)

# E: residuals with a common voltage scale.
sub = gs[3, 1].subgridspec(
    3, 1,
    hspace=0.06
)

limit = np.max(abs(residual))*1000*1.15

for i, lead in enumerate(LEADS):

    ax = fig.add_subplot(sub[i, 0])

    ax.plot(
        t, residual[i]*1000,
        color=BLUE,
        linewidth=0.95
    )

    zero(ax)
    qrs_marker(ax)

    ax.set_ylim(-limit, limit)

    ax.set_ylabel(
        lead,
        rotation=0,
        labelpad=14
    )

    ax.text(
        0.98, 0.88,
        f"RMSE {rmse[i]*1000:.2f} µV",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.5
    )

    if i == 0:
        panel(ax, "e", "Reconstruction residuals (µV)")

    if i < 2:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel("Time (ms)")

    clean(ax)

for ext in ["pdf", "svg", "png"]:

    fig.savefig(
        OUT / f"analytical_ecg_decomposition.{ext}",
        bbox_inches="tight",
        pad_inches=0.12
    )

plt.close(fig)

print("\n=== ANALYTICAL DECOMPOSITION ===")
print("ECG:", ECG_ID)
print("Detection lead:", detection_lead)
print("Converged candidate beats:", len(candidates))
print("Selected QRS sample:", selected["peak"])
print("Parameters per lead:", params.shape[1])

for lead, error in zip(LEADS, rmse):
    print(f"{lead} RMSE: {error*1000:.3f} µV")

print("PASS | All signed CDF terms reproduce decoder")
print("SAVED | Analytical ECG decomposition")
