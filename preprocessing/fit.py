"""Fit parametric CDF models to ECG waveforms."""

import numpy as np
import pandas as pd
import wfdb
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.stats import norm
from scipy.special import owens_t, expit

FS = 360
PRE = int(0.25 * FS) # expansion for P wave capture
POST = int(0.55 * FS) # expansion for T wave capture
T_AX = np.arange(-PRE, POST) / FS * 1000

def cdf_depol(t, kp, kn, mp, mn, sp, sn):
    """
    Depolarization [P, Q, R, S]: diff of CDFs
    """
    return kp * norm.cdf((t - mp) / np.maximum(sp, 1e-3)) - kn * norm.cdf((t - mn) / np.maximum(sn, 1e-3))

def skew_cdf(z, a):
    return norm.cdf(z) - 2 * owens_t(z, a)

def cdf_repol(t, kp, kn, mp, mn, sp, sn, a):
    """
    Repolarization [T]: inverse CDFs
    """
    return kp * (1 - skew_cdf((t - mp) / np.maximum(sp, 1e-3), a)) - kn * (1 - skew_cdf((t - mn) / np.maximum(sn, 1e-3), a))

def model_12cdf(t, p):
    """
    12-CDF TCG Model Formulation;
    p: 33 parameters -> 5 waves * 6 parameters + baseline + j_step + t_alpha
    order: [P, Q, R, S, T]
    """
    # Q and S enter with opposite polarity to P and R.
    p_wave = cdf_depol(t, *p[0:6])
    q_wave = -cdf_depol(t, *p[6:12])
    r_wave = cdf_depol(t, *p[12:18])
    s_wave = -cdf_depol(t, *p[18:24])
    t_wave = cdf_repol(t, *p[24:30], p[32])
    baseline = p[30]
    t_j = max(p[20], p[21])
    t_on = min(p[26], p[27])
    j_step = p[31] * expit((t - t_j) / 5) * (1 - expit((t - t_on) / 5))
    return p_wave + q_wave + r_wave + s_wave + t_wave + baseline + j_step

BEAT_SYMS = set("NLRBAaJSVrFejnE/fQ?")

def load_beats(record, symbols, max_beats=30):
    rec = wfdb.rdrecord(record, pn_dir="mitdb")
    ann = wfdb.rdann(record, "atr", pn_dir="mitdb")
    sig = rec.p_signal[:, 0]

    allb = [(s, sym) for s, sym in zip(ann.sample, ann.symbol) if sym in BEAT_SYMS]
    out = []
    for j, (s, sym) in enumerate(allb):
        if sym not in symbols: continue
        if s - PRE < 0 or s + POST >= len(sig): continue
        if j < len(allb) - 1 and allb[j + 1][0] - s < POST: continue
        if j > 0 and s - allb[j - 1][0] < PRE: continue
        out.append(sig[s - PRE:s + POST])

    out = np.array(out)
    if len(out) > 0:
        np.random.seed(42)
        np.random.shuffle(out)
    return out[:max_beats]
    
def fit_beat(beat):
    base = np.median(beat[:int(0.05 * FS)])

    qrs = beat[PRE - int(0.05 * FS) : PRE + int(0.05 * FS)]
    # Choose the initial R polarity from the largest excursion around the marker.
    if abs(qrs.min() - base) > abs(qrs.max() - base):
        ar, r_mp, r_mn = abs(qrs.min() - base), 10, -8
    else:
        ar, r_mp, r_mn = max(qrs.max() - base, 0.05), -8, 10

    # p0: [kp, kn, mp, mn, sp, sn] for P, Q, R, S, T + baseline
    p0 = [
        0.15, 0.15, -160, -140, 15, 15,  # P
        0.25, 0.25, -30, -20, 6, 6,      # Q
        ar, ar, r_mp, r_mn, 6, 6,            # R
        0.35, 0.35, 25, 40, 8, 8,        # S
        0.4, 0.4, 280, 220, 30, 45,      # T
        base,                            # baseline / beta
        0, 0
    ]

    lo = [
        0, 0, -240, -240, 3, 3,          # P
        0, 0, -60, -60, 2, 2,            # Q (restricted up to -15)
        0, 0, -10, -10, 2, 2,            # R (restricted between -10 and 10)
        0, 0, 15, 15, 2, 2,              # S (restricted starting from 15)
        -6, -6, 110, 110, 5, 5,          # T
        -5,                              # baseline / beta
        -1, -5
    ]

    hi = [
        3, 3, -70, -70, 45, 45,          # P
        3, 3, -15, -15, 25, 25,          # Q
        10, 10, 10, 10, 25, 25,          # R
        5, 5, 80, 80, 30, 30,            # S
        6, 6, 460, 460, 120, 150,        # T
        5,                               # baseline / beta
        1, 5
    ]

    def cost_fn(p):
        return np.concatenate([model_12cdf(T_AX, p) - beat, 10 * (p[[0, 6, 12, 18, 24]] - p[[1, 7, 13, 19, 25]])])
    
    res = least_squares(cost_fn, p0, bounds=(lo, hi), ftol=1e-5, xtol=1e-5, x_scale='jac')

    fit = model_12cdf(T_AX, res.x)
    r2 = 1 - np.sum((beat - fit) ** 2) / (np.sum((beat - beat.mean()) ** 2) + 1e-8)
    rmse = np.sqrt(np.mean((beat - fit) ** 2))
    # Boundary hits flag constrained fits even when the optimizer reports success.
    b_hits = np.sum((res.x <= np.array(lo) + 1e-4) | (res.x >= np.array(hi) - 1e-4))

    return res.x, fit, r2, rmse, b_hits

def features(p, fit, beat, r2, rmse, b_hits):
    feat = dict(
        R_sigma_p=p[16], R_sigma_n=p[17],
        T_sigma_p=p[28], T_sigma_n=p[29],
        RT_mean_duration_p=p[26] - p[14],
        RT_mean_duration_n=p[27] - p[15],
        R_mean_diff=p[14] - p[15],
        T_mean_diff=p[26] - p[27],
        Rkp=p[12], Rkn=p[13],
        baseline=p[30],
        J_offset=p[31], T_alpha=p[32],
        r2=r2, rmse=rmse, bound_hits=b_hits
    )

    t_j = max(p[20], p[21])
    st_index = np.argmin(np.abs(T_AX - (t_j + 60)))

    # ML Explainability methods:
    # 1. ST Segment Elevation; sampled 60ms after S-wave peak / mu_Sp
    feat["ST_elevation"] = fit[st_index] - p[30]

    # 2. Maximum dissimilarity / D_max; maximum distance between observed & target profile
    # A single large residual can be hidden by the average squared error.
    feat["D_max"] = np.max(np.abs(beat - fit))

    return feat 

def evaluate(beats, label):
    rows = []
    for beat in beats:
        p, fit, r2, rmse, b_hits = fit_beat(beat)
        d = features(p, fit, beat, r2, rmse, b_hits)
        d["label"] = label
        rows.append(d)
    return pd.DataFrame(rows)

def plot_example(beat, title, ax):
    p, fit, r2, rmse, b_hits = fit_beat(beat)
    ax.plot(T_AX, beat, "k", label="beat")
    ax.plot(T_AX, fit, "r--", label="12-CDF fit")
    ax.set_title(f"{title} r2={r2: .3f} rmse={rmse: .3f}")
    ax.set_xlabel("ms from R peak")
    ax.set_ylabel("mV")
    ax.legend()

if __name__ == "__main__":
    norm_beats, pvc_beats, lbbb_beats = load_beats("100", {"N"}), load_beats("119", {"V"}), load_beats("109", {"L"})
    df = pd.concat([
        evaluate(norm_beats, "normal"),
        evaluate(pvc_beats, "PVC"),
        evaluate(lbbb_beats, "LBBB"),
    ])
    print(df.groupby("label").mean().round(3).T)
    df.to_csv("fit_12cdf_features.csv", index=False)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    plot_example(norm_beats[0], "Normal", axs[0])
    plot_example(pvc_beats[0], "PVC", axs[1])
    plot_example(lbbb_beats[0], "LBBB", axs[2])

    plt.tight_layout()
    plt.savefig("fit_12cdf_examples.png", dpi=200)