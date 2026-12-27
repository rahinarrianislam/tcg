"""Fit ECG waveforms using the four-CDF model."""

import numpy as np
import pandas as pd
import wfdb
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.stats import norm

FS = 360
PRE = int(0.1 * FS)
POST = int(0.5 * FS)
T_AX = np.arange(-PRE, POST) / FS * 1000

# fit R & T separately in windows relative to beat marker (ms)
QRS = (T_AX >= -60) & (T_AX <= 60)
TW = (T_AX >= 110) & (T_AX <= 460)

def r_model(t, p):
    # Represent depolarization with opposing ascending CDF components.
    kp, kn, mp, mn, sp, sn, b = p
    return kp * norm.cdf((t - mp) / sp) - kn * norm.cdf((t - mn) / sn) + b

def t_model(t, p):
    # Represent repolarization using complementary CDF components.
    kp, kn, mp, mn, sp, sn, b = p
    return kp * (1 - norm.cdf((t - mp) / sp)) - kn * (1 - norm.cdf((t - mn) / sn)) + b

def load_beats(record, symbols, max_beats=30):
    # Use annotated beats and exclude windows that exceed signal boundaries.
    rec = wfdb.rdrecord(record, pn_dir="mitdb")
    ann = wfdb.rdann(record, "atr", pn_dir="mitdb")
    sig = rec.p_signal[:, 0]
    out = []
    for i, (s, sym) in enumerate(zip(ann.sample, ann.symbol)):
        if sym not in symbols or s - PRE < 0 or s + POST >= len(sig) or i + 1 >= len(ann.sample):
            continue
        if ann.sample[i + 1] - s < 0.6 * FS:
            continue
        out.append(sig[s - PRE:s + POST])
        if len(out) >= max_beats:
            break
    return np.array(out)
    
def fit_wave(fn, t, y, p0, lo, hi):
    # Constrain the nonlinear fit to the specified parameter bounds.
    res = least_squares(lambda p: fn(t, p) - y, p0, bounds=(lo, hi))
    fit = fn(t, res.x)
    r2 = 1 - np.sum((y - fit) ** 2) / np.sum((y - y.mean()) ** 2)
    return res.x, fit, r2

def fit_beat(beat):
    # Estimate the baseline before fitting separate QRS and T-wave regions.
    base = np.median(beat[:int(0.05 * FS)])
    tr, yr, = T_AX[QRS], beat[QRS]
    ar = max(yr.max() - base, 0.05)
    pr, fr, r2r = fit_wave(
        r_model, tr, yr, 
        [1.1 * ar, 1.1 * ar, -10, 12, 6, 6, base],
        [0, 0, -60, -60, 1, 1, -5],
        [20, 20, 60, 60, 40, 40, 5],
    )
    tt, yt = T_AX[TW], beat[TW]
    at = max(yt.max() - yt.min(), 0.05)
    pt, ft, r2t = fit_wave(
        t_model, tt, yt, 
        [2 * at, 2 * at, 297, 243, 24, 54, base],
        [0, 0, 110, 110, 5, 5, -5],
        [20, 20, 500, 500, 120, 150, 5],
    )
    return pr, pt, fr, ft, r2r, r2t

def features(pr, pt, r2r, r2t):
    # Retain component amplitudes, spreads and relative timing relationships.
    kRp, kRn, mRp, mRn, sRp, sRn, bR = pr
    kTp, kTn, mTp, mTn, sTp, sTn, bT = pt
    return dict(
        kRp=kRp, kRn=kRn, kTp =kTp, kTn=kTn, 
        sRp=sRp, sRn=sRn, sTp=sTp, sTn=sTn,
        muRpn=mRn - mRp, muRTp=mTp - mRp, 
        muRTn=mTn - mRn, muTpn=mTp - mTn, 
        bR=bR, bT=bT, r2R=r2r, r2T=r2t,
    )

def evaluate(record, symbols, label):
    rows = []
    for beat in load_beats(record, symbols):
        pr, pt, fr, ft, r2r, r2t = fit_beat(beat)
        d = features(pr, pt, r2r, r2t)
        d["label"] = label
        rows.append(d)

    return pd.DataFrame(rows)
    
def plot_example(record, symbols, title, ax):
    beat = load_beats(record, symbols, 1)[0]
    pr, pt, fr, ft, r2r, r2t = fit_beat(beat)
    ax.plot(T_AX, beat, "k", label="beat")
    ax.plot(T_AX[QRS], fr, "r", label="R fit")
    ax.plot(T_AX[TW], ft, "b", label="T fit")
    ax.set_title(f"{title} r2 R={r2r:.3f} T={r2t:.3f}")
    ax.set_xlabel("ms from R peak")
    ax.set_ylabel("mV")
    ax.legend()

if __name__ == "__main__":
    df = pd.concat([
        evaluate("100", {"N"}, "normal"),
        evaluate("119", {"V"}, "PVC"),
        evaluate("109", {"L"}, "LBBB"),
    ])
    print(df.groupby("label").mean().round(3).T)
    df.to_csv("tcg_features.csv", index=False)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    plot_example("100", {"N"}, "Normal", axs[0])
    plot_example("119", {"V"}, "PVC", axs[1])
    plot_example("109", {"L"}, "LBBB", axs[2])
    plt.tight_layout()
    plt.savefig("tcg_fits.png", dpi=200)