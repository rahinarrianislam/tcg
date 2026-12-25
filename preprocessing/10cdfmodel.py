"""Fit ten CDF components to one ECG beat."""

import ast
import sqlite3
import sys
import time
from pathlib import Path
from unittest.mock import patch

from preprocessing import ptbxl_pipeline as pipeline
from preprocessing import fit
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


DATA = Path("ptb-xl/1.0.3")
SOURCE = "ptbxl_10cdf_features.csv"
CACHE = "paired_10cdf.sqlite"

LEADS = ("II", "V1", "V5")
FEATURES = (
    "R_sigma_p", "R_sigma_n", "T_sigma_p"
)

def model_10cdf(t_ms, params):
    # Fix J_offset, T_alpha at 0 so only 30-component params & shared baseline can vary
    return fit.model_12cdf(t_ms, np.r_[params, 0.0, 0.0])

def fit_10cdf_beat(beat):
    beat = np.asarray(beat, dtype=float)
    if beat.shape != fit.T_AX.shape or not np.isfinite(beat).all():
        raise ValueError(f"Expected one finite beat of shape {fit.T_AX.shape}")
    
    # Match starting R polarity to largest QRS deflection
    radius = int(0.05 * fit.FS)
    baseline = np.median(beat[:radius])
    qrs = beat[fit.PRE - radius : fit.PRE + radius]
    # Reverse the initial R timing for predominantly negative QRS complexes.
    if abs(qrs.min() - baseline) > abs(qrs.max() - baseline):
        amplitude, r_mp, r_mn = abs(qrs.min() - baseline), 10, -8
    else:
        amplitude, r_mp, r_mn = max(qrs.max() - baseline, 0.05), -8, 10

    # Wave features [weight+, weight-, midpoint+, midpoint-, spread+, spread-]
    initial = [
        0.15, 0.15, -160, -140, 15, 15,            # P
        0.25, 0.25, -30, -20, 6, 6,                # Q
        amplitude, amplitude, r_mp, r_mn, 6, 6,    # R
        0.35, 0.35, 25, 40, 8, 8,                  # S
        0.40, 0.40, 280, 220, 30, 45,              # T
        baseline,
    ]
    lower = [
        0, 0, -240, -240, 3, 3,
        0, 0, -60, -60, 2, 2,
        0, 0, -10, -10, 2, 2,
        0, 0, 15, 15, 2, 2,
        -6, -6, 110, 110, 5, 5,
        -5,
    ]
    upper = [
        3, 3, -70, -70, 45, 45,
        3, 3, -15, -15, 25, 25,
        10, 10, 10, 10, 25, 25,
        5, 5, 80, 80, 30, 30,
        6, 6, 460, 460, 120, 150,
        5,
    ]

    def residuals(params):
        voltage_error = model_10cdf(fit.T_AX, params) - beat

        # Preserve weight penalties (one per PQRST pair)
        waves = params[:30].reshape(5, 6)
        # Matching paired weights limits the residual offset after the wave ends.
        weight_penalty = 10 * (waves[:, 0] - waves[:, 1])
        return np.r_[voltage_error, weight_penalty]
    
    # Scale steps by the Jacobian because voltage and timing use different units.
    result = least_squares(
        residuals,
        np.clip(initial, lower, upper),
        bounds=(lower, upper),
        ftol=1e-5,
        xtol=1e-5,
        x_scale="jac",
    )

    # Report RMSE in mV using only 288 voltage samples
    fitted = model_10cdf(fit.T_AX, result.x)
    return {
        "params": result.x,
        "fitted_mV": fitted,
        "rmse_mV": np.sqrt(np.mean((fitted - beat) ** 2)),
        "converged": result.success,
    }

if __name__ == "__main__":
    import wfdb
    from math import gcd
    from scipy.signal import resample_poly
    from wfdb import processing

    ecg_id = 13821
    metadata = pd.read_csv(DATA / "ptbxl_database.csv", index_col="ecg_id")
    record_path = DATA / metadata.loc[ecg_id, "filename_hr"]
    signal, header = wfdb.rdsamp(str(record_path))
    lead_ii = signal[:, header["sig_name"].index("II")]

    # Match 360 Hz time grid, then locate & slice beat
    source_hz = int(header["fs"])
    divisor = gcd(source_hz, fit.FS)
    lead_ii = resample_poly(lead_ii, fit.FS // divisor, source_hz // divisor)

    # Use first detected QRS w/ room for 288-sample window
    peaks = processing.xqrs_detect(sig=lead_ii, fs=fit.FS, verbose=False)
    usable = peaks[(peaks >= fit.PRE) & (peaks + fit.POST <= len(lead_ii))]
    if len(usable) == 0:
        raise RuntimeError(f"No complete beat window found in ECG {ecg_id}.")

    peak = int(usable[0])
    beat = lead_ii[peak - fit.PRE : peak + fit.POST]
    result = fit_10cdf_beat(beat)

    # Rebuild waveform w/ only returned params
    params = result["params"]
    rebuilt = model_10cdf(fit.T_AX, params)
    np.testing.assert_allclose(rebuilt, result["fitted_mV"])

    print(f"ECG {ecg_id}, lead II, QRS at sample {peak}")
    print(f"Measured samples: {beat.size}")
    print(f"Fitted parameters: {params.size}")
    print(f"Reconstruction RMSE: {result['rmse_mV']:.5f} mV")
    print(f"Optimizer converged: {result['converged']}")
    print(f"Positive R-component midpoint: {params[14]:.2f} ms")