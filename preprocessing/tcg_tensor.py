"""Construct TCG tensors from individual ECG beats."""

from importlib import import_module
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import resample_poly, butter, filtfilt, iirnotch
from wfdb import processing 

model = import_module("preprocessing.cdf10_model")
fit = model.fit

def build_tensor(ecg_id, metadata=None):
    # Using three leads from Tsukada's fitting comparison
    leads = ("II", "V1", "V5")
    if metadata is None:
        metadata = pd.read_csv(model.DATA / "ptbxl_database.csv", index_col="ecg_id")
        
    path = model.DATA / metadata.loc[ecg_id, "filename_hr"]
    signal, header = wfdb.rdsamp(str(path))

        # Match preprocessing (resample to 360 Hz, 50 Hz notch; 0.5-45 Hz bandpass)
    columns = [header["sig_name"].index(lead) for lead in leads]
    source_hz = int(header["fs"])
    divisor = gcd(source_hz, fit.FS)
    signal = resample_poly(
        signal[:, columns], fit.FS // divisor, source_hz // divisor, axis=0
    )

    b_notch, a_notch = iirnotch(50.0, 30.0, fit.FS)
    signal = filtfilt(b_notch, a_notch, signal, axis=0)
    b_bp, a_bp = butter(1, [0.5 / (fit.FS / 2), 45.0 / (fit.FS / 2)], btype="bandpass")
    signal = filtfilt(b_bp, a_bp, signal, axis=0)

    # Detect QRS markers
    # use first lead w/ complete windows (align beats on all 3 leads)
    for column, detection_lead in enumerate(leads):
        peaks = processing.xqrs_detect(sig=signal[:, column], fs=fit.FS, verbose=False)
        peaks = np.asarray(peaks, dtype=np.intp)
        peaks = peaks[(peaks >= fit.PRE) & (peaks + fit.POST <= len(signal))]
        if peaks.size:
            break
    if len(peaks) == 0:
        raise ValueError(f"No complete beat windows for ECG {ecg_id}")
    
    # Axes: lead x CDF component x fitted qty. x beat
    # baseline shared by all 10 components within 1 lead/beat fit
    n_leads, n_beats = len(leads), len(peaks)
    tensor = np.empty((n_leads, 10, 3, n_beats))
    baseline = np.empty((n_leads, n_beats))
    rmse = np.empty((n_leads, n_beats))
    converged = np.empty((n_leads, n_beats), dtype=bool)

    for beat_idx, peak in enumerate(peaks):
        for lead_idx in range(n_leads):
            beat = signal[peak - fit.PRE : peak + fit.POST, lead_idx]
            result = model.fit_10cdf_beat(beat)
            p= result["params"]

            # Each source row = [k+, k-, midpoint+, midpoint-, spread+, spread-]
            # Split row into one positive, one negative row
            waves = p[:30].reshape(5, 6)
            tensor[lead_idx, 0::2, :, beat_idx] = waves[:, [0, 2, 4]]
            tensor[lead_idx, 1::2, :, beat_idx] = waves[:, [1, 3, 5]]
            baseline[lead_idx, beat_idx] = p[30]
            rmse[lead_idx, beat_idx] = result["rmse_mV"]
            converged[lead_idx, beat_idx] = result["converged"]

    output = f"tcg_tensor_{ecg_id}.npz"
    temporary = Path(output).with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        tensor=tensor,
        baseline_mV=baseline,
        rmse_mV=rmse,
        converged=converged,
        ecg_id=ecg_id,
        leads=leads,
        components=("P+", "P-", "Q+", "Q-", "R+", "R-", "S+", "S-", "T+", "T-"),
        fields=("weight_mV", "midpoint_ms", "spread_ms"),
        qrs_samples=peaks,
        sampling_hz=fit.FS,
    )

    # validate completed archive before replacing final file
    with np.load(temporary, allow_pickle=False) as saved:
        assert saved["ecg_id"].item() == ecg_id
        assert saved["tensor"].shape == (3, 10, 3, len(peaks))
        assert np.isfinite(saved["tensor"]).all()
        assert np.isfinite(saved["baseline_mV"]).all()
        assert np.isfinite(saved["rmse_mV"]).all()

    temporary.replace(output)

    print(f"Saved {output}")
    print(f"Tensor shape (leads, components, fields, beats): {tensor.shape}")
    print(f"Converged lead/beat fits: {converged.sum()} / {converged.size}")
    print(f"First QRS: sample {peaks[0]}")
    print(f"First beat, lead II: RMSE {rmse[0, 0]:.5f} mV")
    print(f"First beat, lead II: R+ midpoint {tensor[0, 4, 1, 0]:.2f} ms")

if __name__ == "__main__":
    build_tensor(13821)