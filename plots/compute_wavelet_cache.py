"""Generate cached wavelet representations of ECG signals."""

from pathlib import Path
import os
import numpy as np
import pandas as pd
import pywt

root = Path("results/information_preservation_v1/2d8c91ef16f627f85fb7")
cache = root / "wavelet_preservation.npz"
checkpoint = root / "wavelet_checkpoint.npz"

print("Loading waveform data...", flush=True)

with np.load("paired_median_ii_v1_v5_ids_v3.npz") as z:
    valid = z["strat_fold"] == 9
    x = z["x"][valid]
    ids = z["ecg_id"][valid]
    patients = z["patient_id"][valid]
    leads = z["leads"]

assert x.shape == (2146, 2, 3, 288)
assert list(leads) == ["II", "V1", "V5"]
assert np.isfinite(x).all()
assert np.isfinite(patients).all()

print("Verifying original results...", flush=True)

rmse = 1000 * np.sqrt(np.mean((x[:,0]-x[:,1])**2, axis=-1))
quality = pd.read_csv(root / "reconstruction_quality.csv")

check = pd.DataFrame({
    "ecg_id": np.repeat(ids, 3),
    "lead": np.tile(leads, len(ids)),
    "calculated_rmse": rmse.ravel()
}).merge(quality, on=["ecg_id", "lead"], validate="one_to_one")

assert len(check) == len(ids)*3
np.testing.assert_allclose(
    check.calculated_rmse, check.rmse_uV,
    atol=.01, rtol=.001
)

print("PASS | Original RMSE verified.", flush=True)

unique, inverse, counts = np.unique(
    patients, return_inverse=True, return_counts=True
)
weights = 1.0 / counts[inverse]
weights /= weights.sum()

fs = 360
time = np.arange(-90, 198)*1000/fs
wavelet = "cmor1.5-1.0"
frequencies = np.geomspace(5, 100, 64)
scales = pywt.central_frequency(wavelet)*fs/frequencies

power = np.zeros((3, 3, 64, 288))
start = 0

if checkpoint.exists():
    with np.load(checkpoint) as c:
        np.testing.assert_array_equal(c["ecg_id"], ids)
        np.testing.assert_allclose(c["frequencies"], frequencies)
        power = c["power"]
        start = int(c["completed"])

def transform(signal):
    # Reflect-pad ECG windows to reduce wavelet boundary effects.
    padded = np.pad(signal.astype(np.float64), 288, mode="reflect")
    coef, _ = pywt.cwt(
        padded, scales, wavelet,
        sampling_period=1/fs, method="fft"
    )
    return coef[:,288:576].copy()

print(f"Starting at ECG {start}/{len(x)}", flush=True)

for i in range(start, len(x)):
    for l in range(3):
        m = transform(x[i,0,l])
        r = transform(x[i,1,l])
        w = weights[i]

        power[0,l] += w*np.abs(m)**2
        power[1,l] += w*np.abs(r)**2
        power[2,l] += w*np.abs(m-r)**2

    if (i+1)%25 == 0 or i+1 == len(x):
        tmp = root / "wavelet_checkpoint.tmp.npz"
        np.savez_compressed(
            tmp, power=power, completed=i+1,
            ecg_id=ids, frequencies=frequencies
        )
        os.replace(tmp, checkpoint)
        print(f"Completed {i+1}/{len(x)}", flush=True)

reference = power[0].max()
assert reference > 0
db = 10*np.log10(np.maximum(power/reference, 1e-12))

np.savez_compressed(
    cache, power=power, power_db=db,
    frequencies_hz=frequencies, time_ms=time,
    ecg_id=ids, patient_id=patients, leads=leads,
    reference_power=reference, wavelet=wavelet
)

checkpoint.unlink(missing_ok=True)
print("PASS | Wavelet cache completed.", flush=True)
print("Saved:", cache, flush=True)
