import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ast
import multiprocessing
from math import gcd

import pandas as pd
import wfdb
from wfdb import processing
from scipy.signal import resample_poly, butter, filtfilt, iirnotch
import numpy as np
from joblib import Parallel, delayed

# Import 10-CDF functions & constants
from fit import fit_beat, features, PRE, POST, FS

def get_label(scp_codes, code_to_super):
    diag = {c: v for c, v in scp_codes.items() if c in code_to_super}
    if not diag:
        return None
    return code_to_super[max(diag, key=diag.get)]

def process_single_patient(row, data_path, code_to_super):
    rows = []
    label = get_label(row['scp_codes'], code_to_super)
    if label is None:
        return rows
    try:
        sig, meta = wfdb.rdsamp(f"{data_path}/{row['filename_hr']}")
        lead_ii = sig[:, meta['sig_name'].index('II')]
        lead_v2 = sig[:, meta['sig_name'].index('V2')]
        lead_v5 = sig[:, meta['sig_name'].index('V5')]
        fs = meta['fs']

        # Resample continuous signals to prevent edge artifacts
        if fs != FS:
            g = gcd(int(fs), int(FS))
            up, down = int(FS) // g, int(fs) // g
            lead_ii = resample_poly(lead_ii, up, down)
            lead_v2 = resample_poly(lead_v2, up, down)
            lead_v5 = resample_poly(lead_v5, up, down)
            
            fs = FS # Update for mapping of QRS indices

        # 1. 50 Hz notch filter to remove powerline interference
        b_notch, a_notch = iirnotch(50.0, 30.0, fs)
        lead_ii = filtfilt(b_notch, a_notch, lead_ii)
        lead_v2 = filtfilt(b_notch, a_notch, lead_v2)
        lead_v5 = filtfilt(b_notch, a_notch, lead_v5)

        #2. 0.5 Hz - 45 Hz; bandpass filter to remove wander & EMG high-frequency noise
        b_bp, a_bp = butter(1, [0.5 / (fs /2), 45.0 / (fs / 2)], btype = 'bandpass')
        lead_ii = filtfilt(b_bp, a_bp, lead_ii)
        lead_v2 = filtfilt(b_bp, a_bp, lead_v2)
        lead_v5 = filtfilt(b_bp, a_bp, lead_v5)

        qrs_inds = processing.xqrs_detect(sig=lead_ii, fs=fs, verbose=False)

        #3. Calculate HRV (heart rate variability) from QRS timing
        rr_intervals = np.diff(qrs_inds) / fs
        hrv_mean = np.mean(rr_intervals) if len(rr_intervals) > 0 else 0
        hrv_std = np.std(rr_intervals) if len(rr_intervals) > 1 else 0

    except Exception:
        return rows
    
    pre_idx = int(round(PRE / FS * fs))
    post_idx = int(round(POST / FS * fs))

    clean = []

    for idx, s in enumerate(qrs_inds):
        if s - pre_idx < 0 or s + post_idx > len(lead_ii):
            continue
        # Check RR interval to prevent P/T wave contamination from neighboring beats
        if idx + 1 < len(qrs_inds) and (qrs_inds[idx + 1] - s) < post_idx + int(0.2 * fs):
            continue
        if idx > 0 and (s - qrs_inds[idx - 1]) < pre_idx + int(0.45 * fs):
            continue
        clean.append(s)

    if len(clean) < 3:
        return rows
    
    try:
        combined_features = {}
        for lead_name, lead_sig in [('II', lead_ii), ('V2', lead_v2), ('V5', lead_v5)]:
            beat = np.median([lead_sig[s - pre_idx : s + post_idx] for s in clean], axis=0)
            p, fit, r2, rmse, b_hits = fit_beat(beat)
            d = features(p, fit, beat, r2, rmse, b_hits)
            for k, v in d.items():
                combined_features[f"{lead_name}_{k}"] = v

        combined_features["Label"] = label
        combined_features["patient_id"] = row["patient_id"]
        combined_features["ecg_id"] = row.name
        combined_features["strat_fold"] = row["strat_fold"]
        combined_features["age"] = row["age"]
        combined_features["sex"] = row["sex"]
        combined_features["hrv_mean"] = hrv_mean
        combined_features["hrv_std"] = hrv_std
        rows.append(combined_features)
    except Exception as e:
        print(f"ecg {row.name}: fit failed: {e}")

    return rows


    if failed_beats > 0:
        print(f"Patient {row.name}: dropped {failed_beats} malformed beats")
    return rows
  
def process_ptbxl(data_path, batch_size=1000):
    # Load PTB-XL metadata CSV w/ diagnostic labels
    df = pd.read_csv(f"{data_path}/ptbxl_database.csv", index_col='ecg_id')

    # Convert string representations of statements into dic definitions
    df['scp_codes'] = df['scp_codes'].apply(lambda x: ast.literal_eval(x))
                          
    # Load diagnostic superclasses
    scp_df = pd.read_csv(f"{data_path}/scp_statements.csv", index_col=0)
    scp_df = scp_df[scp_df.diagnostic == 1]
    code_to_super = scp_df.diagnostic_class.dropna().to_dict()

    num_cores = multiprocessing.cpu_count()
    print(f"Firing up {num_cores} CPU cores for batched parallel extraction...")

    first_batch = True
    total_patients = len(df)

    # One worker pool reused across all batches
    csv_columns = None
    with Parallel(n_jobs=-1) as parallel:
        # Loop through database in chunks to prevent RAM overflow
        for i in range(0, total_patients, batch_size):
            batch_df = df.iloc[i:i + batch_size]
            print(f"Processing patients {i} to {i + len(batch_df)} out of {total_patients}...")

            # Distribute current batch across CPU cores
            results = parallel(
                delayed(process_single_patient)(row, data_path, code_to_super)
                for _, row in batch_df.iterrows()
            )

            # Flatten list of lists into one flat list
            flat_rows = [item for sublist in results for item in sublist]

            if not flat_rows:
                continue

            if csv_columns is None:
                csv_columns = list(flat_rows[0].keys())
            batch_out_df = pd.DataFrame(flat_rows, columns=csv_columns)

            # Save chunk directly to disk; clear it from RAM
            if first_batch:
                batch_out_df.to_csv("ptbxl_10cdf_features.csv", index=False)
                first_batch = False
            else:
                #mode='a' appends to existing file
                batch_out_df.to_csv("ptbxl_10cdf_features.csv", mode='a', header=False, index=False)

if __name__ == "__main__":
    print("Extracting 10-CDF features from PTB-XL dataset...")

    process_ptbxl(data_path="ptb-xl/1.0.3", batch_size=1000)

    print("\nFull dataset extraction complete. Check ptbxl_10cdf_features.csv")