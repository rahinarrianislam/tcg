"""Summarize 12-CDF fit errors and boundary hits."""

import pandas as pd
import numpy as np

# Load MIT-BIH dataset
df = pd.read_csv("fit_12cdf_features.csv")

# average per-beat fit diagnostics 
# D_max = largest abs. voltage error on any sample of beat (measured in mV)
print("--- OVERALL FIT QUAlITY BY CLASS ---")
print(df.groupby("label")[['rmse', 'r2', 'D_max']].mean().round(4))

# T_alpha is dimensionless, J_offset is in mV, T_sigma in ms
print("\n--- BOUNDARY HIT % BY ClASS ---")
# A fit can converge at a parameter limit even when its voltage error is small.
bounds = {
    'T_alpha': (-5.0, 5.0),
    'J_offset': (-1.0, 1.0),
    'T_sigma_p': (5.0, 120.0),
    'T_sigma_n': (5.0, 150.0)
}

results = []
for label, group in df.groupby("label"):
    row = {'label': label}
    for col, (lo, hi) in bounds.items():
        if col in group.columns:

            # mark values either beyond or within 0.001 of bound
            # mean of boolean flags is fraction; mult by 100 for %

            hits = ((group[col] <= lo + 1e-3) | 
                    (group[col] >= hi - 1e-3)).mean() * 100
            row[f"{col}_hit_%"] = round(hits, 1)
    results.append(row)

print(pd.DataFrame(results).set_index('label'))

# for LBBB, count lower & upper T-skew hits separately
# printed integers are # of beats
lb = df[df.label == "LBBB"]["T_alpha"]
print((lb <= -4.999).sum(), (lb >= 4.999).sum())