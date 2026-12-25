"""Compare uniform and QRS-focused waveform sampling."""

import numpy as np
import pandas as pd

uniform = pd.read_csv("beatview.csv").set_index("ecg_id").sort_index()
qrs = pd.read_csv("qrs_sampling.csv").set_index("ecg_id").sort_index()

assert len(uniform) == 2146 and uniform.index.is_unique
pd.testing.assert_frame_equal(
    uniform[["label", "patient_id"]], qrs[["label", "patient_id"]]
)

diseases = np.array(["CD", "HYP", "MI", "STTC"])
classes = [*diseases, "NORM"]
actual = uniform.label.to_numpy()
abnormal = actual != "NORM"
assert abnormal.sum() == 1218

for name, data, prefix in [("Uniform", uniform, "waveform_"), ("QRS", qrs, "seed")]:
    scores = []
    for seed in (0, 1):
        cols = [f"{prefix}{seed}_p_{c}" for c in classes]
        scores.append(data[cols].to_numpy(dtype=np.float32))
    # Average seed predictions before applying the common false-alarm criterion.
    p = np.mean(scores, axis=0)
    assert np.isfinite(p).all()

    # compare strongest disease score w/ NORM score
    choice = diseases[p[:, :4].argmax(1)]
    margin = p[:, :4].max(1) - p[:, 4]

    # exclude 74th highest norm score, any ties at score
    cutoff = np.sort(margin[~abnormal])[-74]
    flagged = margin > cutoff

    caught = (flagged & abnormal).sum()
    exact = (flagged & (choice == actual)).sum()
    alarms = (flagged & ~abnormal).sum()
    print(f"{name} | caught {caught}/1218 | exact {exact}/1218 | false alarms {alarms}/928")