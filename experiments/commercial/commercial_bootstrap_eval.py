from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

PROBS_DIR = Path("results/commercial/probs")
OUTPUT = Path("results/commercial")
N_BOOT = 1000
SEED = 42



def score_all(y_true, proba, n_classes):
    y_pred = np.argmax(proba, axis=1)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    return {
        "macro_auroc": roc_auc_score(y_true, proba, multi_class="ovr", average="macro"),
        "macro_ap": average_precision_score(y_bin, proba, average="macro"),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def main():
    files = sorted(PROBS_DIR.glob("*_probs.npz"))
    assert files, f"No *_probs.npz files found in {PROBS_DIR}"

    data = {}
    ref_ecg_ids = None
    ref_patients = None
    ref_y = None
    n_classes = None

    for f in files:
        name = f.stem.replace("_probs", "")
        d = np.load(f, allow_pickle=True)
        ecg_ids = d["test_ecg_id"]
        patients = d["test_patient_id"]
        y = d["test_y"]
        proba = d["test_proba"]

        if ref_ecg_ids is None:
            ref_ecg_ids, ref_patients, ref_y = ecg_ids, patients, y
            n_classes = proba.shape[1]
        else:
            assert np.array_equal(ref_ecg_ids, ecg_ids), f"ECG ID mismatch in {name}"
            assert np.array_equal(ref_y, y), f"Label mismatch in {name}"

        data[name] = proba

    # precompute patient / row indices for patient-level resampling
    unique_patients = np.unique(ref_patients)
    patient_to_idx = {p: np.where(ref_patients == p)[0] for p in unique_patients}

    rng = np.random.default_rng(SEED)
    boot_indices = [
        np.concatenate([patient_to_idx[p] for p in rng.choice(unique_patients, size=len(unique_patients), replace=True)])
        for _ in range(N_BOOT)
    ]

    rows = []
    for name, proba in data.items():
        point = score_all(ref_y, proba, n_classes)
        boot_scores = {k: [] for k in point}

        for idx in boot_indices:
            y_b = ref_y[idx]
            if len(np.unique(y_b)) < n_classes:
                continue
            s = score_all(y_b, proba[idx], n_classes)
            for k, v in s.items():
                boot_scores[k].append(v)

        row = {"model": name}
        for k, v in point.items():
            lo, hi = np.percentile(boot_scores[k], [2.5, 97.5])
            row[k] = f"{v:.4f} [{lo:.4f}, {hi:.4f}]"
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUT / "commercial_bootstrap_ci.csv", index=False)
    print("=== FOLD 10 PATIENT-BOOTSTRAP 95% CIs ===")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()