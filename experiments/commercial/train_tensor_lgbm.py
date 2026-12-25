"""Summarize beat tensors for ECG-level LightGBM models."""

from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score, 
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize

TENSOR_DIR = Path(".")
OUTPUT = Path("results/commercial")
PROBS_DIR = OUTPUT / "probs"
MATCHED = OUTPUT / "matched_cohort.csv"
CACHE_CSV = OUTPUT / "tcg_10cdf_summary_features.csv"

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def build_feature_names(sample_npz):
    leads = [str(x) for x in sample_npz["leads"]]
    comps = [str(x) for x in sample_npz["components"]]
    fields = [str(x) for x in sample_npz["fields"]]

    names = []
    for stat in ("med", "std"):
        for lead in leads:
            for comp in comps:
                for field in fields:
                    names.append(f"{lead}_{comp}_{field}_{stat}")
    for stat in ("med", "std"):
        for lead in leads:
            names.append(f"{lead}_baseline_mV_{stat}")
    names.extend(["n_beats", "rr_mean_ms", "rr_std_ms", "rr_min_ms", "rr_max_ms"])
    return names



def extract_one(ecg_id):
    d = np.load(TENSOR_DIR / f"tcg_tensor_{ecg_id}.npz", allow_pickle=False)
    tensor = d["tensor"]            # (3, 10, 3, B)
    baseline = d["baseline_mV"]     # (3, B)
    qrs = d["qrs_samples"]          # (B,)
    fs = float(d["sampling_hz"])

    # verify tensor identity & beat alignment
    assert d["ecg_id"].item() == ecg_id
    assert tuple(d["leads"]) == ("II", "V1", "V5")
    assert tensor.shape == (3, 10, 3, len(qrs))
    assert baseline.shape == (3, len(qrs))
    assert fs == 360
    assert len(qrs) > 0
    assert np.all(np.diff(qrs) > 0)
    assert np.isfinite(tensor).all()
    assert np.isfinite(baseline).all()

    # Reduce only the beat axis so each fitted quantity retains its lead identity.
    t_med = np.nanmedian(tensor, axis=3).reshape(-1)
    t_std = np.nanstd(tensor, axis=3).reshape(-1)
    b_med = np.nanmedian(baseline, axis=1).reshape(-1)
    b_std = np.nanstd(baseline, axis=1).reshape(-1)

    n_beats = float(tensor.shape[3])
    if len(qrs) >= 2 and fs > 0:
        rr_ms = np.diff(qrs) / fs * 1000.0
        rr_stats = np.array([
            n_beats,
            float(np.mean(rr_ms)),
            float(np.std(rr_ms)),
            float(np.min(rr_ms)),
            float(np.max(rr_ms)),
        ], dtype=np.float64)
    else:
        # One beat gives a valid count but no measurable RR interval.
        rr_stats = np.array([n_beats, np.nan, np.nan, np.nan, np.nan], dtype=np.float64)

    return np.concatenate([t_med, t_std, b_med, b_std, rr_stats])



def load_or_build_features(cohort):
    print(f"Extracting summary features from {len(cohort):,} tensor .npz files...")
    first_id = int(cohort["ecg_id"].iloc[0])
    sample_npz = np.load(TENSOR_DIR / f"tcg_tensor_{first_id}.npz", allow_pickle=False)
    feat_names = build_feature_names(sample_npz)

    rows = []
    for i, ecg_id in enumerate(cohort["ecg_id"].to_numpy(), start=1):
        rows.append(extract_one(int(ecg_id)))
        if i % 5000 == 0 or i == len(cohort):
            print(f"  processed {i:,}/{len(cohort):,}")
    
    # Keep the column order synchronized with the flattened tensor layout.
    feat_df = pd.DataFrame(np.vstack(rows), columns=feat_names)
    feat_df.insert(0, "ecg_id", cohort["ecg_id"].to_numpy())
    feat_df.to_csv(CACHE_CSV, index=False)
    print(f"Saved cached features to {CACHE_CSV}")
    return feat_df


def compute_metrics(y_true, proba):
    y_pred = np.argmax(proba, axis=1)
    y_bin = label_binarize(y_true, classes=list(range(len(CLASSES))))
    return {
        "macro_auroc": roc_auc_score(y_true, proba, multi_class="ovr", average="macro"),
        "macro_ap": average_precision_score(y_bin, proba, average="macro"),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def main():
    PROBS_DIR.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(MATCHED).sort_values("ecg_id").reset_index(drop=True)
    feat_df = load_or_build_features(cohort)

    merged = cohort[["ecg_id", "patient_id", "split", "label"]].merge(
        feat_df, on="ecg_id", how="inner", validate="one_to_one"
    )
    assert len(merged) == len(cohort)

    feat_cols = [c for c in feat_df.columns if c != "ecg_id"]
    train_mask = merged["split"] == "train"
    val_mask = merged["split"] == "validation"
    test_mask = merged["split"] == "test"

    non_const = [c for c in feat_cols if merged.loc[train_mask, c].nunique(dropna=True) > 1]

    X_train = merged.loc[train_mask, non_const]
    y_train = merged.loc[train_mask, "label"].map(CLASS_TO_IDX).to_numpy()

    X_val = merged.loc[val_mask, non_const]
    y_val = merged.loc[val_mask, "label"].map(CLASS_TO_IDX).to_numpy()

    X_test = merged.loc[test_mask, non_const]
    y_test = merged.loc[test_mask, "label"].map(CLASS_TO_IDX).to_numpy()

    print(f"Training TCG - 10CDF [3lead] ({len(non_const)} features)...")
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(CLASSES),
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=20,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    val_proba = model.predict_proba(X_val)
    test_proba = model.predict_proba(X_test)

    np.savez(
        PROBS_DIR / "TCG_10CDF_3lead_probs.npz",
        val_ecg_id=merged.loc[val_mask, "ecg_id"].to_numpy(),
        val_patient_id=merged.loc[val_mask, "patient_id"].to_numpy(),
        val_y=y_val,
        val_proba=val_proba,
        test_ecg_id=merged.loc[test_mask, "ecg_id"].to_numpy(),
        test_patient_id=merged.loc[test_mask, "patient_id"].to_numpy(),
        test_y=y_test,
        test_proba=test_proba,
        classes=np.array(CLASSES),
    )

    rows = []
    for split_name, y_true, proba in (("validation", y_val, val_proba), ("test", y_test, test_proba)):
        m = compute_metrics(y_true, proba)
        rows.append({
            "source": "TCG_10CDF",
            "mode": "3lead",
            "split": split_name,
            "n_features": len(non_const),
            "best_iter": model.best_iteration_,
            **{k: round (v, 4) for k, v in m.items()},
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUT / "tensor_lgbm_results.csv", index=False)
    print("\n=== TCG 10-CDF LGBM RESULTS ===")
    print(out_df.to_string(index=False))



if __name__ == "__main__":
    main()