"""Train LightGBM classifiers using commercial ECG features."""

from pathlib import Path
from experiments.commercial_benchmarks.feature_audit import classify_column
import numpy as np
import pandas as pd


import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

FEATURES = Path("ptbxl_plus/features")
OUTPUT = Path("results/commercial")
PROBS_DIR = OUTPUT / "probs"
MATCHED = OUTPUT / "matched_cohort.csv"

SOURCES = {
    "GE_12SL": "12sl_features.csv",
    "Glasgow": "unig_features.csv",
    "ECGDeli": "ecgdeli_features.csv",
}

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def is_target_3lead(col):
    return classify_column(col) == "target_3lead"


def compute_metrics(y_true, proba):
    # Evaluate multiclass ranking and discrete diagnostic decisions separately.
    y_pred = np.argmax(proba, axis=1)
    y_bin = label_binarize(y_true, classes=list(range(len(CLASSES))))
    return {
        "macro_auroc": roc_auc_score(y_true, proba, multi_class="ovr", average="macro"),
        "macro_ap": average_precision_score(y_bin, proba, average="macro"),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def run_config(name, mode, df, cohort):
    # Require one-to-one ECG alignment before selecting commercial features.
    merged = cohort[["ecg_id", "patient_id", "split", "label"]].merge(
        df, on="ecg_id", how="inner", validate="one_to_one"
    )
    assert len(merged) == len(cohort), f"Row mismatch for {name}"

    feat_cols = [c for c in df.columns if c != "ecg_id"]
    if mode == "3lead":
        feat_cols = [c for c in feat_cols if is_target_3lead(c)]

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
        PROBS_DIR / f"{name}_{mode}_probs.npz",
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
            "source": name,
            "mode": mode,
            "split": split_name,
            "n_features": len(non_const),
            "best_iter": model.best_iteration_,
            **{k: round(v, 4) for k, v in m.items()},
        })
    return rows


def main():
    # Compare three-lead and complete commercial feature configurations.
    PROBS_DIR.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(MATCHED).sort_values("ecg_id").reset_index(drop=True)
    all_rows = []

    for name, fname in SOURCES.items():
        print(f"Loading {name} ({fname})...")
        df = pd.read_csv(FEATURES / fname, low_memory=False)
        for mode in ("3lead", "all"):
            print(f"  Training {name} [{mode}]...")
            rows = run_config(name, mode, df, cohort)
            all_rows.extend(rows)
            test_row = [r for r in rows if r["split"] == "test"][0]
            print(
                f"    -> test Macro AUROC={test_row['macro_auroc']:.4f} | "
                f"Macro AP={test_row['macro_ap']:.4f} | "
                f"Macro F1={test_row['macro_f1']:.4f} | "
                f"BalAcc={test_row['balanced_acc']:.4f} | "
                f"Acc={test_row['accuracy']:.4f} (iter={test_row['best_iter']})"
            )

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(OUTPUT / "commercial_lgbm_results.csv", index=False)

    print("\n=== COMMERCIAL LGBM BENCHMARK (TEST / FOLD 10) ===")
    print(res_df[res_df["split"] == "test"].to_string(index=False))


if __name__ == "__main__":
    main()